// Serving Backend (Mistral5GpuBackend) and CLI helpers (vx run / vx prefill / vx gpu-kcheck)
// for Mistral 5 / NemoChonk on Ampere sm_80/sm_86.
#include "mistral5/mistral5_engine.h"
#include "mistral5/vtq_mod/mistral5_engine.h"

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
#include <functional>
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

#include "core/error.h"
#include "core/kv_mode.h"
#include "core/parse_util.h"
#include "exec/sampling.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/vtq.h"
#include "serve/backend.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/offload_spec_policy.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/suffix_drafter.h"
#include "spec/tree.h"
#include "vision/vision_cuda.h"
#include "vision/vision_model.h"

namespace vx::mistral5 {

// Exposed in namespace vx::mistral5 (tested directly by vx-plan-fixture under VX_HAVE_CUDA).
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true);
void validate_mistral5_prefill_opts(const std::map<std::string, std::string>& opt);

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

int choose_mistral5_auto_ctx(uint64_t avail_vram_b, uint64_t phys_vram_b, size_t n_devs, int slots, int ctx_train) {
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
                                std::string* resolved_mode_label = nullptr) {
  return parse_mistral5_config(o, default_slots, default_ctx, default_draft_depth, resolved_mode_label, true);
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
                        bool gpu_topk_enabled, int& out_topk, bool is_draft_proposal = false) {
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
  // Lossless Speculative Drafting (Leviathan et al. 2023): ANY proposal distribution q is 100% lossless
  // under rejection sampling against exact full-vocab target p! Using Q4 Draft LM + GPU Top-64 proposal
  // eliminates full-vocab D2H + CPU make_dist(131072) on every MTP draft step while preserving exact p!
  if (is_draft_proposal && cfg.top_k == 0 && !pen) {
    out_topk = 64;
    return true;
  }
  return false;
}

bool can_use_gpu_temp_verify(const spec::SamplerConfig& cfg) {
  if (cfg.greedy() || !std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) return false;
  if (cfg.top_k > 0 || cfg.top_p < 1.0f || cfg.min_p > 0.0f || cfg.top_nsigma > 0.0f || cfg.xtc_probability > 0.0f) {
    return false;
  }
  if (cfg.grammar != nullptr || !cfg.logit_bias.empty() || cfg.dry_multiplier > 0.0f) return false;
  if (cfg.penalty_last_n != 0 &&
      (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f)) {
    return false;
  }
  return true;
}

// Lightweight persistent worker pool for parallel bit-exact verify make_dist across R <= 12 rows (T > 0).
struct VerifyDistPool {
  static constexpr int kMaxWorkers = 7;  // + caller thread = up to 8 concurrent rows
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::vector<std::thread> workers;
  std::function<void(int)> fn;
  int n_tasks = 0;
  std::atomic<int> next_idx{0};
  int active = 0;
  uint64_t gen = 0;
  bool stop = false;
  bool started = false;

  void ensure_started() {
    if (started) return;
    started = true;
    workers.reserve(kMaxWorkers);
    for (int i = 0; i < kMaxWorkers; ++i) {
      workers.emplace_back([this]() {
        uint64_t my_gen = 0;
        for (;;) {
          std::function<void(int)> cur_fn;
          int cur_n = 0;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
            if (stop) return;
            my_gen = gen;
            cur_fn = fn;
            cur_n = n_tasks;
          }
          for (;;) {
            const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_n) break;
            cur_fn(idx);
          }
          {
            std::lock_guard<std::mutex> lk(mu);
            if (--active == 0) cv_done.notify_one();
          }
        }
      });
    }
  }

  void run(int n, std::function<void(int)> task) {
    if (n <= 1) {
      if (n == 1) task(0);
      return;
    }
    ensure_started();
    {
      std::lock_guard<std::mutex> lk(mu);
      fn = std::move(task);
      n_tasks = n;
      next_idx.store(0, std::memory_order_relaxed);
      active = static_cast<int>(workers.size());
      ++gen;
    }
    cv_work.notify_all();
    for (;;) {
      const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n) break;
      fn(idx);
    }
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&]() { return active == 0; });
    fn = nullptr;
  }

  ~VerifyDistPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_work.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }
};

VerifyDistPool& verify_dist_pool() {
  static VerifyDistPool pool;
  return pool;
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

// Bit-exact equivalent of spec::truncate_softmax for top_k > 0 given exact global Top-K finite allowed candidates.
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

// ---- Serving Backend wrapping Mistral5Engine ----

class Mistral5GpuBackend final : public serve::Backend {
 public:
  Mistral5GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes)
      : mf_(&mf), mb_(mb) {
    std::string mode_label = "default";
    const bool has_num_ctx =
        (has_opt(o, "ctx") && !is_auto_kw(get_opt(o, "ctx"))) ||
        (has_opt(o, "max-context") && !is_auto_kw(get_opt(o, "max-context")));
    const bool ctx_is_auto =
        !has_num_ctx &&
        (flag_on(o, "ctx-auto") ||
         (has_opt(o, "ctx") && is_auto_kw(get_opt(o, "ctx"))) ||
         (has_opt(o, "max-context") && is_auto_kw(get_opt(o, "max-context"))));

    const std::vector<int> probed_devs = parse_device_list(o, true);
    uint64_t min_avail = 0;
    uint64_t min_phys = 0;
    int cc_maj = 8, cc_min = 0;
    {
      probe::Result pr;
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
      for (int dev : probed_devs) {
        for (const auto& g : pr.gpus) {
          if (g.index == dev && g.error.empty()) {
            const uint64_t b = plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, dev);
            if (b > 0) min_avail = (min_avail == 0) ? b : std::min(min_avail, b);
            if (g.vram_total > 0) min_phys = (min_phys == 0) ? g.vram_total : std::min(min_phys, g.vram_total);
            if (g.cc_major > 0) { cc_maj = g.cc_major; cc_min = g.cc_minor; }
            break;
          }
        }
      }
    }

    int default_ctx = 8192;
    Opt eff_o = o;
    if (ctx_is_auto) {
      int eff_slots = 4;
      if (has_opt(o, "max-requests")) eff_slots = cli::parse_strict_int(get_opt(o, "max-requests"), "--max-requests");
      else if (has_opt(o, "slots")) eff_slots = cli::parse_strict_int(get_opt(o, "slots"), "--slots");
      default_ctx = choose_mistral5_auto_ctx(min_avail, min_phys, std::max<size_t>(1, probed_devs.size()), eff_slots, mb.hp.ctx_train);
      eff_o.erase("ctx-auto");
      if (has_opt(eff_o, "ctx") && is_auto_kw(get_opt(eff_o, "ctx"))) eff_o.erase("ctx");
      if (has_opt(eff_o, "max-context") && is_auto_kw(get_opt(eff_o, "max-context"))) eff_o.erase("max-context");
      notes += std::format("mistral5: --ctx auto selected max_context={} (usable_vram={:.2f} GB/GPU, slots={}, devs={})\n",
                           default_ctx, static_cast<double>(min_avail) / 1e9, eff_slots, probed_devs.size());
      std::fprintf(stderr,
                   "[vx serve mistral5] --ctx auto selected max_context=%d (usable_vram=%.2f GB/GPU, slots=%d, devs=%zu)\n",
                   default_ctx, static_cast<double>(min_avail) / 1e9, eff_slots, probed_devs.size());
    }

    cfg_ = config_from_opts(eff_o, 4, default_ctx, mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3, &mode_label);

    // Honor dynamic VRAM budget planner KV compression (Int8 / Q4) when --kv / VX_KV_DTYPE / --opt-in kv_* is unpinned,
    // keeping `vx serve` and `vx plan` 100% consistent across low-VRAM and large-VRAM cards.
    if (!cfg_.exact_mode && !cfg_.reproducible) {
      Opt norm = eff_o;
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
      if (!rkv.is_explicit && !cfg_.devices.empty() && min_avail > 0) {
        plan::ModelVramPlanOptions vp_opts{};
        vp_opts.avail_vram_bytes = min_avail;
        vp_opts.n_stages = cfg_.devices.size();
        vp_opts.min_stage_share = 1.0 / static_cast<double>(cfg_.devices.size());
        vp_opts.tp_ep = cfg_.devices.size() > 1;
        vp_opts.slots = cfg_.max_requests;
        vp_opts.ctx = cfg_.max_context;
        vp_opts.prefill_allowed = true;
        vp_opts.cc_major = cc_maj;
        vp_opts.cc_minor = cc_min;
        vp_opts.explicit_kv_mode = cfg_.kv_mode;
        vp_opts.kv_explicit = false;
        vp_opts.allow_dflash2 = false;
        vp_opts.mistral5_mtp_active = plan::resolve_mistral5_mtp_active(
            mf, mb, cfg_.draft_depth > 0, !cfg_.drafter_path.empty(), cfg_.drafter_path, true);
        vp_opts.planned_stage_devs = cfg_.devices;
        const plan::ModelVramPlanResult mvp = plan::evaluate_model_vram_plan(mf, mb, sel, vp_opts);
        if (mvp.active && mvp.plan.max_rung_applied > 0 && !mvp.kv_explicit && mvp.plan.kv_mode != cfg_.kv_mode) {
          cfg_.kv_mode = mvp.plan.kv_mode;
          notes += std::format("mistral5: [VRAM-PLAN] {} (avail={:.2f} GB, kv={})\n",
                               mvp.plan.summary, static_cast<double>(min_avail) / 1e9, kv_mode_name(cfg_.kv_mode));
        }
      }
    }

    // Load vocabulary before constructing Mistral5Engine so we can supply a compact, Hangul-inclusive
    // priority shortlist for the optional Q4 MTP draft lm_head (target verify always uses full vocab!).
    serve::VocabData vd{};
    bool vd_ok = false;
    try {
      vd = serve::load_vocab_gguf(mf);
      vd_ok = !vd.tokens.empty();
    } catch (const std::exception&) {
    }
    if (vd_ok && !cfg_.exact_mode && !cfg_.reproducible && vd.tokens.size() >= 65536u) {
      const size_t nv = vd.tokens.size();
      std::vector<uint8_t> seen(nv, 0u);
      cfg_.draft_vocab_ids.reserve(65536u);
      auto add_id = [&](size_t id) {
        if (id < nv && !seen[id] && cfg_.draft_vocab_ids.size() < 65536u) {
          seen[id] = 1u;
          cfg_.draft_vocab_ids.push_back(static_cast<int32_t>(id));
        }
      };
      // 1. Special / control tokens
      const size_t ctrl_n = std::min<size_t>(1000u, nv);
      for (size_t i = 0; i < ctrl_n; ++i) add_id(i);
      for (size_t i = 0; i < vd.types.size(); ++i) {
        if (vd.types[i] != serve::kTokNormal) add_id(i);
      }
      // 2. All Hangul syllables / Jamo (only ~4.4K tokens in Tekken, ensures 100% Korean draft coverage!)
      auto has_hangul_utf8 = [](const std::string& s) -> bool {
        for (size_t j = 0; j + 2 < s.size(); ++j) {
          const unsigned char b0 = static_cast<unsigned char>(s[j]);
          const unsigned char b1 = static_cast<unsigned char>(s[j + 1]);
          const unsigned char b2 = static_cast<unsigned char>(s[j + 2]);
          if (b0 >= 0xEA && b0 <= 0xED && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            const uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;
          } else if (b0 == 0xE3 && b1 >= 0x84 && b1 <= 0x86 && (b2 & 0xC0) == 0x80) {
            return true;
          }
        }
        return false;
      };
      for (size_t i = 0; i < nv; ++i) {
        const int32_t tty = (i < vd.types.size()) ? vd.types[i] : serve::kTokNormal;
        const std::string raw = serve::decode_token_bytes(vd.tokens[i], tty);
        if (has_hangul_utf8(raw)) add_id(i);
      }
      // 3. Fill remaining shortlist with lowest BPE rank tokens (English, Code, JSON, Numbers, Math, Common CJK)
      for (size_t i = 0; i < nv && cfg_.draft_vocab_ids.size() < 65536u; ++i) add_id(i);
    }

    eng_ = std::make_unique<Mistral5Engine>(mf, mb, cfg_);
    const EngineInfo& ei = eng_->info();

    info_.name = std::format("mistral5 Ampere ({} GPU{})", ei.world_size, ei.world_size > 1 ? "s TP+EP" : "");
    info_.n_vocab = ei.n_vocab;
    info_.max_slots = ei.max_requests;
    info_.max_context = ei.max_context;
    info_.max_rows = ei.max_rows;
    info_.prefill_rows = (ei.super_chunk_cap > cfg_.prefill_chunk && !cfg_.reproducible && !cfg_.exact_mode)
                             ? ei.super_chunk_cap
                             : cfg_.prefill_chunk;
    gpu_topk_enabled_ = get_opt(o, "dsampler", "1") != "0";
    info_.device_sampler = gpu_topk_enabled_;
    info_.drafter = ei.has_mtp;
    info_.drafter_path = ei.drafter_path;
    base_mtp_depth_ = ei.has_mtp ? ei.mtp_depth : 0;
    const int max_ver_cap = std::max(0, eng_->max_verify_chain_len() - 1);
    if (!ei.has_mtp) {
      info_.auto_draft_nodes = 0;
    } else if (cfg_.draft_depth_explicit) {
      info_.auto_draft_nodes = std::min(cfg_.draft_depth, max_ver_cap);
    } else if (cfg_.reproducible || cfg_.exact_mode) {
      info_.auto_draft_nodes = std::min(ei.mtp_depth, max_ver_cap);
    } else {
      info_.auto_draft_nodes = max_ver_cap;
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

    // Populate EOS token ids (Mistral 5 Tekken: </s> = 2) and protected control/special token mask.
    protected_tokens_.assign(static_cast<size_t>(std::max<int>(0, info_.n_vocab)), 0);
    auto mark_protected = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < protected_tokens_.size()) {
        protected_tokens_[static_cast<size_t>(id)] = 1;
      }
    };
    const int32_t ctrl_limit = std::min<int32_t>(1000, info_.n_vocab);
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
        if (vd.tokens[i] == "</s>" || vd.tokens[i] == "<|endoftext|>") {
          const int32_t id = static_cast<int32_t>(i);
          if (std::find(info_.eos.begin(), info_.eos.end(), id) == info_.eos.end()) info_.eos.push_back(id);
          mark_protected(id);
        }
      }
    }
    if (info_.eos.empty()) info_.eos.push_back(2);
    for (int32_t id : info_.eos) mark_protected(id);

    slot_p_acc_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), 0.85);
    slot_probe_skip_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), 0u);
    slot_hist_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), {});
    {
      const char* os_env = std::getenv("VX_M5_OFFLOAD_SPEC");
      bool env_on = true;
      if (os_env && *os_env) {
        std::string s(os_env);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "0" || s == "off" || s == "false") env_on = false;
      }
      offload_spec_enabled_ = env_on && !cfg_.reproducible && !cfg_.exact_mode && !cfg_.draft_depth_explicit;
      const spec::OffloadSpecConfig os_cfg = make_offload_spec_cfg();
      slot_spec_pol_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), spec::OffloadSpecPolicy(os_cfg));
    }
    notes += ei.load_report;

    // Native Mistral 5 / NemoChonk Pixtral Vision Encoder (embedded FITQ 1.0 or standalone mmproj GGUF).
    // Embedded FITQ vision uses on-demand lazy Int8Row loading by default (0 B RAM/VRAM on text-only serving,
    // 1.56 GiB Int8Row or 0.92 GiB Q4_0 when an image arrives, 0 B persistent VRAM via 1-layer CUDA streaming).
    const bool is_auto_mm = flag_on(o, "mmproj-auto");
    const std::string explicit_mm = (!is_auto_mm && has_opt(o, "mmproj")) ? get_opt(o, "mmproj") : std::string{};
    const std::string auto_mm = (is_auto_mm && has_opt(o, "mmproj")) ? get_opt(o, "mmproj") : std::string{};
    bool from_auto_discovered_mmproj = false;
    try {
      const auto env_mm = platform::env_utf8("VX_MMPROJ");
      const bool explicit_mm_req =
          (!explicit_mm.empty() && !vision::is_vision_disabled(false, explicit_mm)) ||
          (explicit_mm.empty() && env_mm && !env_mm->empty() && !vision::is_vision_disabled(false, *env_mm));
      const bool mm_disabled = vision::is_vision_disabled(flag_on(o, "no-vision"), explicit_mm);
      const bool strict_lossless = (cfg_.exact_mode || mode_label == "exact" || mode_label == "lossless");
      if (!mm_disabled) {
#ifdef VX_HAVE_CUDA
        vision::init_cuda_vision_backend();
#endif
        vision::VisionWeightQuant vq =
            (strict_lossless || cfg_.reproducible) ? vision::VisionWeightQuant::FP16
                                                   : vision::VisionWeightQuant::Int8Row;
        if (has_opt(o, "vision-quant")) {
          const std::string raw_vq = get_opt(o, "vision-quant");
          vq = vision::parse_vision_quant(raw_vq, vq);
          if (strict_lossless && vq != vision::VisionWeightQuant::FP16) {
            fail("mistral5: --vision-quant '{}' is lossy and forbidden in --mode {} (use fp16 or --no-vision)",
                 raw_vq, mode_label);
          }
        } else if (const auto env_vq = platform::env_utf8("VX_VISION_QUANT"); env_vq && !env_vq->empty()) {
          vq = vision::parse_vision_quant(*env_vq, vq);
          if (strict_lossless && vq != vision::VisionWeightQuant::FP16) {
            fail("mistral5: VX_VISION_QUANT='{}' is lossy and forbidden in --mode {} (use fp16 or --no-vision)",
                 *env_vq, mode_label);
          }
        }
        bool lazy_vis = mf.is_fitq();
        if (const auto env_lz = platform::env_utf8("VX_VISION_LAZY"); env_lz && !env_lz->empty()) {
          std::string lz_lo = *env_lz;
          for (char& ch : lz_lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          lazy_vis = !(lz_lo == "0" || lz_lo == "off" || lz_lo == "false" || lz_lo == "no");
        }
        const std::string model_p =
            mf.is_fitq() && mf.fitq()
                ? platform::path_to_utf8(mf.fitq()->path())
                : (mf.shards().empty() ? std::string{} : platform::path_to_utf8(mf.shards().front().path));
        const bool no_ext_mm = flag_on(o, "no-external-mmproj") && !explicit_mm_req;
        std::string mm_path;
        if (!no_ext_mm) {
          if (explicit_mm_req) {
            mm_path = vision::discover_mmproj_path(model_p, explicit_mm, ei.n_embd, false);
          } else if (!auto_mm.empty()) {
            mm_path = auto_mm;
            from_auto_discovered_mmproj = true;
          } else {
            mm_path = vision::discover_mmproj_path(model_p, "", ei.n_embd, false);
            from_auto_discovered_mmproj = !mm_path.empty();
          }
        }
        if (!mm_path.empty()) {
          try {
            (void)vision::validate_mmproj_compatibility(mm_path, vision::VisionArch::Mistral5, ei.n_embd);
            vision_enc_ = vision::VisionEncoder::load_file(mm_path, ei.n_embd, vq);
          } catch (const std::exception& e) {
            if (!from_auto_discovered_mmproj ||
                vision::is_mmproj_compat_fatal(vision::VisionArch::Mistral5, explicit_mm,
                                               has_opt(o, "vision-quant"), has_opt(o, "vision-max-tokens"))) {
              throw;
            }
            notes += std::format("mistral5: vision encoder auto-discovery skipped ({})\n", e.what());
            vision_enc_.reset();
          }
        }
        if (!vision_enc_ && vision::has_vision_tensors(mf)) {
          if (lazy_vis && mf.is_fitq()) {
            vision_enc_ = vision::VisionEncoder::load_lazy(mf, model_p, ei.n_embd, vq);
          } else {
            vision_enc_ = vision::VisionEncoder::load(mf, model_p, ei.n_embd, vq);
          }
        }
        if (vision_enc_) {
          if (has_opt(o, "vision-max-tokens")) {
            const int vmt = cli::parse_strict_int(get_opt(o, "vision-max-tokens"), "--vision-max-tokens");
            if (vmt < 4 || vmt > 16384) {
              fail("mistral5: --vision-max-tokens {}: expected in [4, 16384]", vmt);
            }
            const int64_t f = static_cast<int64_t>(vision_enc_->config().patch_size) *
                              static_cast<int64_t>(vision_enc_->config().spatial_merge_size);
            vision_enc_->set_default_max_pixels(static_cast<int64_t>(vmt) * f * f);
          }
          if (vq == vision::VisionWeightQuant::Q4_0) {
            info_.lossy.push_back("vision_q4");
          } else if (vq == vision::VisionWeightQuant::Int8Row && !vision_enc_->config().source_is_int8row) {
            info_.lossy.push_back("vision_int8");
          }
          info_.has_vision = true;
          info_.vision_device = cfg_.devices.empty() ? 0 : cfg_.devices[0];
          notes += vision_enc_->summary() + "\n";
        }
      }
    } catch (const std::exception& e) {
      if (!from_auto_discovered_mmproj ||
          vision::is_mmproj_compat_fatal(vision::VisionArch::Mistral5, explicit_mm,
                                         has_opt(o, "vision-quant"), has_opt(o, "vision-max-tokens"))) {
        throw;
      }
      notes += std::format("mistral5: vision encoder auto-discovery skipped ({})\n", e.what());
    }
    publish_engine_state_locked();
  }

  const serve::BackendInfo& info() const override { return info_; }
  std::shared_ptr<vision::VisionEncoder> vision_encoder() const override { return vision_enc_; }

  int open() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!eng_) return -1;
    const int sl = eng_->open_slot();
    if (sl >= 0 && static_cast<size_t>(sl) < slot_p_acc_.size()) {
      slot_p_acc_[static_cast<size_t>(sl)] = 0.85;
      slot_probe_skip_[static_cast<size_t>(sl)] = 0u;
      slot_hist_[static_cast<size_t>(sl)].clear();
      if (static_cast<size_t>(sl) < slot_spec_pol_.size()) slot_spec_pol_[static_cast<size_t>(sl)].reset_request();
    }
    return sl;
  }

  void close(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot >= 0 && static_cast<size_t>(slot) < slot_p_acc_.size()) {
      slot_p_acc_[static_cast<size_t>(slot)] = 0.85;
      slot_probe_skip_[static_cast<size_t>(slot)] = 0u;
      slot_hist_[static_cast<size_t>(slot)].clear();
      if (static_cast<size_t>(slot) < slot_spec_pol_.size()) slot_spec_pol_[static_cast<size_t>(slot)].reset_request();
    }
    if (eng_) eng_->close_slot(slot);
  }

  int position(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_ ? eng_->position(slot) : 0;
  }

  static bool m5_is_sticky_cuda_fault(cudaError_t ce) {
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

  [[noreturn]] static void rethrow_m5_classified_error(int slot, const char* op, const std::exception& e) {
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

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    if (!eng_) fail("mistral5: backend is sleeping");
    const double t0 = now_sec();
    for (auto& it : items) {
      if (it.tokens.empty()) continue;
      if (it.slot >= 0 && static_cast<size_t>(it.slot) < slot_p_acc_.size()) {
        slot_p_acc_[static_cast<size_t>(it.slot)] = 0.85;
        slot_probe_skip_[static_cast<size_t>(it.slot)] = 0u;
        if (static_cast<size_t>(it.slot) < slot_spec_pol_.size()) {
          slot_spec_pol_[static_cast<size_t>(it.slot)].reset_request();
        }
      }
      st_dirty = true;
      try {
        eng_->prefill(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr,
                      nullptr, false, nullptr, it.cancel_fn,
                      it.vision_spans.empty() ? nullptr : &it.vision_spans);
      } catch (const DeviceFaultError&) {
        throw;
      } catch (const ResourceExhaustedError& e) {
        fail_resource(it.slot, "{}", e.what());
      } catch (const RequestError& e) {
        throw RequestError(it.slot, e.what(), e.http_status);
      } catch (const std::bad_alloc& e) {
        fail_resource(it.slot, "mistral5 prefill host out of memory: {}", e.what());
      } catch (const std::runtime_error& e) {
        rethrow_m5_classified_error(it.slot, "prefill", e);
      }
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
    if (!eng_) fail("mistral5: backend is sleeping");
    const double t0 = now_sec();

    const bool suffix_on = (spec::env_suffix_draft_mode() != 0) && !cfg_.exact_mode && !cfg_.reproducible;
    const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
    const int max_ver_d = std::max(1, eng_->max_verify_chain_len() - 1);

    // Partition items into speculative (MTP / Suffix / Grammar-Jump eligible) vs plain 1-token decode
    std::vector<size_t> spec_idx;
    std::vector<int> spec_depth;
    std::vector<int> spec_cap;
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

      const bool greedy = it.cfg ? it.cfg->greedy() : true;
      const bool repro_block_spec = cfg_.reproducible && !greedy;
      const int rem_ctx = info_.max_context - eng_->position(it.slot);
      const int rem_tok = (it.max_tokens_rem >= 0) ? it.max_tokens_rem : rem_ctx;
      const int rem_draft = std::max(0, std::min(rem_ctx, rem_tok) - 1);
      // Authoritative per-request + scheduler draft cap obeyed by ALL expansion paths (MTP, Adaptive, Grammar Jump, Suffix).
      const int req_cap = repro_block_spec
                              ? 0
                              : std::max(0, std::min({it.policy.max_nodes, it.policy.max_depth, rem_draft, max_ver_d}));
      if (req_cap > 0 && base_mtp_depth_ > 0 && eng_->can_draft(it.slot)) {
        const bool has_grammar = (it.cfg && it.cfg->grammar != nullptr);
        const bool has_pol =
            offload_spec_enabled_ && it.slot >= 0 && static_cast<size_t>(it.slot) < slot_spec_pol_.size();
        const double p_cur = has_pol
                                 ? slot_spec_pol_[static_cast<size_t>(it.slot)].step_accept_ema()
                                 : ((it.slot >= 0 && static_cast<size_t>(it.slot) < slot_p_acc_.size())
                                        ? slot_p_acc_[static_cast<size_t>(it.slot)]
                                        : 0.90);
        const bool auto_boost_ok = (!cfg_.reproducible && !cfg_.exact_mode && !has_grammar &&
                                    it.policy.q_conf <= 0.0f && base_mtp_depth_ >= 3 &&
                                    req_cap > base_mtp_depth_);
        int mtp_max_d = std::min(req_cap, base_mtp_depth_);
        if (auto_boost_ok) {
          if (p_cur >= 0.96) mtp_max_d = std::min(7, req_cap);
          else if (p_cur >= 0.93) mtp_max_d = std::min(6, req_cap);
          else if (p_cur >= 0.89) mtp_max_d = std::min(5, req_cap);
          else if (p_cur >= 0.84) mtp_max_d = std::min(4, req_cap);
        }
        // Pack #5L: Allow d=0 AR on free-text spans inside grammar-guided generation (fixing ko_guided 0.86x),
        // while still routing immediately-forced grammar literals into spec_idx for zero-MTP Grammar Jump!
        bool has_immediate_grammar_jump = false;
        if (has_grammar && it.cfg) {
          static const bool gj_check = [] {
            const char* s = std::getenv("VX_GRAMMAR_JUMP");
            return !s || !*s || std::atoi(s) != 0;
          }();
          if (gj_check) {
            const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
            const spec::SamplerState s_root = spec::advance(base_st, *it.cfg, it.root);
            has_immediate_grammar_jump = !it.cfg->grammar->forced_tokens(s_root.grammar_state, 1).empty();
          }
        }
        int d = 0;
        if (has_pol && slot_spec_pol_[static_cast<size_t>(it.slot)].is_offload_active()) {
          if (has_immediate_grammar_jump) {
            d = std::max(1, std::min(mtp_max_d, req_cap));
          } else {
            const int dyn_upper = std::min(req_cap, std::max(mtp_max_d, info_.offloading ? 5 : 7));
            d = slot_spec_pol_[static_cast<size_t>(it.slot)].recommend_initial_depth(
                dyn_upper, /*allow_zero=*/true, /*include_draft_base=*/false);
          }
        } else {
          d = (has_grammar && !offload_spec_enabled_)
                  ? std::max(1, adaptive_offload_depth(it.slot, mtp_max_d, false))
                  : (has_immediate_grammar_jump ? std::max(1, adaptive_offload_depth(it.slot, mtp_max_d, false))
                                                : adaptive_offload_depth(it.slot, mtp_max_d, true));
        }
        if (d == 0 && suffix_on && !has_grammar && it.policy.q_conf <= 0.0f && req_cap >= 3 &&
            (!it.cfg || is_unconstrained_greedy(*it.cfg)) &&
            it.slot >= 0 && static_cast<size_t>(it.slot) < slot_hist_.size()) {
          const spec::SuffixMatch sm =
              spec::find_longest_suffix(slot_hist_[static_cast<size_t>(it.slot)], &it.root, 1,
                                        req_cap, info_.n_vocab, eos_tok, 4);
          if (sm.m >= 4 && sm.len >= 3) d = 1;
        }
        if (d > 0) {
          spec_idx.push_back(i);
          spec_depth.push_back(std::min(d, req_cap));
          spec_cap.push_back(req_cap);
        } else {
          plain_idx.push_back(i);
        }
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

    // 1. Plain batched decode items (chunked by max_rows so high-concurrency batches never overflow buf_rows)
    if (!plain_idx.empty()) {
      const size_t max_plain_chunk = static_cast<size_t>(std::max(1, info_.max_rows));
      for (size_t p0 = 0; p0 < plain_idx.size(); p0 += max_plain_chunk) {
        const size_t pb = std::min(max_plain_chunk, plain_idx.size() - p0);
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
        const double t_ar0 = now_sec();
        st_dirty = true;
        try {
          eng_->decode_batch(rows, so);
        } catch (const DeviceFaultError&) {
          throw;
        } catch (const ResourceExhaustedError&) {
          throw;
        } catch (const RequestError&) {
          throw;
        } catch (const std::bad_alloc& e) {
          fail_resource(-1, "mistral5 decode_batch host out of memory: {}", e.what());
        } catch (const std::runtime_error& e) {
          rethrow_m5_classified_error(-1, "decode_batch", e);
        }
        const double t_ar_ms = (now_sec() - t_ar0) * 1e3;
        if (offload_spec_enabled_ && pb == 1 && rows[0].slot >= 0 &&
            static_cast<size_t>(rows[0].slot) < slot_spec_pol_.size()) {
          slot_spec_pol_[static_cast<size_t>(rows[0].slot)].observe_step_timing(1, t_ar_ms);
        }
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
                if (so.argmax[k] < 0) fail_request(-1, "sampler: every token is masked");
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
          } catch (const DeviceFaultError&) {
            throw;
          } catch (const ResourceExhaustedError&) {
            throw;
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
      }
      st_dirty = true;
      st_.decode_rows += plain_idx.size();
    }

    // 2. Speculative MTP chain items (processed in waves of <= max_verify_chains)
    if (!spec_idx.empty()) {
      static const bool grammar_jump_on = [] {
        const char* s = std::getenv("VX_GRAMMAR_JUMP");
        return !s || !*s || std::atoi(s) != 0;
      }();
      const int max_wave = std::max(1, eng_->max_verify_chains());
      const int max_wave_rows = std::max(max_ver_d + 1, info_.max_rows);
      for (size_t w0 = 0; w0 < spec_idx.size();) {
        size_t wb = 0;
        int wave_rows = 0;
        while (w0 + wb < spec_idx.size() && static_cast<int>(wb) < max_wave) {
          const int item_rows = 1 + spec_cap[w0 + wb];
          if (wb > 0 && wave_rows + item_rows > max_wave_rows) break;
          wave_rows += item_rows;
          ++wb;
        }

        // Initialize per-item DraftTree & TreeBuilder (deterministic chain for greedy, sampled chain for T > 0!)
        std::vector<spec::SamplerConfig> cfgs(wb);
        std::vector<spec::PhiloxDecider> decs;
        decs.reserve(wb);
        std::vector<std::unique_ptr<spec::TreeBuilder>> builders(wb);
        std::vector<uint8_t> fast_greedy(wb, 0);
        std::vector<uint8_t> draft_gpu_shaped(wb, 0);
        std::vector<int> draft_topk(wb, 0);
        std::vector<uint8_t> used_forced_jump(wb, 0);
        std::vector<uint8_t> used_suffix_takeover(wb, 0);
        std::vector<int> mtp_planned_d(wb, 0);
        std::vector<int> max_chain_d_vec(wb, 0);
        std::vector<int> dyn_cap_vec(wb, 0);
        std::vector<uint8_t> item_use_pol(wb, 0);
        std::vector<int> wave_slots(wb);
        int max_d = 0;

        for (size_t k = 0; k < wb; ++k) {
          const auto& it = items[spec_idx[w0 + k]];
          cfgs[k] = it.cfg ? *it.cfg : spec::SamplerConfig{};
          fast_greedy[k] = is_unconstrained_greedy(cfgs[k]) ? 1 : 0;
          const bool need_q_conf = (it.policy.q_conf > 0.0f);
          int dtk = 0;
          if (!fast_greedy[k] && can_use_gpu_shaped(cfgs[k], false, need_q_conf, gpu_topk_enabled_, dtk, /*is_draft_proposal=*/true)) {
            draft_gpu_shaped[k] = 1;
            draft_topk[k] = dtk;
          }
          wave_slots[k] = it.slot;
          decs.emplace_back(it.seed);

          const bool has_pol = offload_spec_enabled_ && it.slot >= 0 &&
                               static_cast<size_t>(it.slot) < slot_spec_pol_.size() &&
                               slot_spec_pol_[static_cast<size_t>(it.slot)].is_offload_active() &&
                               !need_q_conf;
          item_use_pol[k] = has_pol ? 1 : 0;

          spec::TreePolicy pol = it.policy;
          const int max_chain_d = spec_cap[w0 + k];
          max_chain_d_vec[k] = max_chain_d;
          const int d = std::max(1, std::min(spec_depth[w0 + k], std::max(1, max_chain_d)));
          const int dyn_cap = has_pol ? std::min(max_chain_d, std::max(d, info_.offloading ? 6 : 7)) : d;
          dyn_cap_vec[k] = dyn_cap;
          pol.max_nodes = dyn_cap;
          pol.max_depth = dyn_cap;
          pol.branch = 1;
          pol.kind = cfgs[k].greedy() ? spec::ProposalMode::Deterministic : spec::ProposalMode::Sampled;
          mtp_planned_d[k] = d;

          // Lossless Grammar Jump: when the grammar forces a deterministic literal span, feed forced tokens
          // directly with ZERO MTP GPU calls — capped by OffloadSpecPolicy on low-VRAM GPUs to prevent R=12+ spikes!
          const int forced_cap =
              has_pol ? slot_spec_pol_[static_cast<size_t>(it.slot)].optimal_forced_draft_cap(max_chain_d, 0.99)
                      : max_chain_d;
          std::vector<int32_t> forced_jump;
          if (grammar_jump_on && cfgs[k].grammar != nullptr && forced_cap > 0) {
            const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
            const spec::SamplerState s_root = spec::advance(base_st, cfgs[k], it.root);
            std::vector<int32_t> fseq = cfgs[k].grammar->forced_tokens(s_root.grammar_state, forced_cap);
            const int min_gj = has_pol ? 1 : d;
            if (!fseq.empty() && static_cast<int>(fseq.size()) >= min_gj) {
              forced_jump = std::move(fseq);
              used_forced_jump[k] = 1;
              pol.max_nodes = static_cast<int>(forced_jump.size());
              pol.max_depth = static_cast<int>(forced_jump.size());
              pol.kind = spec::ProposalMode::Deterministic;
            }
          }

          // Suffix Decoding 2.0 (Pre-MTP 0-ms Takeover): strong suffix match (unconstrained OR grammar-validated!)
          // skips ALL MTP GPU calls! Offload GPUs use OffloadSpecPolicy cap bounds to avoid rejected MoE miss waste.
          const int min_take_m = info_.offloading ? 5 : 4;
          const bool sfx_takeover_ok = suffix_on && !used_forced_jump[k] && cfgs[k].greedy() && !need_q_conf &&
                                       max_chain_d >= 3 &&
                                       (fast_greedy[k] || (cfgs[k].grammar != nullptr && cfgs[k].logit_bias.empty() &&
                                                           cfgs[k].dry_multiplier <= 0.0f));
          if (sfx_takeover_ok && it.slot >= 0 && static_cast<size_t>(it.slot) < slot_hist_.size()) {
            const spec::SuffixMatch sm =
                spec::find_longest_suffix(slot_hist_[static_cast<size_t>(it.slot)], &it.root, 1,
                                          max_chain_d, info_.n_vocab, eos_tok, min_take_m);
            if (sm.m >= min_take_m && sm.len >= 3) {
              int cap = info_.offloading
                            ? std::min(max_chain_d, (sm.m >= 8) ? 7 : ((sm.m >= 6) ? 5 : 4))
                            : ((sm.m >= 6) ? max_chain_d : ((sm.m == 5) ? std::min(max_chain_d, 7) : std::min(max_chain_d, 5)));
              if (has_pol) {
                cap = std::min(cap, slot_spec_pol_[static_cast<size_t>(it.slot)].optimal_forced_draft_cap(max_chain_d, 0.90));
              }
              int use_len = std::clamp(std::min(sm.len, cap), 0, static_cast<int>(sm.toks.size()));
              if (cfgs[k].grammar != nullptr) {
                spec::SamplerState gs = it.st ? *it.st : spec::SamplerState{};
                gs = spec::advance(gs, cfgs[k], it.root);
                int valid = 0;
                for (; valid < use_len; ++valid) {
                  const int32_t tk = sm.toks[static_cast<size_t>(valid)];
                  if (!cfgs[k].grammar->is_allowed(gs.grammar_state, tk)) break;
                  gs = spec::advance(gs, cfgs[k], tk);
                }
                use_len = valid;
              }
              use_len = std::clamp(use_len, 0, static_cast<int>(sm.toks.size()));
              if (use_len >= 3) {
                forced_jump.assign(sm.toks.begin(), sm.toks.begin() + use_len);
                used_suffix_takeover[k] = 1;
                pol.max_nodes = use_len;
                pol.max_depth = use_len;
                pol.kind = spec::ProposalMode::Deterministic;
              }
            }
          }

          max_d = std::max(max_d, pol.max_depth);
          builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
          for (int32_t ftok : forced_jump) {
            if (builders[k]->done() || builders[k]->want().empty()) break;
            builders[k]->feed_one(spec::point_mass(ftok));
          }
        }

        // Run up to max_d batched MTP draft steps with Pack #5L zero-sync GPU softmax early-stop / dynamic extension
        std::vector<uint8_t> early_stopped(wb, 0);
        std::vector<int> mtp_steps_run(wb, 0);
        std::vector<double> cur_etau(wb, 1.0);
        std::vector<double> cur_surv(wb, 1.0);
        std::vector<double> mtp_draft_ms(wb, 0.0);

        auto apply_step_policy = [&](size_t k, int step, const spec::Dist& q, float raw_conf) {
          if (!item_use_pol[k] || used_forced_jump[k] || used_suffix_takeover[k]) {
            builders[k]->feed_one(q);
            return;
          }
          if (q.tok.empty()) {
            builders[k]->feed_one(q);
            early_stopped[k] = 1;
            return;
          }
          double p_tok = static_cast<double>(raw_conf);
          if (!cfgs[k].greedy() && !q.p.empty()) {
            double p_max = 0.0;
            for (double pr : q.p) p_max = std::max(p_max, pr);
            if (p_max > 0.0) p_tok = p_max;
          }
          const auto& it = items[spec_idx[w0 + k]];
          auto& pol = slot_spec_pol_[static_cast<size_t>(wave_slots[k])];
          const spec::ChainStepDecision dec = pol.eval_chain_step(
              step + 1, cur_etau[k], cur_surv[k], p_tok, dyn_cap_vec[k],
              cfgs[k].greedy(), static_cast<double>(it.relax_r), /*allow_drop_to_ar=*/true);
          if (dec.action == spec::ChainStepAction::DropLastAndStop) {
            // Drop low-confidence tail token (on step == 0, collapses cleanly to R=1 pure AR verify!).
            if (step == 0) {
              pol.observe_draft_abort(p_tok, cfgs[k].greedy(), static_cast<double>(it.relax_r));
            }
            early_stopped[k] = 1;
            return;
          }
          const double p_cal = pol.calibrated_token_prob(p_tok, cfgs[k].greedy(), static_cast<double>(it.relax_r));
          cur_surv[k] = std::clamp(cur_surv[k] * p_cal, 0.0, 1.0);
          cur_etau[k] = dec.cur_etau;
          builders[k]->feed_one(q);
          if (dec.action == spec::ChainStepAction::StopKeep) {
            early_stopped[k] = 1;
          }
        };

        for (int step = 0; step < max_d; ++step) {
          std::vector<size_t> active_k;
          std::vector<int> d_slots;
          std::vector<int32_t> d_toks;
          bool any_want_lg = false;
          bool any_shaped = false;
          bool any_want_conf = false;
          int batch_topk = 0;

          for (size_t k = 0; k < wb; ++k) {
            if (early_stopped[k] || builders[k]->done()) continue;
            const auto& want = builders[k]->want();
            if (want.empty()) continue;
            const int32_t nid = want[0];
            active_k.push_back(k);
            d_slots.push_back(wave_slots[k]);
            d_toks.push_back(builders[k]->tree().nodes[static_cast<size_t>(nid)].token);
            if (item_use_pol[k]) any_want_conf = true;
            const bool need_q = items[spec_idx[w0 + k]].policy.q_conf > 0.0f;
            if (fast_greedy[k] && !need_q) continue;
            if (draft_gpu_shaped[k] && !need_q) {
              any_shaped = true;
              batch_topk = std::max(batch_topk, draft_topk[k]);
            } else {
              any_want_lg = true;
            }
          }
          if (active_k.empty()) break;

          if (!any_want_lg && any_shaped) {
            std::vector<LogitShapeRow> d_shapes(active_k.size());
            bool shape_ok = true;
            for (size_t ak = 0; ak < active_k.size(); ++ak) {
              const size_t k = active_k[ak];
              if (fast_greedy[k]) continue;
              const auto& it = items[spec_idx[w0 + k]];
              const auto& t = builders[k]->tree();
              const int32_t nid = builders[k]->want()[0];
              std::vector<int32_t> path_toks;
              for (int32_t a = nid; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) {
                path_toks.push_back(t.nodes[static_cast<size_t>(a)].token);
              }
              spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
              s = spec::advance(s, cfgs[k], t.nodes[0].token);
              for (size_t a = path_toks.size(); a-- > 0;) s = spec::advance(s, cfgs[k], path_toks[a]);
              try {
                build_logit_shape_row(cfgs[k], s, info_.n_vocab, d_shapes[ak]);
              } catch (const std::exception&) {
                shape_ok = false;
                break;
              }
            }
            if (shape_ok) {
              std::vector<TopKRow> d_tk;
              std::vector<int32_t> d_argmax;
              std::vector<float> d_conf;
              const double td0 = now_sec();
              st_dirty = true;
              try {
                eng_->mtp_draft_batch_shaped(d_slots, d_toks, step == 0, batch_topk, d_shapes, d_tk, d_argmax,
                                             any_want_conf ? &d_conf : nullptr);
              } catch (const DeviceFaultError&) {
                throw;
              } catch (const ResourceExhaustedError&) {
                throw;
              } catch (const RequestError&) {
                throw;
              } catch (const std::bad_alloc& e) {
                fail_resource(-1, "mistral5 draft_step host out of memory: {}", e.what());
              } catch (const std::runtime_error& e) {
                rethrow_m5_classified_error(-1, "draft_step", e);
              }
              const double td_ms = (now_sec() - td0) * 1e3;
              for (size_t ak = 0; ak < active_k.size(); ++ak) {
                const size_t k = active_k[ak];
                mtp_steps_run[k] += 1;
                mtp_draft_ms[k] += td_ms;
                spec::Dist q;
                if (fast_greedy[k] || draft_topk[k] == 0) {
                  if (d_argmax[ak] >= 0) {
                    q = spec::point_mass(d_argmax[ak]);
                  }
                } else if (!d_tk[ak].ids.empty()) {
                  q = make_dist_from_topk(d_tk[ak], cfgs[k]);
                }
                const float cf = (ak < d_conf.size()) ? d_conf[ak] : 0.85f;
                apply_step_policy(k, step, q, cf);
              }
              continue;
            }
            any_want_lg = true;
          }

          std::vector<std::vector<float>> d_logits;
          std::vector<int32_t> d_argmax;
          std::vector<float> d_conf;
          const double td0 = now_sec();
          st_dirty = true;
          try {
            eng_->mtp_draft_batch(d_slots, d_toks, step == 0, any_want_lg, d_logits, d_argmax,
                                  any_want_conf ? &d_conf : nullptr);
          } catch (const DeviceFaultError&) {
            throw;
          } catch (const ResourceExhaustedError&) {
            throw;
          } catch (const RequestError&) {
            throw;
          } catch (const std::bad_alloc& e) {
            fail_resource(-1, "mistral5 draft_step host out of memory: {}", e.what());
          } catch (const std::runtime_error& e) {
            rethrow_m5_classified_error(-1, "draft_step", e);
          }
          const double td_ms = (now_sec() - td0) * 1e3;

          for (size_t ak = 0; ak < active_k.size(); ++ak) {
            const size_t k = active_k[ak];
            mtp_steps_run[k] += 1;
            mtp_draft_ms[k] += td_ms;
            const auto& it = items[spec_idx[w0 + k]];
            const auto& t = builders[k]->tree();
            const int32_t nid = builders[k]->want()[0];
            spec::Dist q;
            if (fast_greedy[k] && !any_want_lg) {
              q = spec::point_mass(d_argmax[ak]);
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
              try {
                q = spec::make_dist(d_logits[ak].data(), info_.n_vocab, dcfg, s);
              } catch (const std::exception&) {
                q = spec::Dist{};
              }
            }
            const float cf = (ak < d_conf.size()) ? d_conf[ak] : 0.85f;
            apply_step_policy(k, step, q, cf);
          }
        }

        // Build target verification chains (DFS order = linear chain [0, 1, ..., d])
        std::vector<spec::DraftTree> trees(wb);
        std::vector<ChainVerifyIn> vin(wb);
        std::vector<uint8_t> ver_gpu_shaped(wb, 0);
        std::vector<uint8_t> ver_gpu_temp(wb, 0);
        std::vector<int> ver_topk(wb, 0);
        bool any_vin_logits = false;
        for (size_t k = 0; k < wb; ++k) {
          trees[k] = builders[k]->take();
          // Finalize any pending frontier leaf left pruned when OffloadSpecPolicy stopped deterministic drafting early,
          // so verify_tree checks the accepted prefix AND extract_chain_tokens/append_chain_suffix stay 100% in sync!
          if (early_stopped[k] && cfgs[k].greedy() && trees[k].nodes.size() > 1) {
            spec::append_chain_suffix(trees[k], nullptr, 0);
          }
          vin[k].slot = wave_slots[k];
          const auto& it = items[spec_idx[w0 + k]];
          // Post-Draft 0-ms Suffix Extension + Grammar-Jump Tail Extension (offload-capped to bound cold-expert blowup!)
          if (cfgs[k].greedy() && it.policy.q_conf <= 0.0f && trees[k].nodes.size() > 1) {
            const int cur_drafts = static_cast<int>(trees[k].nodes.size()) - 1;
            const int eff_ext_cap =
                item_use_pol[k]
                    ? slot_spec_pol_[static_cast<size_t>(wave_slots[k])].optimal_forced_draft_cap(max_chain_d_vec[k], 0.99)
                    : max_chain_d_vec[k];
            int ext_room = std::max(0, eff_ext_cap - cur_drafts);
            if (ext_room > 0) {
              std::array<int32_t, 48> chain_buf{};
              const int chain_len = spec::extract_chain_tokens(trees[k], chain_buf, false);
              if (chain_len >= 2) {
                spec::SamplerState gs = it.st ? *it.st : spec::SamplerState{};
                const bool has_g = (cfgs[k].grammar != nullptr);
                if (has_g) {
                  for (int j = 0; j < chain_len; ++j) gs = spec::advance(gs, cfgs[k], chain_buf[static_cast<size_t>(j)]);
                }
                if (suffix_on && !used_suffix_takeover[k] &&
                    wave_slots[k] >= 0 && static_cast<size_t>(wave_slots[k]) < slot_hist_.size()) {
                  const int min_ext_m = info_.offloading ? 4 : 3;
                  const spec::SuffixMatch sm = spec::find_longest_suffix(
                      slot_hist_[static_cast<size_t>(wave_slots[k])], chain_buf.data(), chain_len,
                      ext_room, info_.n_vocab, eos_tok, min_ext_m);
                  if (sm.m >= min_ext_m && sm.len >= 1) {
                    const int ecap = info_.offloading
                                         ? std::min(ext_room, (sm.m >= 6) ? 3 : 2)
                                         : ((sm.m >= 5) ? ext_room : ((sm.m == 4) ? std::min(ext_room, 4) : std::min(ext_room, 2)));
                    int elen = std::min(sm.len, ecap);
                    if (has_g) {
                      int valid = 0;
                      for (; valid < elen; ++valid) {
                        const int32_t tk = sm.toks[static_cast<size_t>(valid)];
                        if (!cfgs[k].grammar->is_allowed(gs.grammar_state, tk)) break;
                        gs = spec::advance(gs, cfgs[k], tk);
                      }
                      elen = valid;
                    }
                    if (elen > 0) {
                      spec::append_chain_suffix(trees[k], sm.toks.data(), elen);
                      ext_room -= elen;
                    }
                  }
                }
                if (grammar_jump_on && has_g && ext_room > 0) {
                  const std::vector<int32_t> tail_forced = cfgs[k].grammar->forced_tokens(gs.grammar_state, ext_room);
                  int valid = 0;
                  for (; valid < static_cast<int>(tail_forced.size()); ++valid) {
                    const int32_t tk = tail_forced[static_cast<size_t>(valid)];
                    if (!cfgs[k].grammar->is_allowed(gs.grammar_state, tk)) break;
                    gs = spec::advance(gs, cfgs[k], tk);
                  }
                  if (valid > 0) {
                    spec::append_chain_suffix(trees[k], tail_forced.data(), valid);
                  }
                }
              }
            }
          }
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          const bool want_lp = (it.want_top_logprobs >= 0);
          vin[k].tokens.reserve(trees[k].nodes.size());
          for (const auto& nd : trees[k].nodes) vin[k].tokens.push_back(nd.token);
          st_dirty = true;
          st_.decode_rows += vin[k].tokens.size();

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
          } else if (!want_lp && !use_relax && !cfg_.reproducible && wb == 1 && can_use_gpu_temp_verify(cfgs[k])) {
            bool linear_chain = true;
            const size_t nn = trees[k].nodes.size();
            std::vector<int32_t> probes(nn, -1);
            for (size_t v = 0; v < nn; ++v) {
              const auto& nd = trees[k].nodes[v];
              if (nd.order.size() > 1) { linear_chain = false; break; }
              if (nd.order.size() == 1) {
                const int32_t c = nd.order[0];
                if (!trees[k].nodes[static_cast<size_t>(c)].pruned) {
                  probes[v] = trees[k].nodes[static_cast<size_t>(c)].token;
                }
              }
            }
            if (linear_chain) {
              ver_gpu_temp[k] = 1;
              vin[k].want_logits = false;
              vin[k].temp_inv = 1.0f / cfgs[k].temperature;
              vin[k].temp_probe_toks = std::move(probes);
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
          for (size_t k = 0; k < wb; ++k) {
            if (ver_gpu_shaped[k] || ver_gpu_temp[k]) {
              ver_gpu_shaped[k] = 0;
              ver_gpu_temp[k] = 0;
              ver_topk[k] = 0;
              vin[k].want_logits = true;
              vin[k].top_k = 0;
              vin[k].temp_inv = 0.0f;
              vin[k].temp_probe_toks.clear();
              vin[k].shapes.clear();
            }
          }
        }

        std::vector<ChainVerifyOut> vout;
        const double t_ver0 = now_sec();
        st_dirty = true;
        try {
          eng_->verify_chains(vin, vout);
        } catch (const DeviceFaultError&) {
          throw;
        } catch (const ResourceExhaustedError&) {
          throw;
        } catch (const RequestError&) {
          throw;
        } catch (const std::bad_alloc& e) {
          fail_resource(-1, "mistral5 verify_chains host out of memory: {}", e.what());
        } catch (const std::runtime_error& e) {
          rethrow_m5_classified_error(-1, "verify_chains", e);
        }
        const double t_ver_ms = (now_sec() - t_ver0) * 1e3;
        if (offload_spec_enabled_ && wb == 1 && wave_slots[0] >= 0 &&
            static_cast<size_t>(wave_slots[0]) < slot_spec_pol_.size()) {
          slot_spec_pol_[static_cast<size_t>(wave_slots[0])].observe_step_timing(
              static_cast<int>(vin[0].tokens.size()), t_ver_ms, mtp_draft_ms[0], mtp_steps_run[0]);
        }

        // Verify each tree and build commits
        std::vector<ChainCommitIn> commits(wb);
        for (size_t k = 0; k < wb; ++k) {
          auto& it = items[spec_idx[w0 + k]];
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
                  if (vo.argmax[vi] < 0) fail_request(-1, "sampler: every token is masked");
                  pd[vi] = spec::point_mass(vo.argmax[vi]);
                } else {
                  pd[vi] = make_dist_from_topk(vo.topk[vi], cfgs[k]);
                }
                return pd[vi];
              }, decs[k]);
            } else if (ver_gpu_temp[k] && !vo.temp_probe_prob.empty()) {
              // Exact GPU-accelerated pure-temperature verification (100% lossless, identical Philox stream!):
              // Uses exact full-vocab p_v(d_v) from GPU for all accepted nodes, and copies ONLY the 1 stop/bonus row!
              int32_t v = 0;
              for (;;) {
                const auto& nv = t.nodes[static_cast<size_t>(v)];
                const int32_t pos = t.root_pos + nv.depth + 1;
                int32_t accepted = -1, tries = 0;
                spec::Dist q;
                if (nv.kind == spec::ProposalMode::Sampled && !nv.order.empty()) q = t.arena.load(nv.qref);
                if (!nv.order.empty()) {
                  const int32_t c = nv.order[0];
                  const auto& nc = t.nodes[static_cast<size_t>(c)];
                  if (!nc.pruned) {
                    const double px = vo.temp_probe_prob[static_cast<size_t>(v)];
                    double a;
                    if (nv.kind == spec::ProposalMode::Deterministic) {
                      a = px;
                    } else {
                      const double qx = q.prob(nc.token);
                      if (qx <= 0.0) fail("spec: sampled draft {} has q' = 0", nc.token);
                      a = std::min(1.0, px / qx);
                    }
                    const bool ok = a >= 1.0 ? true : (a <= 0.0 ? false : decs[k].coin(a, pos, nv.id, 0));
                    if (ok) {
                      accepted = c;
                    } else {
                      tries = 1;
                    }
                  }
                }
                if (accepted >= 0) {
                  ar.path.push_back(accepted);
                  ar.tokens.push_back(t.nodes[static_cast<size_t>(accepted)].token);
                  v = accepted;
                  continue;
                }
                // Stop node (first rejection or bonus leaf): fetch ONLY this 1 row via pinned D2H + 8-thread parallel exp!
                std::vector<float> z_one;
                eng_->fetch_last_verify_row_logits(static_cast<int>(k), v, z_one);
                const int32_t n_v = info_.n_vocab;
                const float inv_t = 1.0f / cfgs[k].temperature;
                const double gmax = vo.temp_row_max[static_cast<size_t>(v)];
                constexpr int kChunks = 8;
                const int32_t chunk_sz = (n_v + kChunks - 1) / kChunks;
                std::vector<double> probs_all(static_cast<size_t>(n_v), 0.0);
                std::array<double, kChunks> csums{};
                std::array<int, kChunks> c_has_nonfin{};
                verify_dist_pool().run(kChunks, [&](int ci) {
                  const int32_t t0 = ci * chunk_sz;
                  const int32_t t1 = std::min(n_v, t0 + chunk_sz);
                  double s_loc = 0.0;
                  int nf = 0;
                  for (int32_t ti = t0; ti < t1; ++ti) {
                    const float zt = z_one[static_cast<size_t>(ti)];
                    if (std::isfinite(zt)) {
                      const double e = std::exp(static_cast<double>(zt * inv_t) - gmax);
                      probs_all[static_cast<size_t>(ti)] = e;
                      s_loc += e;
                    } else {
                      nf = 1;
                    }
                  }
                  csums[static_cast<size_t>(ci)] = s_loc;
                  c_has_nonfin[static_cast<size_t>(ci)] = nf;
                });
                double total_s = 0.0;
                bool any_nonfin = false;
                for (int ci = 0; ci < kChunks; ++ci) {
                  total_s += csums[static_cast<size_t>(ci)];
                  if (c_has_nonfin[static_cast<size_t>(ci)]) any_nonfin = true;
                }
                spec::Dist p;
                if (!any_nonfin && total_s > 0.0) {
                  const double inv_s = 1.0 / total_s;
                  p.tok.resize(static_cast<size_t>(n_v));
                  p.p.resize(static_cast<size_t>(n_v));
                  verify_dist_pool().run(kChunks, [&](int ci) {
                    const int32_t t0 = ci * chunk_sz;
                    const int32_t t1 = std::min(n_v, t0 + chunk_sz);
                    for (int32_t ti = t0; ti < t1; ++ti) {
                      p.tok[static_cast<size_t>(ti)] = ti;
                      p.p[static_cast<size_t>(ti)] = probs_all[static_cast<size_t>(ti)] * inv_s;
                    }
                  });
                } else {
                  spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                  p = spec::make_dist(z_one.data(), n_v, cfgs[k], s);
                }
                if (tries > 0) {
                  const int32_t c = nv.order[0];
                  const auto& nc = t.nodes[static_cast<size_t>(c)];
                  p = (nv.kind == spec::ProposalMode::Deterministic) ? spec::remove_token(p, nc.token)
                                                                     : spec::residual(p, q);
                  if (p.empty()) fail("spec: empty residual after a rejection of positive probability");
                }
                const int32_t ix = decs[k].pick(p, pos, nv.id, tries, spec::Draw::Residual);
                ar.tokens.push_back(p.tok[static_cast<size_t>(ix)]);
                ar.final_from_residual = tries > 0;
                ar.rejections = tries;
                break;
              }
            } else {
              const size_t nn = t.nodes.size();
              std::vector<spec::Dist> pd(nn);
              if (nn >= 2 && !cfg_.reproducible) {
                const spec::SamplerState base_s = it.st ? *it.st : spec::SamplerState{};
                std::vector<spec::SamplerState> node_st(nn);
                for (size_t v = 0; v < nn; ++v) {
                  const spec::SamplerState& prev = (v == 0) ? base_s : node_st[static_cast<size_t>(t.nodes[v].parent)];
                  node_st[v] = spec::advance(prev, cfgs[k], t.nodes[v].token);
                }
                std::exception_ptr ep = nullptr;
                std::mutex ep_mu;
                verify_dist_pool().run(static_cast<int>(nn), [&](int vi) {
                  try {
                    const size_t vu = static_cast<size_t>(vi);
                    pd[vu] = spec::make_dist(vo.logits[vu].data(), info_.n_vocab, cfgs[k], node_st[vu]);
                  } catch (...) {
                    std::lock_guard<std::mutex> lk(ep_mu);
                    if (!ep) ep = std::current_exception();
                  }
                });
                if (ep) std::rethrow_exception(ep);
                ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                  return pd[static_cast<size_t>(v)];
                }, decs[k]);
              } else {
                ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                  spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                  for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                  pd[static_cast<size_t>(v)] =
                      spec::make_dist(vo.logits[static_cast<size_t>(v)].data(), info_.n_vocab, cfgs[k], s);
                  return pd[static_cast<size_t>(v)];
                }, decs[k]);
              }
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
            append_slot_hist(wave_slots[k], &it.root, 1);
            if (!acc_draft_toks.empty()) {
              append_slot_hist(wave_slots[k], acc_draft_toks.data(), acc_draft_toks.size());
            }

            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1 + static_cast<int>(ar.path.size());

            it.out = std::move(ar.tokens);
            it.drafted = t.draft_nodes();
            it.flags = check_eos_flags(it, it.out);
            if (!used_forced_jump[k] && !used_suffix_takeover[k] && mtp_planned_d[k] > 0 && it.drafted > 0 &&
                wave_slots[k] >= 0 && static_cast<size_t>(wave_slots[k]) < slot_p_acc_.size()) {
              const int mtp_d = std::min(it.drafted, std::max(mtp_planned_d[k], mtp_steps_run[k]));
              const int acc = std::min(static_cast<int>(ar.path.size()), mtp_d);
              const int trials = std::min(mtp_d, acc + 1);
              const double p_obs = static_cast<double>(acc) / static_cast<double>(std::max(1, trials));
              double& p_ema = slot_p_acc_[static_cast<size_t>(wave_slots[k])];
              const double alpha = (p_obs < p_ema && p_ema >= 0.90) ? 0.25 : 0.40;
              p_ema = (1.0 - alpha) * p_ema + alpha * p_obs;
              if (offload_spec_enabled_ && static_cast<size_t>(wave_slots[k]) < slot_spec_pol_.size()) {
                slot_spec_pol_[static_cast<size_t>(wave_slots[k])].observe_acceptance(
                    mtp_d, acc, std::max(0.0, cur_etau[k] - 1.0), cfgs[k].greedy());
              }
            }
          } catch (const DeviceFaultError&) {
            throw;
          } catch (const ResourceExhaustedError&) {
            throw;
          } catch (const RequestError& re) {
            append_slot_hist(wave_slots[k], &it.root, 1);
            it.error_status = re.http_status;
            it.error_msg = re.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          } catch (const std::exception& e) {
            append_slot_hist(wave_slots[k], &it.root, 1);
            it.error_status = 400;
            it.error_msg = e.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          }
        }
        st_dirty = true;
        try {
          eng_->commit_chains(commits);
        } catch (const DeviceFaultError&) {
          throw;
        } catch (const ResourceExhaustedError&) {
          throw;
        } catch (const RequestError&) {
          throw;
        } catch (const std::bad_alloc& e) {
          fail_resource(-1, "mistral5 commit_chains host out of memory: {}", e.what());
        } catch (const std::runtime_error& e) {
          rethrow_m5_classified_error(-1, "commit_chains", e);
        }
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
    if (!eng_) return -1;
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
    if (!eng_) return false;
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(id, slot);
    if (ok) {
      if (slot >= 0 && static_cast<size_t>(slot) < slot_p_acc_.size()) {
        slot_p_acc_[static_cast<size_t>(slot)] = 0.90;
        slot_probe_skip_[static_cast<size_t>(slot)] = 0u;
        if (static_cast<size_t>(slot) < slot_spec_pol_.size()) {
          slot_spec_pol_[static_cast<size_t>(slot)].reset_request();
        }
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
    if (eng_) eng_->drop_snapshot(id);
  }

  int snapshot_position(serve::SnapshotId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_ ? eng_->snapshot_position(id) : -1;
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(stat_mu_);
    return cached_st_;
  }

  bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    if (!eng_) fail("mistral5: backend is sleeping");
    // The engine publishes prefill stats before copying the embedding output.
    st_dirty = true;
    try {
      eng_->embed(tokens, out);
    } catch (const DeviceFaultError&) {
      throw;
    } catch (const ResourceExhaustedError&) {
      throw;
    } catch (const RequestError&) {
      throw;
    } catch (const std::bad_alloc& e) {
      fail_resource(-1, "mistral5 embed host out of memory: {}", e.what());
    } catch (const std::runtime_error& e) {
      rethrow_m5_classified_error(-1, "embed", e);
    }
    sync_cached_stats_locked();
    st_dirty = false;
    return true;
  }

  bool sleep() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (vision_enc_) vision_enc_->unload_weights();
    if (!eng_) return true;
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
    if (eng_) return true;
    eng_ = std::make_unique<Mistral5Engine>(*mf_, mb_, cfg_);
    publish_engine_state_locked();
    return true;
  }

  bool sleeping() const override {
    return sleeping_.load(std::memory_order_acquire);
  }

  std::string status_json() const override {
    if (sleeping_.load(std::memory_order_acquire)) {
      return "{\"arch\":\"mistral5\",\"sleeping\":true}";
    }
    EngineStats es{};
    CachedEngineInfo ei{};
    {
      std::lock_guard<std::mutex> lk(stat_mu_);
      if (sleeping_.load(std::memory_order_relaxed)) {
        return "{\"arch\":\"mistral5\",\"sleeping\":true}";
      }
      es = cached_es_;
      ei = cached_ei_;
    }
    const double etau = es.mtp_windows > 0
                            ? 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_windows)
                            : 1.0;
    return std::format(
        "{{\"arch\":\"mistral5\",\"world\":{},\"p2p\":{},\"offloading\":{},\"expert_residency\":{:.4f},"
        "\"mtp\":{},\"mtp_depth\":{},\"mtp_etau\":{:.3f},\"prefill_tokens\":{},\"decode_tokens\":{}}}",
        info_.tp_ep ? ei.world_size : 1,
        ei.p2p_nvlink ? "true" : "false",
        info_.offloading ? "true" : "false",
        info_.expert_residency,
        info_.drafter ? "true" : "false",
        ei.mtp_depth,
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

  // Caller holds mu_ (or is the constructor). Publishes one complete awake generation.
  void publish_engine_state_locked() noexcept {
    if (!eng_) return;
    const EngineInfo& engine_info = eng_->info();
    CachedEngineInfo new_ei{};
    new_ei.world_size = engine_info.world_size;
    new_ei.p2p_nvlink = engine_info.p2p_nvlink;
    new_ei.mtp_depth = engine_info.mtp_depth;
    const EngineStats new_es = eng_->stats();
    std::lock_guard<std::mutex> lk(stat_mu_);
    cached_ei_ = new_ei;
    cached_st_ = st_;
    cached_es_ = new_es;
    sleeping_.store(false, std::memory_order_release);
  }

  struct StatsSyncGuard {
    Mistral5GpuBackend& self;
    bool& dirty;
    StatsSyncGuard(Mistral5GpuBackend& s, bool& d) noexcept : self(s), dirty(d) {}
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

  int adaptive_offload_depth(int slot, int max_d, bool allow_zero) {
    static const bool adaptive_on = [] {
      const char* s = std::getenv("VX_M5_ADAPTIVE_DEPTH");
      return !s || !*s || std::atoi(s) != 0;
    }();
    const int base_d = std::min(max_d, std::max(1, base_mtp_depth_));
    if (!adaptive_on || cfg_.reproducible || cfg_.draft_depth_explicit || max_d < 1) {
      return base_d;
    }
    const bool valid_slot = (slot >= 0 && static_cast<size_t>(slot) < slot_p_acc_.size());
    const double p = valid_slot ? std::clamp(slot_p_acc_[static_cast<size_t>(slot)], 0.05, 0.99) : 0.90;
    if (!info_.offloading || info_.expert_residency >= 0.88) {
      // High-VRAM / resident GPUs: keep base depth on normal streams and ramp up to 4..7 (R<=8 1-pass dp4a) on ultra-high confidence!
      if (max_d > base_d && p >= 0.95) return max_d;
      if (max_d > base_d && p >= 0.91) return std::min(max_d, 5);
      if (max_d > base_d && p >= 0.86) return std::min(max_d, 4);
      return base_d;
    }
    // Smooth offload depth selector (bounded up to R=8 1-pass dp4a<8> when p>=0.96):
    // - Ultra-low residency (< 0.45, e.g., 422B): c = 0.48*(1-res), d^0.80, may drop to d=0 on prose
    // - Partial residency (0.45..0.88, e.g., Nano-95B on 32GB): c = 0.82*(1-res), d^0.95, floor d>=1
    //   (real-silicon 5090 curve: d=1 on prose/T=0.7 [+12..25%], d=2 on medium code, d=3..5 on high-p code/JSON!).
    const bool partial_res = (info_.expert_residency >= 0.45);
    const double c = (partial_res ? 0.82 : 0.48) * std::clamp(1.0 - info_.expert_residency, 0.0, 1.0);
    const double d_exp = partial_res ? 0.95 : 0.80;
    const bool eff_allow_zero = allow_zero && !partial_res;
    int best_d = eff_allow_zero ? 0 : 1;
    double best_score = eff_allow_zero ? 1.0 : -1.0;
    double etau = 1.0;
    double p_pow = 1.0;
    for (int d = 1; d <= max_d; ++d) {
      p_pow *= p;
      etau += p_pow;
      const double score = etau / (1.0 + c * std::pow(static_cast<double>(d), d_exp));
      if (score > best_score) {
        best_score = score;
        best_d = d;
      }
    }
    if (best_d == 0) {
      if (valid_slot) {
        uint8_t& sk = slot_probe_skip_[static_cast<size_t>(slot)];
        if (sk >= 4u) {
          sk = 0u;
          return 1;  // Periodic 1-token lossless probe so transitions back to code/JSON recover d=2..5 immediately
        }
        ++sk;
      }
      return 0;
    }
    if (valid_slot) slot_probe_skip_[static_cast<size_t>(slot)] = 0u;
    return best_d;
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

  spec::OffloadSpecConfig make_offload_spec_cfg() const {
    spec::OffloadSpecConfig c{};
    c.num_experts = (eng_ && eng_->info().num_experts > 0) ? eng_->info().num_experts : 512;
    c.experts_per_tok = (eng_ && eng_->info().experts_per_tok > 0) ? eng_->info().experts_per_tok : 8;
    c.vram_residency = info_.expert_residency;
    c.fixed_cost_frac = 0.24;
    // Calibrated to Pack #5J hybrid CPU+GPU 5090 telemetry: effective verify slope ~0.25 on 422B (7% VRAM).
    c.cold_slope_scale = (info_.expert_residency < 0.25) ? 0.36 : 0.48;
    c.draft_base_rel = 0.0;
    c.draft_step_rel = (eng_ && eng_->info().draft_lm_enabled) ? 0.032 : 0.065;
    c.probe_interval = 6;
    c.enabled = offload_spec_enabled_;
    return c;
  }

  const gguf::ModelFiles* mf_ = nullptr;
  model::ModelBinding mb_;
  Mistral5Config cfg_;
  std::unique_ptr<Mistral5Engine> eng_;
  std::shared_ptr<vision::VisionEncoder> vision_enc_;
  serve::BackendInfo info_;
  int base_mtp_depth_ = 0;
  bool gpu_topk_enabled_ = true;
  bool offload_spec_enabled_ = false;
  std::vector<uint8_t> protected_tokens_;
  std::vector<double> slot_p_acc_;
  std::vector<uint8_t> slot_probe_skip_;
  std::vector<spec::OffloadSpecPolicy> slot_spec_pol_;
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
    int mtp_depth = 0;
  } cached_ei_{};
  std::atomic<bool> sleeping_{false};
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
                                    bool use_spec,
                                    bool keep_logits,
                                    const std::vector<int32_t>* stop_ids,
                                    std::vector<int32_t>* out_tokens,
                                    std::vector<std::vector<float>>* out_logits) {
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

  const EngineInfo& ei = eng.info();
  const int max_ctx = ei.max_context;
  spec::OffloadSpecConfig run_os_cfg{};
  run_os_cfg.num_experts = (ei.num_experts > 0) ? ei.num_experts : 512;
  run_os_cfg.experts_per_tok = (ei.experts_per_tok > 0) ? ei.experts_per_tok : 8;
  run_os_cfg.vram_residency = ei.expert_residency;
  run_os_cfg.fixed_cost_frac = 0.24;
  run_os_cfg.cold_slope_scale = (ei.expert_residency < 0.25) ? 0.36 : 0.48;
  run_os_cfg.draft_base_rel = 0.0;
  run_os_cfg.draft_step_rel = ei.draft_lm_enabled ? 0.032 : 0.065;
  run_os_cfg.probe_interval = 6;
  {
    const char* os_env = std::getenv("VX_M5_OFFLOAD_SPEC");
    bool env_on = true;
    if (os_env && *os_env) {
      std::string s(os_env);
      for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (s == "0" || s == "off" || s == "false") env_on = false;
    }
    run_os_cfg.enabled = env_on && ei.offloading && (ei.expert_residency < 0.88);
  }
  spec::OffloadSpecPolicy run_pol(run_os_cfg);
  const int max_ver_cap = std::max(1, eng.max_verify_chain_len() - 1);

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
    const int avail_d = std::min(rem_gen - 1, rem_ctx - 1);
    bool do_spec = use_spec && !keep_logits && eng.can_draft(sl) && avail_d >= 1;
    int plan_d = 0;
    if (do_spec) {
      const int max_d_here = run_pol.is_offload_active()
                                 ? std::min({max_ver_cap, avail_d, std::max(ei.mtp_depth, 6)})
                                 : std::min({ei.mtp_depth, avail_d});
      plan_d = run_pol.is_offload_active()
                   ? run_pol.recommend_initial_depth(max_d_here, /*allow_zero=*/true, /*include_draft_base=*/false)
                   : max_d_here;
      if (plan_d <= 0) do_spec = false;
    }
    if (do_spec) {
      const int dyn_cap = run_pol.is_offload_active()
                              ? std::min({max_ver_cap, avail_d, std::max(plan_d, 6)})
                              : plan_d;
      std::vector<int32_t> chain{next_tok};
      chain.reserve(static_cast<size_t>(dyn_cap + 1));
      int32_t cur = next_tok;
      double cur_etau = 1.0;
      double cur_surv = 1.0;
      double draft_ms = 0.0;
      int steps_run = 0;
      for (int step = 0; step < dyn_cap; ++step) {
        std::vector<std::vector<float>> dl;
        std::vector<int32_t> da;
        std::vector<float> dc;
        const double td0 = now_sec();
        eng.mtp_draft_batch({sl}, {cur}, step == 0, false, dl, da,
                            run_pol.is_offload_active() ? &dc : nullptr);
        draft_ms += (now_sec() - td0) * 1e3;
        ++steps_run;
        if (run_pol.is_offload_active()) {
          const double p_raw = dc.empty() ? 0.85 : static_cast<double>(dc[0]);
          const spec::ChainStepDecision dec = run_pol.eval_chain_step(
              step + 1, cur_etau, cur_surv, p_raw, dyn_cap, /*is_greedy=*/true, 0.0, /*allow_drop_to_ar=*/true);
          if (dec.action == spec::ChainStepAction::DropLastAndStop) {
            if (step == 0) run_pol.observe_draft_abort(p_raw, true, 0.0);
            break;
          }
          cur_surv = std::clamp(cur_surv * run_pol.calibrated_token_prob(p_raw, true, 0.0), 0.0, 1.0);
          cur_etau = dec.cur_etau;
          cur = da[0];
          chain.push_back(cur);
          if (dec.action == spec::ChainStepAction::StopKeep) break;
        } else {
          cur = da[0];
          chain.push_back(cur);
        }
      }
      const int drafted_d = static_cast<int>(chain.size()) - 1;
      std::vector<ChainVerifyOut> vo;
      const double tv0 = now_sec();
      eng.verify_chains({ChainVerifyIn{sl, chain, false, 0, {}}}, vo);
      const double ver_ms = (now_sec() - tv0) * 1e3;
      if (run_pol.is_offload_active()) {
        run_pol.observe_step_timing(static_cast<int>(chain.size()), ver_ms, draft_ms, steps_run);
      }
      int n_acc_drafts = 0;
      for (int step = 0; step < drafted_d; ++step) {
        if (vo[0].argmax[static_cast<size_t>(step)] == chain[static_cast<size_t>(step + 1)]) {
          ++n_acc_drafts;
        } else {
          break;
        }
      }
      if (run_pol.is_offload_active() && drafted_d > 0) {
        run_pol.observe_acceptance(drafted_d, n_acc_drafts, std::max(0.0, cur_etau - 1.0), true);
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
        const double tar0 = now_sec();
        eng.decode_batch({StepRowIn{sl, next_tok, keep_logits, 0, {}}}, so);
        const double tar_ms = (now_sec() - tar0) * 1e3;
        if (run_pol.is_offload_active()) run_pol.observe_step_timing(1, tar_ms);
        next_tok = so.argmax[0];
        if (keep_logits && out_logits) out_logits->push_back(std::move(so.logits[0]));
      }
    }
  }
  res.gen_sec = now_sec() - tg0;
  return res;
}

// Runtime dispatch between primary FITQ1/Ampere/Ada/Blackwell/Pixtral/Hetero Mistral 5 engine (`vx::mistral5`)
// and Volta/VTQ/VTQ_NM/RemoteAux/1-Graph-MTP/DFlash2/DMTP/LoRA modular engine (`vx::mistral5::vtq_mod`).
bool should_use_vtq_mod_engine(const gguf::ModelFiles& mf, const Opt& opt) {
  bool has_up_exps = false;
  bool has_dn_exps = false;
  bool all_routed_vtq = true;
  bool has_ragged_exp_ff = false;
  if (!mf.is_fitq()) {
    for (const auto* t : mf.tensors()) {
      if (!t) continue;
      const std::string_view nm = t->name;
      if (nm.find("ffn_up_exps") != std::string_view::npos) {
        has_up_exps = true;
        if (!quant::vtq::is_vtq(static_cast<int>(t->type))) all_routed_vtq = false;
      } else if (nm.find("ffn_down_exps") != std::string_view::npos) {
        has_dn_exps = true;
        if (!quant::vtq::is_vtq(static_cast<int>(t->type))) all_routed_vtq = false;
      } else if (nm.find("ffn_exp_ff") != std::string_view::npos) {
        has_ragged_exp_ff = true;
      }
    }
  }
  const bool has_vtq_routed_experts = !mf.is_fitq() && has_up_exps && has_dn_exps && all_routed_vtq;
  int primary_cc_major = 0;
  if (has_vtq_routed_experts) {
    Opt norm = opt;
    plan::normalize_cli_gpu_selection_opts(norm);
    const std::vector<int> devs = parse_device_list(norm, /*probe_devices=*/true);
    if (!devs.empty()) {
      probe::Result pr;
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
      for (const auto& g : pr.gpus) {
        if (g.index == devs[0] && g.error.empty()) {
          primary_cc_major = g.cc_major;
          break;
        }
      }
    }
  }
  return m5_select_vtq_mod_engine(has_vtq_routed_experts, vision::has_vision_tensors(mf),
                                  has_ragged_exp_ff, primary_cc_major, opt);
}

}  // namespace

bool m5_has_active_external_mmproj(const std::map<std::string, std::string>& o, bool* is_explicit_out) {
  if (is_explicit_out) *is_explicit_out = false;
  if (flag_on(o, "no-vision")) return false;
  const bool is_auto = flag_on(o, "mmproj-auto");
  const std::string opt_mm = has_opt(o, "mmproj") ? get_opt(o, "mmproj") : std::string{};
  if (!opt_mm.empty() && !is_auto) {
    if (vision::is_vision_disabled(false, opt_mm)) return false;
    if (is_explicit_out) *is_explicit_out = true;
    return true;
  }
  if (const auto env_mm = platform::env_utf8("VX_MMPROJ"); env_mm && !env_mm->empty()) {
    if (vision::is_vision_disabled(false, *env_mm)) return false;
    if (is_explicit_out) *is_explicit_out = true;
    return true;
  }
  if (!opt_mm.empty() && is_auto && !flag_on(o, "no-external-mmproj")) {
    return !vision::is_vision_disabled(false, opt_mm);
  }
  return false;
}

bool m5_select_vtq_mod_engine(bool has_vtq_routed_experts, bool has_embedded_vision, bool has_ragged_exp_ff,
                              int primary_cc_major, const std::map<std::string, std::string>& opt) {
  const bool want_lora = has_opt(opt, "lora");
  const bool want_remote_aux =
      has_opt(opt, "remote-aux") || (std::getenv("VX_M5_REMOTE_AUX") && *std::getenv("VX_M5_REMOTE_AUX"));
  auto eq_ci_opt = [](std::string s) {
    s = cli::trim_ascii(s);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
  };
  const std::string par_low = has_opt(opt, "parallel") ? eq_ci_opt(opt.at("parallel")) : std::string();
  const std::string pp_env_low =
      (std::getenv("VX_M5_PP") && *std::getenv("VX_M5_PP")) ? eq_ci_opt(std::getenv("VX_M5_PP")) : std::string();
  const bool want_pp =
      has_opt(opt, "pp-peer") ||
      (std::getenv("VX_M5_PP_PEER") && *std::getenv("VX_M5_PP_PEER")) ||
      par_low == "pp" || par_low == "pp-pure" ||
      pp_env_low == "1" || pp_env_low == "true" || pp_env_low == "on" || pp_env_low == "pure";
  const bool want_dflash2 =
      (std::getenv("VX_DFLASH2_MODEL") && *std::getenv("VX_DFLASH2_MODEL")) ||
      (std::getenv("VX_DFLASH2_TAP_DIR") && *std::getenv("VX_DFLASH2_TAP_DIR"));

  bool explicit_mm = false;
  const bool want_ext_mm = m5_has_active_external_mmproj(opt, &explicit_mm);

  if ((want_lora || want_remote_aux || want_pp) && !has_vtq_routed_experts) {
    fail("mistral5: {} requires a VTQ-quantized Mistral 5 GGUF (routed ffn_up_exps/ffn_down_exps in VTQ format); "
         "non-VTQ/FITQ models are not supported by vtq_mod",
         want_lora ? "--lora" : (want_remote_aux ? "--remote-aux" : "--pp-peer / PP mode"));
  }

  if (const char* env = std::getenv("VX_M5_ENGINE"); env && *env) {
    std::string low(cli::trim_ascii(env));
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "vtq" || low == "volta" || low == "vtq_mod" || low == "mod") {
      if (!has_vtq_routed_experts) {
        fail("mistral5: VX_M5_ENGINE='{}' requires a VTQ-quantized Mistral 5 GGUF "
             "(routed ffn_up_exps/ffn_down_exps in VTQ format)",
             env);
      }
      if (explicit_mm) {
        fail("mistral5: external --mmproj / VX_MMPROJ is not supported with VX_M5_ENGINE='{}' "
             "(vtq_mod has no vision encoder; use primary mistral5 engine or disable --mmproj)",
             env);
      }
      return true;
    }
    if (low == "ampere" || low == "fitq" || low == "primary" || low == "blackwell" || low == "ada") return false;
  }

  // vtq_mod strictly requires VTQ routed experts; never route FITQ or non-VTQ GGUF models there.
  if (!has_vtq_routed_experts) return false;

  // 40GbE RemoteAux, Hybrid TP x PP, LoRA adapters, and DFlash2/DMTP Mistral 5 features live in vtq_mod.
  if (want_lora || want_remote_aux || want_pp || want_dflash2) {
    if (explicit_mm) {
      fail("mistral5: external --mmproj / VX_MMPROJ is not supported with vtq_mod features "
           "(--lora, --remote-aux, --pp-peer / PP mode, or DFlash2)");
    }
    return true;
  }

  if (primary_cc_major > 0 && primary_cc_major < 12) {
    if (want_ext_mm) {
      if (has_ragged_exp_ff) {
        if (explicit_mm) {
          fail("mistral5: external --mmproj / VX_MMPROJ is not supported with ragged-FFN VTQ models on sm_<120 "
               "(vtq_mod has no vision encoder and primary engine requires uniform expert FFN for VTQ)");
        }
        return true;
      }
      return false;
    }
    // Route all non-Blackwell (Volta sm_70 / Turing sm_75 / Ampere sm_80/86 / Ada sm_89, cc_major < 12) VTQ GGUFs
    // (without Pixtral vision) to vtq_mod, which natively supports ragged & uniform VTQ 1.0 + sm_70/75/80+ MMA kernels.
    // Keep Blackwell sm_12x VTQ models on primary vx::mistral5 so bw_mistral5_sm120 executes.
    if (!has_embedded_vision) return true;
  }
  return false;
}

Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label,
                                     bool probe_devices) {
  Opt norm = o;
  plan::normalize_cli_gpu_selection_opts(norm);

  // Reuse canonical --mode / --opt-in / --disable / --reproducible parser & shared Mistral 5 CLI validator.
  const kern::Selection sel = serve::build_serve_selection(norm);
  plan::validate_mistral5_cli_opts(norm, sel);

  Mistral5Config c;
  c.devices = parse_device_list(norm, probe_devices);
  c.max_requests = has_opt(norm, "max-requests") ? cli::parse_strict_int(get_opt(norm, "max-requests"), "--max-requests")
                   : (has_opt(norm, "slots") ? cli::parse_strict_int(get_opt(norm, "slots"), "--slots") : default_slots);
  if (c.max_requests < 1 || c.max_requests > 4096) {
    fail("mistral5: --max-requests {}: expected in [1, 4096]", c.max_requests);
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
    c.max_context = choose_mistral5_auto_ctx(min_avail, min_phys, std::max<size_t>(1, c.devices.size()), c.max_requests, 0);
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
    c.vram_margin_explicit = true;
  }
  // The vision encoder allocates its scratch per image on the first device, after experts have filled the VRAM budget.
  if (m5_has_active_external_mmproj(norm)) {
    c.vision_reserve_mb = 640;
    if (const auto e = platform::env_utf8("VX_M5_VISION_RESERVE_MB"); e && !e->empty()) {
      c.vision_reserve_mb = cli::parse_strict_int(*e, "VX_M5_VISION_RESERVE_MB");
      if (c.vision_reserve_mb < 0 || c.vision_reserve_mb > 65536) {
        fail("mistral5: VX_M5_VISION_RESERVE_MB={}: expected in [0, 65536]", c.vision_reserve_mb);
      }
    }
  }
  if (has_opt(norm, "load-threads")) {
    c.load_threads = cli::parse_strict_int(get_opt(norm, "load-threads"), "--load-threads");
    if (c.load_threads < 0) fail("mistral5: --load-threads {}: expected >= 0", c.load_threads);
  }
  if (has_opt(norm, "drafter")) c.drafter_path = get_opt(norm, "drafter");
  else if (has_opt(norm, "mtp")) c.drafter_path = get_opt(norm, "mtp");
  else if (const auto env_dr = platform::env_utf8("VX_DRAFTER"); env_dr && !env_dr->empty()) c.drafter_path = *env_dr;

  // Reuse canonical --draft parser (supports "auto" and non-negative integer; rejects invalid tokens).
  c.draft_depth = default_draft_depth;
  if (has_opt(norm, "draft")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, std::max(11, default_draft_depth));
      c.draft_depth_explicit = true;
    }
  } else if (has_opt(norm, "draft-depth")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft-depth"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, std::max(11, default_draft_depth));
      c.draft_depth_explicit = true;
    }
  }
  const bool no_draft = flag_on(norm, "no-spec") || flag_on(norm, "no-mtp") || flag_on(norm, "no-drafter");
  if (no_draft || c.draft_depth == 0) {
    c.draft_depth = 0;
    if (no_draft) c.drafter_path = "none";
  }

  // Resolve mode flags & labels from already-validated Selection `sel`.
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
    std::string kv_low(cli::trim_ascii(kv_raw));
    for (char& ch : kv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (!kv_low.empty() && kv_low != "auto") {
      cli_kv = parse_kv_mode(kv_low);
      if (!cli_kv.has_value()) {
        fail("mistral5: unknown --kv mode '{}' (supported: f16, k32, f32, k16v8, i8, k8v4, q4, auto)", kv_raw);
      }
      plan::validate_arch_kv_mode(model::ArchKind::Mistral5, *cli_kv, "mistral5");
      cli_kv_was_set = true;
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  plan::validate_arch_kv_mode(model::ArchKind::Mistral5, rkv.mode, "mistral5");
  c.kv_mode = rkv.mode;
  c.kv_ram_policy = plan::resolve_cli_kv_ram(norm);
  c.kv_ram = (c.kv_ram_policy == KvRamPolicy::ForceOn);

  c.timing = flag_on(norm, "timing");
  c.trace_layers = flag_on(norm, "trace");
  return c;
}

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes) {
  if (should_use_vtq_mod_engine(mf, opt)) {
    return vtq_mod::make_gpu_backend(mf, mb, opt, notes);
  }
  return std::make_unique<Mistral5GpuBackend>(mf, mb, opt, notes);
}

int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt) {
  if (should_use_vtq_mod_engine(mf, opt)) {
    return vtq_mod::run_cli_kcheck(mf, mb, opt);
  }
  Mistral5Config c = config_from_opts(opt, 2, 1024, 0);
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());
  return eng.run_kcheck();
}

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  if (should_use_vtq_mod_engine(mf, opt)) {
    return vtq_mod::run_cli_run(mf, mb, opt);
  }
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
    for (auto& cp : serve::load_cli_prompt_file(f, &mf, has_opt(opt, "raw"), has_opt(opt, "think"),
                                                mb.hp.effective_vocab(), /*is_mistral5=*/true, /*is_gemma4=*/false)) {
      Seq s;
      s.name = std::move(cp.name);
      s.prompt = std::move(cp.tokens);
      if (s.prompt.empty()) fail("mistral5: prompt '{}' has no tokens", f);
      longest = std::max(longest, s.prompt.size());
      seqs.push_back(std::move(s));
    }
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
  const int default_draft = keep ? 0 : (mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3);
  const int default_slots =
      max_active != SIZE_MAX ? static_cast<int>(max_active) : std::max<int>(2, static_cast<int>(seqs.size()));
  const int default_ctx = static_cast<int>(longest) + std::max({gen, bench_n, 256}) + 64;

  Mistral5Config c = config_from_opts(opt, default_slots, default_ctx, default_draft);
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool use_spec = eng.info().has_mtp && c.draft_depth > 0 && !keep;
  const double t_all0 = now_sec();
  double gen_sec = 0.0;
  size_t gen_toks = 0;

  const bool skip_gen_loop = has_bench && gen == 0 && !keep && !has_opt(opt, "tokens-out");
  if (!skip_gen_loop) {
    const std::vector<int32_t>* stops_ptr = stop_ids.empty() ? nullptr : &stop_ids;
    for (auto& sq : seqs) {
      const DecodeSeqResult dr =
          run_decode_sequence(eng, sq.prompt, gen, use_spec, keep, stops_ptr, &sq.gen, keep ? &sq.logits : nullptr);
      gen_sec += dr.gen_sec;
      gen_toks += sq.gen.size();
    }
  }

  const double total_sec = now_sec() - t_all0;
  const EngineStats es = eng.stats();
  std::printf("run: %zu prompt(s), %.2f s; generation %zu tokens in %.3f s = %.2f tok/s",
              seqs.size(), total_sec, gen_toks, gen_sec, gen_sec > 0.0 ? gen_toks / gen_sec : 0.0);
  if (es.mtp_windows > 0) {
    const double etau = 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_windows);
    std::printf(" (MTP depth=%d E[tau]=%.2f accept=%llu/%llu)",
                eng.info().mtp_depth, etau,
                static_cast<unsigned long long>(es.mtp_accepted),
                static_cast<unsigned long long>(es.mtp_drafted));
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
      const DecodeSeqResult br =
          run_decode_sequence(eng, seqs[0].prompt, bench_n, use_spec, false, nullptr, nullptr, nullptr);
      const double tps = br.gen_sec > 0.0 ? static_cast<double>(br.produced) / br.gen_sec : 0.0;
      best_tps = std::max(best_tps, tps);
      const EngineStats bes = eng.stats();
      std::printf("bench #%d: %d tok in %.3f s = %.2f tok/s", rep, br.produced, br.gen_sec, tps);
      if (bes.mtp_windows > 0) {
        std::printf(" (E[tau]=%.2f)", 1.0 + static_cast<double>(bes.mtp_accepted) / static_cast<double>(bes.mtp_windows));
      }
      std::printf("\n");
    }
    if (reps > 1) std::printf("bench best-of-%d: %.2f tok/s\n", reps, best_tps);
  }
  return fails ? 2 : 0;
}

void validate_mistral5_prefill_opts(const std::map<std::string, std::string>& opt) {
  static constexpr const char* kUnsupportedPrefillOpts[] = {
      "check-chunks", "check-together", "check-mixed", "check-window",
      "debug-layers", "kl-dump", "auto-size", "sub", "bufs",
      "workspace-gb", "idx", "attn", "logit-rows", "sel-rows", "single", "check",
  };
  for (const char* k : kUnsupportedPrefillOpts) {
    if (has_opt(opt, k)) {
      fail("mistral5 prefill: --{} is not supported on mistral5 models (supported checks: --kl-ref, --logits-out, --decode-check N)", k);
    }
  }
  if (has_opt(opt, "prompts")) {
    const auto pf = split_str(get_opt(opt, "prompts"), ',');
    if (pf.empty()) {
      fail("mistral5 prefill: --prompts must specify at least one token file");
    }
    if (has_opt(opt, "kl-ref")) {
      const bool any_json = std::any_of(pf.begin(), pf.end(), [](const std::string& p) {
        return p.size() >= 5 && (p.compare(p.size() - 5, 5, ".json") == 0 || p.compare(p.size() - 5, 5, ".JSON") == 0);
      });
      if (!any_json) {
        const auto rf = split_str(get_opt(opt, "kl-ref"), ',');
        if (rf.size() != pf.size()) {
          fail("mistral5 prefill: --kl-ref needs one file per prompt ({} ref vs {} prompt)", rf.size(), pf.size());
        }
      }
    }
  }
  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    if (tail_n < 1) {
      fail("mistral5 prefill: --decode-check {} must be >= 1", tail_n);
    }
  }
  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  const int reps = has_opt(opt, "bench") ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench")
                   : (has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : (keep ? 0 : 1));
  if (reps < 0) fail("mistral5: --bench/--reps must be >= 0, got {}", reps);
  if (reps == 0 && !keep && !has_opt(opt, "decode-check")) {
    fail("mistral5 prefill: nothing to execute (--bench 0 with no --kl-ref, --logits-out, or --decode-check)");
  }
}

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  if (should_use_vtq_mod_engine(mf, opt)) {
    return vtq_mod::run_cli_prefill(mf, mb, opt);
  }
  if (!has_opt(opt, "prompts")) {
    fail("usage: vx prefill <mistral5.gguf> --prompts FILE[,FILE..] [--bench N] [--chunk C] [options]");
  }
  validate_mistral5_prefill_opts(opt);
  const auto files = split_str(get_opt(opt, "prompts"), ',');
  if (files.empty()) {
    fail("mistral5 prefill: --prompts must specify at least one token file");
  }
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> prompt_names;
  size_t longest = 0;
  for (const auto& f : files) {
    for (auto& cp : serve::load_cli_prompt_file(f, &mf, has_opt(opt, "raw"), has_opt(opt, "think"),
                                                mb.hp.effective_vocab(), /*is_mistral5=*/true, /*is_gemma4=*/false)) {
      if (cp.tokens.empty()) fail("mistral5: prompt '{}' has no tokens", cp.name);
      longest = std::max(longest, cp.tokens.size());
      prompt_names.push_back(std::move(cp.name));
      prompts.push_back(std::move(cp.tokens));
    }
  }
  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (static_cast<size_t>(tail_n) >= prompts[i].size()) {
        fail("mistral5 prefill: --decode-check {} must be < prompt '{}' length ({})", tail_n, prompt_names[i], prompts[i].size());
      }
    }
  }

  const int default_ctx = static_cast<int>(longest) + 64;
  Mistral5Config c = config_from_opts(opt, 2, default_ctx, 0);
  if (has_opt(opt, "decode-check") && c.max_requests < 2) {
    fail("mistral5 prefill: --decode-check requires at least --slots 2 (got {})", c.max_requests);
  }
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  int fails = 0;
  int checks_expected = 0;
  int checks_executed = 0;
  if (has_opt(opt, "kl-ref")) checks_expected += static_cast<int>(prompts.size());
  if (has_opt(opt, "decode-check")) checks_expected += static_cast<int>(prompts.size());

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
        const bool ok = n == all_lg[i].size() && n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
        fails += !ok;
        ++checks_executed;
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
                  prompt_names[i].c_str(), r, prompts[i].size(), dt, tps, next_tok);
      std::fflush(stdout);
    }
    if (reps > 1) {
      std::printf("bench %s best-of-%d: %.1f tok/s\n", prompt_names[i].c_str(), reps, best_tps);
    }
  }

  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    for (size_t i = 0; i < prompts.size(); ++i) {
      const auto& p = prompts[i];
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
      ++checks_executed;
      std::printf("%s decode-check %s (tail=%d): argmax_pf=%d argmax_dec=%d KL=%.3e\n",
                  ok ? "ok  " : "FAIL", prompt_names[i].c_str(), tail_n, am1, am2, kl.kl);
      eng.close_slot(s1);
      eng.close_slot(s2);
    }
  }

  if (checks_executed != checks_expected) {
    fail("mistral5 prefill: executed {}/{} requested verification checks", checks_executed, checks_expected);
  }
  std::printf("prefill: %d failure(s)\n", fails);
  return fails ? 2 : 0;
}

void m5_host_allreduce_f16(uint16_t* const* bufs, int world, int64_t n_elems, int max_threads) {
  vtq_mod::m5_host_allreduce_f16(bufs, world, n_elems, max_threads);
}

void m5_host_allreduce_f32(float* const* bufs, int world, int64_t n_elems, int max_threads) {
  vtq_mod::m5_host_allreduce_f32(bufs, world, n_elems, max_threads);
}

int run_m5_synthetic_kcheck(int device) {
  return vtq_mod::run_m5_synthetic_kcheck(device);
}

}  // namespace vx::mistral5
