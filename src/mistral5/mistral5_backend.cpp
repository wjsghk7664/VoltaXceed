// Serving Backend (Mistral5GpuBackend) and CLI helpers (vx run / vx prefill / vx gpu-kcheck)
// for Mistral 5 / NemoChonk on Volta sm_70.
#include "mistral5/mistral5_engine.h"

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
#include "model/qwen4exp.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "serve/backend.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::mistral5 {

// Exposed in namespace vx::mistral5 (tested directly by vx-plan-fixture under VX_HAVE_CUDA).
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true);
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
    const int32_t m_sz = cfg.grammar->allowed_bits32(st.grammar_state, n_vocab, out.mask_words.data(), n_words);
    if (m_sz != n_vocab) {
      fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", m_sz, n_vocab);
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

// ---- Serving Backend wrapping Mistral5Engine ----

class Mistral5GpuBackend final : public serve::Backend {
 public:
  Mistral5GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes) {
    std::string mode_label = "default";
    cfg_ = config_from_opts(o, 4, 8192, mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3, &mode_label);
    eng_ = std::make_unique<Mistral5Engine>(mf, mb, cfg_);
    const EngineInfo& ei = eng_->info();

    info_.name = std::format("mistral5 Volta sm_70 ({} GPU{})", ei.world_size, ei.world_size > 1 ? "s TP+EP" : "");
    info_.n_vocab = ei.n_vocab;
    info_.max_slots = ei.max_requests;
    info_.max_context = ei.max_context;
    info_.max_rows = ei.max_rows;
    info_.prefill_rows = cfg_.prefill_chunk;
    gpu_topk_enabled_ = get_opt(o, "dsampler", "1") != "0";
    info_.device_sampler = gpu_topk_enabled_;
    info_.drafter = ei.has_mtp;
    info_.drafter_path = ei.drafter_path;
    info_.auto_draft_nodes = ei.has_mtp ? ei.mtp_depth : 0;
    info_.auto_draft_conf = 0.0f;
    info_.snapshots = true;
    info_.snapshot_bytes = ei.snapshot_bytes;
    info_.kv_bytes_per_token = ei.kv_bytes_per_token;
    info_.kv_mode = ei.kv_mode;
    info_.mode = mode_label;
    info_.offloading = ei.offloading;
    info_.tp_ep = ei.tp_ep;
    info_.expert_residency = ei.expert_residency;
    if (ei.kv_mode == KvMode::F16) info_.lossy.push_back("kv_fp16");

    // Populate EOS token ids (Mistral 5 Tekken: </s> = 2) and protected control/special token mask.
    protected_tokens_.assign(static_cast<size_t>(std::max<int>(0, info_.n_vocab)), 0);
    auto mark_protected = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < protected_tokens_.size()) {
        protected_tokens_[static_cast<size_t>(id)] = 1;
      }
    };
    const int32_t ctrl_limit = std::min<int32_t>(1000, info_.n_vocab);
    for (int32_t id = 0; id < ctrl_limit; ++id) mark_protected(id);
    try {
      const serve::VocabData vd = serve::load_vocab_gguf(mf);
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
    } catch (const std::exception&) {
    }
    if (info_.eos.empty()) info_.eos.push_back(2);
    for (int32_t id : info_.eos) mark_protected(id);

    notes += ei.load_report;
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
    return eng_->position(slot);
  }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    for (auto& it : items) {
      if (it.tokens.empty()) continue;
      eng_->prefill(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr,
                    nullptr, false, nullptr);
      st_.prefill_tokens += it.tokens.size();
    }
    st_.prefill_ms += (now_sec() - t0) * 1e3;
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
      it.drafted = 0;
      it.relaxed = 0;
      it.flags = 0;
      it.error_status = 0;
      it.error_msg.clear();

      const int want_d = std::min({it.policy.max_nodes, it.policy.max_depth, info_.auto_draft_nodes});
      const int rem_ctx = info_.max_context - eng_->position(it.slot);
      if (want_d > 0 && rem_ctx >= want_d + 1 && eng_->can_draft(it.slot)) {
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

    // 1. Plain batched decode items
    if (!plain_idx.empty()) {
      std::vector<StepRowIn> rows;
      rows.reserve(plain_idx.size());
      std::vector<uint8_t> fast_greedy(plain_idx.size(), 0);
      std::vector<uint8_t> gpu_shaped(plain_idx.size(), 0);
      std::vector<int> row_topk(plain_idx.size(), 0);
      bool any_plain_logits = false;
      for (size_t k = 0; k < plain_idx.size(); ++k) {
        const auto& it = items[plain_idx[k]];
        const spec::SamplerConfig dflt{};
        const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
        const bool fg = is_unconstrained_greedy(cfg);
        fast_greedy[k] = fg ? 1 : 0;
        StepRowIn row{};
        row.slot = it.slot;
        row.token = it.root;
        int tk = 0;
        if (fg) {
          row.want_logits = false;
        } else if (can_use_gpu_shaped(cfg, false, false, gpu_topk_enabled_, tk)) {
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
        for (size_t k = 0; k < plain_idx.size(); ++k) {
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
      eng_->decode_batch(rows, so);
      for (size_t k = 0; k < plain_idx.size(); ++k) {
        auto& it = items[plain_idx[k]];
        const spec::SamplerConfig dflt{};
        const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
        try {
          int32_t next_tok = -1;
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
            const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
            const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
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
      st_.decode_rows += plain_idx.size();
    }

    // 2. Speculative MTP chain items (processed in waves of <= max_verify_chains)
    if (!spec_idx.empty()) {
      static const bool grammar_jump_on = [] {
        const char* s = std::getenv("VX_GRAMMAR_JUMP");
        return !s || !*s || std::atoi(s) != 0;
      }();
      const int max_wave = std::max(1, eng_->max_verify_chains());
      for (size_t w0 = 0; w0 < spec_idx.size(); w0 += static_cast<size_t>(max_wave)) {
        const size_t wb = std::min(static_cast<size_t>(max_wave), spec_idx.size() - w0);

        // Initialize per-item DraftTree & TreeBuilder (deterministic chain for greedy, sampled chain for T > 0!)
        std::vector<spec::SamplerConfig> cfgs(wb);
        std::vector<spec::PhiloxDecider> decs;
        decs.reserve(wb);
        std::vector<std::unique_ptr<spec::TreeBuilder>> builders(wb);
        std::vector<uint8_t> fast_greedy(wb, 0);
        std::vector<uint8_t> draft_gpu_shaped(wb, 0);
        std::vector<int> draft_topk(wb, 0);
        std::vector<int> wave_slots(wb);
        int max_d = 0;

        for (size_t k = 0; k < wb; ++k) {
          const auto& it = items[spec_idx[w0 + k]];
          cfgs[k] = it.cfg ? *it.cfg : spec::SamplerConfig{};
          fast_greedy[k] = is_unconstrained_greedy(cfgs[k]) ? 1 : 0;
          const bool need_q_conf = (it.policy.q_conf > 0.0f);
          int dtk = 0;
          if (!fast_greedy[k] && can_use_gpu_shaped(cfgs[k], false, need_q_conf, gpu_topk_enabled_, dtk)) {
            draft_gpu_shaped[k] = 1;
            draft_topk[k] = dtk;
          }
          wave_slots[k] = it.slot;
          decs.emplace_back(it.seed);

          spec::TreePolicy pol = it.policy;
          const int d = std::min({pol.max_nodes, pol.max_depth, info_.auto_draft_nodes});
          pol.max_nodes = d;
          pol.max_depth = d;
          pol.branch = 1;
          pol.kind = cfgs[k].greedy() ? spec::ProposalMode::Deterministic : spec::ProposalMode::Sampled;

          // Lossless Grammar Jump: when the grammar forces a deterministic literal span of >=2 (or ==d) tokens,
          // feed the forced tokens directly into TreeBuilder with ZERO MTP GPU draft calls!
          std::vector<int32_t> forced_jump;
          if (grammar_jump_on && cfgs[k].grammar != nullptr && d > 0) {
            const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
            const spec::SamplerState s_root = spec::advance(base_st, cfgs[k], it.root);
            std::vector<int32_t> fseq = cfgs[k].grammar->forced_tokens(s_root.grammar_state, d);
            if (!fseq.empty() && (static_cast<int>(fseq.size()) >= d || static_cast<int>(fseq.size()) >= 2)) {
              forced_jump = std::move(fseq);
              pol.max_nodes = static_cast<int>(forced_jump.size());
              pol.max_depth = static_cast<int>(forced_jump.size());
              pol.kind = spec::ProposalMode::Deterministic;
            }
          }

          max_d = std::max(max_d, pol.max_depth);
          builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
          for (int32_t ftok : forced_jump) {
            if (builders[k]->done() || builders[k]->want().empty()) break;
            builders[k]->feed({spec::point_mass(ftok)});
          }
        }

        // Run up to max_d batched MTP draft steps
        for (int step = 0; step < max_d; ++step) {
          std::vector<size_t> active_k;
          std::vector<int> d_slots;
          std::vector<int32_t> d_toks;
          bool any_want_lg = false;
          bool any_shaped = false;
          int batch_topk = 0;

          for (size_t k = 0; k < wb; ++k) {
            if (builders[k]->done()) continue;
            const auto& want = builders[k]->want();
            if (want.empty()) continue;
            const int32_t nid = want[0];
            active_k.push_back(k);
            d_slots.push_back(wave_slots[k]);
            d_toks.push_back(builders[k]->tree().nodes[static_cast<size_t>(nid)].token);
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
              eng_->mtp_draft_batch_shaped(d_slots, d_toks, step == 0, batch_topk, d_shapes, d_tk, d_argmax);
              for (size_t ak = 0; ak < active_k.size(); ++ak) {
                const size_t k = active_k[ak];
                spec::Dist q;
                if (fast_greedy[k] || draft_topk[k] == 0) {
                  if (d_argmax[ak] >= 0) {
                    q = spec::point_mass(d_argmax[ak]);
                  } else {
                    // Grammar masked every token on draft: stop expanding this builder cleanly; target verify reports error!
                    q = spec::Dist{};
                  }
                } else if (!d_tk[ak].ids.empty()) {
                  q = make_dist_from_topk(d_tk[ak], cfgs[k]);
                } else {
                  q = spec::Dist{};
                }
                if (q.empty()) {
                  builders[k]->feed({spec::point_mass(0)});
                } else {
                  builders[k]->feed({q});
                }
              }
              continue;
            }
            any_want_lg = true;
          }

          std::vector<std::vector<float>> d_logits;
          std::vector<int32_t> d_argmax;
          eng_->mtp_draft_batch(d_slots, d_toks, step == 0, any_want_lg, d_logits, d_argmax);

          for (size_t ak = 0; ak < active_k.size(); ++ak) {
            const size_t k = active_k[ak];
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
              q = spec::make_dist(d_logits[ak].data(), info_.n_vocab, dcfg, s);
            }
            builders[k]->feed({q});
          }
        }

        // Build target verification chains (DFS order = linear chain [0, 1, ..., d])
        std::vector<spec::DraftTree> trees(wb);
        std::vector<ChainVerifyIn> vin(wb);
        std::vector<uint8_t> ver_gpu_shaped(wb, 0);
        std::vector<int> ver_topk(wb, 0);
        bool any_vin_logits = false;
        for (size_t k = 0; k < wb; ++k) {
          trees[k] = builders[k]->take();
          vin[k].slot = wave_slots[k];
          const auto& it = items[spec_idx[w0 + k]];
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          vin[k].tokens.reserve(trees[k].nodes.size());
          for (const auto& nd : trees[k].nodes) vin[k].tokens.push_back(nd.token);
          st_.decode_rows += vin[k].tokens.size();

          int vtk = 0;
          if (fast_greedy[k] && !use_relax) {
            vin[k].want_logits = false;
          } else if (can_use_gpu_shaped(cfgs[k], use_relax, false, gpu_topk_enabled_, vtk)) {
            bool shape_ok = true;
            std::vector<LogitShapeRow> shs(trees[k].nodes.size());
            spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
            for (size_t v = 0; v < trees[k].nodes.size(); ++v) {
              s = spec::advance(s, cfgs[k], trees[k].nodes[v].token);
              try {
                build_logit_shape_row(cfgs[k], s, info_.n_vocab, shs[v]);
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
          for (size_t k = 0; k < wb; ++k) {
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
        eng_->verify_chains(vin, vout);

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

            std::vector<int32_t> acc_draft_toks;
            for (int32_t v : ar.path) acc_draft_toks.push_back(t.nodes[static_cast<size_t>(v)].token);
            commit_sampler_state(it.st, cfgs[k], it.root, acc_draft_toks);

            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1 + static_cast<int>(ar.path.size());

            it.out = std::move(ar.tokens);
            it.drafted = t.draft_nodes();
            it.flags = check_eos_flags(it, it.out);
          } catch (const RequestError& re) {
            it.error_status = re.http_status;
            it.error_msg = re.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          } catch (const std::exception& e) {
            it.error_status = 400;
            it.error_msg = e.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          }
        }
        eng_->commit_chains(commits);
      }
    }

    st_.windows += 1;
    st_.decode_ms += (now_sec() - t0) * 1e3;
    const EngineStats es = eng_->stats();
    st_.misses = es.expert_misses;
    st_.miss_bytes = es.expert_miss_bytes;
  }

  serve::SnapshotId snapshot(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const int64_t id = eng_->snapshot_slot(slot);
    if (id >= 0) {
      st_.snapshots += 1;
      st_.snapshot_ms += (now_sec() - t0) * 1e3;
    }
    return id;
  }

  bool restore(serve::SnapshotId id, int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(id, slot);
    if (ok) {
      st_.restores += 1;
      st_.restore_ms += (now_sec() - t0) * 1e3;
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

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
  }

  std::string status_json() const override {
    std::lock_guard<std::mutex> lk(mu_);
    const EngineStats es = eng_->stats();
    const double etau = es.mtp_windows > 0
                            ? 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(es.mtp_windows)
                            : 1.0;
    return std::format(
        "{{\"arch\":\"mistral5\",\"world\":{},\"p2p\":{},\"offloading\":{},\"expert_residency\":{:.4f},"
        "\"mtp\":{},\"mtp_depth\":{},\"mtp_etau\":{:.3f},\"prefill_tokens\":{},\"decode_tokens\":{}}}",
        info_.tp_ep ? eng_->info().world_size : 1,
        eng_->info().p2p_nvlink ? "true" : "false",
        info_.offloading ? "true" : "false",
        info_.expert_residency,
        info_.drafter ? "true" : "false",
        eng_->info().mtp_depth,
        etau,
        es.prefill_tokens,
        es.decode_tokens);
  }

 private:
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

  Mistral5Config cfg_;
  std::unique_ptr<Mistral5Engine> eng_;
  serve::BackendInfo info_;
  bool gpu_topk_enabled_ = true;
  std::vector<uint8_t> protected_tokens_;
  mutable std::mutex mu_;
  serve::BackendStats st_{};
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

  const int max_ctx = (requested_max_context > 0)
                          ? std::min(requested_max_context, eng.info().max_context)
                          : eng.info().max_context;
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
      const int d = std::min({eng.info().mtp_depth, rem_gen - 1, rem_ctx - 1});
      std::vector<int32_t> chain{next_tok};
      chain.reserve(static_cast<size_t>(d + 1));
      int32_t cur = next_tok;
      for (int step = 0; step < d; ++step) {
        std::vector<std::vector<float>> dl;
        std::vector<int32_t> da;
        eng.mtp_draft_batch({sl}, {cur}, step == 0, false, dl, da);
        cur = da[0];
        chain.push_back(cur);
      }
      std::vector<ChainVerifyOut> vo;
      eng.verify_chains({ChainVerifyIn{sl, chain, false, 0, {}}}, vo);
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
                                     bool probe_devices) {
  Opt norm = o;
  plan::normalize_cli_gpu_selection_opts(norm);

  Mistral5Config c;
  c.devices = parse_device_list(norm, probe_devices);
  c.max_requests = has_opt(norm, "max-requests") ? cli::parse_strict_int(get_opt(norm, "max-requests"), "--max-requests")
                   : (has_opt(norm, "slots") ? cli::parse_strict_int(get_opt(norm, "slots"), "--slots") : default_slots);
  if (c.max_requests < 1 || c.max_requests > 4096) {
    fail("mistral5: --max-requests {}: expected in [1, 4096]", c.max_requests);
  }
  c.max_context = has_opt(norm, "max-context") ? cli::parse_strict_int(get_opt(norm, "max-context"), "--max-context")
                  : (has_opt(norm, "ctx") ? cli::parse_strict_int(get_opt(norm, "ctx"), "--ctx") : default_ctx);
  if (c.max_context < 2) fail("mistral5: --max-context {}: expected >= 2", c.max_context);
  if (has_opt(norm, "max-rows")) {
    c.max_rows = cli::parse_strict_int(get_opt(norm, "max-rows"), "--max-rows");
    if (c.max_rows < 1 || c.max_rows > 65536) fail("mistral5: --max-rows {}: expected in [1, 65536]", c.max_rows);
  }
  if (has_opt(norm, "chunk")) {
    c.prefill_chunk = cli::parse_strict_int(get_opt(norm, "chunk"), "--chunk");
    if (c.prefill_chunk < 1) fail("mistral5: --chunk {}: expected >= 1", c.prefill_chunk);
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

  // Reuse canonical --draft parser (supports "auto" and non-negative integer; rejects invalid tokens).
  c.draft_depth = default_draft_depth;
  if (has_opt(norm, "draft")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft"));
    if (parsed.has_value()) c.draft_depth = std::min(*parsed, std::max(3, default_draft_depth));
  } else if (has_opt(norm, "draft-depth")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft-depth"));
    if (parsed.has_value()) c.draft_depth = std::min(*parsed, std::max(3, default_draft_depth));
  }
  const bool no_draft = flag_on(norm, "no-spec") || flag_on(norm, "no-mtp") || flag_on(norm, "no-drafter");
  if (no_draft || c.draft_depth == 0) {
    c.draft_depth = 0;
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
    std::string kv_low(cli::trim_ascii(kv_raw));
    for (char& ch : kv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (!kv_low.empty() && kv_low != "auto") {
      cli_kv = parse_kv_mode(kv_low);
      if (!cli_kv.has_value()) {
        fail("mistral5: unknown --kv mode '{}' (supported: f16, f32, auto)", kv_raw);
      }
      if (*cli_kv != KvMode::F16 && *cli_kv != KvMode::F32) {
        fail("mistral5: --kv {} is not supported (supported: f16, f32, auto)", kv_raw);
      }
      cli_kv_was_set = true;
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  if (rkv.mode != KvMode::F16 && rkv.mode != KvMode::F32) {
    fail("mistral5: KV mode '{}' is not supported (supported: f16, f32, auto)", kv_mode_name(rkv.mode));
  }
  c.kv_mode = rkv.mode;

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
  Mistral5Config c = config_from_opts(opt, 4, 1024, 0);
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
  const int default_draft = keep ? 0 : (mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3);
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

  const bool use_spec = eng.info().has_mtp && c.draft_depth > 0 && !keep;
  const double t_all0 = now_sec();
  double gen_sec = 0.0;
  size_t gen_toks = 0;

  if (!skip_gen_loop) {
    const std::vector<int32_t>* stops_ptr = stop_ids.empty() ? nullptr : &stop_ids;
    for (auto& sq : seqs) {
      const DecodeSeqResult dr = run_decode_sequence(
          eng, sq.prompt, gen, c.max_context, use_spec, keep, stops_ptr, &sq.gen, keep ? &sq.logits : nullptr);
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
      const DecodeSeqResult br = run_decode_sequence(
          eng, seqs[0].prompt, bench_n, c.max_context, use_spec, false, nullptr, nullptr, nullptr);
      if (br.produced != bench_n) {
        fail("mistral5: bench produced {}/{} tokens under --max-context {}",
             br.produced, bench_n, std::min(c.max_context, eng.info().max_context));
      }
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
    for (int id = cur; id < want_workers; ++id) {
      workers.emplace_back([this, id]() { worker_loop(id + 1); });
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

  void worker_loop(int part_id) {
    uint64_t my_gen = 0;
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
      return true;
#else
      return false;
#endif
    }();
    static const bool cpu_avx2 = []() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      return __builtin_cpu_supports("avx2");
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
      return true;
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
    {
      std::lock_guard<std::mutex> lk(mu);
      is_f16 = f16;
      use_avx2 = simd;
      bufs = b;
      world = w;
      n_elems = n;
      total_parts = nt;
      active_workers = nt - 1;
      remaining = nt - 1;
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

}  // namespace vx::mistral5
