#include "plan/ledger.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>

namespace vx::plan {
namespace {

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}
uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > std::numeric_limits<uint64_t>::max() / b ? std::numeric_limits<uint64_t>::max() : a * b;
}
uint64_t round_u64_share(double raw) {
  if (!std::isfinite(raw) || raw <= 0.0) return 0;
  if (raw >= static_cast<double>(std::numeric_limits<uint64_t>::max())) return std::numeric_limits<uint64_t>::max();
  if (raw <= 4e18) return static_cast<uint64_t>(std::llround(raw));
  return static_cast<uint64_t>(std::round(raw));
}
const std::vector<std::pair<double, double>>& default_hit_curve_ref() {
  static const std::vector<std::pair<double, double>> kCurve = {
      {0.0, 0.0},   {0.05, 0.519}, {0.10, 0.675}, {0.18, 0.794}, {0.30, 0.882}, {0.45, 0.934},
      {0.53, 0.952}, {0.58, 0.960}, {0.70, 0.976}, {0.85, 0.990}, {1.0, 1.0},
  };
  return kCurve;
}
double gb(uint64_t b) { return static_cast<double>(b) / 1e9; }
uint64_t eff_ram_reserve(const Inputs& in) {
  // Scale host reserve smoothly when total RAM is small so there is no artificial lower bound or step jump on system RAM.
  if (in.ram_total == 0) return in.ram_reserved;
  const uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(512000000ull, in.ram_total / 2), (in.ram_total / 30) * 7);
  return std::min<uint64_t>(in.ram_reserved, cap);
}
uint64_t eff_usable_ram(const Inputs& in, uint64_t ram_res) {
  uint64_t ram = in.ram_total > 0 ? (in.ram_total > ram_res ? in.ram_total - ram_res : 0) : in.ram_available;
  if (in.ram_available && in.ram_available < ram) ram = in.ram_available;
  return ram;
}
uint64_t eff_card_fixed(uint64_t per_card_fixed, uint64_t card_vram) {
  // Scale per-card fixed context/workspace estimate smoothly on small VRAM cards (< 9.2 GB) without any step jump.
  if (card_vram == 0) return per_card_fixed;
  const uint64_t cap = std::max<uint64_t>(std::min<uint64_t>(384000000ull, card_vram / 3), card_vram / 4);
  return std::min<uint64_t>(per_card_fixed, cap);
}
uint64_t kv_size(const Inputs& in, int ctx) {
  const uint64_t page = static_cast<uint64_t>(std::max(in.kv_page, 1));
  const uint64_t uctx = static_cast<uint64_t>(std::max(ctx, 0));
  const uint64_t pages = (uctx > std::numeric_limits<uint64_t>::max() - (page - 1))
                             ? (uctx / page + (uctx % page ? 1ull : 0ull))
                             : (uctx + page - 1) / page;
  const uint64_t tokens = sat_mul_u64(pages, page);
  const uint64_t per_req = sat_mul_u64(in.kv_bytes_per_token, tokens);
  return sat_mul_u64(per_req, static_cast<uint64_t>(std::max(in.requests, 1)));
}

double interp(const std::vector<std::pair<double, double>>& c, double f) {
  if (std::isnan(f)) return 0.0;
  if (c.empty()) return std::isfinite(f) ? f : (f < 0.0 ? 0.0 : 1.0);  // no curve: uniform access
  if (!std::isfinite(f)) return f < 0.0 ? c.front().second : c.back().second;
  if (f <= c.front().first) return c.front().second;
  if (f >= c.back().first) return c.back().second;
  for (size_t k = 1; k < c.size(); ++k)
    if (f <= c[k].first) {
      const auto [f0, h0] = c[k - 1];
      const auto [f1, h1] = c[k];
      if (f1 == f0) return h1;
      return h0 + (h1 - h0) * (f - f0) / (f1 - f0);
    }
  return c.back().second;
}

}  // namespace

std::vector<std::pair<double, double>> default_hit_curve() {
  // Empirical MoE expert cache hit-rate curve h(f) vs resident fraction f under adaptive popularity caching.
  return default_hit_curve_ref();
}

StateShape state_shape(const model::ModelBinding& mb) {
  const auto& hp = mb.hp;
  StateShape s;
  for (auto k : mb.kinds) (k == model::LayerKind::QSA ? s.n_qsa : s.n_gdn)++;
  s.kv_heads = hp.n_head_kv;
  s.key_len = hp.key_length;
  s.value_len = hp.value_length > 0 ? hp.value_length : hp.key_length;
  s.ix_dim = hp.indexer_key_length;
  for (int r : hp.compress_ratios)
    if (r > 0) s.ix_ratio = r;
  s.k_heads = hp.ssm_group;
  s.v_heads = hp.ssm_dt_rank;
  s.kd = hp.ssm_state;
  s.vd = s.v_heads ? hp.ssm_inner / s.v_heads : 0;
  s.conv_dim = 2 * s.k_heads * s.kd + s.v_heads * s.vd;
  s.conv_hist = hp.ssm_conv_kernel > 0 ? hp.ssm_conv_kernel - 1 : 3;
  s.hch = hp.n_embd * hp.hc_count;
  s.ple_slots = hp.ple_layers.empty() ? 0 : 9;  // (kernel - 1) x ngram history slots of the PLE conv
  // per-row activations, as the S1 engine allocates them (src/gpu/engine_impl.cuh alloc_buffers)
  const uint64_t H = hp.n_embd, HCH = static_cast<uint64_t>(s.hch), qq = static_cast<uint64_t>(hp.n_head) * hp.key_length;
  const uint64_t kvd = static_cast<uint64_t>(hp.n_head_kv) * hp.key_length, ixq = static_cast<uint64_t>(hp.indexer_heads) * s.ix_dim;
  const uint64_t vvd = static_cast<uint64_t>(s.v_heads) * s.vd, K = hp.n_expert_used, ff = hp.expert_ff;
  const uint64_t fs = hp.shared_ff > 0 ? hp.shared_ff : ff, low = hp.hc_low_rank;
  s.act_floats_per_row = 4 * HCH + low + hp.hc_count + 5 * H + 2 * static_cast<uint64_t>(s.conv_dim) + 3 * vvd + 2 * s.v_heads +
                         4 * qq + 2 * kvd + 2 * ixq + s.ix_dim + hp.n_expert + 2 + 4 * K + K * ff + K * H + 3 * fs + 128;
  s.vocab = hp.n_vocab;
  return s;
}

StateBytes state_bytes(const StateShape& s, const StateConfig& c) {
  StateBytes b;
  const uint64_t q = static_cast<uint64_t>(std::max(s.n_qsa, 0));
  const uint64_t ix_ratio = static_cast<uint64_t>(std::max(s.ix_ratio, 1));
  const uint64_t kv_page = static_cast<uint64_t>(std::max(c.kv_page, 1));
  const uint64_t ctx = static_cast<uint64_t>(std::max(c.ctx, 0));
  const uint64_t reqs = static_cast<uint64_t>(std::max(c.requests, 0));
  const uint64_t key_part = sat_mul_u64(static_cast<uint64_t>(std::max(s.key_len, 0)), static_cast<uint64_t>(std::max(c.kv_k_bytes, 0)));
  const uint64_t val_part = sat_mul_u64(static_cast<uint64_t>(std::max(s.value_len, 0)), static_cast<uint64_t>(std::max(c.kv_v_bytes, 0)));
  const uint64_t grp_part = sat_mul_u64(
      sat_add_u64(static_cast<uint64_t>(std::max(s.key_len, 0)), static_cast<uint64_t>(std::max(s.value_len, 0))) / 64,
      static_cast<uint64_t>(std::max(c.kv_group_scale_bytes, 0)));  // kv_q8 patch
  const uint64_t kv = sat_mul_u64(sat_mul_u64(q, static_cast<uint64_t>(std::max(s.kv_heads, 0))),
                                  sat_add_u64(sat_add_u64(key_part, val_part), grp_part));
  const uint64_t ix = c.indexer == IndexerStore::PooledF32
                          ? sat_mul_u64(sat_mul_u64(q, static_cast<uint64_t>(std::max(s.ix_dim, 0))), 4) / ix_ratio
                          : sat_mul_u64(sat_mul_u64(q, static_cast<uint64_t>(std::max(s.ix_dim, 0))), 2);
  b.kv_per_token = sat_add_u64(kv, ix);
  const uint64_t pages = (ctx > std::numeric_limits<uint64_t>::max() - (kv_page - 1))
                             ? (ctx / kv_page + (ctx % kv_page ? 1ull : 0ull))
                             : (ctx + kv_page - 1) / kv_page;
  b.kv_per_request = sat_mul_u64(b.kv_per_token, sat_mul_u64(pages, kv_page));
  b.gdn_per_request = sat_mul_u64(
      sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(std::max(s.n_gdn, 0)), static_cast<uint64_t>(std::max(s.v_heads, 0))),
                  sat_mul_u64(static_cast<uint64_t>(std::max(s.kd, 0)), static_cast<uint64_t>(std::max(s.vd, 0)))),
      static_cast<uint64_t>(std::max(c.gdn_state_bytes, 0)));
  b.conv_per_request = sat_mul_u64(
      sat_mul_u64(static_cast<uint64_t>(std::max(s.n_gdn, 0)), static_cast<uint64_t>(std::max(s.conv_hist, 0))),
      sat_mul_u64(static_cast<uint64_t>(std::max(s.conv_dim, 0)), 4));
  b.ple_per_request = sat_mul_u64(
      sat_mul_u64(static_cast<uint64_t>(std::max(s.ple_slots, 0)), static_cast<uint64_t>(std::max(s.hch, 0))), 4);
  b.ring_per_request = sat_mul_u64(sat_mul_u64(q, ix_ratio),
                                   sat_mul_u64(static_cast<uint64_t>(std::max(s.ix_dim, 0)), 4));  // raw keys of the open indexer block
  b.per_request = sat_add_u64(sat_add_u64(sat_add_u64(b.kv_per_request, b.gdn_per_request),
                                          sat_add_u64(b.conv_per_request, b.ple_per_request)),
                              b.ring_per_request);
  b.frontier = sat_mul_u64(
      sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(std::max(c.frontier_nodes, 0)), static_cast<uint64_t>(std::max(s.v_heads, 0))),
                  sat_mul_u64(static_cast<uint64_t>(std::max(s.kd, 0)), static_cast<uint64_t>(std::max(s.vd, 0)))),
      static_cast<uint64_t>(std::max(c.gdn_state_bytes, 0)));
  const uint64_t replay_elem = sat_add_u64(
      sat_add_u64(sat_mul_u64(2ull, sat_mul_u64(static_cast<uint64_t>(std::max(s.k_heads, 0)), static_cast<uint64_t>(std::max(s.kd, 0)))),
                  sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(std::max(s.v_heads, 0)), static_cast<uint64_t>(std::max(s.vd, 0))), 2ull)),
      sat_mul_u64(2ull, static_cast<uint64_t>(std::max(s.v_heads, 0))));
  b.replay = sat_mul_u64(
      sat_mul_u64(static_cast<uint64_t>(std::max(c.replay_nodes, 0)), static_cast<uint64_t>(std::max(s.n_gdn, 0))),
      sat_mul_u64(replay_elem, static_cast<uint64_t>(std::max(c.replay_bytes, 0))));
  const uint64_t slots = std::min<uint64_t>(
      sat_mul_u64(static_cast<uint64_t>(std::max(c.max_rows, 0)), static_cast<uint64_t>(std::max(c.n_used, 0))),
      static_cast<uint64_t>(std::max(c.n_expert, 0)));
  b.staging = sat_mul_u64(sat_mul_u64(slots, c.max_blob), static_cast<uint64_t>(std::max(c.staging_buffers, 0)));
  b.reserve = sat_add_u64(c.graph_reserve, c.driver_reserve);
  const uint64_t blocks = sat_mul_u64(pages, kv_page) / ix_ratio;
  b.activations = sat_mul_u64(static_cast<uint64_t>(std::max(c.max_rows, 0)),
                              sat_add_u64(sat_mul_u64(s.act_floats_per_row, 4), sat_mul_u64(blocks, 4)));
  b.logits = sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(std::max(c.max_rows, 0)), static_cast<uint64_t>(std::max(s.vocab, 0))), 4);
  b.spec = sat_add_u64(c.proposal_bytes, sat_mul_u64(static_cast<uint64_t>(std::max(c.spec_kv_rows, 0)), b.kv_per_token));
  b.prefill = c.prefill_workspace;
  b.per_request_extra = sat_add_u64(c.mtp_state_per_request, c.sampler_per_request);
  const uint64_t req_total = sat_mul_u64(sat_add_u64(b.per_request, b.per_request_extra), reqs);
  const uint64_t fixed_total = sat_add_u64(
      sat_add_u64(sat_add_u64(b.frontier, b.replay), sat_add_u64(b.staging, b.activations)),
      sat_add_u64(sat_add_u64(b.logits, b.spec), sat_add_u64(b.prefill, b.reserve)));
  b.total = sat_add_u64(req_total, fixed_total);
  b.host_total = sat_add_u64(sat_add_u64(c.host_pool, c.bounce_ring), sat_add_u64(c.io_ring, c.demand_reserve));
  return b;
}

uint64_t prefill_workspace(const PrefillWork& w) {
  return sat_add_u64(
      sat_add_u64(sat_mul_u64(static_cast<uint64_t>(std::max(w.buffers, 0)), w.layer_range_max), w.sub_chunk_const),
      sat_mul_u64(static_cast<uint64_t>(std::max(w.chunk_rows, 0)), w.row_bytes));
}

int StateBytes::max_requests(uint64_t budget) const {
  // Matches `total`: fixed parts once, per-request parts per request.
  const uint64_t fixed = sat_add_u64(
      sat_add_u64(sat_add_u64(frontier, replay), sat_add_u64(staging, activations)),
      sat_add_u64(sat_add_u64(logits, spec), sat_add_u64(prefill, reserve)));
  const uint64_t each = sat_add_u64(per_request, per_request_extra);
  if (budget <= fixed || each == 0) return 0;
  const uint64_t n = (budget - fixed) / each;
  return static_cast<int>(std::min<uint64_t>(n, static_cast<uint64_t>(std::numeric_limits<int>::max())));
}

std::string describe(const StateBytes& b, const StateConfig& c) {
  char s[768];
  std::snprintf(s, sizeof s,
                "ledger v2: %d request(s) x %.1f MB (KV %.1f MB at %d ctx = %llu B/token, GDN %.1f MB, conv %.2f MB, PLE %.2f MB) "
                "+ staging %.1f MB + activations %.1f MB + logits %.1f MB + frontier %.1f MB + replay %.1f MB + spec %.1f MB "
                "+ prefill %.1f MB + reserve %.1f MB = %.3f GB device; host %.2f GB",
                c.requests, b.per_request / 1e6, b.kv_per_request / 1e6, c.ctx, static_cast<unsigned long long>(b.kv_per_token),
                b.gdn_per_request / 1e6, b.conv_per_request / 1e6, b.ple_per_request / 1e6, b.staging / 1e6, b.activations / 1e6,
                b.logits / 1e6, b.frontier / 1e6, b.replay / 1e6, b.spec / 1e6, b.prefill / 1e6, b.reserve / 1e6, b.total / 1e9,
                b.host_total / 1e9);
  return s;
}

Inputs inputs_from_model(const model::ModelBinding& mb, int kv_k_bytes, int kv_v_bytes) {
  Inputs in;
  const auto& hp = mb.hp;
  in.dense = mb.bytes.dense;
  in.routed_expert = mb.bytes.routed_expert;
  in.ple_table = mb.bytes.ple_table;
  in.token_embd = mb.bytes.token_embd;
  in.expert_avg = mb.bytes.expert_bytes_avg;
  in.n_layer = hp.n_layer;
  in.n_expert = hp.n_expert;
  in.n_expert_used = hp.n_expert_used;
  for (auto k : mb.kinds) (k == model::LayerKind::QSA ? in.n_qsa : in.n_gdn)++;
  // Compute per-token KV size (default fp16 KV plus pooled fp32 indexer keys) and per-request recurrent state
  // (GDN fp32, conv history, PLE history, and indexer ring).
  StateConfig kc;
  kc.kv_k_bytes = kv_k_bytes;
  kc.kv_v_bytes = kv_v_bytes;
  const StateBytes sb = state_bytes(state_shape(mb), kc);
  in.kv_bytes_per_token = sb.kv_per_token;
  in.kv_page = kc.kv_page;
  in.state_bytes = sat_add_u64(sat_add_u64(sb.gdn_per_request, sb.conv_per_request),
                               sat_add_u64(sb.ple_per_request, sb.ring_per_request));
  in.hit_curve = default_hit_curve_ref();
  in.hit_curve_label = "replay routing traces, short context [exploratory]";
  return in;
}

Result compute(const Inputs& in) {
  Result r;
  r.kv = kv_size(in, in.ctx);
  const uint64_t req = static_cast<uint64_t>(std::max(in.requests, 1));
  r.one_time = sat_add_u64(sat_add_u64(sat_add_u64(in.dense, in.mtp_bytes), r.kv),
                           sat_add_u64(sat_mul_u64(in.state_bytes, req), in.workspace_bytes));

  uint64_t vram_sum = 0;
  for (const auto& c : in.cards) vram_sum = sat_add_u64(vram_sum, c.vram);
  // Each card keeps its fixed share; the one-time items are spread in proportion to card size.
  // If a small card cannot absorb its proportional share of one_time, water-fill (deduct) the
  // remaining deficit from the cards that still have positive space so total expert_vram is exact.
  uint64_t space_total = 0;
  uint64_t deficit = 0;
  uint64_t fixed_sum = 0;
  bool any_integrated = false;
  std::vector<uint64_t> card_non_exp(in.cards.size(), 0);
  for (size_t i = 0; i < in.cards.size(); ++i) {
    const auto& c = in.cards[i];
    if (c.integrated) any_integrated = true;
    const uint64_t c_fixed = eff_card_fixed(in.per_card_fixed, c.vram);
    fixed_sum = sat_add_u64(fixed_sum, c_fixed);
    const double share = vram_sum ? static_cast<double>(c.vram) / static_cast<double>(vram_sum) : 0;
    const uint64_t c_onetime = round_u64_share(share * static_cast<double>(r.one_time));
    const uint64_t need = sat_add_u64(c_fixed, c_onetime);
    if (c.vram < need) {
      deficit = sat_add_u64(deficit, need - c.vram);
      card_non_exp[i] = c.vram;
      r.expert_vram_per_card.push_back(0);
    } else {
      const uint64_t space = c.vram - need;
      card_non_exp[i] = need;
      r.expert_vram_per_card.push_back(space);
      space_total = sat_add_u64(space_total, space);
    }
  }
  while (deficit > 0 && space_total > 0) {
    const uint64_t prev_total = space_total;
    uint64_t absorbed = 0;
    for (size_t i = 0; i < r.expert_vram_per_card.size(); ++i) {
      auto& v = r.expert_vram_per_card[i];
      if (v == 0) continue;
      const double raw_cut = static_cast<double>(deficit) * static_cast<double>(v) / static_cast<double>(prev_total);
      const uint64_t est = (raw_cut <= 4e18 && std::isfinite(raw_cut))
                               ? std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(raw_cut)))
                               : round_u64_share(raw_cut);
      const uint64_t cut = std::min<uint64_t>(v, est);
      const uint64_t take = std::min<uint64_t>(cut, deficit - absorbed);
      v -= take;
      card_non_exp[i] = sat_add_u64(card_non_exp[i], take);
      absorbed += take;
      space_total -= take;
      if (absorbed >= deficit) break;
    }
    deficit -= absorbed;
    if (absorbed == 0) break;
  }
  std::vector<uint64_t> card_caps = r.expert_vram_per_card;
  const uint64_t fixed_and_onetime = sat_add_u64(fixed_sum, r.one_time);
  if (vram_sum < fixed_and_onetime) {
    r.notes.push_back("the dense weights, KV and fixed shares do not fit in VRAM at this context");
    space_total = 0;
  } else {
    const uint64_t max_exp = vram_sum - fixed_and_onetime;
    if (space_total > max_exp) space_total = max_exp;
  }
  const uint64_t ram_res = eff_ram_reserve(in);
  const uint64_t usable_ram = eff_usable_ram(in, ram_res);
  if (any_integrated && space_total > 0) {
    uint64_t igpu_non_exp = 0;
    uint64_t igpu_exp_cap = 0;
    bool all_igpu = !in.cards.empty();
    for (size_t i = 0; i < in.cards.size(); ++i) {
      if (in.cards[i].integrated) {
        igpu_non_exp = sat_add_u64(igpu_non_exp, std::min<uint64_t>(in.cards[i].vram, card_non_exp[i]));
        igpu_exp_cap = sat_add_u64(igpu_exp_cap, card_caps[i]);
      } else {
        all_igpu = false;
      }
    }
    if (all_igpu && vram_sum >= fixed_and_onetime) {
      igpu_non_exp = fixed_and_onetime;
    }
    const uint64_t ram_for_igpu = usable_ram > in.host_fixed ? usable_ram - in.host_fixed : 0;
    if (ram_for_igpu <= igpu_non_exp) {
      if (ram_for_igpu < igpu_non_exp) {
        r.notes.push_back("available system RAM is below the integrated GPU's dense, KV and fixed share");
      }
      for (size_t i = 0; i < in.cards.size(); ++i) {
        if (!in.cards[i].integrated) continue;
        space_total = space_total >= card_caps[i] ? space_total - card_caps[i] : 0;
        card_caps[i] = 0;
        r.expert_vram_per_card[i] = 0;
      }
    } else if (igpu_exp_cap > ram_for_igpu - igpu_non_exp) {
      const uint64_t max_igpu_exp = ram_for_igpu - igpu_non_exp;
      const double igpu_scale = static_cast<double>(max_igpu_exp) / static_cast<double>(igpu_exp_cap);
      uint64_t igpu_assigned = 0;
      std::vector<uint64_t> orig_igpu_caps = card_caps;
      for (size_t i = 0; i < in.cards.size(); ++i) {
        if (!in.cards[i].integrated) continue;
        space_total = space_total >= card_caps[i] ? space_total - card_caps[i] : 0;
        const uint64_t v = std::min<uint64_t>(orig_igpu_caps[i],
                                              static_cast<uint64_t>(static_cast<double>(orig_igpu_caps[i]) * igpu_scale));
        card_caps[i] = v;
        igpu_assigned += v;
      }
      while (igpu_assigned < max_igpu_exp) {
        bool progressed = false;
        for (size_t i = 0; i < in.cards.size() && igpu_assigned < max_igpu_exp; ++i) {
          if (!in.cards[i].integrated) continue;
          if (card_caps[i] < orig_igpu_caps[i]) {
            ++card_caps[i];
            ++igpu_assigned;
            progressed = true;
          }
        }
        if (!progressed) break;
      }
      for (size_t i = 0; i < in.cards.size(); ++i) {
        if (!in.cards[i].integrated) continue;
        space_total = sat_add_u64(space_total, card_caps[i]);
        r.expert_vram_per_card[i] = card_caps[i];
      }
    }
  }

  r.expert_vram = std::min<uint64_t>(in.routed_expert, space_total);
  if (r.expert_vram == 0) {
    std::fill(r.expert_vram_per_card.begin(), r.expert_vram_per_card.end(), 0ull);
  } else {
    uint64_t cap_sum = 0;
    for (uint64_t cap : card_caps) cap_sum = sat_add_u64(cap_sum, cap);
    if (r.expert_vram < cap_sum) {  // spare VRAM or rounding trim: scale per-card shares and reconcile 1-ULP remainder
      const double scale = static_cast<double>(r.expert_vram) / static_cast<double>(cap_sum);
      uint64_t assigned = 0;
      for (size_t i = 0; i < r.expert_vram_per_card.size(); ++i) {
        const uint64_t v =
            std::min<uint64_t>(card_caps[i], static_cast<uint64_t>(static_cast<double>(card_caps[i]) * scale));
        r.expert_vram_per_card[i] = v;
        assigned += v;
      }
      while (assigned < r.expert_vram) {
        bool progressed = false;
        for (size_t i = 0; i < r.expert_vram_per_card.size() && assigned < r.expert_vram; ++i) {
          if (r.expert_vram_per_card[i] < card_caps[i]) {
            ++r.expert_vram_per_card[i];
            ++assigned;
            progressed = true;
          }
        }
        if (!progressed) break;
      }
      while (assigned > r.expert_vram) {
        bool progressed = false;
        for (size_t i = 0; i < r.expert_vram_per_card.size() && assigned > r.expert_vram; ++i) {
          if (r.expert_vram_per_card[i] > 0) {
            --r.expert_vram_per_card[i];
            --assigned;
            progressed = true;
          }
        }
        if (!progressed) break;
      }
    }
  }
  uint64_t integrated_vram = 0;
  if (any_integrated) {
    bool all_igpu = !in.cards.empty();
    for (const auto& c : in.cards)
      if (!c.integrated) all_igpu = false;
    if (all_igpu) {
      integrated_vram = std::min<uint64_t>(vram_sum, sat_add_u64(fixed_and_onetime, r.expert_vram));
    } else {
      for (size_t i = 0; i < in.cards.size(); ++i) {
        if (!in.cards[i].integrated) continue;
        integrated_vram = sat_add_u64(integrated_vram,
                                      std::min<uint64_t>(in.cards[i].vram, sat_add_u64(card_non_exp[i], r.expert_vram_per_card[i])));
      }
    }
  }
  uint64_t ram = usable_ram > integrated_vram ? usable_ram - integrated_vram : 0;
  // token_embd rows are read on the host every token: they stay in RAM before anything else (or mmap-paged when RAM is tiny).
  const uint64_t host = std::min<uint64_t>(ram, sat_add_u64(in.token_embd, in.host_fixed));
  ram = ram > host ? ram - host : 0;
  const uint64_t rest = in.routed_expert - r.expert_vram;
  r.expert_ram = std::min(rest, ram);
  r.expert_ssd = rest - r.expert_ram;
  const uint64_t ram_left = ram - r.expert_ram;
  r.ple_ram = std::min(in.ple_table, ram_left);
  r.ple_ssd = in.ple_table - r.ple_ram;
  // Memory regime reflects total SSD demand across both experts and PLE tables.
  r.regime = (r.expert_ssd || r.ple_ssd) ? "VRS" : ((r.expert_ram || r.ple_ram) ? "VR" : "V");

  r.vram_fraction = in.routed_expert ? static_cast<double>(r.expert_vram) / static_cast<double>(in.routed_expert) : 1;
  r.hit = r.vram_fraction >= 1 ? 1.0 : interp(in.hit_curve, r.vram_fraction);
  const double safe_expert_avg = (std::isfinite(in.expert_avg) && in.expert_avg >= 0.0) ? in.expert_avg : 0.0;
  const double b_e = static_cast<double>(std::max(in.n_layer, 0)) *
                     static_cast<double>(std::max(in.n_expert_used, 0)) * safe_expert_avg;  // routed bytes per token, T=1
  if (std::isfinite(in.bw_hbm) && in.bw_hbm > 0) {
    r.t_dense_ms = static_cast<double>(in.dense) / (in.bw_hbm * 1e9) * 1e3;
    r.t_hit_ms = r.hit * b_e / (in.bw_hbm * 1e9) * 1e3;
  }
  if (std::isfinite(in.bw_cpu) && in.bw_cpu > 0) r.t_miss_cpu_ms = (1 - r.hit) * b_e / (in.bw_cpu * 1e9) * 1e3;
  if (r.ple_ssd) r.notes.push_back("part of the PLE table is on SSD: one row read per token per missing head (latency, not bandwidth)");
  if (r.expert_ssd) r.notes.push_back("some experts are on SSD: the miss path then needs the SSD tier");
  return r;
}

Evaluation evaluate(const Inputs& in, const Candidate& c) {
  Evaluation e;
  const uint64_t req = static_cast<uint64_t>(std::max(in.requests, 1));
  const uint64_t kv = kv_size(in, c.kv_ctx > 0 ? c.kv_ctx : in.ctx);
  const uint64_t mtp = c.mtp == MtpMode::Body ? in.mtp_bytes : c.mtp == MtpMode::HeadOnly ? in.mtp_head_bytes : 0;
  uint64_t fixed_sum = 0;
  bool any_integrated = false;
  bool all_integrated = !in.cards.empty();
  for (const auto& k : in.cards) {
    e.vram_have = sat_add_u64(e.vram_have, k.vram);
    fixed_sum = sat_add_u64(fixed_sum, eff_card_fixed(in.per_card_fixed, k.vram));
    if (k.integrated) any_integrated = true;
    else all_integrated = false;
  }
  const uint64_t state = sat_mul_u64(in.state_bytes, req);
  const uint64_t kv_out = sat_add_u64(c.kv_ram, c.kv_ssd);
  const uint64_t state_out = sat_add_u64(c.state_ram, c.state_ssd);
  const uint64_t one_time_vram = sat_add_u64(
      sat_add_u64(sat_add_u64(in.dense, mtp), sat_add_u64(kv - std::min(kv, kv_out), state - std::min(state, state_out))),
      sat_add_u64(c.ple_vram, in.workspace_bytes));
  e.vram_need = sat_add_u64(sat_add_u64(fixed_sum, one_time_vram), c.expert_vram);
  const uint64_t ram_res = eff_ram_reserve(in);
  const uint64_t usable_ram = eff_usable_ram(in, ram_res);
  e.ram_have = (in.ram_total == 0 && in.ram_available == 0) ? 0 : sat_add_u64(ram_res, usable_ram);
  uint64_t integrated_used = 0;
  if (any_integrated) {
    if (all_integrated) {
      integrated_used = std::min(e.vram_have, e.vram_need);
    } else {
      std::vector<uint64_t> card_space(in.cards.size(), 0);
      std::vector<uint64_t> card_non_exp(in.cards.size(), 0);
      uint64_t space_total = 0;
      uint64_t deficit = 0;
      for (size_t i = 0; i < in.cards.size(); ++i) {
        const auto& k = in.cards[i];
        const uint64_t c_fixed = eff_card_fixed(in.per_card_fixed, k.vram);
        const double share = e.vram_have ? static_cast<double>(k.vram) / static_cast<double>(e.vram_have) : 0.0;
        const uint64_t c_onetime = round_u64_share(share * static_cast<double>(one_time_vram));
        const uint64_t need = sat_add_u64(c_fixed, c_onetime);
        if (k.vram < need) {
          deficit = sat_add_u64(deficit, need - k.vram);
          card_non_exp[i] = k.vram;
        } else {
          const uint64_t space = k.vram - need;
          card_non_exp[i] = need;
          card_space[i] = space;
          space_total = sat_add_u64(space_total, space);
        }
      }
      while (deficit > 0 && space_total > 0) {
        const uint64_t prev_total = space_total;
        uint64_t absorbed = 0;
        for (size_t i = 0; i < in.cards.size(); ++i) {
          if (card_space[i] == 0) continue;
          const double raw_cut =
              static_cast<double>(deficit) * static_cast<double>(card_space[i]) / static_cast<double>(prev_total);
          const uint64_t est = (raw_cut <= 4e18 && std::isfinite(raw_cut))
                                   ? std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(raw_cut)))
                                   : round_u64_share(raw_cut);
          const uint64_t cut = std::min<uint64_t>(card_space[i], est);
          const uint64_t take = std::min<uint64_t>(cut, deficit - absorbed);
          card_space[i] -= take;
          card_non_exp[i] = sat_add_u64(card_non_exp[i], take);
          absorbed += take;
          space_total -= take;
          if (absorbed >= deficit) break;
        }
        deficit -= absorbed;
        if (absorbed == 0) break;
      }
      uint64_t explicit_per_card_sum = 0;
      bool have_explicit_per_card = (c.expert_vram_per_card.size() == in.cards.size());
      if (have_explicit_per_card) {
        for (uint64_t v : c.expert_vram_per_card) explicit_per_card_sum = sat_add_u64(explicit_per_card_sum, v);
        if (explicit_per_card_sum != c.expert_vram) have_explicit_per_card = false;
      }
      std::vector<uint64_t> eval_exp_per_card(in.cards.size(), 0);
      if (have_explicit_per_card) {
        eval_exp_per_card = c.expert_vram_per_card;
      } else if (c.expert_vram > 0 && space_total > 0) {
        const uint64_t target_exp = std::min<uint64_t>(c.expert_vram, space_total);
        const double exp_scale = static_cast<double>(target_exp) / static_cast<double>(space_total);
        uint64_t assigned = 0;
        for (size_t i = 0; i < in.cards.size(); ++i) {
          const uint64_t v =
              std::min<uint64_t>(card_space[i], static_cast<uint64_t>(static_cast<double>(card_space[i]) * exp_scale));
          eval_exp_per_card[i] = v;
          assigned += v;
        }
        while (assigned < target_exp) {
          bool progressed = false;
          for (size_t i = 0; i < in.cards.size() && assigned < target_exp; ++i) {
            if (eval_exp_per_card[i] < card_space[i]) {
              ++eval_exp_per_card[i];
              ++assigned;
              progressed = true;
            }
          }
          if (!progressed) break;
        }
      }
      for (size_t i = 0; i < in.cards.size(); ++i) {
        if (!in.cards[i].integrated) continue;
        integrated_used = sat_add_u64(integrated_used,
                                      std::min<uint64_t>(in.cards[i].vram, sat_add_u64(card_non_exp[i], eval_exp_per_card[i])));
      }
    }
  }
  e.ram_have = e.ram_have > integrated_used ? e.ram_have - integrated_used : 0;
  const uint64_t res_fixed = sat_add_u64(ram_res, in.host_fixed);
  const uint64_t embd_ram = e.ram_have > res_fixed ? std::min(in.token_embd, e.ram_have - res_fixed) : 0;
  e.ram_need = sat_add_u64(
      sat_add_u64(sat_add_u64(res_fixed, embd_ram), sat_add_u64(c.expert_ram, c.ple_ram)),
      sat_add_u64(c.kv_ram, c.state_ram));
  if (sat_add_u64(c.expert_vram, c.expert_ram) > in.routed_expert) e.notes.push_back("expert shares exceed the experts");
  if (sat_add_u64(c.ple_vram, c.ple_ram) > in.ple_table) e.notes.push_back("PLE shares exceed the table");
  if (kv_out > kv) e.notes.push_back("KV tier shares exceed the KV");
  if (state_out > state) e.notes.push_back("state tier shares exceed the state");
  e.fits = e.vram_need <= e.vram_have && e.ram_need <= e.ram_have && e.notes.empty();
  if (e.vram_need > e.vram_have) e.notes.push_back("VRAM over by " + std::to_string((e.vram_need - e.vram_have) / 1000000) + " MB");
  if (e.ram_need > e.ram_have) e.notes.push_back("RAM over by " + std::to_string((e.ram_need - e.ram_have) / 1000000) + " MB");
  if (c.mtp == MtpMode::HeadOnly && !in.mtp_head_bytes) e.notes.push_back("MTP head-only size unknown (counted as 0)");
  const uint64_t placed = std::min(in.routed_expert, sat_add_u64(c.expert_vram, c.expert_ram));
  e.ssd_expert = in.routed_expert - placed;
  e.ssd_ple = in.ple_table - std::min(in.ple_table, sat_add_u64(c.ple_vram, c.ple_ram));
  e.ssd_kv = c.kv_ssd;
  e.ssd_state = c.state_ssd;
  e.execution_supported = c.ple_vram == 0 && kv_out == 0 && state_out == 0;
  if (!e.execution_supported) e.notes.push_back("planning-only tier shares: VRAM PLE or RAM/SSD KV/state need a certified execution path");
  e.regime = (e.ssd_expert || e.ssd_ple || e.ssd_kv || e.ssd_state) ? "VRS" :
             ((c.expert_ram || c.ple_ram || c.kv_ram || c.state_ram) ? "VR" : "V");
  const double f = in.routed_expert ? static_cast<double>(c.expert_vram) / static_cast<double>(in.routed_expert) : 1.0;
  e.hit = f >= 1 ? 1.0 : interp(in.hit_curve, f);
  const double safe_expert_avg = (std::isfinite(in.expert_avg) && in.expert_avg >= 0.0) ? in.expert_avg : 0.0;
  const double b_e = static_cast<double>(std::max(in.n_layer, 0)) *
                     static_cast<double>(std::max(in.n_expert_used, 0)) * safe_expert_avg;
  const uint64_t nonres = in.routed_expert - std::min(in.routed_expert, c.expert_vram);
  const double ssd_share = nonres ? static_cast<double>(e.ssd_expert) / static_cast<double>(nonres) : 0.0;
  e.ssd_expert_bytes_per_token = (1 - e.hit) * b_e * ssd_share;
  const double ple_out = in.ple_table ? static_cast<double>(e.ssd_ple) / static_cast<double>(in.ple_table) : 0.0;
  e.ssd_ple_reads_per_token = static_cast<double>(std::max(in.ple_rows_per_token, 0)) * ple_out;
  if (e.ssd_ple && !c.ple_row_cache) e.notes.push_back("PLE beyond RAM through the page cache: not inside a RAM cap");
  return e;
}

StartupCandidate classify(const Inputs& in, const Candidate& c, const BranchInputs& policy) {
  StartupCandidate s;
  s.placement = c;
  s.budget = evaluate(in, c);
  s.requested_ctx = in.ctx;
  s.multi_card = in.cards.size() >= 2;
  s.d = s.budget.ssd_expert != 0;
  s.ple_ssd = s.budget.ssd_ple != 0;
  s.kv_ssd = s.budget.ssd_kv != 0;
  const uint64_t held = s.budget.vram_need >= c.expert_vram ? s.budget.vram_need - c.expert_vram : 0;
  s.expert_capacity = s.budget.vram_have > held ? s.budget.vram_have - held : 0;
  s.rho = in.routed_expert ? static_cast<double>(s.expert_capacity) / static_cast<double>(in.routed_expert) : 1;
  s.headroom = s.expert_capacity > in.routed_expert ? s.expert_capacity - in.routed_expert : 0;
  s.a_boundary = s.rho >= 1 && s.headroom < policy.margin;
  s.property = s.rho >= 1 ? "A" : s.multi_card ? "E" : s.budget.hit >= policy.hit_threshold ? "B" : "C";
  const bool needs_ssd = s.budget.ssd_expert || s.budget.ssd_ple || s.budget.ssd_kv || s.budget.ssd_state;
  s.feasible = s.budget.fits && s.budget.execution_supported && (!needs_ssd || policy.storage == Storage::Ssd);
  if (needs_ssd && policy.storage != Storage::Ssd)
    s.guidance.push_back(policy.storage == Storage::HddOnly ? "rejected: SSD demand cannot use an HDD-only system" :
                                                          "SSD availability unknown: specify SSD or HDD-only storage");
  if (!s.feasible) s.guidance.push_back("alternatives: smaller model format, shorter context/fewer requests, KV mode, more RAM or SSD");
  return s;
}

std::vector<StartupCandidate> startup_candidates(const Inputs& in, const BranchInputs& policy) {
  std::vector<StartupCandidate> out;
  if (in.cards.empty() || in.requests < 1 || in.ctx < 1 ||
      in.kv_page < 1 || in.kv_bytes_per_token == 0 ||
      !std::isfinite(policy.hit_threshold) || policy.hit_threshold < 0 || policy.hit_threshold > 1) {
    StartupCandidate s;
    s.guidance.push_back("rejected: need nonempty card list, positive requests/context/KV page/size and hit threshold in [0,1]");
    out.push_back(std::move(s));
    return out;
  }
  // Build candidate card subsets without an upper bound on card count:
  // For <= 10 cards, enumerate all nonempty subsets (2^N - 1); for > 10 cards, enumerate singletons + prefixes 1..N.
  std::vector<std::vector<int>> subsets;
  if (in.cards.size() <= 10) {
    const unsigned count = 1u << static_cast<unsigned>(in.cards.size());
    for (unsigned mask = 1; mask < count; ++mask) {
      std::vector<int> ids;
      for (size_t i = 0; i < in.cards.size(); ++i)
        if (mask & (1u << static_cast<unsigned>(i))) ids.push_back(static_cast<int>(i));
      subsets.push_back(std::move(ids));
    }
  } else {
    for (size_t i = 0; i < in.cards.size(); ++i) subsets.push_back({static_cast<int>(i)});
    std::vector<int> by_vram(in.cards.size());
    for (size_t i = 0; i < in.cards.size(); ++i) by_vram[i] = static_cast<int>(i);
    std::stable_sort(by_vram.begin(), by_vram.end(), [&](int a, int b) {
      return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
    });
    for (size_t k = 2; k <= in.cards.size(); ++k) {
      std::vector<int> ids(k);
      for (size_t i = 0; i < k; ++i) ids[i] = static_cast<int>(i);
      subsets.push_back(ids);
      std::vector<int> v_ids(by_vram.begin(), by_vram.begin() + static_cast<std::ptrdiff_t>(k));
      std::sort(v_ids.begin(), v_ids.end());
      if (v_ids != ids) subsets.push_back(std::move(v_ids));
    }
  }
  // Whole-budget evaluation already includes fixed/workspace reservations once. m is a classification boundary, never another reserve.
  for (const auto& ids : subsets) {
    Inputs sub = in;
    sub.cards.clear();
    for (int id : ids) sub.cards.push_back(in.cards[static_cast<size_t>(id)]);
    for (int variant = 0; variant < 3; ++variant) {
      Candidate empty;
      empty.mtp = variant == 2 ? MtpMode::Off : MtpMode::Body;
      empty.kv_ctx = 1;
      const Evaluation minimal = evaluate(sub, empty);
      const uint64_t each_token = sat_mul_u64(sub.kv_bytes_per_token, static_cast<uint64_t>(sub.requests));
      const uint64_t page = static_cast<uint64_t>(sub.kv_page);
      const uint64_t min_kv = sat_mul_u64(each_token, page);
      const uint64_t held = minimal.vram_need > min_kv ? minimal.vram_need - min_kv : 0;
      const uint64_t free = (minimal.vram_need < std::numeric_limits<uint64_t>::max() &&
                             minimal.vram_need >= min_kv && minimal.vram_have > held)
                                ? minimal.vram_have - held
                                : 0;
      const uint64_t cap = (each_token > 0 && page > 0)
                               ? std::min<uint64_t>((free / each_token / page) * page,
                                                    static_cast<uint64_t>(std::numeric_limits<int>::max()))
                               : 0;
      const int limit = static_cast<int>(cap);
      const int ctx = std::min(sub.ctx, limit);
      if (ctx < 1) {
        if (variant == 1) continue;
        empty.kv_ctx = sub.ctx;
        auto s = classify(sub, empty, policy);
        s.cards = ids;
        s.feasible = false;
        s.guidance.push_back("rejected: fixed weights/state/reservations leave no KV page in VRAM; add a card or use a smaller format");
        out.push_back(std::move(s));
        continue;
      }
      Inputs bounded = sub;
      bounded.ctx = ctx;
      if (variant == 2) bounded.mtp_bytes = 0;
      const auto reference = candidates(bounded);
      Candidate c = reference[variant == 1 ? 1u : 0u];
      c.mtp = empty.mtp;
      c.name = variant == 2 ? "MTP off" : c.name;
      c.kv_ctx = ctx;
      auto s = classify(sub, c, policy);
      s.cards = ids;
      s.max_ctx = limit;
      if (ctx < sub.ctx) {
        s.guidance.push_back("context limited from " + std::to_string(sub.ctx) + " to " + std::to_string(ctx) +
                            ": requested KV does not fit VRAM after the mode's fixed/state reservations; RAM KV is not certified");
        s.guidance.push_back("alternatives: default fp16 KV mode or add a card (keep current KV precision)");
      }
      out.push_back(s);
      if (!s.a_boundary) continue;
      // The second boundary trial frees only the missing margin. Prefer free RAM, then RAM occupied by PLE,
      // then SSD; do not deduct m again from the first candidate or change any runtime allocation.
      const uint64_t move = std::min(c.expert_vram, policy.margin - s.headroom);
      if (!move) continue;
      Candidate b = c;
      b.name += " (A boundary RAM trial)";
      b.expert_vram -= move;
      const uint64_t ram_free = s.budget.ram_have > s.budget.ram_need ? s.budget.ram_have - s.budget.ram_need : 0;
      const uint64_t to_ram = std::min(move, ram_free + b.ple_ram);
      const uint64_t from_ple = to_ram > ram_free ? to_ram - ram_free : 0;
      b.expert_ram += to_ram;
      b.ple_ram -= from_ple;
      auto alternative = classify(sub, b, policy);
      alternative.cards = ids;
      alternative.max_ctx = limit;
      alternative.spill_alternative = true;
      alternative.a_boundary = true;
      alternative.rho = sub.routed_expert ? static_cast<double>(b.expert_vram) / static_cast<double>(sub.routed_expert) : 1;
      alternative.property = alternative.multi_card ? "E" : alternative.budget.hit >= policy.hit_threshold ? "B" : "C";
      alternative.guidance.insert(alternative.guidance.end(), s.guidance.begin(), s.guidance.end());
      out.push_back(std::move(alternative));
    }
  }
  return out;
}

void print_startup(const std::vector<StartupCandidate>& cs, const BranchInputs& policy) {
  std::printf("Startup feasibility/properties: m %.3f GB, theta_h %.3f [assumptions; no timing ranking]\n",
              gb(policy.margin), policy.hit_threshold);
  for (const auto& s : cs) {
    std::printf("  cards");
    for (int i : s.cards) std::printf(" %d", i);
    std::printf(" | %s | %s %s%s%s%s%s%s | ctx %d/%d | rho %.3f, spare %.3f GB | SSD E %.3f PLE %.3f KV %.3f state %.3f GB\n",
                s.placement.name.c_str(), s.feasible ? "fits" : "REJECT", s.property.c_str(), s.multi_card ? "+multi" : "",
                s.a_boundary ? "+A-boundary" : "", s.d ? "+D" : "", s.ple_ssd ? "+PLE-SSD" : "", s.kv_ssd ? "+KV-SSD(L)" : "",
                s.placement.kv_ctx, s.requested_ctx, s.rho, gb(s.headroom), gb(s.budget.ssd_expert), gb(s.budget.ssd_ple),
                gb(s.budget.ssd_kv), gb(s.budget.ssd_state));
    for (const auto& n : s.budget.notes) std::printf("      note: %s\n", n.c_str());
    for (const auto& n : s.guidance) std::printf("      %s\n", n.c_str());
  }
}

std::vector<Candidate> candidates(const Inputs& in) {
  std::vector<Candidate> out;
  const Result r = compute(in);  // v0 order
  Candidate a;
  a.name = "experts first (v0)";
  a.expert_vram = r.expert_vram, a.expert_ram = r.expert_ram, a.ple_ram = r.ple_ram;
  a.expert_vram_per_card = r.expert_vram_per_card;
  out.push_back(a);
  Candidate b = a;  // half of the RAM experts' share moved to PLE rows (the PLE rows are on every token's path)
  b.name = "PLE first (part)";
  const uint64_t move = std::min(a.expert_ram / 2, in.ple_table - std::min(in.ple_table, a.ple_ram));
  b.expert_ram -= move;
  b.ple_ram += move;
  out.push_back(b);
  Inputs in_nomtp = in;
  in_nomtp.mtp_bytes = 0;
  in_nomtp.mtp_head_bytes = 0;
  const Result r_nomtp = compute(in_nomtp);
  Candidate c;  // recompute whole budget with drafter disabled so VRAM deficits and APU unified RAM stay consistent
  c.name = "MTP off";
  c.mtp = MtpMode::Off;
  c.expert_vram = r_nomtp.expert_vram;
  c.expert_vram_per_card = r_nomtp.expert_vram_per_card;
  c.expert_ram = r_nomtp.expert_ram;
  c.ple_ram = r_nomtp.ple_ram;
  out.push_back(c);
  return out;
}

void print_candidates(const Inputs& in, const std::vector<Candidate>& cs) {
  std::printf("Candidates (whole budget, SSD demand of experts + PLE + KV) [estimates]\n");
  for (const auto& c : cs) {
    const Evaluation e = evaluate(in, c);
    std::printf("  %-20s %s %-3s VRAM %.1f/%.1f GB RAM %.1f/%.1f GB | experts V %.1f R %.1f S %.1f GB, PLE R %.1f S %.1f GB | "
                "h %.3f, SSD/token: experts %.1f MB, PLE %.1f reads%s\n",
                c.name.c_str(), e.fits ? "fits" : "NO  ", e.regime.c_str(), gb(e.vram_need), gb(e.vram_have), gb(e.ram_need),
                gb(e.ram_have), gb(c.expert_vram), gb(c.expert_ram), gb(e.ssd_expert), gb(c.ple_ram), gb(e.ssd_ple), e.hit,
                e.ssd_expert_bytes_per_token / 1e6, e.ssd_ple_reads_per_token, c.mtp == MtpMode::Off ? ", MTP off" : "");
    for (const auto& n : e.notes) std::printf("      note: %s\n", n.c_str());
  }
}

void print(const Inputs& in, const Result& r) {
  std::printf("Ledger ([assumption] values are replaced by probe measurements as they land)\n");
  std::printf("  cards:");
  for (const auto& c : in.cards) std::printf(" [%s %.1f GB]", c.label.c_str(), gb(c.vram));
  std::printf("   RAM %.1f GB (reserve %.1f GB [assumption])   context %d\n", gb(in.ram_total), gb(in.ram_reserved), in.ctx);
  std::printf("  one-time VRAM %.2f GB = dense %.2f + MTP %.2f + KV %.2f (%.1f KB/token) + GDN state %.3f + extra workspace %.3f\n", gb(r.one_time),
              gb(in.dense), gb(in.mtp_bytes), gb(r.kv), static_cast<double>(in.kv_bytes_per_token) / 1e3, gb(in.state_bytes), gb(in.workspace_bytes));
  std::printf("  fixed per card %.2f GB [assumption]; token_embd %.2f GB kept in RAM\n", gb(in.per_card_fixed), gb(in.token_embd));
  std::printf("  routed experts %.2f GB: VRAM %.2f (%.1f %%) / RAM %.2f / SSD %.2f   PLE %.2f GB: RAM %.2f / SSD %.2f\n",
              gb(in.routed_expert), gb(r.expert_vram), 100 * r.vram_fraction, gb(r.expert_ram), gb(r.expert_ssd),
              gb(in.ple_table), gb(r.ple_ram), gb(r.ple_ssd));
  if (in.cards.size() > 1) {
    std::printf("  experts per card:");
    for (size_t k = 0; k < r.expert_vram_per_card.size(); ++k) std::printf(" %.2f", gb(r.expert_vram_per_card[k]));
    std::printf(" GB\n");
  }
  std::printf("  regime %s\n", r.regime.c_str());
  std::printf("Floor per token, T=1 (bytes only; kernel fixed costs and joins excluded)\n");
  std::printf("  h = %.3f at f = %.3f (curve: %s)\n", r.hit, r.vram_fraction, in.hit_curve_label.c_str());
  std::printf("  GPU dense %.2f ms + hit experts %.2f ms (HBM %.0f GB/s)", r.t_dense_ms, r.t_hit_ms, in.bw_hbm);
  if (in.bw_cpu > 0) std::printf("   CPU misses %.2f ms (%.0f GB/s)", r.t_miss_cpu_ms, in.bw_cpu);
  else std::printf("   CPU misses: needs the measured CPU expert rate");
  std::printf("\n");
  const double gpu = r.t_dense_ms + r.t_hit_ms;
  if (in.bw_cpu > 0) {
    const double denom = std::max(gpu, r.t_miss_cpu_ms);
    std::printf("  window floor max(GPU, CPU) = %.2f ms -> %.0f tok/s at one token per window (%s-bound)\n",
                denom, denom > 0.0 ? 1000.0 / denom : 0.0, gpu >= r.t_miss_cpu_ms ? "GPU" : "CPU");
  }
  for (const auto& n : r.notes) std::printf("  note: %s\n", n.c_str());
}

}  // namespace vx::plan
