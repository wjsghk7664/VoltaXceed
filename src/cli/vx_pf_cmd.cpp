// vx prefill / vx pf-kcheck: GPU prefill CLI commands.
//   vx pf-kcheck <model.gguf> [--rows N] [--timing] [engine options]
//   vx pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] [--logits-out P] [--bits-ref P]
//   vx prefill <model.gguf> --prompts FILE[,FILE..] [--chunk C] [--sub S] [--bufs B] [--single] [--kl-ref R1[,R2..]]
//          [--auto-size [--workspace-gb G] [--t-row-us T]]
//          [--check-chunks C1:S1,C2:S2..] [--check-together] [--decode-check N] [--bench N] [--timing]
//          [--warm-out FILE] [engine options: --max-context --max-requests --expert-vram-gb --expert-ram-gb --popularity
//          --load-cpus --load-threads --vram-margin-gb --mode --kv --verify]
// Prompt files hold comma/space separated token ids (as vx run). --kl-ref compares every position's logits with a
// reference logits file (vx ref / vx run --logits-out format: positions x vocab f32), reading the whole file as one
// prompt (teacher forcing in one prefill). --check-chunks reruns each prompt with other (chunk:sub) sizes and compares
// the logits bit-for-bit; --check-together reads all prompts in one run (packed into the same passes) against
// each alone; --decode-check N prefills all but the last N tokens and teacher-forces those N through the decode path
// (Engine::step) to check the state hand-off. --bench measures TTFT (tokens in -> first token out) per prompt.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#if defined(CX_ENABLE_DS41)
#include <cuda_runtime.h>
#include "ds41/ds41_config.h"
#include "ds41/ds41_engine.h"
#include "ds41/ds41_fitq2_engine.h"
#include "ds41/vxds_format.h"
#endif
#include "gemma4/gemma4_engine.h"
#if defined(CX_ENABLE_HY4)
#include "hy4/hy4_backend.h"
#endif
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "gpu/qwen4_fitq2_engine.h"
#include "kern/registry.h"
#include "mistral5/mistral5_engine.h"
#include "model/qwen4exp.h"
#include "multi/multi_engine.h"
#include "multi/split_plan.h"
#include "platform/platform.h"
#include "prefill/prefill.h"
#include "prefill/host_plan.h"
#include "probe/probe.h"
#include "serve/selection_opts.h"

namespace vx {
namespace {

using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d = "") {
  auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
bool has(const Opt& o, const std::string& k) { return o.count(k) > 0; }
std::vector<std::string> split(const std::string& s, char c) {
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
int parse_strict_int(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected integer, got '{}'", label, raw);
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return v;
}

int64_t parse_strict_i64(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<int64_t>(v);
}

uint64_t parse_strict_u64(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty() || s[0] == '-') fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<uint64_t>(v);
}

double parse_strict_double(const std::string& raw, const char* label) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  const std::string s = raw.substr(b, e - b);
  if (s.empty()) fail("{}: expected finite number, got '{}'", label, raw);
  size_t end_pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected finite number, got '{}'", label, raw);
  }
  if (end_pos != s.size() || !std::isfinite(v)) fail("{}: expected finite number, got '{}'", label, raw);
  return v;
}

std::vector<int> int_list(const std::string& s, const char* flag = "list") {
  constexpr int kMaxId = 65535;
  constexpr size_t kMaxExpanded = 4096;
  std::vector<int> out;
  for (const auto& part : split(s, ',')) {
    const size_t d = part.find('-');
    if (d == std::string::npos) {
      const int id = parse_strict_int(part, flag);
      if (id < 0 || id > kMaxId) fail("{} {}: index out of range [0, {}]", flag, id, kMaxId);
      if (out.size() >= kMaxExpanded) fail("{}: exceeds maximum of {} entries", flag, kMaxExpanded);
      out.push_back(id);
    } else {
      if (part.find('-', d + 1) != std::string::npos) fail("{}: invalid range '{}'", flag, part);
      const int lo = parse_strict_int(part.substr(0, d), flag);
      const int hi = parse_strict_int(part.substr(d + 1), flag);
      if (lo < 0 || hi < lo || hi > kMaxId) {
        fail("{}: invalid range '{}' (expected 0 <= lo <= hi <= {})", flag, part, kMaxId);
      }
      const size_t span = static_cast<size_t>(hi - lo) + 1;
      if (span > kMaxExpanded || out.size() + span > kMaxExpanded) {
        fail("{}: range '{}' exceeds maximum of {} entries", flag, part, kMaxExpanded);
      }
      for (int i = lo; i <= hi; ++i) out.push_back(i);
    }
  }
  return out;
}
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(platform::utf8_path(path));
  if (!f) fail("cannot read {}", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  auto push_id = [&](const std::string& tok) {
    const int64_t v = parse_strict_i64(tok, path.c_str());
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
      fail("{}: token id {} out of int32 range", path, v);
    }
    ids.push_back(static_cast<int32_t>(v));
  };
  std::string cur;
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || ch == '-') cur += ch;
    else if (!cur.empty()) push_id(cur), cur.clear();
  }
  if (!cur.empty()) push_id(cur);
  return ids;
}
double now() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// KL(ref || this) over the whole vocabulary in double + both argmaxes (the formula of vx run --kl-ref)
struct Kl {
  double kl = 0;
  size_t am = 0, ar = 0;
  double lr = 0, lt = 0;  // log-sum-exp of the reference / tested logits
};
Kl kl_ref(const float* ref, const float* lg, size_t V) {
  if (V == 0) return {};
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j)
      if (v[j] > m) m = v[j], am = j;
    double s = 0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  Kl k;
  const double lr = lse(ref, k.ar), lt = lse(lg, k.am);
  k.lr = lr, k.lt = lt;
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - lr;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - lt));
  }
  return k;
}

bool s3_repro_requested(const gpu::Config& c) {
  if (std::find(c.tracks_off.begin(), c.tracks_off.end(), "s3") != c.tracks_off.end()) return false;
  const auto it = c.track_opts.find("s3");
  const char* env = std::getenv("VX_S3");
  std::string src;
  if (it != c.track_opts.end()) {
    if (!it->second.empty() && it->second[0] == '+')
      src = (env && *env ? std::string(env) + ";" : std::string()) + it->second.substr(1);
    else
      src = it->second;
  } else if (env) {
    src = env;
  }
  if (src.empty()) return false;
  std::string repro_val, off_val;
  size_t p = 0;
  while (p <= src.size()) {
    size_t q = src.find(';', p);
    if (q == std::string::npos) q = src.size();
    const std::string kv = src.substr(p, q - p);
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      const std::string k = eq == std::string::npos ? kv : kv.substr(0, eq);
      const std::string v = eq == std::string::npos ? "1" : kv.substr(eq + 1);
      if (k == "repro") repro_val = v;
      else if (k == "off") off_val = v;
    }
    p = q + 1;
  }
  return off_val != "1" && repro_val == "1";
}

gpu::Config engine_config(const Opt& o, size_t longest, size_t n_prompts) {
  gpu::Config c;
  c.device = parse_strict_int(get(o, "device", "0"), "--device");
  if (c.device < 0) fail("--device {}: expected >= 0", c.device);
  c.max_requests = parse_strict_int(get(o, "max-requests", std::to_string(std::max<size_t>(2, n_prompts))), "--max-requests");
  if (c.max_requests < 1 || c.max_requests > 4096) fail("--max-requests {}: expected in [1, 4096]", c.max_requests);
  c.max_context = parse_strict_int(get(o, "max-context", std::to_string(longest + 64)), "--max-context");
  if (c.max_context < 2) fail("--max-context {}: expected >= 2", c.max_context);
  c.max_rows = parse_strict_int(get(o, "max-rows", "8"), "--max-rows");
  if (c.max_rows < 1 || c.max_rows > 65536) fail("--max-rows {}: expected in [1, 65536]", c.max_rows);
  c.expert_vram_gb = parse_strict_double(get(o, "expert-vram-gb", "-1"), "--expert-vram-gb");
  if (c.expert_vram_gb > 1e6) fail("--expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
  c.expert_ram_gb = parse_strict_double(get(o, "expert-ram-gb", "-1"), "--expert-ram-gb");
  if (c.expert_ram_gb > 1e6) fail("--expert-ram-gb {}: expected <= 1000000", c.expert_ram_gb);
  c.vram_margin_gb = parse_strict_double(get(o, "vram-margin-gb", "0.5"), "--vram-margin-gb");
  if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6)
    fail("--vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
  c.popularity = get(o, "popularity");
  c.load_threads_explicit = has(o, "load-threads");
  c.load_threads = parse_strict_int(get(o, "load-threads", "16"), "--load-threads");
  if (c.load_threads < 1) fail("--load-threads {}: expected >= 1", c.load_threads);
  if (has(o, "load-cpus")) c.load_cpus = int_list(get(o, "load-cpus"), "--load-cpus");
  const std::string m = kern::resolve_mode_string(
      has(o, "mode") ? std::optional<std::string>(get(o, "mode")) : std::nullopt, "default");
  const kern::ModePreset mp = kern::parse_mode_preset(m, "--mode");
  c.sel.mode = mp.mode;
  c.sel.fast_preset = mp.fast_preset;
  c.sel.lossless_preset = mp.lossless_alias;
  c.sel.verify = has(o, "verify") && get(o, "verify", "1") != "0";
  const std::string dis = get(o, "disable", "");
  kern::validate_selection_csv(get(o, "opt-in"), has(o, "opt-in"), dis, has(o, "disable"));
  if (has(o, "disable") && dis != "none") c.sel.disable = kern::split_selection_csv(dis, "--disable");
  if (c.sel.mode != kern::Mode::Default && dis != "none" && !c.sel.has_disable("*/dense2", false)) {
    c.sel.disable.push_back("*/dense2");
  }
  if (has(o, "opt-in")) c.sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");
  if (has(o, "kv")) {
    const std::string kv = get(o, "kv");
    const auto km = parse_kv_mode(kv);
    if (!km && kv != "auto") fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", kv);
    c.kv_mode = km;
  }
  if (has(o, "single") && !c.sel.has_opt_in("pf_hi")) {
    c.sel.opt_in.push_back("pf_hi");  // hi-only activations: the lossy candidate asked for by name
  }
  c.allow_hdd = has(o, "allow-hdd") && get(o, "allow-hdd", "1") != "0";
  if (has(o, "ple-map") && get(o, "ple-map", "1") != "0") {
    c.ple_direct = false;
    c.ple_direct_mode = 0;
  } else if (has(o, "ple-direct")) {
    const bool on = get(o, "ple-direct", "1") != "0";
    c.ple_direct = on;
    c.ple_direct_mode = on ? 1 : 0;
  }
  if (has(o, "ple-lock")) c.ple_lock = (get(o, "ple-lock", "1") != "0");
  if (has(o, "track-off")) c.tracks_off = split(get(o, "track-off"), ',');  // disable registered engine tracks by name (e.g., s3)
  if (has(o, "track-opt"))  // "s3:off=1;cpus=0-7|..." as vx run
    for (const auto& t : split(get(o, "track-opt"), '|')) {
      const size_t colon = t.find(':');
      if (colon == std::string::npos || colon == 0) fail("--track-opt {}: name:key=value;...", t);
      c.track_opts[t.substr(0, colon)] = t.substr(colon + 1);
    }
  if (s3_repro_requested(c)) c.sel.require_batch_invariance = true;
  serve::apply_cli_selection_overrides(o, c.sel);
  kern::apply_mode_preset(c.sel, mp);
  kern::validate_selection_options(c.sel);
  kern::validate_lossy_env_gates(c.sel, true);
  probe::Result pr;
  probe::Options po;
  po.measure_memory = false;
  po.measure_links = false;
  probe::probe_gpus(pr, po);
  for (const auto& g : pr.gpus)
    if (g.index == c.device) {
      c.card.name = g.name;
      c.card.vram = g.vram_total;
      c.card.cc_major = g.cc_major;
      c.card.cc_minor = g.cc_minor;
      c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
    }
  const uint64_t sim_v = gpu::sim_vram_bytes_for_device(c.device, c.card.vram);
  if (sim_v > 0 && sim_v != c.card.vram) {
    c.card.vram = sim_v;
    c.sim_vram_applied = true;
  }
  return c;
}

gpu::PfConfig pf_config(const Opt& o, const kern::Selection& sel, const kern::CardKey& card) {
  gpu::PfConfig p;
  p.chunk = parse_strict_int(get(o, "chunk", "16384"), "--chunk");
  if (p.chunk < 1) fail("--chunk {}: expected >= 1", p.chunk);
  p.sub = parse_strict_int(get(o, "sub", "4096"), "--sub");
  if (p.sub < 1) fail("--sub {}: expected >= 1", p.sub);
  p.bufs = parse_strict_int(get(o, "bufs", "2"), "--bufs");
  if (p.bufs != 1 && p.bufs != 2) fail("--bufs {}: expected 1 or 2", p.bufs);
  const bool env_pf_hi = (std::getenv("VX_PF_HI") && std::atoi(std::getenv("VX_PF_HI")) != 0);
  const bool opt_pf_hi = (sel.mode == kern::Mode::Default && !sel.require_batch_invariance &&
                          !sel.has_disable("pf_hi") && (sel.has_opt_in("pf_hi") || env_pf_hi));
  const bool auto_pf_hi = gpu::pf_host::pf_hi_auto_default(card.cc_major, card.cc_minor, sel);
  p.hilo = !has(o, "single") && !opt_pf_hi && !auto_pf_hi;
  p.timing = has(o, "timing");
  p.logit_rows = parse_strict_int(get(o, "logit-rows", "8"), "--logit-rows");
  if (p.logit_rows < 1) fail("--logit-rows {}: expected >= 1", p.logit_rows);
  if (has(o, "sel-rows")) {
    p.sel_rows = parse_strict_int(get(o, "sel-rows", "256"), "--sel-rows");
  } else if (card.cc_major == 9 && card.cc_minor == 0 && card.vram >= (32ULL << 30)) {
    const char* env_hsel = std::getenv("VX_HOPPER_SEL_ROWS");
    const int hop_sel = (env_hsel && *env_hsel) ? std::atoi(env_hsel) : 1024;
    p.sel_rows = std::max(256, std::min(hop_sel, std::min(p.sub, 2048)));
  } else {
    p.sel_rows = 256;
  }
  if (p.sel_rows < 1) fail("--sel-rows {}: expected >= 1", p.sel_rows);
  p.workspace_gb = parse_strict_double(get(o, "workspace-gb", "-1"), "--workspace-gb");
  if (p.workspace_gb > 1e6) fail("--workspace-gb {}: expected <= 1000000", p.workspace_gb);
  const std::string idx = get(o, "idx", "tc");
  if (idx != "tc" && idx != "exact") fail("--idx {}: tc or exact", idx);
  p.idx_tc = idx == "tc";
  const std::string at = get(o, "attn", "tc");
  if (at != "tc" && at != "simt") fail("--attn {}: tc or simt", at);
  p.attn_tc = at == "tc";
  p.far_topk = sel.pf_far_topk;
  p.far_near = sel.pf_far_near;
  p.last_dead = sel.pf_lastdead;
  p.route_tau = sel.route_tau;
  return p;
}

using gpu::pf_host::pf_workspace_bytes;

void reserve_prefill(gpu::Config& c, double bytes) {
  if (!std::isfinite(bytes) || bytes < 0 || bytes >= static_cast<double>(std::numeric_limits<int64_t>::max()))
    fail("prefill: invalid workspace reservation");
  c.prefill_workspace_bytes = static_cast<int64_t>(bytes);
}

void print_times(const char* what, size_t n, const gpu::PfTimes& t) {
  std::printf("%s: %zu tokens, TTFT %.3f s = %.1f tok/s | passes %d, host %.3f s, GPU span %.3f s, link %.3f s (%.2f GB, %.2f GB/s), "
              "GPU waited for experts %.3f s\n",
              what, n, t.total_s, t.total_s > 0 ? n / t.total_s : 0.0, t.passes, t.host_s, t.gpu_s, t.link_s, t.link_bytes / 1e9,
              t.link_s > 0 ? t.link_bytes / 1e9 / t.link_s : 0.0, t.wait_s);
  if (t.ph_hc + t.ph_attn + t.ph_experts > 0)
    std::printf("  GPU phases (stamped): PLE %.3f s, HC attn %.3f s, attention %.3f s, HC ffn + router + plan %.3f s, experts %.3f s, "
                "shared + combine %.3f s\n",
                t.ph_ple, t.ph_hc, t.ph_attn, t.ph_route, t.ph_experts, t.ph_shared);
  if (!t.layer_s.empty()) {  // per-layer GPU times (QSA layers 3, 7, ..., 47; remaining layers are GDN)
    double gdn = 0, qsa = 0, mx = 0;
    int ng = 0, nq = 0;
    for (size_t l = 0; l < t.layer_s.size(); ++l) {
      (l % 4 == 3 ? qsa : gdn) += t.layer_s[l];
      (l % 4 == 3 ? nq : ng) += 1;
      mx = std::max(mx, t.layer_s[l]);
    }
    const double passes = t.passes > 0 ? static_cast<double>(t.passes) : 1.0;
    std::printf("  layers (GPU, per pass): GDN mean %.1f ms, QSA mean %.1f ms, max %.1f ms\n", ng ? gdn / ng / passes * 1e3 : 0.0,
                nq ? qsa / nq / passes * 1e3 : 0.0, mx / passes * 1e3);
  }
}

int cmd_pf_kcheck(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx-prefill pf-kcheck <model.gguf> [--rows N] [--timing]");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_model(mf);
  if (mf.is_fitq2() && mb.hp.arch_kind == model::ArchKind::Qwen4Exp) return qwen4_fitq2::run_cli_kcheck(mf, mb, o);
  if (mb.hp.is_mistral5()) return mistral5::run_cli_kcheck(mf, mb, o);
  if (mb.hp.is_gemma4()) return gemma4::run_cli_kcheck(mf, mb, o);
#if defined(CX_ENABLE_HY4)
  if (mb.hp.is_hy4()) return hy4::run_cli_kcheck(parse_strict_int(get(o, "device", "0"), "--device"));
#endif
  gpu::Config c = engine_config(o, 256, 1);
  gpu::PfConfig pc = pf_config(o, c.sel, c.card);
  pc.chunk = std::min(pc.chunk, 4096);
  pc.sub = std::min(pc.sub, 512);
  const bool d2_tap = [] {
    const auto m = platform::env_utf8("VX_DFLASH2_MODEL");
    const auto t = platform::env_utf8("VX_DFLASH2_TAP_DIR");
    return (m && !m->empty()) && !(t && !t->empty());
  }();
  reserve_prefill(c, pf_workspace_bytes(mb, pc, c.max_context, c.max_requests, -1, c.card.cc_major, c.card.cc_minor,
                                        false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap));
  gpu::Engine eng(mf, mb, c);
  gpu::Prefiller pf(eng, pc);
  std::printf("%s\n", pf.report().c_str());
  std::fflush(stdout);
  int f = 0;
  try {
    const int krows = parse_strict_int(get(o, "rows", "64"), "--rows");
    if (krows < 1 || krows > 65536) fail("--rows {}: expected in [1, 65536]", krows);
    f = pf.kernel_check(krows, has(o, "timing"));
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "prefill primary error: %s\n", e.what());
    std::fflush(stderr);
    throw;
  }
  std::printf("prefill kernel check: %d failure(s)\n", f);
  std::fflush(stdout);
  return f == 0 ? 0 : 2;
}

int cmd_prefill(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx-prefill prefill <model.gguf> --prompts FILE[,FILE..] [options] (see src/cli/vx_pf_cmd.cpp)");
#if defined(CX_ENABLE_DS41)
  if (ds41::is_deepseek_v41_model_path(platform::utf8_path(pos[0]))) {
    if (!has(o, "prompts")) fail("usage: vx-prefill prefill <model.gguf> --prompts FILE[,FILE..] [options]");
    // Reject unsupported verification / Qwen4-only options BEFORE loading the model so automation never sees a silent pass!
    static constexpr const char* kUnsupportedDs41PrefillOpts[] = {
        "kl-ref", "kl-dump", "logits-out", "check-chunks", "check-together",
        "check-mixed", "check-window", "decode-check", "bits-ref", "single",
        "warm-out", "auto-size"};
    for (const char* uk : kUnsupportedDs41PrefillOpts) {
      if (has(o, uk)) {
        fail("deepseek_v41: vx-prefill does not support --{} yet (refusing to silently ignore verification/diagnostic option)", uk);
      }
    }
    if (has(o, "kv")) {
      const std::string kv_s = get(o, "kv");
      if (!kv_option_allowed_for_ds41(kv_s)) {
        fail("deepseek_v41: vx-prefill uses native CSA2 KV cache and does not support --kv {}", kv_s);
      }
    }
    struct DsP {
      std::string name;
      std::vector<int32_t> ids;
    };
    std::vector<DsP> ds_ps;
    size_t ds_longest = 0;
    for (const auto& f : split(get(o, "prompts"), ',')) {
      DsP p{f, read_ids(f)};
      if (p.ids.empty()) fail("{}: no token ids", f);
      for (int32_t tk : p.ids) {
        if (tk < 0 || tk >= ds41::Config::kVocabSize) {
          fail("{}: token id {} outside DeepSeek-V4.1 vocab [0, {})", f, tk, ds41::Config::kVocabSize);
        }
      }
      ds_longest = std::max(ds_longest, p.ids.size());
      ds_ps.push_back(std::move(p));
    }
    if (ds_ps.empty()) fail("prefill: no prompt files specified");

    ds41::ResolvedDs41Paths rp;
    std::string rerr;
    const ds41::ResolveDs41Options pf_opts{/*discover_dspark=*/false, /*discover_engram=*/true,
                                           /*discover_vision=*/false};
    if (!ds41::resolve_deepseek_v41_paths(platform::utf8_path(pos[0]), &rp, &rerr, pf_opts)) {
      fail("deepseek_v41: {}", rerr.empty() ? ("failed to resolve checkpoint paths for '" + pos[0] + "'") : rerr);
    }
    if (rp.format == ds41::SourceFormat::Fitq2) {
      return ds41::run_ds41_fitq2_prefill(rp, o);
    }
    if (rp.core_paths.empty()) fail("deepseek_v41: no core shards found for '{}'", pos[0]);
    const int req_ctx = has(o, "max-context")
                            ? parse_strict_int(get(o, "max-context"), "--max-context")
                            : static_cast<int>(std::max<size_t>(8192, ds_longest + 128));
    if (static_cast<size_t>(req_ctx) < ds_longest || req_ctx > ds41::Config::kMaxPosEmbed) {
      fail("deepseek_v41: --max-context {} cannot hold prompt length {} (max {})",
           req_ctx, ds_longest, ds41::Config::kMaxPosEmbed);
    }
    const int chunk_sz = has(o, "chunk") ? std::clamp(parse_strict_int(get(o, "chunk"), "--chunk"), 64, 4096) : 512;
    const int bench_reps = has(o, "bench") ? std::max(1, parse_strict_int(get(o, "bench"), "--bench")) : 1;

    std::vector<int> gpu_ids;
    const std::string st_str = has(o, "stages") ? get(o, "stages") : (has(o, "device") ? get(o, "device") : "");
    if (!st_str.empty() && st_str != "auto") {
      for (const auto& tok : split(st_str, ',')) {
        const size_t colon = tok.find(':');
        const std::string b = (colon == std::string::npos) ? tok : tok.substr(0, colon);
        if (!b.empty()) gpu_ids.push_back(parse_strict_int(b, "--stages/--device"));
      }
    } else {
      int nd = 0;
      if (cudaGetDeviceCount(&nd) == cudaSuccess) {
        for (int d = 0; d < nd; ++d) {
          cudaDeviceProp prop {};
          if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.major < 7) continue;
          cudaSetDevice(d);
          size_t fb = 0, tb = 0;
          if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb >= (6ULL << 30)) gpu_ids.push_back(d);
        }
      }
    }

    Opt eff_o = o;
    if (!has(eff_o, "mode")) {
      if (const char* em = std::getenv("VX_MODE"); em && *em) eff_o["mode"] = em;
      else if (const char* edm = std::getenv("VXDS_MODE"); edm && *edm) eff_o["mode"] = edm;
    }
    const kern::Selection ds_sel = serve::build_serve_selection(eff_o);
    const bool ds_strict = (ds_sel.mode != kern::Mode::Default) || ds_sel.require_batch_invariance;
    const bool ds_fast = !ds_strict && ds_sel.fast_preset;
    const std::string ds_mode_name =
        ds_sel.mode == kern::Mode::Exact
            ? (ds_sel.lossless_preset ? "lossless" : "exact")
            : ((ds_sel.mode == kern::Mode::Reproducible || ds_sel.require_batch_invariance)
                   ? "reproducible"
                   : (ds_sel.fast_preset ? "fast" : "default"));

    auto parse_env_bool_opt = [](const char* name) -> std::optional<bool> {
      return ds41::parse_env_bool(name);
    };
    const std::optional<bool> env_exact_head = parse_env_bool_opt("VX_DS41_EXACT_HEAD");
    const std::optional<bool> env_fp8_lm_head = parse_env_bool_opt("VXDS_FP8_LM_HEAD");
    const std::optional<bool> env_fp8_markov_head = parse_env_bool_opt("VXDS_FP8_MARKOV_HEAD");
    const int smart_nv3_pct = []() -> int {
      const char* raw = std::getenv("VXDS_SMART_VRAM_NV3");
      if (!raw || !*raw) return 0;
      const int v = std::atoi(raw);
      if (v <= 0) return 0;
      return (v > 100) ? 100 : v;
    }();

    ds41::PipelineConfig pcfg;
    pcfg.l_begin = 0;
    pcfg.l_end = ds41::Config::kNumLayers;
    pcfg.max_ctx = req_ctx;
    pcfg.max_chunk = std::min(chunk_sz, req_ctx);
    pcfg.gpu_ids = std::move(gpu_ids);
    pcfg.vxds_path = rp.core_paths.front();
    if (rp.core_paths.size() > 1) {
      pcfg.extra_vxds_paths.assign(rp.core_paths.begin() + 1, rp.core_paths.end());
    }
    pcfg.engram_meta_bin_path = rp.engram_meta_bin_path;
    pcfg.engram_path = rp.engram_path;
    pcfg.vision_path.clear();  // Pure text prefill benchmark omits unused ViT/DSpark VRAM reservations
    pcfg.dspark_path.clear();
    pcfg.embed_for_dspark_path.clear();
    pcfg.popularity_path = has(o, "popularity") ? platform::utf8_path(get(o, "popularity")) : rp.popularity_path;
    if (pcfg.popularity_path.empty()) {
      pcfg.popularity_path = ds41::find_bundled_asset({}, "VXDS_POPULARITY", "deepseek_v41_popularity_L0_39.bin");
    }
    if (has(eff_o, "aux-peer")) {
      pcfg.aux_peer = std::string(cli::trim_ascii(get(eff_o, "aux-peer")));
    } else if (const char* eap = std::getenv("VXDS_AUX_PEER"); eap && *eap) {
      pcfg.aux_peer = std::string(cli::trim_ascii(eap));
    }
    if (has(eff_o, "pp-peer")) {
      pcfg.pp_peer = std::string(cli::trim_ascii(get(eff_o, "pp-peer")));
    } else if (const char* epp = std::getenv("VXDS_PP_PEER"); epp && *epp) {
      pcfg.pp_peer = std::string(cli::trim_ascii(epp));
    }
    pcfg.pin_host_ram = true;
    pcfg.strict_lossless = ds_strict;

    if (ds_strict) {
      if (env_exact_head.has_value() && !*env_exact_head) {
        fail("deepseek_v41: VX_DS41_EXACT_HEAD=0 conflicts with {} mode (strict lossless FP16 head required)", ds_mode_name);
      }
      if (env_fp8_lm_head.has_value() && *env_fp8_lm_head) {
        fail("deepseek_v41: VXDS_FP8_LM_HEAD=1 is lossy and cannot be used in {} mode", ds_mode_name);
      }
      if (env_fp8_markov_head.has_value() && *env_fp8_markov_head) {
        fail("deepseek_v41: VXDS_FP8_MARKOV_HEAD=1 is lossy and cannot be used in {} mode", ds_mode_name);
      }
      if (!pcfg.aux_peer.empty()) {
        if (const auto env_raux_fp32 = parse_env_bool_opt("VXDS_REMOTE_AUX_FP32"); env_raux_fp32.has_value() && !*env_raux_fp32) {
          fail("deepseek_v41: VXDS_REMOTE_AUX_FP32=0 is lossy and cannot be used in {} mode", ds_mode_name);
        }
      }
      if (smart_nv3_pct > 0) {
        fail("deepseek_v41: VXDS_SMART_VRAM_NV3={} is lossy and cannot be used in {} mode", smart_nv3_pct, ds_mode_name);
      }
      if (const char* ets = std::getenv("VXDS_TAIL_SKIP"); ets && *ets && std::atoi(ets) > 0) {
        fail("deepseek_v41: VXDS_TAIL_SKIP={} is lossy and cannot be used in {} mode", ets, ds_mode_name);
      }
      pcfg.exact_head = true;
    } else {
      bool use_fp8_lm = true;
      if (env_exact_head.has_value()) use_fp8_lm = !*env_exact_head;
      if (env_fp8_lm_head.has_value()) use_fp8_lm = *env_fp8_lm_head;
      pcfg.exact_head = !use_fp8_lm;
    }

    if (has(eff_o, "ced-min")) pcfg.ced_min = (get(eff_o, "ced-min", "1") != "0");
    else if (const auto ec = parse_env_bool_opt("VXDS_CED_MIN"); ec.has_value()) pcfg.ced_min = *ec;
    else pcfg.ced_min = true;

    const char* ef_ds = std::getenv("VXDS_PF_FAR_TOPK");
    const char* ef_vx = std::getenv("VX_PF_FAR_TOPK");
    if (ds_strict) {
      if (ef_ds && *ef_ds && std::atoi(ef_ds) > 0) {
        fail("deepseek_v41: VXDS_PF_FAR_TOPK={} is lossy and cannot be used in {} mode", ef_ds, ds_mode_name);
      }
      if (ef_vx && *ef_vx && std::atoi(ef_vx) > 0) {
        fail("deepseek_v41: VXDS_PF_FAR_TOPK={} is lossy and cannot be used in {} mode", ef_vx, ds_mode_name);
      }
    }
    if (ds_sel.pf_far_topk >= 0) pcfg.pf_far_topk = ds_sel.pf_far_topk;
    else if (ef_ds && *ef_ds) pcfg.pf_far_topk = std::atoi(ef_ds);
    else if (ef_vx && *ef_vx) pcfg.pf_far_topk = std::atoi(ef_vx);
    else pcfg.pf_far_topk = (ds_fast && !ds_sel.has_disable("pf_far")) ? 2 : 0;
    if (pcfg.pf_far_topk < 0 || pcfg.pf_far_topk >= ds41::Config::kNumExpertsPerTok) {
      fail("deepseek_v41: --pf-far-topk {} outside [0, {})", pcfg.pf_far_topk, ds41::Config::kNumExpertsPerTok);
    }
    if (ds_strict && pcfg.pf_far_topk > 0) {
      fail("deepseek_v41: --pf-far-topk {} cannot be used in {} mode", pcfg.pf_far_topk, ds_mode_name);
    }

    if (ds_sel.pf_far_near >= 0) pcfg.pf_far_near = ds_sel.pf_far_near;
    else if (const char* en = std::getenv("VXDS_PF_FAR_NEAR"); en && *en) pcfg.pf_far_near = std::max(0, std::atoi(en));
    else if (const char* en2 = std::getenv("VX_PF_FAR_KEEP"); en2 && *en2) pcfg.pf_far_near = std::max(0, std::atoi(en2));
    else pcfg.pf_far_near = 4096;

    if (const char* et = std::getenv("VXDS_ROUTE_TAU"); et && *et) {
      const double tv = parse_strict_double(et, "VXDS_ROUTE_TAU");
      if (!std::isfinite(tv) || tv < 0.0 || tv >= 1.0) fail("VXDS_ROUTE_TAU={}: expected in [0, 1)", et);
      if (ds_strict && tv > 0.0) {
        fail("deepseek_v41: VXDS_ROUTE_TAU={} is lossy and cannot be used in {} mode", et, ds_mode_name);
      }
      pcfg.route_tau = (ds_sel.route_tau > 0.0f || has(eff_o, "route-tau")) ? ds_sel.route_tau : static_cast<float>(tv);
    } else if (ds_sel.route_tau > 0.0f || has(eff_o, "route-tau")) {
      pcfg.route_tau = ds_sel.route_tau;
    }
    if (ds_strict && pcfg.route_tau > 0.0f) {
      fail("deepseek_v41: --route-tau {} cannot be used in {} mode", pcfg.route_tau, ds_mode_name);
    }

    const std::optional<bool> env_w2_q8 = parse_env_bool_opt("VXDS_W2_Q8");
    if (ds_strict && env_w2_q8.has_value() && *env_w2_q8) {
      fail("deepseek_v41: VXDS_W2_Q8=1 is lossy and cannot be used in {} mode", ds_mode_name);
    }
    if (has(eff_o, "w2-q8")) pcfg.w2_q8 = (get(eff_o, "w2-q8", "0") != "0");
    else if (env_w2_q8.has_value()) pcfg.w2_q8 = *env_w2_q8;
    else pcfg.w2_q8 = false;
    if (ds_strict && pcfg.w2_q8) fail("deepseek_v41: --w2-q8 1 cannot be used in {} mode", ds_mode_name);

    const double t_load0 = now();
    ds41::Ds41StagePipeline pipe;
    std::string ierr;
    if (!pipe.init(pcfg, &ierr)) {
      fail("deepseek_v41 prefill init failed: {}", ierr.empty() ? "unknown initialization error" : ierr);
    }
    const bool actual_exact_lm_head = pipe.actual_exact_head();
    std::printf("%sds41 prefill policy: mode=%s strict_lossless=%d exact_head=%d smart_nv3=%d ced_min=%d pf_far=%d@%d route_tau=%.2f w2_q8=%d%s%s\nload: %.2f s\n",
                pipe.topology_summary().c_str(),
                ds_mode_name.c_str(),
                pcfg.strict_lossless ? 1 : 0,
                actual_exact_lm_head ? 1 : 0, smart_nv3_pct, pcfg.ced_min ? 1 : 0, pcfg.pf_far_topk, pcfg.pf_far_near,
                pcfg.route_tau, pcfg.w2_q8 ? 1 : 0,
                pcfg.aux_peer.empty() ? "" : " aux_peer=",
                pcfg.aux_peer.empty() ? "" : pcfg.aux_peer.c_str(),
                now() - t_load0);

    ds41::SamplingParams samp {};
    samp.temperature = 0.0f;
    samp.top_p = 1.0f;
    samp.relax_r = 0.0f;

    for (const auto& prm : ds_ps) {
      const int n_tok = static_cast<int>(prm.ids.size());
      const int total_runs = (bench_reps > 1) ? (1 + bench_reps) : 1;
      double best_s = std::numeric_limits<double>::infinity();
      std::vector<double> times_s;
      int32_t next_tok = -1;
      const int eff_chunk = std::max(1, pipe.max_chunk());
      for (int r = 0; r < total_runs; ++r) {
        pipe.reset_kv();
        const double t0 = now();
        int done = 0;
        while (done < n_tok) {
          const int ch = std::min(eff_chunk, n_tok - done);
          int32_t n_acc = 0;
          int32_t acc[ds41::Config::kMaxSpecWindow] = {};
          float dconf[ds41::Config::kMaxSpecWindow] = {};
          std::string ferr;
          if (!pipe.forward_single_node(
                  prm.ids.data() + done, ch, done,
                  nullptr, nullptr, /*is_prefill=*/true, /*run_dspark=*/false, samp,
                  nullptr, &n_acc, acc, nullptr, dconf, &ferr, nullptr, nullptr, nullptr, n_tok)) {
            fail("deepseek_v41 prefill forward failed: {}", ferr);
          }
          next_tok = acc[0];
          done += ch;
        }
        const double dt = now() - t0;
        if (total_runs == 1 || r > 0) {
          best_s = std::min(best_s, dt);
          times_s.push_back(dt);
        }
      }
      std::sort(times_s.begin(), times_s.end());
      const double med_s = times_s[times_s.size() / 2];
      const double peak_tps = static_cast<double>(n_tok) / std::max(1e-9, best_s);
      const double med_tps = static_cast<double>(n_tok) / std::max(1e-9, med_s);
      std::printf("prefill %s: %d tokens | best %.1f ms (%.1f tok/s) | median %.1f ms (%.1f tok/s) | next=%d\n",
                  prm.name.c_str(), n_tok, best_s * 1e3, peak_tps, med_s * 1e3, med_tps, next_tok);
      std::fflush(stdout);
    }
    return 0;
  }
#endif
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_model(mf);
#if defined(CX_ENABLE_HY4)
  if (mb.hp.is_hy4()) return hy4::run_cli_prefill(mf, mb, o);
#endif
  if (!has(o, "prompts")) fail("usage: vx-prefill prefill <model.gguf> --prompts FILE[,FILE..] [options] (see src/cli/vx_pf_cmd.cpp)");
  if (mf.is_fitq2() && mb.hp.arch_kind == model::ArchKind::Qwen4Exp) return qwen4_fitq2::run_cli_prefill(mf, mb, o);
  if (mb.hp.is_mistral5()) return mistral5::run_cli_prefill(mf, mb, o);
  if (mb.hp.is_gemma4()) return gemma4::run_cli_prefill(mf, mb, o);
  struct P {
    std::string name;
    std::vector<int32_t> ids;
  };
  std::vector<P> ps;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    P p{f, read_ids(f)};
    if (p.ids.empty()) fail("{}: no token ids", f);
    longest = std::max(longest, p.ids.size());
    ps.push_back(std::move(p));
  }
  if (ps.empty()) fail("prefill: no prompt files specified");
  gpu::Config c = engine_config(o, longest, ps.size());
  gpu::PfConfig pc = pf_config(o, c.sel, c.card);
  if (!has(o, "bufs")) {
    double layer_max = 0.0;
    for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
    const char* env_bufs = std::getenv("VX_PF_BUFS");
    if (env_bufs && (std::atoi(env_bufs) == 1 || std::atoi(env_bufs) == 2)) {
      pc.bufs = std::atoi(env_bufs);
    } else if (gpu::pf_host::pf_should_auto_1buf(layer_max, c.card.vram)) {
      pc.bufs = 1;
    }
  }
  // --auto-size: the workspace budget is fixed before the load (--workspace-gb, else the bound of --chunk / --sub), so
  // the expert cache and with it the stream per pass are known after it; then (chunk, sub-chunk) inside the budget
  const bool auto_size = has(o, "auto-size");
  const bool d2_tap = [] {
    const auto m = platform::env_utf8("VX_DFLASH2_MODEL");
    const auto t = platform::env_utf8("VX_DFLASH2_TAP_DIR");
    return (m && !m->empty()) && !(t && !t->empty());
  }();
  const double budget = pc.workspace_gb >= 0 ? pc.workspace_gb * 1e9
                                             : pf_workspace_bytes(mb, pc, c.max_context, c.max_requests, -1, c.card.cc_major, c.card.cc_minor,
                                                                  false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap);
  const double ws = auto_size ? budget : pf_workspace_bytes(mb, pc, c.max_context, c.max_requests, -1, c.card.cc_major, c.card.cc_minor,
                                                            false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap);
  if (has(o, "stages")) {
    // Multi-GPU TP+EP, Hybrid (PP + TP+EP), or Pipeline S4 prefill via MultiEngine.
    // Leave prefill_workspace_bytes unset (-1) unless --workspace-gb is explicitly given so split_plan
    // keeps all-VRAM expert placement (0 misses) instead of withholding a full single-GPU streaming buffer per card.
    if (pc.workspace_gb >= 0) reserve_prefill(c, pc.workspace_gb * 1e9);
    if (!pc.hilo && !c.sel.has_disable("pf_hi") && !c.sel.has_opt_in("pf_hi")) {
      c.sel.opt_in.push_back("pf_hi");
    }
    c.prefill_allowed = true;
    const multi::PipelineConfig pcfg = multi::pipeline_from_options(o, c, mf, mb, nullptr);
    if (pcfg.stages.size() == 1) {
      c.device = pcfg.stages[0].device;
    } else if (pcfg.stages.size() >= 2) {
      for (const char* ignored_flag : {"chunk", "sub", "bufs", "attn", "auto-size", "check", "debug-layers"}) {
        if (has(o, ignored_flag)) {
          std::fprintf(stderr, "vx-prefill: note: --%s is single-GPU only and ignored with multi-GPU --stages\n",
                       ignored_flag);
        }
      }
      const double tl_m = now();
      multi::MultiEngine me(mf, mb, pcfg);
      const char* link_str = (me.is_tp_ep() || me.is_hybrid())
                                 ? (me.tp_ep_host_link() ? "host" : "p2p")
                                 : me.config().link.c_str();
      std::printf("load %.1f s (multi-GPU %zu stages, mode=%s, link=%s)\n%s",
                  now() - tl_m, me.n_stages(), multi::parallel_mode_name(me.config().mode),
                  link_str, me.load_report().c_str());
      std::fflush(stdout);
      std::vector<gpu::Engine*> st_ptrs;
      st_ptrs.reserve(me.n_stages());
      for (size_t k = 0; k < me.n_stages(); ++k) st_ptrs.push_back(&me.stage(k));
      std::vector<gpu::PfHybridGroup> hgroups;
      if (me.is_hybrid()) {
        hgroups.reserve(me.groups().size());
        for (size_t g = 0; g < me.groups().size(); ++g) {
          const auto& sg = me.group(g);
          hgroups.push_back({sg.stage_begin, sg.stage_end, me.group_tp_ep_host_link(g)});
        }
      }
      const int rep = has(o, "bench") ? parse_strict_int(get(o, "bench", "2"), "--bench") : 1;
      if (rep < 1) fail("--bench {}: expected >= 1", rep);
      for (size_t i = 0; i < ps.size(); ++i) {
        for (int k = 0; k < rep; ++k) {
          const int rq = me.open_request();
          if (rq < 0) fail("prefill multi-GPU: no free request slot");
          gpu::PfRequest r;
          r.req = rq;
          r.tokens = ps[i].ids;
          int32_t next_tok = -1;
          gpu::PfTimes t{};
          if (me.is_tp_ep()) {
            t = gpu::pf_run_tpep_stages(st_ptrs, {r}, me.tp_ep_host_link(), &next_tok);
          } else if (me.is_hybrid()) {
            t = gpu::pf_run_hybrid_stages(st_ptrs, hgroups, {r}, &next_tok);
          } else {
            t = gpu::pf_run_pp_stages(st_ptrs, {r}, &next_tok);
          }
          me.close_request(rq);
          print_times(std::format("bench {} #{}", ps[i].name, k).c_str(), ps[i].ids.size(), t);
          std::printf("  next token %d (%s %zu stages, %s)\n", next_tok,
                      multi::parallel_mode_name(me.config().mode), me.n_stages(), link_str);
          std::fflush(stdout);
        }
      }
      me.close();
      std::printf("prefill: 0 failure(s)\n");
      std::fflush(stdout);
      return 0;
    }
  }
  reserve_prefill(c, ws);
  std::printf("prefill workspace bound %.2f GB left free next to the %.2f GB margin\n", ws / 1e9, c.vram_margin_gb);
  const double tl = now();
  gpu::Engine eng(mf, mb, c);
  std::printf("load %.1f s\n%s", now() - tl, eng.load_report().c_str());
  if (auto_size) {
    const gpu::PfStream st = gpu::pf_stream(eng);
    const double t_row = parse_strict_double(get(o, "t-row-us", "1000"), "--t-row-us");
    if (t_row <= 0.0) fail("--t-row-us {}: expected > 0", t_row);
    // the budget, but never more than the card has free after the load (minus 0.3 GB, the Prefiller's own rule): at
    // 256K the KV and the dense weights leave less than the bound even with no expert cached
    const double room = std::min(budget, st.free_bytes - 0.3e9);
    const gpu::PfSize z = gpu::pick_chunk_sub(room, st.link_s, st.layers, t_row, c.max_context, [&](int ch, int sb) {
      gpu::PfConfig q = pc;
      q.chunk = ch;
      q.sub = sb;
      return pf_workspace_bytes(mb, q, c.max_context, c.max_requests, st.layer_max_bytes, c.card.cc_major, c.card.cc_minor,
                                false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap);
    });
    std::printf("auto size: budget %.2f GB (free %.2f GB), stream %.2f s/pass over %d layers (max layer %.3f GB), t(4096) %.0f us/row -> chunk %d, "
                "sub-chunk %d, %.0f us/row\n",
                room / 1e9, st.free_bytes / 1e9, st.link_s, st.layers, st.layer_max_bytes / 1e9, t_row, z.chunk, z.sub, z.us_per_row);
    std::printf("  candidates (sub-chunk/chunk:us per row):%s\n", z.note.c_str());
    pc.chunk = z.chunk;
    pc.sub = z.sub;
    pc.workspace_gb = room / 1e9;
  }
  gpu::Prefiller pf(eng, pc);
  std::printf("%s\n", pf.report().c_str());
  std::fflush(stdout);
  int fails = 0;
  try {
  if (has(o, "debug-layers")) {  // first N tokens of the first prompt
    const int nd = parse_strict_int(get(o, "debug-layers"), "--debug-layers");
    if (nd < 1) fail("--debug-layers {}: expected >= 1", nd);
    std::vector<int32_t> t(ps[0].ids.begin(), ps[0].ids.begin() + std::min<size_t>(static_cast<size_t>(nd), ps[0].ids.size()));
    pf.debug_layers(t);
    return 0;
  }
  const bool keep = has(o, "kl-ref") || has(o, "check-chunks") || has(o, "check-together") || has(o, "check-mixed") || has(o, "check-window") ||
                    has(o, "logits-out");
  // one prompt alone through the prefill (all logits when kept)
  auto read_one = [&](const P& p, int chunk, int sub, gpu::PfTimes* t) {
    gpu::PfRequest r;
    r.req = eng.open_request();
    if (r.req < 0) fail("prefill: no free request slot");
    r.tokens = p.ids;
    r.all_logits = keep;
    std::vector<gpu::PfRequest> v{std::move(r)};
    const gpu::PfTimes tt = pf.run(v, chunk, sub);
    if (t) *t = tt;
    eng.close_request(v[0].req);
    return std::move(v[0]);
  };
  std::vector<gpu::PfRequest> base(ps.size());
  if (keep)
    for (size_t i = 0; i < ps.size(); ++i) {
      gpu::PfTimes t;
      base[i] = read_one(ps[i], 0, 0, &t);
      print_times(std::format("read {}", ps[i].name).c_str(), ps[i].ids.size(), t);
      std::printf("  next token %d\n", base[i].next);
    }
  if (has(o, "logits-out"))
    for (size_t i = 0; i < ps.size(); ++i) {
      const std::string out_p = std::format("{}.{}.f32", get(o, "logits-out"), i);
      std::ofstream f(platform::utf8_path(out_p), std::ios::binary);
      if (!f) fail("cannot write {}", out_p);
      for (const auto& r : base[i].logits) f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * 4));
      if (!f) fail("write failed for {}", out_p);
    }
  // 1. reference comparison (TF KL + argmax agreement per position)
  if (has(o, "kl-ref")) {
    const auto refs = split(get(o, "kl-ref"), ',');
    if (refs.size() != ps.size()) fail("--kl-ref needs one file per prompt");
    // --kl-dump F: per-position evaluation format (matching src/cli/vx_gpu_cmd.cpp): positions with a next
    // token, NLL of that token, argmax, KL(ref || prefill), and the reference's argmax and NLL.
    std::ofstream dump;
    if (has(o, "kl-dump")) {
      dump.open(platform::utf8_path(get(o, "kl-dump")));
      if (!dump) fail("cannot write {}", get(o, "kl-dump"));
      dump << "seg\tpos\tnll\targmax\tkl\tref_argmax\tref_nll\n";
    }
    for (size_t i = 0; i < ps.size(); ++i) {
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("cannot read {}", refs[i]);
      const auto& lg = base[i].logits;
      const size_t V = lg.empty() ? 0 : lg[0].size();
      std::vector<float> rb(V);
      double sum = 0, mx = 0;
      size_t n = 0, agree = 0, first_dis = SIZE_MAX;
      std::vector<double> kls;
      for (size_t p = 0; p < lg.size(); ++p) {
        if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) break;
        const Kl k = kl_ref(rb.data(), lg[p].data(), V);
        if (dump && p + 1 < ps[i].ids.size()) {
          const int32_t nx = ps[i].ids[p + 1];
          if (nx < 0 || static_cast<size_t>(nx) >= V)
            fail("kl-ref: prompt token {} at pos {} out of vocabulary bounds (0..{})", nx, p + 1, V);
          dump << std::format("{}\t{}\t{:.7f}\t{}\t{:.9g}\t{}\t{:.7f}\n", i, p, k.lt - lg[p][static_cast<size_t>(nx)], k.am, k.kl, k.ar,
                              k.lr - rb[static_cast<size_t>(nx)]);
        }
        sum += k.kl, mx = std::max(mx, k.kl), ++n;
        kls.push_back(k.kl);
        if (k.am == k.ar) ++agree;
        else if (first_dis == SIZE_MAX) first_dis = p;
      }
      std::string b;
      for (size_t p0 = 0; p0 < kls.size(); p0 += 32) {
        double sb = 0;
        size_t nb = 0;
        for (size_t p = p0; p < std::min(kls.size(), p0 + 32); ++p) sb += kls[p], ++nb;
        b += std::format(" [{}-{}] {:.2e}", p0, p0 + nb - 1, sb / static_cast<double>(nb));
      }
      std::printf("     KL by position:%s\n", b.c_str());
      std::sort(kls.begin(), kls.end());
      const double p99 = kls.empty() ? 0 : kls[std::min(kls.size() - 1, static_cast<size_t>(0.99 * kls.size()))];
      const bool ok = n > 0 && sum / n <= 1e-3;
      fails += !ok;
      std::printf("%s kl-ref %s vs prefill of %s: %zu positions, KL mean %.3g p99 %.3g max %.3g, argmax agree %zu/%zu%s\n",
                  ok ? "ok  " : "FAIL", refs[i].c_str(), ps[i].name.c_str(), n, n ? sum / n : 0.0, p99, mx, agree, n,
                  first_dis == SIZE_MAX ? "" : std::format(" (first disagreement at position {})", first_dis).c_str());
    }
  }
  // 2. chunk-size invariance: other (chunk:sub) sizes give the same bits for every position
  auto same = [&](const gpu::PfRequest& a, const gpu::PfRequest& b, size_t& diff, size_t& first) {
    diff = 0, first = SIZE_MAX;
    const size_t np = std::min(a.logits.size(), b.logits.size());
    for (size_t p = 0; p < np; ++p)
      if (std::memcmp(a.logits[p].data(), b.logits[p].data(), a.logits[p].size() * 4) != 0) {
        ++diff;
        if (first == SIZE_MAX) first = p;
      }
    return diff == 0 && a.logits.size() == b.logits.size() && a.next == b.next;
  };
  if (has(o, "check-chunks")) {
    for (const auto& cs : split(get(o, "check-chunks"), ',')) {
      const auto parts = split(cs, ':');
      if (parts.empty()) fail("--check-chunks: empty entry in '{}'", get(o, "check-chunks"));
      const int ch = parse_strict_int(parts.at(0), "--check-chunks");
      const int sb = parts.size() > 1 ? parse_strict_int(parts[1], "--check-chunks") : 0;
      if (ch < 1 || sb < 0) fail("--check-chunks: invalid chunk:sub '{}'", cs);
      for (size_t i = 0; i < ps.size(); ++i) {
        const auto r = read_one(ps[i], ch, sb, nullptr);
        size_t diff, first;
        const bool ok = same(base[i], r, diff, first);
        fails += !ok;
        std::printf("%s chunk invariance %s: chunk %d sub %d vs chunk %d sub %d, %zu positions, %zu with any bit difference%s\n",
                    ok ? "ok  " : "FAIL", ps[i].name.c_str(), ch, sb, pc.chunk, pc.sub, r.logits.size(), diff,
                    first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
      }
    }
  }
  // 3. all prompts in one run (the same passes) against each alone
  if (has(o, "check-together") && ps.size() > 1) {
    std::vector<gpu::PfRequest> v(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
      v[i].req = eng.open_request();
      if (v[i].req < 0) fail("prefill: no free request slot (--max-requests)");
      v[i].tokens = ps[i].ids;
      v[i].all_logits = true;
    }
    std::vector<gpu::PfRequest> rv(v.rbegin(), v.rend());  // reverse order: other rows, other sub-chunk boundaries
    pf.run(rv);
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& r = rv[ps.size() - 1 - i];
      size_t diff, first;
      const bool ok = same(base[i], r, diff, first);
      fails += !ok;
      std::printf("%s together invariance %s: alone vs %zu prompts in one run (reverse order), %zu positions, %zu with any bit difference%s\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ps.size(), r.logits.size(), diff,
                  first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
      eng.close_request(r.req);
    }
  }
  auto open_req = [&]() -> int {
    const int rq = eng.open_request();
    if (rq < 0) fail("prefill: no free request slot (--max-requests)");
    return rq;
  };
  // 3b. mixed window: prompt 0 read by the prefill while prompt 1's last token rides on the same pass as a decode row;
  // the decode row must give Engine::step's bits, the prefill rows those of prompt 0 alone
  if (has(o, "check-mixed") && ps.size() > 1 && keep) {
    const auto& B = ps[1].ids;
    std::vector<int32_t> head_b(B.begin(), B.end() - 1);
    auto prefill_b = [&]() {
      gpu::PfRequest r;
      r.req = open_req();
      r.tokens = head_b;
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      return v[0].req;
    };
    const int rb = prefill_b();
    std::vector<int32_t> next;
    std::vector<std::vector<float>> lref;
    eng.step({{rb, B.back(), true}}, next, &lref);
    const int32_t next_ref = next[0];
    eng.close_request(rb);
    const int rb2 = prefill_b();
    std::vector<gpu::PfRequest> va(1);
    va[0].req = open_req();
    va[0].tokens = ps[0].ids;
    va[0].all_logits = true;
    std::vector<gpu::PfDecodeRow> dr(1);
    dr[0].req = rb2, dr[0].token = B.back(), dr[0].want_logits = true;
    const gpu::PfTimes tm = pf.run_mixed(va, dr);
    const bool dec_same = dr[0].logits.size() == lref[0].size() &&
                          std::memcmp(dr[0].logits.data(), lref[0].data(), lref[0].size() * 4) == 0 && dr[0].next == next_ref;
    size_t diff, first;
    const bool pf_same = same(base[0], va[0], diff, first);
    fails += !dec_same + !pf_same;
    std::printf("%s mixed window: decode row of %s riding on the prefill of %s vs Engine::step alone: %s (next %d vs %d)\n",
                dec_same ? "ok  " : "FAIL", ps[1].name.c_str(), ps[0].name.c_str(), dec_same ? "same bits" : "DIFFERENT", dr[0].next, next_ref);
    std::printf("%s mixed window: prefill rows of %s with a decode row on the pass vs alone: %zu positions, %zu with any bit difference\n",
                pf_same ? "ok  " : "FAIL", ps[0].name.c_str(), va[0].logits.size(), diff);
    print_times("mixed pass", ps[0].ids.size(), tm);
    eng.close_request(rb2);
    eng.close_request(va[0].req);
  }
  // 3c. window execution check: each prompt as one Prefill window through Engine::run_window against the direct
  // API, bit-for-bit; then a Mixed window (the first prompt's rows + one decode row of the second's request) against the
  // direct API and Engine::step
  if (has(o, "check-window") && keep) {
    auto window_rows = [&](gpu::WindowIn& w, int rq, const std::vector<int32_t>& ids) {
      for (size_t p = 0; p < ids.size(); ++p)
        w.rows.push_back({rq, static_cast<int32_t>(p), 0, p ? static_cast<int32_t>(w.rows.size()) - 1 : -1, ids[p],
                          exec::kRowCommit | exec::kRowLogits});
    };
    auto bits = [&](const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    for (size_t i = 0; i < ps.size(); ++i) {
      const int rq = open_req();
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Prefill;
      window_rows(w, rq, ps[i].ids);
      gpu::StepOut out;
      eng.run_window(w, out);
      eng.close_request(rq);
      size_t diff = 0;
      for (size_t p = 0; p < ps[i].ids.size(); ++p) diff += !bits(out.logits[p], base[i].logits[p]);
      const bool ok = diff == 0 && out.next.back() == base[i].next;
      fails += !ok;
      std::printf("%s prefill window %s: Engine::run_window (S4 track) vs the direct API: %zu positions, %zu with any bit difference, next %d vs %d\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ps[i].ids.size(), diff, out.next.back(), base[i].next);
    }
    if (ps.size() > 1) {
      const auto& B = ps[1].ids;
      std::vector<int32_t> head_b(B.begin(), B.end() - 1);
      auto open_b = [&]() {
        gpu::PfRequest r;
        r.req = open_req();
        r.tokens = head_b;
        std::vector<gpu::PfRequest> v{r};
        pf.run(v);
        return v[0].req;
      };
      const int rb = open_b();
      std::vector<int32_t> next;
      std::vector<std::vector<float>> lref;
      eng.step({{rb, B.back(), true}}, next, &lref);
      eng.close_request(rb);
      const int rb2 = open_b();
      const int ra = open_req();
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Mixed;
      window_rows(w, ra, ps[0].ids);
      w.groups.push_back({0, static_cast<int32_t>(ps[0].ids.size()), ra, exec::GroupKind::Prefill});
      w.rows.push_back({rb2, static_cast<int32_t>(head_b.size()), 0, -1, B.back(), exec::kRowCommit | exec::kRowLogits});
      w.groups.push_back({static_cast<int32_t>(ps[0].ids.size()), 1, rb2, exec::GroupKind::Decode});
      gpu::StepOut out;
      eng.run_window(w, out);
      size_t diff = 0;
      for (size_t p = 0; p < ps[0].ids.size(); ++p) diff += !bits(out.logits[p], base[0].logits[p]);
      const bool dec_same = bits(out.logits.back(), lref[0]) && out.next.back() == next[0];
      fails += (diff != 0) + !dec_same;
      std::printf("%s mixed window (S4 track): prefill rows of %s vs the direct API: %zu with any bit difference\n", diff ? "FAIL" : "ok  ",
                  ps[0].name.c_str(), diff);
      std::printf("%s mixed window (S4 track): decode row of %s vs Engine::step: %s (next %d vs %d)\n", dec_same ? "ok  " : "FAIL",
                  ps[1].name.c_str(), dec_same ? "same bits" : "DIFFERENT", out.next.back(), next[0]);
      eng.close_request(rb2);
      eng.close_request(ra);
    }
  }
  // 4. hand-off to the decode path: prefill all but the last N tokens, teacher-force those N with Engine::step
  if (has(o, "decode-check")) {
    const int nd = parse_strict_int(get(o, "decode-check"), "--decode-check");
    if (nd <= 0) fail("--decode-check must be > 0, got {}", nd);
    const auto refs = has(o, "kl-ref") ? split(get(o, "kl-ref"), ',') : std::vector<std::string>{};
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& ids = ps[i].ids;
      if (static_cast<int>(ids.size()) <= nd) continue;
      gpu::PfRequest r;
      r.req = open_req();
      r.tokens.assign(ids.begin(), ids.end() - nd);
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      std::vector<std::vector<float>> lg;
      for (int k = 0; k < nd; ++k) {
        std::vector<int32_t> next;
        std::vector<std::vector<float>> l1;
        eng.step({{v[0].req, ids[ids.size() - nd + k], true}}, next, &l1);
        lg.push_back(std::move(l1[0]));
      }
      eng.close_request(v[0].req);
      if (refs.empty()) continue;
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("cannot read {}", refs[i]);
      const size_t V = lg[0].size();
      f.seekg(static_cast<std::streamoff>((ids.size() - nd) * V * 4));
      std::vector<float> rb(V);
      double sum = 0, mx = 0;
      size_t agree = 0;
      for (int k = 0; k < nd; ++k) {
        if (!f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) fail("{}: short", refs[i]);
        const Kl kk = kl_ref(rb.data(), lg[k].data(), V);
        sum += kk.kl, mx = std::max(mx, kk.kl), agree += kk.am == kk.ar;
      }
      const bool ok = sum / nd <= 1e-3;
      fails += !ok;
      std::printf("%s decode hand-off %s: prefill %zu tokens, then %d decode steps: KL mean %.3g max %.3g, argmax agree %zu/%d\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ids.size() - nd, nd, sum / nd, mx, agree, nd);
    }
  }
  // 4b. the decode path as the oracle at long context (where no CPU reference exists): every token teacher-forced
  // through Engine::step (the S1 path, which matches src/ref to fp32 rounding) against the prefill's logits of the last K
  // positions; with fp16 KV both paths round the same KV, so the difference is the prefill's own arithmetic
  if (has(o, "oracle-decode")) {
    const int K = parse_strict_int(get(o, "oracle-decode"), "--oracle-decode");
    if (K <= 0) fail("--oracle-decode must be > 0, got {}", K);
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& ids = ps[i].ids;
      const size_t n = ids.size(), k0 = n > static_cast<size_t>(K) ? n - K : 0;
      gpu::PfRequest r;
      r.req = open_req();
      r.tokens = ids;
      r.all_logits = true;
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      eng.close_request(v[0].req);
      const int rd = open_req();
      const double t0 = now();
      double sum = 0, mx = 0;
      size_t agree = 0, cnt = 0;
      for (size_t p = 0; p < n; ++p) {
        std::vector<int32_t> next;
        std::vector<std::vector<float>> l1;
        const bool want = p >= k0;
        eng.step({{rd, ids[p], want}}, next, want ? &l1 : nullptr);
        if (!want) continue;
        const Kl kk = kl_ref(l1[0].data(), v[0].logits[p].data(), l1[0].size());
        sum += kk.kl, mx = std::max(mx, kk.kl), agree += kk.am == kk.ar, ++cnt;
      }
      eng.close_request(rd);
      const bool ok = cnt && sum / cnt <= 1e-3;
      fails += !ok;
      std::printf("%s oracle-decode %s: positions %zu..%zu of %zu, KL(decode || prefill) mean %.3g max %.3g, argmax agree %zu/%zu (decode TF %.0f s)\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), k0, n - 1, n, cnt ? sum / cnt : 0.0, mx, agree, cnt, now() - t0);
    }
  }
  // 5. TTFT benchmark: tokens in -> first token out, last row only
  if (has(o, "bench")) {
    const int rep = parse_strict_int(get(o, "bench", "2"), "--bench");
    if (rep < 1) fail("--bench {}: expected >= 1", rep);
    for (size_t i = 0; i < ps.size(); ++i)
      for (int k = 0; k < rep; ++k) {
        gpu::PfRequest r;
        r.req = open_req();
        r.tokens = ps[i].ids;
        std::vector<gpu::PfRequest> v{r};
        const gpu::PfTimes t = pf.run(v);
        eng.close_request(v[0].req);
        print_times(std::format("bench {} #{}", ps[i].name, k).c_str(), ps[i].ids.size(), t);
        std::printf("  next token %d, flags %u\n", v[0].next, pf.flags());
      }
  }
  // 6. interleaved decode requests alongside a long prefill. --mix D:MODES, MODES from sep (decode alone, then the prefill
  // alone), ride (decode rows on the pass: one token per pass), kN (the prefill yields every N layers to a decode window),
  // bUS (k from a gap budget of US microseconds and the measured layer / decode window times), fPHI (k so that decode
  // windows take the share PHI of the GPU time: k = t_dec (1 - PHI) / (PHI t_layer)). The first prompt is the
  // prefill; the decode requests start from the first 64 tokens of the second prompt (or the first). Per mode: TTFT,
  // the decode token gaps while the prefill runs (p50 / p95 / p99 / max), decode tokens, total tok/s.
  if (has(o, "mix")) {
    const auto spec = split(get(o, "mix"), ':');
    if (spec.empty()) fail("--mix: expected D[:MODES], got empty string");
    const int nd = parse_strict_int(spec[0], "--mix");
    if (nd < 1 || nd > 4096) fail("--mix: decode request count {} out of range [1, 4096]", nd);
    const auto modes = split(spec.size() > 1 ? spec[1] : std::string("sep,k1"), ',');
    const auto& longp = ps[0].ids;
    const auto& shp = ps.size() > 1 ? ps[1].ids : ps[0].ids;
    const size_t sh = std::min<size_t>(64, shp.size());
    std::vector<int> dreq(nd);
    std::vector<int32_t> dtok(nd);
    for (int i = 0; i < nd; ++i) {  // the decode requests: a short prefill each
      gpu::PfRequest r;
      r.req = open_req();
      r.tokens.assign(shp.begin(), shp.begin() + static_cast<std::ptrdiff_t>(sh));
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      dreq[i] = v[0].req, dtok[i] = v[0].next;
    }
    auto decode_step = [&]() {
      std::vector<gpu::StepRow> rows;
      for (int i = 0; i < nd; ++i) rows.push_back({dreq[i], dtok[i], false});
      std::vector<int32_t> next;
      eng.step(rows, next, nullptr);
      for (int i = 0; i < nd; ++i) dtok[i] = next[i];
    };
    auto pct = [](std::vector<double> v, double q) {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5))];
    };
    auto gaps_line = [&](const std::vector<double>& g) {
      return std::format("gaps p50 {:.1f} p95 {:.1f} p99 {:.1f} max {:.1f} ms ({} tokens per request)", pct(g, 0.5) * 1e3, pct(g, 0.95) * 1e3,
                         pct(g, 0.99) * 1e3, g.empty() ? 0.0 : *std::max_element(g.begin(), g.end()) * 1e3, g.size());
    };
    // decode alone (also the decode window time for the budget mode)
    double dec_us = 0;
    {
      std::vector<double> g;
      double t = now();
      for (int s = 0; s < 16; ++s) {
        decode_step();
        const double t1 = now();
        g.push_back(t1 - t), t = t1;
      }
      const double p50 = pct(g, 0.5);
      dec_us = p50 * 1e6;
      std::printf("mix decode alone: %d request(s), %s, %.1f tok/s per request\n", nd, gaps_line(g).c_str(), p50 > 0.0 ? 1.0 / p50 : 0.0);
    }
    for (const auto& m : modes) {
      gpu::PfRequest r;
      r.req = open_req();
      r.tokens = longp;
      std::vector<gpu::PfRequest> v{r};
      std::vector<double> g;
      int dsteps = 0;
      const double t0 = now();
      gpu::PfTimes tt;
      std::string what = m;
      if (m == "sep") {
        tt = pf.run(v);
      } else if (m == "ride") {
        std::vector<gpu::PfDecodeRow> dr(nd);
        for (int i = 0; i < nd; ++i) dr[i].req = dreq[i], dr[i].token = dtok[i];
        tt = pf.run_mixed(v, dr);
        for (int i = 0; i < nd; ++i) dtok[i] = dr[i].next;
        g.push_back(now() - t0), ++dsteps;
      } else if (m[0] == 'k' || m[0] == 'b' || m[0] == 'f') {
        pf.begin(v);
        int k = 0;
        double layer_started = now();
        bool more = true;
        if (m[0] == 'k') {
          k = parse_strict_int(m.substr(1), "--mix");
          if (k < 1) fail("--mix: kN requires N >= 1, got {}", m);
        } else {  // the second layer alone gives the layer time of this chunk (the first one also prepares the pass)
          more = pf.advance(1, true);
          layer_started = now();
          if (more) more = pf.advance(1, true);
          const double layer_us = std::max(1e-3, (now() - layer_started) * 1e6);
          if (m[0] == 'b') {
            gpu::MixPolicy mp;
            mp.decode_gap_budget_us = parse_strict_double(m.substr(1), "--mix");
            if (!std::isfinite(mp.decode_gap_budget_us) || mp.decode_gap_budget_us <= 0.0 || mp.decode_gap_budget_us > 86400e6)
              fail("--mix: bUS requires 0 < US <= 86400e6, got {}", m);
            k = gpu::pick_layers_per_yield(mp, layer_us, dec_us);
          } else {
            const double phi = parse_strict_double(m.substr(1), "--mix");
            if (!std::isfinite(phi) || phi <= 0.0 || phi >= 1.0)
              fail("--mix: fPHI requires 0 < PHI < 1, got {}", m);
            const double raw_k = dec_us * (1.0 - phi) / (phi * layer_us);
            const double max_k = static_cast<double>(std::max(1, mb.hp.n_layer));
            const double clamped_k = std::isfinite(raw_k) ? std::clamp(raw_k, 1.0, max_k) : max_k;
            k = std::max(1, static_cast<int>(std::lround(clamped_k)));
          }
          what = std::format("{} (layer {:.0f} us, decode window {:.0f} us -> k {})", m, layer_us, dec_us, k);
        }
        double t = t0;
        while (more) {
          more = pf.advance(k, true);
          decode_step();
          const double t1 = now();
          g.push_back(t1 - t), t = t1, ++dsteps;
        }
        tt = pf.finish();
      } else {
        fail("--mix: mode {}", m);
      }
      const double wall = now() - t0;
      eng.close_request(v[0].req);
      std::printf("mix %s: prefill %zu tokens TTFT %.3f s = %.1f tok/s | decode %d x %d tokens, %s | total %.1f tok/s\n", what.c_str(),
                  longp.size(), tt.total_s, tt.total_s > 0.0 ? static_cast<double>(longp.size()) / tt.total_s : 0.0, nd, dsteps, gaps_line(g).c_str(),
                  wall > 0.0 ? static_cast<double>(longp.size() + static_cast<size_t>(nd) * dsteps) / wall : 0.0);
    }
    for (int i = 0; i < nd; ++i) eng.close_request(dreq[i]);
  }
  if (has(o, "warm-out")) {
    std::ofstream f(platform::utf8_path(get(o, "warm-out")));
    f << "# layer expert rows value_us (prefill routing since load, by value)\n";
    for (const auto& h : pf.warm_hints()) f << h.layer << " " << h.expert << " " << h.rows << " " << h.value_us << "\n";
  }
  if (pf.flags()) std::printf("WARN prefill flags %u (bit 0: fixed-point headroom, bit 1: expert without weights)\n", pf.flags());
  std::printf("prefill: %d failure(s)\n", fails);
  std::fflush(stdout);
  return fails == 0 ? 0 : 2;
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "prefill primary error: %s\n", e.what());
    std::fflush(stderr);
    throw;
  }
}

}  // namespace

// vx pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] [--logits-out P] [--bits-ref P]
// The engine's own prefill executor (no tool Prefiller: the first Prefill window makes it from PfConfig{}, as for S2 /
// S6 callers) under a VRAM hold that leaves G GB free: the workspace fallback (prefill.h PfWorkspaceOom) and the
// request-level failure. Each prompt is one Prefill window through Engine::run_window keeping every row's logits. A
// failed request is reported and the run goes on (--release-after-fail: drop the hold and send the same request again).
// --bits-ref compares each prompt's logits byte for byte with an earlier run's --logits-out, and gives the KL if they
// differ. Exit 0 when every request ran and matched.
int cmd_pf_oomtest(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx-prefill pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] ...");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(pos[0]));
  const auto mb = model::bind_model(mf);
  if (mb.hp.is_mistral5()) fail("pf-oomtest is for qwen4exp; for mistral5 use `vx-prefill prefill`");
  if (mb.hp.is_gemma4()) fail("pf-oomtest is for qwen4exp; for gemma4 use `vx-prefill prefill`");
  if (mb.hp.is_hy4()) fail("pf-oomtest is for qwen4exp; for hy_v4_flash use `vx-prefill prefill`");
  std::vector<std::string> names;
  std::vector<std::vector<int32_t>> ids;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    names.push_back(f);
    ids.push_back(read_ids(f));
    if (ids.back().empty()) fail("{}: no token ids", f);
    longest = std::max(longest, ids.back().size());
  }
  gpu::Config c = engine_config(o, longest, ids.size());
  const bool d2_tap = [] {
    const auto m = platform::env_utf8("VX_DFLASH2_MODEL");
    const auto t = platform::env_utf8("VX_DFLASH2_TAP_DIR");
    return (m && !m->empty()) && !(t && !t->empty());
  }();
  reserve_prefill(c, pf_workspace_bytes(mb, gpu::PfConfig{}, c.max_context, c.max_requests, -1, c.card.cc_major, c.card.cc_minor,
                                        false, gpu::pf_host::kPfCompiledCudaArchs, d2_tap));  // the engine's default reservation
  gpu::Engine eng(mf, mb, c);
  std::printf("load done\n%s", eng.load_report().c_str());
  gpu::PfVramHold hold;
  if (has(o, "hold-free-gb")) {
    const double hold_gb = parse_strict_double(get(o, "hold-free-gb"), "--hold-free-gb");
    if (hold_gb < 0.0 || hold_gb > 1e6) fail("--hold-free-gb {}: expected in [0, 1000000]", hold_gb);
    hold = gpu::pf_test_hold_vram(eng, hold_gb);
    std::printf("vram hold %.3f GB, leaving %s GB free\n", hold.bytes / 1e9, get(o, "hold-free-gb").c_str());
  }
  int failed = 0, mismatched = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    for (int attempt = 0;; ++attempt) {
      const int rq = eng.open_request();
      if (rq < 0) fail("pf-oomtest: no free request slot");
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Prefill;
      const size_t tail = has(o, "logit-tail")
                              ? static_cast<size_t>(std::min<uint64_t>(parse_strict_u64(get(o, "logit-tail"), "--logit-tail"),
                                                                       static_cast<uint64_t>(ids[i].size())))
                              : ids[i].size();  // rows that keep logits
      const size_t logit_begin = ids[i].size() - tail;
      for (size_t p = 0; p < ids[i].size(); ++p)
        w.rows.push_back({rq, static_cast<int32_t>(p), 0, p ? static_cast<int32_t>(w.rows.size()) - 1 : -1, ids[i][p],
                          exec::kRowCommit | (p >= logit_begin ? exec::kRowLogits : 0u)});
      gpu::StepOut out;
      const double t0 = now();
      try {
        eng.run_window(w, out);
      } catch (const gpu::PfWorkspaceOom& e) {
        eng.close_request(rq);
        std::printf("request %s failed (prefill workspace), engine up: %s\n", names[i].c_str(), e.what());
        if (attempt == 0 && hold.ptr && has(o, "release-after-fail")) {
          gpu::pf_test_release_vram(hold);
          std::printf("vram hold released; the same request again\n");
          continue;
        }
        ++failed;
        break;
      }
      const double dt = now() - t0;
      eng.close_request(rq);
      std::printf("request %s: %zu tokens in %.3f s, next %d\n", names[i].c_str(), ids[i].size(), dt, out.next.back());
      if (has(o, "logits-out")) {
        const std::string out_p = std::format("{}.{}.f32", get(o, "logits-out"), i);
        std::ofstream f(platform::utf8_path(out_p), std::ios::binary);
        if (!f) fail("cannot write {}", out_p);
        for (const auto& r : out.logits) f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * 4));
        if (!f) fail("write failed for {}", out_p);
      }
      if (has(o, "bits-ref")) {
        const std::string ref_p = std::format("{}.{}.f32", get(o, "bits-ref"), i);
        std::ifstream f(platform::utf8_path(ref_p), std::ios::binary);
        if (!f) fail("cannot read {}", ref_p);
        size_t diff = 0, n = 0;
        double kl_sum = 0, kl_max = 0;
        for (const auto& r : out.logits) {
          if (r.empty()) continue;  // a row outside --logit-tail
          std::vector<float> rb(r.size());
          if (!f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(rb.size() * 4))) break;
          ++n;
          if (std::memcmp(rb.data(), r.data(), r.size() * 4) == 0) continue;
          ++diff;
          const Kl k = kl_ref(rb.data(), r.data(), r.size());
          kl_sum += k.kl, kl_max = std::max(kl_max, k.kl);
        }
        size_t kept = 0;
        for (const auto& r : out.logits) kept += !r.empty();
        const bool ok = diff == 0 && n == kept && kept > 0;
        mismatched += !ok;
        std::printf("%s bits %s vs %s: %zu positions, %zu with any bit difference (KL mean %.3g max %.3g over them)\n", ok ? "ok  " : "FAIL",
                    names[i].c_str(), get(o, "bits-ref").c_str(), n, diff, diff ? kl_sum / diff : 0.0, kl_max);
      }
      break;
    }
  }
  std::printf("executor: %s\n", gpu::pf_executor_report(eng).c_str());
  gpu::pf_test_release_vram(hold);
  std::printf("pf-oomtest: %d request(s) failed, %d mismatched\n", failed, mismatched);
  return failed || mismatched ? 2 : 0;
}

// -1 = not a prefill command
int pf_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt) {
  if (cmd == "prefill") return cmd_prefill(pos, opt);
  if (cmd == "pf-kcheck") return cmd_pf_kcheck(pos, opt);
  if (cmd == "pf-oomtest") return cmd_pf_oomtest(pos, opt);
  return -1;
}

}  // namespace vx
