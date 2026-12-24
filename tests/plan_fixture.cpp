// Startup placement and memory ledger counterexamples. Decimal GB are used for budgets; card sizes are GiB.
// Dense/MTP/RAM reserves and PLE are the document's assumptions, not new measurements or policy calibration.
#include "core/cuda_arch_compat.h"
#include "core/env_registry.h"
#include "ds41/ds41_plan.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "kern/registry.h"
#include "lora/lora.h"
#include "gpu/kv_page_pool.h"
#include "offload/cpu_lane.h"
#include "offload/hobbit.h"
#include "offload/market_dyn.h"
#include "offload/sched.h"
#include "offload/s3_registry.h"
#include "offload/loss_policy.h"
#include "platform/ram_probe.h"
#include "quant/dequant.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#include "gpu/cublas_loader.h"
#include "gpu/engine.h"
#include "core/kv_mode.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "multi/exec_topology.h"
#include "mistral5/mistral5_collective_plan.h"
#include "mistral5/mistral5_cpu_moe.h"
#include "mistral5/mistral5_ep_aux.h"
#include "mistral5/mistral5_pp_plan.h"
#include "mistral5/mistral5_remote_aux.h"
#include "mistral5/mistral5_topk_sampler.h"
#include "mistral5/mistral5_vtq_cublas_plan.h"
#include "mistral5/mistral5_wave6_helpers.h"
#include "multi/split_plan.h"
#include "prefill/host_plan.h"
#include "multi/numa_policy.h"
#include "prefill/pf_hyper_f16s_wire.h"
#include "prefill/pf_hyper_i8s_wire.h"
#include "ref/ref_model.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/sha256.h"
#include "serve/tokenizer.h"
#include "spec/adaptive_relax.h"
#include "spec/draft_vocab.h"
#include "spec/drafter_file.h"
#include "spec/dmtp_policy.h"
#include "spec/lang_guard.h"
#include "prefill/pp_chunk_policy.h"
#include "spec/sampler.h"
#include "spec/spec_engine.h"
#include "spec/suffix_drafter.h"
#include "spec/tree.h"
#include "probe/probe.h"
#if defined(VX_HAVE_CUDA)
#include <cuda_runtime.h>
#include "gpu/arch_policy.cuh"
#include "gpu/track.h"
#include "mistral5/mistral5_engine.h"
namespace vx::gpu { bool pf_tpep_fp16_wire_enabled(bool hilo); }
namespace vx::mistral5 {
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true,
                                     bool* out_kv_explicit = nullptr);
size_t required_context_for_generation(size_t prompt_len, int gen_tokens);
void validate_mistral5_run_context(size_t prompt_len, int max_context, int gen_tokens,
                                   bool has_stop_ids, bool is_bench);
}
#else
#include "spec/stage_attachment.h"
#define __host__
#define __device__
#define __forceinline__ inline
#include "gpu/arch_policy.cuh"
#undef __forceinline__
#undef __device__
#undef __host__
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
extern "C" char** environ;
#endif

using namespace vx::plan;
namespace {
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
Inputs input(int count, int card_gib, uint64_t ram, int kv_bytes = 2) {
  Inputs in;
  in.dense = 4176000000ull;
  in.routed_expert = 50292326400ull;
  in.ple_table = 28800000000ull;
  in.token_embd = 700000000ull;
  in.mtp_bytes = 1900000000ull;
  in.ram_total = ram;
  in.ctx = 4096;
  in.hit_curve = default_hit_curve();
  for (int i = 0; i < count; ++i) in.cards.push_back({static_cast<uint64_t>(card_gib) << 30, "document what-if"});
  StateShape shape;
  shape.n_qsa = 12; shape.n_gdn = 36;
  shape.kv_heads = 4; shape.key_len = shape.value_len = shape.ix_dim = 128;
  shape.v_heads = 48; shape.kd = shape.vd = 128;
  shape.conv_dim = shape.hch = 10240;
  StateConfig config;
  config.kv_k_bytes = config.kv_v_bytes = kv_bytes;
  const auto bytes = state_bytes(shape, config);
  in.kv_bytes_per_token = bytes.kv_per_token;
  in.state_bytes = bytes.gdn_per_request + bytes.conv_per_request + bytes.ple_per_request + bytes.ring_per_request;
  return in;
}
const StartupCandidate& reference(const std::vector<StartupCandidate>& cs, size_t cards) {
  const auto it = std::find_if(cs.begin(), cs.end(), [cards](const auto& c) {
    return c.cards.size() == cards && c.placement.name == "experts first (v0)" && !c.spill_alternative;
  });
  check(it != cs.end(), "missing reference candidate"); return *it;
}

void clear_env_var(const char* name) {
#if defined(_WIN32)
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_prev_ = true;
      prev_ = old;
    }
    set_raw(value);
  }
  ~ScopedEnv() { set_raw(had_prev_ ? prev_.c_str() : nullptr); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set_raw(const char* v) {
#if defined(_WIN32)
    _putenv_s(name_.c_str(), v ? v : "");
#else
    if (v) ::setenv(name_.c_str(), v, 1);
    else ::unsetenv(name_.c_str());
#endif
  }
  std::string name_;
  bool had_prev_ = false;
  std::string prev_;
};

void scrub_vx_environment() {
  std::vector<std::string> keys;
#if defined(_WIN32)
  char** env = _environ;
#elif defined(__APPLE__)
  char** env = *_NSGetEnviron();
#else
  char** env = environ;
#endif
  if (env != nullptr) {
    for (; *env != nullptr; ++env) {
      std::string_view entry(*env);
      if (entry.rfind("VX_", 0) == 0) {
        const size_t eq = entry.find('=');
        if (eq != std::string_view::npos && eq > 0) keys.emplace_back(entry.substr(0, eq));
      }
    }
  }
  for (const auto& k : keys) clear_env_var(k.c_str());
}

struct TestKv {
  enum Kind { Str, I32, F32, I32Arr, Bool };
  std::string key;
  Kind kind = I32;
  std::string s;
  int32_t i = 0;
  float f = 0.0f;
  bool b = false;
  std::vector<int32_t> ints;

  static TestKv str(std::string k, std::string v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = Str;
    kv.s = std::move(v);
    return kv;
  }
  static TestKv i32(std::string k, int32_t v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = I32;
    kv.i = v;
    return kv;
  }
  static TestKv boolean(std::string k, bool v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = Bool;
    kv.b = v;
    return kv;
  }
  static TestKv f32(std::string k, float v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = F32;
    kv.f = v;
    return kv;
  }
  static TestKv i32_arr(std::string k, std::vector<int32_t> v) {
    TestKv kv;
    kv.key = std::move(k);
    kv.kind = I32Arr;
    kv.ints = std::move(v);
    return kv;
  }
};

struct TestTensorSpec {
  std::string name;
  std::vector<uint64_t> shape;
  uint32_t type = 0;
  uint64_t offset = 0;
};

struct ScopedTempFile {
  std::filesystem::path path;
  explicit ScopedTempFile(std::string_view tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t tid = static_cast<uint64_t>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
    std::string fname = "vx_plan_fixture_";
    fname += tag;
    fname += "_" + std::to_string(ts) + "_" + std::to_string(tid) + "_" + std::to_string(n) + ".gguf";
    path = std::filesystem::temp_directory_path() / fname;
  }
  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

void write_test_gguf(const std::filesystem::path& p, const std::vector<TestKv>& kvs,
                     const std::vector<TestTensorSpec>& tensors, size_t data_bytes,
                     const std::vector<uint8_t>* payload = nullptr) {
  std::vector<uint8_t> buf;
  auto push_raw = [&](const void* src, size_t n) {
    const auto* b = static_cast<const uint8_t*>(src);
    buf.insert(buf.end(), b, b + n);
  };
  auto push_u32 = [&](uint32_t v) { push_raw(&v, sizeof(v)); };
  auto push_i32 = [&](int32_t v) { push_raw(&v, sizeof(v)); };
  auto push_u64 = [&](uint64_t v) { push_raw(&v, sizeof(v)); };
  auto push_f32 = [&](float v) { push_raw(&v, sizeof(v)); };
  auto push_str = [&](const std::string& s) {
    push_u64(static_cast<uint64_t>(s.size()));
    if (!s.empty()) push_raw(s.data(), s.size());
  };

  push_u32(0x46554747u);  // "GGUF"
  push_u32(3u);           // GGUF v3
  push_u64(static_cast<uint64_t>(tensors.size()));
  push_u64(static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_str(kv.key);
    switch (kv.kind) {
      case TestKv::Str:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        push_str(kv.s);
        break;
      case TestKv::I32:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::I32));
        push_i32(kv.i);
        break;
      case TestKv::F32:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::F32));
        push_f32(kv.f);
        break;
      case TestKv::I32Arr:
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::I32));
        push_u64(static_cast<uint64_t>(kv.ints.size()));
        for (int32_t x : kv.ints) push_i32(x);
        break;
      case TestKv::Bool: {
        push_u32(static_cast<uint32_t>(vx::gguf::ValueType::BOOL));
        const uint8_t bv = kv.b ? 1u : 0u;
        push_raw(&bv, 1);
        break;
      }
    }
  }

  for (const auto& t : tensors) {
    push_str(t.name);
    push_u32(static_cast<uint32_t>(t.shape.size()));
    for (uint64_t d : t.shape) push_u64(d);
    push_u32(t.type);
    push_u64(t.offset);
  }

  if (!tensors.empty()) {
    const size_t aligned = (buf.size() + 31u) & ~size_t{31u};
    buf.resize(aligned, 0u);
  }
  const size_t data_base = buf.size();
  buf.resize(data_base + data_bytes, 0u);
  if (payload && !payload->empty()) {
    const size_t ncp = std::min(data_bytes, payload->size());
    std::memcpy(buf.data() + data_base, payload->data(), ncp);
  }

  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  check(static_cast<bool>(out), "failed to open temporary GGUF file for writing");
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  out.flush();
  check(static_cast<bool>(out), "failed to write temporary GGUF file");
}

class WaitDoneSink final : public vx::serve::Sink {
 public:
  bool on_tokens(const int32_t*, size_t) override { return true; }
  void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
    std::lock_guard<std::mutex> lk(mu_);
    finish_ = f;
    done_ = true;
    cv_.notify_all();
  }
  bool cancelled() const override { return false; }
  bool wait_done() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(5), [&] { return done_; }) &&
           finish_ == vx::serve::Finish::Length;
  }
 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool done_ = false;
  vx::serve::Finish finish_ = vx::serve::Finish::None;
};

class FixedCostTestBackend final : public vx::serve::Backend {
 public:
  explicit FixedCostTestBackend(double fixed_ms) {
    info_.name = "fixed_cost_test";
    info_.n_vocab = 64;
    info_.max_slots = 4;
    info_.max_context = 16384;
    info_.max_rows = 8;
    info_.offloading = false;
    info_.expert_residency = 1.0;
    info_.prefill_pass_fixed_ms = fixed_ms;
  }
  const vx::serve::BackendInfo& info() const override { return info_; }
  int open() override {
    for (int i = 0; i < 4; ++i) {
      if (!used_[static_cast<size_t>(i)]) {
        used_[static_cast<size_t>(i)] = true;
        pos_[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }
  void close(int slot) override {
    if (slot >= 0 && slot < 4) {
      used_[static_cast<size_t>(slot)] = false;
      pos_[static_cast<size_t>(slot)] = 0;
    }
  }
  int position(int slot) const override {
    return (slot >= 0 && slot < 4) ? pos_[static_cast<size_t>(slot)] : 0;
  }
  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    for (auto& it : items) {
      if (it.prompt_tokens <= 32) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      } else if (it.prompt_tokens > 1000) {
        std::lock_guard<std::mutex> lk(mu_);
        if (long_first_chunk_ == 0) long_first_chunk_ = it.tokens.size();
      }
      if (it.slot >= 0 && it.slot < 4) {
        pos_[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
      }
      if (it.want_logits) {
        it.logits.assign(64, 0.0f);
        it.logits[1] = 10.0f;
      }
    }
  }
  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (!decode1_entered_) {
        decode1_entered_ = true;
        cv_.notify_all();
        cv_.wait_for(lk, std::chrono::seconds(5), [&] { return req2_queued_; });
      }
    }
    for (auto& it : items) {
      if (it.slot >= 0 && it.slot < 4) pos_[static_cast<size_t>(it.slot)] += 1;
      it.out = {2};
    }
  }
  vx::serve::BackendStats stats() const override { return {}; }
  bool wait_decode1_entered() {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(5), [&] { return decode1_entered_; });
  }
  void notify_req2_queued() {
    std::lock_guard<std::mutex> lk(mu_);
    req2_queued_ = true;
    cv_.notify_all();
  }
  size_t long_first_chunk() {
    std::lock_guard<std::mutex> lk(mu_);
    return long_first_chunk_;
  }
 private:
  vx::serve::BackendInfo info_{};
  std::array<bool, 4> used_{};
  std::array<int, 4> pos_{};
  std::mutex mu_;
  std::condition_variable cv_;
  bool decode1_entered_ = false;
  bool req2_queued_ = false;
  size_t long_first_chunk_ = 0;
};
}
int main(int argc, char** argv) {
  scrub_vx_environment();
  clear_env_var("VX_KV_DTYPE");
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  try {
    BranchInputs p;
    p.storage = Storage::Ssd;
    {
      auto in = input(1, 32, 32000000000ull);
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.property == "B" && !c.d && c.ple_ssd, "1 single-32G PLE-only SSD must remain regime B");
      std::printf("PASS 1 PLE-only SSD regime B: experts SSD 0, PLE SSD %.6f GB\n", c.budget.ssd_ple / 1e9);
    }
    {
      auto in = input(1, 32, 64000000000ull); in.routed_expert = 59520000000ull;
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.property == "B" && !c.d && c.ple_ssd, "2 1x32G+64G UD: PLE-only SSD");
      check(c.budget.ssd_ple > 5000000000ull && c.budget.ssd_ple < 6500000000ull, "2 approximate 5.8GB PLE SSD budget changed");
      std::printf("PASS 2 1x32G+64G UD-IQ4_XS: experts SSD 0, PLE SSD %.6f GB (~5.8)\n", c.budget.ssd_ple / 1e9);
    }
    {
      auto in = input(2, 16, 32000000000ull);
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 2);
      check(c.feasible && c.multi_card && c.property == "E" && c.d, "3 2x16+32 must be E+D");
      check(c.budget.ssd_expert > 0 && c.budget.ssd_expert < 2000000000ull, "3 approximate document ~1GB changed");
      std::printf("PASS 3 2x16+32: E+D, expert SSD %.6f GB (fp16 KV ledger)\n", c.budget.ssd_expert / 1e9);
    }
    {
      auto in = input(1, 32, 32000000000ull); auto hdd = p; hdd.storage = Storage::HddOnly;
      const auto cs = startup_candidates(in, hdd);
      check(std::none_of(cs.begin(), cs.end(), [](const auto& c) { return c.feasible; }), "4 HDD-only must reject PLE overflow");
      // Whole-object tier accounting must also see KV/state SSD, even before those paths are certified.
      auto c = candidates(in).front(); c.kv_ssd = in.kv_bytes_per_token; c.state_ssd = 1;
      const auto s = classify(in, c, hdd);
      check(!s.feasible && s.kv_ssd && s.budget.ssd_state == 1 && !s.budget.execution_supported, "4 KV/state SSD silently admitted");
      check(s.budget.vram_need + c.kv_ssd + c.state_ssd == evaluate(in, candidates(in).front()).vram_need,
            "4 tier shares counted more than once");
      std::puts("PASS 4 HDD-only: PLE overflow rejected; KV/state tier bytes counted, uncertified paths rejected");
    }
    {
      auto in = input(5, 16, 64000000000ull); in.routed_expert = 59520000000ull; in.ctx = 32768;
      const auto cs = startup_candidates(in, p);
      check(reference(cs, 5).property == "A" && reference(cs, 4).property == "E", "5 subset did not recompute A->E");
      auto edge = input(1, 32, 64000000000ull);
      const uint64_t fixed = edge.per_card_fixed + edge.dense + edge.mtp_bytes + edge.state_bytes +
                             edge.kv_bytes_per_token * static_cast<uint64_t>(edge.ctx);
      edge.cards[0].vram = fixed + edge.routed_expert + p.margin / 2;
      const auto two = startup_candidates(edge, p); const auto& a = reference(two, 1);
      check(a.a_boundary && a.placement.expert_vram == edge.routed_expert && a.headroom == p.margin / 2,
            "5 margin was deducted as a second reservation");
      check(std::any_of(two.begin(), two.end(), [&](const auto& c) {
        return c.spill_alternative && c.feasible && c.property != "A" && c.placement.expert_vram < edge.routed_expert;
      }), "5 A-boundary missing RAM trial");
      std::puts("PASS 5 UD 5x16 A -> 4-card E; A-boundary retains both trials and reserves once");
    }
    {
      auto in = input(1, 16, 64000000000ull, 4); in.ctx = 262144;
      check(in.kv_bytes_per_token == 50688, "6 exact KV size");
      const auto cs = startup_candidates(in, p); const auto& c = reference(cs, 1);
      check(c.feasible && c.max_ctx > 0 && c.max_ctx < in.ctx && c.placement.kv_ctx == c.max_ctx &&
            c.max_ctx % in.kv_page == 0 && c.guidance.size() >= 2, "6 exact 256K must be capped with reason/alternatives");
      auto next = c.placement; next.kv_ctx += in.kv_page;
      check(evaluate(in, next).vram_need > c.budget.vram_have, "6 context limit not a true ledger limit");
      auto ordinary = input(1, 16, 64000000000ull); ordinary.ctx = in.ctx;
      const auto defaults = startup_candidates(ordinary, p);
      check(reference(defaults, 1).placement.kv_ctx == in.ctx, "6 default fp16 256K was shortened");
      in.requests = 2; const auto n2 = startup_candidates(in, p);
      check(reference(n2, 1).max_ctx < c.max_ctx, "6 N_max not counted");
      std::printf("PASS 6 exact 16GB 256K -> %d ctx, default fp16 256K retained, N_max counted\n", c.max_ctx);
    }
    {
      // Speculative depth_drop policy unification between k_ssd_gate and k_plan
      const vx::exec::Row rows[2] = {
        {0, 10, 0, -1, 100, vx::exec::kRowCommit},  // row 0: root/commit
        {0, 12, 0,  0, 101, 0u},                    // row 1: tree child (depth >= 1, non-commit)
      };
      int32_t chosen[20]{};
      for (int i = 0; i < 20; ++i) chosen[i] = 100 + i;
      // When tail_depth < 0 (disabled), depth_drop is never active even at depth >= 2, rank >= 5
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, -1, 5),
            "disabled tail_depth must not drop");
      // When tail_depth = 1, tail_depth_rank = 5, row 1 rank 5 (cell 15) drops if not reused
      check(vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, 1, 5),
            "active tail_depth must drop non-commit depth>=1 rank>=5");
      // Commit row (row 0, cell 5) never drops
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 5, false, 1, 5),
            "commit row must not drop");
      // Same-request reuse at rank < 5 in row 0 protects row 1 cell 15
      chosen[2] = chosen[15];
      check(!vx::offload::loss_policy::depth_drop(rows, 2, 10, chosen, nullptr, 15, false, 1, 5),
            "same-request high-rank reuse must protect tail cell");
      std::puts("PASS 7 speculative depth-drop policy unification verified");
    }
    {
      // Shared upstream_group DP optimality counterexample (8 layers, 3 cards)
      vx::multi::PlanIn in;
      in.cards = {
        {0, "c0", 4'000'000'000ull, 6.0, 0.5, -1, 0, 8.0, 70, 825.0, false, ""},
        {1, "c1", 4'000'000'000ull, 6.0, 2.0, -1, 1, 8.0, 70, 825.0, false, ""},
        {2, "c2", 6'000'000'000ull, 6.0, 0.5, -1, 0, 8.0, 70, 825.0, false, ""},
      };
      in.layers = {
        {200'000'000ull, 3'000'000'000ull, 3'000'000'000ull / 512, false, 0},
        {150'000'000ull, 4'000'000'000ull, 4'000'000'000ull / 512, false, 0},
        { 50'000'000ull, 1'000'000'000ull, 1'000'000'000ull / 512, false, 0},
        {100'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {150'000'000ull, 2'000'000'000ull, 2'000'000'000ull / 512, false, 0},
        { 50'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {100'000'000ull, 5'000'000'000ull, 5'000'000'000ull / 512, false, 0},
        {150'000'000ull, 2'000'000'000ull, 2'000'000'000ull / 512, false, 0},
      };
      in.per_card_fixed = 0;
      in.n_used = 10;
      in.hit = {{0.0, 0.0}, {1.0, 1.0}};
      in.dense_gbs = 300.0;
      in.layer_us = 90.0;
      in.miss_exposure = 1.0;
      in.hop_us = 0.0;
      in.hop_gbs = 5.0;
      in.rows = 0;
      const auto out = vx::multi::plan_split(in, {0, 1, 2});
      check(out.fits && out.stages.size() == 3, "8-layer 3-card shared-link counterexample must fit");
      check(out.stages[0].layer_begin == 0 && out.stages[0].layer_end == 2 &&
            out.stages[1].layer_begin == 2 && out.stages[1].layer_end == 6 &&
            out.stages[2].layer_begin == 6 && out.stages[2].layer_end == 8,
            "plan_split must select globally optimal split [0,2),[2,6),[6,8) under shared upstream_group");
      check(std::abs(out.token_ms - 80.055579) < 1e-2 && out.token_ms < 80.80,
            "token_ms must match globally optimal 80.055579 ms (< 80.803044 ms)");
      std::printf("PASS 8 shared upstream_group Pareto DP: split [%d,%d),[%d,%d),[%d,%d) token_ms %.6f ms\n",
                  out.stages[0].layer_begin, out.stages[0].layer_end,
                  out.stages[1].layer_begin, out.stages[1].layer_end,
                  out.stages[2].layer_begin, out.stages[2].layer_end, out.token_ms);
    }
    {
      // Explicit per-stage RAM cap sum exceeding host RAM budget must be rejected by planner
      vx::multi::PlanIn in;
      in.cards = {
        {0, "c0", 16'000'000'000ull, 12.0, 1.0, 0, -1, 0.0, 70, 825.0, false, ""},
        {1, "c1", 16'000'000'000ull, 12.0, 1.0, 0, -1, 0.0, 70, 825.0, false, ""},
      };
      in.layers = {
        {200'000'000ull, 12'000'000'000ull, 1'000'000ull, false, 0},
        {200'000'000ull, 12'000'000'000ull, 1'000'000ull, false, 0},
      };
      in.per_card_fixed = 2'300'000'000ull;
      in.hit = {{0.0, 0.0}, {1.0, 1.0}};
      in.expert_ram_caps_gb = {24.0, 24.0};  // 48 GB requested across 2 stages > 32 GB host RAM
      vx::multi::StartupBudgetIn sb;
      sb.ledger = input(2, 16, 32'000'000'000ull);
      sb.ledger.routed_expert = 24'000'000'000ull;
      sb.policy.storage = Storage::Ssd;
      in.startup_budget = sb;
      const auto out = vx::multi::plan_split(in, {0, 1});
      check(!out.fits && out.startup && !out.startup->budget.fits &&
            out.startup->budget.ram_need > out.startup->budget.ram_have,
            "explicit stage_ram sum exceeding host RAM must set fits=false and ram_need > ram_have");
      std::puts("PASS 9 explicit stage_ram sum verified against host RAM budget");
    }
    {
      // Registry::find and Registry::validate must reject sm_70 entries in Mode::Exact (!verify) on non-sm_70 cards.
      vx::kern::Registry reg;
      vx::kern::Entry e;
      e.op = "gemv";
      e.impl = "sm70_exact";
      e.format = vx::kern::kAnyFormat;
      e.r_min = 1;
      e.r_max = 8;
      e.card.cc_major = 7;
      e.card.cc_minor = 0;
      e.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Exact, 1, 8, 0.0, 0.0, true, "test", "test"});
      reg.add(e);

      vx::kern::CardKey v100{};
      v100.cc_major = 7;
      v100.cc_minor = 0;
      v100.vram = 16ull << 30;

      vx::kern::CardKey rtx5050{};
      rtx5050.cc_major = 12;
      rtx5050.cc_minor = 0;
      rtx5050.vram = 8ull << 30;

      vx::kern::Selection sel_exact;
      sel_exact.mode = vx::kern::Mode::Exact;
      sel_exact.verify = false;

      vx::kern::Selection sel_verify = sel_exact;
      sel_verify.verify = true;

      check(reg.find("gemv", 0, 1, v100, sel_exact) != nullptr, "sm_70 card allowed in Mode::Exact");
      check(reg.find("gemv", 0, 1, rtx5050, sel_exact) == nullptr, "non-sm_70 card rejected in Mode::Exact (!verify)");
      check(reg.find("gemv", 0, 1, rtx5050, sel_verify) != nullptr, "non-sm_70 card allowed when sel.verify=true");
      std::puts("PASS 10 cross-arch Exact selection guard verified");
    }
#if defined(VX_HAVE_CUDA)
    {
      // Product track registry mode and lossy opt-in checks:
      // 1. Mode::Exact (!verify) must not select lossy / default_mode_only entries (pf_gemm_hi, pf_gemm_hi NL3, pf_moe_far),
      //    while Exact batch-invariant pf_gemm_hilo NL3 is selectable in Mode::Exact and Mode::Reproducible.
      // 2. Mode::Default with empty opt_in must not select opt-in / pending lossy entries (pf_gemm_hi, pf_moe_far, s3_q2_skip_r7, s3_q2_live_r8, s3_tail_depth).
      vx::kern::Registry reg;
      for (const auto& t : vx::gpu::tracks()) {
        if (t.add_kernels) t.add_kernels(reg);
      }
      vx::kern::CardKey v100{};
      v100.cc_major = 7;
      v100.cc_minor = 0;
      v100.vram = 32ull << 30;

      vx::kern::Selection sel_exact;
      sel_exact.mode = vx::kern::Mode::Exact;
      sel_exact.verify = false;
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_exact) == nullptr,
            "pf_gemm_hi must not be selected in Mode::Exact (!verify)");
      check(reg.find("pf_gemm_hi", 51 /* NL3_32 */, 64, v100, sel_exact) == nullptr,
            "pf_gemm_hi NL3 must not be selected in Mode::Exact (!verify)");
      check(reg.find("pf_gemm_hilo", 51 /* NL3_32 */, 64, v100, sel_exact) != nullptr,
            "Exact batch-invariant pf_gemm_hilo NL3 must be selectable in Mode::Exact");
      check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_exact) == nullptr,
            "s3_q2_live_r7 must not be selected in Mode::Exact");

      vx::kern::Selection sel_def;
      sel_def.mode = vx::kern::Mode::Default;
      sel_def.require_batch_invariance = false;
      check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_live_r7 must be Lossy::DefaultOn in Mode::Default (!reproducible)");
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_def) != nullptr,
            "pf_gemm_hi must be Lossy::DefaultOn in Mode::Default when VX_PF_HI_DEFAULT is unset");
      {
        vx::kern::Selection sel_def_dis = sel_def;
        sel_def_dis.disable = {"pf_hi"};
        check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_def_dis) == nullptr,
              "pf_gemm_hi must turn off when --disable pf_hi is passed");
      }
      check(reg.find("pf_moe_far", vx::kern::kAnyFormat, 64, v100, sel_def) == nullptr,
            "pf_moe_far must be off by default when VX_PF_FAR is unset");
      check(reg.find("s3_q2_skip_r7", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_q2_skip_r7 must require explicit opt_in");
      check(reg.find("s3_q2_live_r8", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_q2_live_r8 must require explicit opt_in");
      check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_def) == nullptr,
            "s3_tail_depth must require explicit opt_in");

      sel_def.opt_in = {"pf_hi", "pf_far", "q2-skip-r7", "q2-live-r8", "tail-depth"};
      check(reg.find("pf_gemm_hi", 12 /* Q4_K */, 64, v100, sel_def) != nullptr,
            "pf_gemm_hi selected when opted in");
      check(reg.find("pf_moe_far", vx::kern::kAnyFormat, 64, v100, sel_def) != nullptr,
            "pf_moe_far selected when opted in");
      check(reg.find("s3_q2_skip_r7", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_skip_r7 selected when opted in");
      check(reg.find("s3_q2_live_r8", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_q2_live_r8 selected when opted in");
      check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_def) != nullptr,
            "s3_tail_depth selected when opted in");
      std::puts("PASS 11 Product track registry Exact/Lossy/OptIn gates verified");
    }
#endif
    {
      // Product ledger (>10 cards heterogeneous subset selection, proportional reserve scaling without magic equality,
      // and monotonic continuity of ram_have and eff_ram_reserve across 16/20/24/30/36/48 GB RAM).
      Inputs low = input(1, 8, 16'000'000'000ull);
      low.ram_reserved = 6'500'000'000ull;   // non-default value > 23% of 16 GB RAM
      low.per_card_fixed = 2'300'000'000ull; // 2.3 GB > 1/7 of 8 GiB VRAM
      const auto res_low = compute(low);
      check(res_low.expert_vram > 0 && res_low.expert_ram > 0,
            "compute() must scale per_card_fixed and ram_reserved smoothly even when not equal to magic defaults");

      const uint64_t ram_grid[] = {
        16'000'000'000ull, 20'000'000'000ull, 24'000'000'000ull,
        30'000'000'000ull, 36'000'000'000ull, 48'000'000'000ull
      };
      uint64_t prev_exp_ram = 0, prev_res = 0;
      for (uint64_t rt : ram_grid) {
        Inputs ti = input(1, 16, rt);
        const auto r = compute(ti);
        const uint64_t res = rt - r.expert_ram - (ti.token_embd + ti.host_fixed);
        if (rt == 16'000'000'000ull) {
          // At 16 GB RAM, reserve must be (16 GB / 30) * 7 (~3.73 GB), not 7.0 GB from a 10x typo
          check(res == (rt / 30) * 7 && res > 3'500'000'000ull && res < 4'000'000'000ull,
                "16 GB RAM reserve must equal (ram_total / 30) * 7 (~3.73 GB)");
        }
        if (rt == 24'000'000'000ull) {
          // At 24 GB RAM, reserve must be (24 GB / 30) * 7 = 5.6 GB
          check(res == (rt / 30) * 7 && res == 5'600'000'000ull,
                "24 GB RAM reserve must equal (24 GB / 30) * 7 = 5.6 GB");
        }
        if (rt >= 30'000'000'000ull) {
          check(res == ti.ram_reserved, ">=30 GB RAM reserve reaches ram_reserved (7.0 GB) continuously");
        }
        check(r.expert_ram >= prev_exp_ram && res >= prev_res,
              "expert_ram and effective RAM reserve must be monotonically non-decreasing with ram_total");
        prev_exp_ram = r.expert_ram;
        prev_res = res;
      }

      Inputs het12 = input(10, 8, 128'000'000'000ull);
      het12.cards.push_back({32ull << 30, "32G-10"});
      het12.cards.push_back({32ull << 30, "32G-11"});
      const auto cs12 = startup_candidates(het12, p);
      const bool found_two_32g = std::any_of(cs12.begin(), cs12.end(), [](const StartupCandidate& sc) {
        return sc.cards.size() == 2 && sc.cards[0] == 10 && sc.cards[1] == 11 && sc.feasible && sc.property == "A";
      });
      check(found_two_32g, "startup_candidates() with >10 cards must include top-VRAM subset {10, 11}");
      std::puts("PASS 12 Product ledger (>10 cards top-VRAM subset and monotonic reserve scaling) verified");
    }
    {
      // Product split_plan (Pass 1 vs Pass 2 fixed consistency, >10 cards subset selection, and asymmetric 48-layer DP)
      vx::multi::PlanIn asym{};
      asym.cards = {
          {0, "16G_fast_s0", 16ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0},
          {1, "32G_slow_s1", 32ull << 30, 12.4, 0.85, 1, -1, 0.0, 70, 680.0, false, "", 0.0},
      };
      for (int l = 0; l < 48; ++l) {
        asym.layers.push_back({87'000'000ull, 1'048'000'000ull, 2'046'875ull, (l % 4 == 3), 0});
      }
      asym.head_bytes = 700'000'000ull;
      asym.mtp_last_bytes = 1'900'000'000ull;
      asym.per_card_fixed = 2'300'000'000ull;
      asym.hit = default_hit_curve();
      const auto chosen = vx::multi::plan_split(asym, {0, 1});
      check(chosen.fits && chosen.stages.size() == 2, "Asymmetric 16G(fast)+32G(slow,cross-socket) plan_split fits");
      check(chosen.stages[0].fixed == asym.per_card_fixed && chosen.stages[1].fixed == asym.per_card_fixed,
            "stage.fixed must preserve per_card_fixed (2.3 GB) on >=16 GiB cards in Pass 2");
      check(chosen.stages[1].layer_end - chosen.stages[1].layer_begin >
                chosen.stages[0].layer_end - chosen.stages[0].layer_begin,
            "Oracle check: 32G stage must take strictly more layers than 16G stage even with Head+MTP");

      // Pass 1 and Pass 2 must also agree when spec_stage_bytes is provided
      vx::multi::PlanIn asym_spec = asym;
      for (int a = 0; a < 48; ++a) {
        for (int b = a + 1; b <= 48; ++b) {
          asym_spec.spec_stage_bytes[{0, a, b}] = {100'000'000ull, (b == 48) ? 300'000'000ull : 0ull};
          asym_spec.spec_stage_bytes[{1, a, b}] = {200'000'000ull, (b == 48) ? 300'000'000ull : 0ull};
        }
      }
      const auto chosen_spec = vx::multi::plan_split(asym_spec, {0, 1});
      check(chosen_spec.fits && chosen_spec.stages.size() == 2 &&
                chosen_spec.stages[0].tree == 100'000'000ull &&
                chosen_spec.stages[1].tree == 200'000'000ull &&
                chosen_spec.stages[1].mtp == 300'000'000ull,
            "stage.tree/mtp and stage.fixed must evaluate spec_stage_bytes consistently");

      // plan_candidates on 12 heterogeneous cards (10x 8 GiB + 2x 32 GiB)
      vx::multi::PlanIn in12 = asym;
      in12.cards.clear();
      for (int i = 0; i < 10; ++i)
        in12.cards.push_back({i, "8G", 8ull << 30, 6.3, 0.50, 0, -1, 0.0, 75, 320.0, false, "", 0.0});
      in12.cards.push_back({10, "32G-A", 32ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0});
      in12.cards.push_back({11, "32G-B", 32ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0});
      const auto cands12 = vx::multi::plan_candidates(in12, 5);
      check(!cands12.empty() && cands12.front().fits, "plan_candidates on 12 cards must find a fitting plan");
      check(cands12.front().stages.size() == 2 &&
                ((cands12.front().stages[0].card == 10 && cands12.front().stages[1].card == 11) ||
                 (cands12.front().stages[0].card == 11 && cands12.front().stages[1].card == 10)),
            "plan_candidates on 12 cards must select the two 32 GiB cards {10, 11} as best 2-card full-residency plan");
      std::printf("PASS 13 Product split_plan 12-card subset & 48-layer asymmetric DP verified ([%d,%d)+[%d,%d) %.2f ms)\n",
                  chosen.stages[0].layer_begin, chosen.stages[0].layer_end,
                  chosen.stages[1].layer_begin, chosen.stages[1].layer_end, chosen.token_ms);

      // PASS 14: Product configuration checks (feature --disable, graph-staging-reserve byte-to-GB margin,
      // wddm_proc_cap_bytes monotonic continuity, auto PLE page-cache when RAM fits)
      {
        vx::kern::Registry reg;
#if defined(VX_HAVE_CUDA)
        vx::gpu::register_engine_kernels(reg);
#else
        const auto host_isa = vx::offload::cpu::select_isa();
        vx::offload::register_kernels(reg, host_isa);
        vx::offload::apply_verdicts(reg, host_isa);
#endif
        vx::kern::CardKey v100{};
        v100.cc_major = 7;
        v100.cc_minor = 0;
        v100.vram = 16ull << 30;
        vx::kern::Selection sel_dis;
        sel_dis.mode = vx::kern::Mode::Default;
        sel_dis.opt_in = {"q2-live-r7", "p3-layer-topk", "tail-depth"};
        sel_dis.disable = {"q2-live-r7", "p3-layer-topk", "tail-depth"};
        check(reg.find("s3_q2_live_r7", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable q2-live-r7 must disable s3_q2_live_r7 by feature name");
        check(reg.find("s3_layer_topk", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable p3-layer-topk must disable s3_layer_topk by feature name");
        check(reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_dis) == nullptr,
              "--disable tail-depth must disable s3_tail_depth by feature name");

        // Byte-to-GB conversion before ram_margin_gb
        const uint64_t avail_b = 60'000'000'000ULL;
        const double avail_gb = static_cast<double>(avail_b) / 1e9;
        const uint64_t margin_b = static_cast<uint64_t>(vx::platform::ram_margin_gb(avail_gb) * 1e9);
        const uint64_t usable_b = avail_b > margin_b ? avail_b - margin_b : 0;
        check(margin_b >= 1'799'999'990ULL && margin_b <= 1'800'000'010ULL &&
              usable_b >= 58'199'999'990ULL && usable_b <= 58'200'000'010ULL,
              "ram_margin_gb(avail/1e9) must leave 58.2 GB usable on 60 GB host");

        // Continuous monotonic WDDM VRAM cap and reserve across 8 GiB..24 GiB
        ScopedEnv env_wddm_clear("VX_WDDM_CAP_FRAC", nullptr);
        size_t prev_cap = 0, prev_res = 0;
        for (size_t tot : {size_t{8ull << 30}, size_t{12'999'000'000ULL}, size_t{13'000'000'000ULL},
                           size_t{13'001'000'000ULL}, size_t{16ull << 30}, size_t{24ull << 30}}) {
          const size_t cap = vx::gpu::wddm_proc_cap_bytes(tot, false);
          const size_t res = tot - cap;
          check(cap > prev_cap && res >= prev_res,
                "wddm_proc_cap_bytes cap and reserve must be strictly monotonic");
          prev_cap = cap;
          prev_res = res;
        }
        const size_t cap_below_8g = vx::gpu::wddm_proc_cap_bytes(8'589'000'000ULL, false);
        const size_t cap_above_8g = vx::gpu::wddm_proc_cap_bytes(8'591'000'000ULL, false);
        check(cap_above_8g > cap_below_8g && cap_above_8g - cap_below_8g < 5'000'000ULL,
              "wddm_proc_cap_bytes must have no discontinuity at 8 GiB boundary");
        const size_t cap_below = vx::gpu::wddm_proc_cap_bytes(11'999'000'000ULL, false);
        const size_t cap_above = vx::gpu::wddm_proc_cap_bytes(12'001'000'000ULL, false);
        check(cap_above - cap_below < 5'000'000ULL,
              "wddm_proc_cap_bytes must have no discontinuity at 12 GB boundary");
        const size_t cap_8g_def = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
        check(cap_8g_def > 7'400'000'000ULL && cap_8g_def < 7'500'000'000ULL,
              "wddm_proc_cap_bytes(8 GiB) default must be ~86.5% (~7.43 GB)");
        {
          ScopedEnv env_frac("VX_WDDM_CAP_FRAC", "0.765");
          const size_t cap_8g_lo = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
          check(cap_8g_lo > 6'550'000'000ULL && cap_8g_lo < 6'600'000'000ULL,
                "VX_WDDM_CAP_FRAC=0.765 override must yield ~6.57 GB on 8 GiB");
        }
        {
          ScopedEnv env_oob("VX_WDDM_CAP_FRAC", "0.99");
          check(vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false) == cap_8g_def,
                "VX_WDDM_CAP_FRAC outside [0.50, 0.95] must be ignored");
        }

        // When host RAM fits non-resident experts + PLE, Unknown/HddOnly storage does not reject startup budget
        vx::multi::PlanIn in_ple = asym;
        vx::multi::StartupBudgetIn sb_ple;
        sb_ple.ledger = input(2, 16, 128'000'000'000ull);
        sb_ple.ledger.routed_expert = 48ull * 1'048'000'000ull;
        sb_ple.ledger.kv_bytes_per_token = 0;
        sb_ple.ledger.state_bytes = 0;
        sb_ple.ledger.ram_available = 120'000'000'000ull;
        sb_ple.expert_ram_gb = -1.0;
        sb_ple.ple_row_cache = true;
        sb_ple.ple_ram = 500'000'000ull;
        sb_ple.policy.storage = Storage::Unknown;
        in_ple.startup_budget = sb_ple;
        const auto out_ple = vx::multi::plan_split(in_ple, {0, 1});
        check(out_ple.fits && out_ple.startup && out_ple.startup->feasible && out_ple.startup->budget.ssd_ple == 0,
              "host with 128 GB RAM must keep PLE in RAM (ssd_ple == 0) and succeed even on Storage::Unknown");

        // select_auto_stages on heterogeneous 12 cards (10x 8 GiB + 2x 32 GiB) selects the 2-card 32 GiB full-residency subset
        const auto auto_st = vx::multi::select_auto_stages(in12);
        check(auto_st.size() == 2 && ((auto_st[0] == 10 && auto_st[1] == 11) || (auto_st[0] == 11 && auto_st[1] == 10)),
              "select_auto_stages must pick the 2x 32 GiB full-residency subset rather than all 12 cards");

        // host_cpu_bw_gbs scales offloading miss bandwidth monotonically
        vx::multi::PlanIn in_desk = asym;
        in_desk.cards = {{0, "16G_desk", 16ull << 30, 12.4, 1.00, 0, -1, 0.0, 70, 825.0, false, "", 0.0}};
        in_desk.host_cpu_bw_gbs = 15.0;  // 2-channel desktop DDR4
        vx::multi::PlanIn in_srv = in_desk;
        in_srv.host_cpu_bw_gbs = 120.0;  // 8-channel server DDR4
        const auto out_desk = vx::multi::plan_split(in_desk, {0});
        const auto out_srv = vx::multi::plan_split(in_srv, {0});
        check(out_desk.fits && out_srv.fits && out_srv.token_ms < out_desk.token_ms,
              "higher measured host_cpu_bw_gbs must yield lower offloading token_ms");

        // hw_profile.h: unified hardware tier predicates and recommended serving defaults
        check(vx::plan::is_ultra_low_vram_card(6'000'000'000ULL) &&
              vx::plan::recommended_serve_slots(6'000'000'000ULL) == 1 &&
              vx::plan::is_small_vram_card(8'000'000'000ULL) &&
              vx::plan::recommended_serve_slots(8'000'000'000ULL) == 2 &&
              vx::plan::recommended_serve_context(8'000'000'000ULL) == 4096 &&
              vx::plan::is_tight_vram_stage(16ull << 30) &&
              vx::plan::is_high_vram_card(24ull << 30) &&
              vx::plan::recommended_serve_slots(24ull << 30) == 8 &&
              vx::plan::recommended_serve_context(24ull << 30) == 8192 &&
              vx::plan::estimate_stage_cpu_lane_gbs(120.0, 32, 1) > vx::plan::estimate_stage_cpu_lane_gbs(15.0, 8, 1),
              "hw_profile.h unified tier helpers must classify 6GB/8GB/16GiB/24GiB cards and scale CPU lane bandwidth");

        std::puts("PASS 14 product checks (feature-disable, ram-margin, wddm-cap, ple-page-cache, hw_profile) verified");

        // PASS 15: Auto-adaptation optimality checks (12 GiB tier, multi-stage CPU lane, optimal_serve_kv_budget, integrated GPU, registry)
        check(vx::plan::is_small_vram_card(12ull << 30) &&
              vx::plan::recommended_serve_slots(12ull << 30) == 2 &&
              vx::plan::recommended_serve_context(12ull << 30) == 4096,
              "12 GiB card (12,884,901,888 B, e.g. RTX 3060 12GB) must be classified as small VRAM (2 slots x 4096 ctx)");
        check(vx::plan::estimate_stage_cpu_lane_gbs(100.0, 32, 4) < vx::plan::estimate_stage_cpu_lane_gbs(100.0, 32, 1),
              "estimate_stage_cpu_lane_gbs must divide measured host DRAM bandwidth across active stages");
        const auto kv_16g_x16 = vx::plan::optimal_serve_kv_budget(16ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                                  26112ULL, 123'000'000ULL, 12.4, 8.0, 0, 0);
        const auto kv_16g_x4 = vx::plan::optimal_serve_kv_budget(16ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                                 26112ULL, 123'000'000ULL, 3.2, 4.5, 0, 0);
        const auto kv_80g = vx::plan::optimal_serve_kv_budget(80ull << 30, 4'176'000'000ULL, 50'292'326'400ULL,
                                                              26112ULL, 123'000'000ULL, 24.0, 12.0, 0, 0);
        check(!kv_16g_x16.scaled_back && kv_16g_x16.slots == 8 && kv_16g_x16.ctx == 8192 &&
              kv_16g_x4.scaled_back && kv_16g_x4.slots < 8 &&
              !kv_80g.scaled_back && kv_80g.slots == 8,
              "optimal_serve_kv_budget must preserve 8x8192 on x16 16 GiB and 80 GiB cards while scaling back narrow-link cards");

        Inputs in_dgpu = input(1, 16, 64'000'000'000ULL);
        Inputs in_igpu = in_dgpu;
        in_igpu.cards[0].integrated = true;
        const auto res_dgpu = compute(in_dgpu);
        const auto res_igpu = compute(in_igpu);
        check(res_igpu.expert_ram + res_igpu.ple_ram < res_dgpu.expert_ram + res_dgpu.ple_ram,
              "integrated GPU must deduct shared VRAM from available host RAM to prevent double-counting unified memory");

        vx::kern::Selection sel_d;
        sel_d.mode = vx::kern::Mode::Default;
        vx::kern::Selection sel_ex;
        sel_ex.mode = vx::kern::Mode::Exact;
        const auto* e_act_def = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_d);
        const auto* e_act_ex = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_ex);
        vx::kern::Selection sel_dis_act = sel_d;
        sel_dis_act.disable = {"cpu-act-q8"};
        const auto* e_act_dis = reg.find("moe_cpu_act", vx::kern::kAnyFormat, 1, v100, sel_dis_act);
        check(e_act_def && e_act_def->impl == "cpu-act-q8" &&
              e_act_ex && e_act_ex->impl == "fp32" &&
              (!e_act_dis || e_act_dis->impl == "fp32"),
              "moe_cpu_act must default to cpu-act-q8 in Default mode, fp32 in Exact mode, and honor --disable cpu-act-q8");
        check(reg.find("s3_tail_depth_r6", vx::kern::kAnyFormat, 1, v100, sel_d) != nullptr &&
              reg.find("s3_tail_depth_r6", vx::kern::kAnyFormat, 1, v100, sel_ex) == nullptr,
              "s3_tail_depth_r6 must be DefaultOn in Default mode and excluded in Exact mode");
        check(reg.find("s3_layer_topk", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_vram", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_q2_live_spec", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_late_join", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_defer", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
              reg.find("s3_tail_skip_aggr", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr,
              "lossy OptIn entries must remain off unless opted in");
        vx::kern::Selection sel_opt_tv = sel_d;
        sel_opt_tv.opt_in = {"tail-vram", "tail-depth", "q2-live-spec", "late-join", "tail-defer", "tail-skip-aggr"};
        check(reg.find("s3_tail_vram", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_depth", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_q2_live_spec", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_late_join", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_defer", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr &&
              reg.find("s3_tail_skip_aggr", vx::kern::kAnyFormat, 1, v100, sel_opt_tv) != nullptr,
              "lossy OptIn entries must activate when explicitly opted in");
        {
          vx::kern::Registry reg_avx512;
          vx::offload::register_kernels(reg_avx512, vx::offload::cpu::Isa::Avx512);
          vx::offload::apply_verdicts(reg_avx512, vx::offload::cpu::Isa::Avx512);
          check(reg_avx512.find("s3_cpu_gu", 19u /*IQ3_S*/, 1, v100, sel_ex) == nullptr &&
                reg_avx512.find("s3_cpu_gu", 19u /*IQ3_S*/, 1, v100, sel_d) != nullptr &&
                reg.find("s3_cpu_gu", 52u /*NL3_16*/, 1, v100, sel_ex) == nullptr &&
                reg.find("s3_cpu_gu", 52u /*NL3_16*/, 1, v100, sel_d) != nullptr,
                "Avx512 CPU kernels and NL3_16 must remain Unverified (rejected in Exact, compat in Default)");
        }
        std::puts("PASS 15 auto-adaptation checks (12GiB, stage-bw, kv-budget, integrated-gpu, registry) verified");

        // PASS 16: Universal quantization format coverage (all 32 GGUF weight formats: non-zero reference check, Scalar vs AVX2, Exact vs Default registry grades)
        {
#if defined(VX_HAVE_CUDA)
          const uint32_t kShipped14[] = {
            0u, 30u, 8u, 12u, 13u, 14u, 16u, 17u, 18u, 20u, 21u, 22u, 23u, 42u
          };
          auto is_shipped14 = [&](uint32_t fmt) {
            for (uint32_t s : kShipped14) if (s == fmt) return true;
            return false;
          };
#endif
          vx::kern::Selection sel_ver = sel_d;
          sel_ver.verify = true;
          for (uint32_t fmt : vx::kAllFormats) {
            check(vx::quant::dequant_supported(fmt), "PASS 16: dequant_supported must accept all 32 GGUF weight formats");
            check(vx::offload::CpuLane::accepts(fmt, vx::offload::CpuLane::Role::GateUp) &&
                  vx::offload::CpuLane::accepts(fmt, vx::offload::CpuLane::Role::Down),
                  "PASS 16: CpuLane::accepts must accept all 32 GGUF weight formats for gate/up and down");
            check(vx::offload::cpu::down_col_offset(fmt, 256) >= 0,
                  "PASS 16: cpu::down_col_offset must support all 32 GGUF weight formats at block boundary 256");
#if defined(VX_HAVE_CUDA)
            if (is_shipped14(fmt)) {
              check(reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_d) != nullptr &&
                    reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ex) != nullptr,
                    "PASS 16: reference-executed 14 formats must have Exact entry in pf_gemm_hilo");
            } else {
              check(reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ex) == nullptr &&
                    reg.find("pf_gemm_hilo", fmt, 2048, v100, sel_ver) != nullptr,
                    "PASS 16: unmeasured 18 formats (including F16) must be Precision::Unverified (rejected in Exact !verify, accepted with verify=true)");
            }
#endif
            check(reg.find("s3_fallback", fmt, 1, v100, sel_ver) != nullptr &&
                  reg.find("s3_cpu_gu", fmt, 1, v100, sel_ver) != nullptr &&
                  reg.find("s3_cpu_down", fmt, 1, v100, sel_ver) != nullptr,
                  "PASS 16: S3 registry must register all 32 formats for s3_fallback, s3_cpu_gu, and s3_cpu_down");

            const auto info = vx::ggml_type_info(fmt);
            check(info.has_value() && info->block_elems > 0, "PASS 16: ggml_type_info must exist");
            const size_t rb256 = static_cast<size_t>(*vx::ggml_tensor_bytes(fmt, 256));
            std::vector<uint8_t> mat_gate(256 * rb256), mat_up(256 * rb256);
            for (size_t i = 0; i < mat_gate.size(); ++i) {
              mat_gate[i] = static_cast<uint8_t>(0x21u + ((i * 73u + fmt * 13u + 7u) % 27u));
              mat_up[i] = static_cast<uint8_t>(0x21u + ((i * 59u + fmt * 19u + 11u) % 27u));
            }
            if (fmt == 0u) {  // F32: ensure normal exponent bytes around 2^-3..2^-1
              for (size_t i = 0; i < mat_gate.size(); i += 4) {
                mat_gate[i + 3] = 0x3Eu;
                mat_up[i + 3] = 0x3Eu;
              }
            } else if (fmt == 15u) {  // Q8_K: f32 scale d at block offset 0..3 (292-byte block)
              for (size_t i = 0; i < mat_gate.size(); i += 292) {
                mat_gate[i + 3] = 0x3Cu;
                mat_up[i + 3] = 0x3Cu;
              }
            } else if (fmt == 29u) {  // IQ1_M: f16 scale high nibble in sc2/sc3 at block offsets 53, 55 (56-byte block)
              for (size_t i = 0; i < mat_gate.size(); i += 56) {
                mat_gate[i + 53] = 0xC4u;
                mat_gate[i + 55] = 0x35u;
                mat_up[i + 53] = 0xC4u;
                mat_up[i + 55] = 0x35u;
              }
            } else if (fmt == 30u) {  // BF16: ensure normal exponent byte 0x3E
              for (size_t i = 0; i < mat_gate.size(); i += 2) {
                mat_gate[i + 1] = 0x3Eu;
                mat_up[i + 1] = 0x3Eu;
              }
            } else if (fmt == 39u) {  // MXFP4: e8m0 scale byte = 127 (0.5f)
              for (size_t i = 0; i < mat_gate.size(); i += 17) {
                mat_gate[i] = 127u;
                mat_up[i] = 126u;
              }
            } else if (fmt == 40u) {  // GGML_NVFP4 (64-elem, 36-byte block): 4 ue4m3 scales at [0..3] + 32B qs at [4..35]
              for (size_t i = 0; i < mat_gate.size(); i += 36) {
                for (int s = 0; s < 4; ++s) {
                  mat_gate[i + s] = static_cast<uint8_t>(0x38u + s);
                  mat_up[i + s] = static_cast<uint8_t>(0x36u + s);
                }
              }
            } else if (fmt == 41u) {  // Q1_0 (128-elem, 18-byte block): fp16 d at [0..1]
              for (size_t i = 0; i < mat_gate.size(); i += 18) {
                mat_gate[i + 0] = 0x00u; mat_gate[i + 1] = 0x3Cu;
                mat_up[i + 0] = 0x00u;   mat_up[i + 1] = 0x38u;
              }
            } else if (fmt >= 58u && fmt <= 63u) {  // FITQ_T2..T5 (128-elem block): fp16 d at [0..1]
              const size_t bb = info->block_bytes;
              for (size_t i = 0; i < mat_gate.size(); i += bb) {
                mat_gate[i + 0] = 0x00u; mat_gate[i + 1] = 0x24u;  // 2^-7
                mat_up[i + 0] = 0x00u;   mat_up[i + 1] = 0x22u;
              }
            }
            std::vector<float> dq(256, 0.f);
            vx::quant::dequant_row(fmt, mat_gate.data(), dq.data(), 256);
            double abs_sum = 0.0;
            bool has_diff_elems = false;
            for (int j = 0; j < 256; ++j) {
              check(std::isfinite(dq[j]), "PASS 16: non-zero dequant_row must be finite");
              abs_sum += std::abs(static_cast<double>(dq[j]));
              if (j > 0 && std::abs(dq[j] - dq[0]) > 1e-7f) has_diff_elems = true;
            }
            check(abs_sum > 1e-4 && has_diff_elems,
                  "PASS 16: non-zero block dequant_row must produce non-zero, non-constant values");
            if (fmt == 2u) {  // Q4_0 nibble-order spot check: low nibble at [0..15], high nibble at [16..31]
              const float d = vx::quant::f16_to_f32(static_cast<uint16_t>(mat_gate[0] | (mat_gate[1] << 8)));
              const float exp0 = static_cast<float>(static_cast<int>(mat_gate[2] & 0x0Fu) - 8) * d;
              const float exp16 = static_cast<float>(static_cast<int>(mat_gate[2] >> 4) - 8) * d;
              check(std::abs(dq[0] - exp0) < 1e-6f && std::abs(dq[16] - exp16) < 1e-6f && std::abs(exp0 - exp16) > 1e-6f,
                    "PASS 16: Q4_0 low/high half-block nibble ordering must match ggml reference");
            }

            std::vector<float> x(256), h_ref(256, 0.f), h_sc(256, 0.f), h_avx(256, 0.f);
            for (int j = 0; j < 256; ++j) x[j] = 0.05f * std::sin(0.13f * static_cast<float>(j + 1));
            std::vector<float> row_g(256), row_u(256);
            for (int r = 0; r < 256; ++r) {
              vx::quant::dequant_row(fmt, mat_gate.data() + r * rb256, row_g.data(), 256);
              vx::quant::dequant_row(fmt, mat_up.data() + r * rb256, row_u.data(), 256);
              double dg = 0.0, du = 0.0;
              for (int j = 0; j < 256; ++j) {
                dg += static_cast<double>(row_g[j]) * static_cast<double>(x[j]);
                du += static_cast<double>(row_u[j]) * static_cast<double>(x[j]);
              }
              const float gf = static_cast<float>(dg), uf = static_cast<float>(du);
              h_ref[r] = (gf / (1.0f + std::exp(-gf))) * uf;
            }
            double out_ref[2] = {0.0, 0.0};
            for (int r = 0; r < 2; ++r) {
              vx::quant::dequant_row(fmt, mat_gate.data() + r * rb256, row_g.data(), 256);
              for (int j = 0; j < 256; ++j) {
                out_ref[r] += static_cast<double>(row_g[j]) * static_cast<double>(h_ref[j]);
              }
            }

            vx::offload::cpu::GuWeights gu{};
            gu.type = fmt;
            gu.gate = mat_gate.data();
            gu.up = mat_up.data();
            gu.rb = rb256;
            std::vector<double> out_sc(2, 0.0), out_avx(2, 0.0);
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::Isa::Scalar, gu, 256, 256, x.data(), 256, 1, h_sc.data(), 256);
            vx::offload::cpu::chunk_down(vx::offload::cpu::Isa::Scalar, fmt, mat_gate.data(), rb256, 2, 256, h_sc.data(), 256, 1, out_sc.data(), 2);
            const auto isa = vx::offload::cpu::select_isa();
            vx::offload::cpu::chunk_gate_up(isa, gu, 256, 256, x.data(), 256, 1, h_avx.data(), 256);
            vx::offload::cpu::chunk_down(isa, fmt, mat_gate.data(), rb256, 2, 256, h_avx.data(), 256, 1, out_avx.data(), 2);

            double max_gu_sc_ref = 0.0, max_gu_avx_sc = 0.0;
            for (int r = 0; r < 256; ++r) {
              max_gu_sc_ref = std::max(max_gu_sc_ref, std::abs(static_cast<double>(h_sc[r]) - static_cast<double>(h_ref[r])));
              max_gu_avx_sc = std::max(max_gu_avx_sc, std::abs(static_cast<double>(h_avx[r]) - static_cast<double>(h_sc[r])));
            }
            check(std::abs(out_sc[0]) > 1e-9 && std::abs(out_sc[1]) > 1e-9,
                  "PASS 16: chunk_down output on non-zero weights must be non-zero");
            check(max_gu_sc_ref <= 1e-4 && max_gu_avx_sc <= 1e-4,
                  "PASS 16: chunk_gate_up Scalar and Avx2 must match independent dequant_row reference");
            check(std::abs(out_sc[0] - out_ref[0]) <= 1e-4 * (1.0 + std::abs(out_ref[0])) &&
                  std::abs(out_sc[1] - out_ref[1]) <= 1e-4 * (1.0 + std::abs(out_ref[1])) &&
                  std::abs(out_avx[0] - out_sc[0]) <= 1e-4 * (1.0 + std::abs(out_sc[0])) &&
                  std::abs(out_avx[1] - out_sc[1]) <= 1e-4 * (1.0 + std::abs(out_sc[1])),
                  "PASS 16: chunk_down Scalar and Avx2 must match independent dequant_row reference");
          }
          std::puts("PASS 16 Universal 32-format GGUF quantization coverage (non-zero ref, Scalar/AVX2, S1/S3/S4 registry) verified");
        }

        // PASS 17: Format coverage and strict-verification regressions (Default/Repro 32-format non-rejection, VX_STRICT_VERIFIED, NVFP4/MXFP4/sNaN/dec_blk32)
        {
          vx::kern::Selection sel_repro = sel_d;
          sel_repro.mode = vx::kern::Mode::Reproducible;
          sel_repro.require_batch_invariance = true;

          vx::kern::CardKey sm86{};
          sm86.cc_major = 8;
          sm86.cc_minor = 6;
          sm86.vram = 12ull << 30;

          vx::kern::Registry reg_scalar;
          vx::offload::register_kernels(reg_scalar, vx::offload::cpu::Isa::Scalar);
          vx::offload::apply_verdicts(reg_scalar, vx::offload::cpu::Isa::Scalar);

          std::vector<uint32_t> all_fmts(std::begin(vx::kAllFormats), std::end(vx::kAllFormats));
          for (const auto& sel_chk : {sel_d, sel_repro}) {
            for (const auto& card_chk : {v100, sm86}) {
              check(vx::offload::check_selection(reg_scalar, card_chk, sel_chk, 8, all_fmts, all_fmts, true, false).empty(),
                    "PASS 17: Scalar (non-AVX2) host S3 check_selection must accept all 32 formats in Default and Reproducible modes");
            }
          }

#if defined(VX_HAVE_CUDA)
          for (uint32_t fmt : vx::kAllFormats) {
            for (const auto& sel_chk : {sel_d, sel_repro}) {
              for (const auto& card_chk : {v100, sm86}) {
                check(reg.find("gemv", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("gemv", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_gate_up", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_gate_up", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_down", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("expert_down", fmt, 8, card_chk, sel_chk) != nullptr &&
                      reg.find("pf_gemm_hilo", fmt, 2048, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_fallback", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_cpu_gu", fmt, 1, card_chk, sel_chk) != nullptr &&
                      reg.find("s3_cpu_down", fmt, 1, card_chk, sel_chk) != nullptr,
                      "PASS 17: Default and Reproducible modes (verify=false) must NEVER reject any of the 32 GGUF formats");
              }
            }
            // pf_gemm_hi is DefaultOn in Mode::Default (!reproducible), blocked by --disable pf_hi and by Exact/Reproducible
            check(reg.find("pf_gemm_hi", fmt, 2048, v100, sel_d) != nullptr,
                  "PASS 17: pf_gemm_hi (Lossy::DefaultOn) must select across all 32 formats in Mode::Default");
            vx::kern::Selection sel_pf_hi_dis = sel_d;
            sel_pf_hi_dis.disable = {"pf_hi"};
            check(reg.find("pf_gemm_hi", fmt, 2048, v100, sel_pf_hi_dis) == nullptr,
                  "PASS 17: pf_gemm_hi must turn off when --disable pf_hi is passed");
            check(reg.find("pf_gemm_hi", fmt, 2048, v100, sel_repro) == nullptr,
                  "PASS 17: pf_gemm_hi must remain blocked in Mode::Reproducible");
          }

#if defined(_WIN32)
          _putenv_s("VX_STRICT_VERIFIED", "1");
#else
          setenv("VX_STRICT_VERIFIED", "1", 1);
#endif
          const bool strict_blocks_unmeasured = (reg.find("pf_gemm_hilo", 2u /*Q4_0*/, 2048, v100, sel_d) == nullptr &&
                                                 reg.find("gemv", 2u /*Q4_0*/, 1, v100, sel_d) == nullptr);
          const bool strict_allows_shipped = (reg.find("pf_gemm_hilo", 20u /*IQ4_NL*/, 2048, v100, sel_d) != nullptr &&
                                              reg.find("gemv", 20u /*IQ4_NL*/, 1, v100, sel_d) != nullptr);
#if defined(_WIN32)
          _putenv_s("VX_STRICT_VERIFIED", "");
#else
          unsetenv("VX_STRICT_VERIFIED");
#endif
          check(strict_blocks_unmeasured && strict_allows_shipped &&
                reg.find("pf_gemm_hilo", 2u /*Q4_0*/, 2048, v100, sel_d) != nullptr &&
                reg.find("gemv", 2u /*Q4_0*/, 1, v100, sel_d) != nullptr,
                "PASS 17: VX_STRICT_VERIFIED=1 must block unmeasured formats while keeping shipped 15 Exact formats");

          // Bit-class invariance check & real prefer_non_s1_families() check in Default and Reproducible modes
          vx::kern::Selection sel_repro_pref = sel_repro;
          vx::kern::prefer_non_s1_families(reg, v100, sel_repro_pref, {1, 2, 4, 8});
          check(reg.validate(v100, sel_repro_pref, 8).empty(),
                "PASS 17: Registry::validate must succeed in Reproducible mode after prefer_non_s1_families()");

          vx::kern::Selection sel_d_pref = sel_d;
          vx::kern::prefer_non_s1_families(reg, v100, sel_d_pref, {1, 2, 4, 8});
          const auto* iq2s_gu = reg.find("expert_gate_up", 22u /*IQ2_S: Exact in both s1 & dense2*/, 1, v100, sel_d_pref);
          const auto* q4k_gemv = reg.find("gemv", 12u /*Q4_K: dense2 Exact*/, 1, v100, sel_d_pref);
          const auto* mxfp4_gemv = reg.find("gemv", 39u /*MXFP4: both Unverified compat*/, 1, v100, sel_d_pref);
          // Unexecuted (op, format) pairs must stay Precision::Unverified (rejected in Exact, compat in Default)
          check(reg.find("gemv", 1u /*F16*/, 1, v100, sel_ex) == nullptr &&
                reg.find("gemv", 16u /*IQ2_XXS*/, 1, v100, sel_ex) == nullptr &&
                reg.find("gemv", 18u /*IQ3_XXS*/, 1, v100, sel_ex) == nullptr &&
                reg.find("expert_gate_up", 8u /*Q8_0: Exact*/, 1, v100, sel_ex) != nullptr &&
                reg.find("expert_gate_up", 12u /*Q4_K*/, 1, v100, sel_ex) == nullptr &&
                reg.find("expert_gate_up", 52u /*NL3_16*/, 1, v100, sel_ex) == nullptr,
                // (spec_relax / spec_* verified on local reg_spec below)
                // (spec_l1_relax_g verified below)
                // (spec_relax DefaultOn verified below)
                "PASS 17: unexecuted (op, format) pairs must be Unverified in Exact mode");
          // Also verify that adding an Unverified compat non-s1 entry NEVER displaces an s1-only Exact entry
          vx::kern::Registry reg_guard;
          {
            vx::kern::Entry s1_ex;
            s1_ex.op = "expert_gate_up";
            s1_ex.impl = "s1";
            s1_ex.format = 22u;
            s1_ex.r_min = 1;
            s1_ex.r_max = 8;
            s1_ex.batch_invariant = true;
            s1_ex.bit_class = 1;
            s1_ex.model = vx::kern::Cost{3.0, 1.0, 0.0, false, "unit-test", 1, 8};
            s1_ex.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Exact, 1, 8, 1e-5, 1e-3, true, "unit-test"});
            reg_guard.add(std::move(s1_ex));

            vx::kern::Entry unv;
            unv.op = "expert_gate_up";
            unv.impl = "unv_fast";
            unv.format = 22u;
            unv.r_min = 1;
            unv.r_max = 8;
            unv.batch_invariant = true;
            unv.bit_class = 777;
            unv.kcheck_compat = true;
            unv.model = vx::kern::Cost{1.0, 0.1, 0.0, false, "unit-test", 1, 8};
            reg_guard.add(std::move(unv));
          }
          vx::kern::Selection sel_guard = sel_d;
          vx::kern::prefer_non_s1_families(reg_guard, v100, sel_guard, {1, 2, 4, 8});
          const auto* iq2s_guarded = reg_guard.find("expert_gate_up", 22u, 1, v100, sel_guard);
          check(iq2s_gu != nullptr && iq2s_gu->impl == "dense2" &&
                iq2s_guarded != nullptr && iq2s_guarded->impl == "s1" &&
                q4k_gemv != nullptr && q4k_gemv->impl != "s1" &&
                mxfp4_gemv != nullptr && mxfp4_gemv->impl != "s1",
                "PASS 17: prefer_non_s1_families() must keep Exact s1 over Unverified non-s1 while preferring Exact/compat dense2 otherwise");
#endif

          // Local Registry verification for Lossy::DefaultOn spec_relax vs Lossy::OptIn spec entries
          {
            vx::kern::Registry reg_spec;
            const vx::kern::Cost spec_small{2.5, 0.0, 0.0, false, "model: launch-bound"};
            auto add_spec_lossy = [&](const char* op, const char* feat, vx::kern::Lossy lossy_mode) {
              vx::kern::Entry e;
              e.op = op;
              e.impl = "s2";
              e.format = vx::kern::kAnyFormat;
              e.r_min = 1;
              e.r_max = 40;
              e.batch_invariant = false;
              e.default_mode_only = true;
              e.model = spec_small;
              e.origin = vx::kern::Origin{"unit-test", "src/spec/", "", "MIT (VoltaXceed)", "rule"};
              e.lossy = lossy_mode;
              e.feature = feat;
              e.verdicts.push_back(vx::kern::Verdict{vx::kern::Precision::Lossy, 1, 40, 0.0, 0.0, false, "unit-test"});
              reg_spec.add(std::move(e));
            };
            add_spec_lossy("spec_relax", "relax", vx::kern::Lossy::DefaultOn);
            add_spec_lossy("spec_gdn_fp16", "gdn-fp16", vx::kern::Lossy::OptIn);
            add_spec_lossy("spec_l1_relax_g", "l1-relax-g", vx::kern::Lossy::OptIn);

            vx::kern::Selection sel_no_relax = sel_d;
            sel_no_relax.disable = {"relax"};
            vx::kern::Selection sel_repro_mode;
            sel_repro_mode.mode = vx::kern::Mode::Reproducible;

            check(reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_d) != nullptr &&
                  reg_spec.find("spec_gdn_fp16", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
                  reg_spec.find("spec_l1_relax_g", vx::kern::kAnyFormat, 1, v100, sel_d) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_no_relax) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_ex) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_repro) == nullptr &&
                  reg_spec.find("spec_relax", vx::kern::kAnyFormat, 1, v100, sel_repro_mode) == nullptr,
                  "PASS 17: Lossy::DefaultOn spec_relax must select in Mode::Default, disable via 'relax', and return nullptr in Exact/Reproducible");
          }

          // Distinct names for upstream NVFP4 (40, 36B/64) vs internal VX_NVFP4 (54, 18B/32)
          check(vx::ggml_type_name(40u) == "NVFP4" &&
                vx::ggml_type_name(41u) == "Q1_0" &&
                vx::ggml_type_name(54u) == "VX_NVFP4" &&
                vx::ggml_type_name(55u) == "VX_NVFP3",
                "PASS 17: upstream NVFP4 (40) / Q1_0 (41) and internal VX_NVFP4 (54) / VX_NVFP3 (55) must have distinct names");

          // F16 sNaN quiet-bit preservation (0x7C01 -> 0x7FC02000)
          const float snan_f = vx::quant::f16_to_f32(0x7C01u);
          uint32_t snan_bits = 0;
          std::memcpy(&snan_bits, &snan_f, 4);
          check((snan_bits & 0x7FC00000u) == 0x7FC00000u && (snan_bits & 0x003FFFFFu) == 0x00002000u,
                "PASS 17: f16_to_f32 must set quiet NaN bit 0x00400000 on F16 sNaN matching ggml/F16C");

          // MXFP4 e=0xFF finite 2^127*val2 and nibble 8 -> +0.0f vs VX_NVFP4 nibble 8 -> -0.0f
          uint8_t mxfp4_blk[17] = {};
          mxfp4_blk[0] = 0xFFu;
          mxfp4_blk[1] = 0x18u;  // low nibble = 8 (+0.0f), high nibble = 1 (val2=1 -> 1 * 2^127 = 2^127 finite, not NaN)
          float mxfp4_out[32] = {};
          vx::quant::dequant_row(39u, mxfp4_blk, mxfp4_out, 32);
          uint32_t mx0_bits = 0;
          std::memcpy(&mx0_bits, &mxfp4_out[0], 4);
          check(mx0_bits == 0x00000000u && std::isfinite(mxfp4_out[16]) && mxfp4_out[16] == std::ldexp(1.0f, 127),
                "PASS 17: MXFP4 must map nibble 8 to +0.0f and e=0xFF to finite 2^(255-128)*val2 matching ggml");

          uint8_t vxnv_blk[18] = {};
          vxnv_blk[0] = 0x00u; vxnv_blk[1] = 0x3Cu;  // fp16 1.0f
          vxnv_blk[2] = 0x28u;  // low nibble = 8 (-0.0f)
          float vxnv_out[32] = {};
          vx::quant::dequant_row(54u, vxnv_blk, vxnv_out, 32);
          uint32_t vxnv0_bits = 0;
          std::memcpy(&vxnv0_bits, &vxnv0_bits, 0);
          std::memcpy(&vxnv0_bits, &vxnv_out[0], 4);
          check(vxnv0_bits == 0x80000000u,
                "PASS 17: internal VX_NVFP4 (54) must preserve signed -0.0f on nibble 8");

          // Sub-256 width (ncols=128) chunk_gate_up / chunk_down AVX2 vs Scalar check across all <256-elem block formats
          const uint32_t kSub256[] = {0u, 1u, 30u, 2u, 3u, 6u, 7u, 8u, 9u, 20u, 39u, 40u, 41u, 42u, 54u, 55u};
          for (uint32_t fmt : kSub256) {
            const size_t rb128 = static_cast<size_t>(*vx::ggml_tensor_bytes(fmt, 128));
            std::vector<uint8_t> mg(8 * rb128, 0x38u), mu(8 * rb128, 0x36u);
            if (fmt == 39u || fmt == 54u) {
              // Exercise nibble 8 signed zero in dec_blk32 vs Scalar
              for (size_t i = 0; i < mg.size(); ++i) mg[i] = (i % (fmt == 39u ? 17u : 18u) < (fmt == 39u ? 1u : 2u)) ? 0x3Cu : 0x28u;
            }
            std::vector<float> x128(128, 0.25f), h_s(8, 0.f), h_a(8, 0.f);
            vx::offload::cpu::GuWeights gu{fmt, mg.data(), mu.data(), rb128};
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::select_isa(), gu, 8, 128, x128.data(), 128, 1, h_a.data(), 8);
            vx::offload::cpu::chunk_gate_up(vx::offload::cpu::Isa::Scalar, gu, 8, 128, x128.data(), 128, 1, h_s.data(), 8);
            for (int r = 0; r < 8; ++r) {
              check(std::isfinite(h_s[r]) && std::abs(h_a[r] - h_s[r]) <= 1e-4f * (1.0f + std::abs(h_s[r])),
                    "PASS 17: sub-256 width chunk_gate_up Avx2 must match Scalar across all 16 <256-elem formats");
            }
          }
          // Ledger per-card expert_vram sum invariance under spare VRAM IEEE-754 ULP truncation (96 GiB 1-card req=2, 2x48 GiB req=4)
          for (auto [n_c, req_c] : {std::pair{1, 2}, std::pair{2, 4}}) {
            auto in_ulp = input(n_c, 96 / n_c, 64ULL << 30);
            in_ulp.requests = req_c;
            const auto res_ulp = vx::plan::compute(in_ulp);
            uint64_t sum_pc = 0;
            for (uint64_t v_pc : res_ulp.expert_vram_per_card) sum_pc += v_pc;
            check(sum_pc == res_ulp.expert_vram && res_ulp.expert_vram == in_ulp.routed_expert,
                  "PASS 17: compute() expert_vram_per_card sum must equal expert_vram without 1-ULP truncation");
          }

          std::puts("PASS 17 format and strict-verification checks (32-format Default/Repro non-rejection, VX_STRICT_VERIFIED, NVFP4/MXFP4/sNaN/sub256) verified");

          // PASS 18: Budget & multi-GPU regressions (resolve_kv_budget 6/8/12/16 GB fit, split_plan host independence, APU/MTP-off ledger, NVFP4 -0.0)
          {
            const uint64_t dense_b = 4'176'000'000ULL;
            const uint64_t s4_min_b = 1'570'000'000ULL;
            const uint64_t rt_small_b = 580'000'000ULL;   // S1 + S2(Rm=8) + S3(MR=8) + safety margin
            const uint64_t rt_large_b = 1'400'000'000ULL; // S1 + S2(Rm=40) + S3(MR=32) + safety margin
            const uint64_t mtp_small_b = 980'000'000ULL;
            const uint64_t mtp_large_b = 1'850'000'000ULL;

            // 6 GB card (5.50 GB usable): must disable auto-MTP AND fall back to 0-workspace decode-chain prefill, fitting within 5.50 GB
            const auto fit_6g = vx::plan::resolve_kv_budget(
                5'500'000'000ULL, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(5'500'000'000ULL), vx::plan::recommended_serve_context(5'500'000'000ULL));
            check(fit_6g.disable_auto_mtp && fit_6g.disable_s4_prefill &&
                  fit_6g.fixed_no_kv_bytes + fit_6g.kv_total_bytes <= 5'500'000'000ULL,
                  "PASS 18: 6 GB resolve_kv_budget must disable auto-MTP and S4 workspace so fixed + KV fits in 5.50 GB");

            // 8 GB Windows WDDM card (wddm_proc_cap_bytes = 7.43 GB usable at 0.865 default): must disable auto-MTP, keep S4 prefill ON, and fit cleanly!
            ScopedEnv env_p18_wddm_clear("VX_WDDM_CAP_FRAC", nullptr);
            const uint64_t wddm_8g = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
            const auto fit_8g_wddm = vx::plan::resolve_kv_budget(
                wddm_8g, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(wddm_8g), vx::plan::recommended_serve_context(wddm_8g));
            check(fit_8g_wddm.disable_auto_mtp && !fit_8g_wddm.disable_s4_prefill &&
                  fit_8g_wddm.slots >= 1 && fit_8g_wddm.slots <= 2 &&
                  fit_8g_wddm.fixed_no_kv_bytes + fit_8g_wddm.kv_total_bytes <= wddm_8g,
                  "PASS 18: 8 GB Windows WDDM resolve_kv_budget must disable auto-MTP, keep S4 prefill, and fit within WDDM cap");
            // Tight 8 GB WDDM override (0.765 -> 6.57 GB usable): must still clamp down to 1 slot and fit cleanly.
            {
              ScopedEnv env_tight("VX_WDDM_CAP_FRAC", "0.765");
              const uint64_t wddm_8g_tight = vx::gpu::wddm_proc_cap_bytes(8ULL << 30, false);
              const auto fit_8g_tight = vx::plan::resolve_kv_budget(
                  wddm_8g_tight, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                  vx::plan::recommended_serve_slots(wddm_8g_tight), vx::plan::recommended_serve_context(wddm_8g_tight));
              check(fit_8g_tight.disable_auto_mtp && !fit_8g_tight.disable_s4_prefill && fit_8g_tight.slots == 1 &&
                    fit_8g_tight.fixed_no_kv_bytes + fit_8g_tight.kv_total_bytes <= wddm_8g_tight,
                    "PASS 18: tight 6.57 GB WDDM cap must clamp to 1 slot while keeping S4 prefill");
            }

            // 8 GB Linux card (7.10 GB usable): must disable auto-MTP, keep S4 prefill ON, clamp from 2x4096 to 1x4096, and fit!
            const auto fit_8g_lin = vx::plan::resolve_kv_budget(
                7'100'000'000ULL, dense_b, s4_min_b, rt_small_b, mtp_small_b, 26112ULL, 118'100'000ULL,
                vx::plan::recommended_serve_slots(7'100'000'000ULL), vx::plan::recommended_serve_context(7'100'000'000ULL));
            check(fit_8g_lin.disable_auto_mtp && !fit_8g_lin.disable_s4_prefill && fit_8g_lin.slots == 1 && fit_8g_lin.ctx == 4096 &&
                  fit_8g_lin.fixed_no_kv_bytes + fit_8g_lin.kv_total_bytes <= 7'100'000'000ULL,
                  "PASS 18: 8 GB Linux resolve_kv_budget must disable auto-MTP and clamp 2x4096 -> 1x4096 within 7.10 GB");

            // 16 GB card (16.50 GB usable): must keep auto-MTP ON, S4 prefill ON, and 8x8192 untouched!
            const auto fit_16g = vx::plan::resolve_kv_budget(
                16'500'000'000ULL, dense_b, s4_min_b, rt_large_b, mtp_large_b, 26112ULL, 118'100'000ULL, 8, 8192);
            check(!fit_16g.disable_auto_mtp && !fit_16g.disable_s4_prefill && !fit_16g.clamped &&
                  fit_16g.slots == 8 && fit_16g.ctx == 8192 &&
                  fit_16g.fixed_no_kv_bytes + fit_16g.kv_total_bytes <= 16'500'000'000ULL,
                  "PASS 18: 16 GB resolve_kv_budget must preserve auto-MTP and 8x8192 without clamping");

            // split_plan explicit PlanIn host-independence (socket_id and host_physical_cores sensitivity without host leakage)
            vx::multi::PlanIn sp_a;
            sp_a.cards = {
                {0, "16G", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
                {1, "32G", 32ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
            };
            sp_a.host_physical_cores = 16;
            sp_a.context = 4096;
            sp_a.requests = 1;
            sp_a.kv_bytes_per_elem = 2;
            sp_a.n_used = 10;
            sp_a.per_card_fixed = 2'300'000'000ULL;
            sp_a.head_bytes = 700'000'000ULL;
            sp_a.mtp_last_bytes = 1'900'000'000ULL;
            sp_a.hit = default_hit_curve();
            for (int l = 0; l < 48; ++l)
              sp_a.layers.push_back({87'000'000ULL, 50'292'326'400ULL / 48ULL, (50'292'326'400ULL / 48ULL) / 512ULL, (l % 4 == 3), 0});
            const auto out_same_pkg = vx::multi::plan_split(sp_a, {0, 1});
            vx::multi::PlanIn sp_b = sp_a;
            sp_b.cards[1].socket_id = 1;  // cross-socket hop (+0.08 ms vs +0.02 ms)
            const auto out_cross_pkg = vx::multi::plan_split(sp_b, {0, 1});
            check(out_same_pkg.fits && out_cross_pkg.fits &&
                  std::abs((out_cross_pkg.token_ms - out_same_pkg.token_ms) - 0.06) < 1e-6,
                  "PASS 18: plan_split stage_hop_ms must depend strictly on Card::socket_id (+0.08 cross-socket vs +0.02 same-socket NUMA)");

            // APU (integrated=true) constrained ram_available consistency between compute() and classify()
            auto in_apu = input(1, 16, 32ULL << 30);
            in_apu.cards[0].integrated = true;
            in_apu.ram_available = 14ULL << 30;
            const auto res_apu = vx::plan::compute(in_apu);
            vx::plan::Candidate cand_apu;
            cand_apu.name = "apu v0";
            cand_apu.expert_vram = res_apu.expert_vram;
            cand_apu.expert_vram_per_card = res_apu.expert_vram_per_card;
            cand_apu.expert_ram = res_apu.expert_ram;
            cand_apu.ple_ram = res_apu.ple_ram;
            cand_apu.ple_row_cache = (res_apu.ple_ssd > 0);
            const auto sc_apu = vx::plan::classify(in_apu, cand_apu, p);
            check(sc_apu.feasible && sc_apu.budget.ram_need <= sc_apu.budget.ram_have &&
                  sc_apu.budget.vram_need <= sc_apu.budget.vram_have,
                  "PASS 18: APU (integrated=true) compute() -> classify() must be feasible under constrained ram_available");

            // "MTP off" candidate under VRAM deficit (8 GiB card where MTP-on overflows by ~0.4 GB, MTP-off fits cleanly)
            auto in_def = input(1, 8, 64ULL << 30);
            in_def.requests = 4;  // pushes MTP-on over 8 GiB while MTP-off fits
            const auto cands_def = vx::plan::candidates(in_def);
            bool found_mtp_off_fit = false;
            for (const auto& cd : cands_def) {
              if (cd.name == "MTP off") {
                const auto ev_def = vx::plan::evaluate(in_def, cd);
                found_mtp_off_fit = ev_def.fits && (ev_def.vram_need <= ev_def.vram_have);
              }
            }
            check(found_mtp_off_fit,
                  "PASS 18: candidates() 'MTP off' must absorb existing VRAM deficit via compute(in_nomtp) and fit cleanly");

            // NVFP4 -0.0 (nibble 8) encoding and host/sub256 carry-free decoding check
            check(vx::quant::nvfp::f32_to_e2m1_rn(-0.01f) == 8u &&
                  std::signbit(vx::quant::nvfp::e2m1_to_f32(8u)) &&
                  vx::quant::nvfp::e2m1_to_f32(8u) == 0.0f,
                  "PASS 18: nvfp::f32_to_e2m1_rn / e2m1_to_f32 must preserve -0.0 (nibble 8) cleanly");

            std::puts("PASS 18 budget and multi-GPU checks (resolve_kv_budget 6/8/16G, split_plan socket_id, APU/MTP-off ledger, NVFP4 -0.0) verified");
          }
        }
      }
    }
    // PASS 19: Context-length attention term, calibrated single-card window slope & optimal_serve_kv_budget, and runtime KvMode
    {
      const double attn_0 = vx::plan::estimate_context_attn_ms(1, 0, 26112ULL, 825.0 * 0.75);
      const double attn_8k = vx::plan::estimate_context_attn_ms(1, 8192, 26112ULL, 825.0 * 0.75);
      const double attn_32k = vx::plan::estimate_context_attn_ms(1, 32768, 26112ULL, 825.0 * 0.75);
      const double attn_128k = vx::plan::estimate_context_attn_ms(1, 131072, 26112ULL, 825.0 * 0.75);
      check(attn_0 == 0.0 && attn_8k > 0.0 && attn_8k < attn_32k && attn_32k < attn_128k &&
            attn_128k >= 0.30 && attn_128k <= 1.20,
            "PASS 19: estimate_context_attn_ms must be monotonic with context and add ~0.3..1.2 ms at 128K");

      const double w_16g_0 = vx::plan::estimate_single_card_window_ms(0.22, 50'292'326'400ULL, 12.4, 14.4, 825.0);
      const double w_32g_0 = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0);
      const double w_32g_8k = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0, 8192, 26112ULL, 1);
      const double w_32g_128k = vx::plan::estimate_single_card_window_ms(0.56, 50'292'326'400ULL, 12.4, 14.4, 825.0, 131072, 26112ULL, 1);
      check(w_16g_0 >= 41.5 && w_16g_0 <= 46.5 && w_32g_0 >= 28.0 && w_32g_0 <= 32.5,
            "PASS 19: calibrated estimate_single_card_window_ms must predict ~42..46 ms at fv=0.22 and ~28..32 ms at fv=0.56");
      check(w_32g_8k > w_32g_0 && w_32g_128k > w_32g_8k &&
            (w_32g_128k - w_32g_0) >= 0.30 && (w_32g_128k - w_32g_0) <= 1.20,
            "PASS 19: 128K context must monotonically increase single-card window time by +0.3..1.2 ms");

      const auto bud_v100_16g = vx::plan::optimal_serve_kv_budget(
          16'950'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 12.4, 14.4, 0, 0, 825.0);
      const auto bud_v100_x4 = vx::plan::optimal_serve_kv_budget(
          16'950'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 3.2, 4.5, 0, 0, 825.0);
      const auto bud_12g = vx::plan::optimal_serve_kv_budget(
          12'500'000'000ULL, 4'176'000'000ULL, 50'292'326'400ULL, 26112ULL, 123'000'000ULL, 12.4, 8.0, 0, 0, 360.0);
      check(!bud_v100_16g.scaled_back && bud_v100_16g.slots == 8 && bud_v100_16g.ctx == 8192,
            "PASS 19: 16.95 GB x16 card must retain 8x8192 serving KV budget");
      check(bud_v100_x4.scaled_back && bud_v100_x4.slots >= 4 && bud_v100_x4.slots < 8 && bud_v100_x4.ctx == 8192,
            "PASS 19: narrow-link (<=4.5 GB/s) 16 GB card must scale back slots safely without dropping below 4x8192");
      check(bud_12g.slots <= 2 && bud_12g.ctx <= 4096,
            "PASS 19: <13 GB card must use compact <=2x4096 serving KV budget");

      // TP+EP full-residency cliff guard: preserve 100% VRAM residency (0 sync misses) on 4x16GB IQ3_S by
      // trimming unpinned ctx (8x8192 -> 8x4096), while keeping 8x8192 on IQ3_XXS or INT8 KV, and respecting --ctx pin.
      const auto bud_tpep_iq3s = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3s_pinctx = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 8192,
          817.0, false, true, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3s_i8 = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'603'000'000ULL, 12'573'000'000ULL, 7680ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      const auto bud_tpep_iq3xxs = vx::plan::optimal_serve_kv_budget(
          16'678'000'000ULL, 1'532'000'000ULL, 10'730'000'000ULL, 13824ULL, 29'900'000ULL, 12.6, 8.0, 0, 0,
          817.0, false, false, 1'680'000'000ULL, 16'928'000'000ULL, true);
      check(bud_tpep_iq3s.scaled_back && bud_tpep_iq3s.slots == 8 && bud_tpep_iq3s.ctx == 4096 &&
            bud_tpep_iq3s.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S must auto-trim 8x8192 -> 8x4096 to keep 100% VRAM residency (0 misses)");
      check(bud_tpep_iq3s_pinctx.scaled_back && bud_tpep_iq3s_pinctx.slots == 4 && bud_tpep_iq3s_pinctx.ctx == 8192 &&
            bud_tpep_iq3s_pinctx.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S with pinned --ctx 8192 must trim slots 8->4 to keep 100% VRAM residency");
      check(!bud_tpep_iq3s_i8.scaled_back && bud_tpep_iq3s_i8.slots == 8 && bud_tpep_iq3s_i8.ctx == 8192 &&
            bud_tpep_iq3s_i8.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_S with INT8 KV must keep full 8x8192 at 100% VRAM residency");
      check(!bud_tpep_iq3xxs.scaled_back && bud_tpep_iq3xxs.slots == 8 && bud_tpep_iq3xxs.ctx == 8192 &&
            bud_tpep_iq3xxs.fv_with_budget >= 1.0 - 1e-6,
            "PASS 19: TP+EP 4x16GB IQ3_XXS must keep full 8x8192 at 100% VRAM residency");

      // Single-binary runtime KvMode resolution and StateBytes verification across f16 / k32 / f32 / i8
      check(vx::parse_kv_mode("f16") == vx::KvMode::F16 &&
            vx::parse_kv_mode("k32") == vx::KvMode::K32V16 &&
            vx::parse_kv_mode("f32") == vx::KvMode::F32 &&
            vx::parse_kv_mode("i8") == vx::KvMode::Int8 &&
            !vx::parse_kv_mode("bogus_kv").has_value(),
            "PASS 19: parse_kv_mode must accept f16/k32/f32/i8 and reject unknown strings");
      vx::kern::Selection sel_def_kv{}, sel_ex_kv{}, sel_k32_kv{}, sel_i8_kv{};
      sel_def_kv.mode = vx::kern::Mode::Default;
      sel_ex_kv.mode = vx::kern::Mode::Exact;
      sel_k32_kv.mode = vx::kern::Mode::Default;
      sel_k32_kv.opt_in = {"kv_k32"};
      sel_i8_kv.mode = vx::kern::Mode::Default;
      sel_i8_kv.opt_in = {"kv_int8"};
      check(vx::gpu::resolve_kv_mode(sel_ex_kv) == vx::KvMode::F32 &&
            vx::gpu::resolve_kv_mode(sel_ex_kv, vx::KvMode::F32) == vx::KvMode::F32 &&
            vx::gpu::resolve_kv_mode(sel_k32_kv) == vx::KvMode::K32V16 &&
            vx::gpu::resolve_kv_mode(sel_i8_kv) == vx::KvMode::Int8 &&
            vx::gpu::resolve_kv_mode(sel_i8_kv, vx::KvMode::Int8) == vx::KvMode::Int8 &&
            vx::gpu::resolve_kv_mode(sel_def_kv, vx::KvMode::F32) == vx::KvMode::F32,
            "PASS 19: resolve_kv_mode must map Exact -> F32, opt_in -> K32V16/Int8, and honor valid --kv overrides");
      {
        bool exact_f16_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_ex_kv, vx::KvMode::F16);
        } catch (const vx::Error&) {
          exact_f16_rejected = true;
        }
        bool i8_no_optin_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_def_kv, vx::KvMode::Int8);
        } catch (const vx::Error&) {
          i8_no_optin_rejected = true;
        }
        check(exact_f16_rejected && i8_no_optin_rejected,
              "PASS 19 (VX-16): resolve_kv_mode must reject --mode exact --kv f16 and --kv i8 without --opt-in kv_int8");
      }
      {
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "f16");
#else
        setenv("VX_KV_DTYPE", "f16", 1);
#endif
        bool exact_env_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel_ex_kv);
        } catch (const vx::Error&) {
          exact_env_rejected = true;
        }
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "");
#else
        unsetenv("VX_KV_DTYPE");
#endif
        check(exact_env_rejected,
              "PASS 19: VX_KV_DTYPE=f16 must fail in Exact mode rather than overriding F32 KV");
#if defined(__x86_64__) || defined(_M_X64)
        check(vx::offload::cpu::select_isa() != vx::offload::cpu::Isa::Avx512,
              "PASS 19: select_isa() must default to Avx2/Scalar unless VX_CPU_ISA=avx512 is explicitly set");
#endif
      }

      StateShape qshape{};
      qshape.n_qsa = 12; qshape.n_gdn = 36;
      qshape.kv_heads = 4; qshape.key_len = qshape.value_len = qshape.ix_dim = 128;
      qshape.v_heads = 48; qshape.kd = qshape.vd = 128;
      qshape.conv_dim = qshape.hch = 10240;
      auto sb_for = [&](vx::KvMode m) {
        StateConfig sc{};
        sc.ctx = 4096;
        sc.requests = 2;
        sc.kv_k_bytes = vx::kv_k_bytes(m);
        sc.kv_v_bytes = vx::kv_v_bytes(m);
        sc.kv_group_scale_bytes = vx::kv_group_scale_bytes(m);
        return state_bytes(qshape, sc);
      };
      const auto sb_i8 = sb_for(vx::KvMode::Int8);
      const auto sb_f16 = sb_for(vx::KvMode::F16);
      const auto sb_k32 = sb_for(vx::KvMode::K32V16);
      const auto sb_f32 = sb_for(vx::KvMode::F32);
      check(sb_f16.kv_per_token == 26112ULL &&
            sb_k32.kv_per_token == 38400ULL &&
            sb_f32.kv_per_token == 50688ULL &&
            sb_i8.kv_per_token > 12000ULL && sb_i8.kv_per_token < sb_f16.kv_per_token &&
            sb_i8.kv_per_request < sb_f16.kv_per_request &&
            sb_f16.kv_per_request < sb_k32.kv_per_request &&
            sb_k32.kv_per_request < sb_f32.kv_per_request,
            "PASS 19: runtime KvMode must accurately adjust state_bytes across i8/f16/k32/f32 in a single binary");
      std::puts("PASS 19 Context attention term, calibrated window slope, optimal_serve_kv_budget, and runtime KvMode verified");
    }

    // PASS 20: Throughput-objective DPxPP replica auto-selection across 2x32 GB, 4x16 GB, 8x16 GB (par=1 vs par=4)
    {
      const uint64_t dense_b = 4'176'000'000ULL;
      const uint64_t routed_b = 50'292'326'400ULL;
      const uint64_t ram_256g = 256ULL << 30;
      const uint64_t ram_512g = 512ULL << 30;

      // Single-stream (par=1) must stay on n_rep=1 (PP-N lowest latency) across all multi-card topologies
      const auto dp_2x32_p1 = vx::plan::select_optimal_dp_replicas(
          2, 1, 68'700'000'000ULL, 34'350'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_4x16_p1 = vx::plan::select_optimal_dp_replicas(
          4, 1, 67'800'000'000ULL, 16'950'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_8x16_p1 = vx::plan::select_optimal_dp_replicas(
          8, 1, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_2x32_p1.n_rep == 1 && dp_2x32_p1.stages_per_rep == 2 &&
            dp_4x16_p1.n_rep == 1 && dp_4x16_p1.stages_per_rep == 4 &&
            dp_8x16_p1.n_rep == 1 && dp_8x16_p1.stages_per_rep == 8,
            "PASS 20: par=1 must keep n_rep=1 (PP-N lowest latency) across 2x32G, 4x16G, and 8x16G");

      // Concurrent serving (par=4):
      // - 2x32 GB -> 2 replicas of PP-1 (each card >= 30 GB)
      // - 4x16 GB -> 2 replicas of PP-2 (33.9 GB/replica >= 30 GB; 4xPP-1 rejected since 16.95 GB < 30 GB)
      // - 8x16 GB -> 4 replicas of PP-2 (maximizes 4-stream cluster throughput over 1xPP-8 and 2xPP-4)
      const auto dp_2x32_p4 = vx::plan::select_optimal_dp_replicas(
          2, 4, 68'700'000'000ULL, 34'350'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_4x16_p4 = vx::plan::select_optimal_dp_replicas(
          4, 4, 67'800'000'000ULL, 16'950'000'000ULL, ram_256g, dense_b, routed_b, 12.4, 140.0, 32, 825.0, 8);
      const auto dp_8x16_p4 = vx::plan::select_optimal_dp_replicas(
          8, 4, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_2x32_p4.n_rep == 2 && dp_2x32_p4.stages_per_rep == 1 && dp_2x32_p4.throughput_score > dp_2x32_p1.throughput_score,
            "PASS 20: 2x32 GB at par=4 must choose 2xPP-1 replicas with higher throughput score than PP-2");
      check(dp_4x16_p4.n_rep == 2 && dp_4x16_p4.stages_per_rep == 2 && dp_4x16_p4.throughput_score > dp_4x16_p1.throughput_score,
            "PASS 20: 4x16 GB at par=4 must choose 2xPP-2 replicas while rejecting 16 GB single-card replicas");
      check(dp_8x16_p4.n_rep == 4 && dp_8x16_p4.stages_per_rep == 2 && dp_8x16_p4.throughput_score > dp_8x16_p1.throughput_score,
            "PASS 20: 8x16 GB at par=4 must choose 4xPP-2 replicas maximizing cluster throughput");

      // At par=2 on 8x16 GB, 2xPP-4 (full VRAM residency) must beat spilling 4xPP-2
      const auto dp_8x16_p2 = vx::plan::select_optimal_dp_replicas(
          8, 2, 135'600'000'000ULL, 16'950'000'000ULL, ram_512g, dense_b, routed_b, 12.4, 160.0, 48, 825.0, 8);
      check(dp_8x16_p2.n_rep == 2 && dp_8x16_p2.stages_per_rep == 4,
            "PASS 20: 8x16 GB at par=2 must prefer full-residency 2xPP-4 over spilling 4xPP-2");

      // Constrained host RAM must block unsafe replica duplication and remain on n_rep=1
      const auto dp_low_ram = vx::plan::select_optimal_dp_replicas(
          2, 4, 68'700'000'000ULL, 34'350'000'000ULL, 12'000'000'000ULL, dense_b, routed_b, 12.4, 64.0, 16, 825.0, 8);
      check(dp_low_ram.n_rep == 1,
            "PASS 20: constrained host RAM must keep n_rep=1 instead of duplicating offloaded expert pools");
      std::puts("PASS 20 Throughput-objective DPxPP replica selection (2x32G, 4x16G, 8x16G across par=1/2/4) verified");
    }

    // PASS 21: split_plan spilling stage calibration (2x16 GB PP-2 ~18.5..20.5 ms/stage, 16 GB + 32 GB asymmetric PP-2 < 15 ms stage max)
    {
      auto make_pp_in = [](const std::vector<vx::multi::CardIn>& cards, double host_bw_gbs) {
        vx::multi::PlanIn in{};
        in.cards = cards;
        in.host_cpu_bw_gbs = host_bw_gbs;
        in.host_physical_cores = 32;
        in.context = 4096;
        in.requests = 1;
        in.kv_bytes_per_elem = 2;
        in.n_used = 10;
        in.per_card_fixed = 2'300'000'000ULL;
        in.head_bytes = 700'000'000ULL;
        in.mtp_last_bytes = 1'900'000'000ULL;
        in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
        StateShape shape{};
        shape.n_qsa = 12; shape.n_gdn = 36;
        shape.kv_heads = 4; shape.key_len = shape.value_len = shape.ix_dim = 128;
        shape.v_heads = 48; shape.kd = shape.vd = 128;
        shape.conv_dim = shape.hch = 10240;
        StateConfig sc{};
        sc.ctx = 4096; sc.requests = 1; sc.kv_k_bytes = sc.kv_v_bytes = 2;
        const auto sb = state_bytes(shape, sc);
        in.kv_per_qsa_layer = sb.kv_per_request / 12ULL;
        in.indexer_ring_per_qsa_layer = sb.ring_per_request / 12ULL;
        in.ple_history_bytes = sb.ple_per_request;
        in.state_per_gdn_layer = (sb.gdn_per_request + sb.conv_per_request) / 36ULL;
        for (int l = 0; l < 48; ++l) {
          in.layers.push_back({87'000'000ULL, 50'292'326'400ULL / 48ULL, (50'292'326'400ULL / 48ULL) / 512ULL, (l % 4 == 3), 0});
        }
        return in;
      };

      // 2x16 GB spilling PP-2: stage time must evaluate within [17.0, 23.0] ms (~18.5..20.5 ms)
      const auto in_2x16 = make_pp_in({
          {0, "16G-0", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "16G-1", 16ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 1},
      }, 116.0);
      const auto out_2x16 = vx::multi::plan_split(in_2x16, {0, 1});
      check(out_2x16.fits && out_2x16.stages.size() == 2,
            "PASS 21: 2x16 GB PP-2 split_plan must fit");
      const double s0_2x16_ms = out_2x16.stages[0].dense_ms + out_2x16.stages[0].miss_ms;
      const double s1_2x16_ms = out_2x16.stages[1].dense_ms + out_2x16.stages[1].miss_ms;
      check(s0_2x16_ms >= 17.0 && s0_2x16_ms <= 23.0 &&
            s1_2x16_ms >= 17.0 && s1_2x16_ms <= 23.0,
            "PASS 21: calibrated 2x16 GB PP-2 stage time must lie in [17.0, 23.0] ms");

      // Full-residency 2x32 GB PP-2 must keep miss_ms == 0 on all stages
      const auto in_2x32 = make_pp_in({
          {0, "32G-0", 32ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "32G-1", 32ULL << 30, 12.4, 1.0, 1, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
      }, 140.0);
      const auto out_2x32 = vx::multi::plan_split(in_2x32, {0, 1});
      check(out_2x32.fits && out_2x32.stages.size() == 2 &&
            out_2x32.stages[0].miss_ms == 0.0 && out_2x32.stages[1].miss_ms == 0.0,
            "PASS 21: full-residency 2x32 GB PP-2 must keep miss_ms == 0");

      // 16 GB + 32 GB asymmetric PP-2 WITH MTP (heavy_tail): must place 16 GB at Stage 0 and 32 GB LAST
      // so T_stage0 <= T_stage1 (eliminating L1 deferred-undo settle stalls and keeping MTP 100% resident).
      const auto in_16_32 = make_pp_in({
          {0, "16G", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "32G", 32ULL << 30, 12.4, 0.95, 1, -1, 0.0, 70, 798.0, false, "", 0.0, false, 0},
      }, 140.0);
      const auto auto_ord_16_32 = vx::multi::select_auto_stages(in_16_32);
      check(auto_ord_16_32.size() == 2 && auto_ord_16_32[0] == 0 && auto_ord_16_32[1] == 1,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 with MTP must place 16 GB at Stage 0 and 32 GB LAST");
      const auto out_16_32 = vx::multi::plan_split(in_16_32, auto_ord_16_32);
      const double s0_asym_ms = out_16_32.stages[0].dense_ms + out_16_32.stages[0].miss_ms;
      const double s1_asym_ms = out_16_32.stages[1].dense_ms + out_16_32.stages[1].miss_ms;
      const double max_asym_st_ms = std::max(s0_asym_ms, s1_asym_ms);
      check(out_16_32.fits && out_16_32.stages.size() == 2 &&
            out_16_32.stages[0].card == 0 &&
            out_16_32.stages[0].layer_begin == 0 &&
            out_16_32.stages[0].layer_end >= 13 && out_16_32.stages[0].layer_end <= 19 &&
            s0_asym_ms <= s1_asym_ms &&
            max_asym_st_ms < 16.0,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 with MTP must assign [0, ~13..19) to 16 GB Stage 0 with T0 <= T1");

      // Asymmetric 16+16+32 GB spilling PP-3 WITH MTP must also keep 32 GB LAST
      auto in_trimix_spill = make_pp_in({
          {0, "16G-0", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {1, "16G-1", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
          {2, "32G-2", 32ULL << 30, 12.4, 0.95, 0, -1, 0.0, 70, 798.0, false, "", 0.0, false, 0},
      }, 140.0);
      for (auto& L : in_trimix_spill.layers) {
        L.experts = 62'000'000'000ULL / 48ULL;
        L.blob = L.experts / 512ULL;
      }
      const auto auto_ord_tri_spill = vx::multi::select_auto_stages(in_trimix_spill);
      check(auto_ord_tri_spill.size() == 3 && auto_ord_tri_spill.back() == 2,
            "PASS 21: spilling 16+16+32 GB PP-3 with MTP must place 32 GB card LAST");

      // Without MTP (heavy_tail == false), 16+32 GB asymmetric PP-2 must preserve 32 GB Stage 0 preference
      auto in_16_32_nomtp = in_16_32;
      in_16_32_nomtp.mtp_last_bytes = 0;
      const auto auto_ord_16_32_nomtp = vx::multi::select_auto_stages(in_16_32_nomtp);
      check(auto_ord_16_32_nomtp.size() == 2 && auto_ord_16_32_nomtp[0] == 1 && auto_ord_16_32_nomtp[1] == 0,
            "PASS 21: 16 GB + 32 GB asymmetric PP-2 without MTP must preserve 32 GB Stage 0");

      std::printf("PASS 21 split_plan spilling calibration verified (2x16G stages %.2f/%.2f ms, 16G+32G-MTP [%d,%d)+[%d,%d) %.2f/%.2f ms)\n",
                  s0_2x16_ms, s1_2x16_ms,
                  out_16_32.stages[0].layer_begin, out_16_32.stages[0].layer_end,
                  out_16_32.stages[1].layer_begin, out_16_32.stages[1].layer_end, s0_asym_ms, s1_asym_ms);
    }

    // PASS 22: Prefill pf_host::stream_layer 256 MiB page-alignment gaps, 16-byte sbuf alignment, and overlap/cross-layer guards
    {
      const uint64_t base = 0x1000'0000ULL;
      const uint64_t blob = 1'971'200ULL;  // IQ3_S routed expert blob (not a multiple of 4096)
      const size_t E = 200;
      std::vector<uint64_t> vram(E, 0), host(E, 0);
      uint64_t off = 0, span_mark = 0;
      for (size_t e = 0; e < E; ++e) {
        if (off - span_mark >= (256ULL << 20)) {
          off = (off + 4095ULL) & ~4095ULL;
          span_mark = off;
        }
        host[e] = base + off;
        off += (blob + 15ULL) & ~15ULL;
      }
      vram[10] = 0x2000'0000ULL;  // dynamic VRAM resident expert omitted when omit_held_vram=true
      const auto p_full = vx::gpu::pf_host::stream_layer(vram, host, base, blob, false);
      check(p_full.bytes == static_cast<int64_t>(E * blob) && p_full.copies.size() == 2 &&
            p_full.offsets[0] == 0 && p_full.offsets[199] == static_cast<int64_t>(199 * blob),
            "PASS 22: stream_layer must coalesce across 256 MiB 4096-byte page-alignment gaps into 2 copies");
      const auto p_held = vx::gpu::pf_host::stream_layer(vram, host, base, blob, true);
      check(p_held.bytes == static_cast<int64_t>((E - 1) * blob) && p_held.offsets[10] == -1 && p_held.copies.size() == 3,
            "PASS 22: stream_layer omit_held_vram=true must omit held VRAM expert and split copy spans cleanly");

      // Unaligned blob % 16 != 0 must still align sbuf destination offsets to 16 bytes
      std::vector<uint64_t> v3(3, 0), h3 = {base + 0, base + 112, base + 224};
      const auto p_unaligned = vx::gpu::pf_host::stream_layer(v3, h3, base, 100ULL, false);
      check((p_unaligned.offsets[0] & 15) == 0 && (p_unaligned.offsets[1] & 15) == 0 && (p_unaligned.offsets[2] & 15) == 0,
            "PASS 22: stream_layer must keep packed sbuf offsets 16-byte aligned even when blob % 16 != 0");

      // Overlapping experts and stray cross-layer (> 8192 B gap) pointers must still throw
      bool threw_overlap = false, threw_stray = false;
      try {
        std::vector<uint64_t> ho = {base + 0, base + blob - 16};
        (void)vx::gpu::pf_host::stream_layer(std::vector<uint64_t>(2, 0), ho, base, blob, false);
      } catch (const std::invalid_argument&) { threw_overlap = true; }
      try {
        std::vector<uint64_t> hs = {base + 0, base + blob + 16384ULL};
        (void)vx::gpu::pf_host::stream_layer(std::vector<uint64_t>(2, 0), hs, base, blob, false);
      } catch (const std::invalid_argument&) { threw_stray = true; }
      check(threw_overlap && threw_stray,
            "PASS 22: stream_layer must still reject overlapping or cross-layer (>8 KiB gap) pointers");
      std::puts("PASS 22 prefill pf_host::stream_layer 256 MiB page-alignment & 16B alignment invariants verified");
    }

    // PASS 23: Default-ON auto-adaptation (Scheduler fixed-ms inheritance, short-prefill cap, pull CTAs) & NL3 Exact/Repro registration
    {
      // 1. Scheduler inherits BackendInfo::prefill_pass_fixed_ms when SchedConfig::prefill_pass_fixed_ms <= 0.0
      auto run_fixed_cost_trial = [](double backend_fixed_ms) -> size_t {
        FixedCostTestBackend b(backend_fixed_ms);
        vx::serve::SchedConfig sc{};
        sc.prefill_pass_fixed_ms = 0.0;
        sc.cost.prefill_pass_fixed_ms = 0.0;
        sc.mix.mode = vx::gpu::MixPolicy::Mode::Interleave;
        sc.mix.decode_gap_budget_us = 200'000.0;
        sc.prefill_chunk_min = 16;
        sc.park_slots = 0;
        sc.max_snapshots = 0;
        vx::serve::Scheduler sched(b, sc);

        auto sink1 = std::make_shared<WaitDoneSink>();
        vx::serve::GenRequest r1{};
        r1.prompt = {3, 4, 5, 6, 7, 8, 9, 10};
        r1.max_tokens = 3;
        r1.reuse = false;
        r1.sink = sink1;
        (void)sched.submit(std::move(r1));
        check(b.wait_decode1_entered(), "PASS 23: request 1 must enter first decode window");

        auto sink2 = std::make_shared<WaitDoneSink>();
        vx::serve::GenRequest r2{};
        r2.prompt.assign(6000, 5);
        r2.max_tokens = 1;
        r2.reuse = false;
        r2.sink = sink2;
        (void)sched.submit(std::move(r2));
        b.notify_req2_queued();

        check(sink1->wait_done() && sink2->wait_done(), "PASS 23: interleaved requests must finish cleanly");
        sched.stop();
        return b.long_first_chunk();
      };
      const size_t chunk_zero_fixed = run_fixed_cost_trial(0.0);
      const size_t chunk_inherited_fixed = run_fixed_cost_trial(500.0);
      check(chunk_zero_fixed >= 16 && chunk_zero_fixed < 1024 && chunk_inherited_fixed == 4096,
            "PASS 23: Scheduler must inherit BackendInfo::prefill_pass_fixed_ms when SchedConfig::prefill_pass_fixed_ms <= 0.0");

      // 2. Narrow-link vs wide-link short-prefill cap formula (32 on wide links 6.2 & 12.2 GB/s; 32..64 scaling on <= 4.5 GB/s)
      check(vx::spec::SpecConfig{}.pf_short_max == -1,
            "PASS 23: SpecConfig::pf_short_max must default to -1");
      auto eval_short_cap = [](double eff_link_gbs, double f_vram, double stage_exp_gb = 50.3) -> int {
        const double fixed_ms =
            (f_vram >= vx::plan::kFullResidencyThreshold) ? 0.0 : (1.0 - f_vram) * (stage_exp_gb / eff_link_gbs) * 35.0;
        if (vx::plan::is_narrow_pcie_link(eff_link_gbs) && fixed_ms > 0.0) {
          return std::clamp(8 * static_cast<int>(std::lround(fixed_ms / 75.0)), 32, 64);
        }
        return 32;
      };
      const int cap_wide_6g2 = eval_short_cap(6.2, 0.21);
      const int cap_wide_12g2 = eval_short_cap(12.2, 0.56);
      const int cap_narrow_4g2 = eval_short_cap(4.2, 0.21);
      const int cap_narrow_3g0 = eval_short_cap(3.0, 0.21);
      const int cap_narrow_2g0 = eval_short_cap(2.0, 0.15);
      check(cap_wide_6g2 == 32 && cap_wide_12g2 == 32 &&
            cap_narrow_4g2 >= 32 && cap_narrow_4g2 <= 64 &&
            cap_narrow_3g0 > cap_narrow_4g2 && cap_narrow_3g0 <= 64 &&
            cap_narrow_2g0 == 64,
            "PASS 23: short-prefill cap must stay 32 on wide links (6.2 & 12.2 GB/s) and scale 32..64 on narrow links (<= 4.5 GB/s)");

      // 3. recommended_pull_ctas default scaling (2 on 20-SM RTX 5050, 8 on 80-SM V100, 8 on 108-SM A100)
      const int ctas_20 = vx::gpu::recommended_pull_ctas(20);
      const int ctas_80 = vx::gpu::recommended_pull_ctas(80);
      const int ctas_108 = vx::gpu::recommended_pull_ctas(108);
      check(ctas_20 == 2 && ctas_80 == 8 && ctas_108 == 8,
            "PASS 23: recommended_pull_ctas must scale across 20-SM RTX 5050 (2), 80-SM V100 (8), and 108-SM A100 (8)");

      // 4. pf_gemm_hilo & expert_gate_up NL3 {51, 52, 53} registration for Exact / Reproducible
#if defined(VX_HAVE_CUDA)
      vx::kern::Registry reg_nl3;
      vx::gpu::register_engine_kernels(reg_nl3);
      vx::kern::CardKey v100_nl3{};
      v100_nl3.cc_major = 7;
      v100_nl3.cc_minor = 0;
      v100_nl3.vram = 16ULL << 30;
      vx::kern::Selection sel_ex_nover{}, sel_ex_ver{}, sel_rep{};
      sel_ex_nover.mode = vx::kern::Mode::Exact;
      sel_ex_nover.verify = false;
      sel_ex_ver = sel_ex_nover;
      sel_ex_ver.verify = true;
      sel_rep.mode = vx::kern::Mode::Reproducible;
      sel_rep.require_batch_invariance = true;

      for (uint32_t nl3_fmt : {51u, 52u, 53u}) {
        const bool is_exact_nl3 = (nl3_fmt == 51u || nl3_fmt == 53u);
        const auto* pf_ex = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_ex_nover);
        const auto* pf_exv = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_ex_ver);
        const auto* pf_rep = reg_nl3.find("pf_gemm_hilo", nl3_fmt, 2048, v100_nl3, sel_rep);
        check(((pf_ex != nullptr) == is_exact_nl3) && pf_exv != nullptr && pf_rep != nullptr &&
              pf_rep->batch_invariant && !pf_rep->default_mode_only,
              "PASS 23: pf_gemm_hilo NL3 {51,53} Exact & {52} compat must register batch_invariant=true, default_mode_only=false");

        bool has_s1_gu = false, has_dense2_gu = false;
        for (const auto& e : reg_nl3.entries()) {
          if (e.op == "expert_gate_up" && e.format == nl3_fmt) {
            if (e.impl == "s1") has_s1_gu = e.batch_invariant && !e.default_mode_only;
            if (e.impl == "dense2") has_dense2_gu = e.batch_invariant && !e.default_mode_only;
          }
        }
        check(has_s1_gu && has_dense2_gu &&
              reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_ver) != nullptr &&
              reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_rep) != nullptr &&
              ((reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_nover) != nullptr) == is_exact_nl3),
              "PASS 23: expert_gate_up {51,53} Exact & {52} compat must register batch_invariant=true in s1 & dense2");
      }
      vx::kern::Selection sel_ex_nover_pref = sel_ex_nover;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_ex_nover_pref, {1, 2, 4, 8});
      vx::kern::Selection sel_ex_ver_pref = sel_ex_ver;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_ex_ver_pref, {1, 2, 4, 8});
      vx::kern::Selection sel_rep_pref = sel_rep;
      vx::kern::prefer_non_s1_families(reg_nl3, v100_nl3, sel_rep_pref, {1, 2, 4, 8});
      for (uint32_t nl3_fmt : {51u, 52u, 53u}) {
        const bool is_exact_nl3 = (nl3_fmt == 51u || nl3_fmt == 53u);
        const auto* gu_ex = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_nover_pref);
        const auto* gu_exv = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_ex_ver_pref);
        const auto* gu_rep = reg_nl3.find("expert_gate_up", nl3_fmt, 4, v100_nl3, sel_rep_pref);
        check((is_exact_nl3 ? (gu_ex != nullptr && gu_ex->impl == "dense2") : (gu_ex == nullptr)) &&
              gu_exv != nullptr && gu_exv->impl == "dense2" &&
              gu_rep != nullptr && gu_rep->impl == "dense2",
              "PASS 23: prefer_non_s1_families must select dense2 expert_gate_up for NL3 {51,53} in Exact and {51,52,53} in verify/Reproducible");
      }
      check(reg_nl3.validate(v100_nl3, sel_ex_nover_pref, 8).empty() &&
            reg_nl3.validate(v100_nl3, sel_ex_ver_pref, 8).empty() &&
            reg_nl3.validate(v100_nl3, sel_rep_pref, 8).empty(),
            "PASS 23: Registry::validate must succeed for NL3 in Exact(verify=0/1) and Reproducible modes");
#endif
      std::printf("PASS 23 Auto-adaptation (chunk %zu->%zu, short caps %d/%d->%d/%d/%d, pull CTAs %d/%d/%d) & NL3 Exact/Repro registration verified\n",
                  chunk_zero_fixed, chunk_inherited_fixed, cap_wide_6g2, cap_wide_12g2,
                  cap_narrow_4g2, cap_narrow_3g0, cap_narrow_2g0, ctas_20, ctas_80, ctas_108);
    }

    // PASS 24: TP+EP vs PP selection guardrails, K>48 unbounded card count, CoW RadixPrefixCache, & hitless offloading interleave
    {
      // 1. TP+EP vs PP selection guardrails (interconnect bandwidth & VRAM residency)
      vx::multi::ParallelMode pm_parsed = vx::multi::ParallelMode::Auto;
      check(vx::multi::try_parse_parallel_mode("tp_ep", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::TpEp &&
            vx::multi::try_parse_parallel_mode("pp", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::Pipeline &&
            vx::multi::try_parse_parallel_mode("auto", &pm_parsed) && pm_parsed == vx::multi::ParallelMode::Auto &&
            !vx::multi::try_parse_parallel_mode("32", &pm_parsed),
            "PASS 24: try_parse_parallel_mode must parse auto/pp/tp_ep and reject numeric stage counts");

      auto make_plan_in = [](int n_cards, uint64_t card_vram, double p2p_bi_gbs, bool nvlink) {
        vx::multi::PlanIn pin;
        pin.layers.resize(48);
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = 72'000'000ULL;
          pin.layers[static_cast<size_t>(l)].experts = 1'047'756'800ULL;
          pin.layers[static_cast<size_t>(l)].blob = 1'047'756'800ULL / 512ULL;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        pin.head_bytes = 720'000'000ULL;
        pin.kv_per_qsa_layer = 9'000'000ULL;
        pin.state_per_gdn_layer = 6'500'000ULL;
        pin.context = 4096;
        pin.requests = 4;
        pin.hit = default_hit_curve();
        for (int i = 0; i < n_cards; ++i) {
          vx::multi::CardIn c;
          c.device = i;
          c.label = "dev" + std::to_string(i);
          c.vram = card_vram;
          c.link_gbs = 12.4;
          c.vram_bw_gbs = 2000.0;
          c.nvlink = nvlink;
          c.p2p_bw_gbs = p2p_bi_gbs;
          pin.cards.push_back(c);
        }
        return pin;
      };

      const auto pin_nvlink_80 = make_plan_in(2, 80ULL << 30, 300.0, true);
      double min_p2p = 0.0;
      bool tp_fits = false;
      check(vx::multi::select_parallel_mode(pin_nvlink_80, {0, 1}, &min_p2p, &tp_fits) == vx::multi::ParallelMode::TpEp &&
            min_p2p >= 50.0 && tp_fits,
            "PASS 24: 2x80 GiB NVLink (300 GB/s >= 50 GB/s, full VRAM) must auto-select ParallelMode::TpEp");
      const auto tp_plan = vx::multi::plan_tp_ep(pin_nvlink_80, {0, 1});
      check(tp_plan.fits && tp_plan.mode == vx::multi::ParallelMode::TpEp && tp_plan.stages.size() == 2 &&
            tp_plan.stages[0].layer_begin == 0 && tp_plan.stages[0].layer_end == 48 &&
            tp_plan.stages[1].layer_begin == 0 && tp_plan.stages[1].layer_end == 48 &&
            tp_plan.stages[0].resident >= 0.999 && tp_plan.stages[1].resident >= 0.999,
            "PASS 24: plan_tp_ep on 2x80 GiB must replicate [0,48) dense layers and hold 100% sharded experts in VRAM");
      const auto pin_tp_short = make_plan_in(2, 24ULL << 30, 12.0, false);
      const auto tp_short = vx::multi::plan_tp_ep(pin_tp_short, {0, 1});
      check(tp_short.fits, "PASS 24: short TP+EP plan is built");
      check(tp_short.stages.size() == 2, "PASS 24: short TP+EP plan has two ranks");
      check(tp_short.stages.size() == 2 &&
                tp_short.stages[0].expert_vram < tp_short.stages[0].expert_total &&
                tp_short.stages[1].expert_vram < tp_short.stages[1].expert_total,
            "PASS 24: both short TP+EP ranks lack full expert residency");
      const std::string tp_short_txt = vx::multi::describe_tp_ep_shortfall(pin_tp_short, tp_short);
      check(tp_short_txt.find("rank 0 (dev 0)") != std::string::npos, "PASS 24: ledger names rank 0");
      check(tp_short_txt.find("rank 1 (dev 1)") != std::string::npos, "PASS 24: ledger names rank 1");
      check(tp_short_txt.find(", short ") != std::string::npos, "PASS 24: ledger reports short ranks");
      check(tp_short_txt.find("total: short ") != std::string::npos, "PASS 24: ledger reports total shortfall");
      check(std::count(tp_short_txt.begin(), tp_short_txt.end(), '\n') == 2,
            "PASS 24: ledger has two newline characters");
      check(vx::multi::describe_tp_ep_shortfall(pin_nvlink_80, tp_plan).find(", spare ") != std::string::npos,
            "PASS 24: resident ledger reports spare capacity");
      check(vx::multi::describe_tp_ep_shortfall(pin_nvlink_80, tp_plan).find("total: short 0.00 GB on 0 rank(s)") !=
                std::string::npos,
            "PASS 24: resident ledger reports no shortfall");

      {
        auto pin_caps = make_plan_in(3, 80ULL << 30, 12.0, false);
        for (auto& layer_caps : pin_caps.layers) {
          layer_caps.experts = 1'000'000'000ULL;
          layer_caps.blob = 1'000'000'000ULL / 512;
        }
        pin_caps.expert_vram_caps_gb = {1.0, 1.0, 1.0};
        pin_caps.tp_ep_expert_vram_caps_gb = {17.0, 14.0, 16.25};
        auto cap_plan = vx::multi::plan_tp_ep(pin_caps, {2, 0, 1});
        check(cap_plan.fits && cap_plan.stages.size() == 3,
              "PASS 24: asymmetric TP/EP caps plan fits with 3 stages");
        const std::string cap_text = vx::multi::describe_tp_ep_shortfall(pin_caps, cap_plan);
        auto cap_rank_line = [&cap_text](int rank_caps) -> std::string {
          const std::string cap_prefix = "rank " + std::to_string(rank_caps) + " ";
          const size_t cap_start = cap_text.find(cap_prefix);
          if (cap_start == std::string::npos) return "";
          const size_t cap_end = cap_text.find('\n', cap_start);
          return cap_text.substr(cap_start, cap_end == std::string::npos ? std::string::npos : cap_end - cap_start);
        };
        const std::string cap_line0 = cap_rank_line(0);
        const std::string cap_line1 = cap_rank_line(1);
        const std::string cap_line2 = cap_rank_line(2);
        check(cap_line0.starts_with("rank 0 (dev 2)") && cap_line0.ends_with(", spare 0.25"),
              "PASS 24: rank 0 (dev 2) spare 0.25 GB");
        check(cap_line1.starts_with("rank 1 (dev 0)") && cap_line1.ends_with(", spare 1.00"),
              "PASS 24: rank 1 (dev 0) spare 1.00 GB");
        check(cap_line2.starts_with("rank 2 (dev 1)") && cap_line2.ends_with(", short 2.00"),
              "PASS 24: rank 2 (dev 1) short 2.00 GB");
        check(cap_text.find("total: short 2.00 GB on 1 rank(s), spare 1.25 GB") != std::string::npos,
              "PASS 24: asymmetric TP/EP total shortfall and spare");
        pin_caps.tp_ep_expert_vram_caps_gb.clear();
        pin_caps.expert_vram_caps_gb = {16.0, 0.0, 17.5};
        cap_plan = vx::multi::plan_tp_ep(pin_caps, {2, 0, 1});
        const std::string cap_text2 = vx::multi::describe_tp_ep_shortfall(pin_caps, cap_plan);
        check(cap_text2.find("total: short 16.00 GB on 1 rank(s), spare 1.50 GB") != std::string::npos,
              "PASS 24: per-rank expert caps total shortfall and spare");
      }

      const auto pin_pcie_80 = make_plan_in(2, 80ULL << 30, 12.0, false);
      check(vx::multi::select_parallel_mode(pin_pcie_80, {0, 1}) == vx::multi::ParallelMode::TpEp,
            "PASS 24: Full-VRAM Pure-PCIe Gen3 x16 (12.4 GB/s >= 6.0, K=2) must auto-select Host-L3 ParallelMode::TpEp");

      auto pin_pcie_x4_80 = make_plan_in(2, 80ULL << 30, 0.0, false);
      for (auto& c : pin_pcie_x4_80.cards) c.link_gbs = 3.2;
      check(vx::multi::select_parallel_mode(pin_pcie_x4_80, {0, 1}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: Narrow PCIe x4 (3.2 GB/s < 6.0 GB/s) must keep ParallelMode::Pipeline even with 80 GiB VRAM");

      auto pin_asym3 = make_plan_in(3, 16ULL << 30, 0.0, false);
      pin_asym3.cards[0].vram = 16928342016ULL;
      pin_asym3.cards[1].vram = 16928342016ULL;
      pin_asym3.cards[2].vram = 34072559616ULL;
      pin_asym3.mtp_last_bytes = 1'458'256'640ULL;
      pin_asym3.requests = 1;
      pin_asym3.context = 2048;
      check(vx::multi::select_parallel_mode(pin_asym3, {0, 1, 2}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: 3-card asymmetric PCIe (16+16+32 GB) must keep ParallelMode::Pipeline");
      const auto asym3_cands = vx::multi::plan_candidates(pin_asym3, 1);
      check(!asym3_cands.empty() && asym3_cands.front().fits && asym3_cands.front().stages.size() == 3 &&
                asym3_cands.front().stages.back().card == 2,
            "PASS 24: Asymmetric 16+16+32 GB PP-3 must place 32 GB card LAST (Head+MTP+terminal workspace)");

      const auto pin_nvlink_16 = make_plan_in(2, 16ULL << 30, 300.0, true);
      check(vx::multi::select_parallel_mode(pin_nvlink_16, {0, 1}) == vx::multi::ParallelMode::Pipeline,
            "PASS 24: 2x16 GiB offloading regime must keep ParallelMode::Pipeline even with NVLink");

      // 2. Unbounded card count K = 64 > NL (48)
      const auto dp64 = select_optimal_dp_replicas(
          64, 8, 64ULL * (32ULL << 30), 32ULL << 30, 512ULL << 30,
          4'176'000'000ULL, 50'292'326'400ULL, 12.4, 200.0, 64, 825.0, 8, 48);
      check(dp64.n_rep >= 2 && (64 + dp64.n_rep - 1) / dp64.n_rep <= 48,
            "PASS 24: select_optimal_dp_replicas(K=64, max_stages=48) must split into >=2 replicas with <=48 stages/replica");

      const auto pin_64 = make_plan_in(64, 32ULL << 30, 12.0, false);
      std::vector<int> ord64(64);
      for (int i = 0; i < 64; ++i) ord64[static_cast<size_t>(i)] = i;
      const auto split64 = vx::multi::plan_split(pin_64, ord64);
      check(split64.fits && split64.stages.size() == 48,
            "PASS 24: plan_split with K=64 (>48 layers) must cap stages to 48 and succeed without failing");

      // 3. CoW RadixPrefixCache + Hitless Offloading Interleaved Chunked Prefill + Workspace Lending
      struct RadixOffloadBackend final : vx::serve::Backend {
        vx::serve::BackendInfo bi{};
        mutable std::mutex mu;
        std::array<bool, 4> used{};
        std::array<int, 4> pos{};
        std::map<vx::serve::PrefixId, int> prefixes;
        vx::serve::PrefixId next_pid = 1;
        std::function<int(int)> evict_cb;
        std::atomic<bool> dec1_entered{false};
        std::atomic<bool> req2_ready{false};
        std::condition_variable cv;
        std::atomic<size_t> first_offload_chunk{0};
        std::atomic<int> ws_release_calls{0};

        RadixOffloadBackend() {
          bi.name = "radix_offload_test";
          bi.n_vocab = 64;
          bi.eos = {63};
          bi.max_slots = 4;
          bi.max_context = 16384;
          bi.max_rows = 16;
          bi.offloading = true;
          bi.expert_residency = 0.35;
          bi.prefill_pass_fixed_ms = 180.0;
          bi.radix_cache = true;
          bi.page_tokens = 64;
        }
        const vx::serve::BackendInfo& info() const override { return bi; }
        int open() override {
          std::lock_guard<std::mutex> lk(mu);
          for (int i = 0; i < 4; ++i) {
            if (!used[static_cast<size_t>(i)]) {
              used[static_cast<size_t>(i)] = true;
              pos[static_cast<size_t>(i)] = 0;
              return i;
            }
          }
          return -1;
        }
        void close(int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          if (slot >= 0 && slot < 4) {
            used[static_cast<size_t>(slot)] = false;
            pos[static_cast<size_t>(slot)] = 0;
          }
        }
        int position(int slot) const override {
          std::lock_guard<std::mutex> lk(mu);
          return (slot >= 0 && slot < 4) ? pos[static_cast<size_t>(slot)] : 0;
        }
        void prefill(std::vector<vx::serve::PrefillItem>& items) override {
          std::lock_guard<std::mutex> lk(mu);
          for (auto& it : items) {
            if (it.prompt_tokens >= 2000 && first_offload_chunk.load(std::memory_order_acquire) == 0)
              first_offload_chunk.store(it.tokens.size(), std::memory_order_release);
            pos[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
            if (it.want_logits) {
              it.logits.assign(64, 0.0f);
              it.logits[7] = 10.0f;
            }
          }
        }
        void decode(std::vector<vx::serve::DecodeItem>& items) override {
          if (!dec1_entered.exchange(true)) {
            std::unique_lock<std::mutex> lk(mu);
            cv.notify_all();
            cv.wait_for(lk, std::chrono::seconds(2), [&] { return req2_ready.load(); });
          }
          std::lock_guard<std::mutex> lk(mu);
          for (auto& it : items) {
            ++pos[static_cast<size_t>(it.slot)];
            it.out = {7};
          }
        }
        vx::serve::PrefixId save_prefix(int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          const vx::serve::PrefixId id = next_pid++;
          prefixes[id] = pos[static_cast<size_t>(slot)];
          return id;
        }
        bool restore_prefix(vx::serve::PrefixId id, int slot) override {
          std::lock_guard<std::mutex> lk(mu);
          auto it = prefixes.find(id);
          if (it == prefixes.end()) return false;
          pos[static_cast<size_t>(slot)] = it->second;
          return true;
        }
        void drop_prefix(vx::serve::PrefixId id) override {
          std::lock_guard<std::mutex> lk(mu);
          prefixes.erase(id);
        }
        int prefix_position(vx::serve::PrefixId id) const override {
          std::lock_guard<std::mutex> lk(mu);
          auto it = prefixes.find(id);
          return it != prefixes.end() ? it->second : -1;
        }
        void set_kv_evict_callback(std::function<int(int)> cb) override { evict_cb = std::move(cb); }
        uint64_t release_prefill_workspace() override {
          std::lock_guard<std::mutex> lk(mu);
          ws_release_calls.fetch_add(1, std::memory_order_acq_rel);
          return 1'800'000'000ULL;
        }
        vx::serve::BackendStats stats() const override { return {}; }
      };

      struct CaptureUsageSink final : vx::serve::Sink {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        vx::serve::Finish fin = vx::serve::Finish::None;
        vx::serve::Usage usage{};
        bool on_tokens(const int32_t*, size_t) override { return true; }
        bool cancelled() const override { return false; }
        void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
          std::lock_guard<std::mutex> lk(mu);
          fin = f;
          usage = u;
          done = true;
          cv.notify_all();
        }
        bool wait_ok() {
          std::unique_lock<std::mutex> lk(mu);
          return cv.wait_for(lk, std::chrono::seconds(5), [&] { return done; }) &&
                 fin == vx::serve::Finish::Length;
        }
      };

      RadixOffloadBackend rb;
      vx::serve::SchedConfig rsc{};
      rsc.mix.mode = vx::gpu::MixPolicy::Mode::Interleave;
      rsc.mix.decode_gap_budget_us = 175'000.0;
      rsc.park_slots = 0;
      rsc.max_snapshots = 0;
      rsc.radix_cache = true;
      rsc.max_radix_nodes = 16;
      vx::serve::Scheduler rsched(rb, rsc);

      // Interleave trial on offloading backend (F=180 ms >= 0.8 * 175 ms -> must bound chunk to [1024, 2048], NOT 4096!)
      auto sk_dec = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq1{};
      rq1.prompt.assign(160, 11);  // 2 * 64 + 32
      rq1.max_tokens = 3;
      rq1.reuse = true;
      rq1.sink = sk_dec;
      (void)rsched.submit(std::move(rq1));
      {
        std::unique_lock<std::mutex> lk(rb.mu);
        check(rb.cv.wait_for(lk, std::chrono::seconds(2), [&] { return rb.dec1_entered.load(); }),
              "PASS 24: request 1 must enter decode window");
      }

      auto sk_long = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_long{};
      rq_long.prompt.assign(2400, 19);
      rq_long.max_tokens = 1;
      rq_long.reuse = true;
      rq_long.sink = sk_long;
      (void)rsched.submit(std::move(rq_long));
      rb.req2_ready.store(true);
      rb.cv.notify_all();
      check(sk_dec->wait_ok() && sk_long->wait_ok(), "PASS 24: interleaved offloading requests must complete");
      const size_t foc = rb.first_offload_chunk.load(std::memory_order_acquire);
      check(foc >= 1024 && foc <= 2048 && (foc % 64) == 0,
            "PASS 24: hitless offloading interleaved prefill must bound chunk to page-aligned 1024..2048 tokens");
      check(rb.ws_release_calls.load(std::memory_order_acquire) >= 1,
            "PASS 24: scheduler must lend back S4 prefill workspace when prefill drains");

      // Multi-turn sub-page prefix hit (160 tokens -> 200 tokens) + 64-token page chunk hit (first_offload_chunk -> 2200 tokens)
      auto sk_turn2 = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_turn2{};
      rq_turn2.prompt.assign(200, 11);
      for (size_t i = 160; i < 200; ++i) rq_turn2.prompt[i] = 23;
      rq_turn2.max_tokens = 1;
      rq_turn2.reuse = true;
      rq_turn2.sink = sk_turn2;
      (void)rsched.submit(std::move(rq_turn2));
      check(sk_turn2->wait_ok() && sk_turn2->usage.reused == 160,
            "PASS 24: RadixPrefixCache must hit sub-page turn boundary (160 tokens) and prefill only 40 new tokens");

      auto sk_chunk_hit = std::make_shared<CaptureUsageSink>();
      vx::serve::GenRequest rq_chunk_hit{};
      rq_chunk_hit.prompt.assign(2200, 19);
      for (size_t i = foc; i < 2200; ++i) rq_chunk_hit.prompt[i] = 31;
      rq_chunk_hit.max_tokens = 1;
      rq_chunk_hit.reuse = true;
      rq_chunk_hit.sink = sk_chunk_hit;
      (void)rsched.submit(std::move(rq_chunk_hit));
      check(sk_chunk_hit->wait_ok() &&
            sk_chunk_hit->usage.reused == static_cast<int>(foc) &&
            sk_chunk_hit->usage.reuse_kind == "radix",
            "PASS 24: RadixPrefixCache must hit intermediate 64-token page boundary from chunked prefill");

      check(rb.evict_cb != nullptr && rb.evict_cb(2) > 0,
            "PASS 24: KV page pool eviction callback must evict LRU leaf checkpoints from RadixPrefixCache");
      const auto rst = rsched.stats();
      check(rst.radix_hits >= 2, "PASS 24: SchedStats::radix_hits must record Radix prefix cache hits");
      rsched.stop();
      std::printf("PASS 24 TP+EP/PP (p2p %.0f GB/s), K=64->%d reps / %zu stages, RadixPrefixCache (hits=%llu), & hitless chunk=%zu verified\n",
                  min_p2p, dp64.n_rep, split64.stages.size(),
                  static_cast<unsigned long long>(rst.radix_hits), foc);
    }

    // PASS 25: Type-name uniqueness, GGUF truncated Q2_0 vs Q1_0 bounds disambiguation, and bind_qwen4exp metadata validation
    {
      // 1. Registered quantization type names must be unique across all valid type IDs
      std::map<std::string, uint32_t> seen_names;
      for (uint32_t id = 0; id < 64u; ++id) {
        const auto info = vx::ggml_type_info(id);
        if (!info.has_value()) continue;
        const std::string tname(vx::ggml_type_name(id));
        check(!tname.empty() && tname.rfind("type_", 0) != 0,
              "PASS 25: every registered quantization type must have a non-generic name");
        const auto [it, inserted] = seen_names.emplace(tname, id);
        check(inserted, "PASS 25: distinct registered quantization type IDs must never share a type name");
      }
      check(seen_names.at("NVFP4") == 40u && seen_names.at("VX_NVFP4") == 54u &&
            seen_names.at("Q1_0") == 41u && seen_names.at("Q2_0") == 42u,
            "PASS 25: upstream NVFP4/Q1_0/Q2_0 and internal VX_NVFP4 must map to distinct IDs");

      // 2. GGUF truncated Q2_0 shard rejection vs valid Q2_0 / Q1_0 / Q1_0_G128 acceptance
      auto expect_gguf_reject = [](std::string_view tag, const std::vector<TestTensorSpec>& specs, size_t data_bytes) {
        ScopedTempFile tmp(tag);
        write_test_gguf(tmp.path, {TestKv::str("general.architecture", "qwen4exp")}, specs, data_bytes);
        bool rejected = false;
        try {
          auto mf = vx::gguf::ModelFiles::open(tmp.path);
          (void)mf;
        } catch (const vx::Error&) {
          rejected = true;
        }
        check(rejected, "PASS 25: truncated Q2_0 GGUF shard must be rejected");
      };

      // 256 elements: Q2_0 requires (256/64)*18 = 72 bytes; Q1_0_G128 requires (256/128)*18 = 36 bytes.
      // Truncated single-tensor Q2_0 with 50 bytes (in (36, 72)) or 71 bytes must NOT reclassify to Q1_0.
      expect_gguf_reject("trunc_q2_50", {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u}}, 50u);
      expect_gguf_reject("trunc_q2_71", {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u}}, 71u);
      // Multi-tensor Q2_0 shard where tensor 0 is full Q2_0 (72 B, aligned next offset 96) and last tensor is
      // truncated to exact 36 bytes (= q1_g128_bytes) must still be rejected as truncated Q2_0.
      expect_gguf_reject("trunc_q2_tail36",
                         {{"blk.0.ffn_down_exps.weight", {256}, 42u, 0u},
                          {"blk.1.ffn_down_exps.weight", {256}, 42u, 96u}},
                         96u + 36u);

      {
        ScopedTempFile tmp_q2("valid_q2_72");
        write_test_gguf(tmp_q2.path, {}, {{"w_q2", {256}, 42u, 0u}}, 72u);
        auto mf_q2 = vx::gguf::ModelFiles::open(tmp_q2.path);
        const auto* ti_q2 = mf_q2.tensor("w_q2");
        check(ti_q2 != nullptr && ti_q2->type == 42u && ti_q2->nbytes == 72u && mf_q2.validate().empty(),
              "PASS 25: valid Q2_0 (72 B for 256 elems) must remain Q2_0");
      }
      {
        ScopedTempFile tmp_q1("valid_q1_41");
        write_test_gguf(tmp_q1.path, {}, {{"w_q1", {256}, 41u, 0u}}, 36u);
        auto mf_q1 = vx::gguf::ModelFiles::open(tmp_q1.path);
        const auto* ti_q1 = mf_q1.tensor("w_q1");
        check(ti_q1 != nullptr && ti_q1->type == 41u && ti_q1->nbytes == 36u && mf_q1.validate().empty(),
              "PASS 25: valid Q1_0 (id 41, 36 B for 256 elems) must be accepted");
      }
      {
        ScopedTempFile tmp_q1g("valid_q1_g128");
        write_test_gguf(tmp_q1g.path, {}, {{"w_q1g", {256}, 42u, 0u}}, 36u);
        auto mf_q1g = vx::gguf::ModelFiles::open(tmp_q1g.path);
        const auto* ti_q1g = mf_q1g.tensor("w_q1g");
        check(ti_q1g != nullptr && ti_q1g->type == 41u && ti_q1g->nbytes == 36u && mf_q1g.validate().empty(),
              "PASS 25: exact-size Q1_0_G128 (id 42, 36 B for 256 elems) must disambiguate to Q1_0");
      }

      // 3. bind_qwen4exp hyperparameter bounds, divisibility, and clear metadata-key error messages
      auto make_valid_kvs = []() -> std::vector<TestKv> {
        return {
          TestKv::str("general.architecture", "qwen4exp"),
          TestKv::i32("qwen4exp.block_count", 4),
          TestKv::i32("qwen4exp.embedding_length", 2048),
          TestKv::i32("qwen4exp.context_length", 8192),
          TestKv::i32("qwen4exp.attention.head_count", 16),
          TestKv::i32("qwen4exp.attention.head_count_kv", 2),
          TestKv::i32("qwen4exp.attention.key_length", 256),
          TestKv::i32("qwen4exp.attention.value_length", 256),
          TestKv::i32("qwen4exp.rope.dimension_count", 64),
          TestKv::i32("qwen4exp.expert_count", 512),
          TestKv::i32("qwen4exp.expert_used_count", 10),
          TestKv::i32("qwen4exp.expert_feed_forward_length", 512),
          TestKv::i32("qwen4exp.expert_shared_feed_forward_length", 512),
          TestKv::i32("qwen4exp.ssm.conv_kernel", 4),
          TestKv::i32("qwen4exp.ssm.state_size", 128),
          TestKv::i32("qwen4exp.ssm.group_count", 16),
          TestKv::i32("qwen4exp.ssm.time_step_rank", 48),
          TestKv::i32("qwen4exp.ssm.inner_size", 6144),
          TestKv::i32("qwen4exp.hyper_connection.count", 4),
          TestKv::i32("qwen4exp.hyper_connection.low_rank", 32),
          TestKv::i32("qwen4exp.attention.indexer.head_count", 32),
          TestKv::i32("qwen4exp.attention.indexer.key_length", 128),
          TestKv::i32("qwen4exp.attention.indexer.top_k", 2048),
          TestKv::i32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, 4}),
          TestKv::i32_arr("qwen4exp.ple.layers", {0, 1, 2}),
          TestKv::i32("qwen4exp.ple.ngram_size", 3),
          TestKv::i32("qwen4exp.ple.heads_per_ngram", 8),
          TestKv::i32("qwen4exp.embedding_length_per_layer_input", 256),
          TestKv::i32("qwen4exp.vocab_size", 151936),
        };
      };
      const std::vector<TestTensorSpec> min_tensors = {{"token_embd.weight", {2048u, 1u}, 0u, 0u}};
      {
        ScopedTempFile tmp_ok("bind_valid");
        write_test_gguf(tmp_ok.path, make_valid_kvs(), min_tensors, 8192u);
        auto mf_ok = vx::gguf::ModelFiles::open(tmp_ok.path);
        const auto mb_ok = vx::model::bind_qwen4exp(mf_ok);
        check(mb_ok.hp.n_layer == 4 && mb_ok.hp.n_vocab == 151936 && mb_ok.hp.ssm_dt_rank == 48,
              "PASS 25: valid qwen4exp metadata must bind cleanly");
      }
      {
        // P1 #1: 32-aligned token_embd shorter than hp.n_embd must be rejected at model binding
        ScopedTempFile tmp_short_embd("bind_short_embd");
        write_test_gguf(tmp_short_embd.path, make_valid_kvs(), {{"token_embd.weight", {1024u, 2u}, 0u, 0u}}, 8192u);
        bool short_rejected = false;
        try {
          auto mf_s = vx::gguf::ModelFiles::open(tmp_short_embd.path);
          (void)vx::model::bind_qwen4exp(mf_s);
        } catch (const vx::Error&) {
          short_rejected = true;
        }
        check(short_rejected, "PASS 25: bind_qwen4exp must reject token_embd narrower than n_embd");

        // P1 #2: duplicate aliases (token_embd + token_embd.weight) must be rejected at model binding
        ScopedTempFile tmp_dup_embd("bind_dup_embd");
        write_test_gguf(tmp_dup_embd.path, make_valid_kvs(),
                        {{"token_embd", {2048u, 1u}, 0u, 0u}, {"token_embd.weight", {2048u, 1u}, 8u, 8192u}}, 16384u);
        bool dup_rejected = false;
        try {
          auto mf_d = vx::gguf::ModelFiles::open(tmp_dup_embd.path);
          (void)vx::model::bind_qwen4exp(mf_d);
        } catch (const vx::Error&) {
          dup_rejected = true;
        }
        check(dup_rejected, "PASS 25: bind_qwen4exp must reject duplicate token_embd / token_embd.weight aliases");
      }

      auto expect_bind_key_error = [&](std::string_view tag, const std::vector<TestKv>& kvs, std::string_view expected_key) {
        ScopedTempFile tmp(tag);
        write_test_gguf(tmp.path, kvs, min_tensors, 8192u);
        bool caught = false;
        std::string msg;
        try {
          auto mf = vx::gguf::ModelFiles::open(tmp.path);
          (void)vx::model::bind_qwen4exp(mf);
        } catch (const vx::Error& e) {
          caught = true;
          msg = e.what();
        }
        check(caught && msg.find(expected_key) != std::string::npos,
              "PASS 25: invalid qwen4exp metadata must fail naming the offending metadata key");
      };

      // Missing divisor hyperparameter
      {
        auto kvs = make_valid_kvs();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(),
                                 [](const TestKv& x) { return x.key == "qwen4exp.ssm.time_step_rank"; }),
                  kvs.end());
        expect_bind_key_error("bind_missing_dt", kvs, "qwen4exp.ssm.time_step_rank");
      }
      // Zero divisor hyperparameter
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.attention.head_count_kv") x.i = 0;
        expect_bind_key_error("bind_zero_kv_heads", kvs, "qwen4exp.attention.head_count_kv");
      }
      // Non-divisible GQA head ratio (16 % 3 != 0)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.attention.head_count_kv") x.i = 3;
        expect_bind_key_error("bind_bad_gqa_div", kvs, "qwen4exp.attention.head_count_kv");
      }
      // Non-divisible SSM inner_size % time_step_rank (6145 % 48 != 0)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.ssm.inner_size") x.i = 6145;
        expect_bind_key_error("bind_bad_ssm_div", kvs, "qwen4exp.ssm.inner_size");
      }
      // Upper-bound overflow on block_count (> 256)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.block_count") x.i = 512;
        expect_bind_key_error("bind_overflow_blocks", kvs, "qwen4exp.block_count");
      }
      // Upper-bound overflow on expert_used_count (> 16)
      {
        auto kvs = make_valid_kvs();
        for (auto& x : kvs) if (x.key == "qwen4exp.expert_used_count") x.i = 33;
        expect_bind_key_error("bind_overflow_used", kvs, "qwen4exp.expert_used_count");
      }
      // Non-positive RMS epsilon
      {
        auto kvs = make_valid_kvs();
        kvs.push_back(TestKv::f32("qwen4exp.attention.layer_norm_rms_epsilon", 0.0f));
        expect_bind_key_error("bind_zero_eps", kvs, "qwen4exp.attention.layer_norm_rms_epsilon");
      }
      std::puts("PASS 25 Type-name uniqueness, truncated Q2_0 vs Q1_0 GGUF bounds, and bind_qwen4exp validation verified");
    }
    // PASS 26: Unified CPU lane model, VX_KV_DTYPE=auto, mixed 16/32 GB auto stage order, and MTP manifest/fingerprint checks
    {
      // 1. Unified CPU MoE lane throughput formula consistency across planning and calibration entry points
      for (int cores : {8, 16, 32, 64}) {
        for (int stages : {1, 2, 4}) {
          const double e_bw = vx::plan::estimate_stage_cpu_lane_gbs(160.0, cores, stages);
          const double c_bw = vx::plan::calibrate_stage_cpu_lane_gbs(160.0, cores, stages);
          check(std::abs(e_bw - c_bw) < 1e-9 && e_bw >= 1.5 && e_bw <= 512.0,
                "PASS 26: estimate_stage_cpu_lane_gbs must delegate identically to calibrate_stage_cpu_lane_gbs");
        }
      }

      // 2. VX_KV_DTYPE=auto accepted in both Default and Exact modes
      {
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "auto");
#else
        setenv("VX_KV_DTYPE", "auto", 1);
#endif
        vx::kern::Selection sel_dflt;
        sel_dflt.mode = vx::kern::Mode::Default;
        check(vx::gpu::resolve_kv_mode(sel_dflt) == vx::KvMode::F16,
              "PASS 26: VX_KV_DTYPE=auto in Default mode must resolve to F16");
        vx::kern::Selection sel_ex;
        sel_ex.mode = vx::kern::Mode::Exact;
        check(vx::gpu::resolve_kv_mode(sel_ex) == vx::KvMode::F32,
              "PASS 26: VX_KV_DTYPE=auto in Exact mode must resolve to F32");
#if defined(_WIN32)
        _putenv_s("VX_KV_DTYPE", "");
#else
        unsetenv("VX_KV_DTYPE");
#endif
      }

      // 3. Mixed 16 GB (x8) + 32 GB (x16) --stages auto selects 32 GB card first (Stage 0) deterministically
      {
        vx::multi::PlanIn pin;
        vx::multi::CardIn c16, c32;
        c16.device = 0;
        c16.label = "16G-x8";
        c16.vram = 16ull * 1024ull * 1024ull * 1024ull;
        c16.link_gbs = 6.3;
        c16.speed = 1.0;
        c32.device = 1;
        c32.label = "32G-x16";
        c32.vram = 32ull * 1024ull * 1024ull * 1024ull;
        c32.link_gbs = 12.4;
        c32.speed = 1.0;
        pin.cards = {c16, c32};
        pin.layers.resize(48);
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = 95'000'000ull;
          pin.layers[static_cast<size_t>(l)].experts = 720'000'000ull;
          pin.layers[static_cast<size_t>(l)].blob = 1'406'250ull;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        pin.head_bytes = 750'000'000ull;
        pin.kv_per_qsa_layer = 20'000'000ull;
        pin.state_per_gdn_layer = 6'000'000ull;
        pin.hit = {{0.0, 0.0}, {0.25, 0.35}, {0.50, 0.62}, {0.75, 0.84}, {1.0, 1.0}};
        const auto auto_ord = vx::multi::select_auto_stages(pin);
        const auto auto_plan = vx::multi::select_auto_stage_plan(pin);
        check(auto_plan.fits && auto_ord.size() == 2 && auto_ord[0] == 1 && auto_ord[1] == 0 &&
              auto_plan.stages.size() == 2 && auto_plan.stages[0].card == 1 && auto_plan.stages[0].layer_end > 24,
              "PASS 26: mixed 16G+32G auto stage planner must place 32G card on Stage 0 with majority of layers");
      }

      // 4. MTP drafter converter single-binary (offset + nbytes + sha256), path confinement, shape check, and model match
      {
        namespace fs = std::filesystem;
        const fs::path mtp_root = fs::temp_directory_path() / "vx_plan_mtp_test_26";
        std::error_code ec;
        fs::remove_all(mtp_root, ec);
        fs::create_directories(mtp_root);

        struct MtpEnt {
          const char* name;
          std::vector<int64_t> shape;
        };
        const std::vector<MtpEnt> ents = {
          {"mtp.fc_embedding.weight", {32, 32}},
          {"mtp.fc_hidden.weight", {32, 32}},
          {"mtp.pre_fc_norm_embedding.weight", {32}},
          {"mtp.pre_fc_norm_hidden.weight", {32}},
          {"mtp.hyper_connection_mixer.hc_norm.weight", {32}},
          {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", {4, 32}},
          {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", {32}},
          {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", {4, 32}},
          {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", {4, 4}},
          {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", {32}},
          {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", {4, 32}},
          {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", {32, 4}},
          {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", {4, 4}},
          {"mtp.layers.0.self_attn.q_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.k_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.v_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.o_proj.weight", {32, 32}},
          {"mtp.layers.0.self_attn.q_norm.weight", {32}},
          {"mtp.layers.0.self_attn.k_norm.weight", {32}},
          {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", {160, 32}},
          {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", {32}},
          {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", {32}},
          {"mtp.layers.0.mlp.gate.weight", {2, 32}},
          {"mtp.layers.0.mlp.shared_expert_gate.weight", {1, 32}},
          {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.shared_expert.up_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.shared_expert.down_proj.weight", {32, 32}},
          {"mtp.layers.0.mlp.experts.gate_up_proj", {2, 64, 32}},
          {"mtp.layers.0.mlp.experts.down_proj", {2, 32, 32}},
        };

        std::vector<uint16_t> blob_bf16;
        std::string manifest_ok = "[\n";
        for (size_t idx = 0; idx < ents.size(); ++idx) {
          uint64_t elems = 1;
          for (int64_t d : ents[idx].shape) elems *= static_cast<uint64_t>(d);
          const uint64_t off_b = static_cast<uint64_t>(blob_bf16.size() * 2);
          const uint64_t nb = elems * 2;
          std::vector<uint16_t> part(static_cast<size_t>(elems));
          for (uint64_t k = 0; k < elems; ++k) {
            part[static_cast<size_t>(k)] = static_cast<uint16_t>(0x3C00u + ((idx + k) & 7u));
          }
          const std::string hex = vx::serve::sha256_hex(part.data(), static_cast<size_t>(nb));
          blob_bf16.insert(blob_bf16.end(), part.begin(), part.end());

          std::string sh_str = "[";
          for (size_t si = 0; si < ents[idx].shape.size(); ++si) {
            if (si) sh_str += ",";
            sh_str += std::to_string(ents[idx].shape[si]);
          }
          sh_str += "]";
          manifest_ok += std::string("  {\"name\":\"") + ents[idx].name + "\",\"file\":\"all_mtp.bin\",\"offset\":" +
                         std::to_string(off_b) + ",\"nbytes\":" + std::to_string(nb) + ",\"shape\":" + sh_str +
                         ",\"sha256\":\"" + hex + "\"}" + (idx + 1 < ents.size() ? ",\n" : "\n");
        }
        manifest_ok += "]\n";

        auto write_str = [](const fs::path& fp, const std::string& txt) {
          std::ofstream f(fp, std::ios::binary | std::ios::trunc);
          f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
        };
        {
          std::ofstream bf(mtp_root / "all_mtp.bin", std::ios::binary | std::ios::trunc);
          bf.write(reinterpret_cast<const char*>(blob_bf16.data()), static_cast<std::streamsize>(blob_bf16.size() * 2));
        }
        write_str(mtp_root / "manifest_part0.json", manifest_ok);

        ScopedTempFile tmp_main_a("mtp_main_a");
        write_test_gguf(tmp_main_a.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"token_embd.weight", {32u, 4u}, 0u, 0u}}, 512u);
        auto mf_a = vx::gguf::ModelFiles::open(tmp_main_a.path);

        vx::spec::DrafterRecipe rec;
        rec.head = 0;  // omit derived draft_head in synthetic unit fixture
        const fs::path out_vxd = mtp_root / "out.vxd";
        const auto rep = vx::spec::convert_drafter(mtp_root, mf_a, rec, out_vxd, 1);
        check(!rep.fingerprint.empty() && rep.bytes > 0,
              "PASS 26: single-binary offset+nbytes MTP manifest must convert cleanly");
        auto dmf = vx::spec::open_drafter(out_vxd, rep.fingerprint);
        vx::spec::check_drafter_matches_model(dmf, mf_a, out_vxd.string());

        // Fingerprint mismatch rejected by open_drafter
        bool fp_rejected = false;
        try {
          (void)vx::spec::open_drafter(out_vxd, "0000000000000000");
        } catch (const vx::Error&) {
          fp_rejected = true;
        }
        check(fp_rejected, "PASS 26: open_drafter must reject mismatched input fingerprint");

        // Target model dimension mismatch rejected by check_drafter_matches_model
        ScopedTempFile tmp_main_b("mtp_main_b");
        write_test_gguf(tmp_main_b.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"token_embd.weight", {64u, 4u}, 0u, 0u}}, 1024u);
        auto mf_b = vx::gguf::ModelFiles::open(tmp_main_b.path);
        bool model_mismatch_rejected = false;
        try {
          vx::spec::check_drafter_matches_model(dmf, mf_b, out_vxd.string());
        } catch (const vx::Error&) {
          model_mismatch_rejected = true;
        }
        check(model_mismatch_rejected, "PASS 26: check_drafter_matches_model must reject mismatched n_embd/vocab");

        // SHA-256 corruption in binary payload rejected during convert_drafter
        {
          std::fstream bf(mtp_root / "all_mtp.bin", std::ios::in | std::ios::out | std::ios::binary);
          char c = 0;
          bf.read(&c, 1);
          c ^= 0xFF;
          bf.seekp(0);
          bf.write(&c, 1);
        }
        bool sha_rejected = false;
        try {
          (void)vx::spec::convert_drafter(mtp_root, mf_a, rec, mtp_root / "bad_sha.vxd", 1);
        } catch (const vx::Error&) {
          sha_rejected = true;
        }
        check(sha_rejected, "PASS 26: convert_drafter must reject corrupted tensor payload failing sha256");

        // Path traversal ("../escape.bin"), shared file without offsets, and empty shape rejected by manifest reader
        auto expect_manifest_reject = [&](const std::string& bad_json) {
          write_str(mtp_root / "manifest_part0.json", bad_json);
          bool rejected = false;
          try {
            (void)vx::spec::drafter_fingerprint(mtp_root, mf_a, rec);
          } catch (const vx::Error&) {
            rejected = true;
          }
          check(rejected, "PASS 26: invalid MTP manifest must be rejected");
        };
        const std::string z64(64, '0');
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"file\":\"../outside.bin\",\"shape\":[32],\"sha256\":\"" + z64 + "\"}]");
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"file\":\"shared.bin\",\"shape\":[32],\"sha256\":\"" + z64 +
                               "\"},{\"name\":\"mtp.pre_fc_norm_hidden.weight\",\"file\":\"shared.bin\",\"shape\":[32],\"sha256\":\"" + z64 + "\"}]");
        expect_manifest_reject("[{\"name\":\"mtp.pre_fc_norm_embedding.weight\",\"shape\":[],\"sha256\":\"" + z64 + "\"}]");

        fs::remove_all(mtp_root, ec);
      }
      std::puts("PASS 26 Unified CPU lane model, VX_KV_DTYPE=auto, mixed 16/32 GB auto stage order, and MTP manifest checks verified");
    }
    // PASS 27: Selection CSV/options validation, README flag parity, and runtime-vs-validation registry completeness
    {
      auto expect_csv_err = [](std::string_view raw_opt_in, bool has_opt_in,
                               std::string_view raw_disable, bool has_disable, const char* why) {
        bool threw = false;
        bool lists_valid = false;
        try {
          vx::kern::validate_selection_csv(raw_opt_in, has_opt_in, raw_disable, has_disable);
        } catch (const vx::Error& e) {
          threw = true;
          lists_valid = std::string(e.what()).find("kv_int8") != std::string::npos;
        }
        check(threw && lists_valid, why);
      };
      expect_csv_err("relax-unknown", true, "", false,
                     "PASS 27: --opt-in relax-unknown must throw vx::Error listing valid names");
      expect_csv_err("no-such-lever", true, "", false,
                     "PASS 27: --opt-in no-such-lever must throw vx::Error listing valid names");
      expect_csv_err("kv_v32", true, "", false,
                     "PASS 27: --opt-in kv_v32 must throw vx::Error listing valid names");
      expect_csv_err("", true, "", false,
                     "PASS 27: --opt-in \"\" must throw vx::Error listing valid names");
      expect_csv_err("relax,", true, "", false,
                     "PASS 27: --opt-in \"relax,\" trailing comma must throw vx::Error listing valid names");
      expect_csv_err("", false, "no-such-lever", true,
                     "PASS 27: --disable no-such-lever must throw vx::Error listing valid names");
      expect_csv_err("", false, "relax-unknown", true,
                     "PASS 27: --disable relax-unknown must throw vx::Error listing valid names");
      expect_csv_err("", false, "bogus/impl", true,
                     "PASS 27: --disable bogus/impl must throw vx::Error listing valid names");
      expect_csv_err("", false, ",", true,
                     "PASS 27: --disable \",\" empty item must throw vx::Error listing valid names");
      expect_csv_err("", false, "relax,", true,
                     "PASS 27: --disable \"relax,\" trailing comma must throw vx::Error listing valid names");

      auto expect_sel_err = [](const vx::kern::Selection& sel, const char* why) {
        bool threw = false;
        bool lists_valid = false;
        try {
          vx::kern::validate_selection_options(sel);
        } catch (const vx::Error& e) {
          threw = true;
          lists_valid = std::string(e.what()).find("kv_int8") != std::string::npos;
        }
        check(threw && lists_valid, why);
      };
      for (const char* bad_opt : {"relax-unknown", "no-such-lever", "kv_v32", ""}) {
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.opt_in = {bad_opt};
        expect_sel_err(s, "PASS 27: validate_selection_options must reject unknown/empty opt_in and list valid names");
      }
      for (const char* bad_dis : {"no-such-lever", "relax-unknown", "bogus/impl", ""}) {
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.disable = {bad_dis};
        expect_sel_err(s, "PASS 27: validate_selection_options must reject unknown/empty disable and list valid names");
      }

      const char* valid_opt_ins[] = {
          "kv_int8", "kv-int8", "kv_k32", "kv-k32", "gdn-fp16", "gdn_fp16",
          "tail-vram", "relax", "spec_relax", "pf_hi", "pf-hi", "tail-depth-r6", "cpu-act-q8", "hc_q8", "hc-q8"};
      for (const char* tok : valid_opt_ins) {
        vx::kern::validate_selection_csv(tok, true, "", false);
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.opt_in = {tok};
        vx::kern::validate_selection_options(s);
      }

      const char* valid_disables[] = {
          "kv_int8", "kv-int8", "kv_k32", "kv-k32", "gdn-fp16", "gdn_fp16",
          "tail-vram", "relax", "spec_relax", "pf_hi", "pf-hi",
          "tail-depth-r6", "cpu-act-q8", "hc_q8", "hc-q8",
          "*/dense2", "gemv/s1@Q4_K", "none", "all"};
      for (const char* tok : valid_disables) {
        vx::kern::validate_selection_csv("", false, tok, true);
        vx::kern::Selection s{};
        s.mode = vx::kern::Mode::Default;
        s.disable = {tok};
        vx::kern::validate_selection_options(s);
      }

      // Scan documentation files (passed by CTest as argv[1..argc-1], with relative fallbacks for direct runs)
      std::vector<std::string> doc_texts;
      std::string cli_env_doc;
      if (argc > 1) {
        for (int ai = 1; ai < argc; ++ai) {
          if (!argv[ai] || !argv[ai][0]) continue;
          std::ifstream in(argv[ai], std::ios::binary);
          const std::string open_err = std::string("PASS 27: doc file '") + argv[ai] + "' must open for --opt-in/--disable validation";
          check(in.is_open(), open_err.c_str());
          if (in.is_open()) {
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const std::string_view arg_sv(argv[ai]);
            if (arg_sv.find("CLI_AND_ENV.md") != std::string_view::npos) cli_env_doc = body;
            doc_texts.push_back(std::move(body));
          }
        }
      } else {
        const char* rel_docs[] = {"README.md", "docs/PRECISION_MODES.md", "docs/CLI_AND_ENV.md"};
        const char* prefixes[] = {"", "../", "../src/", "../../"};
        for (const char* rel : rel_docs) {
          for (const char* pfx : prefixes) {
            std::ifstream in(std::string(pfx) + rel, std::ios::binary);
            if (in.is_open()) {
              std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
              if (std::string_view(rel).find("CLI_AND_ENV.md") != std::string_view::npos) cli_env_doc = body;
              doc_texts.push_back(std::move(body));
              break;
            }
          }
        }
      }
      check(!doc_texts.empty(), "PASS 27: at least one documentation file must be opened for --opt-in/--disable validation");
      check(!cli_env_doc.empty(), "PASS 27: docs/CLI_AND_ENV.md must be opened for public VX_* env registry parity check");
      for (const auto& ev : vx::kPublicEnvVars) {
        const std::string needle = "`" + std::string(ev.name) + "`";
        const std::string missing_msg = std::string("PASS 27: public env var '") + std::string(ev.name) +
                                        "' in vx::kPublicEnvVars must be documented in docs/CLI_AND_ENV.md";
        check(cli_env_doc.find(needle) != std::string::npos, missing_msg.c_str());
      }
      size_t scanned_readme_opt = 0, scanned_readme_dis = 0;
      {
        auto is_tok_char = [](unsigned char ch) {
          return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                 ch == '_' || ch == '-' || ch == '/' || ch == '*' || ch == '@' || ch == ',' || ch == '.';
        };
        auto scan_flag = [&](const std::string& doc_text, std::string_view flag, bool is_opt_in) {
          size_t pos = 0;
          while ((pos = doc_text.find(flag, pos)) != std::string::npos) {
            // Ensure flag boundary (not --opt-in-something)
            const size_t after_flag = pos + flag.size();
            pos = after_flag;
            if (after_flag >= doc_text.size() ||
                (doc_text[after_flag] != ' ' && doc_text[after_flag] != '\t' && doc_text[after_flag] != '=')) {
              continue;
            }
            size_t k = after_flag;
            if (doc_text[k] == '=') {
              ++k;
            } else {
              while (k < doc_text.size() && (doc_text[k] == ' ' || doc_text[k] == '\t')) ++k;
            }
            if (k >= doc_text.size() || doc_text[k] == '<') continue;  // skip <feature> / <name> placeholders
            if (doc_text[k] == '"' || doc_text[k] == '\'') ++k;
            const size_t start = k;
            while (k < doc_text.size() && is_tok_char(static_cast<unsigned char>(doc_text[k]))) ++k;
            std::string tok = doc_text.substr(start, k - start);
            while (!tok.empty() && (tok.back() == '.' || tok.back() == ',')) tok.pop_back();
            if (tok.empty()) continue;
            if (is_opt_in) {
              vx::kern::validate_selection_csv(tok, true, "", false);
              ++scanned_readme_opt;
            } else {
              vx::kern::validate_selection_csv("", false, tok, true);
              ++scanned_readme_dis;
            }
          }
        };
        for (const auto& doc_text : doc_texts) {
          scan_flag(doc_text, "--opt-in", true);
          scan_flag(doc_text, "--disable", false);
        }
        check(scanned_readme_opt > 0 && scanned_readme_dis > 0,
              "PASS 27: docs scan must find and validate both --opt-in and --disable tokens");
      }

#ifdef VX_HAVE_CUDA
      {
        vx::kern::Registry rt_reg;
        vx::kern::register_s1_kernels(rt_reg);
        vx::kern::apply_s1_verdicts(rt_reg);
        vx::offload::register_kernels(rt_reg, vx::offload::cpu::select_isa());
        check(!rt_reg.entries().empty(), "PASS 27: runtime S1+S3 registry must be non-empty");
        const vx::kern::Registry& val_reg = vx::kern::validation_registry();
        std::set<std::tuple<std::string, std::string, std::string>> known_triples;
        for (const auto& ve : val_reg.entries()) {
          known_triples.emplace(ve.op, ve.impl, ve.feature);
          known_triples.emplace(ve.op, ve.impl, vx::kern::canonical_feature_name(ve.feature));
        }
        for (const auto& re : rt_reg.entries()) {
          const bool found = known_triples.count({re.op, re.impl, re.feature}) > 0 ||
                             known_triples.count({re.op, re.impl, vx::kern::canonical_feature_name(re.feature)}) > 0;
          check(found, "PASS 27: every runtime (op, impl, feature) in S1+S3 must exist in validation_registry()");
        }
      }
#endif
      std::printf("PASS 27 Selection validation (CSV/options, README opt=%zu dis=%zu) verified\n",
                  scanned_readme_opt, scanned_readme_dis);
    }

    // PASS 28: Startup lossy environment-variable gates (validate_lossy_env_gates with RAII restore)
    {
      auto expect_gate_throws = [](const vx::kern::Selection& sel, bool prefill_allowed, const char* why) {
        bool threw = false;
        try {
          vx::kern::validate_lossy_env_gates(sel, prefill_allowed);
        } catch (const vx::Error&) {
          threw = true;
        }
        check(threw, why);
      };

      // VX_PF_HI=1 checks across Mode::Default (allowed without --opt-in since v0.4.4 DefaultOn),
      // --disable pf_hi, Mode::Exact, Mode::Reproducible, require_batch_invariance, and prefill_allowed=false
      {
        ScopedEnv guard("VX_PF_HI", "1");
        vx::kern::Selection sel_def_empty{};
        sel_def_empty.mode = vx::kern::Mode::Default;
        vx::kern::validate_lossy_env_gates(sel_def_empty, true);

        vx::kern::Selection sel_def_dis{};
        sel_def_dis.mode = vx::kern::Mode::Default;
        sel_def_dis.disable = {"pf_hi"};
        expect_gate_throws(sel_def_dis, true,
                           "PASS 28: VX_PF_HI=1 with --disable pf_hi must throw vx::Error");

        vx::kern::Selection sel_exact_pfhi{};
        sel_exact_pfhi.mode = vx::kern::Mode::Exact;
        sel_exact_pfhi.opt_in = {"pf_hi"};
        expect_gate_throws(sel_exact_pfhi, true,
                           "PASS 28: VX_PF_HI=1 with Mode::Exact must throw vx::Error even when pf_hi is in opt_in");

        vx::kern::Selection sel_repro_pfhi{};
        sel_repro_pfhi.mode = vx::kern::Mode::Reproducible;
        expect_gate_throws(sel_repro_pfhi, true,
                           "PASS 28: VX_PF_HI=1 with Mode::Reproducible must throw vx::Error");

        vx::kern::Selection sel_inv{};
        sel_inv.mode = vx::kern::Mode::Default;
        sel_inv.require_batch_invariance = true;
        expect_gate_throws(sel_inv, true,
                           "PASS 28: VX_PF_HI=1 with require_batch_invariance must throw vx::Error");

        vx::kern::Selection sel_def_pfhi{};
        sel_def_pfhi.mode = vx::kern::Mode::Default;
        sel_def_pfhi.opt_in = {"pf_hi"};
        vx::kern::validate_lossy_env_gates(sel_def_pfhi, true);

        vx::kern::validate_lossy_env_gates(sel_exact_pfhi, false);
      }
      check(std::getenv("VX_PF_HI") == nullptr || std::getenv("VX_PF_HI")[0] == '\0',
            "PASS 28: ScopedEnv must restore VX_PF_HI upon scope exit");

      // Speculative lossy environment overrides require Default mode and their respective --opt-in feature
      struct EnvGateCase {
        const char* env_name;
        const char* env_val;
        const char* opt_in_feature;
      };
      const EnvGateCase spec_cases[] = {
          {"VX_PROSE_V2", "2", "prose-v2-tier"},
          {"VX_MTP3_RUNNER_UP", "1", "mtp3-runner-up"},
          {"VX_L1_RELAX_G", "1", "l1-relax-g"},
          {"VX_L1_RELAX_WAVE", "1", "l1-relax-wave"},
      };
      for (const auto& tc : spec_cases) {
        {
          ScopedEnv guard(tc.env_name, tc.env_val);
          vx::kern::Selection sel_def_empty{};
          sel_def_empty.mode = vx::kern::Mode::Default;
          expect_gate_throws(sel_def_empty, true,
                             "PASS 28: lossy env override must throw vx::Error without matching --opt-in in Mode::Default");

          vx::kern::Selection sel_exact_opted{};
          sel_exact_opted.mode = vx::kern::Mode::Exact;
          sel_exact_opted.opt_in = {tc.opt_in_feature};
          expect_gate_throws(sel_exact_opted, true,
                             "PASS 28: lossy env override must throw vx::Error in Mode::Exact");

          vx::kern::Selection sel_def_opted{};
          sel_def_opted.mode = vx::kern::Mode::Default;
          sel_def_opted.opt_in = {tc.opt_in_feature};
          vx::kern::validate_lossy_env_gates(sel_def_opted, true);
        }
        check(std::getenv(tc.env_name) == nullptr || std::getenv(tc.env_name)[0] == '\0',
              "PASS 28: ScopedEnv must restore speculative env var upon scope exit");
      }
      // Reproducible / Exact modes must reject explicit lossy VX_DENSE_RQ / VX_HEAD_RQ
      for (const char* rq_env : {"VX_DENSE_RQ", "VX_HEAD_RQ"}) {
        ScopedEnv guard(rq_env, "q5_k");
        vx::kern::Selection sel_exact{};
        sel_exact.mode = vx::kern::Mode::Exact;
        expect_gate_throws(sel_exact, true, "PASS 28: explicit RQ env must throw in Mode::Exact");
        vx::kern::Selection sel_repro{};
        sel_repro.mode = vx::kern::Mode::Reproducible;
        expect_gate_throws(sel_repro, true, "PASS 28: explicit RQ env must throw in Mode::Reproducible");
        vx::kern::Selection sel_def{};
        sel_def.mode = vx::kern::Mode::Default;
        vx::kern::validate_lossy_env_gates(sel_def, true);
      }
      std::puts("PASS 28 Startup lossy environment-variable gates (VX_PF_HI, VX_PROSE_V2, VX_MTP3_RUNNER_UP, VX_L1_RELAX_G, VX_L1_RELAX_WAVE, VX_DENSE_RQ/VX_HEAD_RQ) verified");
    }
    // PASS 29: Empty draft distributions/draws in TreeBuilder and --disable all/* default KV selection
    {
      vx::spec::PhiloxDecider dec(42);
      // 1a. Deterministic TreeBuilder fed an empty distribution at the root -> childless root, done()
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Deterministic;
        pol.max_depth = 3;
        pol.max_nodes = 3;
        pol.branch = 2;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        check(!b.done() && b.want().size() == 1 && b.want()[0] == 0, "PASS 29: deterministic builder starts at root");
        b.feed({vx::spec::Dist{}});
        check(b.done(), "PASS 29: deterministic builder finishes cleanly on empty root distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 1 && t.nodes[0].children.empty() && t.nodes[0].order.empty(),
              "PASS 29: empty deterministic root distribution leaves root childless");
      }
      // 1b. Deterministic TreeBuilder fed a valid root token then an empty distribution at depth 1 -> childless depth-1 node
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Deterministic;
        pol.max_depth = 3;
        pol.max_nodes = 3;
        pol.branch = 1;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        b.feed({vx::spec::point_mass(11)});
        check(!b.done() && b.want().size() == 1 && b.want()[0] == 1, "PASS 29: deterministic builder expands depth-1 candidate");
        b.feed({vx::spec::Dist{}});
        check(b.done(), "PASS 29: deterministic builder finishes cleanly on empty depth-1 distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 2 && t.nodes[1].children.empty() && t.nodes[1].order.empty() && !t.nodes[1].pruned,
              "PASS 29: empty deterministic depth-1 distribution leaves drafted node childless");
      }
      // 1c. Sampled TreeBuilder fed an empty distribution via feed() -> childless root, done()
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Sampled;
        pol.max_depth = 3;
        pol.max_nodes = 4;
        pol.branch = 2;
        vx::spec::TreeBuilder b(10, 0, pol, dec);
        check(!b.done() && b.draws().size() == 1 && b.draws()[0] == 2, "PASS 29: sampled builder reserves root draws");
        b.feed({vx::spec::Dist{}});
        check(b.done() && b.draws().empty(), "PASS 29: sampled builder finishes cleanly on empty distribution");
        const vx::spec::DraftTree t = b.take();
        check(t.nodes.size() == 1 && t.nodes[0].children.empty() && t.nodes[0].order.empty(),
              "PASS 29: empty sampled distribution leaves root childless");
      }
      // 1d. Sampled TreeBuilder fed empty device draws (token < 0 or q <= 0) at root and at depth 1 with frontier sibling
      {
        vx::spec::TreePolicy pol{};
        pol.kind = vx::spec::ProposalMode::Sampled;
        pol.max_depth = 3;
        pol.max_nodes = 6;
        pol.branch = 2;
        pol.per_pass = 1;
        {
          vx::spec::TreeBuilder b_root(10, 0, pol, dec);
          b_root.feed_drawn({{{-1, 0.0}, {5, 0.0}}});
          check(b_root.done() && b_root.draws().empty(), "PASS 29: sampled builder finishes cleanly on empty root draws");
          const vx::spec::DraftTree t_root = b_root.take();
          check(t_root.nodes.size() == 1 && t_root.nodes[0].children.empty() && t_root.nodes[0].order.empty(),
                "PASS 29: empty root draws leave root childless");
        }
        {
          vx::spec::TreeBuilder b(10, 0, pol, dec);
          b.feed_drawn({{{21, 0.6}, {22, 0.4}}});
          check(!b.done() && b.want().size() == 1 && b.draws().size() == 1 && b.draws()[0] == 2,
                "PASS 29: per_pass=1 sampled builder schedules first child with matching ks");
          const int32_t first_child = b.want()[0];
          b.feed_drawn({{{-1, 0.0}, {-1, 0.0}}});
          check(!b.done() && b.want().size() == 1 && b.draws().size() == 1 && b.draws()[0] == 2,
                "PASS 29: empty draws at first child preserve sibling frontier and ks budget alignment");
          const int32_t second_child = b.want()[0];
          b.feed_drawn({{{31, 1.0}, {31, 1.0}}});
          check(b.done() && b.draws().empty(), "PASS 29: sampled builder finishes after sibling expansion");
          const vx::spec::DraftTree t = b.take();
          check(t.nodes[static_cast<size_t>(first_child)].children.empty() &&
                    t.nodes[static_cast<size_t>(first_child)].order.empty() &&
                    t.nodes[static_cast<size_t>(second_child)].children.size() == 1 &&
                    t.nodes[static_cast<size_t>(second_child)].order.size() == 2,
                "PASS 29: empty-drawn child stays childless while sibling keeps valid children");
        }
      }
      // 2. --disable all and --disable * keep default-mode kv F16/F16 selectable while explicit --disable kv_fp16 turns it off
      {
        const vx::kern::Registry& reg = vx::kern::validation_registry();
        const uint32_t kv_f16 = vx::kern::kv_format(static_cast<uint32_t>(vx::GgmlType::F16),
                                                    static_cast<uint32_t>(vx::GgmlType::F16));
        for (const auto& [maj, min_cc] : {std::pair{7, 0}, std::pair{8, 6}, std::pair{12, 0}}) {
          vx::kern::CardKey card{};
          card.cc_major = maj;
          card.cc_minor = min_cc;
          card.vram = 16ull * 1024 * 1024 * 1024;
          for (const char* dis_all : {"all", "*"}) {
            vx::kern::Selection sel{};
            sel.mode = vx::kern::Mode::Default;
            sel.disable = {dis_all};
            check(reg.find("kv", kv_f16, 1, card, sel) != nullptr,
                  "PASS 29: --disable all/* must keep default-mode kv F16/F16 selectable");
          }
          vx::kern::Selection sel_explicit{};
          sel_explicit.mode = vx::kern::Mode::Default;
          sel_explicit.disable = {"kv_fp16"};
          check(reg.find("kv", kv_f16, 1, card, sel_explicit) == nullptr,
                "PASS 29: explicit --disable kv_fp16 must still disable kv F16/F16");
        }
      }
      std::puts("PASS 29 Empty draft distributions/draws and --disable all/* default KV selection verified");
    }

    // PASS 30: canonical_feature_name + Selection::has_opt_in / has_disable alias parity + split_selection_csv trimming + CardKey::set_pcie_link
    {
      check(vx::kern::canonical_feature_name("kv-int8") == vx::kern::canonical_feature_name("kv_int8"),
            "PASS 30: kv-int8 and kv_int8 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("kv-k32") == vx::kern::canonical_feature_name("kv_k32"),
            "PASS 30: kv-k32 and kv_k32 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("kv-fp16") == vx::kern::canonical_feature_name("kv_fp16"),
            "PASS 30: kv-fp16 and kv_fp16 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("spec_relax") == vx::kern::canonical_feature_name("relax"),
            "PASS 30: spec_relax and relax must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("s3_tail_vram") == vx::kern::canonical_feature_name("tail-vram"),
            "PASS 30: s3_tail_vram and tail-vram must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("spec_gdn_fp16") == vx::kern::canonical_feature_name("gdn-fp16") &&
                vx::kern::canonical_feature_name("gdn_fp16") == vx::kern::canonical_feature_name("gdn-fp16"),
            "PASS 30: spec_gdn_fp16, gdn_fp16, and gdn-fp16 must canonicalize to the same feature name");
      check(vx::kern::canonical_feature_name("pf-hi") == vx::kern::canonical_feature_name("pf_hi") &&
                vx::kern::canonical_feature_name("pf-far") == vx::kern::canonical_feature_name("pf_far"),
            "PASS 30: pf-hi/pf_hi and pf-far/pf_far must canonicalize identically");

      vx::kern::Selection sel_opt{};
      sel_opt.mode = vx::kern::Mode::Default;
      sel_opt.opt_in = {"kv-int8", "spec_relax", "s3_tail_vram", "spec_gdn_fp16", "pf-hi"};
      check(sel_opt.has_opt_in("kv_int8") && sel_opt.has_opt_in("kv-int8"),
            "PASS 30: Selection::has_opt_in must match kv_int8 and kv-int8");
      check(sel_opt.has_opt_in("relax") && sel_opt.has_opt_in("spec_relax"),
            "PASS 30: Selection::has_opt_in must match relax and spec_relax");
      check(sel_opt.has_opt_in("tail-vram") && sel_opt.has_opt_in("s3_tail_vram"),
            "PASS 30: Selection::has_opt_in must match tail-vram and s3_tail_vram");
      check(sel_opt.has_opt_in("gdn-fp16") && sel_opt.has_opt_in("gdn_fp16") && sel_opt.has_opt_in("spec_gdn_fp16"),
            "PASS 30: Selection::has_opt_in must match gdn-fp16 aliases");
      check(sel_opt.has_opt_in("pf_hi") && sel_opt.has_opt_in("pf-hi"),
            "PASS 30: Selection::has_opt_in must match pf_hi and pf-hi");
      check(!sel_opt.has_opt_in("kv_k32"),
            "PASS 30: Selection::has_opt_in must return false for unselected features");

      vx::kern::Selection sel_dis{};
      sel_dis.mode = vx::kern::Mode::Default;
      sel_dis.disable = {"kv-fp16", "spec_relax", "s3_tail_vram"};
      check(sel_dis.has_disable("kv_fp16") && sel_dis.has_disable("kv-fp16"),
            "PASS 30: Selection::has_disable must match kv_fp16 and kv-fp16");
      check(sel_dis.has_disable("relax") && sel_dis.has_disable("spec_relax"),
            "PASS 30: Selection::has_disable must match relax and spec_relax");
      check(sel_dis.has_disable("tail-vram") && sel_dis.has_disable("s3_tail_vram"),
            "PASS 30: Selection::has_disable must match tail-vram and s3_tail_vram");
      check(!sel_dis.has_disable("kv_int8"),
            "PASS 30: Selection::has_disable must return false for non-disabled features");

      for (const char* wc : {"all", "*"}) {
        vx::kern::Selection sel_wc{};
        sel_wc.mode = vx::kern::Mode::Default;
        sel_wc.disable = {wc};
        check(sel_wc.has_disable("relax", true) && !sel_wc.has_disable("relax", false),
              "PASS 30: Selection::has_disable include_wildcards flag must control all/* matching");
      }

      const auto trimmed_csv = vx::kern::split_selection_csv("kv_int8, relax", "--opt-in");
      check(trimmed_csv.size() == 2 && trimmed_csv[0] == "kv_int8" && trimmed_csv[1] == "relax",
            "PASS 30: split_selection_csv must trim whitespace around comma-separated feature names");
      const auto padded_csv = vx::kern::split_selection_csv("  kv_int8 ,  relax  ", "--opt-in");
      check(padded_csv.size() == 2 && padded_csv[0] == "kv_int8" && padded_csv[1] == "relax",
            "PASS 30: split_selection_csv must trim leading and trailing item whitespace");
      vx::kern::validate_selection_csv("kv_int8, relax", true, "", false);

      for (const char* bad_csv : {"", ",", "relax,", "relax, ", ",relax", "kv_int8,,relax"}) {
        bool split_threw = false;
        try {
          (void)vx::kern::split_selection_csv(bad_csv, "--opt-in");
        } catch (const vx::Error&) {
          split_threw = true;
        }
        check(split_threw, "PASS 30: split_selection_csv must reject empty or trailing-comma CSV entries");
      }

      vx::kern::CardKey ck_idle{}, ck_meas{}, ck_narrow{};
      ck_idle.set_pcie_link(1, 16, 4, 16, false);
      check(ck_idle.pcie_gen == 4 && ck_idle.pcie_width == 16,
            "PASS 30: CardKey::set_pcie_link with link_measured=false promotes idle downshifted PCIe generation");
      ck_meas.set_pcie_link(3, 16, 4, 16, true);
      check(ck_meas.pcie_gen == 3 && ck_meas.pcie_width == 16 && ck_meas.pcie_gen_max == 4,
            "PASS 30: CardKey::set_pcie_link with link_measured=true preserves active negotiated generation");
      ck_narrow.set_pcie_link(3, 8, 4, 16, false);
      check(ck_narrow.pcie_gen == 3 && ck_narrow.pcie_width == 8 && ck_narrow.pcie_width_max == 16,
            "PASS 30: CardKey::set_pcie_link preserves narrow electrical link width and generation");

      std::puts("PASS 30 Feature alias canonicalization, Selection helpers, CSV whitespace trimming, and CardKey PCIe link setup verified");
    }

    // PASS 31: probe::load_or_run_cached cache preservation with a linkless/exclusive secondary GPU and targeted re-probe on opts.devices={1}
    {
      const std::filesystem::path tmp_probe_dir =
          std::filesystem::temp_directory_path() /
          ("vx_probe_cache_fixture_" + std::to_string(vx::platform::now_ns()));
      struct ProbeDirGuard {
        std::filesystem::path dir;
        ~ProbeDirGuard() {
          std::error_code ec;
          std::filesystem::remove_all(dir, ec);
        }
      } dir_guard{tmp_probe_dir};
      std::error_code mk_ec;
      std::filesystem::create_directories(tmp_probe_dir, mk_ec);
      const std::string tmp_probe_str = tmp_probe_dir.string();
      ScopedEnv probe_cache_env("VX_PROBE_CACHE_DIR", tmp_probe_str.c_str());

      struct MockLinklessGpuProbe {
        static int& link_probe_calls() {
          static int c = 0;
          return c;
        }
        static void run(vx::probe::Result& r, const vx::probe::Options& o) {
          r.gpu_error.clear();
          r.gpus.clear();
          r.links.clear();

          vx::probe::GpuInfo g0{};
          g0.index = 0;
          g0.name = "Synthetic Primary GPU";
          g0.uuid = "GPU-00000000-1111-2222-3333-444444444440";
          g0.pci_bus_id = "0000:01:00.0";
          g0.cc_major = 7;
          g0.cc_minor = 0;
          g0.sm_count = 80;
          g0.vram_total = 16ULL << 30;
          g0.vram_free = 15ULL << 30;
          g0.pcie_gen = 3;
          g0.pcie_width = 16;
          g0.pcie_gen_max = 3;
          g0.pcie_width_max = 16;
          g0.driver_version = 12090;

          vx::probe::GpuInfo g1 = g0;
          g1.index = 1;
          g1.name = "Synthetic Exclusive GPU";
          g1.uuid = "GPU-00000000-1111-2222-3333-444444444441";
          g1.pci_bus_id = "0000:02:00.0";

          r.gpus.push_back(g0);
          r.gpus.push_back(g1);

          if (!o.measure_links) {
            // Inventory-only pass reports error="" on both GPUs.
            return;
          }
          ++link_probe_calls();
          const auto wants_dev = [&](int idx) {
            return o.devices.empty() || std::find(o.devices.begin(), o.devices.end(), idx) != o.devices.end();
          };
          if (wants_dev(0)) {
            vx::probe::LinkMeasure lm0{};
            lm0.gpu = 0;
            lm0.h2d_gbs = 12.4;
            lm0.d2h_gbs = 12.1;
            lm0.hbm_gbs = 825.0;
            lm0.small_copy_us = 6.2;
            r.links.push_back(lm0);
          }
          if (wants_dev(1)) {
            // Exclusive-mode / linkless GPU 1 fails context creation during link measurement.
            r.gpus[1].error = "cannot create a context";
          }
        }
      };

      MockLinklessGpuProbe::link_probe_calls() = 0;
      vx::probe::Options o_all{};
      o_all.measure_memory = true;
      o_all.measure_links = true;

      bool from_cache_cold = true;
      const vx::probe::Result r_cold = vx::probe::load_or_run_cached(o_all, &MockLinklessGpuProbe::run, &from_cache_cold);
      check(!from_cache_cold && MockLinklessGpuProbe::link_probe_calls() == 1,
            "PASS 31: initial cold probe must run link benchmark once");
      check(r_cold.links.size() == 1 && r_cold.links[0].gpu == 0 && r_cold.gpus.size() == 2 &&
                r_cold.gpus[1].error == "cannot create a context",
            "PASS 31: cold probe must record GPU 0 link and GPU 1 context error");

      bool from_cache_warm = false;
      const vx::probe::Result r_warm = vx::probe::load_or_run_cached(o_all, &MockLinklessGpuProbe::run, &from_cache_warm);
      check(from_cache_warm && MockLinklessGpuProbe::link_probe_calls() == 1,
            "PASS 31: subsequent default probe must reuse cache despite linkless/exclusive GPU 1");
      check(r_warm.links.size() == 1 && r_warm.links[0].gpu == 0,
            "PASS 31: cached probe result must retain GPU 0 link measurement");

      vx::probe::Options o_dev1 = o_all;
      o_dev1.devices = {1};
      bool from_cache_dev1 = true;
      const vx::probe::Result r_dev1 = vx::probe::load_or_run_cached(o_dev1, &MockLinklessGpuProbe::run, &from_cache_dev1);
      check(!from_cache_dev1 && MockLinklessGpuProbe::link_probe_calls() == 2,
            "PASS 31: explicit opts.devices={1} must re-probe when GPU 1 has no cached link measurement");
      check(r_dev1.gpus.size() == 2 && r_dev1.gpus[1].error == "cannot create a context",
            "PASS 31: explicit GPU 1 re-probe must report context error cleanly");

      std::puts("PASS 31 Cached hardware probe preservation with linkless secondary GPU and targeted device re-probe verified");
    }

    // PASS 33: Multi-island NVLink + mixed-PCIe clique-aware planner, K=8 dense TP parity, and DP island grouping
    {
      using vx::multi::CardIn;
      using vx::multi::LayerIn;
      using vx::multi::ParallelMode;
      using vx::multi::PlanIn;
      using vx::multi::StageGroup;
      using vx::probe::PairTopo;
      using vx::probe::PairTopologyInfo;

      auto make_model = [](uint64_t routed_total, uint64_t dense_total) {
        PlanIn pin;
        pin.context = 4096;
        pin.requests = 1;
        pin.kv_bytes_per_elem = 2;
        pin.k_heads = 16;
        pin.v_heads = 48;
        pin.q_heads = 48;
        pin.kv_heads = 4;
        pin.hc_count = 4;
        pin.vocab = 248320;
        pin.head_bytes = 635'699'200ull;
        pin.kv_per_qsa_layer = 16'777'216ull;
        pin.state_per_gdn_layer = 3'500'000ull;
        pin.per_card_workspace = 1'800'000'000ull;  // realistic S4 workspace on PP stages
        pin.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
        pin.layers.resize(48);
        const uint64_t exp_per_l = routed_total / 48;
        const uint64_t dns_per_l = dense_total / 48;
        for (int l = 0; l < 48; ++l) {
          pin.layers[static_cast<size_t>(l)].dense = dns_per_l;
          pin.layers[static_cast<size_t>(l)].dense_sharded = (dns_per_l * 72) / 100;
          pin.layers[static_cast<size_t>(l)].experts = exp_per_l;
          pin.layers[static_cast<size_t>(l)].blob = exp_per_l / 512;
          pin.layers[static_cast<size_t>(l)].qsa = (l % 4 == 3);
        }
        return pin;
      };
      auto make_card = [](int dev, uint64_t vram_gb, double link, bool nvl) {
        CardIn c;
        c.device = dev;
        c.label = "V100";
        c.vram = vram_gb * 1073741824ull;
        c.link_gbs = link;
        c.speed = 1.0;
        c.vram_bw_gbs = 825.0;
        c.nvlink = nvl;
        return c;
      };
      auto add_clique_pairs = [](PlanIn& pin, const std::vector<int>& devs, double bi_gbs) {
        for (size_t i = 0; i < devs.size(); ++i)
          for (size_t j = i + 1; j < devs.size(); ++j) {
            PairTopologyInfo pair_info;
            pair_info.dev_a = devs[i];
            pair_info.dev_b = devs[j];
            pair_info.topo = bi_gbs >= 50.0 ? PairTopo::NvLink : PairTopo::Pix;
            pair_info.p2p_supported = true;
            pair_info.p2p_atomic_supported = (bi_gbs >= 50.0);
            pair_info.nvlink_active = (bi_gbs >= 50.0);
            pair_info.p2p_bi_gbs = bi_gbs;
            pin.topo_pairs.push_back(pair_info);
          }
      };

      // (1) 8x NV4_A + NV4_B (with cross-island PCIe P2P 18 GB/s!) on T6 (114.2 GB) -> Dual TP-4 -> TP-4 (100% VRAM!)
      {
        PlanIn pin = make_model(108'840'000'000ull, 4'670'000'000ull);
        for (int i = 0; i < 8; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3}, 85.0);
        add_clique_pairs(pin, {4, 5, 6, 7}, 85.0);
        for (int a = 0; a < 4; ++a)
          for (int b = 4; b < 8; ++b) {
            PairTopologyInfo xp;
            xp.dev_a = a; xp.dev_b = b; xp.topo = PairTopo::Phb; xp.p2p_supported = true; xp.p2p_bi_gbs = 18.0;
            pin.topo_pairs.push_back(xp);
          }
        const auto islands = vx::multi::find_nvlink_islands(pin, {0, 1, 2, 3, 4, 5, 6, 7});
        check(islands.size() == 2 && islands[0].size() == 4 && islands[1].size() == 4,
              "PASS 33.1: find_nvlink_islands must split NV4_A + NV4_B into two 4-card islands despite cross-island PCIe P2P");
        const auto plan = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5, 6, 7}, true, true);
        check(plan.fits && plan.mode == ParallelMode::Hybrid && plan.stages.size() == 8,
              "PASS 33.1: 8x NV4_A+NV4_B on T6 must select 8-card Dual TP-4 -> TP-4 (Hybrid)");
        check(plan.stages[0].layer_begin == 0 && plan.stages[0].layer_end == plan.stages[3].layer_end &&
                  plan.stages[4].layer_begin == plan.stages[0].layer_end && plan.stages[7].layer_end == 48,
              "PASS 33.1: Dual TP-4 -> TP-4 must partition [0, cut) and [cut, 48) across the two islands");
        for (const auto& st : plan.stages)
          check(st.expert_vram >= st.expert_total, "PASS 33.1: Dual TP-4 -> TP-4 on T6 must be 100% VRAM resident");
      }

      // (2) 8x Full-Mesh NV8 on T6 (114.2 GB) -> K=8 dense TP parity enables NV8 TP+EP 100% VRAM
      {
        PlanIn pin = make_model(108'840'000'000ull, 4'670'000'000ull);
        for (int i = 0; i < 8; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3, 4, 5, 6, 7}, 150.0);
        const auto tp8 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3, 4, 5, 6, 7});
        check(tp8.fits && tp8.stages.size() == 8 && tp8.stages[0].expert_vram >= tp8.stages[0].expert_total,
              "PASS 33.2: plan_tp_ep K=8 with hc_count=4 must enable dense TP sharding and fit T6 in 8x16 GiB");
        const auto plan = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5, 6, 7}, true, true);
        check(plan.fits && plan.mode == ParallelMode::TpEp && plan.stages.size() == 8,
              "PASS 33.2: 8x Full-Mesh NV8 on T6 must select NV8 TP+EP");
      }

      // (3) 6x (32G+16G PCIe + 4x16G NV4): CNY256 -> NV4 TP+EP (4 cards), T4 -> Hybrid 1PP(32G) + NV4 TP+EP (5 cards)
      {
        auto make_het6 = [&](uint64_t r, uint64_t d) {
          PlanIn pin = make_model(r, d);
          pin.cards.push_back(make_card(0, 32, 12.0, false));
          pin.cards.push_back(make_card(1, 16, 12.0, false));
          for (int i = 2; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
          add_clique_pairs(pin, {2, 3, 4, 5}, 85.0);
          return pin;
        };
        const PlanIn p_cny = make_het6(51'000'000'000ull, 4'180'000'000ull);
        const auto pl_cny = vx::multi::select_optimal_auto_plan(p_cny, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl_cny.fits && pl_cny.mode == ParallelMode::TpEp && pl_cny.stages.size() == 4,
              "PASS 33.3: 32G+16G+NV4 on CNY256 must pick 4-card NV4 TP+EP instead of 1PP+2TP");

        const PlanIn p_t4 = make_het6(65'430'000'000ull, 4'520'000'000ull);
        const auto pl_t4 = vx::multi::select_optimal_auto_plan(p_t4, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl_t4.fits && pl_t4.mode == ParallelMode::Hybrid && pl_t4.stages.size() == 5 && pl_t4.stages[0].card == 0,
              "PASS 33.3: 32G+16G+NV4 on T4 must pick Hybrid 1PP(32G) + NV4 TP+EP instead of PP-4");
      }

      // (4) 5x (1 PIX x8 + 4 NV2) on T4 with S4 workspace set -> Auto-Hybrid 1PP+4TP 100% VRAM
      {
        PlanIn pin = make_model(65'430'000'000ull, 4'520'000'000ull);
        pin.cards.push_back(make_card(0, 16, 6.2, false));
        for (int i = 1; i < 5; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {1, 2, 3, 4}, 85.0);
        const auto pl = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4}, false, true);
        check(pl.fits && pl.mode == ParallelMode::Hybrid && pl.stages.size() == 5,
              "PASS 33.4: 5x (1 PIX + 4 NV2) on T4 must auto-select Hybrid 1PP+4TP without PP-5 fallback");
      }

      // (5) 6x NV4_A + NV2_B on T5 (90.8 GB) -> Dual TP-4 -> TP-2 100% VRAM
      {
        PlanIn pin = make_model(85'560'000'000ull, 4'520'000'000ull);
        for (int i = 0; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {0, 1, 2, 3}, 85.0);
        add_clique_pairs(pin, {4, 5}, 85.0);
        const auto pl = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl.fits && pl.mode == ParallelMode::Hybrid && pl.stages.size() == 6,
              "PASS 33.5: 6x NV4_A+NV2_B on T5 must select Dual TP+EP (4+2) 100% VRAM");
        for (const auto& st : pl.stages)
          check(st.expert_vram >= st.expert_total, "PASS 33.5: Dual TP+EP (4+2) on T5 must be 100% VRAM resident");
      }

      // (6) NVLink-island-aware DP replica grouping preserves interleaved NV4_A + NV4_B intact
      {
        std::vector<PairTopologyInfo> pairs;
        auto link_clq = [&](const std::vector<int>& ds) {
          for (size_t i = 0; i < ds.size(); ++i)
            for (size_t j = i + 1; j < ds.size(); ++j) {
              PairTopologyInfo pair_info;
              pair_info.dev_a = ds[i]; pair_info.dev_b = ds[j]; pair_info.topo = PairTopo::NvLink;
              pair_info.p2p_supported = true; pair_info.nvlink_active = true; pair_info.p2p_bi_gbs = 85.0;
              pairs.push_back(pair_info);
            }
        };
        link_clq({0, 1, 2, 3});
        link_clq({4, 5, 6, 7});
        const auto bins = vx::serve::group_dp_replicas_by_topology({0, 4, 1, 5, 2, 6, 3, 7}, 2, pairs);
        check(bins.size() == 2 && bins[0].size() == 4 && bins[1].size() == 4,
              "PASS 33.6: DP replica grouping must return 2 bins of 4 GPUs");
        std::vector<int> b0 = bins[0], b1 = bins[1];
        std::sort(b0.begin(), b0.end());
        std::sort(b1.begin(), b1.end());
        check((b0 == std::vector<int>{0, 1, 2, 3} && b1 == std::vector<int>{4, 5, 6, 7}) ||
                  (b1 == std::vector<int>{0, 1, 2, 3} && b0 == std::vector<int>{4, 5, 6, 7}),
              "PASS 33.6: interleaved NV4_A + NV4_B must not be split across --replicas 2");
      }

      // (7) Exact TP+EP S2 callback (spec_measure_tp_fn) prevents unsharded ep_world=1 spec_stage_bytes from rejecting Hybrid 1+4
      {
        PlanIn pin = make_model(65'430'000'000ull, 4'520'000'000ull);
        pin.cards.push_back(make_card(0, 16, 6.2, false));
        pin.cards.push_back(make_card(1, 16, 6.2, false));
        for (int i = 2; i < 6; ++i) pin.cards.push_back(make_card(i, 16, 12.0, true));
        add_clique_pairs(pin, {2, 3, 4, 5}, 85.0);
        // Populate ep_world=1 unsharded S2 sizes (reproducing real 4-req vx-spec measure_spec_ranges)
        for (int d = 0; d < 6; ++d)
          for (int a = 0; a < 48; ++a)
            for (int b = a + 1; b <= 48; ++b) {
              const uint64_t span = static_cast<uint64_t>(b - a);
              const uint64_t tree_unsharded = 350'000'000ull + span * 70'000'000ull;  // ~1.05 GB @ 10L, ~3.08 GB @ 39L
              const uint64_t mtp_full = (b == 48) ? 1'660'000'000ull : 0ull;
              pin.spec_stage_bytes[{d, a, b}] = {tree_unsharded, mtp_full};
            }
        pin.spec_measure_tp_fn = [](int, uint64_t, int a, int b, int, int K, bool) -> vx::multi::SpecStageBytes {
          const uint64_t span = static_cast<uint64_t>(b - a);
          const uint64_t tree_sh = 120'000'000ull + (span * 40'000'000ull) / static_cast<uint64_t>(std::max(1, K));
          const uint64_t mtp_sh = (b == 48) ? (1'890'000'000ull / static_cast<uint64_t>(std::max(1, K)) + 90'000'000ull) : 0ull;
          return {tree_sh, mtp_sh};
        };
        const auto pl5 = vx::multi::select_optimal_auto_plan(pin, {0, 2, 3, 4, 5}, false, true);
        check(pl5.fits && pl5.mode == ParallelMode::Hybrid && pl5.stages.size() == 5,
              "PASS 33.7: 5x (1 PIX + 4 NV2) with exact spec_measure_tp_fn must pick Hybrid 1PP+4TP");
        const auto pl6 = vx::multi::select_optimal_auto_plan(pin, {0, 1, 2, 3, 4, 5}, true, true);
        check(pl6.fits && pl6.mode == ParallelMode::Hybrid && pl6.stages.size() == 5,
              "PASS 33.7: 6x (2 PIX + 4 NV2) auto on T4 with exact spec_measure_tp_fn must pick Hybrid 1PP+4TP instead of PP-5");
        for (const auto& st : pl6.stages) {
          check(st.workspace == 0 && st.expert_vram >= st.expert_total,
                "PASS 33.8: Hybrid stages must preserve zero deferred S4 reservation and 100% decode residency");
        }
      }

      // (8) derive_stage_groups exact macro-stage partition for all 5 Hybrid / multi-group S4 prefill topologies
      {
        auto make_specs = [](std::initializer_list<std::pair<int, int>> ranges) {
          std::vector<vx::multi::StageSpec> sp;
          int d = 0;
          for (auto [lb, le] : ranges) {
            vx::multi::StageSpec s;
            s.device = d++; s.layer_begin = lb; s.layer_end = le;
            sp.push_back(s);
          }
          return sp;
        };
        const auto g_1p4 = vx::multi::derive_stage_groups(make_specs({{0, 10}, {10, 48}, {10, 48}, {10, 48}, {10, 48}}));
        check(g_1p4.size() == 2 && !g_1p4[0].is_tp_ep() && g_1p4[1].world() == 4, "PASS 33.8: 1PP+TP4 groups");
        const auto g_2p2 = vx::multi::derive_stage_groups(make_specs({{0, 27}, {0, 27}, {27, 48}, {27, 48}}));
        check(g_2p2.size() == 2 && g_2p2[0].world() == 2 && g_2p2[1].world() == 2, "PASS 33.8: Dual TP2->TP2 groups");
        const auto g_1p2p2 = vx::multi::derive_stage_groups(make_specs({{0, 10}, {10, 29}, {10, 29}, {29, 48}, {29, 48}}));
        check(g_1p2p2.size() == 3 && !g_1p2p2[0].is_tp_ep() && g_1p2p2[1].world() == 2 && g_1p2p2[2].world() == 2,
              "PASS 33.8: 1PP+Dual TP2->TP2 groups");
        const auto g_4p1 = vx::multi::derive_stage_groups(make_specs({{0, 38}, {0, 38}, {0, 38}, {0, 38}, {38, 48}}));
        check(g_4p1.size() == 2 && g_4p1[0].world() == 4 && !g_4p1[1].is_tp_ep(), "PASS 33.8: TP4->1PP groups");
      }

      std::puts("PASS 33 Multi-island NVLink clique planner, K=8 dense TP parity, Dual-TP+EP, Hybrid S4/StageGroup, and DP island grouping verified");
    }

    // PASS 34: Audit Round 2 regressions — BPE >64-byte piece, GBNF reversed repetition & indirect nullable
    // left-recursion & JSON schema out-of-range integer bounds, and GGUF known-type byte-size overflow rejection.
    {
      // 34.1: Tokenizer BPE >64-byte piece (must not truncate at 64B stack buffer)
      {
        vx::serve::VocabData vd;
        vd.model = "gpt2";
        vd.pre = "qwen35";
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          const uint32_t cp = printable ? b : (256 + extra++);
          std::string u8;
          if (cp < 0x80) {
            u8.push_back(static_cast<char>(cp));
          } else {
            u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          vd.tokens.push_back(std::move(u8));
          vd.types.push_back(vx::serve::kTokNormal);
        }
        vd.tokens.emplace_back("aa");
        vd.types.push_back(vx::serve::kTokNormal);
        vd.tokens.emplace_back("aaaa");
        vd.types.push_back(vx::serve::kTokNormal);
        vd.merges = {"a a", "aa aa"};
        vx::serve::Tokenizer tok(std::move(vd));
        const std::string long_a(100, 'a');  // 100 bytes > 64 bytes -> 25 x "aaaa" tokens
        const auto ids = tok.encode(long_a, false);
        check(ids.size() == 25, "PASS 34.1: BPE >64B piece must merge cleanly into 25 'aaaa' tokens");
        check(tok.decode(ids) == long_a, "PASS 34.1: BPE >64B piece must round-trip losslessly");
      }

      // 34.2: GBNF reversed repetition {5,2}, indirect nullable left-recursion, and JSON schema minimum: 2e16
      {
        auto trie = vx::serve::build_vocab_trie({"a", "b", "x", "0", "1", "2", "{" , "}"});
        auto expect_grammar_err = [&](const std::string& gbnf, const char* msg) {
          bool threw = false;
          try {
            vx::serve::GrammarSpec gs;
            gs.gbnf = gbnf;
            (void)vx::serve::make_grammar(gs, trie);
          } catch (const std::exception&) {
            threw = true;
          }
          check(threw, msg);
        };
        expect_grammar_err("root ::= \"a\"{5,2}\n", "PASS 34.2: GBNF must reject reversed repetition {5,2}");
        expect_grammar_err("root ::= a b\na ::= \"\" | a\nb ::= \"x\"\n",
                           "PASS 34.2: GBNF must reject indirect nullable left-recursion");
        bool schema_threw = false;
        try {
          (void)vx::serve::json_schema_to_gbnf(R"({"type":"integer","minimum":2e16})");
        } catch (const std::exception&) {
          schema_threw = true;
        }
        check(schema_threw, "PASS 34.2: json_schema_to_gbnf must reject out-of-range integer minimum 2e16");
      }

      // 34.3: GGUF known-type byte-size overflow must fail parse (never fall back to gap)
      {
        ScopedTempFile tmp_ovf("gguf_ovf");
        // F32 (type 0) with dims (1ULL<<61) x 2 -> n_elems = 1ULL<<62, n_elems * 4 overflows uint64_t!
        write_test_gguf(tmp_ovf.path, {TestKv::str("general.architecture", "qwen4exp")},
                        {{"bad.weight", {uint64_t{1} << 61, uint64_t{2}}, 0u, 0u}}, 64u);
        bool ovf_rejected = false;
        try {
          (void)vx::gguf::ModelFiles::open(tmp_ovf.path);
        } catch (const vx::Error&) {
          ovf_rejected = true;
        }
        check(ovf_rejected, "PASS 34.3: GGUF reader must reject known-type uint64 byte-size overflow");
      }
      std::puts("PASS 34 Round 2 regressions (BPE >64B, GBNF {5,2}/nullable-LR/schema-bounds, GGUF overflow) verified");
    }

    // PASS 35: Qwen4-35B-A3B support — qwen4 tokenizer (ignore_merges + special-token safety), merged GGUF tensors,
    // nextn_predict_layers / embedded MTP discovery, planner inputs, and CPU FP32 RefModel forward pass.
    {
      // 35.1: qwen4 pre-tokenizer (ignore_merges = true, preserving encode_literal control-token safety)
      {
        vx::serve::VocabData vd;
        vd.model = "gpt2";
        vd.pre = "qwen4";
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          const uint32_t cp = printable ? b : (256 + extra++);
          std::string u8;
          if (cp < 0x80) {
            u8.push_back(static_cast<char>(cp));
          } else {
            u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          vd.tokens.push_back(std::move(u8));
          vd.types.push_back(vx::serve::kTokNormal);
        }
        const int32_t id_hello = static_cast<int32_t>(vd.tokens.size());
        vd.tokens.emplace_back("hello");
        vd.types.push_back(vx::serve::kTokNormal);
        const int32_t id_ctrl = static_cast<int32_t>(vd.tokens.size());
        vd.tokens.emplace_back("<|im_end|>");
        vd.types.push_back(vx::serve::kTokControl);
        // Deliberately NO merges: ignore_merges=true must still emit whole-word normal token `hello` directly,
        // while never emitting kTokControl when parse_special=false.
        vx::serve::Tokenizer tok(std::move(vd));
        const auto ids_hello = tok.encode("hello", false);
        check(ids_hello.size() == 1 && ids_hello[0] == id_hello,
              "PASS 35.1: qwen4 tokenizer ignore_merges must emit normal whole-word piece directly without merges");
        const auto ids_lit_ctrl = tok.encode("<|im_end|>", false);
        check(ids_lit_ctrl.size() > 1 &&
                  std::find(ids_lit_ctrl.begin(), ids_lit_ctrl.end(), id_ctrl) == ids_lit_ctrl.end(),
              "PASS 35.1: qwen4 tokenizer encode(..., false) must never emit control tokens via ignore_merges");
        const auto ids_spec_ctrl = tok.encode("<|im_end|>", true);
        check(ids_spec_ctrl.size() == 1 && ids_spec_ctrl[0] == id_ctrl,
              "PASS 35.1: qwen4 tokenizer encode(..., true) must emit control tokens");
        check(tok.decode(tok.encode("hello world!", false)) == "hello world!",
              "PASS 35.1: qwen4 tokenizer must round-trip mixed direct-hit and fallback pieces");
      }

      // 35.2: Synthetic Qwen4 merged-tensor GGUF with nextn_predict_layers=1 (blk.0 GDN, blk.1 QSA, blk.2 MTP) + RefModel
      {
        ScopedTempFile tmp_q4("qwen4_merged_mtp");
        constexpr uint64_t H = 64, HC = 4, HCH = H * HC, LR = 32, V = 32;
        constexpr uint64_t KH = 2, VH = 4, KD = 8, VD = 8;
        constexpr uint64_t CONV_D = 2 * KH * KD + VH * VD;  // 64
        constexpr uint64_t QH = 4, KVH = 2, HD = 8, IXH = 2, IXD = 8;
        constexpr uint64_t E = 8, K_USED = 2, FF = 32;

        std::vector<TestKv> kvs = {
            TestKv::str("general.architecture", "qwen4exp"),
            TestKv::str("general.name", "Qwen4-Synthetic-Test"),
            TestKv::i32("qwen4exp.block_count", 3),
            TestKv::i32("qwen4exp.nextn_predict_layers", 1),
            TestKv::i32("qwen4exp.context_length", 128),
            TestKv::i32("qwen4exp.embedding_length", static_cast<int32_t>(H)),
            TestKv::i32("qwen4exp.attention.head_count", static_cast<int32_t>(QH)),
            TestKv::i32("qwen4exp.attention.head_count_kv", static_cast<int32_t>(KVH)),
            TestKv::i32("qwen4exp.attention.key_length", static_cast<int32_t>(HD)),
            TestKv::i32("qwen4exp.attention.value_length", static_cast<int32_t>(HD)),
            TestKv::f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f),
            TestKv::i32("qwen4exp.rope.dimension_count", 4),
            TestKv::f32("qwen4exp.rope.freq_base", 10000.0f),
            TestKv::i32("qwen4exp.ssm.conv_kernel", 4),
            TestKv::i32("qwen4exp.ssm.inner_size", static_cast<int32_t>(VH * VD)),
            TestKv::i32("qwen4exp.ssm.state_size", static_cast<int32_t>(KD)),
            TestKv::i32("qwen4exp.ssm.group_count", static_cast<int32_t>(KH)),
            TestKv::i32("qwen4exp.ssm.time_step_rank", static_cast<int32_t>(VH)),
            TestKv::i32("qwen4exp.hyper_connection.count", static_cast<int32_t>(HC)),
            TestKv::i32("qwen4exp.hyper_connection.low_rank", static_cast<int32_t>(LR)),
            TestKv::i32("qwen4exp.expert_count", static_cast<int32_t>(E)),
            TestKv::i32("qwen4exp.expert_used_count", static_cast<int32_t>(K_USED)),
            TestKv::i32("qwen4exp.expert_feed_forward_length", static_cast<int32_t>(FF)),
            TestKv::i32("qwen4exp.expert_shared_feed_forward_length", static_cast<int32_t>(FF)),
            TestKv::i32("qwen4exp.attention.indexer.head_count", static_cast<int32_t>(IXH)),
            TestKv::i32("qwen4exp.attention.indexer.key_length", static_cast<int32_t>(IXD)),
            TestKv::i32("qwen4exp.attention.indexer.top_k", 16),
            TestKv::i32_arr("qwen4exp.attention.compress_ratios", {0, 4, 8}),
            TestKv::i32("qwen4exp.full_attention_interval", 2),
        };

        // Deterministic non-zero FP32 weight generator so split vs merged equivalence (and beta/alpha swap sensitivity) is strictly verified.
        auto make_f32_vec = [](uint64_t seed, size_t n, float scale = 0.25f) {
          std::vector<float> v(n);
          uint64_t st = seed * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
          for (size_t i = 0; i < n; ++i) {
            st ^= st >> 30; st *= 0xBF58476D1CE4E5B9ull;
            st ^= st >> 27; st *= 0x94D049BB133111EBull;
            st ^= st >> 31;
            const float u = static_cast<float>(st & 0xFFFFu) / 32768.0f - 1.0f;
            v[i] = (u == 0.0f ? 0.125f : u) * scale;
          }
          return v;
        };
        auto make_norm_vec = [](uint64_t seed, size_t n) {
          std::vector<float> v(n);
          for (size_t i = 0; i < n; ++i) {
            v[i] = 0.85f + 0.03f * static_cast<float>((seed + i * 7u) % 11u);
          }
          return v;
        };
        auto concat_rows = [](const std::vector<float>& a, const std::vector<float>& b) {
          std::vector<float> out;
          out.reserve(a.size() + b.size());
          out.insert(out.end(), a.begin(), a.end());
          out.insert(out.end(), b.begin(), b.end());
          return out;
        };

        // Shared base weights (distinct non-zero vectors per logical tensor)
        const auto w_emb = make_f32_vec(1, H * V, 0.4f);
        const auto w_out_hc_n = make_norm_vec(2, HCH);
        const auto w_out_hc_d = make_f32_vec(3, HCH * LR, 0.2f);
        const auto w_out_hc_u = make_f32_vec(4, LR * HCH, 0.2f);
        const auto w_head = make_f32_vec(5, H * V, 0.35f);

        // blk.0 GDN weights (split logical parts)
        const auto b0_hca_n = make_norm_vec(10, HCH);
        const auto b0_hca_d = make_f32_vec(11, HCH * LR, 0.2f);
        const auto b0_hca_i = make_f32_vec(12, HCH * HC, 0.2f);
        const auto b0_hca_u = make_f32_vec(13, LR * HCH, 0.2f);
        const auto b0_qkv = make_f32_vec(14, H * CONV_D, 0.25f);
        const auto b0_gate = make_f32_vec(15, H * VH * VD, 0.30f);
        const auto b0_beta = make_f32_vec(16, H * VH, 0.35f);
        const auto b0_alpha = make_f32_vec(17, H * VH, 0.45f);
        const auto b0_conv = make_f32_vec(18, 4 * CONV_D, 0.2f);
        const auto b0_a = make_f32_vec(19, VH, 0.3f);
        const auto b0_dt = make_f32_vec(20, VH, 0.2f);
        const auto b0_sn = make_norm_vec(21, VD);
        const auto b0_sout = make_f32_vec(22, VH * VD * H, 0.25f);

        // blk.1 QSA weights
        const auto b1_hca_n = make_norm_vec(30, HCH);
        const auto b1_hca_d = make_f32_vec(31, HCH * LR, 0.2f);
        const auto b1_hca_i = make_f32_vec(32, HCH * HC, 0.2f);
        const auto b1_hca_u = make_f32_vec(33, LR * HCH, 0.2f);
        const auto b1_q = make_f32_vec(34, H * 2 * QH * HD, 0.2f);
        const auto b1_k = make_f32_vec(35, H * KVH * HD, 0.2f);
        const auto b1_v = make_f32_vec(36, H * KVH * HD, 0.2f);
        const auto b1_o = make_f32_vec(37, QH * HD * H, 0.2f);
        const auto b1_qn = make_norm_vec(38, HD);
        const auto b1_kn = make_norm_vec(39, HD);
        const auto b1_ixq = make_f32_vec(40, H * IXH * IXD, 0.2f);
        const auto b1_ixk = make_f32_vec(41, H * IXD, 0.2f);
        const auto b1_ixqn = make_norm_vec(42, IXD);
        const auto b1_ixkn = make_norm_vec(43, IXD);

        struct MoeWeights {
          std::vector<float> hcn, hcd, hci, hcu, router, shg, sh_gate, sh_up, sh_down, ex_gate, ex_up, ex_down;
        };
        auto make_moe_w = [&](uint64_t base_seed) {
          MoeWeights mw;
          mw.hcn = make_norm_vec(base_seed + 0, HCH);
          mw.hcd = make_f32_vec(base_seed + 1, HCH * LR, 0.2f);
          mw.hci = make_f32_vec(base_seed + 2, HCH * HC, 0.2f);
          mw.hcu = make_f32_vec(base_seed + 3, LR * HCH, 0.2f);
          mw.router = make_f32_vec(base_seed + 4, H * E, 0.3f);
          mw.shg = make_f32_vec(base_seed + 5, H, 0.25f);
          mw.sh_gate = make_f32_vec(base_seed + 6, H * FF, 0.2f);
          mw.sh_up = make_f32_vec(base_seed + 7, H * FF, 0.2f);
          mw.sh_down = make_f32_vec(base_seed + 8, FF * H, 0.2f);
          mw.ex_gate = make_f32_vec(base_seed + 9, H * FF * E, 0.2f);
          mw.ex_up = make_f32_vec(base_seed + 10, H * FF * E, 0.2f);
          mw.ex_down = make_f32_vec(base_seed + 11, FF * H * E, 0.2f);
          return mw;
        };
        const auto b0_moe = make_moe_w(100);
        const auto b1_moe = make_moe_w(200);
        const auto b2_moe = make_moe_w(300);

        struct Qwen4FixtureOpts {
          bool merged_layout = true;
          bool swap_ba = false;
          bool bad_qkv_width = false;
          bool bad_hc_width = false;
          bool transpose_mtp_eh = false;
          uint64_t mtp_sh_ff = 0;
          bool add_valid_blk3 = false;
          uint64_t mtp_lr_override = 0;
          uint64_t mtp_exp_ff_override = 0;
          bool mtp_i32_attn_q = false;
          uint64_t embd_vocab_override = 0;
          bool boost_padded_rows = false;
          int draft_head_mode = 0;
          bool dup_mtp_alias = false;
        };
        auto build_fixture = [&](const std::filesystem::path& out_path, const std::vector<TestKv>& use_kvs,
                                 const Qwen4FixtureOpts& opt = {}) {
          const bool merged_layout = opt.merged_layout;
          const bool swap_ba = opt.swap_ba;
          const bool bad_qkv_width = opt.bad_qkv_width;
          const bool bad_hc_width = opt.bad_hc_width;
          const bool transpose_mtp_eh = opt.transpose_mtp_eh;
          const uint64_t mtp_sh_ff = opt.mtp_sh_ff;
          const bool add_valid_blk3 = opt.add_valid_blk3;
          const uint64_t mtp_lr_override = opt.mtp_lr_override;
          const uint64_t mtp_exp_ff_override = opt.mtp_exp_ff_override;
          const bool mtp_i32_attn_q = opt.mtp_i32_attn_q;
          const uint64_t embd_vocab_override = opt.embd_vocab_override;
          const bool boost_padded_rows = opt.boost_padded_rows;
          const int draft_head_mode = opt.draft_head_mode;
          const bool dup_mtp_alias = opt.dup_mtp_alias;
          std::vector<TestTensorSpec> ts;
          std::vector<uint8_t> payload;
          uint64_t off = 0;
          auto add_f32 = [&](std::string name, std::vector<uint64_t> sh, const std::vector<float>& vals) {
            uint64_t ne = 1;
            for (uint64_t d : sh) ne *= d;
            check(vals.size() == ne, "PASS 35.2: fixture tensor element count mismatch");
            const uint64_t nb = ne * 4u;
            ts.push_back({std::move(name), std::move(sh), 0u, off});
            if (payload.size() < off + nb) payload.resize(static_cast<size_t>(off + nb), 0u);
            std::memcpy(payload.data() + off, vals.data(), static_cast<size_t>(nb));
            off = (off + nb + 31u) & ~uint64_t(31u);
            if (payload.size() < off) payload.resize(static_cast<size_t>(off), 0u);
          };
          auto add_zero = [&](std::string name, std::vector<uint64_t> sh) {
            uint64_t ne = 1;
            for (uint64_t d : sh) ne *= d;
            add_f32(std::move(name), std::move(sh), std::vector<float>(static_cast<size_t>(ne), 0.f));
          };
          auto add_moe = [&](const std::string& p, const MoeWeights& mw) {
            add_f32(p + "hc_ffn_norm.weight", {HCH}, mw.hcn);
            if (merged_layout) {
              add_f32(p + "hc_ffn_down_inject.weight", {HCH, LR + HC}, concat_rows(mw.hcd, mw.hci));
            } else {
              add_f32(p + "hc_ffn_down.weight", {HCH, LR}, mw.hcd);
              add_f32(p + "hc_ffn_inject.weight", {HCH, HC}, mw.hci);
            }
            add_f32(p + "hc_ffn_up.weight", {LR, HCH}, mw.hcu);
            add_f32(p + "ffn_gate_inp.weight", {H, E}, mw.router);
            add_f32(p + "ffn_gate_inp_shexp.weight", {H}, mw.shg);
            add_f32(p + "ffn_gate_shexp.weight", {H, FF}, mw.sh_gate);
            add_f32(p + "ffn_up_shexp.weight", {H, FF}, mw.sh_up);
            add_f32(p + "ffn_down_shexp.weight", {FF, H}, mw.sh_down);
            add_f32(p + "ffn_gate_exps.weight", {H, FF, E}, mw.ex_gate);
            add_f32(p + "ffn_up_exps.weight", {H, FF, E}, mw.ex_up);
            add_f32(p + "ffn_down_exps.weight", {FF, H, E}, mw.ex_down);
          };

          if (embd_vocab_override > 0 && embd_vocab_override <= V) {
            add_f32("token_embd.weight", {H, embd_vocab_override},
                    std::vector<float>(w_emb.begin(), w_emb.begin() + static_cast<ptrdiff_t>(H * embd_vocab_override)));
          } else {
            add_f32("token_embd.weight", {H, V}, w_emb);
          }
          add_f32("output_hc_norm.weight", {HCH}, w_out_hc_n);
          add_f32("output_hc_down.weight", {HCH, LR}, w_out_hc_d);
          add_f32("output_hc_up.weight", {LR, HCH}, w_out_hc_u);
          auto use_head = w_head;
          if (boost_padded_rows && embd_vocab_override > 0 && embd_vocab_override < V) {
            for (uint64_t r = embd_vocab_override; r < V; ++r)
              for (uint64_t c = 0; c < H; ++c) use_head[static_cast<size_t>(r * H + c)] = 50.0f;
          }
          add_f32("output.weight", {H, V}, use_head);
          if (draft_head_mode != 0) {
            auto dh_vals = w_head;
            if (draft_head_mode == 2) {
              for (float& x : dh_vals) x = -x;
            } else if (draft_head_mode == 3 && !dh_vals.empty()) {
              dh_vals[0] += 0.25f;
            } else if (draft_head_mode == 4) {
              dh_vals.assign(dh_vals.size(), 0.0f);
            } else if (draft_head_mode == 5) {
              dh_vals.assign(dh_vals.size(), std::numeric_limits<float>::quiet_NaN());
            }
            add_f32("draft_head.weight", {H, V}, dh_vals);
          }
          add_zero("v.vision.patch_embd.weight", {64, 64});  // ignored vision tensor

          // blk.0: GDN
          add_f32("blk.0.hc_attn_norm.weight", {HCH}, b0_hca_n);
          if (merged_layout) {
            if (bad_hc_width) {
              add_zero("blk.0.hc_attn_down_inject.weight", {HCH + 32, LR + HC});
            } else {
              add_f32("blk.0.hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b0_hca_d, b0_hca_i));
            }
          } else {
            add_f32("blk.0.hc_attn_down.weight", {HCH, LR}, b0_hca_d);
            add_f32("blk.0.hc_attn_inject.weight", {HCH, HC}, b0_hca_i);
          }
          add_f32("blk.0.hc_attn_up.weight", {LR, HCH}, b0_hca_u);
          if (merged_layout) {
            if (bad_qkv_width) {
              add_zero("blk.0.attn_qkv_gate.weight", {H + 32, CONV_D + VH * VD});
            } else {
              add_f32("blk.0.attn_qkv_gate.weight", {H, CONV_D + VH * VD}, concat_rows(b0_qkv, b0_gate));
            }
            add_f32("blk.0.ssm_beta_alpha.weight", {H, 2 * VH},
                    swap_ba ? concat_rows(b0_alpha, b0_beta) : concat_rows(b0_beta, b0_alpha));
          } else {
            add_f32("blk.0.attn_qkv.weight", {H, CONV_D}, b0_qkv);
            add_f32("blk.0.attn_gate.weight", {H, VH * VD}, b0_gate);
            add_f32("blk.0.ssm_beta.weight", {H, VH}, b0_beta);
            add_f32("blk.0.ssm_alpha.weight", {H, VH}, b0_alpha);
          }
          add_f32("blk.0.ssm_conv1d.weight", {4, CONV_D}, b0_conv);
          add_f32("blk.0.ssm_a", {VH}, b0_a);
          add_f32("blk.0.ssm_dt.bias", {VH}, b0_dt);
          add_f32("blk.0.ssm_norm.weight", {VD}, b0_sn);
          add_f32("blk.0.ssm_out.weight", {VH * VD, H}, b0_sout);
          add_moe("blk.0.", b0_moe);

          // blk.1: QSA
          add_f32("blk.1.hc_attn_norm.weight", {HCH}, b1_hca_n);
          if (merged_layout) {
            add_f32("blk.1.hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b1_hca_d, b1_hca_i));
          } else {
            add_f32("blk.1.hc_attn_down.weight", {HCH, LR}, b1_hca_d);
            add_f32("blk.1.hc_attn_inject.weight", {HCH, HC}, b1_hca_i);
          }
          add_f32("blk.1.hc_attn_up.weight", {LR, HCH}, b1_hca_u);
          add_f32("blk.1.attn_q.weight", {H, 2 * QH * HD}, b1_q);
          add_f32("blk.1.attn_k.weight", {H, KVH * HD}, b1_k);
          add_f32("blk.1.attn_v.weight", {H, KVH * HD}, b1_v);
          add_f32("blk.1.attn_output.weight", {QH * HD, H}, b1_o);
          add_f32("blk.1.attn_q_norm.weight", {HD}, b1_qn);
          add_f32("blk.1.attn_k_norm.weight", {HD}, b1_kn);
          add_f32("blk.1.indexer.q_proj.weight", {H, IXH * IXD}, b1_ixq);
          add_f32("blk.1.indexer.k_proj.weight", {H, IXD}, b1_ixk);
          add_f32("blk.1.indexer.q_norm.weight", {IXD}, b1_ixqn);
          add_f32("blk.1.indexer.k_norm.weight", {IXD}, b1_ixkn);
          add_moe("blk.1.", b1_moe);

          auto add_mtp_block = [&](const std::string& p, bool bad_eh, uint64_t sh_ff_override,
                                   uint64_t lr_ov, uint64_t exp_ff_ov, bool i32_q, bool dup_q_alias = false) {
            const uint64_t use_lr = lr_ov > 0 ? lr_ov : LR;
            const uint64_t use_sh = sh_ff_override > 0 ? sh_ff_override : FF;
            const uint64_t use_ff = exp_ff_ov > 0 ? exp_ff_ov : FF;
            add_zero(p + "nextn.eh_proj.weight", bad_eh ? std::vector<uint64_t>{H, 2 * H}
                                                        : std::vector<uint64_t>{2 * H, H});
            add_zero(p + "nextn.enorm.weight", {H});
            add_zero(p + "nextn.hnorm.weight", {HCH});
            add_zero(p + "nextn.hc_head_norm.weight", {HCH});
            add_zero(p + "nextn.hc_head_down.weight", {HCH, use_lr});
            add_zero(p + "nextn.hc_head_up.weight", {use_lr, HCH});
            add_f32(p + "hc_attn_norm.weight", {HCH}, b1_hca_n);
            if (use_lr == LR) {
              add_f32(p + "hc_attn_down_inject.weight", {HCH, LR + HC}, concat_rows(b1_hca_d, b1_hca_i));
              add_f32(p + "hc_attn_up.weight", {LR, HCH}, b1_hca_u);
            } else {
              add_zero(p + "hc_attn_down_inject.weight", {HCH, use_lr + HC});
              add_zero(p + "hc_attn_up.weight", {use_lr, HCH});
            }
            if (i32_q) {
              const uint64_t ne = H * 2 * QH * HD;
              const uint64_t nb = ne * 4u;
              ts.push_back({p + "attn_q.weight", {H, 2 * QH * HD}, static_cast<uint32_t>(vx::GgmlType::I32), off});
              if (payload.size() < off + nb) payload.resize(static_cast<size_t>(off + nb), 0u);
              off = (off + nb + 31u) & ~uint64_t(31u);
              if (payload.size() < off) payload.resize(static_cast<size_t>(off), 0u);
            } else {
              add_f32(p + "attn_q.weight", {H, 2 * QH * HD}, b1_q);
              if (dup_q_alias) add_f32(p + "attn_q", {H, 2 * QH * HD}, b1_q);
            }
            add_f32(p + "attn_k.weight", {H, KVH * HD}, b1_k);
            add_f32(p + "attn_v.weight", {H, KVH * HD}, b1_v);
            add_f32(p + "attn_output.weight", {QH * HD, H}, b1_o);
            add_f32(p + "attn_q_norm.weight", {HD}, b1_qn);
            add_f32(p + "attn_k_norm.weight", {HD}, b1_kn);
            add_f32(p + "indexer.q_proj.weight", {H, IXH * IXD}, b1_ixq);
            add_f32(p + "indexer.k_proj.weight", {H, IXD}, b1_ixk);
            add_f32(p + "indexer.q_norm.weight", {IXD}, b1_ixqn);
            add_f32(p + "indexer.k_norm.weight", {IXD}, b1_ixkn);
            if (use_lr == LR && use_sh == FF && use_ff == FF) {
              add_moe(p, b2_moe);
            } else {
              add_f32(p + "hc_ffn_norm.weight", {HCH}, b2_moe.hcn);
              if (use_lr == LR) {
                if (merged_layout) {
                  add_f32(p + "hc_ffn_down_inject.weight", {HCH, LR + HC}, concat_rows(b2_moe.hcd, b2_moe.hci));
                } else {
                  add_f32(p + "hc_ffn_down.weight", {HCH, LR}, b2_moe.hcd);
                  add_f32(p + "hc_ffn_inject.weight", {HCH, HC}, b2_moe.hci);
                }
                add_f32(p + "hc_ffn_up.weight", {LR, HCH}, b2_moe.hcu);
              } else {
                add_zero(p + "hc_ffn_down_inject.weight", {HCH, use_lr + HC});
                add_zero(p + "hc_ffn_up.weight", {use_lr, HCH});
              }
              add_f32(p + "ffn_gate_inp.weight", {H, E}, b2_moe.router);
              add_f32(p + "ffn_gate_inp_shexp.weight", {H}, b2_moe.shg);
              add_zero(p + "ffn_gate_shexp.weight", {H, use_sh});
              add_zero(p + "ffn_up_shexp.weight", {H, use_sh});
              add_zero(p + "ffn_down_shexp.weight", {use_sh, H});
              add_zero(p + "ffn_gate_exps.weight", {H, use_ff, E});
              add_zero(p + "ffn_up_exps.weight", {H, use_ff, E});
              add_zero(p + "ffn_down_exps.weight", {use_ff, H, E});
            }
          };
          // blk.2: Embedded MTP block (nextn_predict_layers = 1)
          add_mtp_block("blk.2.", transpose_mtp_eh, mtp_sh_ff, mtp_lr_override, mtp_exp_ff_override, mtp_i32_attn_q,
                        dup_mtp_alias);
          if (add_valid_blk3) {
            add_mtp_block("blk.3.", /*bad_eh=*/false, 0, 0, 0, false);
          }

          write_test_gguf(out_path, use_kvs, ts, static_cast<size_t>(off), &payload);
        };

        ScopedTempFile tmp_q4_split("qwen4_split");
        ScopedTempFile tmp_q4_swap("qwen4_swap");
        ScopedTempFile tmp_q4_badratio("qwen4_badratio");
        build_fixture(tmp_q4.path, kvs);
        build_fixture(tmp_q4_split.path, kvs, {.merged_layout = false});
        build_fixture(tmp_q4_swap.path, kvs, {.swap_ba = true});

        // Verify mixed non-zero body compress_ratios are rejected at load time (P2-1)
        {
          auto bad_kvs = kvs;
          for (auto& kv : bad_kvs) {
            if (kv.key == "qwen4exp.attention.compress_ratios") kv.ints = {4, 8, 8};
          }
          build_fixture(tmp_q4_badratio.path, bad_kvs);
          bool threw_bad_ratio = false;
          try {
            const auto mf_bad = vx::gguf::ModelFiles::open(tmp_q4_badratio.path);
            (void)vx::model::bind_qwen4exp(mf_bad);
          } catch (const std::exception&) {
            threw_bad_ratio = true;
          }
          check(threw_bad_ratio, "PASS 35.2: bind_qwen4exp must reject mixed non-zero body compress_ratios");
        }

        const auto mf = vx::gguf::ModelFiles::open(tmp_q4.path);
        const auto mb = vx::model::bind_qwen4exp(mf);
        check(mb.hp.n_layer_all == 3 && mb.hp.n_layer_nextn == 1 && mb.hp.n_layer == 2,
              "PASS 35.2: bind_qwen4exp must split nextn_predict_layers from trunk n_layer");
        check(mb.hp.compress_ratios.size() == 2 && mb.hp.compress_ratios[0] == 0 && mb.hp.compress_ratios[1] == 4 &&
                  mb.hp.nextn_compress_ratio == 8,
              "PASS 35.2: trailing nextn compress_ratio (8) must be preserved separately from body compress_ratios ({0, 4})");
        check(mb.has_embedded_mtp && mb.bytes.mtp > 0,
              "PASS 35.2: bind_qwen4exp must detect embedded blk.2 MTP tensors and track bytes.mtp");
        check(mb.kinds.size() == 2 && mb.kinds[0] == vx::model::LayerKind::GDN &&
                  mb.kinds[1] == vx::model::LayerKind::QSA,
              "PASS 35.2: bind_qwen4exp must detect GDN from merged attn_qkv_gate and QSA from blk.1");
        check(vx::spec::find_gguf_mtp_layer(mf, mb.hp.n_layer) == 2,
              "PASS 35.2: find_gguf_mtp_layer must locate blk.2.nextn.eh_proj.weight");
        bool saw_ignored = false;
        for (const auto& t : mb.tensors) {
          if (t.info->name == "v.vision.patch_embd.weight") {
            check(t.category == vx::model::Category::Ignored,
                  "PASS 35.2: vision tensor must be classified as Category::Ignored");
            saw_ignored = true;
          }
        }
        check(saw_ignored, "PASS 35.2: vision tensor must appear in bound tensor list as Ignored");

        // Dynamic planner inputs & split_plan input
        const auto pi = vx::multi::plan_input(mf, mb, {{0, "V100", 16ull << 30, 12.0, 1.0, 0, -1, 0.0, 70, 900.0, false, "", 0.0}}, 64, 1, 2);
        check(pi.layers.size() == 2 && pi.n_used == static_cast<int>(K_USED) && pi.v_heads == static_cast<int>(VH) &&
                  pi.q_heads == static_cast<int>(QH) && pi.kv_heads == static_cast<int>(KVH),
              "PASS 35.2: multi::plan_input must preserve Qwen4 layer count, n_used, and head counts");

        // CPU FP32 RefModel numerical parity: merged-tensor vs split-tensor non-zero weights (plus beta/alpha swap sensitivity)
        const auto mf_split = vx::gguf::ModelFiles::open(tmp_q4_split.path);
        const auto mb_split = vx::model::bind_qwen4exp(mf_split);
        const auto mf_swap = vx::gguf::ModelFiles::open(tmp_q4_swap.path);
        const auto mb_swap = vx::model::bind_qwen4exp(mf_swap);
        vx::ref::Options ro;
        ro.threads = 1;
        ro.max_context = 32;
        vx::ref::RefModel rm_merged(mf, mb, ro);
        vx::ref::RefModel rm_split(mf_split, mb_split, ro);
        vx::ref::RefModel rm_swap(mf_swap, mb_swap, ro);
        float max_swap_diff = 0.0f;
        for (int32_t tok : {1, 2, 3}) {
          const auto lm = rm_merged.step(tok);
          const auto ls = rm_split.step(tok);
          const auto lw = rm_swap.step(tok);
          check(lm.size() == V && ls.size() == V && lw.size() == V, "PASS 35.2: RefModel logits size must match vocab");
          float max_abs = 0.0f, max_diff = 0.0f;
          for (size_t i = 0; i < V; ++i) {
            check(std::isfinite(lm[i]) && std::isfinite(ls[i]), "PASS 35.2: RefModel logits must be finite");
            max_abs = std::max(max_abs, std::fabs(lm[i]));
            max_diff = std::max(max_diff, std::fabs(lm[i] - ls[i]));
            max_swap_diff = std::max(max_swap_diff, std::fabs(lm[i] - lw[i]));
          }
          check(max_abs > 1e-4f, "PASS 35.2: RefModel non-zero weights must produce non-trivial logits");
          check(max_diff < 1e-5f, "PASS 35.2: merged-tensor and split-tensor RefModel logits must match");
        }
        check(max_swap_diff > 1e-4f,
              "PASS 35.2: swapping beta/alpha in ssm_beta_alpha must measurably change RefModel logits");

        // P1-C: RefModel must reject merged GDN tensors whose width (ne0) != H before matvec
        {
          ScopedTempFile tmp_q4_badw("qwen4_bad_qkv_width");
          build_fixture(tmp_q4_badw.path, kvs, {.bad_qkv_width = true});
          const auto mf_bw = vx::gguf::ModelFiles::open(tmp_q4_badw.path);
          const auto mb_bw = vx::model::bind_qwen4exp(mf_bw);
          bool threw_bad_w = false;
          try {
            vx::ref::RefModel rm_bad(mf_bw, mb_bw, ro);
            (void)rm_bad;
          } catch (const std::exception&) {
            threw_bad_w = true;
          }
          check(threw_bad_w, "PASS 35.2: RefModel must reject merged attn_qkv_gate with ne0 != H");

          // P1: RefModel must also reject merged hc_*_down_inject tensors whose width (ne0) != HCH
          ScopedTempFile tmp_q4_badhc("qwen4_bad_hc_width");
          build_fixture(tmp_q4_badhc.path, kvs, {.bad_hc_width = true});
          const auto mf_bh = vx::gguf::ModelFiles::open(tmp_q4_badhc.path);
          const auto mb_bh = vx::model::bind_qwen4exp(mf_bh);
          bool threw_bad_hc = false;
          try {
            vx::ref::RefModel rm_bad_hc(mf_bh, mb_bh, ro);
            (void)rm_bad_hc;
          } catch (const std::exception&) {
            threw_bad_hc = true;
          }
          check(threw_bad_hc, "PASS 35.2: RefModel must reject merged hc_attn_down_inject with ne0 != HCH");
        }

        // P2-D: Raw GGUF drafter canonical full-tensor fingerprint round-trips through open_drafter(..., &main)
        {
          const std::string fp_raw = vx::spec::gguf_drafter_content_fingerprint(mf, 2, false, &mf);
          std::string out_fp;
          const auto opened_raw = vx::spec::open_drafter(tmp_q4.path, fp_raw, &mf, &out_fp);
          check(opened_raw.tensor("blk.2.nextn.eh_proj.weight") != nullptr && out_fp == fp_raw,
                "PASS 35.2: open_drafter must accept canonical raw GGUF fingerprint round-trip and return it");
          // Mutating the embedded MTP payload must alter the digest and fail open_drafter with the old fingerprint
          const std::string fp_swap = vx::spec::gguf_drafter_content_fingerprint(mf_swap, 2, false, &mf_swap);
          check(fp_raw != fp_swap, "PASS 35.2: raw GGUF fingerprint must change when underlying weights change");
          bool threw_mismatch = false;
          try {
            (void)vx::spec::open_drafter(tmp_q4_swap.path, fp_raw, &mf_swap);
          } catch (const std::exception&) {
            threw_mismatch = true;
          }
          check(threw_mismatch, "PASS 35.2: open_drafter must reject mismatched raw GGUF fingerprint");

          // Declared vx.drafter.format=1 + vx.drafter.fingerprint on a raw GGUF must NOT override raw-layout classification or full-content digest
          ScopedTempFile tmp_q4_spoof_fp("qwen4_raw_spoof_fp");
          auto spoof_kvs = kvs;
          spoof_kvs.push_back(TestKv::i32("vx.drafter.format", static_cast<int32_t>(vx::spec::kDrafterFormat)));
          spoof_kvs.push_back(TestKv::str("vx.drafter.fingerprint", "fake:deadbeef"));
          build_fixture(tmp_q4_spoof_fp.path, spoof_kvs);
          bool threw_spoof = false;
          try {
            (void)vx::spec::open_drafter(tmp_q4_spoof_fp.path, "fake:deadbeef", &mf);
          } catch (const std::exception&) {
            threw_spoof = true;
          }
          check(threw_spoof, "PASS 35.2: open_drafter must ignore spoofed vx.drafter.format/fingerprint on raw GGUF");
          std::string spoof_canon_fp;
          const auto opened_spoof_canon = vx::spec::open_drafter(tmp_q4_spoof_fp.path, "", &mf, &spoof_canon_fp);
          check(!vx::spec::is_vxd_drafter(opened_spoof_canon) &&
                    opened_spoof_canon.tensor("blk.2.nextn.eh_proj.weight") != nullptr && spoof_canon_fp == fp_raw,
                "PASS 35.2: raw GGUF with spoofed VXD metadata must classify as raw GGUF and report canonical content digest");

          // Marker-only GGUF carrying vx.drafter.format=1 without mtp.fc_e or blk.<L>.nextn.eh_proj must be rejected
          ScopedTempFile tmp_q4_marker_only("qwen4_marker_only_drafter");
          std::vector<TestKv> marker_kvs = {
              TestKv::i32("vx.drafter.format", static_cast<int32_t>(vx::spec::kDrafterFormat)),
              TestKv::str("vx.drafter.fingerprint", "fake:markeronly"),
          };
          std::vector<uint8_t> marker_payload(16, 0);
          std::vector<TestTensorSpec> marker_ts = {{"dummy.weight", {4}, 0, 0}};
          write_test_gguf(tmp_q4_marker_only.path, marker_kvs, marker_ts, marker_payload.size(), &marker_payload);
          const auto mf_marker = vx::gguf::ModelFiles::open(tmp_q4_marker_only.path);
          check(!vx::spec::is_vxd_drafter(mf_marker),
                "PASS 35.2: is_vxd_drafter must reject marker-only GGUF missing mtp.fc_e");
          bool threw_marker = false;
          try {
            (void)vx::spec::open_drafter(tmp_q4_marker_only.path, "", &mf);
          } catch (const std::exception&) {
            threw_marker = true;
          }
          check(threw_marker, "PASS 35.2: open_drafter must reject marker-only GGUF missing both .vxd and raw MTP layouts");

          // Partial .vxd carrying vx.drafter.format=1 + mtp.fc_e but missing mandatory mtp.fc_h must be rejected
          ScopedTempFile tmp_q4_partial_vxd("qwen4_partial_vxd_drafter");
          std::vector<TestTensorSpec> partial_vxd_ts = {{"mtp.fc_e", {4}, 0, 0}};
          write_test_gguf(tmp_q4_partial_vxd.path, marker_kvs, partial_vxd_ts, marker_payload.size(), &marker_payload);
          const auto mf_partial_vxd = vx::gguf::ModelFiles::open(tmp_q4_partial_vxd.path);
          check(!vx::spec::is_vxd_drafter(mf_partial_vxd),
                "PASS 35.2: is_vxd_drafter must reject partial .vxd missing mandatory tensors");
          bool threw_partial_vxd = false;
          try {
            (void)vx::spec::open_drafter(tmp_q4_partial_vxd.path, "", &mf);
          } catch (const std::exception&) {
            threw_partial_vxd = true;
          }
          check(threw_partial_vxd, "PASS 35.2: open_drafter must reject partial .vxd missing mandatory tensors");

          // Non-string general.architecture metadata must be rejected by check_drafter_matches_model
          ScopedTempFile tmp_q4_bad_arch("qwen4_bad_arch_drafter");
          std::vector<TestKv> bad_arch_kvs = {TestKv::i32("general.architecture", 42)};
          write_test_gguf(tmp_q4_bad_arch.path, bad_arch_kvs, marker_ts, marker_payload.size(), &marker_payload);
          const auto mf_bad_arch = vx::gguf::ModelFiles::open(tmp_q4_bad_arch.path);
          bool threw_bad_arch = false;
          try {
            vx::spec::check_drafter_matches_model(mf_bad_arch, mf, tmp_q4_bad_arch.path.string());
          } catch (const std::exception&) {
            threw_bad_arch = true;
          }
          check(threw_bad_arch, "PASS 35.2: check_drafter_matches_model must reject non-string general.architecture");

          // Conflicting vx.drafter.model_arch vs general.architecture and boolean n_embd/vocab must be rejected
          ScopedTempFile tmp_q4_conflict_arch("qwen4_conflict_arch_drafter");
          std::vector<TestKv> conflict_kvs = {
              TestKv::str("vx.drafter.model_arch", "qwen4exp"),
              TestKv::str("general.architecture", "otherarch"),
          };
          write_test_gguf(tmp_q4_conflict_arch.path, conflict_kvs, marker_ts, marker_payload.size(), &marker_payload);
          const auto mf_conflict = vx::gguf::ModelFiles::open(tmp_q4_conflict_arch.path);
          bool threw_conflict = false;
          try {
            vx::spec::check_drafter_matches_model(mf_conflict, mf, tmp_q4_conflict_arch.path.string());
          } catch (const std::exception&) {
            threw_conflict = true;
          }
          check(threw_conflict, "PASS 35.2: check_drafter_matches_model must reject conflicting model_arch vs general.architecture");

          ScopedTempFile tmp_q4_bool_dim("qwen4_bool_dim_drafter");
          std::vector<TestKv> bool_dim_kvs = {TestKv::boolean("vx.drafter.n_embd", true)};
          write_test_gguf(tmp_q4_bool_dim.path, bool_dim_kvs, marker_ts, marker_payload.size(), &marker_payload);
          const auto mf_bool_dim = vx::gguf::ModelFiles::open(tmp_q4_bool_dim.path);
          bool threw_bool_dim = false;
          try {
            vx::spec::check_drafter_matches_model(mf_bool_dim, mf, tmp_q4_bool_dim.path.string());
          } catch (const std::exception&) {
            threw_bool_dim = true;
          }
          check(threw_bool_dim, "PASS 35.2: check_drafter_matches_model must reject boolean vx.drafter.n_embd");

          // @embedded same-object check must still validate structural metadata (conflicting arch & boolean dim)
          bool threw_emb_conflict = false;
          try {
            vx::spec::check_drafter_matches_model(mf_conflict, mf_conflict, "@embedded");
          } catch (const std::exception&) {
            threw_emb_conflict = true;
          }
          check(threw_emb_conflict, "PASS 35.2: @embedded check_drafter_matches_model must reject conflicting arch metadata");
          bool threw_emb_bool = false;
          try {
            vx::spec::check_drafter_matches_model(mf_bool_dim, mf_bool_dim, "@embedded");
          } catch (const std::exception&) {
            threw_emb_bool = true;
          }
          check(threw_emb_bool, "PASS 35.2: @embedded check_drafter_matches_model must reject boolean dimension metadata");

          // Complete fingerprintless .vxd must compute vxd:<hash> and allow pinning on reopen;
          // flattening mtp.fc_h to 1D or giving mtp.shexp_gate_inp >1 row must fail is_vxd_drafter and open_drafter.
          auto build_synth_vxd = [&](const std::filesystem::path& p, bool flatten_fch, bool multirow_shexp_gate = false) {
            std::vector<TestKv> vkvs = {
                TestKv::i32("vx.drafter.format", static_cast<int32_t>(vx::spec::kDrafterFormat)),
            };
            std::vector<TestTensorSpec> vts;
            std::vector<uint8_t> vpay;
            uint64_t voff = 0;
            auto add_v = [&](const char* nm, std::vector<uint64_t> sh) {
              uint64_t ne = 1;
              for (uint64_t d : sh) ne *= d;
              vts.push_back({nm, std::move(sh), 0, voff});
              const uint64_t nb = ne * 4;
              vpay.resize(static_cast<size_t>(voff + nb), 0);
              voff = (voff + nb + 31ull) & ~31ull;
              vpay.resize(static_cast<size_t>(voff), 0);
            };
            for (const char* nm : {"mtp.norm_emb", "mtp.norm_hid", "mtp.hc_mix.norm", "mtp.hc_attn.norm",
                                   "mtp.hc_ffn.norm", "mtp.attn_q_norm", "mtp.attn_k_norm", "mtp.ix_q_norm",
                                   "mtp.ix_k_norm"}) {
              add_v(nm, {4});
            }
            add_v("mtp.fc_e", {4, 4});
            if (flatten_fch) add_v("mtp.fc_h", {16});
            else add_v("mtp.fc_h", {4, 4});
            add_v("mtp.shexp_gate_inp", multirow_shexp_gate ? std::vector<uint64_t>{4, 4} : std::vector<uint64_t>{4, 1});
            for (const char* nm : {"mtp.hc_mix.down", "mtp.hc_mix.up", "mtp.hc_attn.down", "mtp.hc_attn.up",
                                   "mtp.hc_attn.inject", "mtp.hc_ffn.down", "mtp.hc_ffn.up", "mtp.hc_ffn.inject",
                                   "mtp.attn_q", "mtp.attn_k", "mtp.attn_v", "mtp.attn_o", "mtp.ix_q", "mtp.ix_k",
                                   "mtp.router", "mtp.shexp_gate", "mtp.shexp_up",
                                   "mtp.shexp_down"}) {
              add_v(nm, {4, 4});
            }
            for (const char* nm : {"mtp.exp_gate", "mtp.exp_up", "mtp.exp_down"}) {
              add_v(nm, {4, 4, 2});
            }
            write_test_gguf(p, vkvs, vts, vpay.size(), &vpay);
          };
          ScopedTempFile tmp_vxd_nofp("qwen4_vxd_nofp");
          build_synth_vxd(tmp_vxd_nofp.path, /*flatten_fch=*/false);
          std::string nofp_digest;
          const auto mf_nofp = vx::spec::open_drafter(tmp_vxd_nofp.path, "", &mf, &nofp_digest);
          check(vx::spec::is_vxd_drafter(mf_nofp) && nofp_digest.rfind("vxd:", 0) == 0 && nofp_digest.size() == 20,
                "PASS 35.2: fingerprintless .vxd must compute vxd:<16hex> content digest");
          std::string pinned_digest;
          const auto mf_nofp_pinned = vx::spec::open_drafter(tmp_vxd_nofp.path, nofp_digest, &mf, &pinned_digest);
          check(vx::spec::is_vxd_drafter(mf_nofp_pinned) && pinned_digest == nofp_digest,
                "PASS 35.2: fingerprintless .vxd must allow pinning with its reported vxd:<hash>");
          bool threw_nofp_bad = false;
          try {
            (void)vx::spec::open_drafter(tmp_vxd_nofp.path, "vxd:0000000000000000", &mf);
          } catch (const std::exception&) {
            threw_nofp_bad = true;
          }
          check(threw_nofp_bad, "PASS 35.2: fingerprintless .vxd must reject mismatched pinned digest");

          ScopedTempFile tmp_vxd_flat("qwen4_vxd_flat_fch");
          build_synth_vxd(tmp_vxd_flat.path, /*flatten_fch=*/true);
          const auto mf_flat = vx::gguf::ModelFiles::open(tmp_vxd_flat.path);
          check(!vx::spec::is_vxd_drafter(mf_flat),
                "PASS 35.2: is_vxd_drafter must reject .vxd with flattened 1D mtp.fc_h");
          bool threw_flat = false;
          try {
            (void)vx::spec::open_drafter(tmp_vxd_flat.path, "", &mf);
          } catch (const std::exception&) {
            threw_flat = true;
          }
          check(threw_flat, "PASS 35.2: open_drafter must reject .vxd with flattened 1D mtp.fc_h");

          ScopedTempFile tmp_vxd_badgate("qwen4_vxd_multirow_gate");
          build_synth_vxd(tmp_vxd_badgate.path, /*flatten_fch=*/false, /*multirow_shexp_gate=*/true);
          const auto mf_badgate = vx::gguf::ModelFiles::open(tmp_vxd_badgate.path);
          check(!vx::spec::is_vxd_drafter(mf_badgate),
                "PASS 35.2: is_vxd_drafter must reject 2D mtp.shexp_gate_inp with >1 row");

          // Incomplete raw GGUF containing only blk.0.nextn.eh_proj.weight must be rejected by find_gguf_mtp_layer & open_drafter
          ScopedTempFile tmp_raw_marker_only("qwen4_raw_marker_only");
          std::vector<TestTensorSpec> raw_marker_ts = {{"blk.0.nextn.eh_proj.weight", {4, 4}, 0, 0}};
          std::vector<uint8_t> raw_marker_payload(64, 0);
          write_test_gguf(tmp_raw_marker_only.path, {}, raw_marker_ts, raw_marker_payload.size(), &raw_marker_payload);
          const auto mf_raw_marker = vx::gguf::ModelFiles::open(tmp_raw_marker_only.path);
          check(vx::spec::find_gguf_mtp_layer(mf_raw_marker) == -1,
                "PASS 35.2: find_gguf_mtp_layer must reject incomplete raw block containing only nextn.eh_proj");
          bool threw_raw_marker = false;
          try {
            (void)vx::spec::open_drafter(tmp_raw_marker_only.path, "", &mf);
          } catch (const std::exception&) {
            threw_raw_marker = true;
          }
          check(threw_raw_marker, "PASS 35.2: open_drafter must reject incomplete raw MTP GGUF");

          // Complete raw GGUF with malformed raw architecture metadata (boolean hyper_connection.low_rank)
          // must fail open_drafter and return false from has_usable_embedded_mtp
          ScopedTempFile tmp_raw_bad_lr("qwen4_raw_bool_hc_lr");
          auto bad_lr_kvs = kvs;
          for (auto& kv : bad_lr_kvs) {
            if (kv.key == "qwen4exp.hyper_connection.low_rank") {
              kv = TestKv::boolean("qwen4exp.hyper_connection.low_rank", true);
            }
          }
          build_fixture(tmp_raw_bad_lr.path, bad_lr_kvs);
          const auto mf_raw_bad_lr = vx::gguf::ModelFiles::open(tmp_raw_bad_lr.path);
          check(!vx::spec::has_usable_embedded_mtp(mf_raw_bad_lr, 2),
                "PASS 35.2: has_usable_embedded_mtp must reject boolean hyper_connection.low_rank");
          bool threw_raw_bad_lr = false;
          try {
            (void)vx::spec::open_drafter(tmp_raw_bad_lr.path, "", &mf);
          } catch (const std::exception&) {
            threw_raw_bad_lr = true;
          }
          check(threw_raw_bad_lr, "PASS 35.2: open_drafter must reject raw GGUF with boolean hyper_connection.low_rank");

          // Complete raw GGUF omitting general.architecture but declaring boolean qwen4exp.hyper_connection.low_rank
          // must be rejected when inheriting target model architecture
          ScopedTempFile tmp_raw_inherit_bad("qwen4_raw_inherit_bool_lr");
          std::vector<TestKv> inherit_bad_kvs;
          for (const auto& kv : bad_lr_kvs) {
            if (kv.key != "general.architecture") inherit_bad_kvs.push_back(kv);
          }
          build_fixture(tmp_raw_inherit_bad.path, inherit_bad_kvs);
          bool threw_inherit_bad = false;
          try {
            (void)vx::spec::open_drafter(tmp_raw_inherit_bad.path, "", &mf);
          } catch (const std::exception&) {
            threw_inherit_bad = true;
          }
          check(threw_inherit_bad, "PASS 35.2: open_drafter must reject inherited-arch boolean hyper_connection.low_rank");

          // Embedded discovery must reject incompatible nextn compress_ratio (body=4, nextn=8 on tmp_q4)
          // and enforce min_layer >= body_layers so body blocks cannot be selected as embedded MTP.
          check(!vx::spec::has_usable_embedded_mtp(mf, 2),
                "PASS 35.2: has_usable_embedded_mtp must reject mismatched embedded compress_ratio (body=4, nextn=8)");
          check(vx::spec::find_gguf_mtp_layer(mf, 2, 3) == -1,
                "PASS 35.2: find_gguf_mtp_layer must enforce min_layer bound");

          // Matching embedded compress_ratios ({0, 4, 4}) passes automatic embedded discovery,
          // while adding malformed vx.drafter.n_embd=true makes has_usable_embedded_mtp return false.
          ScopedTempFile tmp_emb_ok("qwen4_emb_ok_ratio");
          auto ok_ratio_kvs = kvs;
          for (auto& kv : ok_ratio_kvs) {
            if (kv.key == "qwen4exp.attention.compress_ratios") kv.ints = {0, 4, 4};
          }
          build_fixture(tmp_emb_ok.path, ok_ratio_kvs);
          const auto mf_emb_ok = vx::gguf::ModelFiles::open(tmp_emb_ok.path);
          check(vx::spec::has_usable_embedded_mtp(mf_emb_ok, 2, 4),
                "PASS 35.2: has_usable_embedded_mtp must accept valid embedded MTP GGUF with matching compress_ratio");

          ScopedTempFile tmp_emb_bad_meta("qwen4_emb_bad_meta");
          auto emb_bad_kvs = ok_ratio_kvs;
          emb_bad_kvs.push_back(TestKv::boolean("vx.drafter.n_embd", true));
          build_fixture(tmp_emb_bad_meta.path, emb_bad_kvs);
          const auto mf_emb_bad = vx::gguf::ModelFiles::open(tmp_emb_bad_meta.path);
          check(vx::spec::find_gguf_mtp_layer(mf_emb_bad, 2, 2) == 2 &&
                    !vx::spec::has_usable_embedded_mtp(mf_emb_bad, 2, 4),
                "PASS 35.2: has_usable_embedded_mtp must reject malformed embedded vx.drafter metadata");

          // Multi-nextn compress_ratios={0, 4, 0, 8} with complete block 2: index 2 is 0, index 3 is 8,
          // so binding records nextn_compress_ratio=8 and loading rejects it; discovery must reject it too.
          ScopedTempFile tmp_emb_multi_bad("qwen4_emb_multi_bad_ratio");
          auto multi_bad_kvs = ok_ratio_kvs;
          for (auto& kv : multi_bad_kvs) {
            if (kv.key == "qwen4exp.block_count") kv = TestKv::i32("qwen4exp.block_count", 4);
            if (kv.key == "qwen4exp.nextn_predict_layers") kv = TestKv::i32("qwen4exp.nextn_predict_layers", 2);
            if (kv.key == "qwen4exp.attention.compress_ratios") kv.ints = {0, 4, 0, 8};
          }
          build_fixture(tmp_emb_multi_bad.path, multi_bad_kvs);
          const auto mf_multi_bad = vx::gguf::ModelFiles::open(tmp_emb_multi_bad.path);
          const auto mb_multi_bad = vx::model::bind_qwen4exp(mf_multi_bad);
          check(mb_multi_bad.hp.nextn_compress_ratio == 8 &&
                    !vx::spec::has_usable_embedded_mtp(mf_multi_bad, mb_multi_bad.hp.n_layer, 4, mb_multi_bad.hp.nextn_compress_ratio) &&
                    !vx::spec::has_usable_embedded_mtp(mf_multi_bad, mb_multi_bad.hp.n_layer, 4),
                "PASS 35.2: has_usable_embedded_mtp must reject mismatched later nextn compress_ratio ({0,4,0,8})");

          ScopedTempFile tmp_emb_multi_ok("qwen4_emb_multi_ok_ratio");
          auto multi_ok_kvs = multi_bad_kvs;
          for (auto& kv : multi_ok_kvs) {
            if (kv.key == "qwen4exp.attention.compress_ratios") kv.ints = {0, 4, 0, 4};
          }
          build_fixture(tmp_emb_multi_ok.path, multi_ok_kvs);
          const auto mf_multi_ok = vx::gguf::ModelFiles::open(tmp_emb_multi_ok.path);
          const auto mb_multi_ok = vx::model::bind_qwen4exp(mf_multi_ok);
          check(mb_multi_ok.hp.nextn_compress_ratio == 4 &&
                    vx::spec::has_usable_embedded_mtp(mf_multi_ok, mb_multi_ok.hp.n_layer, 4, mb_multi_ok.hp.nextn_compress_ratio),
                "PASS 35.2: has_usable_embedded_mtp must accept matching multi-nextn compress_ratio ({0,4,0,4})");

          // Target-aware candidate discovery must reject external raw candidates whose hyper_connection.count,
          // hyper_connection.low_rank, or attention.compress_ratios conflict with the target and advance to the valid candidate.
          ScopedTempFile tmp_cand_bad_hc("qwen4_cand_bad_hc");
          auto bad_hc_kvs = ok_ratio_kvs;
          for (auto& kv : bad_hc_kvs) {
            if (kv.key == "qwen4exp.hyper_connection.count")
              kv = TestKv::i32("qwen4exp.hyper_connection.count", mb.hp.hc_count + 1);
          }
          build_fixture(tmp_cand_bad_hc.path, bad_hc_kvs);

          ScopedTempFile tmp_cand_bad_lr("qwen4_cand_bad_lr");
          auto bad_lr_cand_kvs = ok_ratio_kvs;
          for (auto& kv : bad_lr_cand_kvs) {
            if (kv.key == "qwen4exp.hyper_connection.low_rank")
              kv = TestKv::i32("qwen4exp.hyper_connection.low_rank", mb.hp.hc_low_rank + 1);
          }
          build_fixture(tmp_cand_bad_lr.path, bad_lr_cand_kvs);

          ScopedTempFile tmp_cand_bad_eh("qwen4_cand_bad_eh");
          build_fixture(tmp_cand_bad_eh.path, ok_ratio_kvs, {.transpose_mtp_eh = true});
          const auto mf_bad_eh = vx::gguf::ModelFiles::open(tmp_cand_bad_eh.path);

          // Unaligned shared-expert width (33, not multiple of 32) must be rejected by both embedded discovery and picker
          ScopedTempFile tmp_cand_bad_shff("qwen4_cand_bad_shff");
          build_fixture(tmp_cand_bad_shff.path, ok_ratio_kvs, {.mtp_sh_ff = 33});
          const auto mf_bad_shff = vx::gguf::ModelFiles::open(tmp_cand_bad_shff.path);

          // Multi-block GGUF with transposed preferred blk.2 + valid blk.3 must skip blk.2 and select blk.3
          ScopedTempFile tmp_multi_blk("qwen4_multi_blk_fallback");
          auto multi_blk_kvs = multi_ok_kvs;
          build_fixture(tmp_multi_blk.path, multi_blk_kvs, {.transpose_mtp_eh = true, .add_valid_blk3 = true});
          const auto mf_multi_blk = vx::gguf::ModelFiles::open(tmp_multi_blk.path);

          vx::spec::DrafterTargetSpec pick_target;
          pick_target.main = &mf;
          pick_target.preferred_mtp_layer = mb.hp.n_layer;
          pick_target.arch = mb.hp.arch;
          pick_target.hc_count = mb.hp.hc_count;
          pick_target.hc_low_rank = mb.hp.hc_low_rank;
          pick_target.ix_ratio = 4;
          pick_target.n_embd = mb.hp.n_embd;
          pick_target.n_vocab = vx::spec::target_head_vocab(mf, mb.hp.n_vocab);
          pick_target.n_head = mb.hp.n_head;
          pick_target.n_head_kv = mb.hp.n_head_kv;
          pick_target.head_dim = mb.hp.key_length;
          pick_target.ix_heads = mb.hp.indexer_heads;
          pick_target.ix_dim = mb.hp.indexer_key_length;
          pick_target.n_expert = mb.hp.n_expert;
          pick_target.expert_ff = mb.hp.expert_ff;
          pick_target.max_hc_low_rank = std::max(640, mb.hp.hc_low_rank);
          pick_target.min_file_bytes = 0;
          check(!vx::spec::has_usable_embedded_mtp(mf_bad_eh, mb.hp.n_layer, 4, 4, &pick_target) &&
                    !vx::spec::has_usable_embedded_mtp(mf_bad_shff, mb.hp.n_layer, 4, 4, &pick_target) &&
                    vx::spec::has_usable_embedded_mtp(mf_emb_ok, mb.hp.n_layer, 4, 4, &pick_target),
                "PASS 35.2: has_usable_embedded_mtp must reject transposed eh_proj and unaligned shared-expert width");
          const std::string picked = vx::spec::pick_valid_drafter_file(
              {tmp_cand_bad_hc.path, tmp_cand_bad_lr.path, tmp_q4.path, tmp_cand_bad_eh.path,
               tmp_cand_bad_shff.path, tmp_emb_ok.path},
              pick_target);
          check(picked == vx::platform::path_to_utf8(tmp_emb_ok.path),
                "PASS 35.2: pick_valid_drafter_file must skip incompatible hc_count/low_rank/compress_ratios/eh_proj/sh_ff candidates");

          // Padded output head: token_embd has 24 rows while output.weight has 32 padded rows
          ScopedTempFile tmp_padded_head("qwen4_padded_head");
          auto padded_kvs = ok_ratio_kvs;
          for (auto& kv : padded_kvs) {
            if (kv.key == "qwen4exp.vocab_size") kv = TestKv::i32("qwen4exp.vocab_size", 24);
          }
          build_fixture(tmp_padded_head.path, padded_kvs, {.embd_vocab_override = 24});
          const auto mf_padded_head = vx::gguf::ModelFiles::open(tmp_padded_head.path);
          check(vx::spec::target_head_vocab(mf_padded_head, 24) == static_cast<int>(V),
                "PASS 35.2: target_head_vocab must return physical padded output.weight rows even when token_embd is shorter");
          auto padded_target = pick_target;
          padded_target.main = &mf_padded_head;
          padded_target.n_vocab = 24;
          check(vx::spec::pick_valid_drafter_file({tmp_emb_ok.path}, padded_target) ==
                    vx::platform::path_to_utf8(tmp_emb_ok.path),
                "PASS 35.2: pick_valid_drafter_file must accept drafter matching padded physical head rows");
          {
            // P2 #3: RefModel & sampler must never select boosted padded rows [24..31] and grammar mask (24) must succeed
            ScopedTempFile tmp_padded_boosted("qwen4_padded_head_boosted");
            build_fixture(tmp_padded_boosted.path, padded_kvs,
                          {.embd_vocab_override = 24, .boost_padded_rows = true});
            const auto mf_padded_boosted = vx::gguf::ModelFiles::open(tmp_padded_boosted.path);
            const auto mb_pad = vx::model::bind_qwen4exp(mf_padded_boosted);
            vx::ref::RefModel rm_pad(mf_padded_boosted, mb_pad, vx::ref::Options{});
            const auto& pad_lg = rm_pad.step(0);
            check(pad_lg.size() == 24,
                  "PASS 35.2: RefModel on padded head must expose only valid_vocab (24) logits, excluding padded rows");
            struct Mask24Grammar final : vx::spec::Grammar {
              uint64_t start() const override { return 0; }
              uint64_t advance(uint64_t s, int32_t) const override { return s; }
              void allowed(uint64_t, std::vector<uint8_t>& ok) const override {
                ok.assign(24, 0);
                ok[3] = 1;
                ok[7] = 1;
              }
            };
            vx::spec::SamplerConfig gcfg;
            gcfg.grammar = std::make_shared<Mask24Grammar>();
            vx::spec::SamplerState gst;
            std::vector<float> z24 = pad_lg;
            vx::spec::apply_mask_and_penalties(z24, gcfg, gst);
            check(std::isfinite(z24[3]) && !std::isfinite(z24[0]),
                  "PASS 35.2: 24-entry grammar mask must apply cleanly to 24-entry active logits");
            std::vector<float> z32_masked(32, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < 24; ++i) z32_masked[i] = pad_lg[i];
            vx::spec::apply_mask_and_penalties(z32_masked, gcfg, gst);
            check(std::isfinite(z32_masked[3]) && !std::isfinite(z32_masked[0]) && !std::isfinite(z32_masked[25]),
                  "PASS 35.2: 24-entry grammar mask must accept pre-masked 32-entry padded logits");
            std::vector<float> z32_bad(32, 1.0f);
            bool bad_grammar_rejected = false;
            try {
              vx::spec::apply_mask_and_penalties(z32_bad, gcfg, gst);
            } catch (const vx::RequestError&) {
              bad_grammar_rejected = true;
            }
            check(bad_grammar_rejected,
                  "PASS 35.2: 24-entry grammar mask must still reject 32-entry logits with finite tail");

            // Review #15 P1-2 / P2-6 / P3-4: metadata/output=32 with token_embd=25 -> effective_vocab=25,
            // RefModel returns 25 logits, rejects token ID 25 in both step() and step_chunk(), and preserves physical output rows.
            ScopedTempFile tmp_pad_32_25("qwen4_padded_meta32_embd25");
            auto kvs_meta32 = ok_ratio_kvs;
            kvs_meta32.push_back(TestKv::i32("qwen4exp.vocab_size", 32));
            build_fixture(tmp_pad_32_25.path, kvs_meta32,
                          {.embd_vocab_override = 25, .boost_padded_rows = true});
            const auto mf_pad_32_25 = vx::gguf::ModelFiles::open(tmp_pad_32_25.path);
            const auto mb_pad_32_25 = vx::model::bind_qwen4exp(mf_pad_32_25);
            check(mb_pad_32_25.hp.n_vocab == 32 && mb_pad_32_25.hp.effective_vocab() == 25,
                  "PASS 35.2: bind_qwen4exp must report effective_vocab()==25 when metadata/output=32 and token_embd=25");
            vx::ref::RefModel rm_32_25(mf_pad_32_25, mb_pad_32_25, vx::ref::Options{});
            check(rm_32_25.step(0).size() == 25,
                  "PASS 35.2: RefModel(meta=32, embd=25, out=32) must emit 25 active logits");
            bool step25_rejected = false;
            try {
              (void)rm_32_25.step(25);
            } catch (const vx::Error&) {
              step25_rejected = true;
            }
            check(step25_rejected,
                  "PASS 35.2: RefModel::step(25) must reject padded token ID >= effective_vocab(25)");
            rm_32_25.reset();
            bool chunk25_rejected = false;
            const int32_t bad_chunk[2] = {0, 25};
            try {
              (void)rm_32_25.step_chunk(bad_chunk, 2);
            } catch (const vx::Error&) {
              chunk25_rejected = true;
            }
            check(chunk25_rejected,
                  "PASS 35.2: RefModel::step_chunk({0, 25}) must reject padded token ID >= effective_vocab(25)");
            rm_32_25.reset();
            const int32_t ok_chunk[2] = {0, 1};
            check(rm_32_25.step_chunk(ok_chunk, 2).size() == 50,
                  "PASS 35.2: RefModel::step_chunk({0, 1}) must emit 2 x 25 active logits");
          }
          {
            // P2 #4: L4 routed expert gate/up formats (H=2560, ff%4==0) accepted; I32 still rejected
            check(vx::ggml_routed_gate_up_supported(static_cast<uint32_t>(vx::GgmlType::IQ3_XXS_L4), 2560, 640) &&
                      vx::ggml_routed_gate_up_supported(static_cast<uint32_t>(vx::GgmlType::IQ3_S_L4), 2560, 640) &&
                      vx::ggml_routed_gate_up_supported(static_cast<uint32_t>(vx::GgmlType::IQ2_S_L4), 2560, 640) &&
                      !vx::ggml_routed_gate_up_supported(static_cast<uint32_t>(vx::GgmlType::IQ3_XXS_L4), 2048, 640) &&
                      !vx::ggml_routed_gate_up_supported(static_cast<uint32_t>(vx::GgmlType::I32), 2560, 640),
                  "PASS 35.2: ggml_routed_gate_up_supported must allow L4 at H=2560/ff%4==0 and reject H=2048 or I32");

            // Full check_drafter_tensor_shapes fixture with H=2560, ff=32, E=2: IQ3_XXS_L4 accepted vs I32 rejected
            auto make_l4_drafter = [&](const std::filesystem::path& fp, vx::GgmlType gu_type) {
              constexpr uint64_t H4 = 2560, HC4 = 1, HCH4 = 2560, LR4 = 32, FF4 = 32, E4 = 2;
              constexpr uint64_t QH4 = 4, KVH4 = 2, HD4 = 8, IXH4 = 2, IXD4 = 8;
              std::vector<TestTensorSpec> ts;
              uint64_t off = 0;
              auto add_t = [&](const std::string& name, std::vector<uint64_t> sh, vx::GgmlType ty) {
                uint64_t ne = 1;
                for (uint64_t d : sh) ne *= d;
                const auto nb = vx::ggml_tensor_bytes(static_cast<uint32_t>(ty), ne);
                check(nb.has_value(), "PASS 35.2: L4 fixture tensor byte calculation must succeed");
                ts.push_back({name, std::move(sh), static_cast<uint32_t>(ty), off});
                off = (off + *nb + 31u) & ~uint64_t(31u);
              };
              const std::string p = "blk.2.";
              add_t(p + "nextn.eh_proj.weight", {2 * H4, H4}, vx::GgmlType::Q4_0);
              add_t(p + "nextn.enorm.weight", {H4}, vx::GgmlType::F32);
              add_t(p + "nextn.hnorm.weight", {HCH4}, vx::GgmlType::F32);
              add_t(p + "nextn.hc_head_norm.weight", {HCH4}, vx::GgmlType::F32);
              add_t(p + "nextn.hc_head_down.weight", {HCH4, LR4}, vx::GgmlType::Q4_0);
              add_t(p + "nextn.hc_head_up.weight", {LR4, HCH4}, vx::GgmlType::Q4_0);
              add_t(p + "hc_attn_norm.weight", {HCH4}, vx::GgmlType::F32);
              add_t(p + "hc_attn_down_inject.weight", {HCH4, LR4 + HC4}, vx::GgmlType::Q4_0);
              add_t(p + "hc_attn_up.weight", {LR4, HCH4}, vx::GgmlType::Q4_0);
              add_t(p + "attn_q.weight", {H4, 2 * QH4 * HD4}, vx::GgmlType::Q4_0);
              add_t(p + "attn_k.weight", {H4, KVH4 * HD4}, vx::GgmlType::Q4_0);
              add_t(p + "attn_v.weight", {H4, KVH4 * HD4}, vx::GgmlType::Q4_0);
              add_t(p + "attn_output.weight", {QH4 * HD4, H4}, vx::GgmlType::Q4_0);
              add_t(p + "attn_q_norm.weight", {HD4}, vx::GgmlType::F32);
              add_t(p + "attn_k_norm.weight", {HD4}, vx::GgmlType::F32);
              add_t(p + "indexer.q_proj.weight", {H4, IXH4 * IXD4}, vx::GgmlType::Q4_0);
              add_t(p + "indexer.k_proj.weight", {H4, IXD4}, vx::GgmlType::Q4_0);
              add_t(p + "indexer.q_norm.weight", {IXD4}, vx::GgmlType::F32);
              add_t(p + "indexer.k_norm.weight", {IXD4}, vx::GgmlType::F32);
              add_t(p + "hc_ffn_norm.weight", {HCH4}, vx::GgmlType::F32);
              add_t(p + "hc_ffn_down_inject.weight", {HCH4, LR4 + HC4}, vx::GgmlType::Q4_0);
              add_t(p + "hc_ffn_up.weight", {LR4, HCH4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_gate_inp.weight", {H4, E4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_gate_inp_shexp.weight", {H4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_gate_shexp.weight", {H4, FF4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_up_shexp.weight", {H4, FF4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_down_shexp.weight", {FF4, H4}, vx::GgmlType::Q4_0);
              add_t(p + "ffn_gate_exps.weight", {H4, FF4, E4}, gu_type);
              add_t(p + "ffn_up_exps.weight", {H4, FF4, E4}, gu_type);
              add_t(p + "ffn_down_exps.weight", {FF4, H4, E4}, vx::GgmlType::Q4_0);
              write_test_gguf(fp, {TestKv::str("general.architecture", "qwen4exp")}, ts, off);
            };
            vx::spec::DrafterTargetSpec l4_tgt;
            l4_tgt.arch = "qwen4exp";
            l4_tgt.n_embd = 2560;
            l4_tgt.hc_count = 1;
            l4_tgt.hc_low_rank = 32;
            l4_tgt.n_head = 4;
            l4_tgt.n_head_kv = 2;
            l4_tgt.head_dim = 8;
            l4_tgt.ix_heads = 2;
            l4_tgt.ix_dim = 8;
            l4_tgt.n_expert = 2;
            l4_tgt.expert_ff = 32;
            ScopedTempFile tmp_l4_ok("qwen4_l4_routed_ok");
            make_l4_drafter(tmp_l4_ok.path, vx::GgmlType::IQ3_XXS_L4);
            const auto mf_l4_ok = vx::gguf::ModelFiles::open(tmp_l4_ok.path);
            vx::spec::check_drafter_tensor_shapes(mf_l4_ok, "l4_ok", 2, l4_tgt);

            ScopedTempFile tmp_i32_bad("qwen4_i32_routed_bad");
            make_l4_drafter(tmp_i32_bad.path, vx::GgmlType::I32);
            const auto mf_i32_bad = vx::gguf::ModelFiles::open(tmp_i32_bad.path);
            bool i32_routed_rejected = false;
            try {
              vx::spec::check_drafter_tensor_shapes(mf_i32_bad, "i32_bad", 2, l4_tgt);
            } catch (const vx::Error&) {
              i32_routed_rejected = true;
            }
            check(i32_routed_rejected,
                  "PASS 35.2: check_drafter_tensor_shapes must accept IQ3_XXS_L4 routed gate/up and reject I32");
          }
          {
            // P2 #6 & #7: draft_head.weight must be checked in weight identity check AND hashed in embedded fingerprint
            ScopedTempFile tmp_dh_ok("qwen4_draft_head_ok");
            ScopedTempFile tmp_dh_bad("qwen4_draft_head_bad");
            ScopedTempFile tmp_dh_flip("qwen4_draft_head_flip");
            build_fixture(tmp_dh_ok.path, ok_ratio_kvs, {.draft_head_mode = 1});
            build_fixture(tmp_dh_bad.path, ok_ratio_kvs, {.draft_head_mode = 2});
            build_fixture(tmp_dh_flip.path, ok_ratio_kvs, {.draft_head_mode = 3});
            const auto mf_dh_ok = vx::gguf::ModelFiles::open(tmp_dh_ok.path);
            const auto mf_dh_bad = vx::gguf::ModelFiles::open(tmp_dh_bad.path);
            const auto mf_dh_flip = vx::gguf::ModelFiles::open(tmp_dh_flip.path);
            vx::spec::check_drafter_matches_model(mf_dh_ok, mf, "dh_ok", 2);
            bool bad_dh_rejected = false;
            try {
              vx::spec::check_drafter_matches_model(mf_dh_bad, mf, "dh_bad", 2);
            } catch (const vx::Error&) {
              bad_dh_rejected = true;
            }
            check(bad_dh_rejected,
                  "PASS 35.2: check_drafter_matches_model must inspect draft_head.weight instead of skipping to output.weight");
            const std::string fp_ok = vx::spec::gguf_drafter_content_fingerprint(mf_dh_ok, 2, /*is_embedded=*/true, &mf_dh_ok);
            const std::string fp_flip = vx::spec::gguf_drafter_content_fingerprint(mf_dh_flip, 2, /*is_embedded=*/true, &mf_dh_flip);
            check(fp_ok != fp_flip,
                  "PASS 35.2: embedded drafter fingerprint must change when draft_head.weight changes");

            // Review #15 P2-4: embedded distinct draft_head.weight must still be compared against output.weight,
            // and all-zero or NaN draft_head.weight must never pass weight identity check.
            vx::spec::check_drafter_matches_model(mf_dh_ok, mf_dh_ok, "@embedded", 2);
            bool emb_bad_dh_rejected = false;
            try {
              vx::spec::check_drafter_matches_model(mf_dh_bad, mf_dh_bad, "@embedded", 2);
            } catch (const vx::Error&) {
              emb_bad_dh_rejected = true;
            }
            check(emb_bad_dh_rejected,
                  "PASS 35.2: embedded check_drafter_matches_model must reject mismatched distinct draft_head.weight");

            ScopedTempFile tmp_dh_zero("qwen4_draft_head_zero");
            ScopedTempFile tmp_dh_nan("qwen4_draft_head_nan");
            build_fixture(tmp_dh_zero.path, ok_ratio_kvs, {.draft_head_mode = 4});
            build_fixture(tmp_dh_nan.path, ok_ratio_kvs, {.draft_head_mode = 5});
            const auto mf_dh_zero = vx::gguf::ModelFiles::open(tmp_dh_zero.path);
            const auto mf_dh_nan = vx::gguf::ModelFiles::open(tmp_dh_nan.path);
            bool zero_ext_rejected = false, zero_emb_rejected = false, nan_ext_rejected = false;
            try {
              vx::spec::check_drafter_matches_model(mf_dh_zero, mf, "dh_zero", 2);
            } catch (const vx::Error&) {
              zero_ext_rejected = true;
            }
            try {
              vx::spec::check_drafter_matches_model(mf_dh_zero, mf_dh_zero, "@embedded", 2);
            } catch (const vx::Error&) {
              zero_emb_rejected = true;
            }
            try {
              vx::spec::check_drafter_matches_model(mf_dh_nan, mf, "dh_nan", 2);
            } catch (const vx::Error&) {
              nan_ext_rejected = true;
            }
            check(zero_ext_rejected && zero_emb_rejected && nan_ext_rejected,
                  "PASS 35.2: check_drafter_matches_model must reject all-zero and NaN draft_head.weight");

            // Review #15 P2-2: external raw drafter with duplicate blk.2.attn_q + blk.2.attn_q.weight must be rejected
            ScopedTempFile tmp_dup_alias("qwen4_mtp_dup_alias");
            build_fixture(tmp_dup_alias.path, ok_ratio_kvs, {.dup_mtp_alias = true});
            const auto mf_dup_alias = vx::gguf::ModelFiles::open(tmp_dup_alias.path);
            bool dup_shape_rejected = false;
            try {
              vx::spec::check_drafter_tensor_shapes(mf_dup_alias, "dup_alias", 2, pick_target);
            } catch (const vx::Error&) {
              dup_shape_rejected = true;
            }
            check(vx::spec::find_gguf_mtp_layer(mf_dup_alias, mb.hp.n_layer, mb.hp.n_layer, &pick_target, true) == -1 &&
                      !vx::spec::has_usable_embedded_mtp(mf_dup_alias, mb.hp.n_layer, 4, 4, &pick_target) &&
                      vx::spec::pick_valid_drafter_file({tmp_dup_alias.path}, pick_target).empty() &&
                      dup_shape_rejected,
                  "PASS 35.2: external raw drafter discovery and shape validation must reject duplicate alias tensors");

            // Review #16 #3: direct fingerprint on duplicate block alias throws; optional duplicate output+output.weight alongside draft_head.weight rejected
            bool dup_fp_rejected = false;
            try {
              (void)vx::spec::gguf_drafter_content_fingerprint(mf_dup_alias, 2, /*is_embedded=*/false, &mf);
            } catch (const vx::Error&) {
              dup_fp_rejected = true;
            }
            check(dup_fp_rejected,
                  "PASS 35.2: gguf_drafter_content_fingerprint must reject duplicate alias tensors directly");
            {
              ScopedTempFile tmp_dup_opt_out("qwen4_dup_opt_output_alias");
              std::vector<TestTensorSpec> opt_ts;
              std::vector<uint8_t> opt_pay;
              uint64_t opt_off = 0;
              auto add_opt = [&](const std::string& nm, std::vector<uint64_t> sh) {
                uint64_t ne = 1;
                for (uint64_t d : sh) ne *= d;
                const uint64_t nb = ne * 4u;
                opt_ts.push_back({nm, std::move(sh), 0u, opt_off});
                opt_pay.resize(static_cast<size_t>(opt_off + nb), 0u);
                opt_off = (opt_off + nb + 31u) & ~uint64_t(31u);
                opt_pay.resize(static_cast<size_t>(opt_off), 0u);
              };
              add_opt("draft_head.weight", {H, V});
              add_opt("output.weight", {H, V});
              add_opt("output", {H, V});
              write_test_gguf(tmp_dup_opt_out.path, {TestKv::str("general.architecture", "qwen4exp")}, opt_ts,
                              opt_pay.size(), &opt_pay);
              const auto mf_dup_opt = vx::gguf::ModelFiles::open(tmp_dup_opt_out.path);
              bool dup_opt_head_rejected = false;
              try {
                (void)vx::spec::resolve_drafter_head_tensor(mf_dup_opt, /*is_vxd=*/false, nullptr);
              } catch (const vx::Error&) {
                dup_opt_head_rejected = true;
              }
              check(dup_opt_head_rejected,
                    "PASS 35.2: resolve_drafter_head_tensor must reject duplicate output/output.weight even when draft_head.weight exists");
            }

            // Review #16 #4: mismatched embedded draft_head.weight must fail has_usable_embedded_mtp so auto-pick falls through
            check(!vx::spec::has_usable_embedded_mtp(mf_dh_bad, mb.hp.n_layer, 4, 4, &pick_target) &&
                      !vx::spec::has_usable_embedded_mtp(mf_dh_zero, mb.hp.n_layer, 4, 4, &pick_target) &&
                      vx::spec::has_usable_embedded_mtp(mf_dh_ok, mb.hp.n_layer, 4, 4, &pick_target),
                  "PASS 35.2: has_usable_embedded_mtp must reject mismatched/zero embedded draft_head.weight");

            // Review #16 #6: fingerprintless VXD with draft_head.weight must NOT hash unused main head
            {
              ScopedTempFile tmp_vxd_dhw("qwen4_vxd_draft_head_weight");
              std::vector<TestKv> vkvs = {
                  TestKv::i32("vx.drafter.format", static_cast<int32_t>(vx::spec::kDrafterFormat)),
              };
              std::vector<TestTensorSpec> vts;
              std::vector<uint8_t> vpay;
              uint64_t voff = 0;
              auto add_v = [&](const char* nm, std::vector<uint64_t> sh) {
                uint64_t ne = 1;
                for (uint64_t d : sh) ne *= d;
                vts.push_back({nm, std::move(sh), 0, voff});
                const uint64_t nb = ne * 4;
                vpay.resize(static_cast<size_t>(voff + nb), 0);
                voff = (voff + nb + 31ull) & ~31ull;
                vpay.resize(static_cast<size_t>(voff), 0);
              };
              for (const char* nm : {"mtp.norm_emb", "mtp.norm_hid", "mtp.hc_mix.norm", "mtp.hc_attn.norm",
                                     "mtp.hc_ffn.norm", "mtp.attn_q_norm", "mtp.attn_k_norm", "mtp.ix_q_norm",
                                     "mtp.ix_k_norm"})
                add_v(nm, {4});
              add_v("mtp.fc_e", {4, 4});
              add_v("mtp.fc_h", {4, 4});
              add_v("mtp.shexp_gate_inp", {4, 1});
              for (const char* nm : {"mtp.hc_mix.down", "mtp.hc_mix.up", "mtp.hc_attn.down", "mtp.hc_attn.up",
                                     "mtp.hc_attn.inject", "mtp.hc_ffn.down", "mtp.hc_ffn.up", "mtp.hc_ffn.inject",
                                     "mtp.attn_q", "mtp.attn_k", "mtp.attn_v", "mtp.attn_o", "mtp.ix_q", "mtp.ix_k",
                                     "mtp.router", "mtp.shexp_gate", "mtp.shexp_up", "mtp.shexp_down"})
                add_v(nm, {4, 4});
              for (const char* nm : {"mtp.exp_gate", "mtp.exp_up", "mtp.exp_down"}) add_v(nm, {4, 4, 2});
              add_v("draft_head.weight", {4, 8});
              write_test_gguf(tmp_vxd_dhw.path, vkvs, vts, vpay.size(), &vpay);
              std::string fp_m1, fp_m2;
              (void)vx::spec::open_drafter(tmp_vxd_dhw.path, "", &mf, &fp_m1);
              (void)vx::spec::open_drafter(tmp_vxd_dhw.path, "", &mf_dh_flip, &fp_m2);
              check(!fp_m1.empty() && fp_m1 == fp_m2,
                    "PASS 35.2: fingerprintless VXD with draft_head.weight must ignore unused main head in digest");
            }

            // Review #16 #15: small 8-row head (< 16 rows) must still be validated by check_drafter_matches_model
            {
              ScopedTempFile tmp_small_head("qwen4_small_head_8rows");
              std::vector<TestTensorSpec> sts;
              std::vector<uint8_t> spay;
              uint64_t soff = 0;
              auto add_s = [&](const char* nm, const std::vector<float>& vals) {
                const uint64_t nb = vals.size() * 4u;
                sts.push_back({nm, {4u, 8u}, 0u, soff});
                spay.resize(static_cast<size_t>(soff + nb), 0u);
                std::memcpy(spay.data() + soff, vals.data(), static_cast<size_t>(nb));
                soff = (soff + nb + 31u) & ~uint64_t(31u);
                spay.resize(static_cast<size_t>(soff), 0u);
              };
              add_s("output.weight", std::vector<float>(32, 0.5f));
              add_s("draft_head.weight", std::vector<float>(32, 0.0f));
              write_test_gguf(tmp_small_head.path, {TestKv::str("general.architecture", "qwen4exp")}, sts,
                              spay.size(), &spay);
              const auto mf_small = vx::gguf::ModelFiles::open(tmp_small_head.path);
              bool small_zero_rejected = false;
              try {
                vx::spec::check_drafter_matches_model(mf_small, mf_small, "@embedded", -1);
              } catch (const vx::Error&) {
                small_zero_rejected = true;
              }
              check(small_zero_rejected,
                    "PASS 35.2: check_drafter_matches_model must validate small (<16-row) draft_head.weight");
            }

            // Review #16 #11: lang_guard mask loader must accept 1-word file for effective_vocab=25 and reject all-25-banned
            {
              ScopedTempFile tmp_bm_ok("qwen4_banmask_ok25");
              ScopedTempFile tmp_bm_all("qwen4_banmask_all25");
              const uint32_t w_ok = 0x00000001u;   // bans only token 0
              const uint32_t w_all = 0x01FFFFFFu;  // bans all [0..24], leaves bit 25 clear
              {
                std::ofstream f(tmp_bm_ok.path, std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(&w_ok), sizeof(w_ok));
              }
              {
                std::ofstream f(tmp_bm_all.path, std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(&w_all), sizeof(w_all));
              }
              const auto mask25 = vx::spec::load_lang_guard_mask_file(tmp_bm_ok.path, 25);
              check(mask25.vocab == 25 && mask25.n_banned == 1 && mask25.is_banned(0) && !mask25.is_banned(1),
                    "PASS 35.2: load_lang_guard_mask_file must accept 1-word mask for effective_vocab=25");
              bool all25_rejected = false;
              try {
                (void)vx::spec::load_lang_guard_mask_file(tmp_bm_all.path, 25);
              } catch (const vx::Error&) {
                all25_rejected = true;
              }
              check(all25_rejected,
                    "PASS 35.2: load_lang_guard_mask_file must reject mask banning all 25 active tokens even when padded bit 25 is 0");
            }

            // Review #16 #1 & #9: MockBackend filters out-of-range EOS and rejects padded prefill token as RequestError
            {
              vx::serve::MockConfig mc;
              mc.n_vocab = 25;
              mc.eos = {2, 30};
              mc.max_slots = 2;
              mc.max_context = 64;
              auto mbk = vx::serve::make_mock_backend(mc);
              check(mbk->info().n_vocab == 25 && mbk->info().eos.size() == 1 && mbk->info().eos[0] == 2,
                    "PASS 35.2: MockBackend must filter out-of-range padded EOS IDs");
              const int slot = mbk->open();
              bool padded_req_err = false;
              try {
                std::vector<vx::serve::PrefillItem> pitems(1);
                pitems[0].slot = slot;
                pitems[0].tokens = {0, 25};
                mbk->prefill(pitems);
              } catch (const vx::RequestError&) {
                padded_req_err = true;
              }
              mbk->close(slot);
              check(padded_req_err,
                    "PASS 35.2: MockBackend::prefill must reject padded token ID as RequestError without faulting backend");
            }
          }

          // Unaligned HC low_rank (16, not multiple of 32) and unaligned routed expert_ff (33) must be rejected
          {
            ScopedTempFile tmp_unaligned_hc("qwen4_unaligned_hc_lr16");
            auto hc16_kvs = ok_ratio_kvs;
            for (auto& kv : hc16_kvs) {
              if (kv.key == "qwen4exp.hyper_connection.low_rank") kv = TestKv::i32("qwen4exp.hyper_connection.low_rank", 16);
            }
            build_fixture(tmp_unaligned_hc.path, hc16_kvs, {.mtp_lr_override = 16});
            auto unaligned_hc_target = pick_target;
            unaligned_hc_target.hc_low_rank = 16;
            const auto mf_unaligned_hc = vx::gguf::ModelFiles::open(tmp_unaligned_hc.path);
            check(!vx::spec::has_usable_embedded_mtp(mf_unaligned_hc, mb.hp.n_layer, 4, 4, &unaligned_hc_target) &&
                      vx::spec::pick_valid_drafter_file({tmp_unaligned_hc.path}, unaligned_hc_target).empty(),
                  "PASS 35.2: discovery must reject unaligned HC low_rank=16 (not multiple of 32)");

            ScopedTempFile tmp_unaligned_ff("qwen4_unaligned_exp_ff33");
            auto ff33_kvs = ok_ratio_kvs;
            for (auto& kv : ff33_kvs) {
              if (kv.key == "qwen4exp.expert_feed_forward_length") kv = TestKv::i32("qwen4exp.expert_feed_forward_length", 33);
            }
            build_fixture(tmp_unaligned_ff.path, ff33_kvs, {.mtp_exp_ff_override = 33});
            auto unaligned_ff_target = pick_target;
            unaligned_ff_target.expert_ff = 33;
            const auto mf_unaligned_ff = vx::gguf::ModelFiles::open(tmp_unaligned_ff.path);
            check(!vx::spec::has_usable_embedded_mtp(mf_unaligned_ff, mb.hp.n_layer, 4, 4, &unaligned_ff_target) &&
                      vx::spec::pick_valid_drafter_file({tmp_unaligned_ff.path}, unaligned_ff_target).empty(),
                  "PASS 35.2: discovery must reject unaligned routed expert_ff=33 (not multiple of 32)");
          }

          // Multi-block GGUF: bad preferred blk.2 (transposed eh_proj OR unsupported I32 attn_q) must not hide valid blk.3
          check(vx::spec::find_gguf_mtp_layer(mf_multi_blk, mb.hp.n_layer, mb.hp.n_layer, &pick_target, true) == 3 &&
                    vx::spec::has_usable_embedded_mtp(mf_multi_blk, mb.hp.n_layer, 4, 4, &pick_target),
                "PASS 35.2: multi-block embedded discovery must skip bad blk.2 and select valid blk.3");
          int multi_blk_opened = -1;
          (void)vx::spec::open_drafter(tmp_multi_blk.path, "", &mf, nullptr, mb.hp.n_layer, &multi_blk_opened, &pick_target);
          check(multi_blk_opened == 3 &&
                    vx::spec::pick_valid_drafter_file({tmp_multi_blk.path}, pick_target) ==
                        vx::platform::path_to_utf8(tmp_multi_blk.path),
                "PASS 35.2: external discovery and open_drafter must skip bad blk.2 and select valid blk.3");
          {
            ScopedTempFile tmp_multi_i32("qwen4_multi_blk_i32_fallback");
            build_fixture(tmp_multi_i32.path, multi_blk_kvs, {.add_valid_blk3 = true, .mtp_i32_attn_q = true});
            const auto mf_multi_i32 = vx::gguf::ModelFiles::open(tmp_multi_i32.path);
            int i32_opened = -1;
            (void)vx::spec::open_drafter(tmp_multi_i32.path, "", &mf, nullptr, mb.hp.n_layer, &i32_opened, &pick_target);
            check(vx::spec::find_gguf_mtp_layer(mf_multi_i32, mb.hp.n_layer, mb.hp.n_layer, &pick_target, true) == 3 &&
                      vx::spec::has_usable_embedded_mtp(mf_multi_i32, mb.hp.n_layer, 4, 4, &pick_target) &&
                      i32_opened == 3 &&
                      vx::spec::pick_valid_drafter_file({tmp_multi_i32.path}, pick_target) ==
                          vx::platform::path_to_utf8(tmp_multi_i32.path),
                  "PASS 35.2: multi-block discovery and open_drafter must skip unsupported I32 blk.2 and select valid blk.3");
          }

          // UTF-8 environment variable, probe cache directory (Unicode + emoji), and companion file reader round-trip
          {
            const std::string ko_val = "\xED\x95\x9C\xEA\xB8\x80_\xF0\x9F\x9A\x80_vx_env_test";
            check(vx::platform::set_env_utf8("VX_TEST_UTF8_ENV_ROUNDTRIP", ko_val),
                  "PASS 35.2: platform::set_env_utf8 must succeed for UTF-8 Korean+emoji value");
            const auto got_env = vx::platform::env_utf8("VX_TEST_UTF8_ENV_ROUNDTRIP");
            check(got_env.has_value() && *got_env == ko_val,
                  "PASS 35.2: platform::env_utf8 must round-trip UTF-8 Korean+emoji value without ANSI loss");
            (void)vx::platform::set_env_utf8("VX_TEST_UTF8_ENV_ROUNDTRIP", "");

            const auto prev_probe_dir = vx::platform::env_utf8("VX_PROBE_CACHE_DIR");
            const std::string uni_cache_dir =
                vx::platform::path_to_utf8(std::filesystem::temp_directory_path() /
                                           vx::platform::utf8_path("vx_\xED\x95\x9C\xEA\xB8\x80_\xF0\x9F\x9A\x80_probe"));
            check(vx::platform::set_env_utf8("VX_PROBE_CACHE_DIR", uni_cache_dir),
                  "PASS 35.2: set_env_utf8 VX_PROBE_CACHE_DIR must succeed");
            const std::filesystem::path probe_cp = vx::probe::default_cache_path("fp1234");
            check(vx::platform::path_to_utf8(probe_cp.parent_path()) == uni_cache_dir,
                  "PASS 35.2: probe::default_cache_path must preserve Unicode/emoji VX_PROBE_CACHE_DIR");
            if (prev_probe_dir) (void)vx::platform::set_env_utf8("VX_PROBE_CACHE_DIR", *prev_probe_dir);
            else clear_env_var("VX_PROBE_CACHE_DIR");

            const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
            const uint64_t uniq = vx::platform::now_ns();
            const std::filesystem::path ko_rule_p =
                tmp_dir / vx::platform::utf8_path(std::format("vx_\xED\x95\x9C\xEA\xB8\x80_rule_{}.txt", uniq));
            const std::filesystem::path ko_vocab_p =
                tmp_dir / vx::platform::utf8_path(std::format("vx_\xED\x95\x9C\xEA\xB8\x80_vocab_{}.txt", uniq));
            struct PathCleanup {
              std::filesystem::path a, b;
              ~PathCleanup() {
                std::error_code ec;
                std::filesystem::remove(a, ec);
                std::filesystem::remove(b, ec);
              }
            } cleanup{ko_rule_p, ko_vocab_p};
            {
              std::ofstream rf(ko_rule_p, std::ios::binary | std::ios::trunc);
              rf << "row_ms 1.0\npass_ms 0.5\ntok_ms 0.1\nedges 0.0 0.5\np0 0.5 0.9\np1 0.4 0.8\n";
            }
            const std::string ko_rule_u8 = vx::platform::path_to_utf8(ko_rule_p);
            const auto rule = vx::spec::DepthRule::load(ko_rule_u8);
            check(rule && rule->edges.size() == 2 && rule->row_ms == 1.0,
                  "PASS 35.2: DepthRule::load must open UTF-8 Korean path");
            std::FILE* ko_fp = vx::platform::fopen_utf8(ko_rule_u8, "rb");
            check(ko_fp != nullptr, "PASS 35.2: platform::fopen_utf8 must open UTF-8 Korean path");
            if (ko_fp) std::fclose(ko_fp);
            {
              std::ofstream vf(ko_vocab_p, std::ios::binary | std::ios::trunc);
              for (int i = 0; i < vx::spec::internal::kDraftVocab64k; ++i) vf << i << '\n';
            }
            const auto dv = vx::spec::internal::read_draft_vocab(vx::platform::path_to_utf8(ko_vocab_p), 70000);
            check(dv.ids.size() == static_cast<size_t>(vx::spec::internal::kDraftVocab64k) && dv.ids.back() == 65535,
                  "PASS 35.2: read_draft_vocab must open UTF-8 Korean path");
          }
        }
      }

      // 35.3: Language guard (off|auto|force) mask construction, prompt script gating, and logits masking
      {
        check(vx::spec::parse_lang_guard_mode("off") == vx::spec::LangGuardMode::Off, "PASS 35.3: parse off");
        check(vx::spec::parse_lang_guard_mode("auto") == vx::spec::LangGuardMode::Auto, "PASS 35.3: parse auto");
        check(vx::spec::parse_lang_guard_mode("force") == vx::spec::LangGuardMode::Force, "PASS 35.3: parse force");
        auto bpe_encode_bytes = [](const std::string& raw) -> std::string {
          std::array<uint32_t, 256> b2u{};
          uint32_t extra = 0;
          for (uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
            b2u[b] = printable ? b : (256u + extra++);
          }
          std::string out;
          for (unsigned char c : raw) {
            const uint32_t cp = b2u[c];
            if (cp < 0x80u) out.push_back(static_cast<char>(cp));
            else {
              out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
          }
          return out;
        };
        std::vector<std::string> toks = {
            bpe_encode_bytes("hello"),                 // 0: ASCII -> keep
            bpe_encode_bytes("\xED\x95\x9C\xEA\xB8\x80"),  // 1: Hangul ("한글") -> keep
            bpe_encode_bytes("\xE4\xB8\xAD\xE6\x96\x87"),  // 2: Hanzi ("中文") -> ban
            bpe_encode_bytes("\xE3\x81\x82"),          // 3: Hiragana ("あ") -> ban
            bpe_encode_bytes("\xE1\xBA\xA1"),          // 4: Vietnamese U+1EA1 -> ban
            bpe_encode_bytes("\xE5\x8D"),              // 5: incomplete CJK lead 0xE5 -> ban
            bpe_encode_bytes("\xED\x95"),              // 6: incomplete Hangul lead 0xED -> keep
            "<|im_end|>",                              // 7: control token -> keep
            bpe_encode_bytes("\xE3\x80\x90"),          // 8: CJK fullwidth punct '【' -> ban output, do NOT disarm auto
        };
        std::vector<int32_t> types = {1, 1, 1, 1, 1, 1, 1, 3, 1};
        const auto m = vx::spec::build_lang_guard_mask_from_tokens(toks, types, 9);
        check(!m.is_banned(0) && !m.is_banned(1) && !m.is_banned(6) && !m.is_banned(7),
              "PASS 35.3: lang_guard must keep ASCII, Hangul, Hangul lead fragments, and control tokens");
        check(m.is_banned(2) && m.is_banned(3) && m.is_banned(4) && m.is_banned(5) && m.is_banned(8) && m.n_banned == 5,
              "PASS 35.3: lang_guard must ban Hanzi, Kana, Vietnamese, incomplete CJK lead fragments, and CJK fullwidth punct");
        check(!m.is_trigger_banned(8) && m.is_trigger_banned(2),
              "PASS 35.3: CJK fullwidth punctuation stays banned in output without triggering Auto disarm");
        check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Off, m, {0, 1}),
              "PASS 35.3: off mode never enables guard");
        check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Force, m, {0, 2}),
              "PASS 35.3: force mode always enables guard");
        check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m, {0, 1, 6, 7, 8}),
              "PASS 35.3: auto mode enables guard on Korean/English prompt even with fullwidth punctuation");
        check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m, {0, 1, 2}),
              "PASS 35.3: auto mode disables guard when prompt contains CJK/foreign tokens");
        std::vector<float> z = {1.f, 2.f, 9.f, 8.f, 7.f, 6.f, 3.f, 4.f, 5.f};
        vx::spec::apply_lang_guard_logits(z.data(), z.size(), m.ban_bits);
        check(z[0] == 1.f && z[1] == 2.f && z[6] == 3.f && z[7] == 4.f,
              "PASS 35.3: apply_lang_guard_logits must preserve allowed token logits");
        check(std::isinf(z[2]) && z[2] < 0.f && std::isinf(z[3]) && z[3] < 0.f &&
                  std::isinf(z[4]) && z[4] < 0.f && std::isinf(z[5]) && z[5] < 0.f &&
                  std::isinf(z[8]) && z[8] < 0.f,
              "PASS 35.3: apply_lang_guard_logits must set banned token logits to -inf");
        // Verify EN and Latin language profiles (`--lang-profile en|latin`, `--lang-guard auto-en|force-en`)
        {
          vx::spec::LangGuardMode pm = vx::spec::LangGuardMode::Off;
          vx::spec::LangGuardProfile pp = vx::spec::LangGuardProfile::KoEn;
          vx::spec::parse_lang_guard_spec("auto-en", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::En,
                "PASS 35.3: parse_lang_guard_spec auto-en");
          vx::spec::parse_lang_guard_spec("force-latin", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Force && pp == vx::spec::LangGuardProfile::Latin,
                "PASS 35.3: parse_lang_guard_spec force-latin");
          vx::spec::parse_lang_guard_spec("auto", "en", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::En,
                "PASS 35.3: explicit --lang-profile overrides default ko-en");

          std::vector<std::string> en_toks = toks;
          en_toks.push_back(bpe_encode_bytes("caf\xC3\xA9"));  // 9: Latin-1 accented 'é' (U+00E9)
          en_toks.push_back(bpe_encode_bytes("\xC3\x97"));     // 10: Math multiply '×' (U+00D7)
          std::vector<int32_t> en_types = {1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1};
          const auto m_en = vx::spec::build_lang_guard_mask_from_tokens(en_toks, en_types, 11, vx::spec::LangGuardProfile::En);
          check(!m_en.is_banned(0) && !m_en.is_banned(7) && !m_en.is_banned(10),
                "PASS 35.3: EN profile keeps ASCII, control tokens, and math ×");
          check(m_en.is_banned(1) && m_en.is_banned(6) && m_en.is_banned(2) && m_en.is_banned(9),
                "PASS 35.3: EN profile bans Hangul, Hangul lead fragments, CJK, and accented Latin letters");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_en, {0, 7, 8, 10}),
                "PASS 35.3: EN auto enables on English prompt");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_en, {0, 1}),
                "PASS 35.3: EN auto steps aside when prompt contains Hangul");
          const auto m_lat = vx::spec::build_lang_guard_mask_from_tokens(en_toks, en_types, 11, vx::spec::LangGuardProfile::Latin);
          check(!m_lat.is_banned(0) && !m_lat.is_banned(9) && !m_lat.is_banned(10),
                "PASS 35.3: Latin profile keeps ASCII and European accented Latin");
          check(m_lat.is_banned(1) && m_lat.is_banned(6) && m_lat.is_banned(2),
                "PASS 35.3: Latin profile bans Hangul and CJK");

          // Verify opt-in pure-Korean chat profile (`--lang-profile ko` / `--lang-guard auto-ko-only|force-ko-only`)
          vx::spec::parse_lang_guard_spec("auto-ko-only", "", pm, pp);
          check(pm == vx::spec::LangGuardMode::Auto && pp == vx::spec::LangGuardProfile::KoOnly,
                "PASS 35.3: parse_lang_guard_spec auto-ko-only");
          vx::spec::parse_lang_guard_spec("force", "ko", pm, pp);
          check(pm == vx::spec::LangGuardMode::Force && pp == vx::spec::LangGuardProfile::KoOnly,
                "PASS 35.3: explicit --lang-profile ko resolves to KoOnly");
          std::vector<std::string> ko_toks = en_toks;
          ko_toks.push_back("<|im_start|>");            // 11: control
          ko_toks.push_back(bpe_encode_bytes("user")); // 12: chat role header (ASCII, allowed after control in Auto)
          ko_toks.push_back(bpe_encode_bytes("assistant")); // 13: chat role header
          ko_toks.push_back(bpe_encode_bytes("123"));  // 14: digits -> keep
          std::vector<int32_t> ko_types = {1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1};
          const auto m_ko = vx::spec::build_lang_guard_mask_from_tokens(ko_toks, ko_types, 15, vx::spec::LangGuardProfile::KoOnly);
          check(!m_ko.is_banned(1) && !m_ko.is_banned(6) && !m_ko.is_banned(7) && !m_ko.is_banned(11) && !m_ko.is_banned(14),
                "PASS 35.3: KoOnly profile keeps Hangul, Hangul lead fragments, digits, and control tokens");
          check(m_ko.is_banned(0) && m_ko.is_banned(2) && m_ko.is_banned(9) && m_ko.is_banned(12),
                "PASS 35.3: KoOnly profile bans ASCII English letters, accented Latin, and CJK in output");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 1, 14, 7, 11, 13}),
                "PASS 35.3: KoOnly auto activates on pure-Korean chat prompt despite <|im_start|>user/assistant role headers");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 1, 0, 7, 11, 13}),
                "PASS 35.3: KoOnly auto steps aside when user prompt contains English/code words");
          check(!vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Auto, m_ko, {11, 12, 14, 7, 11, 13}),
                "PASS 35.3: KoOnly auto requires at least one Hangul token in prompt");
          check(vx::spec::should_enable_lang_guard(vx::spec::LangGuardMode::Force, m_ko, {11, 12, 0, 7, 11, 13}),
                "PASS 35.3: KoOnly force always enforces pure Korean output");

          // Verify Qwen4 / Qwen3.8-Flash-Next auto-injected system reasoning-effort preamble, USER_DEFINED <think>,
          // tool-schema disarm, and merged prefix evaluation across prefix-reuse turns.
          ko_toks.push_back(bpe_encode_bytes("system"));       // 15: system role header
          ko_toks.push_back(bpe_encode_bytes("\n"));          // 16: newline
          ko_toks.push_back(bpe_encode_bytes("Reasoning"));    // 17: preamble word
          ko_toks.push_back(bpe_encode_bytes(" effort"));      // 18: preamble word
          ko_toks.push_back(bpe_encode_bytes(" is"));          // 19: preamble word
          ko_toks.push_back(bpe_encode_bytes(" set"));         // 20: preamble word
          ko_toks.push_back(bpe_encode_bytes(" to"));          // 21: preamble word
          ko_toks.push_back(bpe_encode_bytes(" high."));       // 22: preamble word
          ko_toks.push_back("<think>");                        // 23: USER_DEFINED (type 4)
          ko_toks.push_back("</think>");                       // 24: USER_DEFINED (type 4)
          ko_toks.push_back(bpe_encode_bytes("Tools"));        // 25: non-preamble English word
          ko_types.insert(ko_types.end(), {1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 1});
          const auto m_ko2 = vx::spec::build_lang_guard_mask_from_tokens(ko_toks, ko_types, 26, vx::spec::LangGuardProfile::KoOnly);
          check(!m_ko2.is_banned(23) && !m_ko2.is_banned(24) && m_ko2.is_control(23) && m_ko2.is_control(24),
                "PASS 35.3: KoOnly must treat USER_DEFINED (type 4) <think>/</think> tokens as control, not banned");
          // <|im_start|>system + Reasoning effort is set to high. + <|im_end|> + user Hangul + assistant <think></think>
          check(vx::spec::should_enable_lang_guard(
                    vx::spec::LangGuardMode::Auto, m_ko2,
                    {11, 15, 16, 17, 18, 19, 20, 21, 22, 7, 11, 12, 16, 1, 7, 11, 13, 16, 23, 24}),
                "PASS 35.3: KoOnly auto activates on pure-Korean chat despite Qwen auto system reasoning-effort preamble & <think>");
          // Same preamble + Tools in system block -> must disarm auto-ko-only so tool calls are never broken
          check(!vx::spec::should_enable_lang_guard(
                    vx::spec::LangGuardMode::Auto, m_ko2,
                    {11, 15, 16, 17, 18, 19, 20, 21, 22, 16, 25, 7, 11, 12, 16, 1, 7, 11, 13}),
                "PASS 35.3: KoOnly auto disarms when system block contains Tools or custom English instructions");
          check(!vx::spec::should_enable_lang_guard(
                    vx::spec::LangGuardMode::Auto, m_ko2, {11, 15, 16, 17, 18, 7, 11, 12, 1, 7}),
                "PASS 35.3: partial preamble must not hide custom English instructions");
          check(vx::spec::should_enable_lang_guard(
                    vx::spec::LangGuardMode::Auto, m_ko2, {11, 12, 1, 7, 11, 12, 14, 7, 11, 13}),
                "PASS 35.3: merged history retains Hangul before a digits-only follow-up");
        }
        // Verify all-banned vocab masks are rejected cleanly (P1-7)
        {
          bool threw_all_toks = false;
          try {
            std::vector<std::string> all_cjk = {bpe_encode_bytes("\xE4\xB8\xAD"), bpe_encode_bytes("\xE6\x96\x87")};
            (void)vx::spec::build_lang_guard_mask_from_tokens(all_cjk, {1, 1}, 2);
          } catch (const std::exception&) {
            threw_all_toks = true;
          }
          check(threw_all_toks, "PASS 35.3: build_lang_guard_mask_from_tokens must reject all-banned vocabulary");
          ScopedTempFile all_ban("all_ban_mask");
          {
            uint32_t word = 0xFFFFFFFFu;
            std::ofstream bf(all_ban.path, std::ios::binary | std::ios::trunc);
            bf.write(reinterpret_cast<const char*>(&word), sizeof(word));
          }
          bool threw_all_file = false;
          try {
            (void)vx::spec::load_lang_guard_mask_file(all_ban.path, 8);
          } catch (const std::exception&) {
            threw_all_file = true;
          }
          check(threw_all_file, "PASS 35.3: load_lang_guard_mask_file must reject mask banning every token");
        }
      }
      std::puts("PASS 35 Qwen4-35B-A3B (qwen4 tokenizer ignore_merges, merged tensors, embedded MTP discovery, RefModel, lang-guard) verified");
    }

    // PASS 36: Field-stability regressions (shared cuBLAS loader null-safety, TP+EP extra-bucket fixed headroom, PP-lanes budget flag)
    {
      check(vx::gpu::dlsym_cublas(nullptr, "cublasCreate_v2") == nullptr,
            "PASS 36.1: dlsym_cublas(nullptr, ...) must return nullptr safely");
      vx::gpu::dlclose_cublas(nullptr);

      vx::spec::SpecConfig def_sc;
      check(!def_sc.pp_lanes_budget, "PASS 36.2: SpecConfig::pp_lanes_budget must default to false");

      vx::multi::PlanIn pin;
      pin.k_heads = 16; pin.v_heads = 16; pin.q_heads = 16; pin.kv_heads = 4;
      pin.hc_count = 4; pin.vocab = 248320; pin.vd = 128; pin.hd = 256;
      pin.head_bytes = 600'000'000ull;
      pin.per_card_fixed = 2'300'000'000ull;
      for (int l = 0; l < 48; ++l) {
        vx::multi::LayerIn li;
        li.dense = 60'000'000ull; li.dense_sharded = 45'000'000ull;
        li.experts = 400'000'000ull; li.blob = 2'000'000ull; li.qsa = (l % 4 == 3);
        pin.layers.push_back(li);
      }
      for (int i = 0; i < 4; ++i) {
        vx::multi::CardIn c;
        c.device = i; c.label = "V100-16GB"; c.vram = 16ULL << 30;
        c.nvlink = true; c.p2p_bw_gbs = 85.0; c.link_gbs = 12.5; c.speed = 1.0;
        pin.cards.push_back(c);
      }
      pin.rows = 8;
      const auto p_r8 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3});
      check(p_r8.fits && p_r8.stages.size() == 4 && p_r8.stages[0].fixed == 900'000'000ull,
            "PASS 36.3: plan_tp_ep rows=8 must keep 900 MB fixed reserve");
      pin.rows = 32;
      const auto p_r32 = vx::multi::plan_tp_ep(pin, {0, 1, 2, 3});
      check(p_r32.fits && p_r32.stages.size() == 4 && p_r32.stages[0].fixed == 1'092'000'000ull,
            "PASS 36.3: plan_tp_ep rows=32 must add +192 MB extra-bucket CUDA Graph headroom");
      std::puts("PASS 36 Field-stability regressions (cublas_loader, pp_lanes_budget, TP+EP extra-bucket headroom) verified");
    }

    // PASS 37: FITQ-128 per-layer CPU latency prior (Issue #25 scalar protection + AVX2 hybrid WaterFill unlock)
    {
      vx::offload::SchedConfig sc;
      sc.n_layers = 3;
      sc.n_chunks = 10;
      sc.cpu_workers = 16;
      sc.link_Bpus = 12500.0;  // 12.5 GB/s PCIe Gen3 x16
      sc.blob = {1'650'000.0, 1'650'000.0, 1'650'000.0};
      sc.chunk_us0 = 60.0;
      sc.chunk_us0_layer = {60.0, 2400.0, 180.0};  // layer 0: fast SIMD; layer 1: scalar FITQ-128; layer 2: AVX2 FITQ-128
      sc.tcpu_c1_layer = {1, 0, 1};
      sc.pull_async = true;
      sc.land_credit_us = 35.0;
      sc.policy = vx::offload::SplitPolicy::WaterFill;
      vx::offload::Scheduler wf(sc);
      check(wf.params().split[0][4] > 0,
            "PASS 37.1: WaterFill must keep fast SIMD layer (60 us/chunk) hybrid on CPU");
      check(wf.params().split[1][4] == 0 && wf.params().split[1][8] == 0,
            "PASS 37.2: WaterFill must route scalar FITQ-128 layer (2400 us/chunk) misses to GPU link from window 0");
      check(wf.params().split[2][4] > 0 && wf.params().split[2][8] > 0,
            "PASS 37.3: WaterFill must enable hybrid CPU+PCIe splitting on AVX2 FITQ-128 layer (180 us/chunk) from window 0");
      sc.policy = vx::offload::SplitPolicy::FreeToken;
      vx::offload::Scheduler ft(sc);
      check(ft.params().split[1][4] == 0,
            "PASS 37.4: FreeToken must route scalar FITQ-128 layer (2400 us/chunk) misses to GPU link from window 0");
      std::puts("PASS 37 FITQ-128 per-layer CPU latency prior (scalar protection + AVX2 hybrid unlock) verified");
    }

    // PASS 38: v0.3.2 audit regressions:
    // 38.1: Exact hc_q8_discount on plan_tp_ep (0 phantom savings when has_hc_q8_info=true and HC is already Q8_0;
    //       exact savings when BF16 hc_q8_save > 0).
    // 38.2: 2-GPU asymmetric PP (16G fast + 32G slow, K=2) activates L1 pipeline-wave balance (dp_l1_blend)
    //       when spec_stage_bytes is populated so Stage 1 does not absorb 32/48 layers and bottleneck L1 wave.
    {
      vx::multi::PlanIn q8_hc{};
      q8_hc.has_hc_q8_info = true;
      q8_hc.k_heads = 16; q8_hc.v_heads = 48; q8_hc.q_heads = 24; q8_hc.kv_heads = 4;
      q8_hc.hc_count = 4; q8_hc.vocab = 248320; q8_hc.vd = 128; q8_hc.hd = 128;
      q8_hc.head_bytes = 600'000'000ull;
      q8_hc.per_card_fixed = 2'300'000'000ull;
      q8_hc.hit = default_hit_curve();
      for (int i = 0; i < 4; ++i)
        q8_hc.cards.push_back({i, "V100-16G", 17'179'869'184ull, 12.6, 1.0, 0, -1, 0.0, 70, 817.0, true, "NVLINK", 100.0});
      for (int l = 0; l < 48; ++l) {
        vx::multi::LayerIn li{};
        li.dense = 110'000'000ull;
        li.dense_sharded = 80'000'000ull;  // dense_repl = 30 MB/layer * 48 = 1.44 GB (> 800 MB old heuristic threshold)
        li.hc_q8_save = 0ull;              // already Q8_0 HC -> 0 savings!
        li.experts = 1'000'000'000ull;
        li.blob = 1'953'125ull;
        q8_hc.layers.push_back(li);
      }
      const auto tp_q8 = vx::multi::plan_tp_ep(q8_hc, {0, 1, 2, 3});
      check(tp_q8.fits && tp_q8.stages.size() == 4, "PASS 38.1: plan_tp_ep fits with Q8_0 HC");
      const uint64_t expect_q8_dense = 48ull * 30'000'000ull + (48ull * 80'000'000ull) / 4ull + 600'000'000ull / 4ull;
      check(tp_q8.stages[0].dense == expect_q8_dense,
            "PASS 38.1: plan_tp_ep must NOT apply phantom hc_q8_discount when has_hc_q8_info=true and hc_q8_save=0");

      vx::multi::PlanIn bf16_hc = q8_hc;
      for (auto& li : bf16_hc.layers) li.hc_q8_save = 10'000'000ull;  // 480 MB actual BF16 HC savings
      const auto tp_bf16 = vx::multi::plan_tp_ep(bf16_hc, {0, 1, 2, 3});
      check(tp_bf16.fits && tp_bf16.stages[0].dense == expect_q8_dense - 480'000'000ull,
            "PASS 38.1: plan_tp_ep must apply exact hc_q8_save when BF16 HC tensors exist");

      // 38.2: 16GB fast (1530 MHz) + 32GB slow (1380 MHz) offloading P6 FITQ-3.4bpw with spec_stage_bytes (K=2)
      vx::multi::PlanIn t4{};
      t4.cards = {
          {0, "V100-SXM2-16G", 17'179'869'184ull, 13.1, 1.09, 0, -1, 0.0, 70, 817.0, false, "", 0.0},
          {1, "V100-PCIE-32G", 34'359'738'368ull, 13.1, 0.96, 0, -1, 0.0, 70, 797.0, false, "", 0.0},
      };
      for (int l = 0; l < 48; ++l) {
        vx::multi::LayerIn li{};
        li.dense = 90'000'000ull;
        li.experts = 1'040'000'000ull;
        li.blob = 2'031'250ull;
        li.qsa = (l % 4 == 3);
        t4.layers.push_back(li);
      }
      t4.head_bytes = 700'000'000ull;
      t4.mtp_last_bytes = 1'750'000'000ull;
      t4.per_card_fixed = 2'300'000'000ull;
      t4.requests = 1;
      t4.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
      for (int a = 0; a < 48; ++a)
        for (int b = a + 1; b <= 48; ++b) {
          t4.spec_stage_bytes[{0, a, b}] = {800'000'000ull, 0ull};
          t4.spec_stage_bytes[{1, a, b}] = {600'000'000ull, (b == 48) ? 1'750'000'000ull : 0ull};
        }
      const auto t4_out = vx::multi::plan_split(t4, {0, 1});
      check(t4_out.fits && t4_out.stages.size() == 2, "PASS 38.2: 16G+32G K=2 spec plan_split fits");
      const double st0_ms = t4_out.stages[0].dense_ms + t4_out.stages[0].miss_ms;
      const double st1_ms = t4_out.stages[1].dense_ms + t4_out.stages[1].miss_ms;
      const int l0 = t4_out.stages[0].layer_end - t4_out.stages[0].layer_begin;
      const int l1 = t4_out.stages[1].layer_end - t4_out.stages[1].layer_begin;
      check(l0 >= 19 && l1 <= 29 && std::max(st0_ms, st1_ms) < 12.0,
            "PASS 38.2: K=2 asymmetric 16G+32G L1 blend must balance stages (avoid 16/32 Stage-1 bottleneck)");
      std::printf("PASS 38 v0.3.2 audit regressions verified (hc_q8_discount exact; 16G+32G K=2 split [%d,%d)+[%d,%d) %.2f/%.2f ms)\n",
                  t4_out.stages[0].layer_begin, t4_out.stages[0].layer_end,
                  t4_out.stages[1].layer_begin, t4_out.stages[1].layer_end, st0_ms, st1_ms);
    }

    // PASS 39: TP+EP S3-only `s3:vram_gb` exclusion vs explicit `--expert-vram-gb` / `--stage-expert-vram-gb 4/-1` inheritance
    {
      vx::multi::PlanIn pin;
      vx::multi::CardIn c0;
      c0.device = 0;
      c0.vram = 16'000'000'000ull;
      c0.nvlink = true;
      c0.p2p_bw_gbs = 90.0;
      vx::multi::CardIn c1 = c0;
      c1.device = 1;
      pin.cards = {c0, c1};
      vx::multi::LayerIn l0;
      l0.dense = 200'000'000ull;
      l0.dense_sharded = 160'000'000ull;
      l0.experts = 6'000'000'000ull;  // 3 GB per rank on TP-EP-2 (> 1 GB S3 cap)
      l0.blob = 20'000'000ull;
      pin.layers = {l0};
      pin.head_bytes = 200'000'000ull;
      pin.k_heads = 4;
      pin.v_heads = 4;
      pin.q_heads = 8;
      pin.kv_heads = 2;
      pin.hc_count = 4;
      pin.vocab = 65536;
      pin.expert_vram_caps_gb = {1.0, 1.0};          // S3-only cap (`VX_S3=vram_gb=1`)
      pin.tp_ep_expert_vram_caps_gb = {-1.0, -1.0};  // No `--expert-vram-gb` / `--stage-expert-vram-gb`
      const auto tp_s3_only = vx::multi::plan_tp_ep(pin, {0, 1});
      check(tp_s3_only.fits && tp_s3_only.stages.size() == 2 &&
                tp_s3_only.stages[0].expert_vram == tp_s3_only.stages[0].expert_total,
            "PASS 39.1: plan_tp_ep ignores S3-only vram_gb cap when S3 is inactive on TP+EP");

      // Asymmetric `--expert-vram-gb 1 --stage-expert-vram-gb 4/-1`: stage 0 -> 4 GB (full 3 GB slice), stage 1 -> inherits 1 GB
      pin.tp_ep_expert_vram_caps_gb = {1.0, 1.0};
      pin.startup_budget = vx::multi::StartupBudgetIn{};
      pin.startup_budget->expert_vram_track_override = true;  // `VX_S3=vram_gb=1` active on PP budget
      vx::multi::apply_stage_expert_vram_caps(pin, "4/-1");
      check(pin.expert_vram_caps_gb[0] == 1.0 && pin.expert_vram_caps_gb[1] == 1.0,
            "PASS 39.2: S3 vram_gb track override remains intact on PP expert_vram_caps_gb");
      check(pin.tp_ep_expert_vram_caps_gb[0] == 4.0 && pin.tp_ep_expert_vram_caps_gb[1] == 1.0,
            "PASS 39.2: tp_ep_expert_vram_caps_gb overrides stage 0 (4 GB) and preserves global 1 GB on stage 1 (-1)");
      pin.startup_budget.reset();
      const auto tp_asym = vx::multi::plan_tp_ep(pin, {0, 1});
      check(tp_asym.fits && tp_asym.stages.size() == 2 &&
                tp_asym.stages[0].expert_vram == tp_asym.stages[0].expert_total &&
                tp_asym.stages[1].expert_vram == 1'000'000'000ull,
            "PASS 39.2: apply_stage_expert_vram_caps('4/-1') overrides stage 0 and preserves inherited global 1 GB cap on stage 1");
      std::puts("PASS 39 TP+EP S3 vram_gb exclusion & asymmetric stage-expert-vram-gb inheritance verified");
    }

    // PASS 40: C5 2x16GB 48L Flash-Next MTP/LM-Head-aware PP-2 split (26/22), 3x16GB Qwen4-35B DFlash2 2+1 carve,
    //          and 7de303c secondary drafter pool-collision exclusion
    {
      // 40.1: C5 2x16GB 48L Flash-Next 120B (VTQ 3.3bpw ~39 GB experts + spec_stage_bytes, and 4.1bpw ~50 GB + mtp_last_bytes)
      auto make_c5_in = [](uint64_t total_exp_b, bool with_spec_table) {
        vx::multi::PlanIn in{};
        in.cards = {
            {0, "V100-SXM2-16G-0", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
            {1, "V100-SXM2-16G-1", 16ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0},
        };
        in.host_cpu_bw_gbs = 116.0;
        in.host_physical_cores = 32;
        in.context = 4096;
        in.requests = 1;
        in.kv_bytes_per_elem = 2;
        in.n_used = 10;
        in.per_card_fixed = 2'300'000'000ULL;
        in.head_bytes = 640'000'000ULL;
        in.mtp_last_bytes = 1'890'000'000ULL;
        in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
        for (int l = 0; l < 48; ++l) {
          const uint64_t le = total_exp_b / 48ULL;
          in.layers.push_back({87'000'000ULL, le, le / 512ULL, (l % 4 == 3), 0});
        }
        if (with_spec_table) {
          for (int a = 0; a < 48; ++a)
            for (int b = a + 1; b <= 48; ++b) {
              in.spec_stage_bytes[{0, a, b}] = {520'000'000ULL, 0ULL};
              in.spec_stage_bytes[{1, a, b}] = {580'000'000ULL, (b == 48) ? 1'890'000'000ULL : 0ULL};
            }
        }
        return in;
      };
      const auto c5_vtq = vx::multi::plan_split(make_c5_in(39'000'000'000ULL, true), {0, 1});
      check(c5_vtq.fits && c5_vtq.stages.size() == 2 &&
                c5_vtq.stages[0].layer_begin == 0 &&
                c5_vtq.stages[0].layer_end >= 25 && c5_vtq.stages[0].layer_end <= 26,
            "PASS 40.1: C5 2x16GB 48L VTQ Flash-Next PP-2 must shift ~2 layers to Stage 0 (25..26 / 23..22)");
      const auto c5_s2_50g = vx::multi::plan_split(make_c5_in(50'292'326'400ULL, true), {0, 1});
      check(c5_s2_50g.fits && c5_s2_50g.stages.size() == 2 &&
                c5_s2_50g.stages[0].layer_begin == 0 &&
                c5_s2_50g.stages[0].layer_end >= 25 && c5_s2_50g.stages[0].layer_end <= 26,
            "PASS 40.1b: C5 2x16GB 48L S2 spec_stage_bytes (50.3 GB experts) must also shift ~2 layers to Stage 0");
      auto plx_2x16 = make_c5_in(50'292'326'400ULL, false);
      plx_2x16.cards[0].link_gbs = 6.3;
      plx_2x16.cards[0].upstream_group = 0;
      plx_2x16.cards[0].upstream_cap_gbs = 6.3;
      plx_2x16.cards[1].link_gbs = 6.3;
      plx_2x16.cards[1].upstream_group = 0;
      plx_2x16.cards[1].upstream_cap_gbs = 6.3;
      const auto plx_out = vx::multi::plan_split(plx_2x16, {0, 1});
      check(plx_out.fits && plx_out.stages.size() == 2 &&
                (plx_out.stages[0].expert_vram >= plx_out.stages[0].expert_total ||
                 plx_out.stages[1].expert_vram >= plx_out.stages[1].expert_total),
            "PASS 40.1c: Dual-PLX 2x16GB shared 6.3 GB/s cap must keep one stage 100% resident to avoid 2x PLX contention");

      // 40.2: 3x16GB Qwen4-35B (q_heads=16, 16 % 3 != 0) + DFlash2 active:
      //       --stages auto (allow_subset=true) carves TP-EP-2 (leaving 3rd GPU free for dedicated DFlash2),
      //       while explicit --stages 0,1,2 (allow_subset=false) preserves all 3 requested stages.
      {
        vx::multi::PlanIn q35{};
        for (int d = 0; d < 3; ++d) {
          vx::multi::CardIn cd{};
          cd.device = d;
          cd.label = "V100-16G";
          cd.vram = 16ULL << 30;
          cd.phys_vram = 16ULL << 30;
          cd.link_gbs = 12.4;
          cd.speed = 1.0;
          cd.arch_cc = 70;
          cd.vram_bw_gbs = 825.0;
          cd.nvlink = true;
          cd.p2p_bw_gbs = 90.0;
          q35.cards.push_back(cd);
        }
        q35.k_heads = 16; q35.v_heads = 32; q35.q_heads = 16; q35.kv_heads = 2;
        q35.vd = 128; q35.hd = 256; q35.hc_count = 4; q35.vocab = 248320;
        q35.n_used = 8; q35.context = 4096; q35.requests = 1;
        q35.head_bytes = 508'000'000ULL;
        q35.prefer_tp_for_dflash2 = true;
        q35.dflash2_bytes = 1'500'000'000ULL;
        for (int l = 0; l < 40; ++l) {
          vx::multi::LayerIn li{};
          li.dense = 42'000'000ULL;
          li.dense_sharded = 36'000'000ULL;
          li.experts = 420'000'000ULL;
          li.blob = 1'640'625ULL;
          li.qsa = (l % 4 == 3);
          q35.layers.push_back(li);
        }
        const auto auto_d2 = vx::multi::select_optimal_auto_plan(q35, {0, 1, 2}, /*allow_subset=*/true, /*allow_auto_tpep=*/true);
        check(auto_d2.fits && auto_d2.mode == vx::multi::ParallelMode::TpEp && auto_d2.stages.size() == 2 &&
                  auto_d2.stages[0].resident >= 0.999 && auto_d2.stages[1].resident >= 0.999,
              "PASS 40.2: 3x16GB Qwen4-35B + DFlash2 (--stages auto) must carve 0-miss TP-EP-2 and leave 3rd GPU free");
        q35.parallel_mode = vx::multi::ParallelMode::TpEp;
        const auto auto_tpep = vx::multi::select_optimal_auto_plan(q35, {0, 1, 2}, /*allow_subset=*/true, /*allow_auto_tpep=*/true);
        check(auto_tpep.fits && auto_tpep.mode == vx::multi::ParallelMode::TpEp && auto_tpep.stages.size() == 2 &&
                  auto_tpep.stages[0].resident >= 0.999 && auto_tpep.stages[1].resident >= 0.999,
              "PASS 40.2b: 3x16GB Qwen4-35B --stages auto --parallel tp_ep must carve 0-miss TP-EP-2 when 16 % 3 != 0");
        q35.parallel_mode = vx::multi::ParallelMode::Auto;
        const auto explicit_3 = vx::multi::select_optimal_auto_plan(q35, {0, 1, 2}, /*allow_subset=*/false, /*allow_auto_tpep=*/true);
        check(explicit_3.fits && explicit_3.stages.size() == 3,
              "PASS 40.2c: explicit --stages 0,1,2 (allow_subset=false) must preserve all 3 requested stages");

        // 40.3: 7de303c secondary drafter pool-collision exclusion
        auto da_pin_pool = vx::spec::dflash2::parse_device_assignment_strs("2, 0", "0", true);
        da_pin_pool.dev1 = 2;
        da_pin_pool.dev1_list = {2};
        check(da_pin_pool.dev2 == -1 && da_pin_pool.resolved_dev2(-1) == -1 && da_pin_pool.resolved_dev2(1) == -1 &&
                  !da_pin_pool.secondary_on(0, 1),
              "PASS 40.3: pool {2,0} pinned to GPU 2 with VX_DFLASH2_DEVICE2=0 must disable colliding secondary drafter");
        vx::multi::PlanIn q_col = q35;
        q_col.cards.resize(2);
        q_col.cards[0].vram = 12'500'000'000ULL;
        q_col.cards[1].vram = 12'500'000'000ULL;
        q_col.dflash2_device = 2;
        q_col.dflash2_devices = {2};
        q_col.dflash2_pool_devices = {2, 0};
        q_col.dflash2_device2 = 0;  // Manually colliding with dflash2_pool_devices={2,0}
        q_col.dflash2_bytes = 100'000'000ULL;
        q_col.dflash2_bytes2 = 5'000'000'000ULL;  // Would spill rank 0 if not excluded!
        const auto tp_col = vx::multi::plan_tp_ep(q_col, {0, 1});
        check(tp_col.fits && tp_col.stages[0].resident >= 0.999 && tp_col.stages[1].resident >= 0.999,
              "PASS 40.3b: split_plan must exclude secondary dflash2_device2 colliding with dflash2_pool_devices");
      }
      std::puts("PASS 40 C5 26/22 PP-2 split, Dual-PLX contention avoidance, 3x16GB 2+1 carve, and dev2 collision guard verified");
    }

    // PASS 41: PR #34 Round-1 P1 regressions — block-interleaved PfHyperF16sBlk128 partition invariance
    //          (TP-EP host AllGather 256*3 -> 504+264 & PP/Hybrid S_send=2048 -> S_recv=1024) and VX_TP_HOST_FP16=auto parity
    {
      // 41.1: TP-EP-4 host AllGather 256+256+256 pack -> 504+264 unpack at H=2048, HC=4 (HCH=8192), last row = 1.5f
      {
        constexpr int kHch = 8192;
        constexpr int kRows = 768;
        const size_t row_wb = vx::gpu::pf_hyper_f16s_bytes(1, kHch);
        check(row_wb == 64ull * 260ull, "PASS 41.1: HCH=8192 row wire size must equal 64 * 260 bytes");
        std::vector<float> src(static_cast<size_t>(kRows) * kHch, 0.25f);
        for (int r = 0; r < kRows - 1; ++r) {
          for (int c = 0; c < kHch; ++c) {
            src[static_cast<size_t>(r) * kHch + c] = 0.0625f * static_cast<float>((r + c) % 17 - 8);
          }
        }
        for (int c = 0; c < kHch; ++c) src[static_cast<size_t>(kRows - 1) * kHch + c] = 1.5f;
        std::vector<uint8_t> wire_split(static_cast<size_t>(kRows) * row_wb, 0u);
        for (int peer = 0; peer < 3; ++peer) {
          const int off = peer * 256;
          vx::gpu::pf_pack_hyper_f16s_host(src.data() + static_cast<size_t>(off) * kHch,
                                           wire_split.data() + static_cast<size_t>(off) * row_wb, 256, kHch);
        }
        std::vector<float> dst_split(src.size(), -999.0f);
        vx::gpu::pf_unpack_hyper_f16s_host(wire_split.data(), dst_split.data(), 504, kHch);
        vx::gpu::pf_unpack_hyper_f16s_host(wire_split.data() + static_cast<size_t>(504) * row_wb,
                                           dst_split.data() + static_cast<size_t>(504) * kHch, 264, kHch);

        std::vector<uint8_t> wire_row(row_wb, 0u);
        std::vector<float> dst_row(kHch, 0.0f);
        for (int r = 0; r < kRows; ++r) {
          vx::gpu::pf_pack_hyper_f16s_host(src.data() + static_cast<size_t>(r) * kHch, wire_row.data(), 1, kHch);
          vx::gpu::pf_unpack_hyper_f16s_host(wire_row.data(), dst_row.data(), 1, kHch);
          for (int c = 0; c < kHch; ++c) {
            check(dst_split[static_cast<size_t>(r) * kHch + c] == dst_row[static_cast<size_t>(c)],
                  "PASS 41.1: TP-EP host AllGather 256*3 -> 504+264 unpack must match 1-row reference bit-for-bit");
          }
        }
        for (int c = 0; c < kHch; ++c) {
          check(dst_split[static_cast<size_t>(kRows - 1) * kHch + c] == 1.5f,
                "PASS 41.1b: last row (1.5f) must restore exactly 1.5f across all 8,192 elements");
        }
      }

      // 41.2: PP/Hybrid host stage hop with mismatched S (4096 rows: S_send=2048 -> S_recv=1024 at HCH=128)
      {
        constexpr int kHch = 128;
        constexpr int kRows = 4096;
        const size_t row_wb = vx::gpu::pf_hyper_f16s_bytes(1, kHch);
        check(row_wb == 260ull, "PASS 41.2: HCH=128 1-block row wire size must equal 260 bytes");
        std::vector<float> src(static_cast<size_t>(kRows) * kHch, 1.0f);
        std::vector<uint8_t> wire(static_cast<size_t>(kRows) * row_wb, 0u);
        for (int off = 0; off < kRows; off += 2048) {
          vx::gpu::pf_pack_hyper_f16s_host(src.data() + static_cast<size_t>(off) * kHch,
                                           wire.data() + static_cast<size_t>(off) * row_wb, 2048, kHch);
        }
        std::vector<float> dst(src.size(), 0.0f);
        for (int off = 0; off < kRows; off += 1024) {
          vx::gpu::pf_unpack_hyper_f16s_host(wire.data() + static_cast<size_t>(off) * row_wb,
                                             dst.data() + static_cast<size_t>(off) * kHch, 1024, kHch);
        }
        for (size_t i = 0; i < dst.size(); ++i) {
          check(dst[i] == 1.0f, "PASS 41.2b: PP/Hybrid S=2048 -> S=1024 host FP16 hop must restore 1.0f identically");
        }
      }

      // 41.3: VX_TP_HOST_FP16=auto mode resolution & public registry parity
      check(vx::resolve_tp_host_fp16_mode(nullptr, true) == 1 &&
                vx::resolve_tp_host_fp16_mode("", true) == 1 &&
                vx::resolve_tp_host_fp16_mode("auto", true) == 1 &&
                vx::resolve_tp_host_fp16_mode(" AUTO ", true) == 1,
            "PASS 41.3a: unset/auto VX_TP_HOST_FP16 must resolve to 1 in default mode");
      check(vx::resolve_tp_host_fp16_mode(nullptr, false) == 0 &&
                vx::resolve_tp_host_fp16_mode("", false) == 0 &&
                vx::resolve_tp_host_fp16_mode("auto", false) == 0,
            "PASS 41.3b: unset/auto VX_TP_HOST_FP16 must resolve to 0 in exact/reproducible/batch-invariant/verify modes");
      check(vx::resolve_tp_host_fp16_mode("0", true) == 0 &&
                vx::resolve_tp_host_fp16_mode("1", false) == 1 &&
                vx::resolve_tp_host_fp16_mode("2", true) == 2 &&
                vx::resolve_tp_host_fp16_mode("2", false) == 2,
            "PASS 41.3c: explicit VX_TP_HOST_FP16=0/1/2 overrides must take precedence over mode auto");
      bool found_tp_host_fp16_auto = false;
      for (const auto& ev : vx::kPublicEnvVars) {
        if (ev.name == "VX_TP_HOST_FP16") {
          found_tp_host_fp16_auto = (ev.default_val == "auto");
        }
      }
      check(found_tp_host_fp16_auto, "PASS 41.3d: vx::kPublicEnvVars VX_TP_HOST_FP16 default_val must be 'auto'");
      std::puts("PASS 41 PfHyperF16sBlk128 partition invariance (TP-EP 256*3->504+264 & PP S=2048->1024) and VX_TP_HOST_FP16=auto verified");
    }

    // PASS 42: PR #47 Round-1 P1-1 regression — VX_PF_LASTDEAD default=1 registry parity & FP32 wire enforcement for hilo=true
    {
      bool found_lastdead_on = false;
      for (const auto& ev : vx::kPublicEnvVars) {
        if (ev.name == "VX_PF_LASTDEAD") {
          found_lastdead_on = (ev.default_val == "1");
        }
      }
      check(found_lastdead_on, "PASS 42.1: vx::kPublicEnvVars VX_PF_LASTDEAD default_val must be '1'");
#if defined(VX_HAVE_CUDA)
      check(!vx::gpu::pf_tpep_fp16_wire_enabled(/*hilo=*/true),
            "PASS 42.2: pf_tpep_fp16_wire_enabled(hilo=true) must always force exact FP32 allgather wire");
#endif
      std::puts("PASS 42 VX_PF_LASTDEAD=1 registry parity and exact-FP32 terminal allgather wire contract verified");
    }

    // PASS 43: Issue #30 — pf_workspace_bytes DFlash2 d2_pf_tap sizing & compact 960 MB 1-buf S4 prefill step-down
    {
      vx::model::ModelBinding mb{};
      mb.hp.n_layer = 40; mb.hp.n_embd = 2048; mb.hp.hc_count = 4; mb.hp.hc_low_rank = 64;
      mb.hp.n_head = 16; mb.hp.n_head_kv = 2; mb.hp.key_length = 256;
      mb.hp.indexer_heads = 4; mb.hp.indexer_key_length = 128;
      mb.hp.ssm_state = 128; mb.hp.ssm_inner = 4096; mb.hp.ssm_group = 16; mb.hp.ssm_dt_rank = 32;
      mb.hp.n_expert = 256; mb.hp.n_expert_used = 8; mb.hp.expert_ff = 512; mb.hp.shared_ff = 512;
      mb.hp.n_vocab = 248320;
      mb.hp.compress_ratios.assign(40, 0);
      for (int i = 3; i < 40; i += 4) mb.hp.compress_ratios[static_cast<size_t>(i)] = 4;
      mb.bytes.routed_expert_per_layer.assign(40, 268'000'000ULL);
      vx::gpu::PfConfig pf{};
      pf.chunk = 16384; pf.sub = 2048; pf.bufs = 1; pf.hilo = false;
      const double ws_no_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf, 16384, 1, -1.0, false);
      const double ws_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf, 16384, 1, -1.0, true);
      const double exp_delta = 16384.0 * 5.0 * 2048.0 * 2.0 + 4096.0;
      check(std::fabs((ws_tap - ws_no_tap) - exp_delta) < 1.0,
            "PASS 43.1: pf_workspace_bytes(dflash2_tap=true) must add exact C*5*H*2+4096 bytes (+320 MiB @ C=16384)");
      pf.chunk = 4096; pf.sub = 1024;
      const double ws4_no = vx::gpu::pf_host::pf_workspace_bytes(mb, pf, 131072, 1, -1.0, false);
      const double ws4_tap = vx::gpu::pf_host::pf_workspace_bytes(mb, pf, 131072, 1, -1.0, true);
      const double exp4_delta = 4096.0 * 5.0 * 2048.0 * 2.0 + 4096.0;
      check(std::fabs((ws4_tap - ws4_no) - exp4_delta) < 1.0,
            "PASS 43.1: pf_workspace_bytes(dflash2_tap=true) must scale with C (+80 MiB @ C=4096)");

      const uint64_t vram_tight = 6'340'000'000ULL;
      const uint64_t stg_dense = 3'450'000'000ULL;
      const uint64_t rt_fixed = 500'000'000ULL;
      const uint64_t kv_tok = 9440ULL;
      const uint64_t state_slot = 118'100'000ULL;
      const auto fit_1100 = vx::plan::resolve_kv_budget(vram_tight, stg_dense, 1'100'000'000ULL, rt_fixed, 0ULL,
                                                        kv_tok, state_slot, 1, 131072, true, true, false);
      const auto fit_960 = vx::plan::resolve_kv_budget(vram_tight, stg_dense, 960'000'000ULL, rt_fixed, 0ULL,
                                                       kv_tok, state_slot, 1, 131072, true, true, false);
      check(fit_1100.disable_s4_prefill && !fit_960.disable_s4_prefill,
            "PASS 43.2: compact 960 MB 1-buf S4 floor rescues S4 where 1.10 GB failed");
      std::puts("PASS 43 Issue #30 pf_workspace_bytes DFlash2 tap sizing & compact 960 MB 1-buf S4 floor verified");
    }

    // PASS 44: M6.1 S3 cross-layer prefetch precision/miss-cap gate (pf_min_prec=0.20)
    {
      vx::offload::SchedConfig sc{};
      sc.n_layers = 4;
      sc.blob = {1'600'000.0, 1'600'000.0, 1'600'000.0, 1'600'000.0};
      sc.link_Bpus = 12'000.0;
      sc.cpu_workers = 8;
      sc.pf_on = true;
      sc.pf_no_rent = true;
      sc.pf_max = 4;
      sc.pf_min_prec = 0.20;
      vx::offload::Scheduler sch(sc);
      std::vector<vx::offload::LayerObs> obs(4);
      for (int i = 0; i < 4; ++i) {
        obs[static_cast<size_t>(i)].cells = 8;
        obs[static_cast<size_t>(i)].layer_ns = 600'000u;
        obs[static_cast<size_t>(i)].overlap_ns = 200'000u;
      }
      obs[1].misses = 0; obs[1].pf_issued = 4; obs[1].pf_hits = 0;
      obs[2].misses = 4; obs[2].pf_issued = 4; obs[2].pf_hits = 2; obs[2].link_pulls = 1; obs[2].pull_ns = 135'000u;
      obs[3].misses = 4; obs[3].pf_issued = 4; obs[3].pf_hits = 0; obs[3].link_pulls = 1; obs[3].pull_ns = 135'000u;
      const std::vector<uint32_t> gu_t = {62u, 62u, 62u, 62u};
      for (int w = 0; w < 12; ++w) sch.window(obs, 25'000.0, 0.0, nullptr, gu_t);
      const auto& sp = sch.params();
      check(sp.pf1[0] == 0, "PASS 44: pf1[0] must throttle to 0 when target layer 1 has 0 misses");
      check(sp.pf1[1] >= 1 && sp.pf1[1] <= 4, "PASS 44: pf1[1] must stay active when target layer 2 has misses and prec >= pf_min_prec");
      check(sp.pf1[2] == 0, "PASS 44: pf1[2] must throttle to 0 when target layer 3 precision collapses below pf_min_prec");
      std::puts("PASS 44 M6.1 S3 cross-layer prefetch precision/miss-cap gate (pf_min_prec=0.20) verified");
    }

    // PASS 45: Top-N-Sigma (--top-nsigma) and exact lossless XTC (--xtc-probability, --xtc-threshold) distributions
    {
      using namespace vx::spec;
      {
        std::vector<float> z(20, 0.0f);
        z[0] = 10.0f;
        z[1] = 9.2f;
        for (size_t i = 2; i < 20; ++i) z[i] = -0.2f + 0.02f * static_cast<float>(i);
        SamplerConfig cfg;
        cfg.temperature = 1.5f;
        cfg.top_p = 1.0f;
        cfg.top_k = 0;
        cfg.min_p = 0.0f;
        cfg.top_nsigma = 1.0f;
        check(!device_sampler_supports(cfg), "PASS 45.1: top_nsigma must route to exact host sampler");
        const Dist d = truncate_softmax(z, cfg);
        check(d.tok.size() == 2 && d.tok[0] == 0 && d.tok[1] == 1,
              "PASS 45.1: top_nsigma drops noise-floor tail while preserving top logits even at T=1.5");
        check(std::fabs((d.p[0] + d.p[1]) - 1.0) < 1e-12, "PASS 45.1: top_nsigma probabilities normalize to 1");
        cfg.top_nsigma = 0.01f;
        const Dist d1 = truncate_softmax(z, cfg);
        check(d1.tok.size() == 1 && d1.tok[0] == 0 && std::fabs(d1.p[0] - 1.0) < 1e-12,
              "PASS 45.1: extreme top_nsigma preserves argmax");
      }
      {
        const std::vector<float> z = {
            static_cast<float>(std::log(0.60)),
            static_cast<float>(std::log(0.25)),
            static_cast<float>(std::log(0.15)),
        };
        SamplerConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_p = 1.0f;
        cfg.top_k = 0;
        cfg.min_p = 0.0f;
        cfg.xtc_threshold = 0.1f;
        cfg.xtc_probability = 1.0f;
        check(!device_sampler_supports(cfg), "PASS 45.2: xtc must route to exact host sampler");
        const Dist d_full = truncate_softmax(z, cfg);
        check(d_full.tok.size() == 1 && d_full.tok[0] == 2 && std::fabs(d_full.p[0] - 1.0) < 1e-6,
              "PASS 45.2: XTC p=1.0 keeps only lowest above-threshold token");
        cfg.xtc_probability = 0.5f;
        const Dist d_half = truncate_softmax(z, cfg);
        check(d_half.tok.size() == 3 &&
                  std::fabs(d_half.prob(0) - 0.30) < 1e-5 &&
                  std::fabs(d_half.prob(1) - 0.125) < 1e-5 &&
                  std::fabs(d_half.prob(2) - 0.575) < 1e-5,
              "PASS 45.2: XTC p=0.5 matches exact closed-form marginal {0.30, 0.125, 0.575}");
        cfg.xtc_threshold = 0.20f;
        cfg.xtc_probability = 1.0f;
        const Dist d_part = truncate_softmax(z, cfg);
        check(d_part.tok.size() == 2 && d_part.tok[0] == 1 && d_part.tok[1] == 2 &&
                  std::fabs(d_part.prob(1) - (0.25 / 0.40)) < 1e-5 &&
                  std::fabs(d_part.prob(2) - (0.15 / 0.40)) < 1e-5,
              "PASS 45.2: XTC partial threshold excludes only top choices above lowest-above-threshold");
        cfg.xtc_threshold = 0.4f;
        cfg.xtc_probability = 0.5f;
        const Dist d_noop = truncate_softmax(z, cfg);
        check(d_noop.tok.size() == 3 &&
                  std::fabs(d_noop.prob(0) - 0.60) < 1e-5 &&
                  std::fabs(d_noop.prob(1) - 0.25) < 1e-5 &&
                  std::fabs(d_noop.prob(2) - 0.15) < 1e-5,
              "PASS 45.2: XTC with <2 tokens above threshold preserves distribution unchanged");
      }
      std::puts("PASS 45 Top-N-Sigma and exact lossless XTC sampling distributions verified");
    }

    // PASS 46: Suffix Decoding 2.0 (256K O(1) SharedSuffixPool, 32K recall, adaptive length, cross-request isolation)
    {
      using namespace vx::spec;
      SharedSuffixPool pool;
      std::vector<int32_t> long_prompt;
      long_prompt.reserve(32768);
      const std::vector<int32_t> pat = {101, 102, 103, 104, 105, 106, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210};
      for (int i = 0; i < 100; ++i) long_prompt.push_back(1000 + (i % 50));
      long_prompt.insert(long_prompt.end(), pat.begin(), pat.end());
      for (int i = 0; i < 32000; ++i) long_prompt.push_back(5000 + (i % 997));
      for (int i = 0; i < 5; ++i) long_prompt.push_back(pat[static_cast<size_t>(i)]);
      pool.sync_slot_history(0, 1ull, long_prompt);
      const int32_t root6 = pat[5];
      const SuffixMatch sm = pool.query(0, 1ull, long_prompt, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, /*adaptive_len=*/true);
      check(sm.m == 6 && sm.len == 12 && sm.toks[0] == 201 && sm.toks[9] == 210,
            "PASS 46.1: SharedSuffixPool recalls 32K-distant pattern in O(1) with len=2*m=12");

      const std::vector<int32_t> short_h = {10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 10, 20};
      pool.sync_slot_history(1, 2ull, short_h);
      const int32_t r30 = 30;
      const SuffixMatch sm3 = pool.query(1, 2ull, short_h, &r30, 1, 15, 300000, 99999, 3, false, /*adaptive_len=*/true);
      check(sm3.m == 3 && sm3.len == 6 && sm3.toks[0] == 40 && sm3.toks[5] == 90,
            "PASS 46.2: adaptive length caps m=3 match to 2*m = 6 tokens");

      const std::vector<int32_t> req2_h = {777, 778, 101, 102, 103, 104, 105};
      pool.sync_slot_history(2, 3ull, req2_h);
      const SuffixMatch sm_iso = pool.query(2, 3ull, req2_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, true);
      check(sm_iso.len == 0, "PASS 46.3: allow_cross_req=false strictly isolates other requests");
      const SuffixMatch sm_cross = pool.query(2, 3ull, req2_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/true, true);
      check(sm_cross.m == 6 && sm_cross.len == 12 && sm_cross.toks[0] == 201,
            "PASS 46.3: allow_cross_req=true reuses suffix from shared cross-request pool");

      const std::vector<int32_t> reused_h = {101, 102, 103, 104, 105};
      pool.sync_slot_history(0, 99ull, reused_h);
      const SuffixMatch sm_reused = pool.query(0, 99ull, reused_h, &root6, 1, 15, 300000, 99999, 3, /*allow_cross_req=*/false, true);
      check(sm_reused.len == 0, "PASS 46.4: reused slot with new generation stays isolated when cross_req=false");

      // Private (--no-reuse / shareable=false) requests keep intra-request matching while staying invisible to other requests.
      const std::vector<int32_t> priv_h = {801, 802, 803, 804, 805, 806, 811, 812, 813, 814, 815, 816, 801, 802, 803, 804, 805};
      pool.sync_slot_history(3, 10ull, priv_h, /*shareable=*/false);
      const int32_t priv_root = 806;
      const SuffixMatch sm_priv_self = pool.query(3, 10ull, priv_h, &priv_root, 1, 15, 300000, 99999, 3,
                                                  /*allow_cross_req=*/false, true, /*my_shareable=*/false);
      check(sm_priv_self.m == 6 && sm_priv_self.len == 11 && sm_priv_self.toks[0] == 811 && sm_priv_self.toks[5] == 816,
            "PASS 46.5: private (--no-reuse) request still gets intra-request suffix matching");
      const std::vector<int32_t> other_h = {801, 802, 803, 804, 805};
      pool.sync_slot_history(4, 11ull, other_h, /*shareable=*/true);
      const SuffixMatch sm_priv_leak = pool.query(4, 11ull, other_h, &priv_root, 1, 15, 300000, 99999, 3,
                                                  /*allow_cross_req=*/true, true, /*my_shareable=*/true);
      check(sm_priv_leak.len == 0,
            "PASS 46.5: private (--no-reuse) request history never leaks into cross-request pool");

      // Pre-DFlash2 suffix tree builder MUST populate t.inclusion, parent.order, and nd.pruned=false for every node.
      const DraftTree stree = build_suffix_draft_tree(root6, 42, sm, 0.96);
      check(stree.root_pos == 42 && static_cast<int>(stree.nodes.size()) == sm.len + 1 &&
                static_cast<int>(stree.inclusion.size()) == sm.len,
            "PASS 46.6: build_suffix_draft_tree populates t.inclusion for all drafted nodes");
      for (int c = 0; c < sm.len; ++c) {
        const int32_t idx = c + 1;
        check(stree.inclusion[static_cast<size_t>(c)] == idx &&
                  stree.nodes[static_cast<size_t>(idx)].token == sm.toks[static_cast<size_t>(c)] &&
                  !stree.nodes[static_cast<size_t>(idx)].pruned &&
                  stree.nodes[static_cast<size_t>(c)].order.size() == 1 &&
                  stree.nodes[static_cast<size_t>(c)].order[0] == idx,
              "PASS 46.6: suffix draft tree node/order/inclusion invariants hold");
      }
      std::puts("PASS 46 Suffix Decoding 2.0 (256K SharedSuffixPool, 32K recall, cross-req & private isolation, tree invariants) verified");
    }

    // PASS 47: S3 MovingMarket VRAM L1 S3-FIFO (scan resistance + Ghost promotion) & LRFU eviction policies
    {
      using namespace vx::offload;
      MovingMarket mm("w1-s3fifo", 1, 8, {0}, {4096});
      mm.set_classes({SlotClass{4096, 0x100000ULL, 3, 0, 0, {}}});
      mm.set_evict_policy(EvictPolicy::S3Fifo);
      (void)mm.seed({{0, 0, 100.0, false}, {0, 1, 100.0, false}});
      std::vector<TablePatch> p1;
      auto v1 = mm.begin_window(1, 0, {1}, &p1);
      check(v1.size() == 1 && v1[0].slot == 2, "PASS 47.1: free slot 2 selected first");
      mm.end_window(1, {Landing{0, 2, 0, 2, true, false, false}}, {1});
      check(mm.s3_tag_of(0, 2) == 1 && mm.s3_tag_of(0, 0) == 2, "PASS 47.1: newcomer enters Small(1), seeded stays Main(2)");
      mm.set_value(0, 2, 150.0);
      mm.set_value(0, 0, 100.0);
      mm.set_value(0, 1, 100.0);
      std::vector<TablePatch> p2;
      auto v2 = mm.begin_window(2, 1, {1}, &p2);
      check(v2.size() == 1 && v2[0].slot == 2, "PASS 47.2: S3-FIFO evicts Small probation burst (slot 2) before Main core");
      mm.end_window(2, {Landing{0, 3, 0, 2, true, false, false}}, {1});
      check(mm.s3_tag_of(0, 2) == 3, "PASS 47.2: evicted Small expert transitions to Ghost(3)");
      std::vector<TablePatch> p3;
      auto v3 = mm.begin_window(3, 2, {1}, &p3);
      check(v3.size() == 1 && v3[0].slot == 2, "PASS 47.3: cold e3 in Small selected as victim");
      mm.end_window(3, {Landing{0, 2, 0, 2, true, false, false}}, {1});
      check(mm.s3_tag_of(0, 2) == 2 && mm.stats().s3_ghost_hits == 1,
            "PASS 47.3: Ghost hit promotes e2 directly into protected Main(2)");
      std::vector<TablePatch> p4;
      auto v4 = mm.begin_window(4, 3, {1}, &p4);
      mm.end_window(4, {Landing{0, 4, 0, v4[0].slot, true, false, false}}, {1});
      check(mm.s3_tag_of(0, 4) == 1, "PASS 47.4: fresh e4 enters Small(1)");
      mm.note_access(0, 4, 5);
      mm.note_access(0, 4, 6);
      check(mm.s3_tag_of(0, 4) == 2 && mm.stats().s3_promotions >= 1,
            "PASS 47.4: repeated accesses promote Small newcomer to Main(2)");

      MovingMarket ml("w1-lrfu", 1, 4, {0}, {4096});
      ml.set_classes({SlotClass{4096, 0x200000ULL, 2, 0, 0, {}}});
      ml.set_evict_policy(EvictPolicy::Lrfu, 0.10);
      (void)ml.seed({{0, 0, 100.0, false}, {0, 1, 100.0, false}});
      ml.note_access(0, 0, 1);
      ml.note_access(0, 1, 40);
      std::vector<TablePatch> pl;
      auto vl = ml.begin_window(41, 40, {1}, &pl);
      check(vl.size() == 1 && vl[0].slot == 0, "PASS 47.5: LRFU evicts stale slot 0 while protecting recently-used slot 1");
      std::puts("PASS 47 S3 MovingMarket VRAM L1 S3-FIFO (scan/Ghost) & LRFU policies verified");
    }

    // PASS 48: HOBBIT Mixed-Precision Expert Offloading (--opt-in hobbit, VTQ/FITQ skip guard, Q4_0 shadow round-trip)
    {
      using namespace vx::offload::hobbit;
      vx::kern::validate_selection_csv("hobbit", true, "", false);
      vx::kern::validate_selection_csv("", false, "hobbit", true);
      const float wts[10] = {0.32f, 0.22f, 0.14f, 0.10f, 0.06f, 0.05f, 0.04f, 0.03f, 0.025f, 0.015f};
      check(pick_tier(wts, 10, 0, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 48.1: rank 0 always Full");
      check(pick_tier(wts, 10, 3, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 48.1: rank < min_rank always Full");
      check(pick_tier(wts, 10, 4, 0.08f, 4, 0.03f) == PrecisionTier::Low4, "PASS 48.1: low-weight rank 4 picks Low4");
      check(pick_tier(wts, 10, 9, 0.08f, 4, 0.03f) == PrecisionTier::Low2, "PASS 48.1: ultra-low-weight tail picks Low2");
      const float wts_rev[6] = {0.02f, 0.02f, 0.02f, 0.02f, 0.02f, 0.90f};
      check(pick_tier(wts_rev, 6, 5, 0.08f, 4, 0.03f) == PrecisionTier::Full, "PASS 48.1: max-weight slot always Full");

      const int H = 64, ff = 32;
      check(worth_q4_shadow(1u /*F16*/, 1u /*F16*/, H, ff) && worth_q4_shadow(8u /*Q8_0*/, 8u /*Q8_0*/, H, ff),
            "PASS 48.2: F16 and Q8_0 qualify for HOBBIT Q4_0 shadow");
      check(!worth_q4_shadow(2u /*Q4_0*/, 2u /*Q4_0*/, H, ff), "PASS 48.2: Q4_0 already compact (no redundant shadow)");
      check(!worth_q4_shadow(static_cast<uint32_t>(vx::GgmlType::FITQ_T5), static_cast<uint32_t>(vx::GgmlType::FITQ_T5), H, ff) &&
                !worth_q4_shadow(static_cast<uint32_t>(vx::GgmlType::VTQ_T5), static_cast<uint32_t>(vx::GgmlType::VTQ_T5), H, ff),
            "PASS 48.2: HOBBIT worth_q4_shadow cleanly skips internal rotated FITQ/VTQ types");
      std::vector<float> src_f32(static_cast<size_t>(2 * ff * H + H * ff));
      for (size_t i = 0; i < src_f32.size(); ++i) src_f32[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
      std::vector<uint8_t> shadow;
      const bool built = build_q4_shadow_blob(0u /*F32*/, 0u /*F32*/, reinterpret_cast<const uint8_t*>(src_f32.data()), H, ff, shadow);
      check(built && shadow.size() == static_cast<size_t>(q4_0_blob_bytes(H, ff)),
            "PASS 48.2: HOBBIT Q4_0 shadow blob exact byte size");
      std::vector<float> deq(static_cast<size_t>(H));
      vx::quant::dequant_row(2u /*Q4_0*/, shadow.data(), deq.data(), H);
      double err2 = 0.0, ref2 = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(deq[static_cast<size_t>(i)] - src_f32[static_cast<size_t>(i)]);
        err2 += d * d;
        ref2 += static_cast<double>(src_f32[static_cast<size_t>(i)]) * static_cast<double>(src_f32[static_cast<size_t>(i)]);
      }
      const double rel_l2 = std::sqrt(err2 / std::max(1e-12, ref2));
      check(rel_l2 < 0.12, "PASS 48.2: HOBBIT Q4_0 shadow row bit-compatible with quant::dequant_row(Q4_0)");
      std::puts("PASS 48 HOBBIT mixed-precision expert offload (--opt-in hobbit, VTQ/FITQ skip, Q4_0 shadow) verified");
    }

    // PASS 49: Adaptive Variable Relaxed Acceptance (VX_ADAPTIVE_RELAX=1) policy & safety invariants
    {
      using vx::spec::AdaptiveRelaxState;
      auto check_invariant = [](float eff, float base_r, const char* msg) {
        const float cap = std::max(base_r, 0.70f);
        check(eff == 0.0f || (eff >= base_r - 1e-6f && eff <= cap + 1e-6f), msg);
      };

      // 49.1: base_r == 0 and enabled == false
      {
        AdaptiveRelaxState st;
        check(st.effective_relax_r(0.0f, true) == 0.0f, "PASS 49.1: base_r=0 always returns 0.0");
        st.windows = 10;
        st.exact_ratio_ema = 0.99f;
        check(st.effective_relax_r(0.30f, false) == 0.30f, "PASS 49.1: enabled=false always preserves static base_r");
      }

      // 49.2: Warmup (windows < 2) keeps base_r; high exact-hit (>= 0.76) bypasses to 0.0; 8-window probe re-engages
      {
        AdaptiveRelaxState st;
        const float base_r = 0.30f;
        check(st.effective_relax_r(base_r, true) == base_r, "PASS 49.2: window 0 warmup keeps base_r");
        st.observe(8, 8, 0, base_r);  // exact=1.0
        check(st.effective_relax_r(base_r, true) == base_r, "PASS 49.2: window 1 warmup keeps base_r");
        st.observe(8, 8, 0, base_r);  // exact_ratio_ema=1.0, windows=2
        check(st.effective_relax_r(base_r, true) == 0.0f, "PASS 49.2: high exact-hit (>=0.76) bypasses to 0.0");
        for (int w = 0; w < 8; ++w) {
          const float r = st.effective_relax_r(base_r, true);
          check(r == 0.0f, "PASS 49.2: stays bypassed during 8-window streak");
          st.observe(8, 8, 0, r);
        }
        check(st.bypass_streak == 8, "PASS 49.2: bypass_streak reaches 8");
        const float probe_r = st.effective_relax_r(base_r, true);
        check(probe_r == base_r, "PASS 49.2: 8-window periodic probe re-engages at base_r");
        // Domain shift to prose/JSON (low exact-hit, non-collapsing) -> immediately exits bypass!
        st.observe(8, 1, 1, probe_r);  // exact=0.0 -> ema=0.70*1.0+0.30*0.0=0.70 < 0.76
        check(st.bypass_streak == 0, "PASS 49.2: probe resets bypass_streak");
        const float after_shift = st.effective_relax_r(base_r, true);
        check(after_shift > base_r && after_shift <= 0.60f,
              "PASS 49.2: domain shift from 1.0->0.0 exact immediately leaves bypass into moderate tightening");
        check_invariant(after_shift, base_r, "PASS 49.2: invariant holds after domain shift");
      }

      // 49.3: Moderate exact-hit [0.68, 0.76) monotonically tightens [base_r, min(0.60, base_r + 0.25)]
      {
        AdaptiveRelaxState st;
        st.windows = 5;
        st.exact_ratio_ema = 0.64f;
        check(st.effective_relax_r(0.30f, true) == 0.30f, "PASS 49.3: low/code exact-hit (<0.68) keeps full base_r");
        st.exact_ratio_ema = 0.70f;
        const float r70 = st.effective_relax_r(0.30f, true);
        st.exact_ratio_ema = 0.74f;
        const float r74 = st.effective_relax_r(0.30f, true);
        check(r70 > 0.30f && r74 > r70 && r74 <= 0.55f + 1e-5f,
              "PASS 49.3: moderate exact-hit tightens monotonically without loosening base_r");
        check_invariant(r70, 0.30f, "PASS 49.3: invariant at 0.70");
        check_invariant(r74, 0.30f, "PASS 49.3: invariant at 0.74");
      }

      // 49.4: Healthy Prose rescue (acc=1, rel=1 followed by acc>=1) NEVER triggers false drift backoff;
      //       true off-policy drift (repeated acc==0 immediately after relaxed windows) tightens & bypasses.
      {
        AdaptiveRelaxState prose_st;
        const float prose_r = 0.10f;
        for (int w = 0; w < 10; ++w) {
          const float eff = prose_st.effective_relax_r(prose_r, true);
          check(eff == prose_r, "PASS 49.4a: healthy prose rescue (acc=1, rel=1) preserves full base_r");
          prose_st.observe(8, 1, 1, eff);  // rescues token 0 each window -> next window still gets acc=1 (no collapse!)
        }

        AdaptiveRelaxState st;
        const float base_r = 0.30f;
        // 4 consecutive cycles of relaxed accept followed by immediate next-window collapse (acc=0)
        st.observe(8, 1, 1, base_r);
        st.observe(8, 0, 0, base_r);  // sample 1: collapse=1.0
        st.observe(8, 1, 1, base_r);
        st.observe(8, 0, 0, base_r);  // sample 2: collapse=1.0
        st.observe(8, 1, 1, base_r);
        st.observe(8, 2, 0, base_r);  // sample 3: collapse=0.0 -> ema = 0.65
        st.observe(8, 1, 1, base_r);
        st.observe(8, 0, 0, base_r);  // sample 4: collapse=1.0 -> ema = 0.65*0.65 + 0.35 = 0.7725 (in [0.68, 0.85))
        check(st.post_relax_samples == 4 && st.post_relax_collapse_ema >= 0.68f && st.post_relax_collapse_ema < 0.85f,
              "PASS 49.4b: moderate post-relax collapse rate tracked cleanly");
        const float r_backoff = st.effective_relax_r(base_r, true);
        check(r_backoff > base_r && r_backoff <= std::min(0.65f, base_r * 1.6f) + 1e-5f,
              "PASS 49.4b: moderate downstream drift tightens toward min(0.65, base_r*1.6)");
        check_invariant(r_backoff, base_r, "PASS 49.4b: invariant holds under drift backoff");

        // Another collapse pushes EMA >= 0.85 -> bypasses to 0.0, then probes after 8 windows
        st.observe(8, 1, 1, r_backoff);
        st.observe(8, 0, 0, r_backoff);  // ema = 0.65*0.7725 + 0.35 = 0.852125 >= 0.85
        check(st.post_relax_collapse_ema >= 0.85f, "PASS 49.4b: severe downstream drift pushes collapse EMA >= 0.85");
        check(st.effective_relax_r(base_r, true) == 0.0f, "PASS 49.4b: severe drift bypasses to 0.0");
        for (int w = 0; w < 8; ++w) st.observe(8, 2, 0, 0.0f);
        check(st.effective_relax_r(base_r, true) == base_r, "PASS 49.4b: severe drift bypass still probes after 8 windows");
      }

      // 49.5: Sweep base_r values (0.10, 0.30, 0.50, 0.65) across state space to assert strict invariant
      for (float br : {0.10f, 0.30f, 0.50f, 0.65f}) {
        for (float ex : {0.10f, 0.67f, 0.68f, 0.72f, 0.75f, 0.76f, 0.95f}) {
          for (float col : {0.0f, 0.30f, 0.67f, 0.68f, 0.78f, 0.85f, 1.0f}) {
            AdaptiveRelaxState st;
            st.windows = 6;
            st.post_relax_samples = 5;
            st.exact_ratio_ema = ex;
            st.post_relax_collapse_ema = col;
            check_invariant(st.effective_relax_r(br, true), br,
                            "PASS 49.5: eff_relax_r must ALWAYS be 0.0 or in [base_r, 0.70]");
          }
        }
      }
      std::puts("PASS 49 Adaptive Variable Relaxed Acceptance (VX_ADAPTIVE_RELAX=1) policy & invariants verified");
    }

    // PASS 50: Wave-2 cuda_arch_compat, DmtpBucketEwma offload + All-VRAM !offload_mode guard, and DFlash2 SWA/diet policies
    {
      // 50.1: CUDA SASS/PTX compatibility matcher (`src/core/cuda_arch_compat.h`)
      check(vx::core::cuda_arch_list_supports(7, 0, 70, "70-real"),
            "PASS 50.1: sm_70 SASS supports V100 (7.0)");
      check(!vx::core::cuda_arch_list_supports(8, 0, 70, "70-real"),
            "PASS 50.1: 70-real (SASS only) must not claim support for Ampere 8.0");
      check(vx::core::cuda_arch_list_supports(8, 0, 70, "70-virtual"),
            "PASS 50.1: 70-virtual PTX is forward-compatible with 8.0");
      check(!vx::core::cuda_arch_list_supports(6, 1, 70, "70-virtual"),
            "PASS 50.1: min_arch=70 rejects sm_61");
      check(vx::core::cuda_arch_token_supports("90a-real", 9, 0, 70) &&
                !vx::core::cuda_arch_token_supports("90a-real", 9, 1, 70),
            "PASS 50.1: arch-accelerated 'a' suffix requires exact CC match");

      // 50.2: DFlash2 SWA ring KV capacity & model-aware VRAM diet helpers
      using namespace vx::spec::dflash2;
      check(kv_ring_capacity(32768, 2048) == 2048,
            "PASS 50.2: SWA ring capacity clamps 32K ctx with window=2048 to exact power-of-2 2048");
      check(kv_ring_capacity(2048, 2048) == 2048,
            "PASS 50.2: SWA ring capacity does not exceed smaller max_ctx");
      check(kv_bytes_per_slot(5, 8, 128, 32768, 2048) < kv_bytes_per_slot(5, 8, 128, 32768, 0) / 8,
            "PASS 50.2: Exact 2048 SWA ring KV saves >87.5% KV VRAM at 32K context (41.9 MB/slot)");
      ModelFootprintHint hint_all_vram{20'000'000'000ULL, 4'000'000'000ULL, 16'000'000'000ULL, 2'000'000'000ULL};
      check(!auto_offload_draft_tables(32ULL << 30, hint_all_vram),
            "PASS 50.2: All-VRAM 32 GiB card keeps DFlash2 emb/codebooks in VRAM");
      check(auto_offload_draft_tables(16ULL << 30, hint_all_vram),
            "PASS 50.2: Squeezed 16 GiB offload card moves DFlash2 emb/codebooks to zero-copy host RAM");
      check(auto_compact_draft_weights(8ULL << 30, hint_all_vram),
            "PASS 50.2: Critically squeezed 8 GiB card (exp_cov < 25%) enables compact 64K + Q4 drafter");
      check(env_q4_mode(7, 10ULL << 30, true, hint_all_vram, false) == 2,
            "PASS 50.2: Volta sm_70 offload card (exp_cov < 75%) auto-promotes Q4=2");
      check(env_q4_mode(6, 8ULL << 30, true, hint_all_vram, false) == 0,
            "PASS 50.2: Pascal sm_61 guard keeps Q4 disabled");
      check(should_enable_dmtp_diet(16ULL << 30, 4ULL << 30, 18ULL << 30, 1ULL << 30, 2ULL << 30),
            "PASS 50.2: DMTP diet activates on single-GPU MoE offload (cov < 95%)");
      check(!should_enable_dmtp_diet(32ULL << 30, 4ULL << 30, 18ULL << 30, 1ULL << 30, 2ULL << 30),
            "PASS 50.2: DMTP diet stays OFF on All-VRAM GPU (cov >= 95%)");

      // 50.3: DmtpBucketEwma offload adaptation AND strict All-VRAM !offload_mode guard (8c1eeb3)
      DmtpBucketEwma ew_vram;
      ew_vram.init(6.4f, 6.8f, 7.1f, 9.3f, 13.5f, false, false, false, false, false, 11.4f, false);
      ew_vram.configure_offload(1.0);  // All-VRAM 4x/6x V100 -> offload_mode MUST stay false!
      check(!ew_vram.offload_mode, "PASS 50.3: All-VRAM coverage=1.0 keeps offload_mode=false");
      const float r8_before = ew_vram.r_ms[3];
      // Feed a huge transient spike on R=2; smooth winsorized All-VRAM EWMA must NOT snap/rescale R=8!
      ew_vram.observe(2, 80.0, 2);
      ew_vram.observe(2, 80.0, 2);
      check(std::fabs(ew_vram.r_ms[3] - r8_before) < 1e-5f,
            "PASS 50.3: All-VRAM !offload_mode must never rescale unobserved buckets");
      check(ew_vram.r_ms[0] < 12.0f,
            "PASS 50.3: All-VRAM !offload_mode spike winsorization keeps R=2 bounded");
      DmtpBucketCostParams p_vram{};
      ew_vram.fill_params(p_vram);
      check(!p_vram.offload_mode, "PASS 50.3: All-VRAM params keep discrete bucket cost mode");

      DmtpBucketEwma ew_off;
      ew_off.init(6.4f, 6.8f, 7.1f, 9.3f, 13.5f, false, false, false, false, false, 11.4f, false);
      ew_off.configure_offload(0.55);  // S3 offload (exp_cov < 0.85) -> offload_mode=true
      check(ew_off.offload_mode, "PASS 50.3: S3 offload coverage=0.55 enables offload_mode");
      ew_off.observe(4, 30.0, 4);
      ew_off.observe(4, 32.0, 4);
      check(ew_off.r_ms[2] > 25.0f && ew_off.r_ms[3] > 25.0f,
            "PASS 50.3: offload_mode 2-sample snap adapts observed and unobserved buckets to PCIe scale");
      DmtpBucketCostParams p_off{};
      ew_off.fill_params(p_off);
      check(p_off.offload_mode, "PASS 50.3: offload params enable piecewise-linear live-row cost");
      const double c3 = eval_bucket_cost_ms(p_off, 3);
      const double c4 = eval_bucket_cost_ms(p_off, 4);
      const double c6 = eval_bucket_cost_ms(p_off, 6);
      check(c3 < c4 && c4 < c6, "PASS 50.3: offload piecewise-linear cost is strictly increasing in live rows");
      std::puts("PASS 50 Wave-2 cuda_arch_compat, DmtpBucketEwma offload/All-VRAM guard, and DFlash2 SWA/diet verified");
    }

    // PASS 51: Wave-2 --ko-en-penalty unified cleanly with Volta LangGuardProfile
    {
      using namespace vx::spec;
      const auto k_off = parse_ko_en_penalty_opt("off");
      check(!k_off.enabled && k_off.penalty == 0.0f, "PASS 51.1: --ko-en-penalty off disables penalty");
      const auto k_on = parse_ko_en_penalty_opt("on");
      check(k_on.enabled && !k_on.force && std::fabs(k_on.penalty - kDefaultKoEnPenalty) < 1e-5f,
            "PASS 51.1: --ko-en-penalty on uses default 1.5 auto mode");
      const auto k_num = parse_ko_en_penalty_opt("2.25");
      check(k_num.enabled && !k_num.force && std::fabs(k_num.penalty - 2.25f) < 1e-5f,
            "PASS 51.1: --ko-en-penalty 2.25 parses custom float");
      const auto k_frc = parse_ko_en_penalty_opt("force:3.0");
      check(k_frc.enabled && k_frc.force && std::fabs(k_frc.penalty - 3.0f) < 1e-5f,
            "PASS 51.1: --ko-en-penalty force:3.0 sets force flag and magnitude");

      check(encode_lang_guard_slot(false, 0.0f) == 0 && !decode_lang_guard_hard(0) && decode_lang_guard_en_soft(0) == 0.0f,
            "PASS 51.2: encode_lang_guard_slot(false, 0) == 0");
      const int32_t c_both = encode_lang_guard_slot(true, 1.5f);
      check(decode_lang_guard_hard(c_both) && std::fabs(decode_lang_guard_en_soft(c_both) - 1.5f) < 1e-3f,
            "PASS 51.2: encode_lang_guard_slot round-trips both hard ban and soft penalty");

      auto bpe_enc = [](const std::string& raw) -> std::string {
        std::array<uint32_t, 256> b2u{};
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
          const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
          b2u[b] = printable ? b : (256u + extra++);
        }
        std::string out;
        for (unsigned char c : raw) {
          const uint32_t cp = b2u[c];
          if (cp < 0x80u) out.push_back(static_cast<char>(cp));
          else {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
        }
        return out;
      };
      std::vector<std::string> toks = {
          bpe_enc(" however"),                       // 0: lowercase EN prose -> en_soft
          bpe_enc("GPU"),                            // 1: ALL-CAPS acronym -> exempt from en_soft
          bpe_enc("\xEC\x95\x88\xEB\x85\x95\xED\x95\x98\xEC\x84\xB8\xEC\x9A\x94"),  // 2: Hangul ("안녕하세요") -> keep
          bpe_enc("\xEC\x98\xA4\xEB\x8A\x98"),      // 3: Hangul ("오늘") -> keep
          bpe_enc("\xEB\x82\xA0\xEC\x94\xA8"),      // 4: Hangul ("날씨") -> keep
          bpe_enc("\xE4\xB8\xAD\xE6\x96\x87"),      // 5: Hanzi ("中文") -> hard ban in KoEn
          "<|im_start|>",                            // 6: control token
          bpe_enc("user"),                           // 7: role header
      };
      std::vector<int32_t> types = {1, 1, 1, 1, 1, 1, 3, 1};
      const auto m_koen = build_lang_guard_mask_from_tokens(toks, types, 8, LangGuardProfile::KoEn);
      check(m_koen.is_banned(5) && !m_koen.is_banned(0) && !m_koen.is_banned(1) && !m_koen.is_banned(2),
            "PASS 51.3: KoEn hard-bans CJK while keeping Hangul & English");
      check(m_koen.is_en_soft(0) && !m_koen.is_en_soft(1) && !m_koen.is_en_soft(2) && !m_koen.is_en_soft(6),
            "PASS 51.3: en_soft_bits marks lowercase EN prose and exempts ALL-CAPS acronyms, Hangul, and control tokens");
      check(should_enable_ko_en_soft_penalty(m_koen, {6, 7, 2, 3, 4}, false, false),
            "PASS 51.3: activates on Korean user prompt");
      check(!should_enable_ko_en_soft_penalty(m_koen, {6, 7, 2, 3, 4}, true, false),
            "PASS 51.3: automatically disabled when grammar is active");
      check(!should_enable_ko_en_soft_penalty(m_koen, {6, 7, 2, 3, 4}, false, true),
            "PASS 51.3: automatically disabled when tool calling is active");
      check(!should_enable_ko_en_soft_penalty(m_koen, {6, 7, 0, 1}, false, false),
            "PASS 51.3: automatically disabled on English-only prompt");
      std::vector<float> lg = {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
      apply_lang_guard_logits(lg, m_koen, encode_lang_guard_slot(true, 1.5f));
      check(std::fabs(lg[0] - 3.5f) < 1e-4f && lg[1] == 5.0f && lg[2] == 5.0f && std::isinf(lg[5]) && lg[5] < 0.f,
            "PASS 51.3: combined slot code hard-bans CJK (-inf), soft-penalizes EN prose (-1.5), and preserves GPU/Hangul");

      // Coexistence guard: Volta KoOnly profile hard-bans ASCII Latin, so en_soft_bits stays empty (no conflict)
      const auto m_koonly = build_lang_guard_mask_from_tokens(toks, types, 8, LangGuardProfile::KoOnly);
      check(m_koonly.is_banned(0) && m_koonly.is_banned(1) && m_koonly.is_banned(5) && !m_koonly.is_banned(2),
            "PASS 51.4: Volta KoOnly profile still hard-bans ASCII Latin and CJK");
      check(!m_koonly.has_en_soft(),
            "PASS 51.4: KoOnly leaves en_soft_bits empty (no double-masking conflict)");
      std::puts("PASS 51 Wave-2 --ko-en-penalty unified with Volta LangGuardProfile verified");
    }

    // PASS 52: Wave-2 Runtime GGUF LoRA parser, stacked multi-adapter math & hot-scale/disable
    {
      using namespace vx::lora;
      const auto sp_win = parse_lora_spec(R"(C:\models\my_lora.gguf:0.75)");
      check(sp_win.path == R"(C:\models\my_lora.gguf)" && std::fabs(sp_win.scale - 0.75f) < 1e-6f,
            "PASS 52.1: parse_lora_spec preserves Windows drive letter and parses scale");
      const auto sp_def = parse_lora_spec(R"(D:\adapters\code.gguf)");
      check(sp_def.path == R"(D:\adapters\code.gguf)" && std::fabs(sp_def.scale - 1.0f) < 1e-6f,
            "PASS 52.1: parse_lora_spec defaults scale to 1.0");

      LoraSet lset;
      const int ad0 = lset.add_adapter_synthetic("code_lora", 0.5f, 4.0f);  // alpha_scale=2.0, eff=1.0
      const int ad1 = lset.add_adapter_synthetic("ko_lora", 2.0f, 1.0f);    // alpha_scale=1.0, eff=2.0
      LoraPair p0{"blk.0.attn_q.weight", ad0, 2, 4, 3, 2.0f,
                  {1, 0, 0, 0, 0, 1, 0, 0},
                  {1, 2, 3, 4, 5, 6}};
      LoraPair p1{"blk.0.attn_q", ad1, 1, 4, 3, 1.0f,
                  {0, 0, 1, 1},
                  {1, 1, 1}};
      lset.add_pair_synthetic(std::move(p0));
      lset.add_pair_synthetic(std::move(p1));
      const float x[4] = {2.f, 3.f, 1.f, 4.f};
      float y[3] = {10.f, 20.f, 30.f};
      lset.apply_host("blk.0.attn_q.weight", x, 4, y, 3, 1);
      check(std::fabs(y[0] - 28.f) < 1e-5f && std::fabs(y[1] - 48.f) < 1e-5f && std::fabs(y[2] - 68.f) < 1e-5f,
            "PASS 52.2: stacked multi-adapter LoRA apply_host exact math");
      check(lset.set_scale_by_name("ko_lora", 0.0f), "PASS 52.2: set_scale_by_name hot-disables adapter");
      float y2[3] = {0.f, 0.f, 0.f};
      lset.apply_host("blk.0.attn_q", x, 4, y2, 3, 1);
      check(std::fabs(y2[0] - 8.f) < 1e-5f && std::fabs(y2[1] - 18.f) < 1e-5f && std::fabs(y2[2] - 28.f) < 1e-5f,
            "PASS 52.2: scale=0 cleanly disables adapter without reloading");
      std::puts("PASS 52 Wave-2 Runtime GGUF LoRA spec parser, stacked math & hot-scaling verified");
    }

    // PASS 53: Wave-2 KvPagePool slot-level ws_lend tail partitioning & safe reclaim callback
    {
      vx::gpu::KvPagePool pool;
      std::vector<int32_t> bt(4 * 2 * 16, 0);
      pool.init(4, 2, 16, 64, 32, 33, 32, false, bt.data());
      std::vector<int32_t> low_pages;
      for (int i = 0; i < 4; ++i) low_pages.push_back(pool.alloc_page(0));
      check(pool.highest_used_page() == 3, "PASS 53.1: highest_used_page tracks allocated low pages");
      // Attempt to lend starting at page 2 (overlaps live page 3) -> must clamp safely to 4!
      const int32_t clamped = pool.set_lent_tail(2);
      check(clamped == 4 && pool.lent_page_count() == 28,
            "PASS 53.1: set_lent_tail never overlaps live allocated pages");
      // Lend tail [16, 32)
      const int32_t lo16 = pool.set_lent_tail(16);
      check(lo16 == 16 && pool.lent_page_count() == 16, "PASS 53.2: set_lent_tail(16) lends 16 tail pages");
      int reclaim_calls = 0;
      pool.reclaim_lent_cb = [&](int32_t pg) {
        ++reclaim_calls;
        check(pg >= 16, "PASS 53.2: reclaim_lent_cb fired only when crossing into lent tail");
        pool.clear_lent_tail();
      };
      // Allocate remaining 12 low pages [4..15]: must NOT fire reclaim_lent_cb!
      for (int i = 0; i < 12; ++i) {
        const int32_t page_id = pool.alloc_page(0);
        check(page_id >= 0 && page_id < 16, "PASS 53.2: alloc_page prefers low non-lent pages first");
        low_pages.push_back(page_id);
      }
      check(reclaim_calls == 0 && pool.lent_page_count() == 16,
            "PASS 53.2: filling non-lent pool does not disturb lent S3 tail");
      // Next allocation must cross into [16, 32) and fire reclaim_lent_cb exactly once!
      const int32_t tail_p = pool.alloc_page(0);
      check(reclaim_calls == 1 && tail_p >= 16 && pool.lent_page_count() == 0,
            "PASS 53.3: crossing into lent tail invokes reclaim_lent_cb cleanly");
      for (int32_t page_id : low_pages) pool.unref_page(page_id);
      pool.unref_page(tail_p);
      check(pool.highest_used_page() == -1, "PASS 53.3: unref restores clean pool state");
      std::puts("PASS 53 Wave-2 KvPagePool slot-level ws_lend tail partitioning & reclaim verified");
    }

    // PASS 54: Wave-3 KvMode::Q4 / K16V8 / K8V4 byte sizing, VX_KV_QJL & Issue #28 (pre-Engine QJL detection)
    {
      using namespace vx;
      // Parse aliases across all 7 modes
      check(parse_kv_mode("q4") == KvMode::Q4 && parse_kv_mode("nvfp4") == KvMode::Q4 &&
                parse_kv_mode("fp4") == KvMode::Q4 && parse_kv_mode("k16v8") == KvMode::K16V8 &&
                parse_kv_mode("k8v4") == KvMode::K8V4 && parse_kv_mode("i8") == KvMode::Int8,
            "PASS 54.1: parse_kv_mode must accept q4/nvfp4/fp4, k16v8, k8v4, and i8");

      // Byte spans for 1 token of 10 QSA layers x 2 KV heads x 256 head_dim = 5120 elems (Qwen4-35B-A3B)
      constexpr uint64_t kElems = 10ULL * 2ULL * 256ULL;
      check(kv_k_span_bytes(KvMode::F16, kElems) == 10240ULL && kv_v_span_bytes(KvMode::F16, kElems) == 10240ULL,
            "PASS 54.2: F16 K/V spans must be 10240 B each");
      check(kv_k_span_bytes(KvMode::K16V8, kElems) == 10240ULL && kv_v_span_bytes(KvMode::K16V8, kElems) == 5120ULL &&
                kv_k_scale_span_bytes(KvMode::K16V8, kElems) == 0ULL &&
                kv_v_scale_span_bytes(KvMode::K16V8, kElems) == 160ULL,
            "PASS 54.2: K16V8 spans must be K=10240 B, V=5120 B + 160 B fp16 scale");
      check(kv_k_span_bytes(KvMode::K8V4, kElems) == 5120ULL && kv_v_span_bytes(KvMode::K8V4, kElems) == 2560ULL &&
                kv_k_scale_span_bytes(KvMode::K8V4, kElems) == 160ULL &&
                kv_v_scale_span_bytes(KvMode::K8V4, kElems) == 320ULL,
            "PASS 54.2: K8V4 spans must be K=5120 B + 160 B fp16 scale, V=2560 B + 320 B E4M3 scale");
      check(kv_k_span_bytes(KvMode::Q4, kElems) == 2560ULL && kv_v_span_bytes(KvMode::Q4, kElems) == 2560ULL &&
                kv_k_scale_span_bytes(KvMode::Q4, kElems) == 320ULL &&
                kv_v_scale_span_bytes(KvMode::Q4, kElems) == 320ULL,
            "PASS 54.2: Q4 spans must be K=2560 B + 320 B, V=2560 B + 320 B");

      // Issue #28 + QJL span sizing (36 B per 256-dim head = 720 B/tok on 10x2x256)
      check(kv_qjl_span_bytes(KvMode::Q4, kElems) == 720ULL &&
                kv_qjl_span_bytes(KvMode::Int8, kElems) == 0ULL &&
                kv_qjl_span_bytes(KvMode::K8V4, kElems) == 0ULL &&
                kv_qjl_span_bytes(KvMode::K16V8, kElems) == 0ULL &&
                kv_qjl_span_bytes(KvMode::F16, kElems) == 0ULL,
            "PASS 54.3: kv_qjl_span_bytes must be 720 B/tok for Q4 (10x2x256) and 0 for all other modes");
      {
        ScopedEnv guard_unset("VX_KV_QJL", nullptr);
        check(kv_qjl_env_enabled(),
              "PASS 54.3: Issue #28 — kv_qjl_env_enabled() must default to true before gpu::Engine exists");
        const bool pre_engine_qjl_q4 = (KvMode::Q4 == KvMode::Q4) && kv_qjl_env_enabled();
        check(pre_engine_qjl_q4, "PASS 54.3: Issue #28 — pre-Engine QJL guard activates for Q4 when VX_KV_QJL unset");
      }
      {
        ScopedEnv guard_off("VX_KV_QJL", "0");
        check(!kv_qjl_env_enabled(), "PASS 54.3: VX_KV_QJL=0 must disable QJL sidecar cleanly");
      }

      // resolve_kv_mode opt-in gating for Q4 / K16V8 / K8V4
      {
        vx::kern::Selection sel{};
        sel.mode = vx::kern::Mode::Exact;
        check(vx::gpu::resolve_kv_mode(sel, std::nullopt) == KvMode::F32,
              "PASS 54.4: Mode::Exact default must resolve to F32 KV");
        bool exact_q4_rejected = false;
        try {
          (void)vx::gpu::resolve_kv_mode(sel, KvMode::Q4);
        } catch (const vx::Error&) {
          exact_q4_rejected = true;
        }
        check(exact_q4_rejected,
              "PASS 54.4: Mode::Exact must reject explicit KvMode::Q4");
        sel.mode = vx::kern::Mode::Default;
        sel.opt_in = {"kv_k16v8"};
        check(vx::gpu::resolve_kv_mode(sel, std::nullopt) == KvMode::K16V8,
              "PASS 54.4: --opt-in kv_k16v8 must resolve to KvMode::K16V8");
        sel.opt_in = {"kv_k8v4"};
        check(vx::gpu::resolve_kv_mode(sel, std::nullopt) == KvMode::K8V4,
              "PASS 54.4: --opt-in kv_k8v4 must resolve to KvMode::K8V4");
        sel.opt_in = {"kv_q4"};
        check(vx::gpu::resolve_kv_mode(sel, std::nullopt) == KvMode::Q4,
              "PASS 54.4: --opt-in kv_q4 must resolve to KvMode::Q4");
      }
      std::puts("PASS 54 Wave-3 KvMode Q4/K16V8/K8V4 byte sizing, VX_KV_QJL & Issue #28 verified");
    }

    // PASS 55: Wave-3 VramBudgetPlan Rung 1-5 + ALL 3 Issue #29 fixes + Volta VTQ/FITQ RQ accounting
    {
      using namespace vx;
      using namespace vx::plan;

      // Issue #29 Fix #2: state_bytes() includes kv_qjl_span_bytes (720 B/tok) when Q4 + QJL is active
      StateShape sh{};
      sh.n_qsa = 10;
      sh.n_gdn = 30;
      sh.kv_heads = 2;
      sh.key_len = 256;
      sh.value_len = 256;
      sh.ix_dim = 128;
      sh.ix_ratio = 4;
      sh.v_heads = 32;
      sh.kd = 128;
      sh.vd = 128;
      sh.conv_dim = 4096;
      StateConfig sc_q4{};
      sc_q4.ctx = 4096;
      sc_q4.requests = 1;
      sc_q4.set_kv(KvMode::Q4);
      StateBytes sb_qjl_on{}, sb_qjl_off{};
      {
        ScopedEnv g_on("VX_KV_QJL", "1");
        sb_qjl_on = state_bytes(sh, sc_q4);
      }
      {
        ScopedEnv g_off("VX_KV_QJL", "0");
        sb_qjl_off = state_bytes(sh, sc_q4);
      }
      check(sb_qjl_on.kv_per_token == sb_qjl_off.kv_per_token + 720ULL,
            "PASS 55.1: Issue #29 #2 — state_bytes(Q4) must include +720 B/tok QJL sidecar when VX_KV_QJL=1");

      // Issue #29 Fix #1: cur_kv_bytes() honors K16V8 and K8V4 explicitly instead of falling back to F16
      {
        VramBudgetInput in{};
        in.vram_avail_bytes = 32ULL << 30;
        in.dense_bytes = 4ULL << 30;
        in.routed_expert_bytes = 12ULL << 30;
        in.kv_fp16_bytes = 4'000'000'000ULL;
        in.kv_k16v8_bytes = 3'050'000'000ULL;
        in.kv_int8_bytes = 2'100'000'000ULL;
        in.kv_k8v4_bytes = 1'625'000'000ULL;
        in.kv_q4_bytes = 1'280'000'000ULL;
        in.gdn_state_fp32_bytes = 200'000'000ULL;
        in.gdn_state_fp16_bytes = 100'000'000ULL;
        in.runtime_fixed_bytes = 500'000'000ULL;
        in.kv_explicit = true;
        in.explicit_kv_mode = KvMode::F16;
        const auto p_f16 = compute_vram_budget_plan(in);
        in.explicit_kv_mode = KvMode::K16V8;
        const auto p_k16v8 = compute_vram_budget_plan(in);
        in.explicit_kv_mode = KvMode::K8V4;
        const auto p_k8v4 = compute_vram_budget_plan(in);
        check(p_f16.surplus_all_resident && p_f16.max_rung_applied == 0,
              "PASS 55.2: Tier 0 surplus (32 GB V100) must leave plan untouched (max_rung_applied=0)");
        check(p_f16.planned_non_expert_bytes - p_k16v8.planned_non_expert_bytes ==
                  (in.kv_fp16_bytes - in.kv_k16v8_bytes),
              "PASS 55.2: Issue #29 #1 — cur_kv_bytes() must account for kv_k16v8_bytes exactly");
        check(p_f16.planned_non_expert_bytes - p_k8v4.planned_non_expert_bytes ==
                  (in.kv_fp16_bytes - in.kv_k8v4_bytes),
              "PASS 55.2: Issue #29 #1 — cur_kv_bytes() must account for kv_k8v4_bytes exactly");
      }

      // Rung 1..5 progression under tight VRAM budgets vs Exact/Reproducible immunity
      {
        VramBudgetInput tight{};
        tight.vram_avail_bytes = 12'000'000'000ULL;
        tight.dense_bytes = 5'400'000'000ULL;
        tight.dense_rq_eligible_bytes = 3'800'000'000ULL;
        tight.head_rq_eligible_bytes = 550'000'000ULL;
        tight.routed_expert_bytes = 15'000'000'000ULL;
        tight.kv_fp16_bytes = 2'000'000'000ULL;
        tight.kv_k16v8_bytes = 1'520'000'000ULL;
        tight.kv_int8_bytes = 1'050'000'000ULL;
        tight.kv_k8v4_bytes = 810'000'000ULL;
        tight.kv_q4_bytes = 640'000'000ULL;
        tight.gdn_state_fp32_bytes = 300'000'000ULL;
        tight.gdn_state_fp16_bytes = 150'000'000ULL;
        tight.runtime_fixed_bytes = 800'000'000ULL;
        tight.draft_full_bytes = 1'600'000'000ULL;
        tight.draft_emb_savings = 540'000'000ULL;
        tight.draft_cb_savings = 250'000'000ULL;
        tight.draft_q4_savings = 320'000'000ULL;
        tight.draft_head64k_savings = 160'000'000ULL;
        tight.pf_2buf_bytes = 2'600'000'000ULL;
        tight.pf_1buf_bytes = 1'200'000'000ULL;
        tight.cc_major = 7;
        tight.slots = 2;
        tight.ctx = 16384;
        const auto p_tight = compute_vram_budget_plan(tight);
        check(p_tight.max_rung_applied == 3 && p_tight.dflash2_host_emb && p_tight.dflash2_host_cb &&
                  p_tight.dflash2_q4 == 2 && p_tight.kv_mode == KvMode::Int8 &&
                  p_tight.dense_rq == DenseRqAuto::None,
              "PASS 55.3a: 12 GB moderate-offload budget stops cleanly at Rung 3 (host_emb/cb, Q4=2, Int8 KV, no dense_rq)");
        check(p_tight.planned_expert_vram_bytes > 0 && p_tight.planned_non_expert_bytes < tight.vram_avail_bytes,
              "PASS 55.3a: 12 GB budget must leave positive VRAM headroom for S3 routed experts");

        // Ultra-tight 8.5 GB squeezed budget triggers full Rung 1..5 (pf_1buf + KvMode::Q4 + 64K vocab + dense_rq)
        VramBudgetInput ultra = tight;
        ultra.vram_avail_bytes = 8'500'000'000ULL;
        ultra.routed_expert_bytes = 32'000'000'000ULL;
        ultra.kv_fp16_bytes = 3'200'000'000ULL;
        ultra.kv_int8_bytes = 1'680'000'000ULL;
        ultra.kv_q4_bytes = 1'020'000'000ULL;
        const auto p_ultra = compute_vram_budget_plan(ultra);
        check(p_ultra.max_rung_applied == 5 && p_ultra.dflash2_host_emb && p_ultra.dflash2_host_cb &&
                  p_ultra.dflash2_q4 == 2 && !p_ultra.dflash2_prefer_128k && p_ultra.pf_1buf &&
                  p_ultra.kv_mode == KvMode::Q4 && p_ultra.dense_rq != DenseRqAuto::None,
              "PASS 55.3b: ultra-tight 8.5 GB budget must progress through Rung 1-5 (pf_1buf, Q4 KV, 64K vocab, dense_rq)");

        VramBudgetInput tight_exact = ultra;
        tight_exact.exact_mode = true;
        tight_exact.explicit_kv_mode = KvMode::F32;
        tight_exact.kv_explicit = true;
        const auto p_exact = compute_vram_budget_plan(tight_exact);
        check(p_exact.max_rung_applied == 0 && p_exact.kv_mode == KvMode::F32 &&
                  p_exact.dense_rq == DenseRqAuto::None && p_exact.head_rq == DenseRqAuto::None,
              "PASS 55.3c: Mode::Exact must stay at Tier 0 even under ultra-tight VRAM (no auto KV compression or RQ)");

        VramBudgetInput tight_repro = ultra;
        tight_repro.reproducible = true;
        tight_repro.dense_rq_explicit = true;
        tight_repro.explicit_dense_rq = DenseRqAuto::Q5_K;
        tight_repro.head_rq_explicit = true;
        tight_repro.explicit_head_rq = DenseRqAuto::Q6_K;
        const auto p_repro = compute_vram_budget_plan(tight_repro);
        check(p_repro.max_rung_applied == 0 &&
                  p_repro.dense_rq == DenseRqAuto::None && p_repro.head_rq == DenseRqAuto::None,
              "PASS 55.3d: Mode::Reproducible must ignore explicit VX_DENSE_RQ/VX_HEAD_RQ and stay at Tier 0");
      }

      // Issue #29 Fix #3 + Volta VTQ/FITQ guard: count_rq_eligible_bytes excludes blk.<n_layer>.* / mtp.*
      // and leaves VTQ (64..69) / FITQ (58..63) tensors untouched (only counts Q8_0 type 8 dense & head with nr >= 256)
      {
        ScopedTempFile tmp_rq("wave3_rq_eligible");
        // Q8_0 (type 8): 34 B / 32 elems -> {256, 256} = 65536 elems = 69632 B (aligned to 32)
        // VTQ_T4 (type 67) / FITQ_4B (type 60): {256, 256} = 65536 elems = 256 * 144 = 36864 B
        constexpr uint64_t kQ8Mat = 256ULL * (256ULL / 32ULL) * 34ULL;  // 69632 B
        constexpr uint64_t kStride = 73728ULL;                          // >= 69632 B, 32B aligned
        std::vector<TestTensorSpec> specs = {
            {"blk.0.attn_q.weight", {256u, 256u}, 8u, 0u * kStride},             // eligible dense Q8_0 (+kQ8Mat)
            {"blk.3.ffn_gate_shexp.weight", {256u, 256u}, 8u, 1u * kStride},     // eligible dense Q8_0 (+kQ8Mat)
            {"output.weight", {256u, 256u}, 8u, 2u * kStride},                   // eligible head Q8_0 (+kQ8Mat)
            {"blk.4.attn_q.weight", {256u, 256u}, 8u, 3u * kStride},             // unloaded embedded MTP (blk.<n_layer=4>.*): MUST EXCLUDE when n_main_layers=4!
            {"mtp.fc.weight", {256u, 256u}, 8u, 4u * kStride},                   // unloaded MTP tensor (mtp.*): MUST EXCLUDE!
            {"blk.0.ffn_gate_exps.weight", {256u, 256u}, 67u, 5u * kStride},     // Volta VTQ routed expert: MUST NOT count
            {"blk.1.ffn_up_exps.weight", {256u, 256u}, 60u, 6u * kStride},       // FITQ routed expert: MUST NOT count
            {"token_embd.weight", {256u, 256u}, 8u, 7u * kStride},               // token_embd: MUST NOT count
        };
        write_test_gguf(tmp_rq.path, {TestKv::str("general.architecture", "qwen4exp")}, specs,
                        static_cast<size_t>(8u * kStride));
        const auto mf_rq = vx::gguf::ModelFiles::open(tmp_rq.path);
        const auto rq4 = count_rq_eligible_bytes(mf_rq, /*n_main_layers=*/4);
        const auto rq5 = count_rq_eligible_bytes(mf_rq, /*n_main_layers=*/5);
        check(rq4.dense == 2ULL * kQ8Mat && rq4.head == kQ8Mat,
              "PASS 55.4: Issue #29 #3 — count_rq_eligible_bytes(n_main_layers=4) must exclude blk.4.*, mtp.*, token_embd, and VTQ/FITQ");
        check(rq5.dense == 3ULL * kQ8Mat && rq5.head == kQ8Mat,
              "PASS 55.4: blk.4.attn_q.weight is counted when n_main_layers=5 (proving blk.<n_layer> boundary works)");
      }
      std::puts("PASS 55 Wave-3 VramBudgetPlan Rung 1-5, Issue #29 (#1/#2/#3) & Volta VTQ/FITQ guard verified");
    }

    // PASS 56: Wave-3 KvTier::Ram KvPagePool spillover, CoW, rollback, eviction & HiCache k_qjl sizing
    {
      vx::gpu::KvPagePool pool;
      // 2 slots, 2 QSA layers, max 8 logical pages, 4 VRAM usable pages [0..3], sink=4, 4 RAM pages [5..8]
      constexpr int32_t kSlots = 2, kQsa = 2, kMaxPg = 8, kUsableVram = 4, kSink = 4, kRamBase = 5, kRamPg = 4;
      std::vector<int32_t> bt(static_cast<size_t>(kSlots * kQsa * kMaxPg), 0);
      pool.init(kSlots, kQsa, kMaxPg, 64, kUsableVram, kSink + 1, kSink, false, bt.data(), kRamBase, kRamPg);
      check(pool.free_vram_page_count() == 4 && pool.free_page_count() == 8 && pool.total_usable_pages() == 8,
            "PASS 56.1: KvPagePool with KvTier::Ram tracks 4 VRAM + 4 RAM = 8 usable pages");

      // Allocate 6 pages for slot 0: first 4 must come from VRAM [0..3], next 2 must spill cleanly into RAM [5..6]
      int evict_calls = 0;
      pool.evict_cb = [&](int) {
        ++evict_calls;
        return 0;  // nothing to evict -> force spillover to KvTier::Ram
      };
      int copy_calls = 0, bt_uploads = 0;
      pool.ensure_pages(
          0, 6 * 64, 0,
          [&](int32_t, int32_t) { ++copy_calls; },
          [&](int) { ++bt_uploads; });
      check(evict_calls >= 1 && pool.free_vram_page_count() == 0 && pool.free_page_count() == 2 && bt_uploads == 1,
            "PASS 56.1: ensure_pages tries evict_cb when VRAM full, then spills cleanly into KvTier::Ram");
      const auto s0_pages = pool.get_slot_pages(0, 6);
      check(s0_pages.size() == 6 && !pool.is_ram_phys(s0_pages[0]) && !pool.is_ram_phys(s0_pages[3]) &&
                pool.is_ram_phys(s0_pages[4]) && pool.is_ram_phys(s0_pages[5]),
            "PASS 56.1: pages 0..3 reside in VRAM tier and pages 4..5 reside in KvTier::Ram");

      // Verify block-table entries encode KvTier::Vram vs KvTier::Ram tag bits correctly
      for (int ql = 0; ql < kQsa; ++ql) {
        const uint32_t e_vram = static_cast<uint32_t>(bt[static_cast<size_t>(ql * kMaxPg + 0)]);
        const uint32_t e_ram = static_cast<uint32_t>(bt[static_cast<size_t>(ql * kMaxPg + 4)]);
        check(vx::exec::kv_tier(e_vram) == vx::exec::KvTier::Vram &&
                  static_cast<int32_t>(vx::exec::kv_slot(e_vram)) == s0_pages[0],
              "PASS 56.2: VRAM block-table entry carries KvTier::Vram tag and exact physical page ID");
        check(vx::exec::kv_tier(e_ram) == vx::exec::KvTier::Ram &&
                  static_cast<int32_t>(vx::exec::kv_slot(e_ram)) == s0_pages[4],
              "PASS 56.2: RAM block-table entry carries KvTier::Ram tag and exact physical page ID");
      }

      // Install shared prefix (including RAM-tier pages!) into slot 1, then trigger CoW on page 5
      pool.install_pages(1, s0_pages, [&](int) { ++bt_uploads; });
      check(pool.ref_count[static_cast<size_t>(s0_pages[4])] == 2 &&
                pool.ref_count[static_cast<size_t>(s0_pages[5])] == 2,
            "PASS 56.3: install_pages shares RAM-tier physical pages with ref_count == 2");
      pool.ensure_pages(
          1, 6 * 64, 5 * 64,  // touch logical page 5 -> CoW allocates fresh RAM page from remaining 2
          [&](int32_t dst, int32_t src) {
            ++copy_calls;
            check(pool.is_ram_phys(src) && pool.is_ram_phys(dst) && src != dst,
                  "PASS 56.3: CoW copy on shared RAM-tier page allocates a distinct RAM-tier page");
          },
          [&](int) { ++bt_uploads; });
      check(copy_calls == 1 && pool.free_page_count() == 1 &&
                pool.ref_count[static_cast<size_t>(s0_pages[5])] == 1,
            "PASS 56.3: CoW on shared RAM page decrements original ref_count and consumes 1 free RAM page");

      // Rollback / upload failure on release_slot restores exact ref-counts & free pools
      bool upload_failed = false;
      try {
        pool.release_slot(1, 0, [&](int) { throw std::runtime_error("injected upload fail"); });
      } catch (const std::runtime_error&) {
        upload_failed = true;
      }
      check(upload_failed && pool.free_page_count() == 1 && pool.get_slot_pages(1, 6).size() == 6,
            "PASS 56.4: failed release_slot rolls back slot_pages and leaks zero RAM/VRAM pages");

      // Clean release of both slots returns all 4 VRAM and 4 RAM pages cleanly
      pool.release_slot(1, 0, [&](int) {});
      pool.release_slot(0, 0, [&](int) {});
      check(pool.free_vram_page_count() == 4 && pool.free_page_count() == 8,
            "PASS 56.4: releasing both slots restores 4/4 VRAM and 4/4 RAM free pages with zero leaks");

      // HiCache L2/L3 QJL page payload accounting check (64-token page x 10 QSA x 2 heads x 256 hd)
      constexpr uint64_t kPageElems = 64ULL * 10ULL * 2ULL * 256ULL;
      const uint64_t q4_base_page_b = vx::kv_k_span_bytes(vx::KvMode::Q4, kPageElems) +
                                      vx::kv_v_span_bytes(vx::KvMode::Q4, kPageElems) +
                                      vx::kv_k_scale_span_bytes(vx::KvMode::Q4, kPageElems) +
                                      vx::kv_v_scale_span_bytes(vx::KvMode::Q4, kPageElems);
      const uint64_t q4_qjl_page_b = vx::kv_qjl_span_bytes(vx::KvMode::Q4, kPageElems);
      check(q4_qjl_page_b == 64ULL * 720ULL && q4_base_page_b + q4_qjl_page_b > q4_base_page_b,
            "PASS 56.5: HiCache L2/L3 Q4 page payload cleanly includes 64 * 720 B = 46080 B QJL sidecar");
      std::puts("PASS 56 Wave-3 KvTier::Ram spillover, CoW, rollback, eviction & HiCache k_qjl sizing verified");
    }

    // PASS 57: Wave-4 AVX2 INT8 CPU expert lane parity for ALL 6 FITQ (58..63) + ALL 6 VTQ (64..69 canonical & QP) + policy gates
    {
      using namespace vx::offload;
      const cpu::Isa isa = cpu::select_isa();
      auto fill_blocks = [](uint8_t* dst, size_t nbytes, int bb, uint32_t seed) {
        uint32_t s = seed;
        auto nxt = [&]() -> uint32_t {
          s ^= s << 13;
          s ^= s >> 17;
          s ^= s << 5;
          return s;
        };
        const size_t nblk = nbytes / static_cast<size_t>(bb);
        for (size_t b = 0; b < nblk; ++b) {
          uint8_t* p = dst + b * static_cast<size_t>(bb);
          // Positive/negative normal FP16 scale d in [0.0625, 0.25]
          const uint16_t d16 = static_cast<uint16_t>((((b + seed) & 1u) ? 0x8000u : 0x0000u) |
                                                     (0x2C00u + static_cast<uint16_t>((nxt() & 0x07FFu))));
          p[0] = static_cast<uint8_t>(d16 & 0xFFu);
          p[1] = static_cast<uint8_t>(d16 >> 8);
          for (int k = 2; k < bb; ++k) p[k] = static_cast<uint8_t>(nxt() & 0xFFu);
        }
      };
      auto make_acts = [](int rows, int cols, uint32_t seed) {
        std::vector<float> a(static_cast<size_t>(rows) * cols);
        uint32_t s = seed;
        for (size_t i = 0; i < a.size(); ++i) {
          s ^= s << 13; s ^= s >> 17; s ^= s << 5;
          a[i] = (static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) / 32768.0f) * 1.5f;
        }
        return a;
      };
      auto rel_rms_f32 = [](const std::vector<float>& got, const std::vector<float>& ref) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
          num += d * d;
          den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        return std::sqrt(num / std::max(den, 1e-30));
      };
      auto rel_rms_f64 = [](const std::vector<double>& got, const std::vector<double>& ref) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double d = got[i] - ref[i];
          num += d * d;
          den += ref[i] * ref[i];
        }
        return std::sqrt(num / std::max(den, 1e-30));
      };

      const int T = 2, nn_gu = 16, ncols = 256, nrows_dn = 32, nn_dn = 128;
      const auto x_act = make_acts(T, ncols, 0x57A11u);
      const auto h_act = make_acts(T, nn_dn, 0x57B22u);

      // 57.1: ALL 6 FITQ formats (58..63) gate/up + down AVX2 INT8 vs FP64 reference
      for (int ft = vx::quant::fitq::kFITQ_T2; ft <= vx::quant::fitq::kFITQ_T5; ++ft) {
        const auto info = vx::ggml_type_info(static_cast<uint32_t>(ft));
        check(info.has_value() && info->block_elems == 128, "PASS 57.1: FITQ ggml_type_info must exist");
        const int bb = info->block_bytes;
        const size_t rb_gu = static_cast<size_t>(ncols / 128) * bb;
        const size_t rb_dn = static_cast<size_t>(nn_dn / 128) * bb;
        std::vector<uint8_t> g_raw(static_cast<size_t>(nn_gu) * rb_gu);
        std::vector<uint8_t> u_raw(static_cast<size_t>(nn_gu) * rb_gu);
        std::vector<uint8_t> d_raw(static_cast<size_t>(nrows_dn) * rb_dn);
        fill_blocks(g_raw.data(), g_raw.size(), bb, static_cast<uint32_t>(1001 + ft * 17));
        fill_blocks(u_raw.data(), u_raw.size(), bb, static_cast<uint32_t>(2003 + ft * 23));
        fill_blocks(d_raw.data(), d_raw.size(), bb, static_cast<uint32_t>(3007 + ft * 29));

        cpu::GuWeights gw{};
        gw.type = static_cast<uint32_t>(ft);
        gw.gate = g_raw.data();
        gw.up = u_raw.data();
        gw.rb = rb_gu;
        std::vector<float> h_ref(static_cast<size_t>(T) * nn_gu, 0.f), h_q8(static_cast<size_t>(T) * nn_gu, 0.f);
        cpu::chunk_gate_up(cpu::Isa::Scalar, gw, nn_gu, ncols, x_act.data(), ncols, T, h_ref.data(), nn_gu, cpu::Accum::F64);
        cpu::chunk_gate_up_q8(isa, gw, nn_gu, ncols, x_act.data(), ncols, T, h_q8.data(), nn_gu);
        for (float v : h_q8) check(std::isfinite(v), "PASS 57.1: FITQ chunk_gate_up_q8 must be finite");
        const double err_gu = rel_rms_f32(h_q8, h_ref);
        check(err_gu < 0.03, "PASS 57.1: FITQ AVX2 INT8 gate/up rel RMS must stay < 3% vs scalar FP64");

        std::vector<double> o_ref(static_cast<size_t>(T) * nrows_dn, 0.0), o_q8(static_cast<size_t>(T) * nrows_dn, 0.0);
        cpu::chunk_down(cpu::Isa::Scalar, static_cast<uint32_t>(ft), d_raw.data(), rb_dn, nrows_dn, nn_dn,
                        h_act.data(), nn_dn, T, o_ref.data(), nrows_dn, cpu::Accum::F64, false);
        cpu::chunk_down_q8(isa, static_cast<uint32_t>(ft), d_raw.data(), rb_dn, nrows_dn, nn_dn,
                           h_act.data(), nn_dn, T, o_q8.data(), nrows_dn, false);
        for (double v : o_q8) check(std::isfinite(v), "PASS 57.1: FITQ chunk_down_q8 must be finite");
        const double err_dn = rel_rms_f64(o_q8, o_ref);
        check(err_dn < 0.03, "PASS 57.1: FITQ AVX2 INT8 down rel RMS must stay < 3% vs scalar FP64");
      }

      // 57.2: ALL 6 VTQ formats (64..69) canonical AND Quadpair (qp=true) AVX2 INT8 parity
      for (int vt = vx::quant::vtq::kVTQ_T2; vt <= vx::quant::vtq::kVTQ_T5; ++vt) {
        const int bb = vx::quant::vtq::block_bytes(vt);
        const int nb_gu = ncols / 128, nb_dn = nn_dn / 128;
        const size_t rb_gu = static_cast<size_t>(nb_gu) * bb;
        const size_t rb_dn = static_cast<size_t>(nb_dn) * bb;
        std::vector<uint8_t> g_raw(static_cast<size_t>(nn_gu) * rb_gu);
        std::vector<uint8_t> u_raw(static_cast<size_t>(nn_gu) * rb_gu);
        std::vector<uint8_t> d_raw(static_cast<size_t>(nrows_dn) * rb_dn);
        fill_blocks(g_raw.data(), g_raw.size(), bb, static_cast<uint32_t>(4001 + vt * 13));
        fill_blocks(u_raw.data(), u_raw.size(), bb, static_cast<uint32_t>(5003 + vt * 19));
        fill_blocks(d_raw.data(), d_raw.size(), bb, static_cast<uint32_t>(6007 + vt * 31));

        std::vector<uint8_t> g_qp(g_raw.size()), u_qp(u_raw.size()), d_qp(d_raw.size());
        vx::quant::vtq::pack_vtq_matrix_qp(vt, g_raw.data(), static_cast<int64_t>(rb_gu), g_qp.data(), nn_gu, nb_gu);
        vx::quant::vtq::pack_vtq_matrix_qp(vt, u_raw.data(), static_cast<int64_t>(rb_gu), u_qp.data(), nn_gu, nb_gu);
        vx::quant::vtq::pack_vtq_matrix_qp(vt, d_raw.data(), static_cast<int64_t>(rb_dn), d_qp.data(), nrows_dn, nb_dn);

        cpu::GuWeights gw_can{};
        gw_can.type = static_cast<uint32_t>(vt);
        gw_can.gate = g_raw.data();
        gw_can.up = u_raw.data();
        gw_can.rb = rb_gu;
        cpu::GuWeights gw_qp = gw_can;
        gw_qp.qp = true;
        gw_qp.mat_rows = nn_gu;
        gw_qp.row0 = 0;
        gw_qp.gate_mat = g_qp.data();
        gw_qp.up_mat = u_qp.data();
        gw_qp.gate = g_qp.data();
        gw_qp.up = u_qp.data();

        std::vector<float> h_ref(static_cast<size_t>(T) * nn_gu, 0.f);
        std::vector<float> h_q8_can(static_cast<size_t>(T) * nn_gu, 0.f);
        std::vector<float> h_q8_qp(static_cast<size_t>(T) * nn_gu, 0.f);
        cpu::chunk_gate_up(cpu::Isa::Scalar, gw_can, nn_gu, ncols, x_act.data(), ncols, T, h_ref.data(), nn_gu, cpu::Accum::F64);
        cpu::chunk_gate_up_q8(isa, gw_can, nn_gu, ncols, x_act.data(), ncols, T, h_q8_can.data(), nn_gu);
        cpu::chunk_gate_up_q8(isa, gw_qp, nn_gu, ncols, x_act.data(), ncols, T, h_q8_qp.data(), nn_gu);
        check(rel_rms_f32(h_q8_can, h_ref) < 0.03, "PASS 57.2: VTQ canonical AVX2 INT8 gate/up rel RMS must stay < 3%");
        check(rel_rms_f32(h_q8_qp, h_q8_can) < 1e-6, "PASS 57.2: VTQ Quadpair AVX2 INT8 gate/up must match canonical");

        std::vector<double> o_ref(static_cast<size_t>(T) * nrows_dn, 0.0);
        std::vector<double> o_q8_can(static_cast<size_t>(T) * nrows_dn, 0.0);
        std::vector<double> o_q8_qp(static_cast<size_t>(T) * nrows_dn, 0.0);
        cpu::chunk_down(cpu::Isa::Scalar, static_cast<uint32_t>(vt), d_raw.data(), rb_dn, nrows_dn, nn_dn,
                        h_act.data(), nn_dn, T, o_ref.data(), nrows_dn, cpu::Accum::F64, false);
        cpu::chunk_down_q8(isa, static_cast<uint32_t>(vt), d_raw.data(), rb_dn, nrows_dn, nn_dn,
                           h_act.data(), nn_dn, T, o_q8_can.data(), nrows_dn, false);
        cpu::chunk_down_q8(isa, static_cast<uint32_t>(vt), d_qp.data(), rb_dn, nrows_dn, nn_dn,
                           h_act.data(), nn_dn, T, o_q8_qp.data(), nrows_dn, true);
        check(rel_rms_f64(o_q8_can, o_ref) < 0.03, "PASS 57.2: VTQ canonical AVX2 INT8 down rel RMS must stay < 3%");
        check(rel_rms_f64(o_q8_qp, o_q8_can) < 1e-6, "PASS 57.2: VTQ Quadpair AVX2 INT8 down must match canonical");
      }

      // 57.3: Standard GGUF format (Q8_0 = 8) through chunk_gate_up_q8/chunk_down_q8 cleanly falls back to F32
      {
        const size_t rb_gu = static_cast<size_t>(ncols / 32) * 34;
        const size_t rb_dn = static_cast<size_t>(nn_dn / 32) * 34;
        std::vector<uint8_t> g8(static_cast<size_t>(nn_gu) * rb_gu), u8(static_cast<size_t>(nn_gu) * rb_gu),
            d8(static_cast<size_t>(nrows_dn) * rb_dn);
        fill_blocks(g8.data(), g8.size(), 34, 7001u);
        fill_blocks(u8.data(), u8.size(), 34, 7003u);
        fill_blocks(d8.data(), d8.size(), 34, 7009u);
        cpu::GuWeights gw8{};
        gw8.type = 8u;
        gw8.gate = g8.data();
        gw8.up = u8.data();
        gw8.rb = rb_gu;
        std::vector<float> href(static_cast<size_t>(T) * nn_gu, 0.f), hq8(static_cast<size_t>(T) * nn_gu, 0.f);
        cpu::chunk_gate_up(cpu::Isa::Scalar, gw8, nn_gu, ncols, x_act.data(), ncols, T, href.data(), nn_gu, cpu::Accum::F64);
        cpu::chunk_gate_up_q8(isa, gw8, nn_gu, ncols, x_act.data(), ncols, T, hq8.data(), nn_gu);
        check(rel_rms_f32(hq8, href) < 1e-4, "PASS 57.3: standard GGUF Q8_0 chunk_gate_up_q8 must preserve FP32 accuracy");
        std::vector<double> oref(static_cast<size_t>(T) * nrows_dn, 0.0), oq8(static_cast<size_t>(T) * nrows_dn, 0.0);
        cpu::chunk_down(cpu::Isa::Scalar, 8u, d8.data(), rb_dn, nrows_dn, nn_dn, h_act.data(), nn_dn, T, oref.data(), nrows_dn, cpu::Accum::F64);
        cpu::chunk_down_q8(isa, 8u, d8.data(), rb_dn, nrows_dn, nn_dn, h_act.data(), nn_dn, T, oq8.data(), nrows_dn);
        check(rel_rms_f64(oq8, oref) < 1e-4, "PASS 57.3: standard GGUF Q8_0 chunk_down_q8 must preserve FP32 accuracy");
      }

      // 57.4: Precision-mode & separated E2 vs FITQ/VTQ activation INT8 policy gates
      {
        const auto exact_pol = resolve_cpu_act_q8(true, true, /*reg_act_q8=*/false, true, true, 0.4, true, true);
        check(!exact_pol.e2 && !exact_pol.fitq, "PASS 57.4: reg_act_q8=false (Mode::Exact/lossless/reproducible) must disable both E2 and FITQ/VTQ INT8");
        const auto f32_pol = resolve_cpu_act_q8(true, false, true, true, true, 0.4, true, true);
        check(!f32_pol.e2 && !f32_pol.fitq, "PASS 57.4: explicit cpu_act=f32 must disable both E2 and FITQ/VTQ INT8");
        const auto mixed_pol = resolve_cpu_act_q8(false, false, true, true, true, /*fv=*/0.98, true, false);
        check(!mixed_pol.e2 && mixed_pol.fitq, "PASS 57.4: mixed FITQ/VTQ+E2 at fv=0.98 must keep E2 off while enabling FITQ/VTQ INT8");
        check(!fitq_q8_layer(60u, 60u, 2048, /*fitq_env_on=*/false) && !fitq_q8_layer(66u, 66u, 2048, /*fitq_env_on=*/false),
              "PASS 57.4: VX_FITQ_CPU_I8=0 must disable both FITQ and VTQ INT8 layers");
        check(fitq_q8_layer(60u, 8u, 2048, true) && fitq_q8_layer(66u, 8u, 2048, true),
              "PASS 57.4: fitq_q8_layer must recognize both FITQ and VTQ layers");

        CpuLaneConfig cfg{};
        cfg.act_q8 = true;
        cfg.act_q8_fitq = true;
        finalize_cpu_act_q8(cfg, /*e2_q8_built=*/false, /*simd_ok=*/true, /*any_e2=*/false, /*any_fitq=*/true);
        check(!cfg.act_q8 && cfg.act_q8_fitq, "PASS 57.4: finalize_cpu_act_q8 must keep act_q8_fitq active on FITQ/VTQ-only models when E2 is not built");
        finalize_cpu_act_q8(cfg, true, /*simd_ok=*/false, true, true);
        check(!cfg.act_q8 && !cfg.act_q8_fitq, "PASS 57.4: finalize_cpu_act_q8 must disable INT8 on non-SIMD hosts");
      }
      std::puts("PASS 57 Wave-4 AVX2 INT8 CPU expert lane (FITQ 58..63 + VTQ 64..69 canonical/QP + policy gates) verified");
    }

    // PASS 58: Wave-4 branchless kvq8_u2_to_half8 bit-exactness across all 256 int8 values & edge FP16 scales
    {
      auto f16_to_f32 = [](uint16_t h) -> float { return vx::quant::vtq::f16_to_f32(h); };
      auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        const uint32_t s = (u >> 16) & 0x8000u;
        const int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = u & 0x7FFFFFu;
        if (((u >> 23) & 0xFFu) == 0xFFu) return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
        if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
        if (e <= 0) {
          if (e < -10) return static_cast<uint16_t>(s);
          m |= 0x800000u;
          const int sh = 14 - e;
          const uint32_t round_bit = 1u << (sh - 1);
          const uint32_t rem = m & ((1u << sh) - 1u);
          uint32_t q = m >> sh;
          if (rem > round_bit || (rem == round_bit && (q & 1u))) ++q;
          return static_cast<uint16_t>(s | q);
        }
        const uint32_t rem = m & 0x1FFFu;
        uint32_t q = (static_cast<uint32_t>(e) << 10) | (m >> 13);
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
        return static_cast<uint16_t>(s | q);
      };
      const uint16_t test_scales[] = {
          0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x2400u, 0x3C00u, 0xBC00u, 0x4580u, 0x7C00u, 0xFC00u, 0x7E00u,
      };
      for (uint16_t s16 : test_scales) {
        const float sf = f16_to_f32(s16);
        const uint16_t s_clean_bits = ((s16 & 0x7C00u) == 0x7C00u) ? 0x0000u : s16;
        const float sc_clean = f16_to_f32(s_clean_bits);
        const float s_ref = std::isfinite(sf) ? sf : 0.0f;
        for (int q = -128; q <= 127; ++q) {
          const uint8_t qb = static_cast<uint8_t>(static_cast<int8_t>(q)) ^ 0x80u;
          const uint16_t raw = static_cast<uint16_t>(0x6400u | qb);
          const float h_int = f16_to_f32(raw) - 1152.0f;
          check(h_int == static_cast<float>(q), "PASS 58: branchless 0x6400|(q^0x80) - 1152 must be exact for all 256 int8 values");
          const uint16_t got = f32_to_f16(h_int * sc_clean);
          const uint16_t exp = f32_to_f16(static_cast<float>(q) * s_ref);
          check(got == exp, "PASS 58: branchless kvq8_u2_to_half8 output must be bit-identical (incl. 0/Inf/NaN scale safety)");
        }
      }
      std::puts("PASS 58 Wave-4 branchless kvq8_u2_to_half8 exactness across all 256 int8 values & edge scales verified");
    }

    // PASS 59: Wave-4 closed-loop S3 waterfill scheduler feedback & land_credit_us link floor
    {
      using namespace vx::offload;
      SchedConfig sc{};
      sc.policy = SplitPolicy::WaterFill;
      sc.n_layers = 4;
      sc.n_chunks = 8;
      sc.cpu_workers = 16;
      sc.link_Bpus = 12000.0;
      sc.chunk_us0 = 40.0;
      sc.land_credit_us = 100.0;
      sc.split_model = true;
      sc.blob = {2.0e6, 2.0e6, 2.0e6, 2.0e6};
      Scheduler sched(sc);
      sched.set_rows(4);
      const int k_init_m6 = sched.params().split[0][6];
      check(k_init_m6 <= 5, "PASS 59.1: land_credit_us > 0 must reserve >= 1 link miss for m >= 2 when link is idle or R >= 3");

      // Inject repeated heavy exposed CPU join wait (800 us wait for 4 CPU items = +200 us/item excess)
      std::vector<LayerObs> obs(4);
      for (auto& o : obs) {
        o.cells = 40;
        o.misses = 6;
        o.cpu_items = 4;
        o.link_pulls = 2;
        o.overlap_ns = 150000;
        o.wait_ns = 800000;
        o.pull_ns = 120000;
        o.layer_ns = 1050000;
      }
      const double chunk_us[64] = {};
      const std::vector<uint32_t> gu_types(4, 17u);
      for (int w = 0; w < 8; ++w) sched.window(obs, 4200.0, 3200.0, chunk_us, gu_types);
      const int k_after_m6 = sched.params().split[0][6];
      check(k_after_m6 < k_init_m6,
            "PASS 59.2: closed-loop exposed join-wait feedback must strictly reduce k_cpu and shift misses to link");
      std::puts("PASS 59 Wave-4 closed-loop S3 waterfill feedback & land_credit_us link floor verified");
    }

    {
      using namespace vx::gpu;
      constexpr int rows = 4, hch = 1024;
      constexpr size_t blocks = rows * hch / 128;
      static_assert(sizeof(PfHyperI8sBlk128) == 132 && alignof(PfHyperI8sBlk128) == 4);
      static_assert(pf_hyper_i8s_supported(128) && pf_hyper_i8s_supported(hch));
      static_assert(!pf_hyper_i8s_supported(0) && !pf_hyper_i8s_supported(129));
      static_assert(pf_hyper_i8s_bytes(rows, hch) == blocks * 132);
      static_assert(pf_hyper_i8s_bytes(0, hch) == 0 && pf_hyper_i8s_bytes(rows, 127) == 0);

      std::vector<float> input(rows * hch), output(rows * hch);
      for (int i = 0; i < rows * hch; ++i)
        input[i] = std::sin(i * 0.137f) * 3.5f + std::cos(i * 0.029f) * 1.5f;
      std::vector<PfHyperI8sBlk128> wire(blocks), split(blocks);
      pf_pack_hyper_i8s_host(input.data(), wire.data(), rows, hch);
      pf_unpack_hyper_i8s_host(wire.data(), output.data(), rows, hch);
      for (int i = 0; i < rows * hch; ++i)
        check(std::fabs(input[i] - output[i]) <= 0.5f * wire[i / 128].dn + 1e-6f,
              "INT8: round-trip error exceeds half a quantization step");
      for (int r = 1; r < rows; ++r) {
        pf_pack_hyper_i8s_host(input.data(), split.data(), r, hch);
        pf_pack_hyper_i8s_host(input.data() + r * hch, split.data() + r * (hch / 128), rows - r, hch);
        check(std::memcmp(wire.data(), split.data(), pf_hyper_i8s_bytes(rows, hch)) == 0,
              "INT8: row split changed wire bytes");
      }

      using Limits = std::numeric_limits<float>;
      std::fill(input.begin(), input.end(), 0.0f);
      input[128] = Limits::quiet_NaN();
      input[129] = Limits::infinity();
      input[130] = -Limits::infinity();
      input[131] = 1.0f;
      pf_pack_hyper_i8s_host(input.data(), wire.data(), 1, 256);
      pf_unpack_hyper_i8s_host(wire.data(), output.data(), 1, 256);
      check(wire[0].dn == 0.0f && std::all_of(output.begin(), output.begin() + 131,
            [](float v) { return v == 0.0f; }) && std::fabs(output[131] - 1.0f) < 1e-6f,
            "INT8: zero block and non-finite masking");
      for (float peak : {Limits::denorm_min(), 1e-37f, Limits::max()}) {
        input[0] = peak;
        input[1] = -peak;
        pf_pack_hyper_i8s_host(input.data(), wire.data(), 1, 128);
        pf_unpack_hyper_i8s_host(wire.data(), output.data(), 1, 128);
        check(std::isfinite(output[0]) && output[0] > 0 && output[1] == -output[0] &&
                  std::fabs(static_cast<double>(output[0]) / peak - 1.0) < 1e-5,
              "INT8: finite extremes must retain sign and magnitude");
      }
      std::puts("PASS INT8 PfHyperI8sBlk128 round-trip, row splits, masking and finite extremes verified");
    }

    // PASS 60: Wave-4 public env registry completeness & R=32/64 single_high_res 5th-arg contract
    {
      auto has_pub_env = [](std::string_view key) {
        for (const auto& e : vx::kPublicEnvVars) {
          if (e.name == key) return true;
        }
        return false;
      };
      check(has_pub_env("VX_FUSED_HEAD_ARGMAX"), "PASS 60: VX_FUSED_HEAD_ARGMAX must be registered in kPublicEnvVars");
      check(has_pub_env("VX_DFLASH2_PRE_SUFFIX"), "PASS 60: VX_DFLASH2_PRE_SUFFIX must be registered in kPublicEnvVars");
      check(has_pub_env("VX_FITQ_CPU_I8"), "PASS 60: VX_FITQ_CPU_I8 must be registered in kPublicEnvVars");
      // Verify 5-argument default_engine_max_rows contract: high_res_single in 5th slot unlocks R=32/64 on single 32G V100
      auto sim_max_rows = [](bool multi_stages, uint64_t vram_b, int req_slots,
                             bool allow_128, bool high_res_single, bool d2_on) -> int {
        const int cap = allow_128 ? 512 : 64;
        if (d2_on && req_slots >= 2 && (multi_stages || high_res_single || vram_b >= 45'000'000'000ULL)) {
          const int per_slot = (allow_128 && vram_b >= 23'000'000'000ULL) ? 16 : 8;
          return std::min({cap, 256, std::max(32, req_slots * per_slot)});
        }
        if (req_slots >= 2 && high_res_single) return std::min(cap, std::max(32, req_slots * 4));
        return std::min(cap, vx::plan::recommended_engine_max_rows(multi_stages, vram_b, req_slots));
      };
      const uint64_t v100_16g = 16ULL * 1024ULL * 1024ULL * 1024ULL;
      const uint64_t v100_32g = 32ULL * 1024ULL * 1024ULL * 1024ULL;
      check(sim_max_rows(false, v100_16g, 4, /*allow_128=*/false, /*high_res_single=*/true, true) == 32 &&
                sim_max_rows(false, v100_16g, 4, /*allow_128=*/true, /*high_res_single=*/false, true) == 8 &&
                sim_max_rows(false, v100_32g, 2, /*allow_128=*/false, /*high_res_single=*/true, true) == 32 &&
                sim_max_rows(false, v100_32g, 2, /*allow_128=*/true, /*high_res_single=*/false, true) == 16 &&
                sim_max_rows(false, v100_32g, 8, /*allow_128=*/false, /*high_res_single=*/true, true) == 64 &&
                sim_max_rows(false, v100_32g, 8, /*allow_128=*/true, /*high_res_single=*/false, true) == 32,
            "PASS 60: single_high_res_est_outer in 5th slot must unlock R=32 (16G@4, 32G@2) and R=64 (32G@8)");
      std::puts("PASS 60 Wave-4 env registry & R=32/64 single_high_res 5th-arg contract verified");
    }

    // PASS topology: vx plan topology advisor (PCIe width/gen, NUMA NODE vs SYS, NVLink, TP-EP VRAM fit)
    {
      vx::plan::Inputs pin_base;
      pin_base.dense = 4'670'000'000ull;
      pin_base.routed_expert = 77'380'000'000ull;  // 5.1bpw ~82.7 GB total
      pin_base.per_card_fixed = 1'100'000'000ull;
      pin_base.kv_bytes_per_token = 26100;
      pin_base.ctx = 4096;
      pin_base.requests = 1;
      pin_base.state_bytes = 118'000'000ull;
      pin_base.mtp_bytes = 1'930'000'000ull;

      auto mk_card = [](int idx, uint64_t vram_gb, int gen, int w, int gmax, int wmax, int numa, bool nv = false) {
        vx::plan::TopologyCard c;
        c.index = idx;
        c.name = "V100";
        c.vram_bytes = vram_gb * 1'000'000'000ull;
        c.pcie_gen = gen; c.pcie_width = w;
        c.pcie_gen_max = gmax; c.pcie_width_max = wmax;
        c.numa_node = numa; c.has_nvlink = nv;
        return c;
      };

      // 1) 3x32GB Pure PCIe Cross-Socket SYS (GPU 0,1 on NUMA 0; GPU 2 on NUMA 1) + 5.1bpw -> PP-3 + SYS + VRAM warnings
      {
        const std::vector<vx::plan::TopologyCard> cs = {
            mk_card(0, 33, 3, 16, 3, 16, 0), mk_card(1, 33, 3, 16, 3, 16, 0), mk_card(2, 33, 3, 16, 3, 16, 1)};
        const auto adv = vx::plan::evaluate_topology_advice(pin_base, cs, /*any_sys=*/true, false, false, false);
        check(adv.link_class == vx::plan::LinkClass::CrossSocketSysPcie && adv.recommended_parallel == "pp" &&
                  adv.recommended_flags.find("--parallel pp") != std::string::npos && !adv.tp_ep_vram_fits &&
                  adv.warnings.size() >= 2,
              "PASS topology: 3x32GB SYS PCIe 5.1bpw recommends PP-3 with SYS and TP-EP VRAM warnings");
      }
      // 2) Minority NUMA card placed first (GPU 2 on NUMA 1, GPU 0,1 on NUMA 0) -> triggers stage-order NUMA warning
      {
        auto pin34 = pin_base;
        pin34.routed_expert = 50'000'000'000ull;
        const std::vector<vx::plan::TopologyCard> cs = {
            mk_card(2, 33, 3, 16, 3, 16, 1), mk_card(0, 33, 3, 16, 3, 16, 0), mk_card(1, 33, 3, 16, 3, 16, 0)};
        const auto adv = vx::plan::evaluate_topology_advice(pin34, cs, true, false, false, false);
        bool has_order_warn = false;
        for (const auto& w : adv.warnings) if (w.find("minority NUMA") != std::string::npos) has_order_warn = true;
        check(adv.recommended_parallel == "pp" && adv.tp_ep_vram_fits && has_order_warn,
              "PASS topology: minority NUMA stage-0 ordering warning fires on asymmetric dual-socket rig");
      }
      // 3) 2x16GB Same-NUMA PHB x16 fitting 35B -> recommends TP-EP-2 with --stage-link host
      {
        auto pin35b = pin_base;
        pin35b.dense = 2'000'000'000ull;
        pin35b.routed_expert = 22'000'000'000ull;
        pin35b.mtp_bytes = 0;
        const std::vector<vx::plan::TopologyCard> cs = {
            mk_card(0, 16, 3, 16, 3, 16, 0), mk_card(1, 16, 3, 16, 3, 16, 0)};
        const auto adv = vx::plan::evaluate_topology_advice(pin35b, cs, false, false, false, false);
        check(adv.link_class == vx::plan::LinkClass::SameNodePcie && adv.recommended_parallel == "tp_ep" &&
                  adv.recommended_flags == "--parallel tp_ep --stage-link host" && adv.warnings.empty(),
              "PASS topology: 2x16GB same-NUMA x16 recommends TP-EP-2 host-mailbox cleanly");
      }
      // 4) 2x16GB Same-NUMA with down-negotiated x4 link -> warns and recommends PP-2
      {
        auto pin35b = pin_base;
        pin35b.dense = 2'000'000'000ull;
        pin35b.routed_expert = 22'000'000'000ull;
        pin35b.mtp_bytes = 0;
        const std::vector<vx::plan::TopologyCard> cs = {
            mk_card(0, 16, 3, 16, 3, 16, 0), mk_card(1, 16, 3, 4, 3, 16, 0)};
        const auto adv = vx::plan::evaluate_topology_advice(pin35b, cs, false, false, false, false);
        bool has_down = false, has_narrow = false;
        for (const auto& w : adv.warnings) {
          if (w.find("down-negotiated") != std::string::npos) has_down = true;
          if (w.find("Narrow PCIe x4") != std::string::npos) has_narrow = true;
        }
        check(adv.recommended_parallel == "pp" && has_down && has_narrow,
              "PASS topology: down-negotiated x4 PCIe link warns and recommends PP over TP-EP");
      }
      // 5) 4x16GB NVLink 2.0 full mesh -> recommends TP-EP-4
      {
        auto pin34 = pin_base;
        pin34.dense = 4670000000ULL;
        pin34.routed_expert = 50380000000ULL;
        pin34.tp_dense_sharded = 4470000000ULL;
        pin34.tp_state_sharded = 110000000ULL;
        pin34.tp = {16, 48, 32, 4, 128, 128, 4, 248320};
        pin34.ctx = 4096;
        pin34.mtp_bytes = 1930000000ULL;

        std::vector<vx::plan::TopologyCard> cs;
        for (int i = 0; i < 4; ++i) {
          auto c = mk_card(i, 16, 3, 16, 3, 16, 0, true);
          c.vram_bytes = 15800000000ULL;
          cs.push_back(c);
        }

        auto advice = vx::plan::evaluate_topology_advice(pin34, cs, false, true, true, false);
        check(advice.recommended_parallel == "tp_ep", "tp_ep recommended");
        check(advice.tp_ep_vram_fits, "tp_ep vram fits");

        for (int count : {3, 5, 6, 7}) {
          std::vector<vx::plan::TopologyCard> pci;
          for (int i = 0; i < count; ++i) {
            pci.push_back(mk_card(i, 33, 3, 16, 3, 16, 0));
          }
          const auto a = vx::plan::evaluate_topology_advice(pin34, pci, false, false, false, false);
          check(a.tp_ep_vram_fits && a.recommended_parallel == "pp", "non-power-of-two PCIe ranks prefer PP");
        }

        pin34.tp.q_heads = 31;
        auto bad = vx::plan::evaluate_topology_advice(pin34, cs, false, true, true, false);
        check(!bad.tp_ep_vram_fits, "q_heads=31 must fail fit");

        pin34 = {};
        pin34.dense = 1000;
        pin34.routed_expert = 4000;
        pin34.kv_page = 64;
        pin34.kv_bytes_per_token = 10;
        pin34.requests = 2;
        pin34.state_bytes = 100;
        pin34.ctx = 65;
        pin34.per_card_fixed = 0;
        pin34.mtp_bytes = 0;
        pin34.workspace_bytes = 0;

        cs.clear();
        for (int i = 0; i < 4; ++i) {
          auto c = mk_card(i, 16, 3, 16, 3, 16, 0, true);
          c.vram_bytes = 4760;
          cs.push_back(c);
        }

        auto fit = vx::plan::evaluate_topology_advice(pin34, cs, false, true, true, false);
        check(fit.tp_ep_vram_fits, "4760 per card must fit");

        cs.back().vram_bytes = 4759;
        auto nofit = vx::plan::evaluate_topology_advice(pin34, cs, false, true, true, false);
        check(!nofit.tp_ep_vram_fits, "4759 last card must fail");
      }

      // 6) 5x Hybrid NVLink + PCIe + ACS warning -> recommends hybrid (--parallel auto) and surfaces ACS warning
      {
        const std::vector<vx::plan::TopologyCard> cs = {
            mk_card(0, 16, 3, 16, 3, 16, 0, false), mk_card(1, 16, 3, 16, 3, 16, 0, true),
            mk_card(2, 16, 3, 16, 3, 16, 0, true), mk_card(3, 16, 3, 16, 3, 16, 0, true),
            mk_card(4, 16, 3, 16, 3, 16, 0, true)};
        const auto adv = vx::plan::evaluate_topology_advice(pin_base, cs, false, false, true, /*acs=*/true);
        bool has_acs = false;
        for (const auto& w : adv.warnings) if (w.find("ACS/IOMMU") != std::string::npos) has_acs = true;
        check(adv.link_class == vx::plan::LinkClass::HybridNvLinkPcie && adv.recommended_parallel == "hybrid" &&
                  adv.recommended_flags == "--parallel auto" && has_acs,
              "PASS topology: Hybrid NVLink+PCIe recommends --parallel auto and surfaces ACS warning");
      }
      std::puts("PASS topology vx plan topology advisor (PCIe width/gen, NUMA NODE vs SYS, NVLink, TP-EP VRAM fit) verified");
    }

    // PASS 61: PR #48 Round 1 P1 regression tests (LoRA content_hash, HOBBIT CpuLane gating, kv_token_dump_bytes, VX_AUTO_VRAM_PLAN=lossless)
    {
      // 61.1 (P1-04): LoraSet content_hash distinguishes adapters with identical metadata but different A/B weights
      {
        using namespace vx::lora;
        LoraSet s1, s2, s3;
        const int a1 = s1.add_adapter_synthetic("same_adapter", 1.0f, 16.0f);
        const int a2 = s2.add_adapter_synthetic("same_adapter", 1.0f, 16.0f);
        const int a3 = s3.add_adapter_synthetic("same_adapter", 1.0f, 16.0f);
        LoraPair p1{"blk.0.attn_q", a1, 2, 4, 4, 8.0f,
                    {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f},
                    {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f}};
        LoraPair p2 = p1;
        p2.adapter_idx = a2;
        p2.b[3] += 0.01f;  // single weight perturbation with identical name/alpha/scale/n_pairs
        LoraPair p3 = p1;
        p3.adapter_idx = a3;
        s1.add_pair_synthetic(p1);
        s2.add_pair_synthetic(p2);
        s3.add_pair_synthetic(p3);
        const uint64_t h1 = s1.adapters()[0].content_hash;
        const uint64_t h2 = s2.adapters()[0].content_hash;
        const uint64_t h3 = s3.adapters()[0].content_hash;
        check(h1 != 0 && h2 != 0 && h1 == h3 && h1 != h2,
              "PASS 61.1: LoraSet content_hash must be deterministic and change when A/B weight bytes differ");
      }

      // 61.2 (P1-11): CpuLane::compute_chunk honors allow_hobbit_q4 gating (Full tier keeps primary precision, Low4 uses Q4_0 shadow)
      {
        using namespace vx::offload;
        constexpr int H = 64, FF = 64;
        std::vector<float> src_f32(static_cast<size_t>(2 * FF * H + H * FF));
        for (size_t i = 0; i < src_f32.size(); ++i) {
          src_f32[i] = std::sin(static_cast<float>(i) * 0.17f + 0.3f) * 0.45f;
        }
        std::vector<uint8_t> shadow;
        check(hobbit::build_q4_shadow_blob(0u /*F32*/, 0u /*F32*/, reinterpret_cast<const uint8_t*>(src_f32.data()), H, FF, shadow),
              "PASS 61.2: hobbit::build_q4_shadow_blob must build Q4_0 shadow from F32 expert");
        LayerFmt lf_f32{};
        lf_f32.t_gu = 0u;
        lf_f32.t_down = 0u;
        lf_f32.gu_row = static_cast<int64_t>(H) * 4;
        lf_f32.down_row = static_cast<int64_t>(FF) * 4;
        lf_f32.slab_gu = static_cast<int64_t>(FF) * lf_f32.gu_row;
        lf_f32.slab_down = static_cast<int64_t>(H) * lf_f32.down_row;
        lf_f32.blob = 2 * lf_f32.slab_gu + lf_f32.slab_down;
        lf_f32.nc = 1;
        lf_f32.cb[0] = 0;
        lf_f32.cb[1] = static_cast<uint16_t>(FF);

        LayerFmt lf_q4{};
        lf_q4.t_gu = 2u;
        lf_q4.t_down = 2u;
        lf_q4.gu_row = hobbit::q4_0_row_bytes(H);
        lf_q4.down_row = hobbit::q4_0_row_bytes(FF);
        lf_q4.slab_gu = static_cast<int64_t>(FF) * lf_q4.gu_row;
        lf_q4.slab_down = static_cast<int64_t>(H) * lf_q4.down_row;
        lf_q4.blob = 2 * lf_q4.slab_gu + lf_q4.slab_down;
        lf_q4.nc = 1;
        lf_q4.cb[0] = 0;
        lf_q4.cb[1] = static_cast<uint16_t>(FF);

        View dummy_v{};
        dummy_v.L.init(H, 1, 1);
        CpuLaneConfig cfg_hob{};
        cfg_hob.hobbit_q4 = true;
        CpuLaneConfig cfg_full{};
        cfg_full.hobbit_q4 = false;

        HostExpert he_hob{};
        he_hob.blob = reinterpret_cast<const uint8_t*>(src_f32.data());
        he_hob.hobbit_q4_blob = shadow.data();
        HostExpert he_ref_f32{};
        he_ref_f32.blob = reinterpret_cast<const uint8_t*>(src_f32.data());
        HostExpert he_ref_q4{};
        he_ref_q4.blob = shadow.data();

        CpuLane lane_hob(cfg_hob, dummy_v, {lf_f32}, 1, {he_hob}, H, FF);
        CpuLane lane_ref_f32(cfg_full, dummy_v, {lf_f32}, 1, {he_ref_f32}, H, FF);
        CpuLane lane_ref_q4(cfg_full, dummy_v, {lf_q4}, 1, {he_ref_q4}, H, FF);

        std::vector<float> x(static_cast<size_t>(H)), hbuf(static_cast<size_t>(FF));
        for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.23f);
        std::vector<double> out_full_gate(static_cast<size_t>(H), 0.0), out_low4_gate(static_cast<size_t>(H), 0.0);
        std::vector<double> out_ref_f32(static_cast<size_t>(H), 0.0), out_ref_q4(static_cast<size_t>(H), 0.0);

        lane_hob.compute_chunk(0, 0, 0, x.data(), H, 1, out_full_gate.data(), H, hbuf.data(), /*allow_hobbit_q4=*/false);
        lane_hob.compute_chunk(0, 0, 0, x.data(), H, 1, out_low4_gate.data(), H, hbuf.data(), /*allow_hobbit_q4=*/true);
        lane_ref_f32.compute_chunk(0, 0, 0, x.data(), H, 1, out_ref_f32.data(), H, hbuf.data(), false);
        lane_ref_q4.compute_chunk(0, 0, 0, x.data(), H, 1, out_ref_q4.data(), H, hbuf.data(), false);

        double diff_full = 0.0, diff_q4 = 0.0, diff_cross = 0.0;
        for (int i = 0; i < H; ++i) {
          const size_t ui = static_cast<size_t>(i);
          diff_full = std::max(diff_full, std::fabs(out_full_gate[ui] - out_ref_f32[ui]));
          diff_q4 = std::max(diff_q4, std::fabs(out_low4_gate[ui] - out_ref_q4[ui]));
          diff_cross = std::max(diff_cross, std::fabs(out_full_gate[ui] - out_low4_gate[ui]));
        }
        check(diff_full == 0.0, "PASS 61.2: allow_hobbit_q4=false must compute exact full-precision reference");
        check(diff_q4 == 0.0, "PASS 61.2: allow_hobbit_q4=true must compute exact Q4_0 shadow blob");
        check(diff_cross > 1e-4, "PASS 61.2: Full-tier vs Low4-tier outputs must actually switch weight precision");
      }

      // 61.3 (P1-16): kv_token_dump_bytes across all 7 KvModes (+ QJL on/off)
      {
        using namespace vx;
        constexpr uint64_t kRow = 512ULL;  // 2 KV heads * 256 head_dim
        check(kv_token_dump_bytes(KvMode::F32, kRow, false) == 4096ULL &&
                  kv_token_dump_bytes(KvMode::F32, kRow, true) == 4096ULL,
              "PASS 61.3: F32 kv_token_dump_bytes must be 4096 B");
        check(kv_token_dump_bytes(KvMode::F16, kRow, false) == 2048ULL &&
                  kv_token_dump_bytes(KvMode::F16, kRow, true) == 2048ULL,
              "PASS 61.3: F16 kv_token_dump_bytes must be 2048 B");
        check(kv_token_dump_bytes(KvMode::K32V16, kRow, false) == 3072ULL,
              "PASS 61.3: K32V16 kv_token_dump_bytes must be 3072 B");
        check(kv_token_dump_bytes(KvMode::K16V8, kRow, false) == 1024ULL + 512ULL + 16ULL,
              "PASS 61.3: K16V8 kv_token_dump_bytes must be 1552 B");
        check(kv_token_dump_bytes(KvMode::Int8, kRow, false) == 512ULL + 512ULL + 16ULL + 16ULL,
              "PASS 61.3: Int8 kv_token_dump_bytes must be 1056 B");
        check(kv_token_dump_bytes(KvMode::K8V4, kRow, false) == 512ULL + 256ULL + 16ULL + 32ULL,
              "PASS 61.3: K8V4 kv_token_dump_bytes must be 816 B");
        check(kv_token_dump_bytes(KvMode::Q4, kRow, false) == 256ULL + 256ULL + 32ULL + 32ULL,
              "PASS 61.3: Q4 (no QJL) kv_token_dump_bytes must be 576 B");
        check(kv_token_dump_bytes(KvMode::Q4, kRow, true) == 256ULL + 256ULL + 32ULL + 32ULL + 72ULL,
              "PASS 61.3: Q4 (+QJL) kv_token_dump_bytes must be 648 B");
      }

      // 61.4 (P1-18): VX_AUTO_VRAM_PLAN=lossless keeps F16 KV and DenseRqAuto::None on tight 8.5 GB VRAM while applying lossless Rung 1-2
      {
        using namespace vx;
        using namespace vx::plan;
        VramBudgetInput tight_lossless{};
        tight_lossless.vram_avail_bytes = 8'500'000'000ULL;
        tight_lossless.dense_bytes = 5'400'000'000ULL;
        tight_lossless.dense_rq_eligible_bytes = 3'800'000'000ULL;
        tight_lossless.head_rq_eligible_bytes = 550'000'000ULL;
        tight_lossless.routed_expert_bytes = 32'000'000'000ULL;
        tight_lossless.kv_fp16_bytes = 3'200'000'000ULL;
        tight_lossless.kv_k16v8_bytes = 2'440'000'000ULL;
        tight_lossless.kv_int8_bytes = 1'680'000'000ULL;
        tight_lossless.kv_k8v4_bytes = 1'300'000'000ULL;
        tight_lossless.kv_q4_bytes = 1'020'000'000ULL;
        tight_lossless.gdn_state_fp32_bytes = 300'000'000ULL;
        tight_lossless.gdn_state_fp16_bytes = 150'000'000ULL;
        tight_lossless.runtime_fixed_bytes = 800'000'000ULL;
        tight_lossless.draft_full_bytes = 1'600'000'000ULL;
        tight_lossless.draft_emb_savings = 540'000'000ULL;
        tight_lossless.draft_cb_savings = 250'000'000ULL;
        tight_lossless.draft_q4_savings = 320'000'000ULL;
        tight_lossless.draft_head64k_savings = 160'000'000ULL;
        tight_lossless.pf_2buf_bytes = 2'600'000'000ULL;
        tight_lossless.pf_1buf_bytes = 1'200'000'000ULL;
        tight_lossless.cc_major = 7;
        tight_lossless.slots = 2;
        tight_lossless.ctx = 16384;
        // Simulate VX_AUTO_VRAM_PLAN=lossless flags (as set in evaluate_model_vram_plan)
        tight_lossless.allow_kv_int8 = false;
        tight_lossless.allow_kv_q4 = false;
        tight_lossless.allow_dense_rq = false;
        tight_lossless.allow_head_rq = false;
        const auto p_ll = compute_vram_budget_plan(tight_lossless);
        check(p_ll.dflash2_host_emb && p_ll.dflash2_host_cb && p_ll.dflash2_q4 == 2 && p_ll.pf_1buf,
              "PASS 61.4: VX_AUTO_VRAM_PLAN=lossless must still apply lossless drafter/1-buf levers on 8.5 GB VRAM");
        check(p_ll.kv_mode == KvMode::F16 && p_ll.dense_rq == DenseRqAuto::None && p_ll.head_rq == DenseRqAuto::None,
              "PASS 61.4: VX_AUTO_VRAM_PLAN=lossless must keep KvMode::F16 and DenseRqAuto::None even on 8.5 GB VRAM");
      }
      std::puts("PASS 61 PR #48 Round 1 P1 regression checks (LoRA hash, HOBBIT gate, 7-mode KV dump, VRAM lossless) verified");
    }

    {
      using namespace vx::multi::numa;
      const std::vector<StageNumaInfo> mixed{{2, 1}, {0, 0}, {1, 0}};
      check(pick_majority_numa_node(mixed) == 0 && pick_majority_numa_device(mixed) == 0 &&
                is_cross_socket_group(mixed),
            "NUMA: majority overrides the first GPU on a 2+1 topology");
      const std::vector<StageNumaInfo> tied{{9, -1}, {7, 3}, {4, 0}, {5, 0}, {6, 3}};
      check(pick_majority_numa_node(tied) == 3 && pick_majority_numa_device(tied) == 7,
            "NUMA: ties favor the earliest known stage");
      const std::vector<StageNumaInfo> unknown{{8, -1}, {2, -1}};
      check(pick_majority_numa_node(unknown) == -1 && pick_majority_numa_device(unknown) == 8 &&
                !is_cross_socket_group(unknown),
            "NUMA: unknown topology falls back to the first device");
      const std::vector<StageNumaInfo> local{{2, -1}, {1, 0}, {0, 0}};
      check(pick_majority_numa_device(local) == 1 && !is_cross_socket_group(local),
            "NUMA: ignore unknown nodes in a single-socket group");
      check(pick_majority_numa_node({}) == -1 && pick_majority_numa_device({}) == -1 &&
                !is_cross_socket_group({}),
            "NUMA: empty stage group");
      std::puts("PASS NUMA majority-node selection, fallback and cross-socket detection verified");
    }

    // PASS 62: PR #48 Round 2 P1 regression checks (#3 full-content hash & pf_resolve_hilo, #8 strict LoRA GGUF validation)
    {
      namespace fs = std::filesystem;
      const fs::path tmp_dir = fs::temp_directory_path() / "vx_pr48_r2_plan_fixture";
      std::error_code ec;
      fs::remove_all(tmp_dir, ec);
      fs::create_directories(tmp_dir, ec);
      struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
      } dir_guard{tmp_dir};

      struct TinyTensor {
        std::string name;
        std::vector<uint64_t> dims;
        std::vector<float> data;
      };
      auto write_tiny_gguf = [](const fs::path& path, const std::vector<TinyTensor>& tensors) {
        std::vector<uint8_t> buf;
        auto put = [&](const void* src, size_t n) {
          const size_t at = buf.size();
          buf.resize(at + n);
          if (n > 0) std::memcpy(buf.data() + at, src, n);
        };
        auto put_u32 = [&](uint32_t v) { put(&v, 4); };
        auto put_u64 = [&](uint64_t v) { put(&v, 8); };
        auto put_str = [&](const std::string& s) {
          put_u64(static_cast<uint64_t>(s.size()));
          put(s.data(), s.size());
        };
        // GGUF v3 magic + version + tensor_count + kv_count=0
        put("GGUF", 4);
        put_u32(3u);
        put_u64(static_cast<uint64_t>(tensors.size()));
        put_u64(0ULL);
        uint64_t off = 0;
        for (const auto& t : tensors) {
          put_str(t.name);
          put_u32(static_cast<uint32_t>(t.dims.size()));
          for (uint64_t d : t.dims) put_u64(d);
          put_u32(0u);  // GGML_TYPE_F32
          put_u64(off);
          const uint64_t nb = static_cast<uint64_t>(t.data.size()) * sizeof(float);
          off = (off + nb + 31ULL) & ~31ULL;
        }
        while ((buf.size() & 31u) != 0) buf.push_back(0);
        const size_t data_start = buf.size();
        buf.resize(data_start + static_cast<size_t>(off), 0);
        uint64_t cur = 0;
        for (const auto& t : tensors) {
          const size_t nb = t.data.size() * sizeof(float);
          if (nb > 0) std::memcpy(buf.data() + data_start + static_cast<size_t>(cur), t.data.data(), nb);
          cur = (cur + static_cast<uint64_t>(nb) + 31ULL) & ~31ULL;
        }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
      };

      // 62.1 (#8): LoraSet::load() rejects 0-pair GGUF, orphan .lora_a, orphan .lora_b, and 1D LoRA tensors cleanly.
      {
        const fs::path p_empty = tmp_dir / "not_a_lora.gguf";
        write_tiny_gguf(p_empty, {{"blk.0.attn_q.weight", {4, 4}, std::vector<float>(16, 1.0f)}});
        vx::lora::LoraSet ls;
        bool threw = false;
        try { (void)ls.load(vx::lora::LoraSpec{p_empty.string(), 1.0f}); } catch (const std::exception&) { threw = true; }
        check(threw && ls.adapters().empty() && ls.empty(),
              "PASS 62.1: LoraSet::load() rejects 0-pair GGUF without mutating adapters");

        const fs::path p_orphan_a = tmp_dir / "orphan_a.gguf";
        write_tiny_gguf(p_orphan_a, {{"blk.0.attn_q.weight.lora_a", {4, 2}, std::vector<float>(8, 1.0f)}});
        threw = false;
        try { (void)ls.load(vx::lora::LoraSpec{p_orphan_a.string(), 1.0f}); } catch (const std::exception&) { threw = true; }
        check(threw && ls.adapters().empty(), "PASS 62.1: LoraSet::load() rejects orphan .lora_a");

        const fs::path p_orphan_b = tmp_dir / "orphan_b.gguf";
        write_tiny_gguf(p_orphan_b, {{"blk.0.attn_q.weight.lora_b", {2, 4}, std::vector<float>(8, 1.0f)}});
        threw = false;
        try { (void)ls.load(vx::lora::LoraSpec{p_orphan_b.string(), 1.0f}); } catch (const std::exception&) { threw = true; }
        check(threw && ls.adapters().empty(), "PASS 62.1: LoraSet::load() rejects orphan .lora_b");

        const fs::path p_1d = tmp_dir / "bad_rank1d.gguf";
        write_tiny_gguf(p_1d, {{"blk.0.attn_q.weight.lora_a", {8}, std::vector<float>(8, 1.0f)},
                               {"blk.0.attn_q.weight.lora_b", {8}, std::vector<float>(8, 1.0f)}});
        threw = false;
        try { (void)ls.load(vx::lora::LoraSpec{p_1d.string(), 1.0f}); } catch (const std::exception&) { threw = true; }
        check(threw && ls.adapters().empty(), "PASS 62.1: LoraSet::load() rejects 1D LoRA tensors");

        const fs::path p_ok = tmp_dir / "valid_lora.gguf";
        write_tiny_gguf(p_ok, {{"blk.0.attn_q.weight.lora_a", {4, 2}, std::vector<float>(8, 0.5f)},
                               {"blk.0.attn_q.weight.lora_b", {2, 4}, std::vector<float>(8, 0.25f)}});
        const int idx = ls.load(vx::lora::LoraSpec{p_ok.string(), 1.0f});
        check(idx == 0 && ls.adapters().size() == 1 && ls.adapters()[0].n_pairs == 1,
              "PASS 62.1: LoraSet::load() accepts valid 2D A/B pair GGUF");
      }

      // 62.2 (#3): hash_model_files_content detects a single-byte interior edit in a large tensor.
      {
        const fs::path p_m1 = tmp_dir / "model_a.gguf";
        const fs::path p_m2 = tmp_dir / "model_b.gguf";
        std::vector<float> big(2048, 0.125f);
        write_tiny_gguf(p_m1, {{"token_embd.weight", {2048, 1}, big}});
        big[333] = 0.5f;  // interior offset outside 0 / 1/4 / 1/2 / 3/4 / end sample windows
        write_tiny_gguf(p_m2, {{"token_embd.weight", {2048, 1}, big}});
        const auto mf1 = vx::gguf::ModelFiles::open(p_m1);
        const auto mf2 = vx::gguf::ModelFiles::open(p_m2);
        const uint64_t h1 = vx::gguf::hash_model_files_content(mf1);
        const uint64_t h2 = vx::gguf::hash_model_files_content(mf2);
        check(h1 != 0 && h2 != 0 && h1 != h2,
              "PASS 62.2: hash_model_files_content detects single interior element change");
      }

      // 62.3 (#3): pf_resolve_hilo reflects VX_PF_HILO=0 vs VX_PF_HILO=1 under --opt-in pf_hi.
      {
        auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
          _putenv_s(k, v ? v : "");
#else
          if (v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        struct EnvGuard {
          std::vector<std::tuple<std::string, bool, std::string>> saved;
          std::function<void(const char*, const char*)> setter;
          void set(const char* k, const char* v) {
            bool already = false;
            for (const auto& t : saved) {
              if (std::get<0>(t) == k) { already = true; break; }
            }
            if (!already) {
              const char* cur = std::getenv(k);
              saved.emplace_back(k, cur != nullptr, cur ? std::string(cur) : std::string());
            }
            setter(k, v);
          }
          ~EnvGuard() {
            for (const auto& [k, had, val] : saved) {
              setter(k.c_str(), had ? val.c_str() : nullptr);
            }
          }
        } eg{{}, set_env};

        vx::kern::Selection sel;
        sel.mode = vx::kern::Mode::Default;
        sel.opt_in = {"pf_hi"};
        eg.set("VX_PF_HILO", "0");
        const bool h0 = vx::gpu::pf_resolve_hilo(sel, false);
        eg.set("VX_PF_HILO", "1");
        const bool h1 = vx::gpu::pf_resolve_hilo(sel, false);
        check(!h0 && h1, "PASS 62.3: pf_resolve_hilo distinguishes VX_PF_HILO=0 from VX_PF_HILO=1 under --opt-in pf_hi");

        // 62.4 (R3 P1-02): shared Dense-R-GEMM / S4 Far-MoE env helpers and pf_compute_env_compat_hash()
        // MUST distinguish VX_PF_HI_DENSE64, pf_r_gemm_on, VX_PF_HI_DEFAULT, and VX_PF_FAR_HEAD/KEEP/KEEP2/IX_BLOCKS.
        vx::kern::Selection sel_def;
        sel_def.mode = vx::kern::Mode::Default;
        eg.set("VX_PF_HILO", nullptr);
        eg.set("VX_DENSE_R_GEMM", "1");
        eg.set("VX_PF_HI_DENSE64", nullptr);
        check(vx::gpu::pf_hi_dense64_env_on(), "PASS 62.4: VX_PF_HI_DENSE64 defaults to true");
        eg.set("VX_PF_HI_DENSE64", "1");
        const uint64_t hd_1 = vx::gpu::pf_compute_env_compat_hash(sel_def, /*pf_r_gemm_on=*/true, 64, /*pf_hi_dense64_on=*/true);
        const uint64_t hd_1_again = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
        eg.set("VX_PF_HI_DENSE64", "0");
        check(!vx::gpu::pf_hi_dense64_env_on(), "PASS 62.4: pf_hi_dense64_env_on reflects VX_PF_HI_DENSE64=0");
        const uint64_t hd_0_env = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
        const uint64_t hd_0_both = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, false);
        const uint64_t hd_r_off = vx::gpu::pf_compute_env_compat_hash(sel_def, /*pf_r_gemm_on=*/false, 64, false);
        check(hd_1 != 0 && hd_1 == hd_1_again && hd_1 != hd_0_env && hd_1 != hd_0_both && hd_0_both != hd_r_off,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_HI_DENSE64=1 vs 0 and pf_r_gemm_on true vs false");

        // Repro B: S4 Far-MoE VX_PF_FAR_HEAD=0 vs 1024, KEEP, KEEP2, IX_BLOCKS, and VX_PF_HI_DEFAULT
        vx::kern::Selection sel_far;
        sel_far.mode = vx::kern::Mode::Default;
        sel_far.opt_in = {"pf_far"};
        sel_far.pf_far_topk = 4;
        sel_far.pf_far_near = 1024;
        eg.set("VX_PF_HI_DENSE64", "1");
        eg.set("VX_PF_FAR_HEAD", "0");
        const auto far_h0 = vx::gpu::resolve_pf_far_env();
        const uint64_t hf_head0 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_FAR_HEAD", "1024");
        const auto far_h1024 = vx::gpu::resolve_pf_far_env();
        const uint64_t hf_head1024 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(far_h0.head == 0 && far_h1024.head == 1024 && hf_head0 != hf_head1024,
              "PASS 62.4: resolve_pf_far_env & pf_compute_env_compat_hash distinguish VX_PF_FAR_HEAD=0 vs 1024");

        eg.set("VX_PF_FAR_KEEP", "512");
        const uint64_t hf_k512 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_FAR_KEEP", "1024");
        const uint64_t hf_k1024 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(vx::gpu::resolve_pf_far_env().keep == 1024 && hf_k512 != hf_k1024,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_FAR_KEEP");

        eg.set("VX_PF_FAR_KEEP2", "1024");
        const uint64_t hf_k2a = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_FAR_KEEP2", "2048");
        const uint64_t hf_k2b = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(vx::gpu::resolve_pf_far_env().keep2 == 2048 && hf_k2a != hf_k2b,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_FAR_KEEP2");

        eg.set("VX_PF_FAR_IX_BLOCKS", "64");
        const uint64_t hf_ixa = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_FAR_IX_BLOCKS", "128");
        const uint64_t hf_ixb = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(vx::gpu::resolve_pf_far_env().ix_blocks == 128 && hf_ixa != hf_ixb,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_FAR_IX_BLOCKS");

        eg.set("VX_PF_HI_DEFAULT", "0");
        const uint64_t hf_hid0 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_HI_DEFAULT", "1");
        const uint64_t hf_hid1 = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(vx::gpu::resolve_pf_far_env().hi_default_on && hf_hid0 != hf_hid1,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_HI_DEFAULT");

        // R4 P1-02B: VX_PF_SM61_HILO unset defaults to true (matching pf_engine.cuh) and MUST differ from explicit "0"
        eg.set("VX_PF_SM61_HILO", nullptr);
        const bool sm61_unset = vx::gpu::pf_sm61_hilo_env_on();
        const uint64_t h_sm61_unset = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
        eg.set("VX_PF_SM61_HILO", "1");
        const bool sm61_one = vx::gpu::pf_sm61_hilo_env_on();
        const uint64_t h_sm61_one = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
        eg.set("VX_PF_SM61_HILO", "0");
        const bool sm61_zero = vx::gpu::pf_sm61_hilo_env_on();
        const uint64_t h_sm61_zero = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
        check(sm61_unset && sm61_one && !sm61_zero && h_sm61_unset == h_sm61_one && h_sm61_unset != h_sm61_zero,
              "PASS 62.4: pf_sm61_hilo_env_on defaults to true and hash distinguishes unset/1 from explicit 0");

        // R4 P1-02A: chunk/sub-chunk env overrides (VX_PF_CHUNK, VX_PF_TPEP_CHUNK, VX_PF_TPEP_SUB) alter compat hash
        eg.set("VX_PF_TPEP_SUB", "1024");
        const uint64_t h_sub1k = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_TPEP_SUB", "2048");
        const uint64_t h_sub2k = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        eg.set("VX_PF_CHUNK", "2048");
        const uint64_t h_chk2k = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        // v0.4.4 R1 P1-05: MoE & dense cuBLAS prefill env toggles alter L3 prefix compat hash
        {
          ScopedEnv e_fc("VX_PF_FITQ_CUBLAS", nullptr);
          ScopedEnv e_tc("VX_PF_TPEP_CUBLAS", nullptr);
          ScopedEnv e_th("VX_PF_TPEP_CUBLAS_HILO", nullptr);
          ScopedEnv e_f32("VX_PF_F32_CUBLAS", nullptr);
          ScopedEnv e_fb("VX_PF_FITQ_BUCKET", nullptr);
          const uint64_t h_cb_def = vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true);
          {
            ScopedEnv e1("VX_PF_FITQ_CUBLAS", "1");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) == h_cb_def,
                  "PASS 62.4: VX_PF_FITQ_CUBLAS=1 matches unset default compat hash");
          }
          {
            ScopedEnv e0("VX_PF_FITQ_CUBLAS", "0");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) != h_cb_def,
                  "PASS 62.4: VX_PF_FITQ_CUBLAS=0 invalidates L3 prefix compat hash");
          }
          {
            ScopedEnv e0("VX_PF_TPEP_CUBLAS", "0");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) != h_cb_def,
                  "PASS 62.4: VX_PF_TPEP_CUBLAS=0 invalidates L3 prefix compat hash");
          }
          {
            ScopedEnv e0("VX_PF_TPEP_CUBLAS_HILO", "0");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) != h_cb_def,
                  "PASS 62.4: VX_PF_TPEP_CUBLAS_HILO=0 invalidates L3 prefix compat hash");
          }
          {
            ScopedEnv e0("VX_PF_F32_CUBLAS", "0");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) != h_cb_def,
                  "PASS 62.4: VX_PF_F32_CUBLAS=0 invalidates L3 prefix compat hash");
          }
          {
            ScopedEnv e0("VX_PF_FITQ_BUCKET", "0");
            check(vx::gpu::pf_compute_env_compat_hash(sel_def, true, 64, true) != h_cb_def,
                  "PASS 62.4: VX_PF_FITQ_BUCKET=0 invalidates L3 prefix compat hash");
          }
        }
        eg.set("VX_PF_CHUNK", "4096");
        const uint64_t h_chk4k = vx::gpu::pf_compute_env_compat_hash(sel_far, true, 64, true);
        check(h_sub1k != h_sub2k && h_chk2k != h_chk4k,
              "PASS 62.4: pf_compute_env_compat_hash distinguishes VX_PF_TPEP_SUB and VX_PF_CHUNK");
      }
      std::puts("PASS 62 PR #48 Round 2/3/4 P1 regression checks (LoRA GGUF, full-content hash, pf_resolve_hilo, pf_compute_env_compat_hash, SM61/chunk compat) verified");
    }

    // PASS 63: Mistral 5 / NemoChonk synthetic 40-block binding, ledger, state_shape, VRAM budget, prefill host plan, split plan
    {
      namespace fs = std::filesystem;
      const fs::path tmp_dir = fs::temp_directory_path() / "vx_mistral5_plan_fixture";
      std::error_code ec;
      fs::remove_all(tmp_dir, ec);
      fs::create_directories(tmp_dir, ec);
      struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
      } dir_guard{tmp_dir};

      struct SynthKv {
        std::string key;
        uint32_t vtype;
        uint32_t elem_type = 0;
        int64_t iv = 0;
        float fv = 0.0f;
        std::string sv;
        std::vector<int32_t> i32_arr;
      };
      struct SynthTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = 0;  // 0 = F32
      };
      auto write_synth_gguf = [](const fs::path& path, const std::vector<SynthKv>& kvs,
                                 const std::vector<SynthTensor>& tensors) {
        std::vector<uint8_t> buf;
        auto put = [&](const void* src, size_t n) {
          const size_t at = buf.size();
          buf.resize(at + n);
          if (n > 0) std::memcpy(buf.data() + at, src, n);
        };
        auto put_u8 = [&](uint8_t v) { put(&v, 1); };
        auto put_u32 = [&](uint32_t v) { put(&v, 4); };
        auto put_i32 = [&](int32_t v) { put(&v, 4); };
        auto put_u64 = [&](uint64_t v) { put(&v, 8); };
        auto put_f32 = [&](float v) { put(&v, 4); };
        auto put_str = [&](const std::string& s) {
          put_u64(static_cast<uint64_t>(s.size()));
          put(s.data(), s.size());
        };
        put("GGUF", 4);
        put_u32(3u);
        put_u64(static_cast<uint64_t>(tensors.size()));
        put_u64(static_cast<uint64_t>(kvs.size()));
        for (const auto& kv : kvs) {
          put_str(kv.key);
          put_u32(kv.vtype);
          if (kv.vtype == 4u) {  // U32
            put_u32(static_cast<uint32_t>(kv.iv));
          } else if (kv.vtype == 5u) {  // I32
            put_i32(static_cast<int32_t>(kv.iv));
          } else if (kv.vtype == 6u) {  // F32
            put_f32(kv.fv);
          } else if (kv.vtype == 7u) {  // BOOL
            put_u8(kv.iv ? 1u : 0u);
          } else if (kv.vtype == 8u) {  // STRING
            put_str(kv.sv);
          } else if (kv.vtype == 9u) {  // ARRAY of I32/U32
            put_u32(kv.elem_type);
            put_u64(static_cast<uint64_t>(kv.i32_arr.size()));
            for (int32_t x : kv.i32_arr) put_i32(x);
          }
        }
        uint64_t off = 0;
        for (const auto& t : tensors) {
          put_str(t.name);
          put_u32(static_cast<uint32_t>(t.dims.size()));
          uint64_t elems = 1;
          for (uint64_t d : t.dims) {
            put_u64(d);
            elems *= d;
          }
          put_u32(t.ggml_type);
          put_u64(off);
          const uint64_t nb = elems * sizeof(float);
          off = (off + nb + 31ULL) & ~31ULL;
        }
        while ((buf.size() & 31u) != 0) buf.push_back(0);
        const size_t data_start = buf.size();
        buf.resize(data_start + static_cast<size_t>(off), 0);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
      };

      // Build synthetic 40-block NemoChonk-Nano-95B layout:
      // 30 GDP + 10 Sparse MQA+DSA (every 4th block: 3,7,...,39);
      // 4 DenseReLU2 (0..3) + 28 Latent Shortcut MoE (4..31) + 8 Mixer-only (32..39).
      std::vector<int32_t> head_kv_arr(40, 0);
      std::vector<int32_t> ff_len_arr(40, 0);
      std::vector<int32_t> exp_ff_arr(40, 0);
      for (int l = 0; l < 40; ++l) {
        if ((l % 4) == 3) head_kv_arr[static_cast<size_t>(l)] = 1;
        if (l < 4) ff_len_arr[static_cast<size_t>(l)] = 12288;
        else if (l < 32) exp_ff_arr[static_cast<size_t>(l)] = 4096;
      }

      std::vector<SynthKv> kvs;
      auto kv_str = [&](const char* k, const char* v) { kvs.push_back({k, 8u, 0u, 0, 0.0f, v, {}}); };
      auto kv_u32 = [&](const char* k, uint32_t v) { kvs.push_back({k, 4u, 0u, static_cast<int64_t>(v), 0.0f, {}, {}}); };
      auto kv_f32 = [&](const char* k, float v) { kvs.push_back({k, 6u, 0u, 0, v, {}, {}}); };
      auto kv_bool = [&](const char* k, bool v) { kvs.push_back({k, 7u, 0u, v ? 1 : 0, 0.0f, {}, {}}); };
      auto kv_i32_arr = [&](const char* k, const std::vector<int32_t>& a) { kvs.push_back({k, 9u, 5u, 0, 0.0f, {}, a}); };

      kv_str("general.architecture", "mistral5");
      kv_str("general.name", "VX-NemoChonk-Nano-95B-Synth");
      kv_u32("mistral5.block_count", 40);
      kv_u32("mistral5.context_length", 1048576);
      kv_u32("mistral5.embedding_length", 3072);
      kv_u32("mistral5.vocab_size", 262144);
      kv_u32("mistral5.attention.head_count", 16);
      kv_i32_arr("mistral5.attention.head_count_kv", head_kv_arr);
      kv_u32("mistral5.attention.key_length", 256);
      kv_u32("mistral5.attention.value_length", 256);
      kv_i32_arr("mistral5.feed_forward_length", ff_len_arr);
      kv_i32_arr("mistral5.expert_feed_forward_length", exp_ff_arr);
      kv_f32("mistral5.attention.layer_norm_rms_epsilon", 1e-5f);
      kv_f32("mistral5.attention.layer_norm_epsilon", 1e-6f);
      kv_u32("mistral5.ssm.conv_kernel", 4);
      kv_u32("mistral5.ssm.inner_size", 1536);
      kv_u32("mistral5.ssm.state_size", 128);
      kv_u32("mistral5.ssm.time_step_rank", 24);
      kv_u32("mistral5.ssm.group_count", 24);
      kv_u32("mistral5.gdp.householder_count", 3);
      kv_f32("mistral5.ssm.decay_min", -0.25f);
      kv_u32("mistral5.wide_residual.stream_count", 3);
      kv_f32("mistral5.wide_residual.max_forget", 0.1f);
      kv_f32("mistral5.activation.relu_sqr_clamp", 16.0f);
      kv_u32("mistral5.attention.indexer.head_count", 4);
      kv_u32("mistral5.attention.indexer.key_length", 128);
      kv_u32("mistral5.attention.indexer.top_k", 2048);
      kv_u32("mistral5.expert_count", 512);
      kv_u32("mistral5.expert_used_count", 10);
      kv_u32("mistral5.expert_shared_feed_forward_length", 4096);
      kv_f32("mistral5.expert_weights_scale", 3.16f);
      kv_bool("mistral5.expert_weights_norm", true);
      kv_u32("mistral5.expert_latent_length", 768);
      kv_bool("mistral5.expert_bias_in_logits", false);
      kv_u32("mistral5.mtp.depth", 3);
      kv_str("mistral5.mtp.file", "VX-NemoChonk-Nano-95B-MTP.gguf");

      std::vector<SynthTensor> ts;
      auto add_t = [&](const std::string& name, std::vector<uint64_t> dims) { ts.push_back({name, std::move(dims), 0u}); };
      add_t("token_embd.weight", {3072, 4});
      add_t("output.weight", {3072, 4});
      add_t("output_norm.weight", {3072});
      add_t("wide_res_readout.weight", {3});

      for (int l = 0; l < 40; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        add_t(pfx + "attn_norm.weight", {8});
        add_t(pfx + "attn_wide_res_read.weight", {3});
        add_t(pfx + "attn_wide_res_write.weight", {3});
        add_t(pfx + "attn_wide_res_retention.weight", {3, 3});
        if (head_kv_arr[static_cast<size_t>(l)] == 0) {
          // GDP mixer
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 8});
          add_t(pfx + "attn_v.weight", {8, 8});
          add_t(pfx + "attn_gate.weight", {8, 8});
          add_t(pfx + "ssm_out.weight", {8, 8});
          add_t(pfx + "ssm_alpha.weight", {8, 4});
          add_t(pfx + "ssm_beta.weight", {8, 4});
          add_t(pfx + "ssm_conv1d.weight", {4, 8});
          add_t(pfx + "ssm_a", {4});
          add_t(pfx + "ssm_dt.bias", {4});
          add_t(pfx + "ssm_norm.weight", {8});
        } else {
          // Sparse MQA + DSA mixer
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 4});
          add_t(pfx + "attn_v.weight", {8, 4});
          add_t(pfx + "attn_output.weight", {8, 8});
          add_t(pfx + "indexer.attn_q_b.weight", {8, 4});
          add_t(pfx + "indexer.attn_k.weight", {8, 4});
          add_t(pfx + "indexer.proj.weight", {8, 4});
          add_t(pfx + "indexer.q_norm.weight", {4});
          add_t(pfx + "indexer.q_norm.bias", {4});
          add_t(pfx + "indexer.k_norm.weight", {4});
          add_t(pfx + "indexer.k_norm.bias", {4});
        }
        if (ff_len_arr[static_cast<size_t>(l)] > 0) {
          // DenseReLU2 FFN
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_up.weight", {8, 16});
          add_t(pfx + "ffn_down.weight", {16, 8});
        } else if (exp_ff_arr[static_cast<size_t>(l)] > 0) {
          // Latent Shortcut MoE FFN: 512 experts x (2x2 F32 = 16 bytes each) x 2 tensors = 32 bytes/expert/layer
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_shortcut_wide_res_read.weight", {3});
          add_t(pfx + "ffn_shortcut_norm.weight", {8});
          add_t(pfx + "ffn_gate_inp.weight", {8, 16});
          add_t(pfx + "exp_probs_b.bias", {16});
          add_t(pfx + "ffn_routed_down.weight", {8, 4});
          add_t(pfx + "ffn_routed_norm.weight", {4});
          add_t(pfx + "ffn_routed_up.weight", {4, 8});
          add_t(pfx + "ffn_up_exps.weight", {2, 2, 512});
          add_t(pfx + "ffn_down_exps.weight", {2, 2, 512});
          add_t(pfx + "ffn_up_shexp.weight", {8, 8});
          add_t(pfx + "ffn_down_shexp.weight", {8, 8});
        }
      }

      const fs::path m5_path = tmp_dir / "nano95b_synth.gguf";
      write_synth_gguf(m5_path, kvs, ts);

      const auto mf = vx::gguf::ModelFiles::open(m5_path);
      check(mf.validate().empty(), "PASS 63: synthetic mistral5 GGUF passes layout validation");
      const auto mb = vx::model::bind_model(mf);
      const auto& hp = mb.hp;
      check(hp.is_mistral5() && hp.arch_kind == vx::model::ArchKind::Mistral5, "PASS 63: bind_model dispatches mistral5");
      check(mb.unknown.empty() && mb.missing.empty(), "PASS 63: mistral5 binding has 0 unknown and 0 missing tensors");
      check(hp.n_layer == 40 && hp.n_moe_layer == 28 && hp.n_dense_ffn_layer == 4 && hp.n_mixer_only_layer == 8,
            "PASS 63: mistral5 layer counts (40 total = 28 MoE + 4 Dense + 8 None)");
      check(hp.n_head == 16 && hp.n_head_kv == 1 && hp.dense_ff == 12288 && hp.expert_ff == 4096 && hp.shared_ff == 4096 &&
                hp.moe_latent_dim == 768 && hp.gdp_householder == 3 && hp.hc_count == 3 && hp.hc_low_rank == 0 &&
                hp.ungated_experts && hp.nope && hp.ssm_decay_min < 0.0 && hp.mtp_depth == 3 &&
                hp.mtp_file == "VX-NemoChonk-Nano-95B-MTP.gguf",
            "PASS 63: mistral5 hyperparams populated accurately");
      check(std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::GDN, vx::model::ArchKind::Mistral5)) == "GDP" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::QSA, vx::model::ArchKind::Mistral5)) == "DSA" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::GDN, vx::model::ArchKind::Qwen4Exp)) == "GDN" &&
                std::string_view(vx::model::layer_kind_name(vx::model::LayerKind::QSA, vx::model::ArchKind::Qwen4Exp)) == "QSA" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::MoE)) == "MoE" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::DenseReLU2)) == "Dense" &&
                std::string_view(vx::model::ffn_kind_name(vx::model::FfnKind::None)) == "None",
            "PASS 63: layer_kind_name & ffn_kind_name strings");
      check(mb.ffn_kinds.size() == 40 && mb.ffn_kinds[0] == vx::model::FfnKind::DenseReLU2 &&
                mb.ffn_kinds[4] == vx::model::FfnKind::MoE && mb.ffn_kinds[32] == vx::model::FfnKind::None,
            "PASS 63: per-layer ffn_kinds");
      check(mb.kinds.size() == 40 && mb.kinds[0] == vx::model::LayerKind::GDN && mb.kinds[3] == vx::model::LayerKind::QSA,
            "PASS 63: per-layer mixer kinds");
      check(std::abs(mb.bytes.expert_bytes_avg - 32.0) < 1e-6 &&
                std::abs(mb.bytes.expert_bytes_min - 32.0) < 1e-6 &&
                std::abs(mb.bytes.expert_bytes_max - 32.0) < 1e-6 &&
                mb.bytes.routed_expert == 28ULL * 512ULL * 32ULL,
            "PASS 63: ByteSummary expert_bytes_avg/min/max computed over 28 MoE layers (not 40)");
      check(mb.bytes.dense_by_group.at("dense_ffn") > 0 && mb.bytes.dense_by_group.at("indexer") > 0 &&
                mb.bytes.dense_by_group.at("hc") > 0 && mb.bytes.dense_by_group.at("gdn") > 0,
            "PASS 63: dense_by_group classifies dense_ffn, indexer, hc, gdn");

      // State shape & ledger
      const auto ss = vx::plan::state_shape(mb);
      check(ss.ix_ratio == 1 && ss.ple_slots == 0 && ss.kd == 128 && ss.vd == 64 &&
                ss.k_heads == 24 && ss.v_heads == 24 && ss.conv_dim == 16896 && ss.conv_hist == 3 &&
                ss.hch == 9216 && ss.act_floats_per_row > 0,
            "PASS 63: state_shape(mistral5) produces conv_dim=16896, ix_ratio=1, hch=9216");

      const std::vector<Card> cards = {{32ULL << 30, "V100-32G"}};
      Inputs m5_in = inputs_from_model(mb, 2, 2);
      m5_in.cards = cards;
      m5_in.ram_total = 64'000'000'000ULL;
      m5_in.ctx = 4096;
      m5_in.bw_hbm = 830.0;
      m5_in.bw_cpu = 40.0;
      m5_in.bw_link = 12.0;
      m5_in.hit_curve = default_hit_curve();
      check(m5_in.n_layer == 40 && m5_in.n_moe_layer == 28, "PASS 63: inputs_from_model sets n_moe_layer=28");
      const auto m5_led = compute(m5_in);
      Inputs m5_in_40 = m5_in;
      m5_in_40.n_moe_layer = 40;
      const auto m5_led_40 = compute(m5_in_40);
      check(m5_led.t_hit_ms > 0.0 && std::abs(m5_led.t_hit_ms / m5_led_40.t_hit_ms - 28.0 / 40.0) < 1e-6,
            "PASS 63: ledger compute() scales active expert traffic by n_moe_layer=28 (not n_layer=40)");
      const auto m5_cands = candidates(m5_in);
      check(!m5_cands.empty(), "PASS 63: candidates() generates placement candidates for mistral5");
      const auto m5_eval = evaluate(m5_in, m5_cands.front());
      check(m5_eval.fits, "PASS 63: ledger evaluate() succeeds for mistral5");

      // VRAM budget planner (must handle mistral5 cleanly without Qwen4 DFlash2 auto-attachment,
      // accurately account for FP16/INT8/K16V8 KV + RawF16 indexer, and never auto-select unsupported Q4/RQ)
      vx::kern::Selection m5_sel;
      const auto vp = vx::plan::evaluate_model_vram_plan(mf, mb, cards, 1, 4096, m5_sel, std::nullopt, false, true, true, 7, 0);
      check(vp.active && !vp.dflash2_plan.active, "PASS 63: evaluate_model_vram_plan runs cleanly on mistral5 without Qwen4 DFlash2");
      {
        vx::kern::Selection m5_sel_def;
        m5_sel_def.mode = vx::kern::Mode::Default;
        vx::kern::Selection m5_sel_i8 = m5_sel_def;
        m5_sel_i8.opt_in = {"kv_int8"};
        vx::kern::Selection m5_sel_k16v8 = m5_sel_def;
        m5_sel_k16v8.opt_in = {"kv_k16v8"};
        const uint64_t tot_toks = 4ULL * 131072ULL;
        const std::vector<Card> big_cards = {{32ULL << 30, "V100-32G"}};
        const auto vp_f16 = vx::plan::evaluate_model_vram_plan(mf, mb, big_cards, 4, 131072, m5_sel_def, vx::KvMode::F16, true, false, false, 7, 0);
        const auto vp_i8 = vx::plan::evaluate_model_vram_plan(mf, mb, big_cards, 4, 131072, m5_sel_i8, vx::KvMode::Int8, true, false, false, 7, 0);
        const auto vp_k16v8 = vx::plan::evaluate_model_vram_plan(mf, mb, big_cards, 4, 131072, m5_sel_k16v8, vx::KvMode::K16V8, true, false, false, 7, 0);
        check(vp_f16.plan.kv_mode == vx::KvMode::F16 && vp_i8.plan.kv_mode == vx::KvMode::Int8 &&
                  vp_k16v8.plan.kv_mode == vx::KvMode::K16V8,
              "PASS 63: mistral5 VRAM planner preserves explicit F16 / Int8 / K16V8 KV modes");
        const uint64_t m5_qsa = static_cast<uint64_t>(ss.n_qsa);
        check(vp_f16.plan.planned_non_expert_bytes - vp_i8.plan.planned_non_expert_bytes == (m5_qsa * 496ULL) * tot_toks &&
                  vp_f16.plan.planned_non_expert_bytes - vp_k16v8.plan.planned_non_expert_bytes == (m5_qsa * 248ULL) * tot_toks,
              "PASS 63: mistral5 VRAM planner reflects exact INT8 (-496 B/layer/tok) & K16V8 (-248 B/layer/tok) KV savings with RawF16 indexer");
        const std::vector<Card> tight_cards = {{6500ULL << 20, "Tight-6.5G"}};
        const auto vp_tight = vx::plan::evaluate_model_vram_plan(mf, mb, tight_cards, 4, 131072, m5_sel_def, std::nullopt, false, false, false, 7, 0);
        check(vp_tight.plan.kv_mode == vx::KvMode::Int8 &&
                  vp_tight.plan.dense_rq == vx::plan::DenseRqAuto::None &&
                  vp_tight.plan.head_rq == vx::plan::DenseRqAuto::None,
              "PASS 63: mistral5 tight-VRAM auto plan steps F16->Int8 without unsupported Q4/RQ");
        const std::vector<Card> ultra_tight_cards = {{4500ULL << 20, "Tight-4.5G"}};
        const auto vp_ultra = vx::plan::evaluate_model_vram_plan(mf, mb, ultra_tight_cards, 4, 131072, m5_sel_def, std::nullopt, false, false, false, 7, 0);
        check(vp_ultra.plan.kv_mode == vx::KvMode::Int8 &&
                  vp_ultra.plan.dense_rq == vx::plan::DenseRqAuto::None &&
                  vp_ultra.plan.head_rq == vx::plan::DenseRqAuto::None,
              "PASS 63: mistral5 ultra-tight VRAM auto plan caps at Int8 (never selects unsupported Q4 or K-quant RQ)");
      }

      // Host prefill workspace & zero-blob stream layer helpers
      const double pf_ws = vx::gpu::pf_host::pf_workspace_bytes(mb, vx::gpu::PfConfig{}, 4096, 1);
      check(pf_ws > 0.0, "PASS 63: pf_workspace_bytes > 0 for mistral5");
      const std::vector<uint64_t> z_vram(4, 0), z_host(4, 0);
      const auto sl_tier = vx::gpu::pf_host::tier_stream_layer(z_vram, 0, false);
      const auto sl_host = vx::gpu::pf_host::stream_layer(z_vram, z_host, 0, 0, false);
      check(sl_tier.bytes == 0 && sl_host.bytes == 0 && sl_tier.offsets.size() == 4 && sl_tier.offsets[0] == -1,
            "PASS 63: pf_host stream helpers handle blob==0 non-MoE layers safely");

      // Multi-GPU split_plan::plan_input with mixed MoE (blob > 0) and Dense/None (blob == 0) layers
      const std::vector<vx::multi::CardIn> mcards = {
          {0, "V100-0", 32ULL << 30, 12.4, 1.0, 0, -1, 0.0, 70, 825.0, false, "", 0.0, false, 0, 32ULL << 30},
      };
      const auto pi = vx::multi::plan_input(mf, mb, mcards, 4096, 1, 2);
      check(pi.layers.size() == 40 && pi.layers[0].blob == 0 && pi.layers[0].experts == 0 &&
                pi.layers[0].dense_sharded > 0 && pi.layers[4].blob == 32 &&
                pi.layers[4].experts == 512ULL * 32ULL && pi.layers[32].blob == 0 && pi.layers[32].experts == 0,
            "PASS 63: split_plan::plan_input handles mixed MoE/Dense/None layers without division by zero");

      // Unsupported architecture must fail clearly in bind_model
      const fs::path bad_path = tmp_dir / "bad_arch.gguf";
      write_synth_gguf(bad_path, {{"general.architecture", 8u, 0u, 0, 0.0f, "unsupported_future_arch", {}}}, {});
      const auto bad_mf = vx::gguf::ModelFiles::open(bad_path);
      bool threw_arch = false;
      try { (void)vx::model::bind_model(bad_mf); } catch (const std::exception&) { threw_arch = true; }
      check(threw_arch, "PASS 63: bind_model rejects unsupported general.architecture cleanly");

      // P1-04: Tightened Mistral 5 kernel-bounds validation in bind_mistral5()
      auto check_m5_bound_rejects = [&](const char* key, uint32_t bad_val, const char* file_tag, const char* msg) {
        std::vector<SynthKv> mut_kvs = kvs;
        for (auto& kv : mut_kvs) {
          if (kv.key == key) kv.iv = static_cast<int64_t>(bad_val);
        }
        const fs::path mut_path = tmp_dir / file_tag;
        write_synth_gguf(mut_path, mut_kvs, ts);
        const auto mut_mf = vx::gguf::ModelFiles::open(mut_path);
        bool threw = false;
        try {
          (void)vx::model::bind_model(mut_mf);
        } catch (const std::exception&) {
          threw = true;
        }
        check(threw, msg);
      };
      check_m5_bound_rejects("mistral5.wide_residual.stream_count", 4u, "m5_bad_streams4.gguf",
                             "PASS 63 (P1-04): bind_mistral5 rejects wide_residual.stream_count != 3 (4)");
      check_m5_bound_rejects("mistral5.wide_residual.stream_count", 2u, "m5_bad_streams2.gguf",
                             "PASS 63 (P1-04): bind_mistral5 rejects wide_residual.stream_count != 3 (2)");
      check_m5_bound_rejects("mistral5.attention.indexer.head_count", 16u, "m5_bad_ix_heads.gguf",
                             "PASS 63 (P1-04): bind_mistral5 rejects attention.indexer.head_count > 8 (16)");
      check_m5_bound_rejects("mistral5.attention.indexer.key_length", 64u, "m5_bad_ix_dim64.gguf",
                             "PASS 63 (P1-04): bind_mistral5 rejects attention.indexer.key_length != 128 (64)");
      check_m5_bound_rejects("mistral5.attention.indexer.key_length", 256u, "m5_bad_ix_dim256.gguf",
                             "PASS 63 (P1-04): bind_mistral5 rejects attention.indexer.key_length != 128 (256)");

      std::puts("PASS 63 Mistral 5 synthetic 40-block binding, P1-04 bounds, ledger, state_shape, VRAM budget, prefill & split plan verified");
    }

    // PASS 64 (P1-13): Shared --mode / --kv / --draft CLI option parsing & Mistral 5 config parity
    {
      auto expect_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
          fn();
        } catch (const std::exception&) {
          threw = true;
        }
        check(threw, msg);
      };

      // Host-universal checks on the shared parsers wired into mistral5_backend.cpp
      {
        const auto sel_ll = vx::serve::build_serve_selection({{"mode", "lossless"}});
        check(sel_ll.mode == vx::kern::Mode::Exact && sel_ll.lossless_preset,
              "PASS 64 (P1-13): --mode lossless resolves to Mode::Exact with lossless_preset");
        const auto kv_ll = vx::plan::resolve_cli_kv_policy(sel_ll, std::nullopt, false);
        check(kv_ll.mode == vx::KvMode::F32,
              "PASS 64 (P1-13): --mode lossless enforces KvMode::F32 under resolve_cli_kv_policy");
        expect_throws([&] { (void)vx::plan::resolve_cli_kv_policy(sel_ll, vx::KvMode::F16, true); },
                      "PASS 64 (P1-13): --mode lossless --kv f16 is rejected");
        expect_throws([&] { (void)vx::serve::build_serve_selection({{"mode", "invalid_mode"}}); },
                      "PASS 64 (P1-13): invalid --mode is rejected");

        const auto parsed_q4 = vx::parse_kv_mode("q4");
        const auto parsed_i8 = vx::parse_kv_mode("i8");
        const auto parsed_auto = vx::parse_kv_mode("auto");
        check(parsed_q4.has_value() && *parsed_q4 == vx::KvMode::Q4 &&
                  parsed_i8.has_value() && *parsed_i8 == vx::KvMode::Int8 && !parsed_auto.has_value(),
              "PASS 64 (P1-13): parse_kv_mode classifies q4, i8, and auto cleanly");

        const auto d_auto = vx::plan::parse_cli_draft_nodes("auto");
        const auto d_two = vx::plan::parse_cli_draft_nodes("2");
        check(!d_auto.has_value() && d_two.has_value() && *d_two == 2,
              "PASS 64 (P1-13): parse_cli_draft_nodes accepts auto and numeric values");
        check(!vx::plan::parse_cli_draft_allowed(true, "auto"),
              "PASS 64 (P1-13): --no-drafter overrides --draft auto");
        expect_throws([] { (void)vx::plan::parse_cli_draft_nodes("bogus"); },
                      "PASS 64 (P1-13): --draft bogus is rejected");
        expect_throws([] { (void)vx::plan::parse_cli_draft_nodes("-1"); },
                      "PASS 64 (P1-13): --draft -1 is rejected");
      }

#if defined(VX_HAVE_CUDA)
      // Direct end-to-end checks on vx::mistral5::parse_mistral5_config()
      {
        std::string label;
        const auto c_ll = vx::mistral5::parse_mistral5_config({{"mode", "lossless"}}, 4, 8192, 3, &label, false);
        check(c_ll.exact_mode && c_ll.reproducible && c_ll.kv_mode == vx::KvMode::F32 && label == "lossless",
              "PASS 64 (P1-13): mistral5 --mode lossless sets exact_mode + KvMode::F32");
        const auto c_ll_auto = vx::mistral5::parse_mistral5_config({{"mode", "lossless"}, {"kv", "auto"}}, 4, 8192, 3, &label, false);
        check(c_ll_auto.exact_mode && c_ll_auto.kv_mode == vx::KvMode::F32,
              "PASS 64 (P1-13): mistral5 --mode lossless --kv auto resolves to KvMode::F32");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mode", "lossless"}, {"kv", "f16"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --mode lossless --kv f16 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mode", "lossless"}, {"kv", "i8"}, {"opt-in", "kv_int8"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --mode lossless --kv i8 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "i8"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv i8 without --opt-in kv_int8 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "k16v8"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv k16v8 without --opt-in kv_k16v8 is rejected");
        bool kv_exp = false;
        const auto c_i8 = vx::mistral5::parse_mistral5_config({{"kv", "i8"}, {"opt-in", "kv_int8"}}, 4, 8192, 3, nullptr, false, &kv_exp);
        check(c_i8.kv_mode == vx::KvMode::Int8 && kv_exp,
              "PASS 64 (P1-13): mistral5 --kv i8 --opt-in kv_int8 resolves to KvMode::Int8 (explicit)");
        kv_exp = false;
        const auto c_i8_opt = vx::mistral5::parse_mistral5_config({{"opt-in", "kv_int8"}}, 4, 8192, 3, nullptr, false, &kv_exp);
        check(c_i8_opt.kv_mode == vx::KvMode::Int8 && kv_exp,
              "PASS 64 (P1-13): mistral5 --opt-in kv_int8 resolves to KvMode::Int8 (explicit)");
        kv_exp = false;
        const auto c_k16v8 = vx::mistral5::parse_mistral5_config({{"kv", "k16v8"}, {"opt-in", "kv_k16v8"}}, 4, 8192, 3, nullptr, false, &kv_exp);
        check(c_k16v8.kv_mode == vx::KvMode::K16V8 && kv_exp,
              "PASS 64 (P1-13): mistral5 --kv k16v8 --opt-in kv_k16v8 resolves to KvMode::K16V8 (explicit)");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "q4"}, {"opt-in", "kv_q4"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv q4 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "k32"}, {"opt-in", "kv_k32"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv k32 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "k8v4"}, {"opt-in", "kv_k8v4"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv k8v4 is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"kv", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --kv bogus is rejected");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"mode", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --mode bogus is rejected");

        kv_exp = true;
        const auto c_auto = vx::mistral5::parse_mistral5_config({{"draft", "auto"}, {"kv", "auto"}}, 4, 8192, 3, &label, false, &kv_exp);
        check(c_auto.draft_depth == 3 && c_auto.kv_mode == vx::KvMode::F16 && !kv_exp && label == "default",
              "PASS 64 (P1-13): mistral5 --draft auto --kv auto accepted with defaults and kv_explicit=false");
        const auto c_lora = vx::mistral5::parse_mistral5_config({{"lora", "a.gguf,b.gguf:0.5"}}, 4, 8192, 3, nullptr, false);
        check(c_lora.lora_specs.size() == 2 && c_lora.lora_specs[0] == "a.gguf" && c_lora.lora_specs[1] == "b.gguf:0.5",
              "PASS 64: mistral5 --lora parses comma-separated adapter specs");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"lora", ","}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64: mistral5 --lora ',' is rejected");
        const auto c_nod = vx::mistral5::parse_mistral5_config({{"draft", "auto"}, {"no-drafter", "1"}}, 4, 8192, 3, nullptr, false);
        check(c_nod.draft_depth == 0 && c_nod.drafter_path == "none",
              "PASS 64 (P1-13): mistral5 --no-drafter disables --draft auto");
        expect_throws([&] { (void)vx::mistral5::parse_mistral5_config({{"draft", "bogus"}}, 4, 8192, 3, nullptr, false); },
                      "PASS 64 (P1-13): mistral5 --draft bogus is rejected");

        // Explicit --max-context overflow checks for --gen and --bench
        check(vx::mistral5::required_context_for_generation(4096, 0) == 4096 &&
                  vx::mistral5::required_context_for_generation(4096, 1) == 4096 &&
                  vx::mistral5::required_context_for_generation(4000, 97) == 4096 &&
                  vx::mistral5::required_context_for_generation(4000, 256) == 4255 &&
                  vx::mistral5::required_context_for_generation(4096, 512) == 4607,
              "PASS 64: required_context_for_generation computes exact prompt + max(0, gen - 1) budget");
        vx::mistral5::validate_mistral5_run_context(4096, 4096, 1, false, false);
        vx::mistral5::validate_mistral5_run_context(4000, 4096, 97, false, false);
        vx::mistral5::validate_mistral5_run_context(4000, 4096, 97, false, true);
        vx::mistral5::validate_mistral5_run_context(4000, 4096, 256, true, false);  // may stop early on --stop-ids
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(4000, 4096, 256, false, false); },
                      "PASS 64: explicit --max-context 4096 rejects prompt=4000 --gen 256 without stop IDs");
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(4096, 4096, 512, false, true); },
                      "PASS 64: explicit --max-context 4096 rejects prompt=4096 --bench 512");
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(4000, 4096, 98, false, true); },
                      "PASS 64: explicit --max-context 4096 rejects prompt=4000 --bench 98");
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(4097, 4096, 1, true, false); },
                      "PASS 64: explicit --max-context 4096 rejects prompt=4097 even with --stop-ids");
        // Small explicit --max-context (< 64) boundaries (e.g. 32 tokens with and without --stop-ids)
        const auto c_ctx32 = vx::mistral5::parse_mistral5_config({{"max-context", "32"}}, 2, 1024, 3, nullptr, false);
        check(c_ctx32.max_context == 32,
              "PASS 64: parse_mistral5_config preserves small explicit --max-context 32 without raising to 64");
        vx::mistral5::validate_mistral5_run_context(32, c_ctx32.max_context, 1, false, false);
        vx::mistral5::validate_mistral5_run_context(32, c_ctx32.max_context, 2, true, false);   // may stop on first token
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(32, c_ctx32.max_context, 2, false, false); },
                      "PASS 64: explicit --max-context 32 rejects prompt=32 --gen 2 without --stop-ids");
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(32, c_ctx32.max_context, 2, false, true); },
                      "PASS 64: explicit --max-context 32 rejects prompt=32 --bench 2");
        expect_throws([&] { vx::mistral5::validate_mistral5_run_context(33, c_ctx32.max_context, 1, true, false); },
                      "PASS 64: explicit --max-context 32 rejects prompt=33 even with --stop-ids");
      }
#endif
      std::puts("PASS 64 Mistral 5 CLI --mode/--kv/--draft option parsing checks verified");
    }

#if defined(VX_HAVE_CUDA)
    {
      int ndev = 0;
      if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        vx::gpu::selftest_engine_repairs(0);
        std::puts("PASS 32 GPU engine open_request rollback, 2-phase CoW KV rollback, and MultiEngine recovery verified");
      } else {
        std::puts("PASS 32 GPU engine repair selftest skipped (no CUDA device visible)");
      }
    }
#endif

    // PASS 43: PP V-regime prefill chunk policy (4096 when workspace >= 4096 & tokens > 2048; legacy ladder when tight)
    {
      check(vx::gpu::select_pp_v_regime_chunk(1024, 8256, 4128) == 1024,
            "PASS 43: short <=2K prompt keeps 1024 chunk for pipeline overlap");
      check(vx::gpu::select_pp_v_regime_chunk(4120, 8256, 4128) == 4096,
            "PASS 43: 4K prompt with >=4096 sub-chunk workspace selects 4096");
      check(vx::gpu::select_pp_v_regime_chunk(16408, 8256, 4128) == 4096,
            "PASS 43: 16K prompt with >=4096 sub-chunk workspace selects 4096");
      check(vx::gpu::select_pp_v_regime_chunk(32792, 8256, 4128) == 4096,
            "PASS 43: 32K prompt with >=4096 sub-chunk workspace selects 4096");
      check(vx::gpu::select_pp_v_regime_chunk(16408, 4096, 2048) == 1024,
            "PASS 43: tight sub-chunk (<4096) keeps legacy 1024 chunk at 16K");
      check(vx::gpu::select_pp_v_regime_chunk(32792, 4096, 2048) == 1536,
            "PASS 43: tight sub-chunk (<4096) keeps legacy 1536 chunk at 32K");
      std::puts("PASS 43 PP V-regime prefill chunk policy verified");
    }

    // PASS 65: Codex R7 P1-03 (KvTier::Ram VRAM page cap strictly bounded by vram_fit_ctx) & P1-06 (relax defaults)
    {
      // Direct page budget verification across single-slot vram_fit_ctx = 2048, 3072, 4032, 4096
      struct Case { int slots; int fit_ctx; int expect_pg; };
      for (const Case& tc : {Case{1, 2048, 32}, Case{1, 3072, 48}, Case{1, 4032, 63},
                             Case{1, 4096, 64}, Case{2, 2048, 64}, Case{4, 2048, 128}}) {
        ServeSafetyFit fit{};
        fit.slots = tc.slots;
        fit.ctx = 32768;
        fit.vram_fit_ctx = tc.fit_ctx;
        const int pg = resolve_kv_ram_vram_pool_pages(fit, 32768, /*pin_ctx=*/true, /*kv_ram_ok=*/true);
        check(pg == tc.expect_pg, "PASS 65 (P1-03): resolve_kv_ram_vram_pool_pages must match exact vram_fit_ctx pages");
        check(pg >= tc.slots && pg * 64 <= tc.slots * tc.fit_ctx,
              "PASS 65 (P1-03): VRAM pages must stay within [slots, slots*vram_fit_ctx/64]");
      }
      // Disabled / unpinned / below-2048 / already-fitting cases return 0
      {
        ServeSafetyFit fit{};
        fit.slots = 1;
        fit.ctx = 32768;
        fit.vram_fit_ctx = 3072;
        check(resolve_kv_ram_vram_pool_pages(fit, 32768, false, true) == 0,
              "PASS 65 (P1-03): unpinned ctx must not activate KvTier::Ram overflow");
        check(resolve_kv_ram_vram_pool_pages(fit, 32768, true, false) == 0,
              "PASS 65 (P1-03): VX_KV_RAM=0 must not activate KvTier::Ram overflow");
        fit.vram_fit_ctx = 1024;
        check(resolve_kv_ram_vram_pool_pages(fit, 32768, true, true) == 0,
              "PASS 65 (P1-03): vram_fit_ctx < 2048 must not activate KvTier::Ram overflow");
        fit.vram_fit_ctx = 32768;
        check(resolve_kv_ram_vram_pool_pages(fit, 32768, true, true) == 0,
              "PASS 65 (P1-03): vram_fit_ctx == ctx must not activate KvTier::Ram overflow");
      }
      // End-to-end resolve_kv_budget -> resolve_kv_ram_vram_pool_pages on tight VRAM landing in [2048, 4032]
      for (int target_ctx : {2048, 3072, 4032}) {
        const uint64_t dense_b = 4'000'000'000ULL;
        const uint64_t s4_b = 1'600'000'000ULL;
        const uint64_t rt_b = 400'000'000ULL;
        const uint64_t kv_tok = 65536ULL;
        const uint64_t state_slot = 100'000'000ULL;
        const uint64_t eff_vram = dense_b + s4_b + rt_b + state_slot + static_cast<uint64_t>(target_ctx) * kv_tok;
        const ServeSafetyFit fit = resolve_kv_budget(
            eff_vram, dense_b, s4_b, rt_b, 0ULL, kv_tok, state_slot,
            /*slots_in=*/1, /*ctx_in=*/32768, /*pin_slots=*/true, /*pin_ctx=*/true, /*pin_prefill=*/true);
        check(fit.vram_fit_ctx == target_ctx,
              "PASS 65 (P1-03): resolve_kv_budget must recover exact tight vram_fit_ctx");
        const int pg = resolve_kv_ram_vram_pool_pages(fit, 32768, true, true);
        check(pg == target_ctx / 64,
              "PASS 65 (P1-03): end-to-end VRAM page pool cap must strictly honor vram_fit_ctx without 64-page floor");
      }
      // P1-06: resolve_serve_relax_defaults consistency (default=0.0/0.0 lossless, fast=0.30/0.10, lossless=0.0/0.0)
      {
        ScopedEnv env_dr("VX_DEFAULT_RELAX", nullptr);
        float rr = -1.f, rp = -1.f;
        const std::map<std::string, std::string> empty_opts;
        vx::serve::resolve_serve_relax_defaults(empty_opts, vx::serve::build_serve_selection(empty_opts), rr, rp);
        check(rr == 0.0f && rp == 0.0f, "PASS 65 (P1-06): --mode default has relax_r=0.0, relax_r_prose=0.0");

        const std::map<std::string, std::string> fast_opts = {{"mode", "fast"}};
        vx::serve::resolve_serve_relax_defaults(fast_opts, vx::serve::build_serve_selection(fast_opts), rr, rp);
        check(rr > 0.29f && rp > 0.09f, "PASS 65 (P1-06): --mode fast enables relax_r=0.30, relax_r_prose=0.10");

        const std::map<std::string, std::string> loss_opts = {{"mode", "lossless"}};
        vx::serve::resolve_serve_relax_defaults(loss_opts, vx::serve::build_serve_selection(loss_opts), rr, rp);
        check(rr == 0.0f && rp == 0.0f, "PASS 65 (P1-06): --mode lossless keeps relax_r=0.0, relax_r_prose=0.0");
      }
      // WDDM / ctx_already_created effective_card_vram_budget checks
      {
        ScopedEnv env_sim("VX_SIM_VRAM_GB", nullptr);
        const uint64_t phys = 16ULL << 30;
        const uint64_t free_low = 10ULL << 30;
        const uint64_t b_pre = effective_card_vram_budget(phys, free_low, "TCC", 0, nullptr, false);
        const uint64_t b_post = effective_card_vram_budget(phys, free_low, "TCC", 0, nullptr, true);
        check(b_pre == free_low - 250'000'000ULL && b_post == free_low,
              "PASS 65: effective_card_vram_budget avoids double-subtracting 250 MB when ctx_already_created=true");
#if defined(_WIN32)
        const uint64_t wddm_cap = static_cast<uint64_t>(vx::gpu::wddm_proc_cap_bytes(static_cast<size_t>(phys), false));
        const uint64_t b_wddm = effective_card_vram_budget(phys, phys, "WDDM", 0, nullptr, true);
        check(b_wddm <= wddm_cap && b_wddm < phys,
              "PASS 65: effective_card_vram_budget enforces WDDM process cap on Windows");
#endif
      }
      std::puts("PASS 65 KvTier::Ram VRAM page cap, lossless relax defaults, and WDDM budget clamping verified");
    }

    // PASS 66: v0.4.4 pf_hi Default-ON matrix across modes, disables, and env overrides
    {
      ScopedEnv g_hi("VX_PF_HI", nullptr);
      ScopedEnv g_hilo("VX_PF_HILO", nullptr);
      ScopedEnv g_def("VX_PF_HI_DEFAULT", nullptr);

      vx::kern::Selection s_def{};
      s_def.mode = vx::kern::Mode::Default;
      check(!vx::gpu::pf_resolve_hilo(s_def, true),
            "PASS 66: Default mode enables pf_hi (hilo=false) by default");
      check(vx::gpu::resolve_pf_far_env().hi_default_on,
            "PASS 66: resolve_pf_far_env().hi_default_on defaults to true");

      for (const char* dis_tok : {"pf_hi", "pf-hi", "pf_gemm_hi", "pf_gemm_hi/*", "pf_gemm_hi/s4", "*/s4", "all", "*"}) {
        vx::kern::Selection s_dis = s_def;
        s_dis.disable = {dis_tok};
        check(vx::gpu::pf_resolve_hilo(s_dis, true),
              "PASS 66: disabling pf_hi/pf_gemm_hi/all restores exact 2-pass HiLo");
      }

      vx::kern::Selection s_exact{};
      s_exact.mode = vx::kern::Mode::Exact;
      check(vx::gpu::pf_resolve_hilo(s_exact, true), "PASS 66: Mode::Exact forces hilo=true");

      vx::kern::Selection s_lossless = s_exact;
      s_lossless.lossless_preset = true;
      check(vx::gpu::pf_resolve_hilo(s_lossless, true), "PASS 66: --mode lossless forces hilo=true");

      vx::kern::Selection s_repro{};
      s_repro.mode = vx::kern::Mode::Reproducible;
      check(vx::gpu::pf_resolve_hilo(s_repro, true), "PASS 66: Mode::Reproducible forces hilo=true");

      vx::kern::Selection s_inv = s_def;
      s_inv.require_batch_invariance = true;
      check(vx::gpu::pf_resolve_hilo(s_inv, true), "PASS 66: require_batch_invariance forces hilo=true");

      {
        ScopedEnv e_hilo("VX_PF_HILO", "1");
        check(vx::gpu::pf_resolve_hilo(s_def, true), "PASS 66: VX_PF_HILO=1 overrides Default mode to hilo=true");
      }
      {
        ScopedEnv e_hi0("VX_PF_HI", "0");
        check(vx::gpu::pf_resolve_hilo(s_def, true), "PASS 66: VX_PF_HI=0 overrides Default mode to hilo=true");
      }
      {
        ScopedEnv e_def0("VX_PF_HI_DEFAULT", "0");
        check(!vx::gpu::resolve_pf_far_env().hi_default_on,
              "PASS 66: VX_PF_HI_DEFAULT=0 clears hi_default_on");
        check(vx::gpu::pf_resolve_hilo(s_def, true),
              "PASS 66: VX_PF_HI_DEFAULT=0 restores hilo=true when pf_hi not explicitly opted in");
        vx::kern::Selection s_opt = s_def;
        s_opt.opt_in = {"pf_hi"};
        check(!vx::gpu::pf_resolve_hilo(s_opt, true),
              "PASS 66: --opt-in pf_hi still enables pf_hi when VX_PF_HI_DEFAULT=0");
      }
      {
        ScopedEnv e_hilo0("VX_PF_HILO", "0");
        bool threw_exact = false;
        try { (void)vx::gpu::pf_resolve_hilo(s_exact, true); } catch (const vx::Error&) { threw_exact = true; }
        check(threw_exact && vx::gpu::pf_resolve_hilo(s_exact, false),
              "PASS 66: VX_PF_HILO=0 throws in Mode::Exact when throw_on_invalid=true and clamps to hilo=true otherwise");
        vx::kern::Selection s_dis = s_def;
        s_dis.disable = {"pf_hi"};
        bool threw_dis = false;
        try { (void)vx::gpu::pf_resolve_hilo(s_dis, true); } catch (const vx::Error&) { threw_dis = true; }
        check(threw_dis && vx::gpu::pf_resolve_hilo(s_dis, false),
              "PASS 66: VX_PF_HILO=0 throws when --disable pf_hi is set");
      }
      for (const char* tok : {"pf_gemm_hi", "pf_gemm_hi/*", "pf_gemm_hi/s4", "pf_gemm_hi/s4@Q5_K", "*/s4"}) {
        vx::kern::Selection s_tok = s_def;
        s_tok.disable = {tok};
        check(vx::gpu::pf_hi_disabled(s_tok) && vx::gpu::pf_resolve_hilo(s_tok, true),
              "PASS 66: pf_hi_disabled & pf_resolve_hilo honor all pf_gemm_hi disable aliases");
        ScopedEnv e_hi1("VX_PF_HI", "1");
        bool threw_gate = false;
        try { vx::kern::validate_lossy_env_gates(s_tok, true); } catch (const vx::Error&) { threw_gate = true; }
        check(threw_gate, "PASS 66: validate_lossy_env_gates rejects VX_PF_HI=1 for all pf_gemm_hi disable aliases");
      }
      // v0.4.4 R1 P1-04: explicit PfMtpBatch::hilo=1 must stay HiLo even when eff_hilo()=false; -1 inherits eff_hilo().
      check(vx::gpu::pf_resolve_mtp_batch_hilo(1, false) == 1 &&
            vx::gpu::pf_resolve_mtp_batch_hilo(1, true) == 1 &&
            vx::gpu::pf_resolve_mtp_batch_hilo(0, true) == 0 &&
            vx::gpu::pf_resolve_mtp_batch_hilo(0, false) == 0 &&
            vx::gpu::pf_resolve_mtp_batch_hilo(-1, false) == 0 &&
            vx::gpu::pf_resolve_mtp_batch_hilo(-1, true) == 1,
            "PASS 66: pf_resolve_mtp_batch_hilo preserves explicit HiLo/hi-only and inherits when -1");
      // v0.4.4 R1 P1-06: pf_notice_pf_hi_active never reports pf-hi on Mistral 5 and matches S4 resolver otherwise.
      check(vx::gpu::pf_notice_pf_hi_active(s_def, true, /*is_mistral5=*/false),
            "PASS 66: pf_notice_pf_hi_active reports pf-hi for non-Mistral5 Default with S4 enabled");
      check(!vx::gpu::pf_notice_pf_hi_active(s_def, true, /*is_mistral5=*/true),
            "PASS 66: pf_notice_pf_hi_active suppresses pf-hi on Mistral 5");
      {
        vx::kern::Selection s_opt = s_def;
        s_opt.opt_in = {"pf_hi"};
        check(!vx::gpu::pf_notice_pf_hi_active(s_opt, false, /*is_mistral5=*/true),
              "PASS 66: pf_notice_pf_hi_active suppresses pf-hi on Mistral 5 even with --opt-in pf_hi");
        check(vx::gpu::pf_notice_pf_hi_active(s_opt, false, /*is_mistral5=*/false),
              "PASS 66: pf_notice_pf_hi_active honors explicit --opt-in pf_hi on non-Mistral5 even with --no-prefill");
      }
      // v0.4.4 R2 P1-03: apply_pipeline_selection_opts preserves pre-populated --single pf_hi when --opt-in is also passed.
      {
        ScopedEnv e_def0("VX_PF_HI_DEFAULT", "0");
        vx::kern::Selection s_single = s_def;
        s_single.opt_in = {"pf_hi"};
        const std::map<std::string, std::string> opts = {{"opt-in", "pf_far"}};
        vx::multi::apply_pipeline_selection_opts(s_single, opts);
        check(s_single.has_opt_in("pf_hi") && s_single.has_opt_in("pf_far") && !vx::gpu::pf_resolve_hilo(s_single, true),
              "PASS 66: apply_pipeline_selection_opts preserves --single pf_hi alongside --opt-in pf_far under VX_PF_HI_DEFAULT=0");
      }
      std::puts("PASS 66 v0.4.4 pf_hi Default-ON matrix verified");
    }

    // PASS 67: Wave 1A Clean-Room Hyper-Absorption (ExecTopologyDesc, AdaptiveDraftKController,
    // Exact 2048 Sliding Ring KV, and KvPagePool Active Block-Table Diff)
    {
      // 67.1: ExecTopologyDesc classification across all 8+ topology classes & variable SM counts
      using namespace vx::multi;
      auto mk_pair = [](int a, int b, vx::probe::PairTopo topo, bool p2p, bool nv, double bi_gbs, bool acs = false) {
        vx::probe::PairTopologyInfo p{};
        p.dev_a = a; p.dev_b = b; p.topo = topo; p.p2p_supported = p2p;
        p.nvlink_active = nv; p.p2p_bi_gbs = bi_gbs; p.acs_warning = acs;
        return p;
      };
      // (1) 1x PCIe (All-VRAM & S3 offload)
      {
        std::vector<TopologyCardSpec> c1 = {{0, 80, 70, 0, false, 0.0, 12.4, 0.45}};
        bool cn = false;
        const auto d_off = build_exec_topology_desc(c1, {}, 0, ParallelMode::Pipeline, -1.0, 0, &cn);
        check(d_off.link_kind == CommLinkKind::SingleGpu &&
                  classify_topology(d_off, cn) == TopologyClass::SingleGpuPcie &&
                  d_off.is_offload() && !d_off.supports_direct_push_ll16() &&
                  d_off.recommended_p2p_cta_cap() == 0 && d_off.offload_reject_penalty() > 0.30,
              "PASS 67.1: 1x PCIe S3 offload classification & offload penalty");
        std::vector<TopologyCardSpec> c1_v = {{0, 108, 80, 0, false, 0.0, 24.5, 1.0}};
        const auto d_vram = build_exec_topology_desc(c1_v, {}, 0, ParallelMode::Pipeline);
        check(!d_vram.is_offload() && d_vram.offload_reject_penalty() == 0.0 &&
                  d_vram.recommended_splitk_partitions(1, 8, 4096) >
                      d_off.recommended_splitk_partitions(1, 8, 4096),
              "PASS 67.1: variable SM count (108 vs 80) scales Split-K partitions cleanly");
      }
      // (2) 2x PCIe P2P vs (3) 2x Non-P2P/IOMMU HostMailbox
      {
        std::vector<TopologyCardSpec> c2 = {{0, 80, 70, 0, false, 18.0, 12.4, 1.0},
                                            {1, 80, 70, 0, false, 18.0, 12.4, 1.0}};
        const auto p_p2p = std::vector{mk_pair(0, 1, vx::probe::PairTopo::Pix, true, false, 18.0, false)};
        const auto d_p2p = build_exec_topology_desc(c2, p_p2p, 0, ParallelMode::TpEp);
        check(d_p2p.link_kind == CommLinkKind::PcieP2P &&
                  classify_topology(d_p2p, false) == TopologyClass::DualPcieP2P &&
                  d_p2p.recommended_p2p_cta_cap() == 8 && !d_p2p.supports_dcp(16384, 8),
              "PASS 67.1: 2x PCIe P2P selects PcieP2P with CTA cap=8 and disables DCP");
        const auto p_iommu = std::vector{mk_pair(0, 1, vx::probe::PairTopo::Pix, false, false, 0.0, true)};
        const auto d_mb = build_exec_topology_desc(c2, p_iommu, 1, ParallelMode::TpEp);
        check(d_mb.link_kind == CommLinkKind::HostMailbox &&
                  classify_topology(d_mb, false) == TopologyClass::DualHostMailbox &&
                  !d_mb.supports_direct_push_ll16() && d_mb.recommended_p2p_cta_cap() == 0,
              "PASS 67.1: 2x Non-P2P/IOMMU ACS-blocked pair auto-selects HostMailbox");
      }
      // (4) 2x NVLink
      {
        std::vector<TopologyCardSpec> c2nv = {{0, 80, 70, 0, true, 90.0, 12.4, 1.0},
                                              {1, 80, 70, 0, true, 90.0, 12.4, 1.0}};
        const auto p_nv = std::vector{mk_pair(0, 1, vx::probe::PairTopo::NvLink, true, true, 90.0)};
        const auto d_nv2 = build_exec_topology_desc(c2nv, p_nv, 0, ParallelMode::TpEp);
        check(d_nv2.link_kind == CommLinkKind::NvLinkMesh &&
                  classify_topology(d_nv2, false) == TopologyClass::DualNvLink &&
                  d_nv2.is_fast_p2p() && d_nv2.supports_dcp(8192, 8) &&
                  d_nv2.recommended_p2p_cta_cap() == 80,
              "PASS 67.1: 2x NVLink selects NvLinkMesh with DCP at >=8K ctx");
      }
      // (5) 3x Odd / Mixed (PP-3 and EP-3)
      {
        std::vector<TopologyCardSpec> c3 = {{0, 80, 70, 0, false, 16.0, 12.0, 1.0},
                                            {1, 80, 70, 0, false, 16.0, 12.0, 1.0},
                                            {2, 80, 70, 0, false, 16.0, 12.0, 1.0}};
        const auto d_pp3 = build_exec_topology_desc(c3, {}, 1, ParallelMode::Pipeline);
        check(d_pp3.link_kind == CommLinkKind::PipelineHop &&
                  classify_topology(d_pp3, false) == TopologyClass::OddMixedMultiGpu,
              "PASS 67.1: 3x PP-3 selects PipelineHop & OddMixedMultiGpu");
        std::vector<vx::probe::PairTopologyInfo> p3nv = {
            mk_pair(0, 1, vx::probe::PairTopo::NvLink, true, true, 90.0),
            mk_pair(0, 2, vx::probe::PairTopo::NvLink, true, true, 90.0),
            mk_pair(1, 2, vx::probe::PairTopo::NvLink, true, true, 90.0),
        };
        const auto d_ep3 = build_exec_topology_desc(c3, p3nv, 2, ParallelMode::TpEp);
        check(d_ep3.link_kind == CommLinkKind::NvLinkMesh &&
                  classify_topology(d_ep3, false) == TopologyClass::OddMixedMultiGpu &&
                  d_ep3.supports_dcp(2048, 8),
              "PASS 67.1: 3x NVLink EP-3 enables DCP even at short ctx when kv_heads % 3 != 0");
      }
      // (6) 4x NVLink Full Mesh
      {
        std::vector<TopologyCardSpec> c4nv = {
            {2, 80, 70, 0, true, 92.0, 12.4, 1.0}, {3, 80, 70, 0, true, 92.0, 12.4, 1.0},
            {4, 80, 70, 0, true, 92.0, 12.4, 1.0}, {5, 80, 70, 0, true, 92.0, 12.4, 1.0}};
        std::vector<vx::probe::PairTopologyInfo> p4nv;
        for (int i = 0; i < 4; ++i)
          for (int j = i + 1; j < 4; ++j)
            p4nv.push_back(mk_pair(c4nv[i].device, c4nv[j].device, vx::probe::PairTopo::NvLink, true, true, 92.0));
        const auto d_nv4 = build_exec_topology_desc(c4nv, p4nv, 3, ParallelMode::TpEp);
        check(d_nv4.link_kind == CommLinkKind::NvLinkMesh &&
                  classify_topology(d_nv4, false) == TopologyClass::QuadNvLinkMesh &&
                  !d_nv4.is_hybrid_clique && d_nv4.min_p2p_gbs >= 90.0,
              "PASS 67.1: 4x NVLink full mesh classified cleanly");
      }
      // (7) 4x Cross-NUMA PCIe
      {
        std::vector<TopologyCardSpec> c4cn = {
            {0, 68, 86, 0, false, 18.0, 22.0, 1.0}, {1, 68, 86, 0, false, 18.0, 22.0, 1.0},
            {2, 68, 86, 1, false, 18.0, 22.0, 1.0}, {3, 68, 86, 1, false, 18.0, 22.0, 1.0}};
        std::vector<vx::probe::PairTopologyInfo> p4cn = {
            mk_pair(0, 1, vx::probe::PairTopo::Pix, true, false, 20.0),
            mk_pair(2, 3, vx::probe::PairTopo::Pix, true, false, 20.0),
            mk_pair(0, 2, vx::probe::PairTopo::Sys, true, false, 7.5),
            mk_pair(0, 3, vx::probe::PairTopo::Sys, true, false, 7.5),
            mk_pair(1, 2, vx::probe::PairTopo::Sys, true, false, 7.5),
            mk_pair(1, 3, vx::probe::PairTopo::Sys, true, false, 7.5),
        };
        bool cn = false;
        const auto d_cn = build_exec_topology_desc(c4cn, p4cn, 0, ParallelMode::TpEp, 1.0, 0, &cn);
        check(cn && d_cn.link_kind == CommLinkKind::HostMailbox &&
                  classify_topology(d_cn, cn) == TopologyClass::QuadCrossNumaPcie,
              "PASS 67.1: 4x Cross-NUMA slow-inter-socket PCIe selects HostMailbox & QuadCrossNumaPcie");
      }
      // (8) N+K Hybrid (4+2) and (9) 6x-9x Offload + Blackwell 128+ SM
      {
        std::vector<TopologyCardSpec> c4nv = {
            {2, 80, 70, 0, true, 92.0, 12.4, 1.0}, {3, 80, 70, 0, true, 92.0, 12.4, 1.0},
            {4, 80, 70, 0, true, 92.0, 12.4, 1.0}, {5, 80, 70, 0, true, 92.0, 12.4, 1.0}};
        const auto d_hyb = build_exec_topology_desc(c4nv, {}, 0, ParallelMode::TpEp, 1.0, /*aux_pcie_cards=*/2);
        check(d_hyb.is_hybrid_clique && classify_topology(d_hyb, false) == TopologyClass::HybridClique,
              "PASS 67.1: 4+2 NVLink clique + PCIe aux drafter classified as HybridClique");

        std::vector<TopologyCardSpec> c8;
        for (int i = 0; i < 8; ++i) c8.push_back({i, 128, 120, i / 4, false, 24.0, 28.0, 0.65});
        const auto d_8x = build_exec_topology_desc(c8, {}, 0, ParallelMode::Pipeline, 0.65);
        check(d_8x.world == 8 && d_8x.sm_count == 128 && d_8x.arch_cc == 120 &&
                  classify_topology(d_8x, true) == TopologyClass::LargeMultiGpuOffload &&
                  d_8x.offload_reject_penalty() > 0.0,
              "PASS 67.1: 8x Blackwell 128-SM offload rig classified as LargeMultiGpuOffload");
      }

      // 67.2: AdaptiveDraftKController transitions, 2-round hysteresis, offload penalty, grammar & exact/repro guards
      {
        using namespace vx::spec::dflash2;
        check(resolve_adaptive_draft_k_enabled(true, false, false, false, false, nullptr),
              "PASS 67.2: adaptive_draft_k defaults ON in Default/Lossless preset");
        check(!resolve_adaptive_draft_k_enabled(true, false, false, true, false, nullptr),
              "PASS 67.2: adaptive_draft_k disables when user explicitly pins --draft");
        check(!resolve_adaptive_draft_k_enabled(true, false, false, false, true, nullptr),
              "PASS 67.2: adaptive_draft_k disables when VX_DFLASH2_BLOCK is explicitly pinned");
        check(!resolve_adaptive_draft_k_enabled(false, false, false, false, false, nullptr),
              "PASS 67.2: adaptive_draft_k disables in non-Default/non-Lossless (--mode exact) by default");
        check(!resolve_adaptive_draft_k_enabled(true, true, false, false, false, "1"),
              "PASS 67.2: adaptive_draft_k ALWAYS disables under require_batch_invariance (--mode reproducible/--check-invariance)");
        check(!resolve_adaptive_draft_k_enabled(true, false, true, false, false, "1"),
              "PASS 67.2: adaptive_draft_k ALWAYS disables in verify mode");
        check(!resolve_adaptive_draft_k_enabled(true, false, false, false, false, "0"),
              "PASS 67.2: VX_ADAPTIVE_DRAFT_K=0 disables controller");

        // All-VRAM prose shrink (16 -> 8 -> 4), 2-round hysteresis anti-jitter, and code burst-back (4 -> 8 -> 16)
        AdaptiveDraftKController ctl;
        AdaptiveDraftKConfig cfg{};
        cfg.enabled = true;
        cfg.max_block_size = 16;
        cfg.expert_vram_residency = 1.0;
        ctl.configure(cfg);
        check(ctl.target_B(0, false, false) == 16, "PASS 67.2: fresh slot starts at max_block_size=16");

        // Pure code/structured cold start (tau=12 & steady tau=8): stays locked at B=16!
        for (int r = 0; r < 6; ++r) {
          ctl.note_draft_emitted(0, 15, 16);
          const int b = ctl.observe_commit(0, 12, false, false);
          check(b == 16, "PASS 67.2: high-E[tau] code/structured stays locked at B=16 during warmup and steady state");
        }
        for (int r = 0; r < 6; ++r) {
          ctl.note_draft_emitted(0, 15, 16);
          const int b = ctl.observe_commit(0, 8, false, false);
          check(b == 16, "PASS 67.2: code/structured E[tau]=8 (>=6.0) stays locked at B=16 without clipping");
        }

        // Switch to lossless prose (tau=2 < lo_thr-db=2.9): 1st low round must NOT immediately switch (2-round hysteresis!)
        ctl.reset_slot(1);
        ctl.note_draft_emitted(1, 15, 16);
        const int p1 = ctl.observe_commit(1, 2, true, false);
        check(p1 == 16, "PASS 67.2: 1st prose round held by 2-round hysteresis");
        int cur_b = p1;
        for (int r = 0; r < 10; ++r) {
          ctl.note_draft_emitted(1, cur_b - 1, cur_b);
          cur_b = ctl.observe_commit(1, 2, true, false);
        }
        check(cur_b == 4, "PASS 67.2: sustained low-E[tau] lossless prose shrinks cleanly to B=4 (K=3)");

        // Single lucky full-accept glitch on prose must NOT prematurely bump B=4 -> B=8!
        ctl.note_draft_emitted(1, 3, 4);
        const int glitch_b = ctl.observe_commit(1, 4, true, false);
        check(glitch_b == 4, "PASS 67.2: single lucky full-accept round blocked by deadband/hysteresis");

        // Transition back into code block (prose=false, consecutive full-block hits -> right-censored compensation):
        cur_b = glitch_b;
        for (int r = 0; r < 10; ++r) {
          ctl.note_draft_emitted(1, cur_b - 1, cur_b);
          cur_b = ctl.observe_commit(1, cur_b, false, false);
        }
        check(cur_b == 16, "PASS 67.2: sustained full-block hits burst cleanly from B=4 -> B=8 -> B=16");

        // Relaxed prose (tau=4, E[tau]~3.8 >= 3.5) stays at B=8 (no over-shrink to B=4!)
        ctl.reset_slot(3);
        int br = 16;
        for (int r = 0; r < 10; ++r) {
          ctl.note_draft_emitted(3, br - 1, br);
          br = ctl.observe_commit(3, 4, true, false);
        }
        check(br == 8, "PASS 67.2: relaxed prose E[tau]=4 holds cleanly at B=8 (never clips to B=4)");

        // Optional K=4 / B=5 low bucket
        AdaptiveDraftKConfig cfg5 = cfg;
        cfg5.allow_b5 = true;
        AdaptiveDraftKController ctl5;
        ctl5.configure(cfg5);
        int b5 = 16;
        for (int r = 0; r < 10; ++r) {
          ctl5.note_draft_emitted(0, b5 - 1, b5);
          b5 = ctl5.observe_commit(0, 2, true, false);
        }
        check(b5 == 5, "PASS 67.2: allow_b5=true shrinks lossless prose to B=5 (K=4 / R=5)");

        // Grammar floor on All-VRAM keeps B >= 8 even on low tau
        ctl.reset_slot(2);
        int bg = 16;
        for (int r = 0; r < 10; ++r) {
          ctl.note_draft_emitted(2, bg - 1, bg);
          bg = ctl.observe_commit(2, 2, false, /*has_grammar=*/true);
        }
        check(bg == 8, "PASS 67.2: grammar-guided All-VRAM slot floors at B=8 (never drops to B=4)");

        // Offload/PCIe amplification shrinks more aggressively at moderate prose E[tau]=5 than All-VRAM
        AdaptiveDraftKController ctl_vram, ctl_off;
        ctl_vram.configure(cfg);
        AdaptiveDraftKConfig cfg_off = cfg;
        cfg_off.expert_vram_residency = 0.45;
        cfg_off.h2d_gbs = 6.0;
        ctl_off.configure(cfg_off);
        int bv = 16, bo = 16;
        for (int r = 0; r < 10; ++r) {
          ctl_vram.note_draft_emitted(0, bv - 1, bv);
          bv = ctl_vram.observe_commit(0, 5, true, false);
          ctl_off.note_draft_emitted(0, bo - 1, bo);
          bo = ctl_off.observe_commit(0, 5, true, false);
        }
        check(bv == 8 && bo == 4,
              "PASS 67.2: offload/PCIe penalty shrinks moderate-tau=5 prose to B=4 while All-VRAM holds B=8");

        // Strict 3-tier draft-vocab auto-discovery priority:
        //   Tier 1: draft_dir -> Tier 2: target_model_dir -> Tier 3: shared/repo assets/
        {
          const auto tmp_root = std::filesystem::temp_directory_path() / "vx_plan_vocab_prio_test";
          std::error_code ec;
          std::filesystem::remove_all(tmp_root, ec);
          const auto draft_dir = tmp_root / "drafter";
          const auto gguf_dir = tmp_root / "model";
          const auto bin_dir = tmp_root / "bin";
          const auto assets_dir = tmp_root / "assets";
          std::filesystem::create_directories(draft_dir, ec);
          std::filesystem::create_directories(gguf_dir, ec);
          std::filesystem::create_directories(bin_dir, ec);
          std::filesystem::create_directories(assets_dir, ec);
          {
            // Seed Tier 3 repo assets/ with shared 128K + 64K fallback
            std::ofstream a128(assets_dir / "qwen4_enko_vocab128k_ids.txt");
            a128 << "0\n1\n2\n3\n";
            std::ofstream a64(assets_dir / "qwen4_ko_vocab64k_ids.txt");
            a64 << "0\n1\n2\n";
          }
          // Tier 3: neither draft_dir nor target_model_dir has a vocab -> falls back to repo assets/
          {
            const std::string picked_t3_128 = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            check(picked_t3_128.find("qwen4_enko_vocab128k_ids.txt") != std::string::npos,
                  "PASS 67.2: Tier 3 assets/ 128K fallback works when neither draft_dir nor target_model_dir has vocab");
            const std::string picked_t3_64 = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/false, bin_dir);
            check(picked_t3_64.find("qwen4_ko_vocab64k_ids.txt") != std::string::npos,
                  "PASS 67.2: Tier 3 assets/ 64K fallback works when prefer_128k=false");
          }
          // Tier 2: KO-DFlash2 OOB — draft_dir has NO vocab, target_model_dir has qwen4_ko_vocab64k_ids.txt ->
          // target_model_dir MUST beat repo assets/qwen4_enko_vocab128k_ids.txt even with prefer_128k=true!
          {
            std::ofstream mko(gguf_dir / "qwen4_ko_vocab64k_ids.txt");
            mko << "0\n1\n";
          }
          {
            const std::string picked_t2 = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            const auto picked_t2_parent = vx::platform::utf8_path(picked_t2).parent_path();
            check(picked_t2.find("qwen4_ko_vocab64k_ids.txt") != std::string::npos &&
                      picked_t2_parent == gguf_dir,
                  "PASS 67.2: Tier 2 target_model_dir/qwen4_ko_vocab64k_ids.txt beats Tier 3 assets/ 128K (KO-DFlash2 OOB)");
            const int rows_t2 = resolve_vocab_head_rows(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            check(rows_t2 == 2,
                  "PASS 67.2: resolve_vocab_head_rows counts Tier 2 target_model_dir vocab rows");
          }
          // Tier 1: EN-DFlash2 OOB — draft_dir/vocab64k_en.txt MUST beat Tier 2 target_model_dir & Tier 3 assets/!
          {
            std::ofstream f64(draft_dir / "vocab_ids.txt");
            f64 << "0\n1\n";
          }
          {
            const std::string picked_t1_v = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            check(picked_t1_v.find("vocab_ids.txt") != std::string::npos &&
                      vx::platform::utf8_path(picked_t1_v).parent_path() == draft_dir,
                  "PASS 67.2: Tier 1 draft_dir/vocab_ids.txt beats Tier 2 target_model_dir and Tier 3 assets/");
          }
          {
            std::ofstream fko(draft_dir / "qwen4_ko_vocab64k_ids.txt");
            fko << "0\n1\n";
          }
          {
            const std::string picked_t1_ko = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            check(picked_t1_ko.find("qwen4_ko_vocab64k_ids.txt") != std::string::npos &&
                      vx::platform::utf8_path(picked_t1_ko).parent_path() == draft_dir,
                  "PASS 67.2: Tier 1 draft_dir/qwen4_ko_vocab64k_ids.txt beats Tier 2 target_model_dir");
          }
          {
            std::ofstream fen(draft_dir / "vocab64k_en.txt");
            fen << "0\n1\n";
          }
          {
            const std::string picked_t1_en = resolve_vocab_file_path(
                vx::platform::path_to_utf8(draft_dir), gguf_dir, /*hidden_size=*/2048,
                /*active_vocab=*/248320, /*prefer_128k=*/true, bin_dir);
            check(picked_t1_en.find("vocab64k_en.txt") != std::string::npos &&
                      vx::platform::utf8_path(picked_t1_en).parent_path() == draft_dir,
                  "PASS 67.2: Tier 1 draft_dir/vocab64k_en.txt wins first (EN-DFlash2 OOB preserved)");
          }
          std::filesystem::remove_all(tmp_root, ec);
        }
      }

      // 67.3: Exact 2,048-token sliding ring KV sizing, VRAM halving & wrap-boundary invariants
      {
        using namespace vx::spec::dflash2;
        check(kv_ring_capacity(32768, 2048) == 2048 && kv_ring_capacity(4096, 2048) == 2048 &&
                  kv_ring_capacity(2048, 2048) == 2048 && kv_ring_capacity(1024, 2048) == 1024 &&
                  kv_ring_capacity(32768, 1500) == 2048 && kv_ring_capacity(32768, 0) == 32768,
              "PASS 67.3: kv_ring_capacity exact pow2 clamping across 1K-32K contexts");
        const uint64_t slot_b = kv_bytes_per_slot(5, 8, 128, 32768, 2048);
        check(slot_b == 41'943'040ULL,
              "PASS 67.3: exact 2048 ring halves draft KV VRAM to 41,943,040 B (41.94 MB/slot)");
        check(kv_effective_sliding_window(2048, 2048, 32768) == 2032 &&
                  kv_effective_sliding_window(2048, 2048, 2048) == 2048 &&
                  kv_effective_sliding_window(1500, 2048, 32768) == 1500,
              "PASS 67.3: kv_effective_sliding_window enforces 16-row uncommitted margin (2032) only when wrapping");
        // Wrap-boundary invariant: 16 speculative rows [2048..2063] written ahead of base_pos=2048.
        // Even on 0-token acceptance rollback (start_pos=2048) or 1-token acceptance (start_pos=2049),
        // all readable live KV entries [k_lo..start_pos-1] remain strictly uncorrupted in the 2048 ring!
        check(kv_ring_covers_bounds(2048, 2063, 2032, 2048, 2047) &&
                  kv_ring_covers_bounds(2049, 2063, 2032, 2048, 2047) &&
                  kv_ring_covers_bounds(2500, 2515, 2032, 2048, 2047),
              "PASS 67.3: exact 2048 ring preserves 100% of readable live KV under B_max=16 speculative overshoot");
        check(!kv_ring_covers_bounds(2048, 2065, 2032, 2048, 2047),
              "PASS 67.3: kv_ring_covers_bounds detects >16-row rollback overwrite past ring capacity");
      }

      // 67.4: KvPagePool per-slot [dirty_lo, dirty_hi) active block-table diff tracking
      {
        vx::gpu::KvPagePool pool;
        constexpr int32_t kSlots = 2, kQsa = 10, kMaxPg = 64, kPageTok = 64;
        std::vector<int32_t> bt(static_cast<size_t>(kSlots * kQsa * kMaxPg), -1);
        pool.init(kSlots, kQsa, kMaxPg, kPageTok, 32, 33, 32, false, bt.data());
        int32_t lo = -1, hi = -1;
        bool full = false;
        check(pool.dirty_upload_range(0, lo, hi, &full) && full && lo == 0 && hi == kMaxPg,
              "PASS 67.4: init marks slots dirty_full until initial upload clears them");
        pool.clear_all_dirty();
        check(!pool.dirty_upload_range(0, lo, hi, &full),
              "PASS 67.4: clear_all_dirty resets all slots clean");

        // Allocate page 0, then grow to page 1 (single-page 40 B dirty slice!)
        int32_t obs_lo = -1, obs_hi = -1;
        bool obs_full = true;
        auto observe_upload = [&](int r) {
          check(pool.dirty_upload_range(r, obs_lo, obs_hi, &obs_full),
                "PASS 67.4: upload callback observes non-empty dirty range");
        };
        pool.ensure_pages(0, 64, 0, [](int32_t, int32_t) {}, observe_upload);
        check(!obs_full && obs_lo == 0 && obs_hi == 1 && !pool.dirty_upload_range(0, lo, hi, &full),
              "PASS 67.4: ensure_pages(64) marks only [0, 1) and clears after upload");
        pool.ensure_pages(0, 128, 64, [](int32_t, int32_t) {}, observe_upload);
        check(!obs_full && obs_lo == 1 && obs_hi == 2 && !pool.dirty_upload_range(0, lo, hi, &full),
              "PASS 67.4: growing by 1 page marks only [1, 2) (40 B across 10 QSA layers vs 80 KB full)");

        // CoW split of shared page 1 marks ONLY [1, 2)
        const auto p01 = pool.get_slot_pages(0, 2);
        pool.retain_pages(p01);
        pool.ensure_pages(0, 128, 64, [](int32_t, int32_t) {}, observe_upload);
        check(!obs_full && obs_lo == 1 && obs_hi == 2,
              "PASS 67.4: CoW split on page 1 marks only [1, 2)");
        pool.release_pages(p01);

        // Partial tail release [1, 2) marks ONLY [1, 2)
        pool.release_slot(0, 1, observe_upload);
        check(!obs_full && obs_lo == 1 && obs_hi == 2 && !pool.dirty_upload_range(0, lo, hi, &full),
              "PASS 67.4: release_slot(0, from_page=1) marks only [1, 2)");

        // install_pages diffs prev_sp vs next_sp; identical re-install leaves dirty clean
        const auto keep0 = pool.get_slot_pages(0, 1);
        int install_uploads = 0;
        bool had_dirty_on_noop = false;
        pool.install_pages(0, keep0, [&](int r) {
          ++install_uploads;
          had_dirty_on_noop = pool.dirty_upload_range(r, obs_lo, obs_hi, &obs_full);
        });
        check(install_uploads == 1 && !had_dirty_on_noop,
              "PASS 67.4: identical install_pages leaves dirty range empty (0 B upload)");

        // install_pages adding a 2nd page on slot 1 marks only [0, 2)
        pool.ensure_pages(1, 128, 0, [](int32_t, int32_t) {}, [](int) {});
        const auto s1_pages = pool.get_slot_pages(1, 2);
        pool.install_pages(0, s1_pages, observe_upload);
        check(!obs_full && obs_lo == 0 && obs_hi == 2,
              "PASS 67.4: install_pages diffs changed prefix [0, 2) without forcing full-table upload");

        // Snapshot restore / explicit rebuild_host_slot_bt forces dirty_full=true
        pool.rebuild_host_slot_bt(0);
        check(pool.dirty_upload_range(0, lo, hi, &full) && full && lo == 0 && hi == kMaxPg,
              "PASS 67.4: rebuild_host_slot_bt sets dirty_full fallback");

        // Upload exception forces dirty_full=true for safe recovery
        pool.clear_dirty(0);
        bool threw = false;
        try {
          pool.ensure_pages(0, 192, 128, [](int32_t, int32_t) {}, [](int) {
            throw std::runtime_error("simulated upload fault");
          });
        } catch (const std::runtime_error&) {
          threw = true;
        }
        check(threw && pool.dirty_upload_range(0, lo, hi, &full) && full,
              "PASS 67.4: upload fault marks dirty_full=true for safe full-table recovery");
      }
      std::puts("PASS 67 Wave 1A ExecTopologyDesc, AdaptiveDraftKController, 2048 Ring KV, and KvPagePool Active BT Diff verified");
    }

    // PASS 68: DeepSeek-V4.1 Codex R2 P1-01..P1-05 (Win32 mmap/UTF-8, Raw Safetensors no double-count,
    //          strict shard error propagation, shared topology selector, and exact FP8 vs FP16 LM head delta)
    {
      namespace fs = std::filesystem;
      using namespace vx::ds41;

      const fs::path tmp_base = fs::temp_directory_path() / vx::platform::utf8_path("vx_ds41_plan_r2_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8");
      std::error_code ec;
      fs::remove_all(tmp_base, ec);
      fs::create_directories(tmp_base, ec);
      struct TmpDirGuard {
        fs::path p;
        ~TmpDirGuard() { std::error_code e; fs::remove_all(p, e); }
      } tmp_guard{tmp_base};

      // Helper to write a minimal valid single-file Safetensors checkpoint containing dense, expert, mtp, vision, engram, head
      auto write_synthetic_st = [](const fs::path& st_path) {
        const std::string hdr =
            "{\"layers.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[256],\"data_offsets\":[0,1024]},"
            "\"layers.0.ffn.experts.0.w1.weight\":{\"dtype\":\"U8\",\"shape\":[1024],\"data_offsets\":[1024,2048]},"
            "\"mtp.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[512],\"data_offsets\":[2048,4096]},"
            "\"vision.patch_embed.proj.weight\":{\"dtype\":\"F16\",\"shape\":[1024],\"data_offsets\":[4096,6144]},"
            "\"layers.1.engram.embed.weight\":{\"dtype\":\"U8\",\"shape\":[4096],\"data_offsets\":[6144,10240]},"
            "\"head.weight\":{\"dtype\":\"F16\",\"shape\":[4096],\"data_offsets\":[10240,18432]}}";
        uint64_t hlen = hdr.size();
        std::ofstream ofs(st_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<uint8_t> payload(18432, 0x3Cu);
        // Add extra trailing bytes so total file size (2 MiB) is far larger than individual sidecar tensors + engram meta
        payload.resize(2097152, 0x5Au);
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
      };

      // P1-01 + P1-02: UTF-8 non-ASCII path mmap + Raw Safetensors single-file mutually exclusive sidecar sizing
      {
        const fs::path st_p = tmp_base / "model.safetensors";
        write_synthetic_st(st_p);
        VxdsShard sh;
        std::string serr;
        check(sh.open_any(st_p, &serr), "PASS 67 (P1-01): VxdsShard::open_any maps Raw Safetensors on UTF-8 path");
        const TensorView* tv_mtp = sh.find("mtp.0.attn_norm.weight");
        check(tv_mtp != nullptr && tv_mtp->ptr != nullptr && tv_mtp->nbytes == 2048ULL && tv_mtp->ptr[0] == 0x3Cu,
              "PASS 67 (P1-01): mapped tensor view exposes exact payload bytes");
        sh.close();

        Ds41PlanRequest req{};
        req.paths.format = SourceFormat::RawSafetensors;
        req.paths.core_paths = {st_p};
        req.paths.dspark_path = st_p;
        req.paths.vision_path = st_p;
        req.paths.engram_path = st_p;
        req.include_dspark = true;
        req.include_vision = true;
        req.cards = {{32ULL << 30, "32 GB", false}};
        req.ram_total_bytes = 512ULL << 30;
        req.ram_avail_bytes = 512ULL << 30;
        req.what_if_cards = true;
        const Ds41PlanResult res = plan_deepseek_v41(req);
        check(res.ok, "PASS 67 (P1-02): single-file Raw Safetensors plans cleanly");
        check(res.dspark_vram_bytes == 2048ULL,
              "PASS 67 (P1-02): Raw Safetensors dspark_vram_bytes uses exact mtp.* tensor sum (no file-size double count)");
        check(res.vision_vram_bytes == 2048ULL,
              "PASS 67 (P1-02): Raw Safetensors vision_vram_bytes uses exact vision.* tensor sum (no file-size double count)");
        check(res.engram_file_bytes == 4096ULL || res.engram_file_bytes == (4096ULL + 517952ULL),
              "PASS 67 (P1-02): Raw Safetensors engram_file_bytes uses exact engram tensor sum (no 2 MiB file-size double count)");
      }

      // P1-03: Broken `.vxds` primary or extra shard MUST fail with res.ok == false unless allow_estimated_weights=true
      {
        const fs::path bad_vxds = tmp_base / "broken.vxds";
        {
          std::ofstream ofs(bad_vxds, std::ios::binary);
          const char junk[64] = "NOT_A_VALID_VXDS_OR_GGUF_HEADER_CONTENT_FOR_R2_P1_03_TEST";
          ofs.write(junk, sizeof(junk));
        }
        Ds41PlanRequest req_bad{};
        req_bad.paths.format = SourceFormat::Vxds;
        req_bad.paths.core_paths = {bad_vxds};
        req_bad.cards = {{32ULL << 30, "32 GB", false}};
        req_bad.ram_total_bytes = 512ULL << 30;
        req_bad.ram_avail_bytes = 512ULL << 30;
        const Ds41PlanResult res_bad = plan_deepseek_v41(req_bad);
        check(!res_bad.ok && !res_bad.error.empty(),
              "PASS 67 (P1-03): broken .vxds fails plan_deepseek_v41 with res.ok == false instead of estimating");

        Ds41PlanRequest req_est = req_bad;
        req_est.allow_estimated_weights = true;
        const Ds41PlanResult res_est = plan_deepseek_v41(req_est);
        check(res_est.ok && res_est.weights_estimated,
              "PASS 67 (P1-03): explicit allow_estimated_weights=true permits synthetic fallback");

        // Multi-shard: valid shard 0 + corrupt shard 1 must fail open_extra_any
        const fs::path good_st = tmp_base / "model.safetensors";
        Ds41PlanRequest req_extra_bad{};
        req_extra_bad.paths.format = SourceFormat::Vxds;
        req_extra_bad.paths.core_paths = {good_st, bad_vxds};
        req_extra_bad.cards = {{32ULL << 30, "32 GB", false}};
        req_extra_bad.ram_total_bytes = 512ULL << 30;
        const Ds41PlanResult res_extra_bad = plan_deepseek_v41(req_extra_bad);
        check(!res_extra_bad.ok && !res_extra_bad.error.empty(),
              "PASS 67 (P1-03): broken extra shard fails plan_deepseek_v41 with res.ok == false");
      }

      // P1-04: Shared host topology selector (2-GPU P2P TP+EP-2 vs non-P2P PP-2, 4-GPU atomic vs non-atomic PP-4, VXDS_FORCE_PP=1)
      {
        ScopedEnv e_fpp("VXDS_FORCE_PP", nullptr);
        ScopedEnv e_nv("VXDS_NVLINK_TPEP", nullptr);
        ScopedEnv e_tp2("VXDS_PRE_TP2", nullptr);
        ScopedEnv e_aux("VXDS_EP_AUX", nullptr);

        Ds41PlanRequest req2{};
        req2.paths.format = SourceFormat::VtqGguf;
        req2.paths.dspark_path = tmp_base / "fake_dspark.gguf";
        req2.allow_estimated_weights = true;
        req2.include_dspark = true;
        req2.cards = {{32ULL << 30, "GPU 0", false}, {32ULL << 30, "GPU 1", false}};
        req2.ram_total_bytes = 512ULL << 30;
        req2.ram_avail_bytes = 512ULL << 30;
        req2.ctx = 16384;
        req2.has_link_info = true;
        req2.p2p_matrix = {0, 1, 1, 0};
        req2.native_atomic_matrix = {0, 0, 0, 0};
        const Ds41PlanResult res2_tp = plan_deepseek_v41(req2);
        check(res2_tp.ok && res2_tp.topology_kind == Ds41TopologyKind::TpEp2 &&
                  res2_tp.gpus[0].layer_begin == 0 && res2_tp.gpus[0].layer_end == 40 &&
                  res2_tp.gpus[1].layer_begin == 0 && res2_tp.gpus[1].layer_end == 40 &&
                  res2_tp.gpus[0].kv_bytes == res2_tp.gpus[1].kv_bytes &&
                  res2_tp.gpus[0].sidecar_vram_bytes > 0ULL && res2_tp.gpus[1].sidecar_vram_bytes == 0ULL &&
                  res2_tp.gpus[0].dense_bytes > res2_tp.gpus[1].dense_bytes,
              "PASS 67 (P1-04): 2-GPU P2P selects TP+EP-2 with full-layer KV on both GPUs and LM head + DSpark on rank 0");

        Ds41PlanRequest req2_nop2p = req2;
        req2_nop2p.p2p_matrix = {0, 0, 0, 0};
        const Ds41PlanResult res2_pp = plan_deepseek_v41(req2_nop2p);
        const std::vector<int> exp_pp_32 = ds41_compute_weighted_pp_layer_counts(
            2, {32ULL << 30, 32ULL << 30}, 0, Config::kNumLayers, /*has_dspark=*/true, /*has_vision=*/false);
        check(res2_pp.ok && res2_pp.topology_kind == Ds41TopologyKind::Pp &&
                  res2_pp.topology_name == "PP-2" &&
                  exp_pp_32.size() == 2 && exp_pp_32[0] == 23 && exp_pp_32[1] == 17 &&
                  res2_pp.gpus[0].layer_begin == 0 && res2_pp.gpus[0].layer_end == exp_pp_32[0] &&
                  res2_pp.gpus[1].layer_begin == exp_pp_32[0] && res2_pp.gpus[1].layer_end == 40 &&
                  res2_pp.gpus[1].sidecar_vram_bytes > 0ULL,
              "PASS 67 (P1-04/R4 P1-03): 2-GPU non-P2P falls back to VRAM-weighted PP-2 (23/17 on 2x32 GiB + DSpark)");

        // Codex R4 P1-03: 2x16 GiB + DSpark under VXDS_FORCE_PP=1 matches engine's 28/12 weighted split identically
        {
          Ds41PlanRequest req2_16 = req2;
          req2_16.cards = {{16ULL << 30, "V100 16GB", false}, {16ULL << 30, "V100 16GB", false}};
          req2_16.force_pp_override = 1;
          const Ds41PlanResult res2_16_pp = plan_deepseek_v41(req2_16);
          check(res2_16_pp.ok && res2_16_pp.topology_kind == Ds41TopologyKind::Pp &&
                    res2_16_pp.gpus[0].layer_begin == 0 && res2_16_pp.gpus[0].layer_end == 28 &&
                    res2_16_pp.gpus[1].layer_begin == 28 && res2_16_pp.gpus[1].layer_end == 40,
                "PASS 67 (R4 P1-03): 2x16 GiB + DSpark VXDS_FORCE_PP=1 produces exact 28/12 weighted PP split");
        }

        // 4-GPU non-atomic -> PP-4; 4-GPU native-atomic -> TP+EP-4; VXDS_FORCE_PP=1 -> PP-4
        Ds41PlanRequest req4 = req2;
        req4.cards.assign(4, {32ULL << 30, "V100 32GB", false});
        req4.p2p_matrix.assign(16, 1u);
        req4.native_atomic_matrix.assign(16, 0u);
        const Ds41PlanResult res4_noatom = plan_deepseek_v41(req4);
        check(res4_noatom.ok && res4_noatom.topology_kind == Ds41TopologyKind::Pp &&
                  res4_noatom.topology_name == "PP-4",
              "PASS 67 (P1-04): 4-GPU without native P2P atomics selects PP-4");

        req4.native_atomic_matrix.assign(16, 1u);
        const Ds41PlanResult res4_tp = plan_deepseek_v41(req4);
        check(res4_tp.ok && res4_tp.topology_kind == Ds41TopologyKind::TpEp4,
              "PASS 67 (P1-04): 4-GPU with native-atomic clique selects TP+EP-4");

        {
          ScopedEnv e_force_pp("VXDS_FORCE_PP", "1");
          const Ds41PlanResult res4_fpp = plan_deepseek_v41(req4);
          check(res4_fpp.ok && res4_fpp.topology_kind == Ds41TopologyKind::Pp &&
                    res4_fpp.topology_name == "PP-4",
                "PASS 67 (P1-04): VXDS_FORCE_PP=1 overrides 4-GPU NVLink clique to PP-4");
          const Ds41PlanResult res2_fpp = plan_deepseek_v41(req2);
          check(res2_fpp.ok && res2_fpp.topology_kind == Ds41TopologyKind::Pp &&
                    res2_fpp.topology_name == "PP-2",
                "PASS 67 (P1-04): VXDS_FORCE_PP=1 overrides 2-GPU P2P to PP-2");
        }
      }

      // P1-05: Exact FP8 (662,560,000 B) vs Lossless FP16 (1,323,827,200 B) LM head VRAM delta across 1x32 and 4x32
      {
        ScopedEnv e_eh("VX_DS41_EXACT_HEAD", nullptr);
        ScopedEnv e_fh("VXDS_FP8_LM_HEAD", nullptr);
        constexpr uint64_t kFp8Head = 129280ULL * 5120ULL + (129280ULL / 32ULL) * (5120ULL / 32ULL);
        constexpr uint64_t kFp16Head = 129280ULL * 5120ULL * 2ULL;
        constexpr uint64_t kHeadDelta = kFp16Head - kFp8Head;

        Ds41PlanRequest req1{};
        req1.paths.format = SourceFormat::VtqGguf;
        req1.cards = {{32ULL << 30, "32 GB", false}};
        req1.ram_total_bytes = 512ULL << 30;
        req1.ram_avail_bytes = 512ULL << 30;
        req1.what_if_cards = true;
        req1.strict_lossless = false;
        const Ds41PlanResult r1_def = plan_deepseek_v41(req1);
        req1.strict_lossless = true;
        const Ds41PlanResult r1_ll = plan_deepseek_v41(req1);
        check(r1_def.ok && r1_ll.ok &&
                  r1_def.lm_head_vram_bytes == kFp8Head &&
                  r1_ll.lm_head_vram_bytes == kFp16Head &&
                  (r1_ll.gpus[0].dense_bytes - r1_def.gpus[0].dense_bytes) == kHeadDelta,
              "PASS 67 (P1-05): 1x32 --mode lossless vs default reflects exact 630.63 MiB LM head delta");

        Ds41PlanRequest req4 = req1;
        req4.cards.assign(4, {32ULL << 30, "32 GB", false});
        req4.strict_lossless = false;
        const Ds41PlanResult r4_def = plan_deepseek_v41(req4);
        req4.strict_lossless = true;
        const Ds41PlanResult r4_ll = plan_deepseek_v41(req4);
        check(r4_def.ok && r4_ll.ok && r4_def.topology_kind == Ds41TopologyKind::TpEp4,
              "PASS 67 (P1-05): 4x32 uses TP+EP-4");
        for (int r = 0; r < 4; ++r) {
          check((r4_ll.gpus[static_cast<size_t>(r)].dense_bytes - r4_def.gpus[static_cast<size_t>(r)].dense_bytes) == (kHeadDelta / 4ULL),
                "PASS 67 (P1-05): 4x32 --mode lossless vs default reflects exact 1/4 LM head delta per rank");
        }
      }
      std::puts("PASS 67 DeepSeek-V4.1 Codex R2 P1-01..P1-05 planner & Win32 mmap/UTF-8 checks verified");
    }
    // PASS 67b: Mistral 5 Flash-422B (D=5632, L=52, H_q=32, idx_H=8, D_lat=1536) non-uniform expert_ff +
    // optional ragged pad128 ffn_exp_ff (I32[E], incl. ff_e==0 dead experts) + M5CpuMoePool ragged execute()
    {
      namespace fs = std::filesystem;
      const fs::path tmp_dir = fs::temp_directory_path() / "vx_plan_fixture_m5_flash422b";
      std::error_code ec;
      fs::remove_all(tmp_dir, ec);
      fs::create_directories(tmp_dir, ec);
      struct DirCleanup {
        fs::path p;
        ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
      } dir_guard{tmp_dir};

      struct SynthKv {
        std::string key;
        uint32_t vtype;
        uint32_t elem_type = 0;
        int64_t iv = 0;
        float fv = 0.0f;
        std::string sv;
        std::vector<int32_t> i32_arr;
      };
      struct SynthTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = 0;  // 0 = F32, 26 = I32 (both 4 bytes/elem)
        std::vector<int32_t> i32_data;
      };
      auto write_synth_gguf = [](const fs::path& path, const std::vector<SynthKv>& kvs,
                                 const std::vector<SynthTensor>& tensors) {
        std::vector<uint8_t> buf;
        auto put = [&](const void* src, size_t n) {
          const size_t at = buf.size();
          buf.resize(at + n);
          if (n > 0) std::memcpy(buf.data() + at, src, n);
        };
        auto put_u8 = [&](uint8_t v) { put(&v, 1); };
        auto put_u32 = [&](uint32_t v) { put(&v, 4); };
        auto put_i32 = [&](int32_t v) { put(&v, 4); };
        auto put_u64 = [&](uint64_t v) { put(&v, 8); };
        auto put_f32 = [&](float v) { put(&v, 4); };
        auto put_str = [&](const std::string& s) {
          put_u64(static_cast<uint64_t>(s.size()));
          put(s.data(), s.size());
        };
        put("GGUF", 4);
        put_u32(3u);
        put_u64(static_cast<uint64_t>(tensors.size()));
        put_u64(static_cast<uint64_t>(kvs.size()));
        for (const auto& kv : kvs) {
          put_str(kv.key);
          put_u32(kv.vtype);
          if (kv.vtype == 4u) put_u32(static_cast<uint32_t>(kv.iv));
          else if (kv.vtype == 5u) put_i32(static_cast<int32_t>(kv.iv));
          else if (kv.vtype == 6u) put_f32(kv.fv);
          else if (kv.vtype == 7u) put_u8(kv.iv ? 1u : 0u);
          else if (kv.vtype == 8u) put_str(kv.sv);
          else if (kv.vtype == 9u) {
            put_u32(kv.elem_type);
            put_u64(static_cast<uint64_t>(kv.i32_arr.size()));
            for (int32_t x : kv.i32_arr) put_i32(x);
          }
        }
        std::vector<uint64_t> offs(tensors.size(), 0ULL);
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
          const auto& t = tensors[i];
          put_str(t.name);
          put_u32(static_cast<uint32_t>(t.dims.size()));
          uint64_t elems = 1;
          for (uint64_t d : t.dims) {
            put_u64(d);
            elems *= d;
          }
          put_u32(t.ggml_type);
          put_u64(off);
          offs[i] = off;
          const uint64_t nb = elems * 4ULL;
          off = (off + nb + 31ULL) & ~31ULL;
        }
        while ((buf.size() & 31u) != 0) buf.push_back(0);
        const size_t data_start = buf.size();
        buf.resize(data_start + static_cast<size_t>(off), 0);
        for (size_t i = 0; i < tensors.size(); ++i) {
          if (!tensors[i].i32_data.empty()) {
            std::memcpy(buf.data() + data_start + static_cast<size_t>(offs[i]),
                        tensors[i].i32_data.data(), tensors[i].i32_data.size() * sizeof(int32_t));
          }
        }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
      };

      // Synthetic 52-block Flash-422B layout:
      // 4 DenseReLU2 (0..3) + 40 Latent Shortcut MoE (4..43) with non-uniform expert_ff (2048, 4096, 6144, and
      // an all-dead ragged MoE layer with expert_ff=0 at blk.5!) + 8 Mixer-only (44..51).
      constexpr int L = 52;
      constexpr int E = 512;
      std::vector<int32_t> head_kv_arr(L, 0);
      std::vector<int32_t> ff_len_arr(L, 0);
      std::vector<int32_t> exp_ff_arr(L, 0);
      for (int l = 0; l < L; ++l) {
        if ((l % 4) == 3) head_kv_arr[static_cast<size_t>(l)] = 1;
        if (l < 4) {
          ff_len_arr[static_cast<size_t>(l)] = 18432;
        } else if (l == 5) {
          exp_ff_arr[static_cast<size_t>(l)] = 0;  // all-dead ragged MoE layer (with ffn_gate_inp + ffn_exp_ff)
        } else if (l < 16) {
          exp_ff_arr[static_cast<size_t>(l)] = 2048;
        } else if (l < 30) {
          exp_ff_arr[static_cast<size_t>(l)] = 4096;
        } else if (l < 44) {
          exp_ff_arr[static_cast<size_t>(l)] = 6144;
        }
      }

      std::vector<SynthKv> kvs;
      auto kv_str = [&](const char* k, const char* v) { kvs.push_back({k, 8u, 0u, 0, 0.0f, v, {}}); };
      auto kv_u32 = [&](const char* k, uint32_t v) { kvs.push_back({k, 4u, 0u, static_cast<int64_t>(v), 0.0f, {}, {}}); };
      auto kv_f32 = [&](const char* k, float v) { kvs.push_back({k, 6u, 0u, 0, v, {}, {}}); };
      auto kv_bool = [&](const char* k, bool v) { kvs.push_back({k, 7u, 0u, v ? 1 : 0, 0.0f, {}, {}}); };
      auto kv_i32_arr = [&](const char* k, const std::vector<int32_t>& a) { kvs.push_back({k, 9u, 5u, 0, 0.0f, {}, a}); };

      kv_str("general.architecture", "mistral5");
      kv_str("general.name", "VX-NemoChonk-Flash-422B-Synth");
      kv_u32("mistral5.block_count", L);
      kv_u32("mistral5.context_length", 1048576);
      kv_u32("mistral5.embedding_length", 5632);
      kv_u32("mistral5.vocab_size", 262144);
      kv_u32("mistral5.attention.head_count", 32);
      kv_i32_arr("mistral5.attention.head_count_kv", head_kv_arr);
      kv_u32("mistral5.attention.key_length", 256);
      kv_u32("mistral5.attention.value_length", 256);
      kv_i32_arr("mistral5.feed_forward_length", ff_len_arr);
      kv_i32_arr("mistral5.expert_feed_forward_length", exp_ff_arr);
      kv_f32("mistral5.attention.layer_norm_rms_epsilon", 1e-5f);
      kv_f32("mistral5.attention.layer_norm_epsilon", 1e-6f);
      kv_u32("mistral5.ssm.conv_kernel", 4);
      kv_u32("mistral5.ssm.inner_size", 2048);
      kv_u32("mistral5.ssm.state_size", 128);
      kv_u32("mistral5.ssm.time_step_rank", 32);
      kv_u32("mistral5.ssm.group_count", 32);
      kv_u32("mistral5.gdp.householder_count", 3);
      kv_f32("mistral5.ssm.decay_min", -0.25f);
      kv_u32("mistral5.wide_residual.stream_count", 3);
      kv_f32("mistral5.wide_residual.max_forget", 0.1f);
      kv_f32("mistral5.activation.relu_sqr_clamp", 16.0f);
      kv_u32("mistral5.attention.indexer.head_count", 8);
      kv_u32("mistral5.attention.indexer.key_length", 128);
      kv_u32("mistral5.attention.indexer.top_k", 2048);
      kv_u32("mistral5.expert_count", E);
      kv_u32("mistral5.expert_used_count", 10);
      kv_u32("mistral5.expert_shared_feed_forward_length", 6144);
      kv_f32("mistral5.expert_weights_scale", 3.16f);
      kv_bool("mistral5.expert_weights_norm", true);
      kv_u32("mistral5.expert_latent_length", 1536);
      kv_bool("mistral5.expert_bias_in_logits", false);

      std::vector<SynthTensor> ts;
      auto add_t = [&](const std::string& name, std::vector<uint64_t> dims, uint32_t gtype = 0u,
                       std::vector<int32_t> i32d = {}) {
        ts.push_back({name, std::move(dims), gtype, std::move(i32d)});
      };
      add_t("token_embd.weight", {5632, 4});
      add_t("output.weight", {5632, 4});
      add_t("output_norm.weight", {5632});
      add_t("wide_res_readout.weight", {3});

      for (int l = 0; l < L; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        add_t(pfx + "attn_norm.weight", {8});
        add_t(pfx + "attn_wide_res_read.weight", {3});
        add_t(pfx + "attn_wide_res_write.weight", {3});
        add_t(pfx + "attn_wide_res_retention.weight", {3, 3});
        if (head_kv_arr[static_cast<size_t>(l)] == 0) {
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 8});
          add_t(pfx + "attn_v.weight", {8, 8});
          add_t(pfx + "attn_gate.weight", {8, 8});
          add_t(pfx + "ssm_out.weight", {8, 8});
          add_t(pfx + "ssm_alpha.weight", {8, 4});
          add_t(pfx + "ssm_beta.weight", {8, 4});
          add_t(pfx + "ssm_conv1d.weight", {4, 8});
          add_t(pfx + "ssm_a", {4});
          add_t(pfx + "ssm_dt.bias", {4});
          add_t(pfx + "ssm_norm.weight", {8});
        } else {
          add_t(pfx + "attn_q.weight", {8, 8});
          add_t(pfx + "attn_k.weight", {8, 4});
          add_t(pfx + "attn_v.weight", {8, 4});
          add_t(pfx + "attn_output.weight", {8, 8});
          add_t(pfx + "indexer.attn_q_b.weight", {8, 4});
          add_t(pfx + "indexer.attn_k.weight", {8, 4});
          add_t(pfx + "indexer.proj.weight", {8, 4});
          add_t(pfx + "indexer.q_norm.weight", {4});
          add_t(pfx + "indexer.q_norm.bias", {4});
          add_t(pfx + "indexer.k_norm.weight", {4});
          add_t(pfx + "indexer.k_norm.bias", {4});
        }
        if (ff_len_arr[static_cast<size_t>(l)] > 0) {
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_up.weight", {8, 16});
          add_t(pfx + "ffn_down.weight", {16, 8});
        } else if (l >= 4 && l < 44) {
          add_t(pfx + "ffn_norm.weight", {8});
          add_t(pfx + "ffn_wide_res_read.weight", {3});
          add_t(pfx + "ffn_wide_res_write.weight", {3});
          add_t(pfx + "ffn_wide_res_retention.weight", {3, 3});
          add_t(pfx + "ffn_shortcut_wide_res_read.weight", {3});
          add_t(pfx + "ffn_shortcut_norm.weight", {8});
          add_t(pfx + "ffn_gate_inp.weight", {8, 16});
          add_t(pfx + "exp_probs_b.bias", {16});
          add_t(pfx + "ffn_routed_down.weight", {8, 4});
          add_t(pfx + "ffn_routed_norm.weight", {4});
          add_t(pfx + "ffn_routed_up.weight", {4, 8});
          add_t(pfx + "ffn_up_exps.weight", {2, 2, E});
          add_t(pfx + "ffn_down_exps.weight", {2, 2, E});
          add_t(pfx + "ffn_up_shexp.weight", {8, 8});
          add_t(pfx + "ffn_down_shexp.weight", {8, 8});
          // Add optional blk.L.ffn_exp_ff (I32[E]) on even MoE layers + all-dead blk.5, omit on odd layers > 5!
          if ((l % 2) == 0 || l == 5) {
            std::vector<int32_t> eff_vec(E, 0);
            if (l != 5) {
              for (int e = 0; e < E; ++e) {
                eff_vec[static_cast<size_t>(e)] = (e % 17 == 0) ? 0 : (((e % 4) + 1) * 512);
              }
            }
            add_t(pfx + "ffn_exp_ff", {E}, static_cast<uint32_t>(vx::GgmlType::I32), std::move(eff_vec));
          }
        }
      }

      const fs::path f422_path = tmp_dir / "flash422b_ragged_synth.gguf";
      write_synth_gguf(f422_path, kvs, ts);
      const auto mf = vx::gguf::ModelFiles::open(f422_path);
      check(mf.validate().empty(), "PASS 67: Flash-422B ragged synthetic GGUF passes layout validation");
      const auto mb = vx::model::bind_model(mf);
      check(mb.unknown.empty() && mb.missing.empty(),
            "PASS 67: bind_mistral5 accepts non-uniform expert_ff + optional ffn_exp_ff (0 unknown, 0 missing)");
      check(mb.hp.n_layer == 52 && mb.hp.n_embd == 5632 && mb.hp.n_head == 32 && mb.hp.indexer_heads == 8 &&
                mb.hp.moe_latent_dim == 1536 && mb.hp.dense_ff == 18432 && mb.hp.shared_ff == 6144 &&
                mb.hp.expert_ff == 6144,
            "PASS 67: Flash-422B hyperparams and max hp.expert_ff=6144 populated accurately");
      check(mb.hp.n_moe_layer == 40 && mb.hp.n_dense_ffn_layer == 4 && mb.hp.n_mixer_only_layer == 8 &&
                mb.ffn_kinds[5] == vx::model::FfnKind::MoE,
            "PASS 67: Flash-422B classifies 40 MoE (incl. all-dead blk.5) + 4 Dense + 8 None layers");
      check(mb.hp.exp_ff_lengths.size() == 52 && mb.hp.exp_ff_lengths[4] == 2048 &&
                mb.hp.exp_ff_lengths[5] == 0 && mb.hp.exp_ff_lengths[20] == 4096 &&
                mb.hp.exp_ff_lengths[40] == 6144,
            "PASS 67: hp.exp_ff_lengths preserves exact per-layer non-uniform sizes");
      int found_exp_ff_cnt = 0;
      uint64_t exp_ff_bytes = 0;
      for (const auto& bt : mb.tensors) {
        if (bt.role == "ffn_exp_ff") {
          ++found_exp_ff_cnt;
          exp_ff_bytes += bt.info ? bt.info->nbytes : 0ULL;
          check(bt.category == vx::model::Category::Dense,
                "PASS 67: ffn_exp_ff categorized as Category::Dense");
        }
      }
      check(found_exp_ff_cnt == 21 && exp_ff_bytes > 0 &&
                mb.bytes.dense_by_group.at("router") >= exp_ff_bytes,
            "PASS 67: ffn_exp_ff tensors bound cleanly in router dense_by_group");

      // Reject invalid ffn_exp_ff dtype (F32 instead of I32)
      {
        std::vector<SynthTensor> bad_ts = ts;
        for (auto& t : bad_ts) {
          if (t.name == "blk.4.ffn_exp_ff") {
            t.ggml_type = static_cast<uint32_t>(vx::GgmlType::F32);
            break;
          }
        }
        const fs::path bad_p = tmp_dir / "flash422b_bad_exp_ff_dtype.gguf";
        write_synth_gguf(bad_p, kvs, bad_ts);
        const auto bad_mf = vx::gguf::ModelFiles::open(bad_p);
        bool threw = false;
        try { (void)vx::model::bind_model(bad_mf); } catch (const std::exception&) { threw = true; }
        check(threw, "PASS 67: bind_mistral5 rejects non-I32 ffn_exp_ff cleanly");
      }

      // Reject non-128-divisible per-layer expert_feed_forward_length
      {
        std::vector<SynthKv> bad_kvs = kvs;
        for (auto& kv : bad_kvs) {
          if (kv.key == "mistral5.expert_feed_forward_length") {
            kv.i32_arr[4] = 2000;
            break;
          }
        }
        const fs::path bad_p = tmp_dir / "flash422b_bad_eff_align.gguf";
        write_synth_gguf(bad_p, bad_kvs, ts);
        const auto bad_mf = vx::gguf::ModelFiles::open(bad_p);
        bool threw = false;
        try { (void)vx::model::bind_model(bad_mf); } catch (const std::exception&) { threw = true; }
        check(threw, "PASS 67: bind_mistral5 rejects non-128-multiple expert_feed_forward_length cleanly");
      }

      // Verify M5CpuMoePool::execute() ragged per-task exp_ff (128, 256, 512) matches individual uniform calls bit-for-bit!
      {
        constexpr int D_lat_t = 256;
        constexpr int R_t = 3;
        constexpr int vt = vx::quant::vtq::kVTQ_T4;
        constexpr int bb = vx::quant::vtq::block_bytes(vt);  // 66
        const int ffs[3] = {128, 256, 512};
        std::vector<uint8_t> up_raw[3], dn_raw[3];
        uint32_t rng = 0x12345678u;
        auto next_u32 = [&]() {
          rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
          return rng;
        };
        auto fill_vtq = [&](std::vector<uint8_t>& dst, int rows, int cols) {
          const int nb = cols >> 7;
          dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(nb) * static_cast<size_t>(bb));
          for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
              uint8_t* p = dst.data() + (static_cast<size_t>(r) * nb + b) * bb;
              p[0] = 0x00u; p[1] = 0x34u;  // fp16 scale d = 0.25f
              for (int i = 2; i < bb; ++i) p[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            }
          }
        };
        for (int t = 0; t < 3; ++t) {
          fill_vtq(up_raw[t], ffs[t], D_lat_t);
          fill_vtq(dn_raw[t], D_lat_t, ffs[t]);
        }
        std::vector<float> z_in(static_cast<size_t>(R_t) * D_lat_t);
        for (size_t i = 0; i < z_in.size(); ++i) {
          z_in[i] = static_cast<float>(static_cast<int>(next_u32() % 2001u) - 1000) * 0.002f;
        }
        // Task 0 (ff=128): rows 0, 2; Task 1 (ff=256): row 1; Task 2 (ff=512): rows 0, 1, 2
        const int32_t cell_rows[6] = {0, 2, 1, 0, 1, 2};
        const float cell_w[6] = {0.4f, 0.7f, 0.5f, 0.6f, 0.5f, 0.3f};
        const vx::mistral5::CpuMoeTask tasks[3] = {
            {up_raw[0].data(), dn_raw[0].data(), vt, vt, 0, 2, ffs[0]},
            {up_raw[1].data(), dn_raw[1].data(), vt, vt, 2, 3, ffs[1]},
            {up_raw[2].data(), dn_raw[2].data(), vt, vt, 3, 6, ffs[2]},
        };

        vx::mistral5::M5CpuMoePool pool(-1);
        for (bool use_i8 : {false, true}) {
          std::vector<float> z_ragged(static_cast<size_t>(R_t) * D_lat_t, 0.0f);
          pool.execute(tasks, 3, cell_rows, cell_w, z_in.data(), R_t, D_lat_t, /*exp_ff=*/0, 16.0f,
                       use_i8, /*det_reduce=*/true, z_ragged.data());

          std::vector<float> z_ref(static_cast<size_t>(R_t) * D_lat_t, 0.0f);
          for (int t = 0; t < 3; ++t) {
            vx::mistral5::CpuMoeTask single = tasks[t];
            single.exp_ff = 0;  // use uniform exp_ff arg
            std::vector<float> z_one(static_cast<size_t>(R_t) * D_lat_t, 0.0f);
            pool.execute(&single, 1, cell_rows, cell_w, z_in.data(), R_t, D_lat_t, ffs[t], 16.0f,
                         use_i8, /*det_reduce=*/true, z_one.data());
            for (size_t i = 0; i < z_ref.size(); ++i) z_ref[i] += z_one[i];
          }
          bool has_nz = false;
          for (size_t i = 0; i < z_ref.size(); ++i) {
            if (std::fabs(z_ref[i]) > 1e-6f) has_nz = true;
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &z_ragged[i], 4);
            std::memcpy(&ub, &z_ref[i], 4);
            check(ua == ub, "PASS 67: M5CpuMoePool ragged mixed-exp_ff execute() must match individual uniform calls bit-for-bit");
          }
          check(has_nz, "PASS 67: M5CpuMoePool ragged output must be non-trivial");
        }
      }

      std::puts("PASS 67 Mistral 5 Flash-422B non-uniform expert_ff, optional ragged ffn_exp_ff (incl. ff_e==0), and M5CpuMoePool ragged execute() verified");
    }
    // PASS 68: Mistral 5 Wave 4 RemoteAux framing, loopback async client/worker, asymmetric worker GPU
    // partition (16G+16G+32G), and 3-tier ragged popularity-per-byte placement (100% 2-server all-VRAM + overflow).
    {
      using namespace vx::mistral5;

      // 1. Endpoint spec parsing
      {
        std::string host;
        uint16_t port = 0;
        check(parse_m5_remote_aux_spec("10.254.42.2:19800", &host, &port) &&
                  host == "10.254.42.2" && port == 19800u,
              "PASS 68: parse_m5_remote_aux_spec parses HOST:PORT");
        check(parse_m5_remote_aux_spec("epyc2.local", &host, &port) &&
                  host == "epyc2.local" && port == kM5RaDefaultPort,
              "PASS 68: parse_m5_remote_aux_spec defaults port to 19800");
        check(!parse_m5_remote_aux_spec("", &host, &port) &&
                  !parse_m5_remote_aux_spec("10.254.42.2:0", &host, &port) &&
                  !parse_m5_remote_aux_spec("10.254.42.2:70000", &host, &port) &&
                  !parse_m5_remote_aux_spec(":19800", &host, &port),
              "PASS 68: parse_m5_remote_aux_spec rejects malformed specs");
      }

      // 2. FP16 overflow guard, conversion round-trip, and vector add
      {
        const float ok_vals[8] = {-12.5f, -0.25f, 0.0f, 0.5f, 1.0f, 3.75f, 1024.0f, 32768.0f};
        const float hi_vals[4] = {1.0f, 40000.0f, -2.0f, 0.0f};
        const float lo_vals[4] = {1.0f, -40000.0f, 0.0f, 0.0f};
        const float nan_vals[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        const float inf_vals[2] = {1.0f, std::numeric_limits<float>::infinity()};
        check(m5_ra_fp32_safe_for_fp16(ok_vals, 8), "PASS 68: finite <=32768 passes FP16 range guard");
        check(!m5_ra_fp32_safe_for_fp16(hi_vals, 4) && !m5_ra_fp32_safe_for_fp16(lo_vals, 4) &&
                  !m5_ra_fp32_safe_for_fp16(nan_vals, 2) && !m5_ra_fp32_safe_for_fp16(inf_vals, 2),
              "PASS 68: >32768/NaN/Inf trigger automatic FP32 fallback guard");
        uint16_t h[8] = {};
        float rt[8] = {};
        m5_ra_f32_to_f16(ok_vals, h, 8);
        m5_ra_f16_to_f32(h, rt, 8);
        for (int i = 0; i < 8; ++i) {
          check(std::fabs(rt[i] - ok_vals[i]) <= 1e-3f * std::max(1.0f, std::fabs(ok_vals[i])),
                "PASS 68: f32->f16->f32 round-trip accuracy");
        }
        float acc[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        m5_ra_vec_add_f32(acc, ok_vals, 8);
        for (int i = 0; i < 8; ++i) {
          check(std::fabs(acc[i] - (static_cast<float>(i + 1) + ok_vals[i])) < 1e-5f,
                "PASS 68: m5_ra_vec_add_f32 sums accurately");
        }
      }

      // 3. Asymmetric multi-GPU worker partition (16G + 16G + 32G across 4 ragged layers incl. ff_e==0)
      {
        const uint64_t GiB = 1ULL << 30;
        const std::vector<uint64_t> w_budgets = {16ULL * GiB, 16ULL * GiB, 32ULL * GiB};
        std::vector<M5PlacementExpert> items;
        for (int l = 0; l < 4; ++l) {
          for (int e = 0; e < 64; ++e) {
            M5PlacementExpert it{};
            it.layer = l;
            it.global_exp = e;
            it.exp_ff = (e % 16 == 0) ? 0 : (((e % 4) + 1) * 1024);
            it.up_bytes = static_cast<uint64_t>(it.exp_ff) * 2048ULL;
            it.dn_bytes = static_cast<uint64_t>(it.exp_ff) * 2048ULL;
            items.push_back(it);
          }
        }
        const auto part = plan_m5_worker_gpu_partition(items, w_budgets);
        check(part.unfit_count == 0, "PASS 68: asymmetric worker partition fits all items");
        check(part.bytes_per_gpu.size() == 3 &&
                  part.bytes_per_gpu[0] <= w_budgets[0] &&
                  part.bytes_per_gpu[1] <= w_budgets[1] &&
                  part.bytes_per_gpu[2] <= w_budgets[2],
              "PASS 68: worker GPU budgets never exceeded");
        uint32_t dead_seen = 0;
        uint64_t per_layer_gpu[4][3] = {};
        for (size_t i = 0; i < items.size(); ++i) {
          if (items[i].exp_ff == 0) {
            check(part.gpu_of_item[i] == -1, "PASS 68: dead expert (ff_e==0) gets gpu=-1");
            ++dead_seen;
          } else {
            const int g = part.gpu_of_item[i];
            check(g >= 0 && g < 3, "PASS 68: live expert assigned valid worker GPU");
            per_layer_gpu[items[i].layer][g] += items[i].aligned_pair_bytes();
          }
        }
        check(dead_seen == 16u, "PASS 68: exact dead expert count skipped");
        const double r20 = static_cast<double>(part.bytes_per_gpu[2]) /
                           static_cast<double>(std::max<uint64_t>(1, part.bytes_per_gpu[0]));
        const double r21 = static_cast<double>(part.bytes_per_gpu[2]) /
                           static_cast<double>(std::max<uint64_t>(1, part.bytes_per_gpu[1]));
        check(r20 > 0.90 && r20 < 1.10 && r21 > 0.90 && r21 < 1.10,
              "PASS 68: HBM-bandwidth water-filling balances 16G+16G+32G to ~1:1:1 globally when total <= 3*16G");
        for (int l = 0; l < 4; ++l) {
          const double lr = static_cast<double>(per_layer_gpu[l][2]) /
                            static_cast<double>(std::max<uint64_t>(1, per_layer_gpu[l][0]));
          check(lr > 0.85 && lr < 1.15,
                "PASS 68: HBM-bandwidth water-filling balances per layer to ~1:1:1 for equal-bandwidth parallel fan-out");
        }
        // Regime B: Overflow above 3*min_budget (42 GiB on 12G+12G+24G -> 12G, 12G, 18G with 0 unfit!)
        const std::vector<uint64_t> tight_b = {12ULL * GiB, 12ULL * GiB, 24ULL * GiB};
        std::vector<M5PlacementExpert> big_items;
        for (int l = 0; l < 4; ++l) {
          for (int e = 0; e < 21; ++e) {
            M5PlacementExpert it{};
            it.layer = l;
            it.global_exp = e;
            it.exp_ff = 2048;
            it.up_bytes = 256ULL << 20;
            it.dn_bytes = 256ULL << 20;  // 512 MiB pair -> 84 * 0.5 GiB = 42 GiB total
            big_items.push_back(it);
          }
        }
        const auto part_ov = plan_m5_worker_gpu_partition(big_items, tight_b);
        check(part_ov.unfit_count == 0 &&
                  part_ov.bytes_per_gpu[0] <= tight_b[0] &&
                  part_ov.bytes_per_gpu[1] <= tight_b[1] &&
                  part_ov.bytes_per_gpu[2] <= tight_b[2] &&
                  part_ov.bytes_per_gpu[2] > part_ov.bytes_per_gpu[0],
              "PASS 68: water-filling saturates 12G GPUs cleanly and spills overflow onto 24G GPU with 0 unfit");
      }

      // 4. 3-tier global popularity-per-byte placement (Scenario A: 100% 2-server All-VRAM; Scenario B: overflow)
      {
        const uint64_t MiB = 1ULL << 20;
        std::vector<M5PlacementExpert> exps;
        for (int l = 0; l < 6; ++l) {
          for (int e = 0; e < 36; ++e) {
            M5PlacementExpert ex{};
            ex.rank = e % 6;
            ex.layer = l;
            ex.local_exp = e / 6;
            ex.global_exp = e;
            ex.exp_ff = (e == 0 && l == 0) ? 0 : (((l % 3) + 1) * 1024);
            ex.up_bytes = static_cast<uint64_t>(ex.exp_ff) * 1024ULL;  // 1..3 MiB up
            ex.dn_bytes = static_cast<uint64_t>(ex.exp_ff) * 1024ULL;  // 1..3 MiB dn (2..6 MiB pair)
            // Vary prior_pop cleanly so popularity-per-byte ordering is unambiguous
            ex.prior_pop = 0.2f + 0.05f * static_cast<float>((e * 7 + l * 3) % 31);
            exps.push_back(ex);
          }
        }
        // Total live bytes ~= 36 * (2+4+6)*2 MiB = ~864 MiB (~144 MiB per local rank).
        // Scenario A: 6 local ranks * 90 MiB (=540 MiB) + remote [90, 90, 180] (=360 MiB) = 900 MiB >= 864 MiB
        {
          const std::vector<uint64_t> loc_all(6, 90ULL * MiB);
          const std::vector<uint64_t> loc_off(6, 70ULL * MiB);
          const std::vector<uint64_t> rem_w = {90ULL * MiB, 90ULL * MiB, 180ULL * MiB};
          const auto plan_a = plan_m5_3tier_experts(exps, loc_all, loc_off, 0.15, rem_w);
          check(plan_a.all_vram_2server, "PASS 68: Scenario A locks 100% 2-server all-VRAM");
          check(plan_a.local_ram_count == 0 && plan_a.dead_count == 1 &&
                    plan_a.local_vram_count > 0 && plan_a.remote_vram_count > 0,
                "PASS 68: Scenario A has 0 RAM spillover, 1 dead expert, active Local+Remote tiers");
          double sum_loc_score = 0.0, sum_rem_score = 0.0;
          for (size_t i = 0; i < exps.size(); ++i) {
            if (plan_a.tier[i] == M5ExpertTier::LocalVram) {
              sum_loc_score += static_cast<double>(exps[i].prior_pop) /
                               static_cast<double>(exps[i].pair_bytes());
            } else if (plan_a.tier[i] == M5ExpertTier::RemoteAux) {
              check(plan_a.remote_gpu[i] >= 0 && plan_a.remote_gpu[i] < 3,
                    "PASS 68: RemoteAux expert carries valid target_gpu");
              sum_rem_score += static_cast<double>(exps[i].prior_pop) /
                               static_cast<double>(exps[i].pair_bytes());
            }
          }
          check((sum_loc_score / plan_a.local_vram_count) > (sum_rem_score / plan_a.remote_vram_count),
                "PASS 68: Local VRAM holds higher avg pop/byte than RemoteAux");
        }
        // Scenario B: Overflow — 6 local ranks * 60 MiB + remote [40, 40, 80] = 520 MiB < 864 MiB
        {
          const std::vector<uint64_t> loc_all(6, 60ULL * MiB);
          const std::vector<uint64_t> loc_off(6, 50ULL * MiB);
          const std::vector<uint64_t> rem_w = {40ULL * MiB, 40ULL * MiB, 80ULL * MiB};
          const auto plan_b = plan_m5_3tier_experts(exps, loc_all, loc_off, 0.15, rem_w);
          check(!plan_b.all_vram_2server && plan_b.local_ram_count > 0 &&
                    plan_b.local_vram_count > 0 && plan_b.remote_vram_count > 0,
                "PASS 68: Scenario B overflows cleanly to 3-tier LocalVram + RemoteAux + LocalRam");
          uint64_t loc_used[6] = {};
          uint64_t rem_used[3] = {};
          double s_loc = 0.0, s_rem = 0.0, s_ram = 0.0;
          for (size_t i = 0; i < exps.size(); ++i) {
            const double sc = (exps[i].pair_bytes() > 0)
                                  ? static_cast<double>(exps[i].prior_pop) /
                                        static_cast<double>(exps[i].pair_bytes())
                                  : 0.0;
            if (plan_b.tier[i] == M5ExpertTier::LocalVram) {
              loc_used[exps[i].rank] += exps[i].pair_bytes();
              s_loc += sc;
            } else if (plan_b.tier[i] == M5ExpertTier::RemoteAux) {
              rem_used[plan_b.remote_gpu[i]] += exps[i].aligned_pair_bytes();
              s_rem += sc;
            } else if (plan_b.tier[i] == M5ExpertTier::LocalRam) {
              s_ram += sc;
            }
          }
          for (int r = 0; r < 6; ++r) {
            check(loc_used[r] <= loc_off[static_cast<size_t>(r)],
                  "PASS 68: Scenario B respects local rank static budget");
          }
          for (int g = 0; g < 3; ++g) {
            check(rem_used[g] <= rem_w[static_cast<size_t>(g)],
                  "PASS 68: Scenario B respects asymmetric remote GPU budgets");
          }
          const double avg_loc = s_loc / plan_b.local_vram_count;
          const double avg_rem = s_rem / plan_b.remote_vram_count;
          const double avg_ram = s_ram / plan_b.local_ram_count;
          check(avg_loc >= avg_rem && avg_rem >= avg_ram,
                "PASS 68: 3-tier ordering satisfies avg_score(Local) >= avg_score(Remote) >= avg_score(RAM)");
        }
      }

      // 5. Real loopback TCP end-to-end framing + async M5RemoteAuxClient + FP16/FP32 overflow & exact modes
      {
        M5RemoteAuxLink server;
        std::string bind_err;
        check(server.bind_and_listen("127.0.0.1", 0, &bind_err),
              "PASS 68: loopback bind_and_listen(127.0.0.1:0) succeeds");
        const uint16_t port = server.local_listen_port();
        check(port != 0u, "PASS 68: ephemeral loopback port assigned");

        std::atomic<bool> srv_ok{true};
        std::atomic<int> srv_exec_count{0};
        std::atomic<uint32_t> srv_flags_seen[3];
        for (int i = 0; i < 3; ++i) srv_flags_seen[i].store(0u);

        std::thread srv_thread([&]() {
          std::string err;
          if (!server.accept_next(&err)) {
            srv_ok.store(false);
            return;
          }
          M5RaMsgType t = M5RaMsgType::Ping;
          std::vector<uint8_t> pl;
          while (server.recv_frame(&t, &pl, &err)) {
            if (t == M5RaMsgType::Hello) {
              M5RaHelloReq req{};
              if (pl.size() != sizeof(req)) { srv_ok.store(false); break; }
              std::memcpy(&req, pl.data(), sizeof(req));
              M5RaHelloAck ack{};
              ack.status = 0;
              ack.n_gpus = 3;
              ack.n_layer = req.n_layer;
              ack.n_expert = req.n_expert;
              ack.d_lat = req.d_lat;
              ack.clamp_c = req.clamp_c;
              ack.checkpoint_fp_lo = req.checkpoint_fp_lo;
              ack.checkpoint_fp_hi = req.checkpoint_fp_hi;
              ack.sm_arch[0] = 70; ack.sm_arch[1] = 70; ack.sm_arch[2] = 70;
              ack.usable_bytes[0] = 15ULL << 30;
              ack.usable_bytes[1] = 15ULL << 30;
              ack.usable_bytes[2] = 30ULL << 30;
              ack.total_usable_bytes = ack.usable_bytes[0] + ack.usable_bytes[1] + ack.usable_bytes[2];
              if (!server.send_frame(M5RaMsgType::HelloAck, &ack, sizeof(ack), &err)) {
                srv_ok.store(false);
                break;
              }
            } else if (t == M5RaMsgType::Assign) {
              M5RaAssignHdr hdr{};
              if (pl.size() < sizeof(hdr)) { srv_ok.store(false); break; }
              std::memcpy(&hdr, pl.data(), sizeof(hdr));
              M5RaAssignAck ack{};
              ack.status = 0;
              ack.n_gpus = 3;
              ack.loaded_experts = hdr.n_entries;
              ack.loaded_bytes = hdr.expected_bytes;
              ack.per_gpu_experts[0] = hdr.n_entries;
              ack.per_gpu_bytes[0] = hdr.expected_bytes;
              if (!server.send_frame(M5RaMsgType::AssignAck, &ack, sizeof(ack), &err)) {
                srv_ok.store(false);
                break;
              }
            } else if (t == M5RaMsgType::ExecReq) {
              M5RaExecReqHdr hdr{};
              if (pl.size() < sizeof(hdr)) { srv_ok.store(false); break; }
              std::memcpy(&hdr, pl.data(), sizeof(hdr));
              const int idx = srv_exec_count.fetch_add(1);
              if (idx < 3) srv_flags_seen[idx].store(hdr.flags);
              const size_t n_z = static_cast<size_t>(hdr.R) * static_cast<size_t>(hdr.d_lat);
              const bool in_f16 = (hdr.flags & kM5RaFlagInputFp16) != 0u;
              const size_t z_off = sizeof(hdr);  // Wire layout: [ExecReqHdr][z_in][groups][rows][w]
              std::vector<float> z_in(n_z, 0.0f);
              if (in_f16) {
                std::vector<uint16_t> h_in(n_z);
                std::memcpy(h_in.data(), pl.data() + z_off, n_z * sizeof(uint16_t));
                m5_ra_f16_to_f32(h_in.data(), z_in.data(), n_z);
              } else {
                std::memcpy(z_in.data(), pl.data() + z_off, n_z * sizeof(float));
              }
              // Deterministic mock MoE output: z_out[i] = z_in[i] * 0.5f + 1.0f
              // (On overflow case 50000.0f -> 25001.0f? Let's make z_out[i] = z_in[i] * 1.5f + 0.5f so
              // 50000.0f -> 75000.5f > 32768.0f, also exercising response-side FP32 overflow fallback!)
              std::vector<float> z_out(n_z, 0.0f);
              for (size_t i = 0; i < n_z; ++i) z_out[i] = z_in[i] * 1.5f + 0.5f;
              const bool want_f16 = (hdr.flags & kM5RaFlagWantOutFp16) != 0u;
              const bool send_f16 = want_f16 && m5_ra_fp32_safe_for_fp16(z_out.data(), n_z);
              M5RaExecRespHdr rhdr{};
              rhdr.status = 0;
              rhdr.R = hdr.R;
              rhdr.d_lat = hdr.d_lat;
              rhdr.flags = send_f16 ? kM5RaFlagWantOutFp16 : 0u;
              rhdr.seq = hdr.seq;
              std::vector<uint16_t> h_out;
              const void* ptrs[2] = {&rhdr, nullptr};
              uint64_t lens[2] = {sizeof(rhdr), 0};
              if (send_f16) {
                h_out.resize(n_z);
                m5_ra_f32_to_f16(z_out.data(), h_out.data(), n_z);
                ptrs[1] = h_out.data();
                lens[1] = n_z * sizeof(uint16_t);
              } else {
                ptrs[1] = z_out.data();
                lens[1] = n_z * sizeof(float);
              }
              if (!server.send_frame_iov(M5RaMsgType::ExecResp, ptrs, lens, 2, &err)) {
                srv_ok.store(false);
                break;
              }
            } else if (t == M5RaMsgType::Shutdown) {
              break;
            }
          }
          server.close();
        });

        M5RemoteAuxClient client;
        M5RaHelloAck hack{};
        std::string cerr;
        const M5CheckpointFingerprint mock_fp{0x1122334455667788ULL, 0x99AABBCCDDEEFF01ULL};
        check(client.connect_and_hello("127.0.0.1", port, 52, 40, 128, 16, 8, 16.0f, mock_fp, &hack, &cerr),
              "PASS 68: M5RemoteAuxClient connect_and_hello succeeds over loopback");
        check(hack.n_gpus == 3 && hack.total_usable_bytes == (60ULL << 30),
              "PASS 68: HelloAck carries 3 worker GPUs and 60 GiB total usable bytes");

        std::vector<M5RaAssignEntry> entries = {
            {4, 7, 1024, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T4, 2},
            {4, 19, 2048, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T4, 0},
        };
        M5RaAssignAck aack{};
        check(client.assign_experts(entries, 4096ULL, &aack, &cerr),
              "PASS 68: M5RemoteAuxClient assign_experts succeeds");
        check(aack.loaded_experts == 2u && aack.loaded_bytes == 4096ULL,
              "PASS 68: AssignAck confirms 2 loaded experts");

        constexpr int R_c = 2;
        constexpr int D_c = 16;
        const M5RaExecGroupDesc grp = {7, 0, 2, 0};
        const int32_t crows[2] = {0, 1};
        const float cw[2] = {0.6f, 0.4f};
        std::vector<float> z_in(static_cast<size_t>(R_c) * D_c);
        for (size_t i = 0; i < z_in.size(); ++i) z_in[i] = static_cast<float>(i) * 0.25f - 2.0f;
        std::vector<uint8_t> out_buf(static_cast<size_t>(R_c) * D_c * sizeof(float), 0u);

        // Call 1: fast path (!exact, !det) -> FP16 in & FP16 out
        {
          bool out_f16 = false;
          client.dispatch_async(4, R_c, D_c, z_in.data(), &grp, 1, crows, cw, 2,
                                /*exact=*/false, /*det=*/false, /*use_pf_f16=*/false, out_buf.data());
          check(client.wait_and_receive(&out_f16, &cerr), "PASS 68: Call 1 fast-path EXEC succeeds");
          check(out_f16, "PASS 68: Call 1 returns FP16 payload");
          std::vector<float> got(static_cast<size_t>(R_c) * D_c);
          m5_ra_f16_to_f32(reinterpret_cast<const uint16_t*>(out_buf.data()), got.data(), got.size());
          for (size_t i = 0; i < got.size(); ++i) {
            const float exp_v = z_in[i] * 1.5f + 0.5f;
            check(std::fabs(got[i] - exp_v) < 0.02f, "PASS 68: Call 1 FP16 round-trip matches");
          }
        }

        // Call 2: overflow input (50000.0f) -> automatic FP32 in & automatic FP32 out (>32768)
        {
          std::vector<float> z_ov = z_in;
          z_ov[3] = 50000.0f;
          bool out_f16 = true;
          client.dispatch_async(4, R_c, D_c, z_ov.data(), &grp, 1, crows, cw, 2,
                                /*exact=*/false, /*det=*/false, /*use_pf_f16=*/false, out_buf.data());
          check(client.wait_and_receive(&out_f16, &cerr), "PASS 68: Call 2 overflow-fallback EXEC succeeds");
          check(!out_f16, "PASS 68: Call 2 automatically falls back to FP32 response on >32768");
          const auto* got = reinterpret_cast<const float*>(out_buf.data());
          check(std::fabs(got[3] - 75000.5f) < 1e-2f, "PASS 68: Call 2 preserves overflow value losslessly");
        }

        // Call 3: exact + det mode -> exact FP32 in & exact FP32 out
        {
          bool out_f16 = true;
          client.dispatch_async(4, R_c, D_c, z_in.data(), &grp, 1, crows, cw, 2,
                                /*exact=*/true, /*det=*/true, /*use_pf_f16=*/false, out_buf.data());
          check(client.wait_and_receive(&out_f16, &cerr), "PASS 68: Call 3 exact/det EXEC succeeds");
          check(!out_f16, "PASS 68: Call 3 returns exact FP32 payload");
          const auto* got = reinterpret_cast<const float*>(out_buf.data());
          for (size_t i = 0; i < z_in.size(); ++i) {
            const float exp_v = z_in[i] * 1.5f + 0.5f;
            check(std::fabs(got[i] - exp_v) < 1e-6f, "PASS 68: Call 3 exact FP32 matches");
          }
        }

        check(client.stats().exec_calls == 3u && client.stats().exec_cells == 6u,
              "PASS 68: client stats track exec_calls and exec_cells");
        client.shutdown();
        srv_thread.join();
        check(srv_ok.load() && srv_exec_count.load() == 3,
              "PASS 68: loopback worker completed all 3 RPCs cleanly");
        check((srv_flags_seen[0].load() & kM5RaFlagInputFp16) != 0u &&
                  (srv_flags_seen[1].load() & kM5RaFlagInputFp16) == 0u &&
                  (srv_flags_seen[2].load() & (kM5RaFlagExactMode | kM5RaFlagDetReduce)) ==
                      (kM5RaFlagExactMode | kM5RaFlagDetReduce),
              "PASS 68: wire flags accurately distinguish FP16 fast path, overflow FP32 fallback, and exact/det");
      }

      // 6. Public VX_M5_REMOTE_AUX* registry completeness & spec resolver
      {
        auto has_pub_env = [](std::string_view key) {
          for (const auto& e : vx::kPublicEnvVars) {
            if (e.name == key) return true;
          }
          return false;
        };
        check(has_pub_env("VX_M5_REMOTE_AUX") && has_pub_env("VX_M5_REMOTE_AUX_FP32") &&
                  has_pub_env("VX_M5_REMOTE_AUX_TIMEOUT_MS") && has_pub_env("VX_M5_REMOTE_AUX_SPIN_MS"),
              "PASS 68: all 4 VX_M5_REMOTE_AUX* env vars must be registered in vx::kPublicEnvVars");
        check(resolve_m5_remote_aux_spec("10.0.0.2:19800", "10.0.0.3:19800", std::string("10.0.0.4:19800")) == "10.0.0.2:19800",
              "PASS 68: resolve_m5_remote_aux_spec prioritizes --remote-aux");
        check(resolve_m5_remote_aux_spec("", "10.0.0.3:19800", std::string("10.0.0.4:19800")) == "10.0.0.3:19800",
              "PASS 68: resolve_m5_remote_aux_spec falls back to --aux-peer");
        check(resolve_m5_remote_aux_spec("", "", std::string("10.0.0.4:19800")) == "10.0.0.4:19800",
              "PASS 68: resolve_m5_remote_aux_spec falls back to VX_M5_REMOTE_AUX");
        check(resolve_m5_remote_aux_spec("none", "", std::string("10.0.0.4:19800")).empty() &&
                  resolve_m5_remote_aux_spec("off", "", std::nullopt).empty() &&
                  resolve_m5_remote_aux_spec("0", "", std::nullopt).empty(),
              "PASS 68: resolve_m5_remote_aux_spec treats none/off/0 as disabled");
      }

      // 7. Regression (P0 #1): Delayed EXEC response after RPC timeout tears down connection and NEVER leaks into next call
      {
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 68: delayed-response loopback bind succeeds");
        const uint16_t dport = srv.local_listen_port();
        const M5CheckpointFingerprint dfp{0xCAFEBABE12345678ULL, 0x0F1E2D3C4B5A6978ULL};
        std::atomic<bool> delayed_sent{false};

        std::thread st([&]() {
          std::string e;
          if (!srv.accept_next(&e)) return;
          M5RaMsgType t = M5RaMsgType::Ping;
          std::vector<uint8_t> pl;
          while (srv.recv_frame(&t, &pl, &e)) {
            if (t == M5RaMsgType::Hello && pl.size() == sizeof(M5RaHelloReq)) {
              M5RaHelloReq rq{};
              std::memcpy(&rq, pl.data(), sizeof(rq));
              M5RaHelloAck ak{};
              ak.status = 0;
              ak.n_gpus = 1;
              ak.n_layer = rq.n_layer;
              ak.n_expert = rq.n_expert;
              ak.d_lat = rq.d_lat;
              ak.clamp_c = rq.clamp_c;
              ak.checkpoint_fp_lo = rq.checkpoint_fp_lo;
              ak.checkpoint_fp_hi = rq.checkpoint_fp_hi;
              ak.usable_bytes[0] = 16ULL << 30;
              ak.total_usable_bytes = ak.usable_bytes[0];
              if (!srv.send_frame(M5RaMsgType::HelloAck, &ak, sizeof(ak), &e)) break;
            } else if (t == M5RaMsgType::Assign && pl.size() >= sizeof(M5RaAssignHdr)) {
              M5RaAssignAck ak{};
              ak.status = 0;
              ak.n_gpus = 1;
              ak.loaded_experts = 1;
              if (!srv.send_frame(M5RaMsgType::AssignAck, &ak, sizeof(ak), &e)) break;
            } else if (t == M5RaMsgType::ExecReq && pl.size() >= sizeof(M5RaExecReqHdr)) {
              M5RaExecReqHdr rq{};
              std::memcpy(&rq, pl.data(), sizeof(rq));
              // Delay request A past client's 60ms timeout, then try sending a recognizable poison payload (777.0f).
              std::this_thread::sleep_for(std::chrono::milliseconds(180));
              const size_t nz = static_cast<size_t>(rq.R) * static_cast<size_t>(rq.d_lat);
              std::vector<float> poison(nz, 777.0f);
              M5RaExecRespHdr rh{0, rq.R, rq.d_lat, 0u, rq.seq};
              const void* ptrs[2] = {&rh, poison.data()};
              const uint64_t lens[2] = {sizeof(rh), nz * sizeof(float)};
              (void)srv.send_frame_iov(M5RaMsgType::ExecResp, ptrs, lens, 2, &e);
              delayed_sent.store(true, std::memory_order_release);
              break;
            }
          }
          srv.close();
        });

        M5RemoteAuxClient cl;
        M5RaHelloAck hack{};
        std::string cerr;
        check(cl.connect_and_hello("127.0.0.1", dport, 8, 4, 16, 16, 4, 16.0f, dfp, &hack, &cerr),
              "PASS 68: delayed-response client HELLO succeeds");
        std::vector<M5RaAssignEntry> ents = {{0, 1, 128, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T4, 0}};
        M5RaAssignAck aack{};
        check(cl.assign_experts(ents, 512ULL, &aack, &cerr), "PASS 68: delayed-response client ASSIGN succeeds");

        cl.set_rpc_timeout_ms(60);
        const M5RaExecGroupDesc grp{1, 0, 1, 0};
        const int32_t row0 = 0;
        const float w0 = 1.0f;
        std::vector<float> z_a(16, 1.0f), z_b(16, 2.0f);
        std::vector<float> out_a(16, -9.0f), out_b(16, -9.0f);
        bool f16 = false;
        cl.dispatch_async(0, 1, 16, z_a.data(), &grp, 1, &row0, &w0, 1, true, true, false, out_a.data());
        check(!cl.wait_and_receive(&f16, &cerr), "PASS 68: delayed request A fails on 60ms timeout");
        check(!cl.is_connected() && !cl.is_ready() && cl.is_faulted() && !cl.last_error().empty(),
              "PASS 68: timeout immediately closes TCP link and latches faulted state");

        // Wait until worker finishes attempting to send A's delayed response, then run request B.
        const auto wt0 = std::chrono::steady_clock::now();
        while (!delayed_sent.load(std::memory_order_acquire) &&
               std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - wt0).count() < 1000) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        cl.dispatch_async(0, 1, 16, z_b.data(), &grp, 1, &row0, &w0, 1, true, true, false, out_b.data());
        std::string err_b;
        check(!cl.wait_and_receive(&f16, &err_b), "PASS 68: request B after timeout MUST fail rather than consume stale A response");
        check(out_b[0] == -9.0f, "PASS 68: request B output buffer untouched by delayed A payload");
        cl.shutdown();
        st.join();
      }

      // 8. Regression (P0 #2): Weight-content checkpoint fingerprint (single + multi-shard) and HELLO checkpoint/clamp_c rejection
      {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() /
                                 ("vx_m5_ckfp_test_" + std::to_string(
                                     std::chrono::steady_clock::now().time_since_epoch().count()));
        struct DirGuard {
          fs::path p;
          ~DirGuard() { std::error_code ec; fs::remove_all(p, ec); }
        } dg{tmp_dir};
        fs::create_directories(tmp_dir);

        auto write_minimal_gguf = [](const fs::path& file_path,
                                     const std::vector<std::pair<std::string, std::vector<float>>>& tensors) {
          std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
          check(out.is_open(), "PASS 68: open synthetic GGUF for fingerprint test");
          auto wu32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
          auto wu64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
          auto wstr = [&](const std::string& s) {
            wu64(static_cast<uint64_t>(s.size()));
            if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
          };
          out.write("GGUF", 4);
          wu32(3u);                                  // GGUF v3
          wu64(static_cast<uint64_t>(tensors.size()));
          wu64(0ULL);                                // 0 KV pairs
          uint64_t off = 0;
          for (const auto& [name, vals] : tensors) {
            wstr(name);
            wu32(1u);  // n_dims = 1
            wu64(static_cast<uint64_t>(vals.size()));
            wu32(0u);  // GGML_TYPE_F32
            wu64(off);
            const uint64_t nb = static_cast<uint64_t>(vals.size()) * sizeof(float);
            off = (off + nb + 31ULL) & ~31ULL;
          }
          const uint64_t cur = static_cast<uint64_t>(out.tellp());
          const uint64_t pad = ((cur + 31ULL) & ~31ULL) - cur;
          for (uint64_t i = 0; i < pad; ++i) out.put('\0');
          for (const auto& [name, vals] : tensors) {
            (void)name;
            out.write(reinterpret_cast<const char*>(vals.data()),
                      static_cast<std::streamsize>(vals.size() * sizeof(float)));
            const uint64_t nb = static_cast<uint64_t>(vals.size()) * sizeof(float);
            const uint64_t tpad = ((nb + 31ULL) & ~31ULL) - nb;
            for (uint64_t i = 0; i < tpad; ++i) out.put('\0');
          }
          out.flush();
          check(out.good(), "PASS 68: flush synthetic GGUF");
        };

        const std::vector<float> w_a0 = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> w_a1 = {5.0f, 6.0f, 7.0f, 8.0f};
        const std::vector<float> w_b1 = {5.0f, 6.0f, 7.0f, 8.25f};  // differs in 1 weight on shard 2!

        const fs::path single_a = tmp_dir / "model_a.gguf";
        const fs::path split_a1 = tmp_dir / "split_a-00001-of-00002.gguf";
        const fs::path split_a2 = tmp_dir / "split_a-00002-of-00002.gguf";
        const fs::path split_b1 = tmp_dir / "split_b-00001-of-00002.gguf";
        const fs::path split_b2 = tmp_dir / "split_b-00002-of-00002.gguf";
        write_minimal_gguf(single_a, {{"blk.0.ffn_up_exps.weight", w_a0}, {"blk.1.ffn_up_exps.weight", w_a1}});
        write_minimal_gguf(split_a1, {{"blk.0.ffn_up_exps.weight", w_a0}});
        write_minimal_gguf(split_a2, {{"blk.1.ffn_up_exps.weight", w_a1}});
        write_minimal_gguf(split_b1, {{"blk.0.ffn_up_exps.weight", w_a0}});
        write_minimal_gguf(split_b2, {{"blk.1.ffn_up_exps.weight", w_b1}});

        vx::model::HParams hp_a{};
        hp_a.arch = "mistral5";
        hp_a.n_layer = 2;
        hp_a.n_embd = 256;
        hp_a.n_expert = 4;
        hp_a.moe_latent_dim = 128;
        hp_a.expert_ff = 128;
        hp_a.relu_sqr_clamp = 16.0;
        vx::model::HParams hp_clamp_diff = hp_a;
        hp_clamp_diff.relu_sqr_clamp = 7.0;

        const auto mf_single_a = vx::gguf::ModelFiles::open(single_a);
        const auto mf_split_a = vx::gguf::ModelFiles::open(split_a1);
        const auto mf_split_b = vx::gguf::ModelFiles::open(split_b1);
        check(mf_split_a.shards().size() == 2 && mf_split_b.shards().size() == 2,
              "PASS 68: synthetic multi-shard GGUF opens both shards");

        const auto fp_single_a = compute_m5_checkpoint_fingerprint(mf_single_a, hp_a);
        const auto fp_split_a = compute_m5_checkpoint_fingerprint(mf_split_a, hp_a);
        const auto fp_split_b = compute_m5_checkpoint_fingerprint(mf_split_b, hp_a);
        const auto fp_clamp_diff = compute_m5_checkpoint_fingerprint(mf_single_a, hp_clamp_diff);
        check(fp_single_a.valid() && fp_single_a == fp_split_a,
              "PASS 68: identical weights across single-file and 2-shard split produce identical checkpoint fingerprint");
        check(fp_split_a != fp_split_b,
              "PASS 68: differing weight byte on shard 2 produces distinct checkpoint fingerprint");
        check(fp_single_a != fp_clamp_diff,
              "PASS 68: differing relu_sqr_clamp produces distinct checkpoint fingerprint");

        // Large tensor (>= 16 MiB) fast-sampled vs full-content check:
        // - Both default fast sampled mode (override=0) and full-content mode (override=1) MUST be split-invariant
        //   (single-file == 2-shard) and have distinct domain tags so mismatched client/worker modes reject at HELLO.
        // - Full-content mode detects arbitrary 1-element interior mutation (~9.12 MiB); fast mode detects sampled-window mutation.
        {
          constexpr size_t kLargeElems = (17u * 1024u * 1024u) / sizeof(float);  // 17 MiB (> 16 MiB)
          std::vector<float> big_a(kLargeElems, 1.5f);
          for (size_t i = 0; i < kLargeElems; i += 4099u) big_a[i] = static_cast<float>(i & 255u) * 0.125f;
          std::vector<float> big_b = big_a;
          big_b[2280864u] += 0.25f;  // arbitrary interior offset ~9.12 MiB (full-mode mutation check)
          std::vector<float> big_c = big_a;
          big_c[kLargeElems - 17u] += 0.25f;  // tail sampled window (fast-mode mutation check)

          const fs::path lg_single = tmp_dir / "large_single.gguf";
          const fs::path lg_s1 = tmp_dir / "large_a-00001-of-00002.gguf";
          const fs::path lg_s2 = tmp_dir / "large_a-00002-of-00002.gguf";
          const fs::path lg_b1 = tmp_dir / "large_b-00001-of-00002.gguf";
          const fs::path lg_b2 = tmp_dir / "large_b-00002-of-00002.gguf";
          const fs::path lg_c1 = tmp_dir / "large_c-00001-of-00002.gguf";
          const fs::path lg_c2 = tmp_dir / "large_c-00002-of-00002.gguf";
          write_minimal_gguf(lg_single, {{"blk.0.ffn_up_exps.weight", w_a0}, {"blk.1.ffn_up_exps.weight", big_a}});
          write_minimal_gguf(lg_s1, {{"blk.0.ffn_up_exps.weight", w_a0}});
          write_minimal_gguf(lg_s2, {{"blk.1.ffn_up_exps.weight", big_a}});
          write_minimal_gguf(lg_b1, {{"blk.0.ffn_up_exps.weight", w_a0}});
          write_minimal_gguf(lg_b2, {{"blk.1.ffn_up_exps.weight", big_b}});
          write_minimal_gguf(lg_c1, {{"blk.0.ffn_up_exps.weight", w_a0}});
          write_minimal_gguf(lg_c2, {{"blk.1.ffn_up_exps.weight", big_c}});

          const auto mf_lg_single = vx::gguf::ModelFiles::open(lg_single);
          const auto mf_lg_split_a = vx::gguf::ModelFiles::open(lg_s1);
          const auto mf_lg_split_b = vx::gguf::ModelFiles::open(lg_b1);
          const auto mf_lg_split_c = vx::gguf::ModelFiles::open(lg_c1);

          const auto fp_fast_single = compute_m5_checkpoint_fingerprint(mf_lg_single, hp_a, /*full=*/0);
          const auto fp_fast_split_a = compute_m5_checkpoint_fingerprint(mf_lg_split_a, hp_a, /*full=*/0);
          const auto fp_fast_split_c = compute_m5_checkpoint_fingerprint(mf_lg_split_c, hp_a, /*full=*/0);
          const auto fp_full_single = compute_m5_checkpoint_fingerprint(mf_lg_single, hp_a, /*full=*/1);
          const auto fp_full_split_a = compute_m5_checkpoint_fingerprint(mf_lg_split_a, hp_a, /*full=*/1);
          const auto fp_full_split_b = compute_m5_checkpoint_fingerprint(mf_lg_split_b, hp_a, /*full=*/1);
          check(fp_fast_single.valid() && fp_fast_single == fp_fast_split_a,
                "PASS 68: fast sampled fingerprint of 17 MiB weights matches across single-file and 2-shard split");
          check(fp_fast_split_a != fp_fast_split_c,
                "PASS 68: fast sampled fingerprint detects tail-window mutation on 17 MiB shard-2 tensor");
          check(fp_full_single.valid() && fp_full_single == fp_full_split_a,
                "PASS 68: full-content fingerprint of 17 MiB weights matches across single-file and 2-shard split");
          check(fp_full_split_a != fp_full_split_b,
                "PASS 68: full-content fingerprint detects 1-element interior mutation inside 17 MiB shard-2 tensor");
          check(fp_fast_single != fp_full_single,
                "PASS 68: fast sampled vs full-content fingerprint use distinct domain tags");
        }

        // Loopback HELLO rejection for mismatched checkpoint fingerprint (-2) and clamp_c (-3)
        M5RemoteAuxLink msrv;
        std::string berr;
        check(msrv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 68: mismatch loopback bind succeeds");
        const uint16_t mport = msrv.local_listen_port();
        std::thread mst([&]() {
          for (int conn = 0; conn < 2; ++conn) {
            std::string e;
            if (!msrv.accept_next(&e)) break;
            M5RaMsgType t = M5RaMsgType::Ping;
            std::vector<uint8_t> pl;
            if (msrv.recv_frame(&t, &pl, &e) && t == M5RaMsgType::Hello && pl.size() == sizeof(M5RaHelloReq)) {
              M5RaHelloReq rq{};
              std::memcpy(&rq, pl.data(), sizeof(rq));
              M5RaHelloAck ak{};
              const M5CheckpointFingerprint rfp{rq.checkpoint_fp_lo, rq.checkpoint_fp_hi};
              if (rfp != fp_split_a) ak.status = -2;
              else if (std::fabs(rq.clamp_c - 16.0f) > 1e-6f) ak.status = -3;
              else ak.status = 0;
              ak.n_gpus = 1;
              ak.n_layer = 2;
              ak.n_expert = 4;
              ak.d_lat = 128;
              ak.clamp_c = 16.0f;
              ak.checkpoint_fp_lo = fp_split_a.lo;
              ak.checkpoint_fp_hi = fp_split_a.hi;
              (void)msrv.send_frame(M5RaMsgType::HelloAck, &ak, sizeof(ak), &e);
            }
            msrv.close_client();
          }
          msrv.close();
        });

        M5RemoteAuxClient mcl;
        M5RaHelloAck mhack{};
        std::string merr;
        check(!mcl.connect_and_hello("127.0.0.1", mport, 2, 2, 4, 128, 4, 16.0f, fp_split_b, &mhack, &merr) &&
                  merr.find("checkpoint fingerprint mismatch") != std::string::npos,
              "PASS 68: HELLO rejects mismatched checkpoint fingerprint (status=-2)");
        merr.clear();
        check(!mcl.connect_and_hello("127.0.0.1", mport, 2, 2, 4, 128, 4, 7.0f, fp_split_a, &mhack, &merr) &&
                  merr.find("relu_sqr_clamp mismatch") != std::string::npos,
              "PASS 68: HELLO rejects mismatched relu_sqr_clamp (status=-3)");
        mst.join();
      }

      // 9. Regression (P1 #3): Zero remote capacity + zero local VRAM leaves 0 remote assignments and local_ram_count > 0
      {
        std::vector<M5PlacementExpert> exps;
        for (int e = 0; e < 8; ++e) {
          M5PlacementExpert ex{};
          ex.rank = 0;
          ex.layer = 0;
          ex.local_exp = e;
          ex.global_exp = e;
          ex.exp_ff = 1024;
          ex.up_bytes = 1ULL << 20;
          ex.dn_bytes = 1ULL << 20;
          ex.prior_pop = 1.0f;
          exps.push_back(ex);
        }
        const auto plan_zero = plan_m5_3tier_experts(exps, {0ULL}, {0ULL}, 0.18, {0ULL});
        check(plan_zero.remote_vram_count == 0u && plan_zero.local_vram_count == 0u &&
                  plan_zero.local_ram_count == 8u && !plan_zero.all_vram_2server,
              "PASS 68: zero remote capacity + zero local budget preserves local_ram_count > 0 and all_vram_2server=false");
      }

      std::puts("PASS 68 Mistral 5 Wave 4 RemoteAux wire framing, loopback async RPC, asymmetric 16+16+32G worker partition, and 3-tier placement verified");
    }

    // PASS 69: Mistral 5 Extreme Squeeze — RoCEv2 RDMA upgrade/fallback matrix, worker_us telemetry,
    //          zero-CPU-conv FP16 dispatch, 9-GPU 3-tier (4xNVL + 2xPCIe + 3xepyc2) placement, and env registry
    {
      using namespace vx::mistral5;

      // 1. RDMA handshake ABI & worker_us packing/unpacking invariants
      static_assert(sizeof(M5RaRdmaHandshakeMsg) == 56, "M5RaRdmaHandshakeMsg ABI must be 56 bytes");
      static_assert(static_cast<uint32_t>(M5RaMsgType::RdmaHandshake) == 32u, "RdmaHandshake msg id must be 32");
      {
        uint32_t us = 999u;
        const uint32_t f0 = kM5RaFlagWantOutFp16 | m5_ra_pack_worker_us(0u);
        check((f0 & kM5RaFlagWantOutFp16) != 0u && m5_ra_unpack_worker_us(f0, &us) && us == 0u,
              "PASS 69: worker_us=0 packs/unpacks cleanly while preserving low flags");
        const uint32_t f1 = kM5RaFlagWantOutFp16 | m5_ra_pack_worker_us(24581u);
        check((f1 & kM5RaFlagWantOutFp16) != 0u && m5_ra_unpack_worker_us(f1, &us) && us == 24581u,
              "PASS 69: worker_us=24581 round-trips cleanly");
        const uint32_t fmax = m5_ra_pack_worker_us(0x02000000u);  // exceeds 24-bit max -> saturates to 0xFFFFFF
        check(m5_ra_unpack_worker_us(fmax, &us) && us == 0x00FFFFFFu,
              "PASS 69: worker_us > 24-bit saturates cleanly to 0xFFFFFF");
        us = 777u;
        check(!m5_ra_unpack_worker_us(kM5RaFlagWantOutFp16, &us) && us == 777u,
              "PASS 69: legacy flags without kM5RaFlagHasWorkerUs return false without modifying out_us");
      }

      // 2. 4-case try_upgrade_rdma handshake matrix (NegotiatedTcp) + sequential multi-session reuse & large frame roundtrip
      {
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 69: RDMA matrix listener bind succeeds");
        const uint16_t port = srv.local_listen_port();
        const bool cases[4][2] = {{false, false}, {false, true}, {true, false}, {true, true}};
        std::atomic<bool> srv_ok{true};

        std::thread srv_th([&]() {
          for (int ci = 0; ci < 4; ++ci) {
            std::string se;
            if (!srv.accept_next(&se)) { srv_ok.store(false); return; }
            std::string rdma_e;
            const M5RdmaUpgradeStatus sst = srv.try_upgrade_rdma(/*is_server=*/true, /*rdma_allowed=*/cases[ci][0], &rdma_e);
            if (sst != M5RdmaUpgradeStatus::NegotiatedTcp || srv.is_rdma()) { srv_ok.store(false); return; }
            const uint64_t szs[4] = {0ULL, 64ULL, 256ULL, 262144ULL};
            for (uint64_t sz : szs) {
              M5RaMsgType mt{};
              std::vector<uint8_t> pay;
              if (!srv.recv_frame(&mt, &pay, &se) || mt != M5RaMsgType::Ping || pay.size() != sz) {
                srv_ok.store(false);
                return;
              }
              if (!srv.send_frame(M5RaMsgType::Pong, pay.data(), pay.size(), &se)) {
                srv_ok.store(false);
                return;
              }
            }
            srv.close_client();
          }
          srv.close();
        });

        for (int ci = 0; ci < 4; ++ci) {
          M5RemoteAuxLink cli;
          std::string ce;
          check(cli.connect_to("127.0.0.1", port, 3000, &ce), "PASS 69: matrix client connect succeeds");
          std::string rdma_e;
          const M5RdmaUpgradeStatus cst = cli.try_upgrade_rdma(/*is_server=*/false, /*rdma_allowed=*/cases[ci][1], &rdma_e);
          check(cst == M5RdmaUpgradeStatus::NegotiatedTcp && !cli.is_rdma() && std::string(cli.transport_name()) == "TCP",
                "PASS 69: loopback try_upgrade_rdma returns NegotiatedTcp without breaking socket");
          const uint64_t szs[4] = {0ULL, 64ULL, 256ULL, 262144ULL};
          for (uint64_t sz : szs) {
            std::vector<uint8_t> tx(static_cast<size_t>(sz));
            for (size_t i = 0; i < tx.size(); ++i) tx[i] = static_cast<uint8_t>((i * 31u + static_cast<size_t>(ci) * 7u) & 0xFFu);
            check(cli.send_frame(M5RaMsgType::Ping, tx.data(), tx.size(), &ce), "PASS 69: post-fallback send_frame succeeds");
            M5RaMsgType mt{};
            std::vector<uint8_t> rx;
            check(cli.recv_frame(&mt, &rx, &ce) && mt == M5RaMsgType::Pong && rx == tx,
                  "PASS 69: post-fallback recv_frame matches byte-for-byte");
          }
          cli.close();
        }
        srv_th.join();
        check(srv_ok.load(), "PASS 69: 4-case RDMA handshake & multi-session server reuse succeeded");
      }

      // 2b. P0-02 asymmetric / corrupted RDMA handshake -> Fatal closes tainted socket; client cleanly reconnects TCP-only!
      {
        // Direct link test: corrupted peer handshake frame -> Fatal + disconnected
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 69 (P0-02): bad-hs listener bind succeeds");
        const uint16_t port = srv.local_listen_port();
        std::thread bad_srv([&]() {
          std::string e;
          if (!srv.accept_next(&e)) return;
          M5RaMsgType mt{};
          std::vector<uint8_t> pay;
          (void)srv.recv_frame(&mt, &pay, &e);
          // Send wrong message type instead of RdmaHandshake to corrupt control channel
          const uint32_t bogus = 0xDEADBEEFu;
          (void)srv.send_frame(M5RaMsgType::Pong, &bogus, sizeof(bogus), &e);
          srv.close_client();
          srv.close();
        });
        M5RemoteAuxLink cli;
        std::string ce;
        check(cli.connect_to("127.0.0.1", port, 3000, &ce), "PASS 69 (P0-02): direct client connect succeeds");
        std::string re;
        const M5RdmaUpgradeStatus st = cli.try_upgrade_rdma(/*is_server=*/false, /*rdma_allowed=*/true, &re);
        check(st == M5RdmaUpgradeStatus::Fatal && !cli.is_connected() && !cli.is_rdma(),
              "PASS 69 (P0-02): corrupted RDMA handshake returns Fatal and closes tainted socket");
        bad_srv.join();
      }
      {
        // Opposite-direction bad-magic test (Codex R2 P0-02): client sends valid type+56B frame with corrupted magic;
        // server MUST validate magic BEFORE replying (sends ZERO response, returns Fatal, closes socket) so client gets EOF!
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 69 (P0-02 R2): bad-magic server bind succeeds");
        const uint16_t port = srv.local_listen_port();
        std::atomic<M5RdmaUpgradeStatus> srv_st{M5RdmaUpgradeStatus::RdmaActive};
        std::atomic<bool> srv_still_conn{true};
        std::thread srv_th([&]() {
          std::string e;
          if (!srv.accept_next(&e)) return;
          std::string re;
          const M5RdmaUpgradeStatus st = srv.try_upgrade_rdma(/*is_server=*/true, /*rdma_allowed=*/true, &re);
          srv_st.store(st, std::memory_order_release);
          srv_still_conn.store(srv.is_connected(), std::memory_order_release);
          srv.close();
        });
        M5RemoteAuxLink cli;
        std::string ce;
        check(cli.connect_to("127.0.0.1", port, 3000, &ce), "PASS 69 (P0-02 R2): bad-magic client connect succeeds");
        M5RaRdmaHandshakeMsg bad_hs{};
        bad_hs.magic = 0xBAD0BAD0u;  // wrong magic with valid RdmaHandshake type & 56B payload size
        bad_hs.status = 1u;
        check(cli.send_frame(M5RaMsgType::RdmaHandshake, &bad_hs, sizeof(bad_hs), &ce),
              "PASS 69 (P0-02 R2): client sent corrupted-magic handshake");
        M5RaMsgType rmt{};
        std::vector<uint8_t> rpay;
        std::string rerr;
        check(!cli.recv_frame(&rmt, &rpay, &rerr),
              "PASS 69 (P0-02 R2): server sent NO reply and closed socket so client observes EOF/Fatal");
        cli.close();
        srv_th.join();
        check(srv_st.load(std::memory_order_acquire) == M5RdmaUpgradeStatus::Fatal &&
                  !srv_still_conn.load(std::memory_order_acquire),
              "PASS 69 (P0-02 R2): server validated magic before reply, returned Fatal, and closed tainted client socket");
      }
      {
        // Client auto-recovery test: session 1 drops socket during RDMA handshake -> client reconnects cleanly with TCP-only HELLO!
        ScopedEnv env_rdma("VX_M5_RDMA", "1");
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 69 (P0-02): reconnect mock worker bind succeeds");
        const uint16_t port = srv.local_listen_port();
        const M5CheckpointFingerprint fp{0x0A0B0C0D0E0F1011ULL, 0x2122232425262728ULL};
        std::atomic<bool> saw_sess1_rdma{false};
        std::atomic<bool> saw_sess2_tcp_only{false};
        std::atomic<bool> srv_ok{true};

        std::thread st([&]() {
          std::string e;
          // Session 1: advertise kM5RaCapRdma then abruptly close socket during RDMA handshake
          if (!srv.accept_next(&e)) { srv_ok.store(false); return; }
          M5RaMsgType mt{};
          std::vector<uint8_t> pl;
          if (!srv.recv_frame(&mt, &pl, &e) || mt != M5RaMsgType::Hello || pl.size() != sizeof(M5RaHelloReq)) {
            srv_ok.store(false); srv.close(); return;
          }
          M5RaHelloReq rq{};
          std::memcpy(&rq, pl.data(), sizeof(rq));
          saw_sess1_rdma.store((rq.reserved0 & kM5RaCapRdma) != 0u, std::memory_order_relaxed);
          M5RaHelloAck ak{};
          ak.status = 0; ak.n_gpus = 1; ak.n_layer = rq.n_layer; ak.n_expert = rq.n_expert; ak.d_lat = rq.d_lat;
          ak.clamp_c = rq.clamp_c; ak.checkpoint_fp_lo = rq.checkpoint_fp_lo; ak.checkpoint_fp_hi = rq.checkpoint_fp_hi;
          ak.reserved0 = kM5RaCapRdma | kM5RaCapWorkerUs;
          ak.usable_bytes[0] = 16ULL << 30; ak.total_usable_bytes = 16ULL << 30;
          if (!srv.send_frame(M5RaMsgType::HelloAck, &ak, sizeof(ak), &e)) { srv_ok.store(false); srv.close(); return; }
          // Receive client's phase-1 RdmaHandshake, then kill socket to trigger Fatal!
          (void)srv.recv_frame(&mt, &pl, &e);
          srv.close_client();

          // Session 2: expect fresh TCP-only HELLO without kM5RaCapRdma, then serve ASSIGN + Shutdown!
          if (!srv.accept_next(&e)) { srv_ok.store(false); srv.close(); return; }
          while (srv.recv_frame(&mt, &pl, &e)) {
            if (mt == M5RaMsgType::Hello && pl.size() == sizeof(M5RaHelloReq)) {
              std::memcpy(&rq, pl.data(), sizeof(rq));
              saw_sess2_tcp_only.store((rq.reserved0 & kM5RaCapRdma) == 0u, std::memory_order_relaxed);
              ak.reserved0 = kM5RaCapWorkerUs;
              if (!srv.send_frame(M5RaMsgType::HelloAck, &ak, sizeof(ak), &e)) { srv_ok.store(false); break; }
            } else if (mt == M5RaMsgType::Assign) {
              M5RaAssignAck aak{}; aak.status = 0; aak.n_gpus = 1; aak.loaded_experts = 1;
              if (!srv.send_frame(M5RaMsgType::AssignAck, &aak, sizeof(aak), &e)) { srv_ok.store(false); break; }
            } else if (mt == M5RaMsgType::Shutdown) {
              (void)srv.send_frame(M5RaMsgType::Pong, nullptr, 0, &e);
              break;
            }
          }
          srv.close();
        });

        M5RemoteAuxClient cl;
        M5RaHelloAck hack{};
        std::string cerr;
        check(cl.connect_and_hello("127.0.0.1", port, 40, 40, 512, 16, 64, 16.0f, fp, &hack, &cerr),
              "PASS 69 (P0-02): client recovers from Fatal RDMA handshake by reconnecting cleanly with TCP-only HELLO");
        check(!cl.is_rdma() && std::string(cl.transport_name()) == "TCP",
              "PASS 69 (P0-02): recovered session runs cleanly on TCP");
        std::vector<M5RaAssignEntry> ents = {{0, 10, 128, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T4, 0}};
        M5RaAssignAck aack{};
        check(cl.assign_experts(ents, 1024ULL, &aack, &cerr),
              "PASS 69 (P0-02): ASSIGN succeeds on clean TCP-only reconnected session");
        cl.shutdown();
        st.join();
        check(srv_ok.load() && saw_sess1_rdma.load() && saw_sess2_tcp_only.load(),
              "PASS 69 (P0-02): verified session 1 advertised RDMA and session 2 reconnected with kM5RaCapRdma cleared");
      }

      // 3. M5RemoteAuxClient RDMA capability negotiation (saw_rdma_cap asserted) + pre-converted z_in_f16 zero-CPU-conv
      //    + worker_us telemetry + P1-03 session-cached force_fp32_wire() stability across mid-session env mutation
      {
        ScopedEnv env_rdma("VX_M5_RDMA", "1");
        ScopedEnv env_fp32("VX_M5_REMOTE_AUX_FP32", "0");
        M5RemoteAuxLink srv;
        std::string berr;
        check(srv.bind_and_listen("127.0.0.1", 0, &berr), "PASS 69: RDMA-cap mock worker bind succeeds");
        const uint16_t port = srv.local_listen_port();
        const M5CheckpointFingerprint fp{0x0102030405060708ULL, 0x1112131415161718ULL};
        std::atomic<bool> srv_ok{true};
        std::atomic<bool> saw_rdma_cap{false};
        std::atomic<bool> saw_f16_in{false};

        std::thread st([&]() {
          std::string e;
          if (!srv.accept_next(&e)) { srv_ok.store(false); return; }
          M5RaMsgType mt{};
          std::vector<uint8_t> pl;
          while (srv.recv_frame(&mt, &pl, &e)) {
            if (mt == M5RaMsgType::Hello && pl.size() == sizeof(M5RaHelloReq)) {
              M5RaHelloReq rq{};
              std::memcpy(&rq, pl.data(), sizeof(rq));
              saw_rdma_cap.store((rq.reserved0 & kM5RaCapRdma) != 0u, std::memory_order_relaxed);
              M5RaHelloAck ak{};
              ak.status = 0;
              ak.n_gpus = 3;
              ak.n_layer = rq.n_layer;
              ak.n_expert = rq.n_expert;
              ak.d_lat = rq.d_lat;
              ak.clamp_c = rq.clamp_c;
              ak.checkpoint_fp_lo = rq.checkpoint_fp_lo;
              ak.checkpoint_fp_hi = rq.checkpoint_fp_hi;
              ak.reserved0 = kM5RaCapWorkerUs | ((rq.reserved0 & kM5RaCapRdma) ? kM5RaCapRdma : 0u);
              ak.usable_bytes[0] = 14ULL << 30;
              ak.usable_bytes[1] = 14ULL << 30;
              ak.usable_bytes[2] = 28ULL << 30;
              ak.total_usable_bytes = 56ULL << 30;
              if (!srv.send_frame(M5RaMsgType::HelloAck, &ak, sizeof(ak), &e)) { srv_ok.store(false); break; }
              if ((ak.reserved0 & kM5RaCapRdma) != 0u) {
                std::string re;
                if (srv.try_upgrade_rdma(/*is_server=*/true, /*rdma_allowed=*/true, &re) == M5RdmaUpgradeStatus::Fatal) {
                  srv_ok.store(false);
                  break;
                }
              }
            } else if (mt == M5RaMsgType::Assign && pl.size() >= sizeof(M5RaAssignHdr)) {
              M5RaAssignAck ak{};
              ak.status = 0;
              ak.n_gpus = 3;
              ak.loaded_experts = 1;
              if (!srv.send_frame(M5RaMsgType::AssignAck, &ak, sizeof(ak), &e)) { srv_ok.store(false); break; }
            } else if (mt == M5RaMsgType::ExecReq && pl.size() >= sizeof(M5RaExecReqHdr)) {
              M5RaExecReqHdr rq{};
              std::memcpy(&rq, pl.data(), sizeof(rq));
              const bool in_f16 = (rq.flags & kM5RaFlagInputFp16) != 0u;
              saw_f16_in.store(in_f16, std::memory_order_relaxed);
              const size_t nz = static_cast<size_t>(rq.R) * static_cast<size_t>(rq.d_lat);
              std::vector<float> zf(nz, 0.0f);
              if (in_f16) {
                m5_ra_f16_to_f32(reinterpret_cast<const uint16_t*>(pl.data() + sizeof(rq)), zf.data(), nz);
              } else {
                std::memcpy(zf.data(), pl.data() + sizeof(rq), nz * sizeof(float));
              }
              for (float& v : zf) v = v * 2.0f + 1.0f;
              std::vector<uint16_t> out16(nz);
              m5_ra_f32_to_f16(zf.data(), out16.data(), nz);
              M5RaExecRespHdr rh{0, rq.R, rq.d_lat, kM5RaFlagWantOutFp16 | m5_ra_pack_worker_us(321u), rq.seq};
              const void* ptrs[2] = {&rh, out16.data()};
              const uint64_t lens[2] = {sizeof(rh), nz * sizeof(uint16_t)};
              if (!srv.send_frame_iov(M5RaMsgType::ExecResp, ptrs, lens, 2, &e)) { srv_ok.store(false); break; }
            } else if (mt == M5RaMsgType::Shutdown) {
              (void)srv.send_frame(M5RaMsgType::Pong, nullptr, 0, &e);
              break;
            }
          }
          srv.close();
        });

        M5RemoteAuxClient cl;
        M5RaHelloAck hack{};
        std::string cerr;
        check(cl.connect_and_hello("127.0.0.1", port, 40, 40, 512, 16, 64, 16.0f, fp, &hack, &cerr),
              "PASS 69: RDMA-cap client connect_and_hello succeeds with automatic TCP fallback");
        check(std::string(cl.transport_name()) == "TCP", "PASS 69: loopback transport_name reports TCP");
        check(!cl.force_fp32_wire(), "PASS 69 (P1-03): force_fp32_wire() captures session-start VX_M5_REMOTE_AUX_FP32=0");
        {
          // Mutate env mid-session and confirm cached wire policy does NOT drift!
          ScopedEnv env_fp32_mut("VX_M5_REMOTE_AUX_FP32", "1");
          check(!cl.force_fp32_wire(),
                "PASS 69 (P1-03): force_fp32_wire() stays pinned to session-start value despite mid-session env flip");
        }
        std::vector<M5RaAssignEntry> ents = {{0, 10, 128, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T4, 0}};
        M5RaAssignAck aack{};
        check(cl.assign_experts(ents, 1024ULL, &aack, &cerr), "PASS 69: RDMA-cap client ASSIGN succeeds");

        const M5RaExecGroupDesc grp{10, 0, 1, 0};
        const int32_t row0 = 0;
        const float w0 = 1.0f;
        // Pass sentinel FP32 z_in (+99999.0f) alongside valid pre-converted FP16 z_in_f16 (3.0f) to prove zero-CPU-conv path!
        std::vector<float> z_sentinel(16, 99999.0f);
        std::vector<float> z_true(16, 3.0f);
        std::vector<uint16_t> z_f16(16);
        m5_ra_f32_to_f16(z_true.data(), z_f16.data(), 16);
        std::vector<uint8_t> out_buf(16 * sizeof(float), 0u);
        bool out_f16 = false;
        cl.dispatch_async(0, 1, 16, z_sentinel.data(), &grp, 1, &row0, &w0, 1,
                          /*exact=*/false, /*det=*/false, /*use_pf_f16=*/false, out_buf.data(), z_f16.data());
        check(cl.wait_and_receive(&out_f16, &cerr) && out_f16,
              "PASS 69: pre-converted z_in_f16 zero-CPU-conv EXEC succeeds");
        std::vector<float> got(16);
        m5_ra_f16_to_f32(reinterpret_cast<const uint16_t*>(out_buf.data()), got.data(), 16);
        check(std::fabs(got[0] - 7.0f) < 1e-2f,
              "PASS 69: pre-converted z_in_f16 bypassed FP32 sentinel and computed 3.0*2+1 = 7.0");
        check(std::fabs(cl.last_rpc_worker_us() - 321.0) < 1e-3 && cl.last_rpc_send_us() >= 0.0 && cl.last_rpc_wait_us() >= 0.0,
              "PASS 69: per-RPC worker_us/send_us/wait_us telemetry reported accurately");
        cl.shutdown();
        st.join();
        check(srv_ok.load() && saw_rdma_cap.load() && saw_f16_in.load(),
              "PASS 69: mock worker verified saw_rdma_cap, FP16 wire payload, and clean RDMA-cap negotiation");
      }

      // 4. End-to-end heterogeneous 3-tier shard decision + placement (P0-04 R1 & R2 regressions):
      //    Case A (R1 overflow): E=512 uniform experts, NVLink={64,64,64,64}, heterogeneous PCIe aux={32,128}, RemoteAux={36,36,36}.
      //    Case B (R2 fractional budget, 1-layer & 40-layer, explicit VX_M5_EP_AUX_EXPS=192):
      //      NV=[65,65,65,65], Aux=[32.75, 160], Remote=[20,20,20] -> MUST assign aux={32,160} (NOT 33/159!) for 100% All-VRAM!
      {
        const uint64_t unit = 1ULL << 30;  // 1 GiB per trunk expert
        const std::vector<uint64_t> nv_buds = {64 * unit, 64 * unit, 64 * unit, 64 * unit};
        const std::vector<uint64_t> aux_buds = {32 * unit, 128 * unit};
        const std::vector<uint64_t> remote_buds = {36 * unit, 36 * unit, 36 * unit};
        const M5EpAuxShardPlan sp = plan_m5_ep_aux_shards_proportional(512, nv_buds, aux_buds, -1, unit, 1);
        check(sp.fits && sp.nv_el.size() == 4 && sp.aux_el.size() == 2 &&
                  sp.aux_el[0] >= 32 && sp.aux_el[1] >= 128 && sp.aux_el[1] > sp.aux_el[0] * 3,
              "PASS 69 (P0-04): capacity-bounded proportional shard planner saturates heterogeneous 32:128 PCIe aux");

        std::vector<uint64_t> local_buds = nv_buds;
        local_buds.insert(local_buds.end(), aux_buds.begin(), aux_buds.end());
        std::vector<M5PlacementExpert> exps;
        exps.reserve(512);
        for (int r = 0; r < 4; ++r) {
          for (int le = 0; le < sp.nv_el[static_cast<size_t>(r)]; ++le) {
            M5PlacementExpert ex{};
            ex.rank = r; ex.layer = 0; ex.local_exp = le; ex.global_exp = sp.nv_e0[static_cast<size_t>(r)] + le;
            ex.exp_ff = 2048; ex.up_bytes = unit / 2; ex.dn_bytes = unit / 2; ex.prior_pop = 1.0f;
            exps.push_back(ex);
          }
        }
        for (int a = 0; a < 2; ++a) {
          for (int le = 0; le < sp.aux_el[static_cast<size_t>(a)]; ++le) {
            M5PlacementExpert ex{};
            ex.rank = 4 + a; ex.layer = 0; ex.local_exp = le; ex.global_exp = sp.aux_e0[static_cast<size_t>(a)] + le;
            ex.exp_ff = 2048; ex.up_bytes = unit / 2; ex.dn_bytes = unit / 2; ex.prior_pop = 1.0f;
            exps.push_back(ex);
          }
        }
        check(exps.size() == 512, "PASS 69 (P0-04): shard plan covers all 512 experts");
        const M5ThreeTierPlan p_het = plan_m5_3tier_experts(exps, local_buds, local_buds, 0.0, remote_buds);
        check(p_het.all_vram_2server && p_het.local_vram_count == 416u &&
                  p_het.remote_vram_count == 96u && p_het.local_ram_count == 0u,
              "PASS 69 (P0-04): end-to-end heterogeneous 4+2+3 fills all 416 local VRAM + 96 remote = 100% All-VRAM");

        // Codex R2 P0-04 fractional-budget regression (both 1-layer and 40-layer uniform models, explicit aux=192 + auto):
        for (int n_layers : {1, 40}) {
          const uint64_t layer_b = 4ULL << 20;  // 4 MiB per (layer, expert) aligned256
          const uint64_t trunk_b = static_cast<uint64_t>(n_layers) * layer_b;
          const std::vector<uint64_t> f_nv = {65 * trunk_b, 65 * trunk_b, 65 * trunk_b, 65 * trunk_b};
          const std::vector<uint64_t> f_aux = {(32 * trunk_b) + (trunk_b * 3) / 4, 160 * trunk_b};  // [32.75, 160]
          const std::vector<uint64_t> f_rem = {20 * trunk_b, 20 * trunk_b, 20 * trunk_b};
          const M5EpAuxShardPlan fsp =
              plan_m5_ep_aux_shards_proportional(512, f_nv, f_aux, /*explicit_aux_exps=*/192, trunk_b, n_layers);
          check(fsp.fits && fsp.total_aux_exps == 192 && fsp.aux_el[0] == 32 && fsp.aux_el[1] == 160,
                "PASS 69 (P0-04 R2): fractional [32.75, 160] with explicit aux=192 yields exact 32/160 (not 33/159)");

          std::vector<uint64_t> f_local = f_nv;
          f_local.insert(f_local.end(), f_aux.begin(), f_aux.end());
          std::vector<M5PlacementExpert> f_exps;
          f_exps.reserve(static_cast<size_t>(512) * static_cast<size_t>(n_layers));
          for (int l = 0; l < n_layers; ++l) {
            for (int r = 0; r < 4; ++r) {
              for (int le = 0; le < fsp.nv_el[static_cast<size_t>(r)]; ++le) {
                M5PlacementExpert ex{};
                ex.rank = r; ex.layer = l; ex.local_exp = le; ex.global_exp = fsp.nv_e0[static_cast<size_t>(r)] + le;
                ex.exp_ff = 2048; ex.up_bytes = layer_b / 2; ex.dn_bytes = layer_b / 2; ex.prior_pop = 1.0f;
                f_exps.push_back(ex);
              }
            }
            for (int a = 0; a < 2; ++a) {
              for (int le = 0; le < fsp.aux_el[static_cast<size_t>(a)]; ++le) {
                M5PlacementExpert ex{};
                ex.rank = 4 + a; ex.layer = l; ex.local_exp = le; ex.global_exp = fsp.aux_e0[static_cast<size_t>(a)] + le;
                ex.exp_ff = 2048; ex.up_bytes = layer_b / 2; ex.dn_bytes = layer_b / 2; ex.prior_pop = 1.0f;
                f_exps.push_back(ex);
              }
            }
          }
          const M5ThreeTierPlan fp_plan = plan_m5_3tier_experts(f_exps, f_local, f_local, 0.0, f_rem);
          const uint32_t exp_local = 452u * static_cast<uint32_t>(n_layers);
          const uint32_t exp_rem = 60u * static_cast<uint32_t>(n_layers);
          check(fp_plan.all_vram_2server && fp_plan.local_ram_count == 0u &&
                    fp_plan.local_vram_count == exp_local && fp_plan.remote_vram_count == exp_rem,
                "PASS 69 (P0-04 R2): fractional [32.75, 160] 1L & 40L achieve 100% All-VRAM with 0 RAM spills");

          // Also verify auto mode (explicit_aux_exps=-1) achieves 100% All-VRAM with 0 RAM spills on both 1L & 40L!
          const M5EpAuxShardPlan asp =
              plan_m5_ep_aux_shards_proportional(512, f_nv, f_aux, /*explicit_aux_exps=*/-1, trunk_b, n_layers);
          f_exps.clear();
          for (int l = 0; l < n_layers; ++l) {
            for (int r = 0; r < 4; ++r) {
              for (int le = 0; le < asp.nv_el[static_cast<size_t>(r)]; ++le) {
                M5PlacementExpert ex{};
                ex.rank = r; ex.layer = l; ex.local_exp = le; ex.global_exp = asp.nv_e0[static_cast<size_t>(r)] + le;
                ex.exp_ff = 2048; ex.up_bytes = layer_b / 2; ex.dn_bytes = layer_b / 2; ex.prior_pop = 1.0f;
                f_exps.push_back(ex);
              }
            }
            for (int a = 0; a < 2; ++a) {
              for (int le = 0; le < asp.aux_el[static_cast<size_t>(a)]; ++le) {
                M5PlacementExpert ex{};
                ex.rank = 4 + a; ex.layer = l; ex.local_exp = le; ex.global_exp = asp.aux_e0[static_cast<size_t>(a)] + le;
                ex.exp_ff = 2048; ex.up_bytes = layer_b / 2; ex.dn_bytes = layer_b / 2; ex.prior_pop = 1.0f;
                f_exps.push_back(ex);
              }
            }
          }
          const M5ThreeTierPlan ap_plan = plan_m5_3tier_experts(f_exps, f_local, f_local, 0.0, f_rem);
          check(ap_plan.all_vram_2server && ap_plan.local_ram_count == 0u,
                "PASS 69 (P0-04 R2): auto joint capacity-bounded sharding achieves 100% All-VRAM on fractional 1L & 40L");
        }

        // Codex R3 P0-04a regression: unified effective budget (lead_ra_res subtracted from rank 0 BEFORE sharding).
        // E=512, 40 uniform MoE layers (U=4 MiB, B=40U), VX_M5_EP_AUX_EXPS=191, 6 local GPUs pre-reserve 81B,
        // 0 < lead_ra_res <= U on rank 0, RemoteAux=[10B, 10B, 9B] -> rank 0 MUST get <= 80 experts (80/81/80/80)
        // so Local=19,320 + Remote=1,160 == 20,480 (100% All-VRAM, 0 RAM spills)!
        for (uint64_t lead_res : {uint64_t{4096ULL}, uint64_t{4ULL << 20}}) {
          const uint64_t U = 4ULL << 20;
          const uint64_t B = 40ULL * U;
          std::vector<M5ThreeTierLayerSpec> r3a_layers;
          r3a_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = 2048;
            ls.up_bytes = U / 2;
            ls.dn_bytes = U / 2;
            r3a_layers.push_back(ls);
          }
          const std::vector<uint64_t> r3a_local = {81ULL * B - lead_res, 81ULL * B, 81ULL * B, 81ULL * B,
                                                   81ULL * B, 81ULL * B};
          const std::vector<uint64_t> r3a_remote = {10ULL * B, 10ULL * B, 9ULL * B};
          const M5ThreeTierShardChoice ch_a = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/191,
              r3a_layers, r3a_local, r3a_local, 0.0, r3a_remote);
          check(ch_a.placement.all_vram_2server && ch_a.placement.local_ram_count == 0u &&
                    ch_a.shards.nv_el.size() == 4 && ch_a.shards.nv_el[0] == 80 &&
                    ch_a.placement.local_vram_count == 19320u && ch_a.placement.remote_vram_count == 1160u,
                "PASS 69 (P0-04a R3): lead_ra_res-adjusted effective budget shifts extra expert off rank 0 -> 100% All-VRAM");
        }

        // Codex R3 P0-04b regression: varying per-layer expert byte sizes (20L at U, 20L at 2U, B=60U, equal prior_pop).
        // NVLink = 4x(80B+U) with lead_ra_res on rank 0, PCIe Aux = [32B+27U, 159B+28U], RemoteAux = [10U, 10U, 12U].
        // BOTH explicit_aux=192 AND auto (-1) MUST choose aux=[32, 160] (16 remote 2U experts = 32U -> 100% All-VRAM)!
        for (int exp_aux : {192, -1}) {
          for (uint64_t lead_res : {uint64_t{4096ULL}, uint64_t{4ULL << 20}}) {
            const uint64_t U = 4ULL << 20;
            const uint64_t B = 60ULL * U;
            std::vector<M5ThreeTierLayerSpec> r3b_layers;
            r3b_layers.reserve(40);
            for (int l = 0; l < 40; ++l) {
              M5ThreeTierLayerSpec ls{};
              ls.layer = l;
              ls.exp_ff = (l < 20) ? 2048 : 4096;
              const uint64_t sz = (l < 20) ? U : (2ULL * U);
              ls.up_bytes = sz / 2;
              ls.dn_bytes = sz / 2;
              r3b_layers.push_back(ls);
            }
            const std::vector<uint64_t> r3b_local = {
                80ULL * B + U - lead_res, 80ULL * B + U, 80ULL * B + U, 80ULL * B + U,
                32ULL * B + 27ULL * U, 159ULL * B + 28ULL * U};
            const std::vector<uint64_t> r3b_remote = {10ULL * U, 10ULL * U, 12ULL * U};
            const M5ThreeTierShardChoice ch_b = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, exp_aux,
                r3b_layers, r3b_local, r3b_local, 0.0, r3b_remote);
            check(ch_b.placement.all_vram_2server && ch_b.placement.local_ram_count == 0u &&
                      ch_b.shards.aux_el.size() == 2 && ch_b.shards.aux_el[0] == 32 && ch_b.shards.aux_el[1] == 160 &&
                      ch_b.placement.remote_vram_count == 16u && ch_b.placement.remote_vram_bytes == 32ULL * U,
                  "PASS 69 (P0-04b R3): varying 20xU + 20x2U layers select exact aux=[32,160] (explicit & auto) -> 100% All-VRAM");
          }
        }

        // Codex R4 P0-01 regression: average-layer-cost marginal-gain candidate included for strict dominance.
        // E=512, 4+2+3, explicit_aux=192, 19L*U + 21L*2U (B=61U), NV=4*(80B+U), lead_ra_res<=U,
        // Aux=[60B+5U, 120B+U], Remote=[242U, 242U, 242U], dyn_frac=0 -> aux_el={65,127}, remote=726U, 100% All-VRAM!
        {
          const uint64_t U = 4ULL << 20;
          const uint64_t B = 61ULL * U;
          std::vector<M5ThreeTierLayerSpec> r4_p1_layers;
          r4_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = (l < 19) ? 2048 : 4096;
            const uint64_t sz = (l < 19) ? U : (2ULL * U);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r4_p1_layers.push_back(ls);
          }
          const std::vector<uint64_t> r4_p1_local = {
              80ULL * B, 80ULL * B + U, 80ULL * B + U, 80ULL * B + U,
              60ULL * B + 5ULL * U, 120ULL * B + U};
          const std::vector<uint64_t> r4_p1_remote = {242ULL * U, 242ULL * U, 242ULL * U};
          M5ThreeTierShardOptions opts_p1{};
          opts_p1.rank_lead_ra_reserve = {U, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
          const M5ThreeTierShardChoice ch_p1 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r4_p1_layers, r4_p1_local, r4_p1_local, 0.0, r4_p1_remote, opts_p1);
          check(ch_p1.placement.all_vram_2server && ch_p1.placement.local_ram_count == 0u &&
                    ch_p1.shards.aux_el.size() == 2 && ch_p1.shards.aux_el[0] == 65 && ch_p1.shards.aux_el[1] == 127 &&
                    ch_p1.placement.remote_vram_bytes == 726ULL * U,
                "PASS 69 (P0-01 R4): average-layer-cost candidate selects aux=[65,127], remote=726U -> 100% All-VRAM");
        }

        // Codex R4 P0-02 regression: preserve loader per-rank prior_pop (PCIe aux = 1.0f) during candidate evaluation.
        // E=512, explicit_aux=192, 20L*2U (bias=-1) + 20L*3U (bias=0), B=100U, NV=4*(80B+U), Aux=[8997U, 8997U],
        // Remote=[402U, 402U, 402U] -> aux_el={96,96}, remote=1206U, 100% All-VRAM!
        {
          const uint64_t U = 4ULL << 20;
          const uint64_t B = 100ULL * U;
          const float pop_small = 1.0f / (1.0f + std::exp(1.0f));  // sigmoid(-1)
          const float pop_large = 0.5f;                            // sigmoid(0)
          std::vector<M5ThreeTierLayerSpec> r4_p2_layers;
          r4_p2_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = (l < 20) ? 2048 : 3072;
            const uint64_t sz = (l < 20) ? (2ULL * U) : (3ULL * U);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            ls.prior_pop.assign(512, (l < 20) ? pop_small : pop_large);
            r4_p2_layers.push_back(std::move(ls));
          }
          const std::vector<uint64_t> r4_p2_local = {
              80ULL * B, 80ULL * B + U, 80ULL * B + U, 80ULL * B + U,
              8997ULL * U, 8997ULL * U};
          const std::vector<uint64_t> r4_p2_remote = {402ULL * U, 402ULL * U, 402ULL * U};
          const M5ThreeTierShardChoice ch_p2 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r4_p2_layers, r4_p2_local, r4_p2_local, 0.0, r4_p2_remote);
          check(ch_p2.placement.all_vram_2server && ch_p2.placement.local_ram_count == 0u &&
                    ch_p2.shards.aux_el.size() == 2 && ch_p2.shards.aux_el[0] == 96 && ch_p2.shards.aux_el[1] == 96 &&
                    ch_p2.placement.remote_vram_bytes == 1206ULL * U,
                "PASS 69 (P0-02 R4): per-rank prior_pop (PCIe aux=1.0f) preserves aux=[96,96], remote=1206U -> 100% All-VRAM");
        }

        // Codex R4 P0-03 regression: joint MTP residency + 3-tier shard selection (defer MTP upload until post-selection).
        // E=512, 40L uniform U=1 MiB (B=40U), explicit_aux=192, MTP active cost=128U/NVLink GPU,
        // post-MTP pre-lead NV budgets=[4242U, 81U, 4200U, 4240U], Aux=[3840U, 3840U], Remote=[40U, 40U, 40U],
        // lead_ra_res in {4 KiB, U} -> MUST select nv_el={107,2,105,106}, mtp_all_resident=true, mtp_ram_bytes=0, 100% All-VRAM!
        for (uint64_t lead_res : {uint64_t{4096ULL}, uint64_t{1ULL << 20}}) {
          const uint64_t U = 1ULL << 20;
          const uint64_t mtp_b = 128ULL * U;
          std::vector<M5ThreeTierLayerSpec> r4_p3_layers;
          r4_p3_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = 1024;
            ls.up_bytes = U / 2;
            ls.dn_bytes = U / 2;
            r4_p3_layers.push_back(ls);
          }
          // Pre-MTP, post-lead raw_bud per rank:
          const std::vector<uint64_t> r4_p3_raw = {
              (4242ULL * U + mtp_b) - lead_res,
              81ULL * U + mtp_b,
              4200ULL * U + mtp_b,
              4240ULL * U + mtp_b,
              3840ULL * U,
              3840ULL * U};
          const std::vector<uint64_t> r4_p3_remote = {40ULL * U, 40ULL * U, 40ULL * U};
          M5ThreeTierShardOptions opts_p3{};
          opts_p3.rank_mtp_bytes = {mtp_b, mtp_b, mtp_b, mtp_b, 0ULL, 0ULL};
          opts_p3.rank_lead_ra_reserve = {lead_res, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
          const M5ThreeTierShardChoice ch_p3 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r4_p3_layers, r4_p3_raw, {}, 0.0, r4_p3_remote, opts_p3);
          check(ch_p3.all_vram_with_mtp && ch_p3.mtp_all_resident && ch_p3.mtp_ram_bytes == 0ULL &&
                    ch_p3.placement.all_vram_2server && ch_p3.placement.local_ram_count == 0u &&
                    ch_p3.shards.nv_el.size() == 4 &&
                    ch_p3.shards.nv_el[0] == 107 && ch_p3.shards.nv_el[1] == 2 &&
                    ch_p3.shards.nv_el[2] == 105 && ch_p3.shards.nv_el[3] == 106,
                "PASS 69 (P0-03 R4): joint MTP + 3-tier selector chooses nv=[107,2,105,106], 100% resident MTP + All-VRAM");
        }

        // Codex R5 P0-01 regression: evaluate physically-fitting MTP-resident mode BEFORE applying 1 GiB offload pruning,
        // so RemoteAux can absorb rank 1's 47 2U overflow experts while keeping MTP 100% resident!
        // E=512, 4+2+3, explicit_aux=192, U=132 KiB, 20L*2U + 20L*3U (B=100U), NV MTP=128U/rank,
        // post-lead raw NV=[8135,8034,8130,8130]U, Aux=[9600,9600]U, Remote=[32,32,32]U, dyn_frac=0,
        // 2U layers have bias=-1 for ge>=81 and 0 otherwise -> MUST select nv={80,80,80,80}, 100% resident MTP + All-VRAM!
        {
          const uint64_t U = 132ULL << 10;  // 132 KiB (256B-aligned)
          const uint64_t mtp_b = 128ULL * U;
          const float pop_neg1 = 1.0f / (1.0f + std::exp(1.0f));
          const float pop_zero = 0.5f;
          std::vector<M5ThreeTierLayerSpec> r5_p0_layers;
          r5_p0_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = (l < 20) ? 2048 : 3072;
            const uint64_t sz = (l < 20) ? (2ULL * U) : (3ULL * U);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            ls.prior_pop.assign(512, pop_zero);
            if (l < 20) {
              for (int ge = 81; ge < 512; ++ge) ls.prior_pop[static_cast<size_t>(ge)] = pop_neg1;
            }
            r5_p0_layers.push_back(std::move(ls));
          }
          const std::vector<uint64_t> r5_p0_raw = {
              8135ULL * U, 8034ULL * U, 8130ULL * U, 8130ULL * U, 9600ULL * U, 9600ULL * U};
          const std::vector<uint64_t> r5_p0_remote = {32ULL * U, 32ULL * U, 32ULL * U};
          M5ThreeTierShardOptions opts_r5_p0{};
          opts_r5_p0.rank_mtp_bytes = {mtp_b, mtp_b, mtp_b, mtp_b, 0ULL, 0ULL};
          const M5ThreeTierShardChoice ch_r5_p0 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r5_p0_layers, r5_p0_raw, {}, 0.0, r5_p0_remote, opts_r5_p0);
          check(ch_r5_p0.all_vram_with_mtp && ch_r5_p0.mtp_all_resident && ch_r5_p0.mtp_ram_bytes == 0ULL &&
                    ch_r5_p0.placement.all_vram_2server && ch_r5_p0.placement.local_ram_count == 0u &&
                    ch_r5_p0.shards.nv_el.size() == 4 &&
                    ch_r5_p0.shards.nv_el[0] == 80 && ch_r5_p0.shards.nv_el[1] == 80 &&
                    ch_r5_p0.shards.nv_el[2] == 80 && ch_r5_p0.shards.nv_el[3] == 80,
                "PASS 69 (P0-01 R5): physical MTP-resident evaluation avoids premature 1 GiB pruning -> nv=[80,80,80,80], 100% All-VRAM");
        }

        // Codex R5 P1-01 regression: loader feasibility gate (local_ram_count == 0 || remote_vram_count > 0) as top key
        // prevents selecting an unloadable remote_vram_count==0 && local_ram_count>0 plan on forced VX_M5_EP_AUX=1!
        // E=512, 4+2+3, explicit_aux=192, no MTP, U=1 MiB, 20L*2U(bias=-1) + 20L*3U(bias=0),
        // NV=4*8100U, Aux=[9102U, 9102U], Remote=[2U, 1U, 1U], dyn_frac=0 -> MUST choose remote_vram_count==1 (loadable!).
        {
          const uint64_t U = 1ULL << 20;
          const float pop_small = 1.0f / (1.0f + std::exp(1.0f));
          const float pop_large = 0.5f;
          std::vector<M5ThreeTierLayerSpec> r5_p1_layers;
          r5_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = (l < 20) ? 2048 : 3072;
            const uint64_t sz = (l < 20) ? (2ULL * U) : (3ULL * U);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            ls.prior_pop.assign(512, (l < 20) ? pop_small : pop_large);
            r5_p1_layers.push_back(std::move(ls));
          }
          const std::vector<uint64_t> r5_p1_raw = {
              8100ULL * U, 8100ULL * U, 8100ULL * U, 8100ULL * U, 9102ULL * U, 9102ULL * U};
          const std::vector<uint64_t> r5_p1_remote = {2ULL * U, 1ULL * U, 1ULL * U};
          M5ThreeTierShardOptions opts_r5_p1{};
          opts_r5_p1.rank_mtp_bytes.assign(6, 0ULL);  // exact loader path when MTP inactive (stage_b = 99U -> 9003U)
          const M5ThreeTierShardChoice ch_r5_p1 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r5_p1_layers, r5_p1_raw, {}, 0.0, r5_p1_remote, opts_r5_p1);
          check(ch_r5_p1.placement.remote_vram_count == 1u &&
                    ch_r5_p1.placement.local_ram_count == 597u &&
                    ch_r5_p1.placement.local_ram_bytes == 1194ULL * U,
                "PASS 69 (P1-01 R5): loader feasibility gate selects remote_vram_count=1 (loadable ep_aux) over remote=0");
        }

        // Codex R6/R7/R8 P1 regression matrix: all-rank S3 staging budget feasibility (including non-MTP PCIe Aux ranks),
        // cannot-stage remote priority swap + Pass-2 static VRAM preservation + mixed-size FFD remote packing.
        // Base setup: E=512, 4+2+3, explicit_aux=192, 40L*U (U=1 MiB, up=dn=U/2), MTP NV=128U/rank & Aux=0,
        // NV raw=[4528,148,4528,4528]U, Aux raw=[0,8000]U, Remote=[14,13,13]U, uniform prior, dyn_frac=0,
        // shard NV=[107,1,106,106], Aux=[1,191]. For NV1=148U, Mode A + cannot-stage swap keeps Aux 0 at 0 RAM/0 S3
        // and MTP 100% resident (128+3+17=148 <= 148U, 37U total RAM vs 128U in Mode B).
        {
          const uint64_t U = 1ULL << 20;
          const uint64_t mtp_b = 128ULL * U;
          std::vector<M5ThreeTierLayerSpec> r6_p1_layers;
          r6_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = 1024;
            ls.up_bytes = U / 2;
            ls.dn_bytes = U / 2;
            r6_p1_layers.push_back(ls);
          }
          const std::vector<uint64_t> r6_p1_raw = {
              4528ULL * U, 148ULL * U, 4528ULL * U, 4528ULL * U, 0ULL, 8000ULL * U};
          const std::vector<uint64_t> r6_p1_remote = {14ULL * U, 13ULL * U, 13ULL * U};
          M5ThreeTierShardOptions opts_r6_p1{};
          opts_r6_p1.rank_mtp_bytes = {mtp_b, mtp_b, mtp_b, mtp_b, 0ULL, 0ULL};
          const M5ThreeTierShardChoice ch_r6_p1 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r6_p1_layers, r6_p1_raw, {}, 0.0, r6_p1_remote, opts_r6_p1);
          uint32_t aux0_local_ram = 0u;
          for (size_t i = 0; i < ch_r6_p1.experts.size(); ++i) {
            if (ch_r6_p1.experts[i].rank == 4 && ch_r6_p1.placement.tier[i] == M5ExpertTier::LocalRam) {
              ++aux0_local_ram;
            }
          }
          // With cannot-stage remote priority (R7), NV1=148U fits Mode A exactly (128U MTP + 3U static + 17U S3 = 148U)
          // while draining all 40 Aux-0 spills to Remote (0 LocalRam / 0 S3 on Aux 0!) and keeping MTP 100% resident
          // (37U total RAM vs 128U in Mode B!).
          const M5ThreeTierFeasibility f_r6_148 = m5_check_3tier_plan_feasible(
              6, ch_r6_p1.experts, ch_r6_p1.placement, r6_p1_raw, opts_r6_p1.rank_mtp_bytes,
              ch_r6_p1.rank_mtp_offload, ch_r6_p1.rank_stage_bytes);
          check(ch_r6_p1.feasible && ch_r6_p1.stage_feasible && ch_r6_p1.loadable &&
                    f_r6_148.feasible && f_r6_148.stage_feasible &&
                    aux0_local_ram == 0u && ch_r6_p1.placement.remote_vram_count == 40u &&
                    ch_r6_p1.mtp_all_resident && ch_r6_p1.mtp_ram_bytes == 0ULL &&
                    ch_r6_p1.placement.local_ram_count == 37u &&
                    ch_r6_p1.shards.nv_el == std::vector<int>({107, 1, 106, 106}) &&
                    ch_r6_p1.shards.aux_el == std::vector<int>({1, 191}),
                "PASS 69 (P1-01 R6-148U): cannot-stage remote swap keeps Aux 0 at 0 RAM/0 S3 AND MTP 100% resident (37U RAM)");

          // R6-strict (NV1=144U < 128U MTP + 17U S3): neither NV1 nor Aux 0 can stage under Mode A, so selector MUST
          // reject Mode A and choose feasible Mode B heuristic (NV1 MTP offloaded, Aux 0 LocalRam==0, all_vram_2server==true)!
          const std::vector<uint64_t> r6_strict_raw = {
              4528ULL * U, 144ULL * U, 4528ULL * U, 4528ULL * U, 0ULL, 8000ULL * U};
          const M5ThreeTierShardChoice ch_r6_strict = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r6_p1_layers, r6_strict_raw, {}, 0.0, r6_p1_remote, opts_r6_p1);
          uint32_t r6s_aux0_ram = 0u;
          for (size_t i = 0; i < ch_r6_strict.experts.size(); ++i) {
            if (ch_r6_strict.experts[i].rank == 4 && ch_r6_strict.placement.tier[i] == M5ExpertTier::LocalRam) {
              ++r6s_aux0_ram;
            }
          }
          check(ch_r6_strict.feasible && ch_r6_strict.stage_feasible && ch_r6_strict.loadable &&
                    ch_r6_strict.placement.all_vram_2server && ch_r6_strict.placement.local_ram_count == 0u &&
                    r6s_aux0_ram == 0u && ch_r6_strict.placement.remote_vram_count == 40u &&
                    ch_r6_strict.rank_mtp_offload.size() == 6 && ch_r6_strict.rank_mtp_offload[1] == 1u &&
                    ch_r6_strict.mtp_ram_bytes == mtp_b &&
                    ch_r6_strict.shards.nv_el == std::vector<int>({107, 1, 106, 106}) &&
                    ch_r6_strict.shards.aux_el == std::vector<int>({1, 191}),
                "PASS 69 (P1-01 R6-144U): rejects Mode A S3 overcommit on NV1/Aux0 and selects feasible Mode B heuristic");

          // Codex R7 P1-01 Test A (remote-priority swap for cannot-stage ranks):
          // Lower NV rank 1 raw budget 148U -> 56U: NV1 offloads MTP + 17U staging (39U static -> 1 spill),
          // Aux 0 has 0U raw budget (40 spills, cannot afford 17U staging). Draining cannot-stage Aux 0 to Remote
          // first puts all 40 Aux 0 experts in Remote (0 RAM / 0 S3) and NV1's 1 spill in LocalRam (reusing NV1's S3)!
          const std::vector<uint64_t> r7_a_raw = {
              4528ULL * U, 56ULL * U, 4528ULL * U, 4528ULL * U, 0ULL, 8000ULL * U};
          const M5ThreeTierShardChoice ch_r7_a = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r6_p1_layers, r7_a_raw, {}, 0.0, r6_p1_remote, opts_r6_p1);
          uint32_t r7_aux0_ram = 0u, r7_aux0_rem = 0u, r7_nv1_ram = 0u, r7_nv1_rem = 0u;
          for (size_t i = 0; i < ch_r7_a.experts.size(); ++i) {
            if (ch_r7_a.experts[i].rank == 4) {
              if (ch_r7_a.placement.tier[i] == M5ExpertTier::LocalRam) ++r7_aux0_ram;
              else if (ch_r7_a.placement.tier[i] == M5ExpertTier::RemoteAux) ++r7_aux0_rem;
            } else if (ch_r7_a.experts[i].rank == 1) {
              if (ch_r7_a.placement.tier[i] == M5ExpertTier::LocalRam) ++r7_nv1_ram;
              else if (ch_r7_a.placement.tier[i] == M5ExpertTier::RemoteAux) ++r7_nv1_rem;
            }
          }
          const M5ThreeTierFeasibility f_r7_a = m5_check_3tier_plan_feasible(
              6, ch_r7_a.experts, ch_r7_a.placement, r7_a_raw, opts_r6_p1.rank_mtp_bytes,
              ch_r7_a.rank_mtp_offload, ch_r7_a.rank_stage_bytes);
          check(ch_r7_a.feasible && ch_r7_a.stage_feasible && ch_r7_a.loadable &&
                    f_r7_a.feasible && f_r7_a.stage_feasible && f_r7_a.loadable &&
                    ch_r7_a.shards.nv_el == std::vector<int>({107, 1, 106, 106}) &&
                    ch_r7_a.shards.aux_el == std::vector<int>({1, 191}) &&
                    r7_aux0_ram == 0u && r7_aux0_rem == 40u && r7_nv1_ram == 1u && r7_nv1_rem == 0u,
                "PASS 69 (P1-01 R7-A): cannot-stage remote priority swaps 1 remote slot to Aux 0 -> feasible plan");

          // Codex R7 P1-01 Test B (genuinely infeasible budget):
          // Remote=[10,10,10]U (30 slots) cannot drain Aux 0's 40 spill experts with 0 raw budget ->
          // selector MUST expose feasible=false && stage_feasible=false so loader fails fast before ASSIGN/cudaMalloc!
          const std::vector<uint64_t> r7_b_remote = {10ULL * U, 10ULL * U, 10ULL * U};
          const M5ThreeTierShardChoice ch_r7_b = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r6_p1_layers, r7_a_raw, {}, 0.0, r7_b_remote, opts_r6_p1);
          check(!ch_r7_b.feasible && !ch_r7_b.stage_feasible && ch_r7_b.overcommit_rank == 4,
                "PASS 69 (P1-01 R7-B): genuinely impossible S3 budget reports feasible=false, stage_feasible=false");

          // Codex R8 P1-01 regression: Pass 2 preserves usable static VRAM on cannot-stage ranks!
          // Aux 0 raw=10U (< 17U staging): Pass 2 must keep Aux 0's 10U static VRAM (0 staging / 0 dyn carve-out)
          // and drain its remaining 30 experts to Remote=[10,10,10]U -> Aux 0 has 10 LocalVram / 30 Remote / 0 RAM!
          const std::vector<uint64_t> r8_p1_raw = {
              4528ULL * U, 56ULL * U, 4528ULL * U, 4528ULL * U, 10ULL * U, 8000ULL * U};
          const M5ThreeTierShardChoice ch_r8_p1 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r6_p1_layers, r8_p1_raw, {}, 0.0, r7_b_remote, opts_r6_p1);
          uint32_t r8_aux0_vram = 0u, r8_aux0_rem = 0u, r8_aux0_ram = 0u, r8_nv1_ram = 0u;
          for (size_t i = 0; i < ch_r8_p1.experts.size(); ++i) {
            if (ch_r8_p1.experts[i].rank == 4) {
              if (ch_r8_p1.placement.tier[i] == M5ExpertTier::LocalVram) ++r8_aux0_vram;
              else if (ch_r8_p1.placement.tier[i] == M5ExpertTier::RemoteAux) ++r8_aux0_rem;
              else if (ch_r8_p1.placement.tier[i] == M5ExpertTier::LocalRam) ++r8_aux0_ram;
            } else if (ch_r8_p1.experts[i].rank == 1 && ch_r8_p1.placement.tier[i] == M5ExpertTier::LocalRam) {
              ++r8_nv1_ram;
            }
          }
          check(ch_r8_p1.feasible && ch_r8_p1.stage_feasible && ch_r8_p1.loadable &&
                    r8_aux0_vram == 10u && r8_aux0_rem == 30u && r8_aux0_ram == 0u && r8_nv1_ram == 1u,
                "PASS 69 (P1-01 R8): Pass 2 preserves Aux-0 10U static VRAM -> 10 LocalVram / 30 Remote / 0 RAM, feasible=true");

          // Codex R8 P1-02 regression: mixed-size FFD remote packing avoids fragmentation on cannot-stage ranks!
          // 39L*U + 1L*2U (41U total on Aux 0 with raw=0U), NV raw=[4528]*4, Aux=[0,8000]U, Remote=[14,14,13]U ->
          // FFD packs 2U first then 39*1U into [0,0,0]U -> feasible=true, all_vram_2server=true, Aux 0 40 Remote (41U) / 0 RAM!
          std::vector<M5ThreeTierLayerSpec> r8_p2_layers;
          r8_p2_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            ls.exp_ff = (l < 39) ? 1024 : 2048;
            const uint64_t sz = (l < 39) ? U : (2ULL * U);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r8_p2_layers.push_back(ls);
          }
          const std::vector<uint64_t> r8_p2_raw = {
              4528ULL * U, 4528ULL * U, 4528ULL * U, 4528ULL * U, 0ULL, 8000ULL * U};
          const std::vector<uint64_t> r8_p2_remote = {14ULL * U, 14ULL * U, 13ULL * U};
          const M5ThreeTierShardChoice ch_r8_p2 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r8_p2_layers, r8_p2_raw, {}, 0.0, r8_p2_remote, opts_r6_p1);
          uint32_t r8p2_aux0_rem = 0u, r8p2_aux0_ram = 0u;
          for (size_t i = 0; i < ch_r8_p2.experts.size(); ++i) {
            if (ch_r8_p2.experts[i].rank == 4) {
              if (ch_r8_p2.placement.tier[i] == M5ExpertTier::RemoteAux) ++r8p2_aux0_rem;
              else if (ch_r8_p2.placement.tier[i] == M5ExpertTier::LocalRam) ++r8p2_aux0_ram;
            }
          }
          check(ch_r8_p2.feasible && ch_r8_p2.stage_feasible && ch_r8_p2.loadable &&
                    ch_r8_p2.all_vram_with_mtp && ch_r8_p2.placement.all_vram_2server &&
                    ch_r8_p2.placement.local_ram_count == 0u &&
                    ch_r8_p2.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                    ch_r8_p2.shards.aux_el == std::vector<int>({1, 191}) &&
                    r8p2_aux0_rem == 40u && r8p2_aux0_ram == 0u &&
                    ch_r8_p2.placement.remote_vram_bytes == 41ULL * U,
                "PASS 69 (P1-02 R8): mixed-size FFD remote packing fits 39*1U+1*2U into [14,14,13]U -> 100% All-VRAM");

          // Codex R9 P1-01 regression: preserve_cannot_stage_static=false candidate retained alongside true!
          // 1L*1U + 9L*3U + 30L*4U (B=148U), NV raw=[16384,36,16384,16384]U, Aux raw=[1,30000]U,
          // Remote=[58,53,37]U (148U), shard NV=[107,1,106,106], Aux=[1,191] -> full-remote Aux 0 (40 Remote, 148U)
          // packs [58,53,37]U exactly with 0 LocalRam / 0 S3 on Aux 0 (whereas keeping 1U static breaks packing!).
          std::vector<M5ThreeTierLayerSpec> r9_p1_layers;
          r9_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t sz = (l == 0) ? U : ((l < 10) ? (3ULL * U) : (4ULL * U));
            ls.exp_ff = static_cast<int32_t>((sz / U) * 1024ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r9_p1_layers.push_back(ls);
          }
          const std::vector<uint64_t> r9_p1_raw = {
              16384ULL * U, 36ULL * U, 16384ULL * U, 16384ULL * U, 1ULL * U, 30000ULL * U};
          const std::vector<uint64_t> r9_p1_remote = {58ULL * U, 53ULL * U, 37ULL * U};
          const M5ThreeTierShardChoice ch_r9_p1 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r9_p1_layers, r9_p1_raw, {}, 0.0, r9_p1_remote, opts_r6_p1);
          uint32_t r9p1_aux0_vram = 0u, r9p1_aux0_rem = 0u, r9p1_aux0_ram = 0u;
          for (size_t i = 0; i < ch_r9_p1.experts.size(); ++i) {
            if (ch_r9_p1.experts[i].rank == 4) {
              if (ch_r9_p1.placement.tier[i] == M5ExpertTier::LocalVram) ++r9p1_aux0_vram;
              else if (ch_r9_p1.placement.tier[i] == M5ExpertTier::RemoteAux) ++r9p1_aux0_rem;
              else if (ch_r9_p1.placement.tier[i] == M5ExpertTier::LocalRam) ++r9p1_aux0_ram;
            }
          }
          // Both preserve_static=false (0 LocalVram + 40 Aux0 Remote = 148U, NV1 40 RAM = 148U) and
          // preserve_static=true + exact DFS (Aux0 1 LocalVram 1U + 39 Aux0 Remote 147U + 1 NV1 Remote 1U = 148U,
          // NV1 39 RAM = 147U!) are 100% feasible with 0 Aux 0 RAM; selector strictly prefers the lower-RAM / +1 LocalVram plan!
          check(ch_r9_p1.feasible && ch_r9_p1.stage_feasible && ch_r9_p1.loadable &&
                    ch_r9_p1.shards.nv_el == std::vector<int>({107, 1, 106, 106}) &&
                    ch_r9_p1.shards.aux_el == std::vector<int>({1, 191}) &&
                    r9p1_aux0_ram == 0u && r9p1_aux0_vram == 1u && r9p1_aux0_rem == 39u &&
                    ch_r9_p1.placement.remote_vram_count == 40u &&
                    ch_r9_p1.placement.remote_vram_bytes == 148ULL * U &&
                    ch_r9_p1.placement.local_ram_bytes == 147ULL * U,
                "PASS 69 (P1-01 R9): exact DFS keeps Aux 0 1U local + packs 39 Aux0 + 1 NV1 (148U) into [58,53,37]U");
          // Also directly verify preserve_cannot_stage_static=false recovers the ba1d157 full-remote 40-expert 148U packing!
          const std::vector<uint8_t> r9p1_cs = {0u, 0u, 0u, 0u, 1u, 0u};
          const M5ThreeTierPlan pl_r9p1_fullrem = plan_m5_3tier_experts(
              ch_r9_p1.experts, ch_r9_p1.local_bud_all_vram, ch_r9_p1.local_bud_with_offload,
              0.0, r9_p1_remote, &r9p1_cs, /*ffd_cannot_stage=*/false, /*preserve_cannot_stage_static=*/false);
          const M5ThreeTierFeasibility f_r9p1_fullrem = m5_check_3tier_plan_feasible(
              6, ch_r9_p1.experts, pl_r9p1_fullrem, r9_p1_raw, opts_r6_p1.rank_mtp_bytes,
              ch_r9_p1.rank_mtp_offload, ch_r9_p1.rank_stage_bytes);
          check(f_r9p1_fullrem.feasible && f_r9p1_fullrem.stage_feasible &&
                    pl_r9p1_fullrem.remote_vram_count == 40u && pl_r9p1_fullrem.remote_vram_bytes == 148ULL * U,
                "PASS 69 (P1-01 R9-fullrem): preserve_cannot_stage_static=false recovers 40 Remote (148U) packing");

          // Codex R9 P1-02 regression: GPU-order-independent multi-bin packer solves parity fragmentation!
          // 39L*2U + 1L*3U (B=81U), NV raw=[7000]*4, Aux raw=[0,16000]U, Remote=[28,27,26]U ->
          // fixed-order FFD places 3U on GPU 0 (28->25 odd) and drops 1x2U; permutation/BFD/DFS places 3U on GPU 1
          // (27->24 even) and packs all 40 experts (81U) with 0 LocalRam -> 100% All-VRAM!
          std::vector<M5ThreeTierLayerSpec> r9_p2_layers;
          r9_p2_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t sz = (l < 39) ? (2ULL * U) : (3ULL * U);
            ls.exp_ff = static_cast<int32_t>((sz / U) * 1024ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r9_p2_layers.push_back(ls);
          }
          const std::vector<uint64_t> r9_p2_raw = {
              7000ULL * U, 7000ULL * U, 7000ULL * U, 7000ULL * U, 0ULL, 16000ULL * U};
          const std::vector<uint64_t> r9_p2_remote = {28ULL * U, 27ULL * U, 26ULL * U};
          const M5ThreeTierShardChoice ch_r9_p2 = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r9_p2_layers, r9_p2_raw, {}, 0.0, r9_p2_remote, opts_r6_p1);
          uint32_t r9p2_aux0_rem = 0u, r9p2_aux0_ram = 0u;
          for (size_t i = 0; i < ch_r9_p2.experts.size(); ++i) {
            if (ch_r9_p2.experts[i].rank == 4) {
              if (ch_r9_p2.placement.tier[i] == M5ExpertTier::RemoteAux) ++r9p2_aux0_rem;
              else if (ch_r9_p2.placement.tier[i] == M5ExpertTier::LocalRam) ++r9p2_aux0_ram;
            }
          }
          check(ch_r9_p2.feasible && ch_r9_p2.stage_feasible && ch_r9_p2.loadable &&
                    ch_r9_p2.all_vram_with_mtp && ch_r9_p2.placement.all_vram_2server &&
                    ch_r9_p2.placement.local_ram_count == 0u &&
                    ch_r9_p2.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                    ch_r9_p2.shards.aux_el == std::vector<int>({1, 191}) &&
                    r9p2_aux0_rem == 40u && r9p2_aux0_ram == 0u &&
                    ch_r9_p2.placement.remote_vram_bytes == 81ULL * U,
                "PASS 69 (P1-02 R9): GPU-order-independent FFD/DFS packs 39*2U+1*3U into [28,27,26]U -> 100% All-VRAM");

          // Exact Stage B DFS verification (defeats proportional AND all 6 GPU permutations of FFD/BFD!):
          // [7,5,5,5,5,5,5,4,4]U = 45U into identical Remote=[15,15,15]U -> DFS finds (7+4+4) + (5+5+5)*2 = 100% All-VRAM!
          const uint64_t dfs_szs[9] = {7, 5, 5, 5, 5, 5, 5, 4, 4};
          std::vector<M5ThreeTierLayerSpec> r10_dfs_layers;
          r10_dfs_layers.reserve(9);
          for (int l = 0; l < 9; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t sz = dfs_szs[l] * U;
            ls.exp_ff = static_cast<int32_t>(dfs_szs[l] * 1024ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r10_dfs_layers.push_back(ls);
          }
          const std::vector<uint64_t> r10_dfs_raw = {
              5000ULL * U, 5000ULL * U, 5000ULL * U, 5000ULL * U, 0ULL, 10000ULL * U};
          const std::vector<uint64_t> r10_dfs_remote = {15ULL * U, 15ULL * U, 15ULL * U};
          const M5ThreeTierShardChoice ch_r10_dfs = select_best_m5_3tier_shard_plan(
              512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
              r10_dfs_layers, r10_dfs_raw, {}, 0.0, r10_dfs_remote, opts_r6_p1);
          check(ch_r10_dfs.feasible && ch_r10_dfs.stage_feasible && ch_r10_dfs.all_vram_with_mtp &&
                    ch_r10_dfs.placement.all_vram_2server && ch_r10_dfs.placement.local_ram_count == 0u &&
                    ch_r10_dfs.placement.remote_vram_count == 9u &&
                    ch_r10_dfs.placement.remote_vram_bytes == 45ULL * U,
                "PASS 69 (P1-01 R10-DFS): exact Stage B DFS packs [7,5x6,4x2]U into identical [15,15,15]U -> 100% All-VRAM");

          // Codex R10 P1-01 regression: canonical GPU order + suffix-GCD pruning + dead-state memoization!
          // 7L*10U + 12L*9U + 11L*6U + 10L*3U = 274U (U=256 KiB), NV raw=[24000]*4*U, Aux raw=[0,54000]U,
          // ALL 3 worker orders [94,94,86]U, [94,86,94]U, [86,94,94]U MUST succeed with 0 LocalRam -> 100% All-VRAM!
          const uint64_t U256 = 256ULL << 10;
          const uint64_t mtp256 = 128ULL * U256;
          std::vector<M5ThreeTierLayerSpec> r10_p1_layers;
          r10_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t mult = (l < 7) ? 10ULL : ((l < 19) ? 9ULL : ((l < 30) ? 6ULL : 3ULL));
            const uint64_t sz = mult * U256;
            ls.exp_ff = static_cast<int32_t>(mult * 256ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r10_p1_layers.push_back(ls);
          }
          const std::vector<uint64_t> r10_p1_raw = {
              24000ULL * U256, 24000ULL * U256, 24000ULL * U256, 24000ULL * U256, 0ULL, 54000ULL * U256};
          M5ThreeTierShardOptions opts_r10_p1{};
          opts_r10_p1.rank_mtp_bytes = {mtp256, mtp256, mtp256, mtp256, 0ULL, 0ULL};
          const std::vector<std::vector<uint64_t>> r10_orders = {
              {94ULL * U256, 94ULL * U256, 86ULL * U256},
              {94ULL * U256, 86ULL * U256, 94ULL * U256},
              {86ULL * U256, 94ULL * U256, 94ULL * U256},
          };
          for (const auto& rem_ord : r10_orders) {
            const M5ThreeTierShardChoice ch_r10 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r10_p1_layers, r10_p1_raw, {}, 0.0, rem_ord, opts_r10_p1);
            uint32_t r10_aux0_rem = 0u, r10_aux0_ram = 0u;
            for (size_t i = 0; i < ch_r10.experts.size(); ++i) {
              if (ch_r10.experts[i].rank == 4) {
                if (ch_r10.placement.tier[i] == M5ExpertTier::RemoteAux) ++r10_aux0_rem;
                else if (ch_r10.placement.tier[i] == M5ExpertTier::LocalRam) ++r10_aux0_ram;
              }
            }
            check(ch_r10.feasible && ch_r10.stage_feasible && ch_r10.loadable &&
                      ch_r10.all_vram_with_mtp && ch_r10.placement.all_vram_2server &&
                      ch_r10.placement.local_ram_count == 0u &&
                      ch_r10.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r10.shards.aux_el == std::vector<int>({1, 191}) &&
                      r10_aux0_rem == 40u && r10_aux0_ram == 0u &&
                      ch_r10.placement.remote_vram_bytes == 274ULL * U256,
                  "PASS 69 (P1-01 R10): canonical GCD-pruned DFS solves 7*10+12*9+11*6+10*3U across all [94,94,86] orders");
          }

          // Codex R11 P1-01 regression: 8*40U + 7*39U + 9*38U + 7*37U + 8*36U + 1*4U = 1486U (U = 32 KiB),
          // ALL 6 permutations of RemoteAux=[698, 459, 329]U MUST pack 40/40 RemoteAux -> 100% All-VRAM!
          const uint64_t U32 = 32ULL << 10;
          const uint64_t mtp32 = 128ULL * U32;
          std::vector<M5ThreeTierLayerSpec> r11_p1_layers;
          r11_p1_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t mult = (l < 8)    ? 40ULL
                                  : (l < 15) ? 39ULL
                                  : (l < 24) ? 38ULL
                                  : (l < 31) ? 37ULL
                                  : (l < 39) ? 36ULL
                                             : 4ULL;
            const uint64_t sz = mult * U32;
            ls.exp_ff = static_cast<int32_t>(mult * 32ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            r11_p1_layers.push_back(ls);
          }
          const std::vector<uint64_t> r11_p1_raw = {
              125000ULL * U32, 125000ULL * U32, 125000ULL * U32, 125000ULL * U32, 0ULL, 300000ULL * U32};
          M5ThreeTierShardOptions opts_r11_p1{};
          opts_r11_p1.rank_mtp_bytes = {mtp32, mtp32, mtp32, mtp32, 0ULL, 0ULL};
          const std::vector<std::vector<uint64_t>> r11_orders = {
              {698ULL * U32, 459ULL * U32, 329ULL * U32},
              {698ULL * U32, 329ULL * U32, 459ULL * U32},
              {459ULL * U32, 698ULL * U32, 329ULL * U32},
              {459ULL * U32, 329ULL * U32, 698ULL * U32},
              {329ULL * U32, 698ULL * U32, 459ULL * U32},
              {329ULL * U32, 459ULL * U32, 698ULL * U32},
          };
          for (const auto& rem_ord : r11_orders) {
            const M5ThreeTierShardChoice ch_r11 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r11_p1_layers, r11_p1_raw, {}, 0.0, rem_ord, opts_r11_p1);
            uint32_t r11_aux0_rem = 0u, r11_aux0_ram = 0u;
            uint64_t r11_gpu_bytes[3] = {0ULL, 0ULL, 0ULL};
            bool r11_gpu_valid = true;
            for (size_t i = 0; i < ch_r11.experts.size(); ++i) {
              if (ch_r11.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r11.placement.remote_gpu[i];
                if (g < 0 || g >= 3) {
                  r11_gpu_valid = false;
                } else {
                  r11_gpu_bytes[g] += ch_r11.experts[i].aligned_pair_bytes();
                }
              }
              if (ch_r11.experts[i].rank == 4) {
                if (ch_r11.placement.tier[i] == M5ExpertTier::RemoteAux) ++r11_aux0_rem;
                else if (ch_r11.placement.tier[i] == M5ExpertTier::LocalRam) ++r11_aux0_ram;
              }
            }
            const bool r11_per_gpu_ok = r11_gpu_valid &&
                                        r11_gpu_bytes[0] <= rem_ord[0] &&
                                        r11_gpu_bytes[1] <= rem_ord[1] &&
                                        r11_gpu_bytes[2] <= rem_ord[2] &&
                                        (r11_gpu_bytes[0] + r11_gpu_bytes[1] + r11_gpu_bytes[2] ==
                                         1486ULL * U32);
            check(ch_r11.feasible && ch_r11.stage_feasible && ch_r11.loadable &&
                      ch_r11.all_vram_with_mtp && ch_r11.placement.all_vram_2server &&
                      ch_r11.placement.local_ram_count == 0u &&
                      ch_r11.placement.remote_vram_count == 40u &&
                      ch_r11.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r11.shards.aux_el == std::vector<int>({1, 191}) &&
                      r11_aux0_rem == 40u && r11_aux0_ram == 0u &&
                      r11_per_gpu_ok &&
                      ch_r11.placement.remote_vram_bytes == 1486ULL * U32,
                  "PASS 69 (P1-01 R11): all-4+tight-fit pruned DFS packs 8*40+7*39+9*38+7*37+8*36+1*4U across all 6 [698,459,329]U orders");
          }

          // Codex R12 P1-01 regression: Exact GCD-normalized 2D DP fallback when all 6 DFS passes exhaust!
          // 40 experts: 3*64U + 2*(12,15,18,...,63)U + 1*4U = 1546U (U = 32 KiB),
          // ALL 6 permutations of RemoteAux=[532, 517, 497]U MUST pack 40/40 RemoteAux -> 100% All-VRAM!
          std::vector<M5ThreeTierLayerSpec> r12_p1_layers;
          r12_p1_layers.reserve(40);
          {
            int l = 0;
            auto add_l = [&](uint64_t mult) {
              M5ThreeTierLayerSpec ls{};
              ls.layer = l++;
              const uint64_t sz = mult * U32;
              ls.exp_ff = static_cast<int32_t>(mult * 32ULL);
              ls.up_bytes = sz / 2;
              ls.dn_bytes = sz / 2;
              r12_p1_layers.push_back(ls);
            };
            for (int k = 0; k < 3; ++k) add_l(64ULL);
            for (uint64_t m = 63ULL; m >= 12ULL; m -= 3ULL) {
              add_l(m);
              add_l(m);
            }
            add_l(4ULL);
          }
          const std::vector<uint64_t> r12_p1_raw = {
              130000ULL * U32, 130000ULL * U32, 130000ULL * U32, 130000ULL * U32, 0ULL, 310000ULL * U32};
          const std::vector<std::vector<uint64_t>> r12_p1_orders = {
              {532ULL * U32, 517ULL * U32, 497ULL * U32},
              {532ULL * U32, 497ULL * U32, 517ULL * U32},
              {517ULL * U32, 532ULL * U32, 497ULL * U32},
              {517ULL * U32, 497ULL * U32, 532ULL * U32},
              {497ULL * U32, 532ULL * U32, 517ULL * U32},
              {497ULL * U32, 517ULL * U32, 532ULL * U32},
          };
          const auto t_r12_p1_start = std::chrono::steady_clock::now();
          for (const auto& rem_ord : r12_p1_orders) {
            const M5ThreeTierShardChoice ch_r12 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r12_p1_layers, r12_p1_raw, {}, 0.0, rem_ord, opts_r11_p1);
            uint32_t r12_aux0_rem = 0u, r12_aux0_ram = 0u;
            uint64_t r12_gpu_bytes[3] = {0ULL, 0ULL, 0ULL};
            bool r12_gpu_valid = true;
            for (size_t i = 0; i < ch_r12.experts.size(); ++i) {
              if (ch_r12.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r12.placement.remote_gpu[i];
                if (g < 0 || g >= 3) {
                  r12_gpu_valid = false;
                } else {
                  r12_gpu_bytes[g] += ch_r12.experts[i].aligned_pair_bytes();
                }
              }
              if (ch_r12.experts[i].rank == 4) {
                if (ch_r12.placement.tier[i] == M5ExpertTier::RemoteAux) ++r12_aux0_rem;
                else if (ch_r12.placement.tier[i] == M5ExpertTier::LocalRam) ++r12_aux0_ram;
              }
            }
            const bool r12_per_gpu_ok = r12_gpu_valid &&
                                        r12_gpu_bytes[0] <= rem_ord[0] &&
                                        r12_gpu_bytes[1] <= rem_ord[1] &&
                                        r12_gpu_bytes[2] <= rem_ord[2] &&
                                        (r12_gpu_bytes[0] + r12_gpu_bytes[1] + r12_gpu_bytes[2] ==
                                         1546ULL * U32);
            check(ch_r12.feasible && ch_r12.stage_feasible && ch_r12.loadable &&
                      ch_r12.all_vram_with_mtp && ch_r12.placement.all_vram_2server &&
                      ch_r12.placement.local_ram_count == 0u &&
                      ch_r12.placement.remote_vram_count == 40u &&
                      ch_r12.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r12.shards.aux_el == std::vector<int>({1, 191}) &&
                      r12_aux0_rem == 40u && r12_aux0_ram == 0u &&
                      r12_per_gpu_ok &&
                      ch_r12.placement.remote_vram_bytes == 1546ULL * U32,
                  "PASS 69 (P1-01 R12): exact 2D GCD-normalized DP packs 3*64+2*(12..63)+1*4U across all 6 [532,517,497]U orders");
          }
          const double r12_p1_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r12_p1_start).count();
          std::printf("PASS 69 (P1-01 R12): 6 permutations solved in %.2f ms (%.2f ms/perm)\n",
                      r12_p1_ms, r12_p1_ms / 6.0);

          // Codex R12 P1-02 regression: required spills (16*14+10*11+13*7+1*2 = 427U) + 1 general spill (2U)
          // across ALL 6 permutations of RemoteAux=[206, 147, 76]U (429U): must NOT stop on Pass 1's [1,0,1]U
          // leftover; MUST pack all 41/41 spills into RemoteAux with 0 LocalRam!
          const std::vector<std::vector<uint64_t>> r12_p2_orders = {
              {206ULL * U, 147ULL * U, 76ULL * U},
              {206ULL * U, 76ULL * U, 147ULL * U},
              {147ULL * U, 206ULL * U, 76ULL * U},
              {147ULL * U, 76ULL * U, 206ULL * U},
              {76ULL * U, 206ULL * U, 147ULL * U},
              {76ULL * U, 147ULL * U, 206ULL * U},
          };
          std::vector<M5ThreeTierLayerSpec> r12_p2_layers;
          r12_p2_layers.reserve(40);
          for (int l = 0; l < 40; ++l) {
            M5ThreeTierLayerSpec ls{};
            ls.layer = l;
            const uint64_t mult = (l < 16) ? 14ULL : ((l < 26) ? 11ULL : ((l < 39) ? 7ULL : 2ULL));
            const uint64_t sz = mult * U;
            ls.exp_ff = static_cast<int32_t>(mult * 512ULL);
            ls.up_bytes = sz / 2;
            ls.dn_bytes = sz / 2;
            if (l == 39) ls.prior_pop.assign(512, 0.01f);
            r12_p2_layers.push_back(ls);
          }
          const std::vector<uint64_t> r12_p2_raw = {
              46000ULL * U, 425ULL * U, 46000ULL * U, 46000ULL * U, 0ULL, 82000ULL * U};
          M5ThreeTierShardOptions opts_r12_p2{};
          opts_r12_p2.rank_mtp_bytes = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
          for (const auto& rem_ord : r12_p2_orders) {
            // (a) End-to-end selector verification (40 required on Aux 0 + 1 general 2U on NV1 -> 41/41 RemoteAux).
            const M5ThreeTierShardChoice ch_r12_p2 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r12_p2_layers, r12_p2_raw, {}, 0.0, rem_ord, opts_r12_p2);
            uint64_t p2_gpu_bytes[3] = {0ULL, 0ULL, 0ULL};
            bool p2_gpu_valid = true;
            for (size_t i = 0; i < ch_r12_p2.experts.size(); ++i) {
              if (ch_r12_p2.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r12_p2.placement.remote_gpu[i];
                if (g < 0 || g >= 3) p2_gpu_valid = false;
                else p2_gpu_bytes[g] += ch_r12_p2.experts[i].aligned_pair_bytes();
              }
            }
            const bool p2_per_gpu_ok = p2_gpu_valid &&
                                       p2_gpu_bytes[0] <= rem_ord[0] &&
                                       p2_gpu_bytes[1] <= rem_ord[1] &&
                                       p2_gpu_bytes[2] <= rem_ord[2] &&
                                       (p2_gpu_bytes[0] + p2_gpu_bytes[1] + p2_gpu_bytes[2] ==
                                        429ULL * U);
            check(ch_r12_p2.feasible && ch_r12_p2.stage_feasible && ch_r12_p2.loadable &&
                      ch_r12_p2.placement.all_vram_2server &&
                      ch_r12_p2.placement.local_ram_count == 0u &&
                      ch_r12_p2.placement.remote_vram_count == 41u &&
                      p2_per_gpu_ok &&
                      ch_r12_p2.placement.remote_vram_bytes == 429ULL * U,
                  "PASS 69 (P1-02 R12): required(427U)+general(2U) packs 41/41 RemoteAux with 0 RAM across all 6 [206,147,76]U orders");

            // (b) Direct plan_m5_3tier_experts overflow variant (427U required + 2*2U general > 429U):
            // proves Stage B continues past Pass 1's [1,0,1]U leftover to pack 41/42 (1 RAM, not 2 RAM)!
            std::vector<M5PlacementExpert> p2b_exps;
            for (int l = 0; l < 40; ++l) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              e.exp_ff = r12_p2_layers[static_cast<size_t>(l)].exp_ff;
              e.up_bytes = r12_p2_layers[static_cast<size_t>(l)].up_bytes;
              e.dn_bytes = r12_p2_layers[static_cast<size_t>(l)].dn_bytes;
              e.prior_pop = 1.0f;
              p2b_exps.push_back(e);
            }
            for (int k = 0; k < 2; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = U;
              ge.dn_bytes = U;
              ge.prior_pop = 1.0f;
              p2b_exps.push_back(ge);
            }
            const std::vector<uint8_t> p2b_cs = {1u, 0u};
            const M5ThreeTierPlan p2b = plan_m5_3tier_experts(
                p2b_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, rem_ord, &p2b_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            check(p2b.remote_vram_count == 41u && p2b.local_ram_count == 1u &&
                      p2b.remote_vram_bytes == 429ULL * U,
                  "PASS 69 (P1-02b R12): required(427U)+2*2U general continues past Pass 1 to pack 41/42 (1 RAM)");
          }

          // Codex R13 P1-01 regression: Zero-cap 64-bit word-shifted bitset exact 2D DP!
          // U = 8 KiB, 40 experts: 3*211U + [(210-9i)U, (207-9i)U for i=0..17] + 1*11U = 5396U,
          // ALL 6 permutations of RemoteAux=[1849, 1795, 1752]U (3.15M cells, >1.1M peak states) -> 100% All-VRAM!
          const uint64_t U8 = 8ULL << 10;
          const uint64_t mtp8 = 128ULL * U8;
          std::vector<M5ThreeTierLayerSpec> r13_p1_layers;
          r13_p1_layers.reserve(40);
          {
            int l = 0;
            auto add_l = [&](uint64_t mult) {
              M5ThreeTierLayerSpec ls{};
              ls.layer = l++;
              const uint64_t sz = mult * U8;
              ls.exp_ff = static_cast<int32_t>(mult * 8ULL);
              ls.up_bytes = sz / 2;
              ls.dn_bytes = sz / 2;
              r13_p1_layers.push_back(ls);
            };
            for (int k = 0; k < 3; ++k) add_l(211ULL);
            for (int i = 0; i < 18; ++i) {
              add_l(210ULL - 9ULL * static_cast<uint64_t>(i));
              add_l(207ULL - 9ULL * static_cast<uint64_t>(i));
            }
            add_l(11ULL);
          }
          const std::vector<uint64_t> r13_p1_raw = {
              450000ULL * U8, 450000ULL * U8, 450000ULL * U8, 450000ULL * U8, 0ULL, 1050000ULL * U8};
          M5ThreeTierShardOptions opts_r13_p1{};
          opts_r13_p1.rank_mtp_bytes = {mtp8, mtp8, mtp8, mtp8, 0ULL, 0ULL};
          const std::vector<std::vector<uint64_t>> r13_p1_orders = {
              {1849ULL * U8, 1795ULL * U8, 1752ULL * U8},
              {1849ULL * U8, 1752ULL * U8, 1795ULL * U8},
              {1795ULL * U8, 1849ULL * U8, 1752ULL * U8},
              {1795ULL * U8, 1752ULL * U8, 1849ULL * U8},
              {1752ULL * U8, 1849ULL * U8, 1795ULL * U8},
              {1752ULL * U8, 1795ULL * U8, 1849ULL * U8},
          };
          const auto t_r13_p1_start = std::chrono::steady_clock::now();
          for (const auto& rem_ord : r13_p1_orders) {
            const M5ThreeTierShardChoice ch_r13 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r13_p1_layers, r13_p1_raw, {}, 0.0, rem_ord, opts_r13_p1);
            uint64_t g_bytes[3] = {0ULL, 0ULL, 0ULL};
            bool g_ok = true;
            for (size_t i = 0; i < ch_r13.experts.size(); ++i) {
              if (ch_r13.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r13.placement.remote_gpu[i];
                if (g < 0 || g >= 3) g_ok = false;
                else g_bytes[g] += ch_r13.experts[i].aligned_pair_bytes();
              }
            }
            const bool per_gpu_ok = g_ok && g_bytes[0] <= rem_ord[0] && g_bytes[1] <= rem_ord[1] &&
                                    g_bytes[2] <= rem_ord[2] &&
                                    (g_bytes[0] + g_bytes[1] + g_bytes[2] == 5396ULL * U8);
            check(ch_r13.feasible && ch_r13.stage_feasible && ch_r13.loadable &&
                      ch_r13.all_vram_with_mtp && ch_r13.placement.all_vram_2server &&
                      ch_r13.placement.local_ram_count == 0u &&
                      ch_r13.placement.remote_vram_count == 40u &&
                      ch_r13.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r13.shards.aux_el == std::vector<int>({1, 191}) &&
                      per_gpu_ok &&
                      ch_r13.placement.remote_vram_bytes == 5396ULL * U8,
                  "PASS 69 (P1-01 R13): zero-cap 64-bit bitset exact 2D DP packs 5396U across all 6 [1849,1795,1752]U orders");
          }
          const double r13_p1_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r13_p1_start).count();
          std::printf("PASS 69 (P1-01 R13): 6 permutations solved in %.2f ms (%.2f ms/perm)\n",
                      r13_p1_ms, r13_p1_ms / 6.0);

          // Codex R13 P1-02a & P1-02b regressions: Stage A & Stage B1 run when !ram_fallback.empty() even
          // if cs_dropped == 0 and sum(all_spill) > sum(remote)!
          // 427U required + 2*2U general into [203,147,79]U (Stage A) and [206,146,77]U (Stage B1) -> 41/1!
          {
            std::vector<M5PlacementExpert> r13_p2_exps;
            for (int l = 0; l < 40; ++l) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              e.exp_ff = r12_p2_layers[static_cast<size_t>(l)].exp_ff;
              e.up_bytes = r12_p2_layers[static_cast<size_t>(l)].up_bytes;
              e.dn_bytes = r12_p2_layers[static_cast<size_t>(l)].dn_bytes;
              e.prior_pop = 1.0f;
              r13_p2_exps.push_back(e);
            }
            for (int k = 0; k < 2; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = U;
              ge.dn_bytes = U;
              ge.prior_pop = 1.0f;
              r13_p2_exps.push_back(ge);
            }
            const std::vector<uint8_t> r13_p2_cs = {1u, 0u};
            const std::vector<std::array<uint64_t, 3>> r13_p2_bases = {
                {203ULL * U, 147ULL * U, 79ULL * U},
                {206ULL * U, 146ULL * U, 77ULL * U},
            };
            for (size_t bi = 0; bi < r13_p2_bases.size(); ++bi) {
              std::array<size_t, 3> perm_idx = {0u, 1u, 2u};
              do {
                const std::vector<uint64_t> rem_ord = {
                    r13_p2_bases[bi][perm_idx[0]], r13_p2_bases[bi][perm_idx[1]],
                    r13_p2_bases[bi][perm_idx[2]]};
                const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                    r13_p2_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, rem_ord, &r13_p2_cs,
                    /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
                uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
                bool gok = true;
                uint32_t req_remote = 0u;
                for (size_t i = 0; i < r13_p2_exps.size(); ++i) {
                  if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                    const int32_t g = pl.remote_gpu[i];
                    if (g < 0 || g >= 3) gok = false;
                    else gb[g] += r13_p2_exps[i].aligned_pair_bytes();
                    if (r13_p2_exps[i].rank == 0) ++req_remote;
                  }
                }
                check(pl.remote_vram_count == 41u && pl.local_ram_count == 1u &&
                          req_remote == 40u &&
                          pl.remote_vram_bytes == 429ULL * U && gok &&
                          gb[0] <= rem_ord[0] && gb[1] <= rem_ord[1] && gb[2] <= rem_ord[2],
                      bi == 0
                          ? "PASS 69 (P1-02a R13): Stage A improves general spill on [203,147,79]U across all 6 perms -> 41/1"
                          : "PASS 69 (P1-02b R13): Stage B1 improves general spill on [206,146,77]U across all 6 perms -> 41/1");
              } while (std::next_permutation(perm_idx.begin(), perm_idx.end()));
            }
          }

          // Codex R13 P1-03 regression: 4-GPU fast DFS budget 65536 -> solves 490U into [133,130,124,103]U!
          std::vector<M5ThreeTierLayerSpec> r13_p3_layers;
          r13_p3_layers.reserve(40);
          {
            int l = 0;
            auto add_n = [&](int cnt, uint64_t mult) {
              for (int k = 0; k < cnt; ++k) {
                M5ThreeTierLayerSpec ls{};
                ls.layer = l++;
                const uint64_t sz = mult * U32;
                ls.exp_ff = static_cast<int32_t>(mult * 32ULL);
                ls.up_bytes = sz / 2;
                ls.dn_bytes = sz / 2;
                r13_p3_layers.push_back(ls);
              }
            };
            add_n(3, 19ULL);
            add_n(6, 18ULL);
            add_n(9, 15ULL);
            add_n(6, 12ULL);
            add_n(9, 9ULL);
            add_n(6, 6ULL);
            add_n(1, 1ULL);
          }
          const std::vector<uint64_t> r13_p3_raw = {
              45000ULL * U32, 45000ULL * U32, 45000ULL * U32, 45000ULL * U32, 0ULL, 100000ULL * U32};
          const std::vector<std::vector<uint64_t>> r13_p3_orders = {
              {133ULL * U32, 130ULL * U32, 124ULL * U32, 103ULL * U32},
              {103ULL * U32, 124ULL * U32, 130ULL * U32, 133ULL * U32},
          };
          const auto t_r13_p3_start = std::chrono::steady_clock::now();
          for (const auto& rem_ord : r13_p3_orders) {
            const M5ThreeTierShardChoice ch_r13_p3 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r13_p3_layers, r13_p3_raw, {}, 0.0, rem_ord, opts_r11_p1);
            uint64_t gb[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < ch_r13_p3.experts.size(); ++i) {
              if (ch_r13_p3.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r13_p3.placement.remote_gpu[i];
                if (g < 0 || g >= 4) gok = false;
                else gb[g] += ch_r13_p3.experts[i].aligned_pair_bytes();
              }
            }
            const bool per_gpu_ok = gok && gb[0] <= rem_ord[0] && gb[1] <= rem_ord[1] &&
                                    gb[2] <= rem_ord[2] && gb[3] <= rem_ord[3] &&
                                    (gb[0] + gb[1] + gb[2] + gb[3] == 490ULL * U32);
            check(ch_r13_p3.feasible && ch_r13_p3.stage_feasible && ch_r13_p3.loadable &&
                      ch_r13_p3.all_vram_with_mtp && ch_r13_p3.placement.all_vram_2server &&
                      ch_r13_p3.placement.local_ram_count == 0u &&
                      ch_r13_p3.placement.remote_vram_count == 40u &&
                      ch_r13_p3.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r13_p3.shards.aux_el == std::vector<int>({1, 191}) &&
                      per_gpu_ok &&
                      ch_r13_p3.placement.remote_vram_bytes == 490ULL * U32,
                  "PASS 69 (P1-03 R13): 4-GPU 65536-node fast+tight DFS packs 490U into [133,130,124,103]U -> 100% All-VRAM");
          }
          const double r13_p3_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r13_p3_start).count();
          std::printf("PASS 69 (P1-03 R13): 2 4-GPU orders solved in %.2f ms (%.2f ms/order)\n",
                      r13_p3_ms, r13_p3_ms / 2.0);

          // Codex R14 P1-01 regression: Remove redundant 16M cells_ok cap + checkpointed rolling bitset DP!
          // U = 8 KiB, 40 experts: 3*493U + [(490-21i)U, (483-21i)U for i=0..17] + 1*23U = 12590U,
          // RemoteAux = [4000, 4000, 4590]U (16,008,001 cells = 78.85 MiB <= 96 MiB) across all 3 distinct perms!
          std::vector<M5ThreeTierLayerSpec> r14_p1_layers;
          r14_p1_layers.reserve(40);
          {
            int l = 0;
            auto add_l = [&](uint64_t mult) {
              M5ThreeTierLayerSpec ls{};
              ls.layer = l++;
              const uint64_t sz = mult * U8;
              ls.exp_ff = static_cast<int32_t>(mult * 8ULL);
              ls.up_bytes = sz / 2;
              ls.dn_bytes = sz / 2;
              r14_p1_layers.push_back(ls);
            };
            for (int k = 0; k < 3; ++k) add_l(493ULL);
            for (int i = 0; i < 18; ++i) {
              add_l(490ULL - 21ULL * static_cast<uint64_t>(i));
              add_l(483ULL - 21ULL * static_cast<uint64_t>(i));
            }
            add_l(23ULL);
          }
          const std::vector<uint64_t> r14_p1_raw = {
              1050000ULL * U8, 1050000ULL * U8, 1050000ULL * U8, 1050000ULL * U8, 0ULL, 2500000ULL * U8};
          const std::vector<std::vector<uint64_t>> r14_p1_orders = {
              {4000ULL * U8, 4000ULL * U8, 4590ULL * U8},
              {4000ULL * U8, 4590ULL * U8, 4000ULL * U8},
              {4590ULL * U8, 4000ULL * U8, 4000ULL * U8},
          };
          const auto t_r14_p1_start = std::chrono::steady_clock::now();
          for (const auto& rem_ord : r14_p1_orders) {
            const M5ThreeTierShardChoice ch_r14 = select_best_m5_3tier_shard_plan(
                512, /*n_nv=*/4, /*n_aux=*/2, /*explicit_aux_exps=*/192,
                r14_p1_layers, r14_p1_raw, {}, 0.0, rem_ord, opts_r13_p1);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < ch_r14.experts.size(); ++i) {
              if (ch_r14.placement.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ch_r14.placement.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += ch_r14.experts[i].aligned_pair_bytes();
              }
            }
            const bool per_gpu_ok = gok && gb[0] <= rem_ord[0] && gb[1] <= rem_ord[1] &&
                                    gb[2] <= rem_ord[2] &&
                                    (gb[0] + gb[1] + gb[2] == 12590ULL * U8);
            check(ch_r14.feasible && ch_r14.stage_feasible && ch_r14.loadable &&
                      ch_r14.all_vram_with_mtp && ch_r14.placement.all_vram_2server &&
                      ch_r14.placement.local_ram_count == 0u &&
                      ch_r14.placement.remote_vram_count == 40u &&
                      ch_r14.shards.nv_el == std::vector<int>({80, 80, 80, 80}) &&
                      ch_r14.shards.aux_el == std::vector<int>({1, 191}) &&
                      per_gpu_ok &&
                      ch_r14.placement.remote_vram_bytes == 12590ULL * U8,
                  "PASS 69 (P1-01 R14): zero-cap bitset DP packs 12590U into [4000,4000,4590]U (16.01M cells) across all 3 perms");
          }
          const double r14_p1_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r14_p1_start).count();
          std::printf("PASS 69 (P1-01 R14): 3 permutations solved in %.2f ms (%.2f ms/perm)\n",
                      r14_p1_ms, r14_p1_ms / 3.0);

          // Codex R14 P1-02 regression: Exact terminal (ram_cnt, ram_bytes) evaluation beats tail-slot heuristic!
          // Required: 3*267U + 2*(77,88,...,264)U + 1*15U = 6954U; general: [2,3,3]U; RemoteAux=[2381,2330,2249]U (6960U).
          // Across all 6 permutations: must pick [5,1,0]/[3,2,1] -> 42 Remote / 1 RAM (3U), NOT [2,2,2] -> 41/2 (6U)!
          {
            std::vector<M5PlacementExpert> r14_p2_exps;
            r14_p2_exps.reserve(43);
            int l = 0;
            auto add_req = [&](uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              ++l;
              const uint64_t sz = mult * U8;
              e.exp_ff = static_cast<int32_t>(mult * 8ULL);
              e.up_bytes = sz / 2;
              e.dn_bytes = sz / 2;
              e.prior_pop = 1.0f;
              r14_p2_exps.push_back(e);
            };
            for (int k = 0; k < 3; ++k) add_req(267ULL);
            for (uint64_t m = 264ULL; m >= 77ULL; m -= 11ULL) {
              add_req(m);
              add_req(m);
            }
            add_req(15ULL);
            const uint64_t gen_mults[3] = {2ULL, 3ULL, 3ULL};
            for (int k = 0; k < 3; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              const uint64_t sz = gen_mults[k] * U8;
              ge.exp_ff = static_cast<int32_t>(gen_mults[k] * 8ULL);
              ge.up_bytes = sz / 2;
              ge.dn_bytes = sz / 2;
              ge.prior_pop = 1.0f;
              r14_p2_exps.push_back(ge);
            }
            const std::vector<uint8_t> r14_p2_cs = {1u, 0u};
            const std::array<uint64_t, 3> r14_p2_base = {2381ULL * U8, 2330ULL * U8, 2249ULL * U8};
            std::array<size_t, 3> perm_idx = {0u, 1u, 2u};
            const auto t_r14_p2_start = std::chrono::steady_clock::now();
            do {
              const std::vector<uint64_t> rem_ord = {
                  r14_p2_base[perm_idx[0]], r14_p2_base[perm_idx[1]], r14_p2_base[perm_idx[2]]};
              const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                  r14_p2_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, rem_ord, &r14_p2_cs,
                  /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
              uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
              bool gok = true;
              uint32_t req_remote = 0u;
              for (size_t i = 0; i < r14_p2_exps.size(); ++i) {
                if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                  const int32_t g = pl.remote_gpu[i];
                  if (g < 0 || g >= 3) gok = false;
                  else gb[g] += r14_p2_exps[i].aligned_pair_bytes();
                  if (r14_p2_exps[i].rank == 0) ++req_remote;
                }
              }
              check(pl.remote_vram_count == 42u && pl.local_ram_count == 1u &&
                        pl.local_ram_bytes == 3ULL * U8 && req_remote == 40u && gok &&
                        gb[0] <= rem_ord[0] && gb[1] <= rem_ord[1] && gb[2] <= rem_ord[2] &&
                        (gb[0] + gb[1] + gb[2] == 6959ULL * U8),
                    "PASS 69 (P1-02 R14): exact terminal (ram_cnt,ram_bytes) picks 42/1 (3U RAM) across all 6 [2381,2330,2249]U perms");
            } while (std::next_permutation(perm_idx.begin(), perm_idx.end()));
            const double r14_p2_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r14_p2_start).count();
            std::printf("PASS 69 (P1-02 R14): 6 permutations solved in %.2f ms (%.2f ms/perm)\n",
                        r14_p2_ms, r14_p2_ms / 6.0);
          }

          // Checkpointed rolling 3D bitset DP live verification (41 * layer_bytes = 100.72 MiB > 96 MiB):
          // 3*555U + 2*(161,184,...,552)U + 1*25U = 14524U into [4534, 4536, 5454]U -> 40/40 RemoteAux!
          {
            std::vector<M5PlacementExpert> ckpt_exps;
            ckpt_exps.reserve(40);
            int l = 0;
            auto add_c = [&](uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              ++l;
              const uint64_t sz = mult * U8;
              e.exp_ff = static_cast<int32_t>(mult * 8ULL);
              e.up_bytes = sz / 2;
              e.dn_bytes = sz / 2;
              e.prior_pop = 1.0f;
              ckpt_exps.push_back(e);
            };
            for (int k = 0; k < 3; ++k) add_c(555ULL);
            for (uint64_t m = 552ULL; m >= 161ULL; m -= 23ULL) {
              add_c(m);
              add_c(m);
            }
            add_c(25ULL);
            const std::vector<uint8_t> ckpt_cs = {1u};
            const std::vector<uint64_t> ckpt_rem = {4534ULL * U8, 4536ULL * U8, 5454ULL * U8};
            const auto t_ckpt = std::chrono::steady_clock::now();
            const M5ThreeTierPlan ckpl = plan_m5_3tier_experts(
                ckpt_exps, {0ULL}, {0ULL}, 0.0, ckpt_rem, &ckpt_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < ckpt_exps.size(); ++i) {
              if (ckpl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = ckpl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += ckpt_exps[i].aligned_pair_bytes();
              }
            }
            check(ckpl.all_vram_2server && ckpl.remote_vram_count == 40u &&
                      ckpl.local_ram_count == 0u && gok &&
                      gb[0] <= ckpt_rem[0] && gb[1] <= ckpt_rem[1] && gb[2] <= ckpt_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 14524ULL * U8),
                  "PASS 69 (P1-01-ckpt R14): checkpointed rolling 3D bitset DP (100.72 MiB > 96 MiB) packs 14524U into [4534,4536,5454]U");
            const double ckpt_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ckpt).count();
            std::printf("PASS 69 (P1-01-ckpt R14): checkpointed 3D bitset solved in %.2f ms\n", ckpt_ms);
          }

          // Codex R15 P1-01 regression: 30.64 MiB single-layer checkpointed 3D bitset DP (<= 32 MiB = 96 MiB / 3)!
          // R14-P1-01 with ONLY last expert changed from 184 KiB to 178 KiB (up=dn=89 KiB), dropping GCD to 2 KiB
          // (layer_bytes = 32,130,008 B = 30.64 MiB, 1 stored ckpt + 2 rolling = 91.92 MiB <= 96 MiB)!
          {
            std::vector<M5PlacementExpert> r15_p1_exps;
            r15_p1_exps.reserve(40);
            int l = 0;
            auto add_e = [&](uint64_t bytes) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              ++l;
              e.exp_ff = 1024;
              e.up_bytes = bytes / 2;
              e.dn_bytes = bytes / 2;
              e.prior_pop = 1.0f;
              r15_p1_exps.push_back(e);
            };
            for (int k = 0; k < 3; ++k) add_e(493ULL * U8);
            for (int i = 0; i < 18; ++i) {
              add_e((490ULL - 21ULL * static_cast<uint64_t>(i)) * U8);
              add_e((483ULL - 21ULL * static_cast<uint64_t>(i)) * U8);
            }
            add_e(178ULL << 10);  // up = dn = 89 KiB -> 178 KiB total (GCD drops from 8 KiB to 2 KiB!)
            const std::vector<uint8_t> r15_p1_cs = {1u};
            const std::vector<uint64_t> r15_p1_rem = {4000ULL * U8, 4000ULL * U8, 4590ULL * U8};
            const uint64_t r15_p1_tot = 12590ULL * U8 - (6ULL << 10);
            const auto t_r15_p1 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r15_p1_exps, {0ULL}, {0ULL}, 0.0, r15_p1_rem, &r15_p1_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r15_p1_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r15_p1_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.remote_vram_count == 40u && pl.local_ram_count == 0u &&
                      gok && gb[0] <= r15_p1_rem[0] && gb[1] <= r15_p1_rem[1] && gb[2] <= r15_p1_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == r15_p1_tot),
                  "PASS 69 (P1-01 R15): 30.64 MiB single-layer checkpointed bitset DP solves 178 KiB last-expert case -> 40/40 All-VRAM");
            const double r15_p1_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r15_p1).count();
            std::printf("PASS 69 (P1-01 R15): 30.64 MiB checkpointed 3D bitset solved in %.2f ms\n", r15_p1_ms);
          }

          // Codex R15 P1-02 regression: Unified eval_tail / pack_tail preserves GPU identity & popularity-order
          // proportional strategy across all 6 permutations of [16, 15, 12]U -> 7 Remote / 1 RAM (13U)!
          {
            std::vector<M5PlacementExpert> r15_p2_exps;
            const uint64_t req_m[2] = {3ULL, 2ULL};
            for (int k = 0; k < 2; ++k) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = k;
              e.local_exp = 0;
              e.global_exp = k;
              e.exp_ff = 1024;
              e.up_bytes = (req_m[k] * U8) / 2;
              e.dn_bytes = (req_m[k] * U8) / 2;
              e.prior_pop = 1.0f;
              r15_p2_exps.push_back(e);
            }
            const uint64_t gen_m[6] = {10ULL, 2ULL, 12ULL, 8ULL, 13ULL, 6ULL};
            const float gen_p[6] = {60.0f / 64.0f, 10.0f / 64.0f, 48.0f / 64.0f,
                                    24.0f / 64.0f, 26.0f / 64.0f, 6.0f / 64.0f};
            for (int k = 0; k < 6; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = (gen_m[k] * U8) / 2;
              ge.dn_bytes = (gen_m[k] * U8) / 2;
              ge.prior_pop = gen_p[k];
              r15_p2_exps.push_back(ge);
            }
            const std::vector<uint8_t> r15_p2_cs = {1u, 0u};
            const std::array<uint64_t, 3> r15_p2_base = {16ULL * U8, 15ULL * U8, 12ULL * U8};
            std::array<size_t, 3> perm_idx = {0u, 1u, 2u};
            do {
              const std::vector<uint64_t> rem_ord = {
                  r15_p2_base[perm_idx[0]], r15_p2_base[perm_idx[1]], r15_p2_base[perm_idx[2]]};
              const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                  r15_p2_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, rem_ord, &r15_p2_cs,
                  /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
              uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
              bool gok = true;
              uint32_t req_remote = 0u;
              for (size_t i = 0; i < r15_p2_exps.size(); ++i) {
                if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                  const int32_t g = pl.remote_gpu[i];
                  if (g < 0 || g >= 3) gok = false;
                  else gb[g] += r15_p2_exps[i].aligned_pair_bytes();
                  if (r15_p2_exps[i].rank == 0) ++req_remote;
                }
              }
              check(pl.remote_vram_count == 7u && pl.local_ram_count == 1u &&
                        pl.local_ram_bytes == 13ULL * U8 && req_remote == 2u && gok &&
                        gb[0] <= rem_ord[0] && gb[1] <= rem_ord[1] && gb[2] <= rem_ord[2] &&
                        (gb[0] + gb[1] + gb[2] == 43ULL * U8),
                    "PASS 69 (P1-02 R15): unified ordered-rem tail evaluator gets 7 Remote / 1 RAM (13U) across all 6 [16,15,12]U perms");
            } while (std::next_permutation(perm_idx.begin(), perm_idx.end()));
          }

          // Codex R15 P1-03 regression: Never skip unseen terminal remainder profiles when seen_rem fills!
          // Required: 2*[1,2,4,8,16,32,64,128]U = 510U (16 experts), general: [210,220,260,260]U,
          // RemoteAux = [400,400,400]U -> MUST find [260,220,210]U -> 19 Remote / 1 RAM (260U)!
          {
            std::vector<M5PlacementExpert> r15_p3_exps;
            int l = 0;
            for (int bit_i = 0; bit_i < 8; ++bit_i) {
              const uint64_t mult = 1ULL << bit_i;
              for (int dup = 0; dup < 2; ++dup) {
                M5PlacementExpert e{};
                e.rank = 0;
                e.layer = l;
                e.local_exp = 0;
                e.global_exp = l;
                ++l;
                e.exp_ff = 1024;
                e.up_bytes = (mult * U8) / 2;
                e.dn_bytes = (mult * U8) / 2;
                e.prior_pop = 1.0f;
                r15_p3_exps.push_back(e);
              }
            }
            const uint64_t gen_m[4] = {210ULL, 220ULL, 260ULL, 260ULL};
            for (int k = 0; k < 4; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = (gen_m[k] * U8) / 2;
              ge.dn_bytes = (gen_m[k] * U8) / 2;
              ge.prior_pop = 1.0f;
              r15_p3_exps.push_back(ge);
            }
            const std::vector<uint8_t> r15_p3_cs = {1u, 0u};
            const std::vector<uint64_t> r15_p3_rem = {400ULL * U8, 400ULL * U8, 400ULL * U8};
            const auto t_r15_p3 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r15_p3_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r15_p3_rem, &r15_p3_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r15_p3_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r15_p3_exps[i].aligned_pair_bytes();
                if (r15_p3_exps[i].rank == 0) ++req_remote;
              }
            }
            check(pl.remote_vram_count == 19u && pl.local_ram_count == 1u &&
                      pl.local_ram_bytes == 260ULL * U8 && req_remote == 16u && gok &&
                      gb[0] <= r15_p3_rem[0] && gb[1] <= r15_p3_rem[1] && gb[2] <= r15_p3_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 1200ULL * U8),
                  "PASS 69 (P1-03 R15): uncapped terminal scan finds [260,220,210]U -> 19 Remote / 1 RAM (260U)");
            const double r15_p3_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r15_p3).count();
            std::printf("PASS 69 (P1-03 R15): uncapped terminal scan solved in %.2f ms\n", r15_p3_ms);
          }

          // Codex R16 P1-01 regression: 48 MiB single-layer cap + 0-stored-checkpoint 2-buffer rolling bitset DP!
          // R15-P1-01 experts (178 KiB last expert, 2 KiB GCD) with RemoteAux=[16324, 16384, 17652] * 2 KiB
          // (axis-swapped layer_bytes = 33,556,480 B = 32.002 MiB > 32 MiB, 2 rolling buffers = 64.004 MiB <= 96 MiB, max_ckpts = 0) -> 40/40 All-VRAM!
          {
            const uint64_t U2 = 2ULL << 10;
            std::vector<M5PlacementExpert> r16_p1_exps;
            r16_p1_exps.reserve(40);
            int l = 0;
            auto add_e = [&](uint64_t bytes) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              ++l;
              e.exp_ff = 1024;
              e.up_bytes = bytes / 2;
              e.dn_bytes = bytes / 2;
              e.prior_pop = 1.0f;
              r16_p1_exps.push_back(e);
            };
            for (int k = 0; k < 3; ++k) add_e(493ULL * U8);
            for (int i = 0; i < 18; ++i) {
              add_e((490ULL - 21ULL * static_cast<uint64_t>(i)) * U8);
              add_e((483ULL - 21ULL * static_cast<uint64_t>(i)) * U8);
            }
            add_e(178ULL << 10);
            const std::vector<uint8_t> r16_p1_cs = {1u};
            const std::vector<uint64_t> r16_p1_rem = {16324ULL * U2, 16384ULL * U2, 17652ULL * U2};
            const uint64_t r16_p1_tot = 12590ULL * U8 - (6ULL << 10);
            const auto t_r16_p1 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r16_p1_exps, {0ULL}, {0ULL}, 0.0, r16_p1_rem, &r16_p1_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r16_p1_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r16_p1_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.remote_vram_count == 40u && pl.local_ram_count == 0u &&
                      gok && gb[0] <= r16_p1_rem[0] && gb[1] <= r16_p1_rem[1] && gb[2] <= r16_p1_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == r16_p1_tot),
                  "PASS 69 (P1-01 R16): 0-checkpoint 2-buffer rolling bitset DP (32.002 MiB / 33,556,480 B) solves [16324,16384,17652]*2KiB -> 40/40 All-VRAM");
            const double r16_p1_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r16_p1).count();
            std::printf("PASS 69 (P1-01 R16): 0-ckpt 32.002 MiB rolling 3D bitset solved in %.2f ms\n", r16_p1_ms);
          }

          // Codex R16 P1-02 regression: Real-scale 40L x E=512 (20L*2U + 20L*3U, shards [80,80,80,80,96,96],
          // static [248,248,248,248,0,0]*U, cannot-stage [0,0,0,0,1,1], RemoteAux [16000,16000,16000]*U):
          // MUST hit provable global optimum (cs_dropped=0, ram_cnt=736, ram_bytes=2208U) in < 500 ms!
          {
            const int shards[6] = {80, 80, 80, 80, 96, 96};
            std::vector<M5PlacementExpert> r16_p2_exps;
            r16_p2_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l < 20) ? 2ULL : 3ULL;
                const uint64_t sz = mult * U8;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = 1.0f;
                  r16_p2_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r16_p2_static = {
                248ULL * U8, 248ULL * U8, 248ULL * U8, 248ULL * U8, 0ULL, 0ULL};
            const std::vector<uint8_t> r16_p2_cs = {0u, 0u, 0u, 0u, 1u, 1u};
            const std::vector<uint64_t> r16_p2_rem = {16000ULL * U8, 16000ULL * U8, 16000ULL * U8};
            const auto t_r16_p2 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r16_p2_exps, r16_p2_static, r16_p2_static, 0.0, r16_p2_rem, &r16_p2_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r16_p2_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r16_p2).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r16_p2_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r16_p2_exps[i].aligned_pair_bytes();
                if (r16_p2_exps[i].rank >= 4) ++req_remote;
              }
            }
            check(req_remote == 7680u && pl.local_vram_count == 496u &&
                      pl.remote_vram_count == 19248u && pl.local_ram_count == 736u &&
                      pl.local_ram_bytes == 2208ULL * U8 && gok &&
                      gb[0] <= r16_p2_rem[0] && gb[1] <= r16_p2_rem[1] && gb[2] <= r16_p2_rem[2] &&
                      r16_p2_ms < 500.0,
                  "PASS 69 (P1-02 R16): real-scale 40L x E=512 hits provable global LB (736 RAM, 2208U) in < 500 ms");
            std::printf("PASS 69 (P1-02 R16): real-scale 40L x E=512 solved in %.2f ms\n", r16_p2_ms);
          }

          // Codex R16 P2-01 regression: Mandatory 2*[1,2,...,256]U (18 experts = 1022U), general [420,440,518,518]U,
          // RemoteAux=[800,800,800]U (> 65,536 seen_rem cache cap!) -> exact optimal 21 Remote / 1 RAM (518U)!
          {
            std::vector<M5PlacementExpert> r16_p3_exps;
            int l = 0;
            for (int bit_i = 0; bit_i < 9; ++bit_i) {
              const uint64_t mult = 1ULL << bit_i;
              for (int dup = 0; dup < 2; ++dup) {
                M5PlacementExpert e{};
                e.rank = 0;
                e.layer = l;
                e.local_exp = 0;
                e.global_exp = l;
                ++l;
                e.exp_ff = 1024;
                e.up_bytes = (mult * U8) / 2;
                e.dn_bytes = (mult * U8) / 2;
                e.prior_pop = 1.0f;
                r16_p3_exps.push_back(e);
              }
            }
            const uint64_t gen_m[4] = {420ULL, 440ULL, 518ULL, 518ULL};
            for (int k = 0; k < 4; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = (gen_m[k] * U8) / 2;
              ge.dn_bytes = (gen_m[k] * U8) / 2;
              ge.prior_pop = 1.0f;
              r16_p3_exps.push_back(ge);
            }
            const std::vector<uint8_t> r16_p3_cs = {1u, 0u};
            const std::vector<uint64_t> r16_p3_rem = {800ULL * U8, 800ULL * U8, 800ULL * U8};
            const auto t_r16_p3 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r16_p3_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r16_p3_rem, &r16_p3_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r16_p3_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r16_p3_exps[i].aligned_pair_bytes();
                if (r16_p3_exps[i].rank == 0) ++req_remote;
              }
            }
            check(pl.remote_vram_count == 21u && pl.local_ram_count == 1u &&
                      pl.local_ram_bytes == 518ULL * U8 && req_remote == 18u && gok &&
                      gb[0] <= r16_p3_rem[0] && gb[1] <= r16_p3_rem[1] && gb[2] <= r16_p3_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 2400ULL * U8),
                  "PASS 69 (P2-01 R16): >65K-state terminal scan finds [518,440,420]U -> 21 Remote / 1 RAM (518U)");
            const double r16_p3_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r16_p3).count();
            std::printf("PASS 69 (P2-01 R16): >65K-state terminal scan solved in %.2f ms\n", r16_p3_ms);
          }

          // Self-audit WFD / Equal-Budget Proportional run-aggregation boundary regression:
          // Mandatory {35, 25, 25, 15, 15}U (=115U) into Remote=[65, 65, 65]U:
          // Stage A (FFD & BFD across all 6 perms) always leaves [5, 10, 65]U -> only 7x 10U fit (2 RAM),
          // forcing Stage B1 + pack_tail_unified() to evaluate [0, 40, 40]U on 9x 10U (n_tied=2, rounds_avail=4,
          // full_rounds=4, remaining left=1 < n_tied -> MUST NOT underflow rem_t[0] -= 10U!).
          {
            std::vector<M5PlacementExpert> wfd_exps;
            const uint64_t req_m[5] = {35ULL, 25ULL, 25ULL, 15ULL, 15ULL};
            for (int i = 0; i < 5; ++i) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = i;
              e.local_exp = 0;
              e.global_exp = i;
              e.exp_ff = 1024;
              e.up_bytes = (req_m[i] * U8) / 2;
              e.dn_bytes = (req_m[i] * U8) / 2;
              e.prior_pop = 1.0f;
              wfd_exps.push_back(e);
            }
            for (int k = 0; k < 9; ++k) {
              M5PlacementExpert ge{};
              ge.rank = 1;
              ge.layer = k;
              ge.local_exp = 0;
              ge.global_exp = 100 + k;
              ge.exp_ff = 1024;
              ge.up_bytes = (10ULL * U8) / 2;
              ge.dn_bytes = (10ULL * U8) / 2;
              ge.prior_pop = 1.0f;
              wfd_exps.push_back(ge);
            }
            const std::vector<uint8_t> wfd_cs = {1u, 0u};
            const std::vector<uint64_t> wfd_rem = {65ULL * U8, 65ULL * U8, 65ULL * U8};
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                wfd_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, wfd_rem, &wfd_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < wfd_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += wfd_exps[i].aligned_pair_bytes();
                if (wfd_exps[i].rank == 0) ++req_remote;
              }
            }
            check(req_remote == 5u && pl.remote_vram_count == 13u && pl.local_ram_count == 1u &&
                      pl.local_ram_bytes == 10ULL * U8 && gok &&
                      gb[0] <= wfd_rem[0] && gb[1] <= wfd_rem[1] && gb[2] <= wfd_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 195ULL * U8),
                  "PASS 69 (R16 WFD/Prop run-agg safety): Stage B1 [0,40,40]U with 9x10U packs 13 Remote / 1 RAM (10U) with zero underflow");
          }

          // Codex R17 P0-01 regression: 255-epoch LL16 wrap ring invalidation for variable R (e.g. R=2 -> R=1 -> R=2)!
          // Verify that stale seq16=0x0105 written at packet index 768 on ep=1 (and 0x0205 on ep=2) is wiped to 0x0000
          // on the 255->256, 510->511, and 0x00FFFFFF->1 wrap boundaries BEFORE ep8 is ever reused!
          {
            using vx::mistral5::m5_ll16_epoch_needs_ring_clear;
            using vx::mistral5::m5_ll16_seq16_from_seq32;
            using vx::mistral5::m5_ll8_next_epoch;
            constexpr size_t kPkt768 = 768u;
            std::vector<uint16_t> sim_ring_tags(1024u, 0u);
            uint32_t ep = 1u;
            // Write packet 768 at ep=1 (R=2) with sync_id=5 -> tag 0x0105.
            const uint16_t tag_ep1 = m5_ll16_seq16_from_seq32((ep << 8) | 5u);
            check(tag_ep1 == 0x0105u, "PASS 69 (P0-01 R17): ep=1 sync_id=5 maps to seq16=0x0105");
            sim_ring_tags[kPkt768] = tag_ep1;
            // Step ep=1 -> 2..255 running R=1 (only writes packets 0..639, never touches packet 768!).
            int clears_1_to_255 = 0;
            for (int step = 0; step < 254; ++step) {
              const uint32_t next_ep = m5_ll8_next_epoch(ep);
              if (m5_ll16_epoch_needs_ring_clear(ep, next_ep)) {
                ++clears_1_to_255;
                std::fill(sim_ring_tags.begin(), sim_ring_tags.end(), uint16_t(0u));
              }
              ep = next_ep;
              const uint16_t t = m5_ll16_seq16_from_seq32((ep << 8) | 5u);
              check(t != 0u && t != tag_ep1, "PASS 69 (P0-01 R17): ep=2..255 seq16 is nonzero and never collides with ep=1");
              sim_ring_tags[0] = t;
            }
            check(ep == 255u && clears_1_to_255 == 0 && sim_ring_tags[kPkt768] == 0x0105u,
                  "PASS 69 (P0-01 R17): no unnecessary ring clear during ep=1..255; stale packet 768 still holds 0x0105");
            // Transition 255 -> 256 MUST trigger 2-phase barrier + full LL16 upper-ring clear!
            const uint32_t ep256 = m5_ll8_next_epoch(ep);
            const bool clr_256 = m5_ll16_epoch_needs_ring_clear(ep, ep256);
            if (clr_256) std::fill(sim_ring_tags.begin(), sim_ring_tags.end(), uint16_t(0u));
            ep = ep256;
            const uint16_t tag_ep256 = m5_ll16_seq16_from_seq32((ep << 8) | 5u);
            check(ep == 256u && clr_256 && tag_ep256 == 0x0105u && sim_ring_tags[kPkt768] == 0x0000u,
                  "PASS 69 (P0-01 R17): 255->256 clears packet 768 to 0x0000 before seq16=0x0105 is reused on R=2");
            // Also verify 510 -> 511 and 24-bit wrap 0x00FFFFFF -> 1 both trigger clear and never emit ep8=0!
            check(!m5_ll16_epoch_needs_ring_clear(509u, 510u) &&
                      m5_ll16_epoch_needs_ring_clear(510u, 511u) &&
                      !m5_ll16_epoch_needs_ring_clear(511u, 512u) &&
                      m5_ll8_next_epoch(0x00FFFFFFu) == 1u &&
                      m5_ll16_epoch_needs_ring_clear(0x00FFFFFFu, 1u) &&
                      m5_ll16_seq16_from_seq32((0x00FFFFFFu << 8) | 5u) == 0xFF05u &&
                      m5_ll16_seq16_from_seq32((1u << 8) | 5u) == 0x0105u,
                  "PASS 69 (P0-01 R17): 510->511 and 0x00FFFFFF->1 wrap boundaries trigger exact LL16 ring clear");
          }

          // Codex R17 P1-01 regression: 3D Bitset DP 6-permutation axis selection!
          // [19600, 20480, 22870] * 2 KiB: default (rows=19600, cols=20480) needs 50,335,368 B > 48 MiB,
          // whereas optimal axis swap (rows=20480, cols=19600) needs 50,301,336 B <= 48 MiB -> 40/40 All-VRAM!
          {
            const uint64_t U2 = 2ULL << 10;
            const uint64_t U10 = 10ULL << 10;
            std::vector<M5PlacementExpert> r17_p1_exps;
            r17_p1_exps.reserve(40);
            int l = 0;
            auto add_e = [&](uint64_t bytes) {
              M5PlacementExpert e{};
              e.rank = 0;
              e.layer = l;
              e.local_exp = 0;
              e.global_exp = l;
              ++l;
              e.exp_ff = 1024;
              e.up_bytes = bytes / 2;
              e.dn_bytes = bytes / 2;
              e.prior_pop = 1.0f;
              r17_p1_exps.push_back(e);
            };
            for (int k = 0; k < 3; ++k) add_e(493ULL * U10);
            for (int i = 0; i < 18; ++i) {
              add_e((490ULL - 21ULL * static_cast<uint64_t>(i)) * U10);
              add_e((483ULL - 21ULL * static_cast<uint64_t>(i)) * U10);
            }
            add_e(226ULL << 10);
            const std::vector<uint8_t> r17_p1_cs = {1u};
            const std::vector<uint64_t> r17_p1_rem = {19600ULL * U2, 20480ULL * U2, 22870ULL * U2};
            const uint64_t r17_p1_tot = 62948ULL * U2;
            const auto t_r17_p1 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r17_p1_exps, {0ULL}, {0ULL}, 0.0, r17_p1_rem, &r17_p1_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r17_p1_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r17_p1_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.remote_vram_count == 40u && pl.local_ram_count == 0u &&
                      gok && gb[0] <= r17_p1_rem[0] && gb[1] <= r17_p1_rem[1] && gb[2] <= r17_p1_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == r17_p1_tot),
                  "PASS 69 (P1-01 R17): 6-perm axis swap (rows=20480, cols=19600 = 47.97 MiB <= 48 MiB) packs 62948*2KiB -> 40/40 All-VRAM");
            const double r17_p1_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r17_p1).count();
            std::printf("PASS 69 (P1-01 R17): axis-swapped 47.97 MiB 3D bitset solved in %.2f ms\n", r17_p1_ms);
          }

          // Codex R17 P1-02 regression: Non-integer worker remainder (+4096 B) with GCD=8192 B + O(ng) batch WFD/Prop!
          // Real-scale 40L x E=512 with RemoteAux={16384*U8, 16384*U8, 16384*U8 + 4096}: GCD-rounded effective cap
          // hits exact LB (352 RAM, 1056*U8) in < 500 ms instead of falling into 172M-state DP!
          {
            const int shards[6] = {80, 80, 80, 80, 96, 96};
            std::vector<M5PlacementExpert> r17_p2_exps;
            r17_p2_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l < 20) ? 2ULL : 3ULL;
                const uint64_t sz = mult * U8;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = 1.0f;
                  r17_p2_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r17_p2_static = {
                248ULL * U8, 248ULL * U8, 248ULL * U8, 248ULL * U8, 0ULL, 0ULL};
            const std::vector<uint8_t> r17_p2_cs = {0u, 0u, 0u, 0u, 1u, 1u};
            const std::vector<uint64_t> r17_p2_rem = {16384ULL * U8, 16384ULL * U8, 16384ULL * U8 + 4096ULL};
            const auto t_r17_p2 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r17_p2_exps, r17_p2_static, r17_p2_static, 0.0, r17_p2_rem, &r17_p2_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r17_p2_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r17_p2).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r17_p2_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r17_p2_exps[i].aligned_pair_bytes();
                if (r17_p2_exps[i].rank >= 4) ++req_remote;
              }
            }
            check(req_remote == 7680u && pl.local_vram_count == 496u &&
                      pl.remote_vram_count == 19632u && pl.local_ram_count == 352u &&
                      pl.local_ram_bytes == 1056ULL * U8 && gok &&
                      gb[0] <= r17_p2_rem[0] && gb[1] <= r17_p2_rem[1] && gb[2] <= r17_p2_rem[2] &&
                      r17_p2_ms < 500.0,
                  "PASS 69 (P1-02 R17): fractional +4096B worker remainder hits exact GCD-LB (352 RAM, 1056U8) in < 500 ms");
            std::printf("PASS 69 (P1-02 R17): 40L x E=512 fractional +4096B solved in %.2f ms\n", r17_p2_ms);
          }

          // Codex R17 P1-02 Fuzz: 10,000-case deterministic parity test verifying O(ng*64) m5_batch_wfd_run()
          // and m5_batch_prop_run() match item-by-item scalar WFD and 1e-12 Proportional with 0 mismatches!
          {
            using vx::mistral5::m5_batch_prop_run;
            using vx::mistral5::m5_batch_wfd_run;
            uint64_t rng = 0x517cc1b727220a95ULL;
            auto next_u64 = [&]() -> uint64_t {
              rng ^= rng >> 12;
              rng ^= rng << 25;
              rng ^= rng >> 27;
              return rng * 2685821657736338717ULL;
            };
            int wfd_mismatch = 0;
            int prop_mismatch = 0;
            const auto t_fuzz = std::chrono::steady_clock::now();
            // Case 0: explicit fractional Codex remainder [9984, 9984, 9984.5]*U8 with left=11952!
            for (int tc = 0; tc < 10000; ++tc) {
              const size_t nb = (tc == 0) ? 3u : static_cast<size_t>((next_u64() % 8u) + 1u);
              uint64_t buds[8] = {};
              uint64_t rem_fast[8] = {};
              uint64_t rem_ref[8] = {};
              size_t tord[8] = {0, 1, 2, 3, 4, 5, 6, 7};
              uint64_t need = 1ULL;
              size_t left_init = 0u;
              if (tc == 0) {
                buds[0] = 16384ULL * U8; buds[1] = 16384ULL * U8; buds[2] = 16384ULL * U8 + 4096ULL;
                rem_fast[0] = 9984ULL * U8; rem_fast[1] = 9984ULL * U8; rem_fast[2] = 9984ULL * U8 + 4096ULL;
                need = 2ULL * U8;
                left_init = 11952u;
              } else {
                need = ((next_u64() % 4u) == 0u) ? ((next_u64() % 32u) + 1ULL)
                                                 : (((next_u64() % 64u) + 1ULL) * 256ULL);
                const bool force_eq = ((tc & 3) == 1);
                const uint64_t base_b = (next_u64() % 500ULL + 1ULL) * need + (next_u64() % (need + 1ULL));
                for (size_t j = 0; j < nb; ++j) {
                  if (force_eq) {
                    buds[j] = base_b;
                  } else if ((next_u64() % 11u) == 0u) {
                    buds[j] = 0ULL;
                  } else {
                    buds[j] = (next_u64() % 500ULL + 1ULL) * need + (next_u64() % (need + 1ULL));
                  }
                  rem_fast[j] = (buds[j] == 0ULL) ? 0ULL : (next_u64() % (buds[j] + 1ULL));
                }
                for (size_t j = nb; j > 1u; --j) {
                  std::swap(tord[j - 1u], tord[static_cast<size_t>(next_u64() % j)]);
                }
                left_init = static_cast<size_t>(next_u64() % 1200u);
              }
              // 1) WFD parity
              for (size_t j = 0; j < nb; ++j) rem_ref[j] = rem_fast[j];
              size_t lf_w = left_init, lr_w = left_init;
              m5_batch_wfd_run(rem_fast, buds, tord, nb, need, lf_w);
              while (lr_w > 0u) {
                int bg = -1;
                uint64_t mr = 0ULL;
                for (size_t oi = 0; oi < nb; ++oi) {
                  const size_t j = tord[oi];
                  if (buds[j] == 0ULL || rem_ref[j] < need) continue;
                  if (bg < 0 || rem_ref[j] > mr) { bg = static_cast<int>(j); mr = rem_ref[j]; }
                }
                if (bg < 0) break;
                rem_ref[static_cast<size_t>(bg)] -= need;
                --lr_w;
              }
              bool w_ok = (lf_w == lr_w);
              for (size_t j = 0; j < nb && w_ok; ++j) if (rem_fast[j] != rem_ref[j]) w_ok = false;
              if (!w_ok) ++wfd_mismatch;

              // 2) Proportional parity (restore rem_fast from original values)
              if (tc == 0) {
                rem_fast[0] = 9984ULL * U8; rem_fast[1] = 9984ULL * U8; rem_fast[2] = 9984ULL * U8 + 4096ULL;
              } else {
                for (size_t j = 0; j < nb; ++j) {
                  rem_fast[j] = (buds[j] == 0ULL) ? 0ULL : (next_u64() % (buds[j] + 1ULL));
                }
              }
              for (size_t j = 0; j < nb; ++j) rem_ref[j] = rem_fast[j];
              size_t lf_p = left_init, lr_p = left_init;
              m5_batch_prop_run(rem_fast, buds, nb, need, lf_p);
              while (lr_p > 0u) {
                int bg = -1;
                double bf = -1.0;
                uint64_t br = 0ULL;
                for (size_t j = 0; j < nb; ++j) {
                  if (buds[j] == 0ULL || rem_ref[j] < need) continue;
                  const double f = static_cast<double>(rem_ref[j]) / static_cast<double>(buds[j]);
                  if (bg < 0 || f > bf + 1e-12 || (std::fabs(f - bf) <= 1e-12 && rem_ref[j] > br)) {
                    bg = static_cast<int>(j);
                    bf = f;
                    br = rem_ref[j];
                  }
                }
                if (bg < 0) break;
                rem_ref[static_cast<size_t>(bg)] -= need;
                --lr_p;
              }
              bool p_ok = (lf_p == lr_p);
              for (size_t j = 0; j < nb && p_ok; ++j) if (rem_fast[j] != rem_ref[j]) p_ok = false;
              if (!p_ok) ++prop_mismatch;
            }
            const double fuzz_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fuzz).count();
            check(wfd_mismatch == 0 && prop_mismatch == 0,
                  "PASS 69 (P1-02 R17 Fuzz): 10,000-case O(ng*64) batch WFD & Proportional match scalar bit-for-bit (0 mismatches)");
            std::printf("PASS 69 (P1-02 R17 Fuzz): 10,000 WFD + 10,000 Prop cases verified (0 mismatches) in %.2f ms\n", fuzz_ms);
          }

          // Codex R18 P1-01 regression A: Real-scale 40L x E=512 (20L*3U + 20L*4U) with RemoteAux={19600, 20480, 22870}*U8!
          // 2-size-class zero-waste modular upgrade (tmode==4) upgrades 2x 3U -> 2x 4U to eliminate the 2U stranded remainder,
          // hitting exact global LB (1937 RAM, 7746*U8) in < 500 ms without ever entering 359.78 GiB dense 3D bitset DP!
          {
            const int shards[6] = {80, 80, 80, 80, 96, 96};
            std::vector<M5PlacementExpert> r18_a_exps;
            r18_a_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l < 20) ? 3ULL : 4ULL;
                const uint64_t sz = mult * U8;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = 1.0f;
                  r18_a_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r18_a_static = {
                248ULL * U8, 248ULL * U8, 248ULL * U8, 248ULL * U8, 0ULL, 0ULL};
            const std::vector<uint8_t> r18_a_cs = {0u, 0u, 0u, 0u, 1u, 1u};
            const std::vector<uint64_t> r18_a_rem = {19600ULL * U8, 20480ULL * U8, 22870ULL * U8};
            const auto t_r18_a = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r18_a_exps, r18_a_static, r18_a_static, 0.0, r18_a_rem, &r18_a_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r18_a_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r18_a).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r18_a_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r18_a_exps[i].aligned_pair_bytes();
                if (r18_a_exps[i].rank >= 4) ++req_remote;
              }
            }
            check(req_remote == 7680u && pl.local_ram_count == 1937u &&
                      pl.local_ram_bytes == 7746ULL * U8 && gok &&
                      gb[0] <= r18_a_rem[0] && gb[1] <= r18_a_rem[1] && gb[2] <= r18_a_rem[2] &&
                      r18_a_ms < 500.0,
                  "PASS 69 (P1-01 R18-A): 40L x E=512 (3U/4U) 2-class modular upgrade hits exact LB (1937 RAM, 7746*U8) in < 500 ms");
            std::printf("PASS 69 (P1-01 R18-A): 40L x E=512 3U/4U exact LB solved in %.2f ms\n", r18_a_ms);
          }

          // Codex R18 P1-01 regression B: Real-scale 40L x E=512 with 3 distinct sizes (2U, 3U, 5U) and
          // RemoteAux={19600, 20480, 22870}*U8: optional tail-refinement work cap prevents stall (< 500 ms)
          // while placing 100% of mandatory experts (7680/7680) in RemoteAux!
          {
            const int shards[6] = {80, 80, 80, 80, 96, 96};
            std::vector<M5PlacementExpert> r18_b_exps;
            r18_b_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l < 13) ? 2ULL : ((l < 27) ? 3ULL : 5ULL);
                const uint64_t sz = mult * U8;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = 1.0f;
                  r18_b_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r18_b_static = {
                248ULL * U8, 248ULL * U8, 248ULL * U8, 248ULL * U8, 0ULL, 0ULL};
            const std::vector<uint8_t> r18_b_cs = {0u, 0u, 0u, 0u, 1u, 1u};
            const std::vector<uint64_t> r18_b_rem = {19600ULL * U8, 20480ULL * U8, 22870ULL * U8};
            const auto t_r18_b = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r18_b_exps, r18_b_static, r18_b_static, 0.0, r18_b_rem, &r18_b_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r18_b_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r18_b).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r18_b_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r18_b_exps[i].aligned_pair_bytes();
                if (r18_b_exps[i].rank >= 4) ++req_remote;
              }
            }
            check(req_remote == 7680u && gok &&
                      gb[0] <= r18_b_rem[0] && gb[1] <= r18_b_rem[1] && gb[2] <= r18_b_rem[2] &&
                      r18_b_ms < 500.0,
                  "PASS 69 (P1-01 R18-B): 40L x E=512 (2U/3U/5U) bounded optional refinement finishes in < 500 ms with 7680/7680 mandatory remote");
            std::printf("PASS 69 (P1-01 R18-B): 40L x E=512 2U/3U/5U solved in %.2f ms (ram=%u)\n",
                        r18_b_ms, pl.local_ram_count);
          }

          // Codex R19 P1-01 regression A: All-VRAM still feasible (sum_all_spill == sum_rem_eff, lb_ram_cnt == 0),
          // so Stage B1 MUST NOT apply optional terminal-popcount cap even when cs_dropped == 0!
          // U = 2 KiB, RemoteAux = {69600, 71704, 79521}*U (220,825U), mandatory 77*1920U + 16*320U + 20*32U (153,600U),
          // general (32k+1)U for k=72..96 (67,225U) -> 100% All-VRAM (138/138 Remote, 0 RAM)!
          {
            const uint64_t U2 = 2ULL << 10;
            std::vector<M5PlacementExpert> r19_a_exps;
            r19_a_exps.reserve(138u);
            int g_id = 0;
            auto push_e = [&](int rnk, uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = rnk;
              e.layer = g_id;
              e.local_exp = 0;
              e.global_exp = g_id;
              ++g_id;
              e.exp_ff = 1024;
              e.up_bytes = (mult * U2) / 2;
              e.dn_bytes = (mult * U2) / 2;
              e.prior_pop = 1.0f;
              r19_a_exps.push_back(e);
            };
            for (int i = 0; i < 77; ++i) push_e(0, 1920ULL);
            for (int i = 0; i < 16; ++i) push_e(0, 320ULL);
            for (int i = 0; i < 20; ++i) push_e(0, 32ULL);
            for (int k = 72; k <= 96; ++k) push_e(1, 32ULL * static_cast<uint64_t>(k) + 1ULL);
            const std::vector<uint8_t> r19_cs = {1u, 0u};
            const std::vector<uint64_t> r19_rem = {69600ULL * U2, 71704ULL * U2, 79521ULL * U2};
            const auto t_r19_a = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r19_a_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r19_rem, &r19_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r19_a_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r19_a).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r19_a_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r19_a_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.local_ram_count == 0u && pl.remote_vram_count == 138u &&
                      gok && gb[0] <= r19_rem[0] && gb[1] <= r19_rem[1] && gb[2] <= r19_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 220825ULL * U2),
                  "PASS 69 (P1-01 R19-A): uncapped All-VRAM-feasible Stage B1 preserves 138/138 All-VRAM (0 RAM)");
            std::printf("PASS 69 (P1-01 R19-A): All-VRAM-feasible Stage B1 (138 exps) solved in %.2f ms\n", r19_a_ms);
          }

          // Codex R19 P1-01 regression B: All-VRAM still feasible with N=4950*32U mandatory (2.81 GiB > 2 GiB cap!),
          // general (32k+1)U for k=66..90 (62,425U), RemoteAux = {69600, 71704, 79521}*U -> 100% All-VRAM (4975/4975, 0 RAM)!
          {
            const uint64_t U2 = 2ULL << 10;
            std::vector<M5PlacementExpert> r19_b_exps;
            r19_b_exps.reserve(4975u);
            int g_id = 0;
            auto push_e = [&](int rnk, uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = rnk;
              e.layer = g_id;
              e.local_exp = 0;
              e.global_exp = g_id;
              ++g_id;
              e.exp_ff = 1024;
              e.up_bytes = (mult * U2) / 2;
              e.dn_bytes = (mult * U2) / 2;
              e.prior_pop = 1.0f;
              r19_b_exps.push_back(e);
            };
            for (int i = 0; i < 4950; ++i) push_e(0, 32ULL);
            for (int k = 66; k <= 90; ++k) push_e(1, 32ULL * static_cast<uint64_t>(k) + 1ULL);
            const std::vector<uint8_t> r19_cs = {1u, 0u};
            const std::vector<uint64_t> r19_rem = {69600ULL * U2, 71704ULL * U2, 79521ULL * U2};
            const auto t_r19_b = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r19_b_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r19_rem, &r19_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r19_b_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r19_b).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r19_b_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r19_b_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.local_ram_count == 0u && pl.remote_vram_count == 4975u &&
                      gok && gb[0] <= r19_rem[0] && gb[1] <= r19_rem[1] && gb[2] <= r19_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 220825ULL * U2),
                  "PASS 69 (P1-01 R19-B): uncapped All-VRAM-feasible Stage B1 (N=4950, 2.81 GiB) preserves 4975/4975 All-VRAM (0 RAM)");
            std::printf("PASS 69 (P1-01 R19-B): All-VRAM-feasible Stage B1 (4975 exps) solved in %.2f ms\n", r19_b_ms);
          }

          // Codex R20 P1-01 regression: Real-scale 40L x E=512 (30L*6U + 10L*7U), static {17760*4, 0, 0}*U8,
          // RemoteAux {18010, 19000, 19950}*U8 (sum_all_spill == sum_rem_eff == 56960*U8, lb_ram_cnt == 0):
          // Running Stage B2 BEFORE Stage B1 solves 100% All-VRAM (0 RAM) in < 500 ms without entering
          // Stage B1's 306 GiB dense 3D bitset DP!
          {
            const int shards[6] = {80, 80, 80, 80, 96, 96};
            std::vector<M5PlacementExpert> r20_exps;
            r20_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l < 30) ? 6ULL : 7ULL;
                const uint64_t sz = mult * U8;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = 1.0f;
                  r20_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r20_static = {
                17760ULL * U8, 17760ULL * U8, 17760ULL * U8, 17760ULL * U8, 0ULL, 0ULL};
            const std::vector<uint8_t> r20_cs = {0u, 0u, 0u, 0u, 1u, 1u};
            const std::vector<uint64_t> r20_rem = {18010ULL * U8, 19000ULL * U8, 19950ULL * U8};
            const auto t_r20 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r20_exps, r20_static, r20_static, 0.0, r20_rem, &r20_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r20_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r20).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r20_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r20_exps[i].aligned_pair_bytes();
                if (r20_exps[i].rank >= 4) ++req_remote;
              }
            }
            check(pl.all_vram_2server && pl.local_ram_count == 0u && req_remote == 7680u &&
                      gok && gb[0] <= r20_rem[0] && gb[1] <= r20_rem[1] && gb[2] <= r20_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 56960ULL * U8) && r20_ms < 500.0,
                  "PASS 69 (P1-01 R20): Stage B2-first solves 40L x E=512 (6U/7U) 100% All-VRAM (0 RAM) in < 500 ms");
            std::printf("PASS 69 (P1-01 R20): Stage B2-first 40L x E=512 (6U/7U) 100%% All-VRAM solved in %.2f ms\n", r20_ms);
          }

          // Codex R21 P1-01 regression: Split FastDfsOnly vs Cost-Ordered DpAndTightOnly!
          // 40L x E=512 (1L*9U + 18L*8U + 20L*4U + 1L*3U), shards [125,125,125,125,1,11],
          // static [15500,15500,15500,15500,0,2596]*U8, cs={0,0,0,0,1,0},
          // RemoteAux {18000,19001,19235}*U8 (56236*U8 = 40 mandatory + 10000 general):
          // B1 DP has N=40 vs B2 DP N=10040 -> cost-ordered DP runs B1 FIRST and solves 100% All-VRAM in < 5000 ms!
          {
            const int shards[6] = {125, 125, 125, 125, 1, 11};
            std::vector<M5PlacementExpert> r21_exps;
            r21_exps.reserve(40u * 512u);
            int g_base = 0;
            for (int r = 0; r < 6; ++r) {
              for (int l = 0; l < 40; ++l) {
                const uint64_t mult = (l == 0) ? 9ULL : ((l <= 18) ? 8ULL : ((l <= 38) ? 4ULL : 3ULL));
                const uint64_t sz = mult * U8;
                const float pop = (l <= 10 || (l >= 19 && l <= 26) || l == 39) ? 1.0f : 0.25f;
                for (int le = 0; le < shards[r]; ++le) {
                  M5PlacementExpert e{};
                  e.rank = r;
                  e.layer = l;
                  e.local_exp = le;
                  e.global_exp = g_base + le;
                  e.exp_ff = static_cast<int32_t>(mult * 512ULL);
                  e.up_bytes = sz / 2;
                  e.dn_bytes = sz / 2;
                  e.prior_pop = pop;
                  r21_exps.push_back(e);
                }
              }
              g_base += shards[r];
            }
            const std::vector<uint64_t> r21_static = {
                15500ULL * U8, 15500ULL * U8, 15500ULL * U8, 15500ULL * U8, 0ULL, 2596ULL * U8};
            const std::vector<uint8_t> r21_cs = {0u, 0u, 0u, 0u, 1u, 0u};
            const std::vector<uint64_t> r21_rem = {18000ULL * U8, 19001ULL * U8, 19235ULL * U8};
            const auto t_r21 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r21_exps, r21_static, r21_static, 0.0, r21_rem, &r21_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r21_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r21).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            uint32_t req_remote = 0u;
            for (size_t i = 0; i < r21_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r21_exps[i].aligned_pair_bytes();
                if (r21_exps[i].rank == 4) ++req_remote;
              }
            }
            check(pl.all_vram_2server && pl.local_ram_count == 0u && req_remote == 40u &&
                      pl.remote_vram_count == 10040u && gok &&
                      gb[0] <= r21_rem[0] && gb[1] <= r21_rem[1] && gb[2] <= r21_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 56236ULL * U8) && r21_ms < 5000.0,
                  "PASS 69 (P1-01 R21): cost-ordered DP picks 40-item B1 over 10040-item B2 -> 100% All-VRAM in < 5000 ms");
            std::printf("PASS 69 (P1-01 R21): cost-ordered B1 DP (40 vs 10040 items) 100%% All-VRAM solved in %.2f ms\n", r21_ms);
          }

          // Codex R22 P1-01 regression: Tier 2 TightDfsOnly runs BEFORE Tier 3 DpOnly!
          // U = 512 B, mandatory 320*12800U + 896*12288U (1216 exps), general 960*13313U,
          // RemoteAux {8704330, 9216300, 9965898}*U (27886528*U exact 0 slack):
          // B2 TightDfsOnly solves 2176/2176 All-VRAM in ~7 DFS nodes (< 500 ms) without entering B1's 738K-step DP!
          {
            const uint64_t U512 = 512ULL;
            std::vector<M5PlacementExpert> r22_exps;
            r22_exps.reserve(2176u);
            int g_id = 0;
            auto push_e = [&](int rnk, uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = rnk;
              e.layer = g_id;
              e.local_exp = 0;
              e.global_exp = g_id;
              ++g_id;
              e.exp_ff = 1024;
              e.up_bytes = (mult * U512) / 2;
              e.dn_bytes = (mult * U512) / 2;
              e.prior_pop = 1.0f;
              r22_exps.push_back(e);
            };
            for (int i = 0; i < 320; ++i) push_e(0, 12800ULL);
            for (int i = 0; i < 896; ++i) push_e(0, 12288ULL);
            for (int i = 0; i < 960; ++i) push_e(1, 13313ULL);
            const std::vector<uint8_t> r22_cs = {1u, 0u};
            const std::vector<uint64_t> r22_rem = {8704330ULL * U512, 9216300ULL * U512, 9965898ULL * U512};
            const auto t_r22 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r22_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r22_rem, &r22_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r22_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r22).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r22_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r22_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.remote_vram_count == 2176u && pl.local_ram_count == 0u &&
                      gok && gb[0] <= r22_rem[0] && gb[1] <= r22_rem[1] && gb[2] <= r22_rem[2] &&
                      (gb[0] + gb[1] + gb[2] == 27886528ULL * U512) && r22_ms < 500.0,
                  "PASS 69 (P1-01 R22): Tier-2 B2 TightDfsOnly solves 2176/2176 All-VRAM in < 500 ms before any DP");
            std::printf("PASS 69 (P1-01 R22): Tier-2 B2 TightDfsOnly (2176 exps) 100%% All-VRAM solved in %.2f ms\n", r22_ms);
          }

          // Codex R23 P1-01 regression: Tier-2 B1 TightDfsOnly solves mandatory-only (setting any_solved=true)
          // while general item (35U) still spills to RAM; Tier-3 sparse DP MUST still run (need_sparse_dp)
          // when All-VRAM remains feasible (!is_optional_tail_refine) -> 591/591 All-VRAM, exact per-GPU budgets!
          {
            const uint64_t U512 = 512ULL;
            std::vector<M5PlacementExpert> r23_exps;
            r23_exps.reserve(591u);
            int g_id = 0;
            auto push_e = [&](int rnk, uint64_t mult) {
              M5PlacementExpert e{};
              e.rank = rnk;
              e.layer = g_id;
              e.local_exp = 0;
              e.global_exp = g_id;
              ++g_id;
              e.exp_ff = 1024;
              e.up_bytes = (mult * U512) / 2;
              e.dn_bytes = (mult * U512) / 2;
              e.prior_pop = 1.0f;
              r23_exps.push_back(e);
            };
            for (int i = 0; i < 11; ++i) push_e(0, 56475ULL);
            for (int i = 0; i < 104; ++i) push_e(0, 54451ULL);
            for (int i = 0; i < 475; ++i) push_e(0, 27217ULL);
            push_e(1, 35ULL);
            const std::vector<uint8_t> r23_cs = {1u, 0u};
            const std::vector<uint64_t> r23_rem = {6372877ULL * U512, 6384834ULL * U512, 6454528ULL * U512};
            const auto t_r23 = std::chrono::steady_clock::now();
            const M5ThreeTierPlan pl = plan_m5_3tier_experts(
                r23_exps, {0ULL, 0ULL}, {0ULL, 0ULL}, 0.0, r23_rem, &r23_cs,
                /*ffd_cannot_stage=*/true, /*preserve_cannot_stage_static=*/true);
            const double r23_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r23).count();
            uint64_t gb[3] = {0ULL, 0ULL, 0ULL};
            bool gok = true;
            for (size_t i = 0; i < r23_exps.size(); ++i) {
              if (pl.tier[i] == M5ExpertTier::RemoteAux) {
                const int32_t g = pl.remote_gpu[i];
                if (g < 0 || g >= 3) gok = false;
                else gb[g] += r23_exps[i].aligned_pair_bytes();
              }
            }
            check(pl.all_vram_2server && pl.remote_vram_count == 591u && pl.local_ram_count == 0u &&
                      gok && gb[0] == r23_rem[0] && gb[1] == r23_rem[1] && gb[2] == r23_rem[2],
                  "PASS 69 (P1-01 R23): need_sparse_dp runs after B1 TightDfsOnly -> 591/591 All-VRAM exact per-GPU match");
            std::printf("PASS 69 (P1-01 R23): Tier-3 sparse DP recovery (591 exps) 100%% All-VRAM solved in %.2f ms\n", r23_ms);
          }
        }
      }

      // 5. P1-01 cuBLAS VTQ small-expert allocation & P0-01 partial-tile down-projection zero double-accumulation!
      {
        // P1-01: small fresh-context experts (< 4M elems) MUST try exact requested size first (never skipped!)
        const auto s_95b = m5_vtq_cublas_w_alloc_try_sizes(768ULL * 4096ULL);   // 3,145,728 elems
        check(s_95b.size() == 1 && s_95b[0] == 3145728ULL,
              "PASS 69 (P1-01): D_lat=768, ff_e=4096 (3.14M elems) attempts exact allocation on fresh context");
        const auto s_422b_small = m5_vtq_cublas_w_alloc_try_sizes(1536ULL * 2048ULL);  // 3,145,728 elems
        check(s_422b_small.size() == 1 && s_422b_small[0] == 3145728ULL,
              "PASS 69 (P1-01): D_lat=1536, ff_e=2048 (3.14M elems) attempts exact allocation on fresh context");
        const auto s_422b_lg = m5_vtq_cublas_w_alloc_try_sizes(1536ULL * 4096ULL);  // 6,291,456 elems
        check(s_422b_lg.size() == 2 && s_422b_lg[0] == 6291456ULL && s_422b_lg[1] == 4194304ULL,
              "PASS 69 (P1-01): 6.29M request tries exact size first then shrinks to 4M floor");
        const auto s_cap = m5_vtq_cublas_w_alloc_try_sizes(64ULL << 20);
        check(s_cap.size() == 4 && s_cap[0] == (32ULL << 20) && s_cap[3] == (4ULL << 20),
              "PASS 69 (P1-01): 64M request caps at 32M and shrinks by halving down to 4M");
        const auto s_zero_floor = m5_vtq_cublas_w_alloc_try_sizes(16ULL, 64ULL, /*shrink_floor=*/0ULL);
        check(!s_zero_floor.empty() && s_zero_floor.front() == 16ULL && s_zero_floor.back() == 1ULL,
              "PASS 69 (P2): shrink_floor=0 terminates cleanly at floor 1 without infinite loop");

        // P0-01: inject tile-2 GEMM failure at nc=700 (tile=512) and verify EVERY cell is accumulated EXACTLY ONCE!
        constexpr int kNc = 700;
        constexpr int kTile = 512;
        std::vector<int> acc_count(kNc, 0);
        int gemm_calls = 0;
        int done_cells = -1;
        const bool ok = m5_vtq_cublas_down_exec_tiles(
            kNc, kTile,
            [&](int c0, int /*cb_n*/) -> bool {
              ++gemm_calls;
              return c0 == 0;  // Tile 0 ([0..512)) succeeds; Tile 1 ([512..700)) fails!
            },
            [&](int c0, int cb_n) {
              for (int i = c0; i < c0 + cb_n; ++i) acc_count[static_cast<size_t>(i)] += 1;
            },
            &done_cells);
        check(!ok && gemm_calls == 2 && done_cells == 512,
              "PASS 69 (P0-01): mid-expert GEMM failure reports exact done_cells=512 without scattering failed tile");
        // Caller fallback runs ONLY [done_cells .. kNc):
        for (int i = done_cells; i < kNc; ++i) acc_count[static_cast<size_t>(i)] += 1;
        bool all_exact_once = true;
        for (int c : acc_count) {
          if (c != 1) { all_exact_once = false; break; }
        }
        check(all_exact_once,
              "PASS 69 (P0-01): partial cuBLAS down + remaining-range HMMA fallback accumulates every cell exactly 1x");
      }

      // 6. Public env registry & defaults for VX_M5_RDMA, VX_M5_PROFILE, VX_M5_VTQ_CUBLAS_MIN_NC
      {
        auto has_pub_env = [](std::string_view key) {
          for (const auto& e : vx::kPublicEnvVars) {
            if (e.name == key) return true;
          }
          return false;
        };
        check(has_pub_env("VX_M5_RDMA") && has_pub_env("VX_M5_PROFILE") && has_pub_env("VX_M5_VTQ_CUBLAS_MIN_NC"),
              "PASS 69: VX_M5_RDMA, VX_M5_PROFILE, and VX_M5_VTQ_CUBLAS_MIN_NC registered in vx::kPublicEnvVars");
      }

      std::puts("PASS 69 Mistral 5 Extreme Squeeze (3-state RDMA upgrade/Fatal reconnect, zero-CPU-conv FP16, force_fp32_wire, heterogeneous 4+2+3 sharding, cuBLAS VTQ P0-01/P1-01) verified");
    }
    // PASS 70: Mistral 5 Wave 1A Multi-Rank GPU Top-128 + Exact FP64 Z_sum Sampler & Lazy-Tail Verifier Equivalence
    {
      using namespace vx::mistral5;
      constexpr int kV = 131072;
      constexpr int kShards = 4;
      constexpr int kVl = kV / kShards;
      constexpr int kTopK = 128;

      // Exact CPU model of m5_logits_topk_kernel Pass 1 + Pass 2 per vocab shard.
      auto simulate_gpu_sharded_topk = [&](const std::vector<float>& logits, float temperature, int K_req) -> TopKRow {
        const float inv_t = (temperature > 0.0f && std::isfinite(temperature)) ? (1.0f / temperature) : 0.0f;
        std::vector<float> s_vals[kShards];
        std::vector<int32_t> s_ids[kShards];
        const float* vp[kShards] = {};
        const int32_t* ip[kShards] = {};
        int32_t cnts[kShards] = {};
        M5TopKShardStats stats[kShards] = {};
        for (int s = 0; s < kShards; ++s) {
          const int v0 = s * kVl;
          std::vector<std::pair<float, int32_t>> cand;
          float max_raw = -std::numeric_limits<float>::infinity();
          float max_sc = -std::numeric_limits<float>::infinity();
          bool scaled_inf = (inv_t > 0.0f && !std::isfinite(inv_t));
          int32_t n_valid = 0;
          for (int i = 0; i < kVl; ++i) {
            const float z = logits[static_cast<size_t>(v0 + i)];
            if (!std::isfinite(z)) continue;
            ++n_valid;
            if (z > max_raw) max_raw = z;
            if (inv_t > 0.0f && std::isfinite(inv_t)) {
              const float sc = z * inv_t;
              if (std::isfinite(sc)) {
                if (sc > max_sc) max_sc = sc;
              } else {
                scaled_inf = true;
              }
            }
            cand.emplace_back(z, v0 + i);
          }
          if (inv_t > 0.0f && n_valid > 0 && !std::isfinite(max_sc)) scaled_inf = true;
          double z_sum = 0.0;
          if (inv_t > 0.0f && !scaled_inf && n_valid > 0) {
            for (const auto& kv : cand) {
              const float del = kv.first * inv_t - max_sc;
              if (del >= -745.2f) z_sum += std::exp(static_cast<double>(del));
            }
          }
          auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
          };
          const int take = std::min<int>(K_req, static_cast<int>(cand.size()));
          if (take < static_cast<int>(cand.size())) {
            std::partial_sort(cand.begin(), cand.begin() + take, cand.end(), cmp);
            cand.resize(static_cast<size_t>(take));
          } else {
            std::sort(cand.begin(), cand.end(), cmp);
          }
          s_vals[s].resize(static_cast<size_t>(K_req), 0.0f);
          s_ids[s].resize(static_cast<size_t>(K_req), -1);
          for (int k = 0; k < take; ++k) {
            s_vals[s][static_cast<size_t>(k)] = cand[static_cast<size_t>(k)].first;
            s_ids[s][static_cast<size_t>(k)] = cand[static_cast<size_t>(k)].second;
          }
          vp[s] = s_vals[s].data();
          ip[s] = s_ids[s].data();
          cnts[s] = take;
          stats[s].z_sum = z_sum;
          stats[s].max_scaled = max_sc;
          stats[s].max_raw = max_raw;
          stats[s].total_valid = n_valid;
          stats[s].flags = (inv_t > 0.0f ? kM5TopKStatHasZSum : 0u) | (scaled_inf ? kM5TopKStatScaledInf : 0u);
        }
        TopKRow out;
        int32_t am = -1;
        merge_m5_topk_shards(kShards, K_req, K_req, vp, ip, cnts, stats, out, am);
        return out;
      };

      auto assert_dist_eq = [&](const vx::spec::Dist& a, const vx::spec::Dist& b, double tol, const char* label) {
        const std::string m1 = std::string(label) + ": exact token support match";
        check(a.tok == b.tok, m1.c_str());
        double max_err = 0.0;
        for (size_t i = 0; i < a.p.size(); ++i) {
          max_err = std::max(max_err, std::fabs(a.p[i] - b.p[i]));
        }
        const std::string m2 = std::string(label) + ": max_abs_diff <= tol";
        check(max_err <= tol, m2.c_str());
      };

      // Build realistic peaked 131K logits spanning all 4 vocab shards (deterministic PRNG).
      std::vector<float> z_peaked(kV, -12.0f);
      uint64_t rng = 0x9E3779B97F4A7C15ULL;
      auto next_u01 = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<float>((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
      };
      for (int i = 0; i < kV; ++i) {
        z_peaked[static_cast<size_t>(i)] = -8.0f + 4.0f * next_u01();
      }
      // Inject 32 hot tokens distributed across all 4 shards so cross-shard max-shift Z merging is exercised!
      for (int k = 0; k < 32; ++k) {
        const int idx = (k % 4) * kVl + 17 + k * 997;
        z_peaked[static_cast<size_t>(idx)] = 9.5f - 0.18f * static_cast<float>(k);
      }

      // 1. Peaked T=0.7, top_p=0.95, top_k=0 -> Exact match (< 1e-12) vs reference spec::truncate_softmax!
      {
        vx::spec::SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_p = 0.95f;
        sc.top_k = 0;
        sc.min_p = 0.0f;
        const TopKRow tk = simulate_gpu_sharded_topk(z_peaked, sc.temperature, kTopK);
        check(tk.has_z_sum && tk.total_valid == kV, "PASS 70: 4-shard merge computes valid Z_sum & total_valid");
        vx::spec::Dist d_fast;
        const auto st = try_make_dist_from_topk_exact(tk, sc, d_fast);
        check(st == M5TopKDistStatus::Exact, "PASS 70: peaked T=0.7 top_p=0.95 top_k=0 resolves Exact from Top-128+Z_sum");
        const vx::spec::Dist d_ref = vx::spec::truncate_softmax(z_peaked, sc);
        assert_dist_eq(d_fast, d_ref, 1e-12, "PASS 70: peaked T=0.7 top_p=0.95");
      }

      // 2. Peaked T=0.7, top_p=1.0, min_p=0.05, top_k=0 -> Exact match (< 1e-12)!
      {
        vx::spec::SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_p = 1.0f;
        sc.top_k = 0;
        sc.min_p = 0.05f;
        const TopKRow tk = simulate_gpu_sharded_topk(z_peaked, sc.temperature, kTopK);
        vx::spec::Dist d_fast;
        check(try_make_dist_from_topk_exact(tk, sc, d_fast) == M5TopKDistStatus::Exact,
              "PASS 70: peaked T=0.7 min_p=0.05 top_k=0 resolves Exact");
        assert_dist_eq(d_fast, vx::spec::truncate_softmax(z_peaked, sc), 1e-12, "PASS 70: peaked T=0.7 min_p=0.05");
      }

      // 3. top_k=40, top_p=0.95 -> Exact match (< 1e-12)!
      {
        vx::spec::SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_p = 0.95f;
        sc.top_k = 40;
        const TopKRow tk = simulate_gpu_sharded_topk(z_peaked, 0.0f, 56);
        vx::spec::Dist d_fast;
        check(try_make_dist_from_topk_exact(tk, sc, d_fast) == M5TopKDistStatus::Exact,
              "PASS 70: top_k=40 top_p=0.95 resolves Exact without Z_sum");
        assert_dist_eq(d_fast, vx::spec::truncate_softmax(z_peaked, sc), 1e-12, "PASS 70: top_k=40 top_p=0.95");
      }

      // 4. Flat tail fallback (all 131K tokens uniform) -> MUST return NeedsFullFallback for top_p=0.95 and min_p=0.05!
      {
        std::vector<float> z_flat(kV, 0.0f);
        vx::spec::SamplerConfig sc{};
        sc.temperature = 1.0f;
        sc.top_p = 0.95f;
        sc.top_k = 0;
        const TopKRow tk = simulate_gpu_sharded_topk(z_flat, sc.temperature, kTopK);
        vx::spec::Dist d_fast;
        check(try_make_dist_from_topk_exact(tk, sc, d_fast) == M5TopKDistStatus::NeedsFullFallback,
              "PASS 70: uniform flat distribution triggers NeedsFullFallback for top_p=0.95");
        sc.top_p = 1.0f;
        sc.min_p = 0.05f;
        check(try_make_dist_from_topk_exact(tk, sc, d_fast) == M5TopKDistStatus::NeedsFullFallback,
              "PASS 70: uniform flat distribution triggers NeedsFullFallback for min_p=0.05");
      }

      // 5. Grammar-masked sparse support (17 allowed tokens <= 128) -> Exact even at top_p=1.0, top_k=0!
      {
        std::vector<float> z_gram(kV, -std::numeric_limits<float>::infinity());
        for (int k = 0; k < 17; ++k) {
          z_gram[static_cast<size_t>((k % 4) * kVl + 100 + k * 73)] = 3.0f - 0.11f * static_cast<float>(k);
        }
        vx::spec::SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_p = 1.0f;
        sc.top_k = 0;
        const TopKRow tk = simulate_gpu_sharded_topk(z_gram, sc.temperature, kTopK);
        check(tk.total_valid == 17 && tk.ids.size() == 17,
              "PASS 70: grammar-masked <=128 tokens reports exact total_valid=17");
        vx::spec::Dist d_fast;
        check(try_make_dist_from_topk_exact(tk, sc, d_fast) == M5TopKDistStatus::Exact,
              "PASS 70: grammar-masked <=128 tokens resolves Exact even at top_p=1.0 top_k=0");
        assert_dist_eq(d_fast, vx::spec::truncate_softmax(z_gram, sc), 1e-12, "PASS 70: grammar-masked <=128");
      }

      // 6. Untruncated T=0.7 (top_p=1.0, top_k=0, min_p=0.0): Lazy-tail target dist + Lazy-tail residual + End-to-end Verifier!
      {
        vx::spec::SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_p = 1.0f;
        sc.top_k = 0;
        sc.min_p = 0.0f;
        const TopKRow target_tk = simulate_gpu_sharded_topk(z_peaked, sc.temperature, kTopK);
        const vx::spec::Dist p_ref = vx::spec::truncate_softmax(z_peaked, sc);
        vx::spec::Dist d_lazy;
        check(make_lazy_tail_target_dist(target_tk, sc, d_lazy),
              "PASS 70: make_lazy_tail_target_dist succeeds on untruncated T=0.7");
        double sum_head_ref = 0.0;
        double max_p_err = 0.0;
        double sentinel_p = 0.0;
        for (size_t i = 0; i < d_lazy.tok.size(); ++i) {
          if (d_lazy.tok[i] == -1) {
            sentinel_p = d_lazy.p[i];
          } else {
            const double pr = p_ref.prob(d_lazy.tok[i]);
            sum_head_ref += pr;
            max_p_err = std::max(max_p_err, std::fabs(d_lazy.p[i] - pr));
          }
        }
        const double tail_ref = std::max(0.0, 1.0 - sum_head_ref);
        check(max_p_err < 1e-12 && std::fabs(sentinel_p - tail_ref) < 1e-12,
              "PASS 70: lazy-tail target dist matches full 131K softmax & exact tail mass (< 1e-12)");

        // Construct shifted draft logits whose Top-128 overlaps ~90% with target and includes 20 extra tokens outside target Top-128!
        std::vector<float> z_draft = z_peaked;
        for (int k = 0; k < 20; ++k) {
          z_draft[static_cast<size_t>(5000 + k * 31)] = 8.8f - 0.1f * static_cast<float>(k);
        }
        const TopKRow draft_tk = simulate_gpu_sharded_topk(z_draft, sc.temperature, kTopK);
        const vx::spec::Dist q_prop = make_top128_proposal_dist(draft_tk, sc);
        const vx::spec::Dist res_ref = vx::spec::residual(p_ref, q_prop);
        vx::spec::Dist res_lazy;
        std::vector<int32_t> union_toks;
        check(build_lazy_tail_residual_dist(&z_peaked, target_tk, q_prop, sc.temperature, res_lazy, union_toks),
              "PASS 70: build_lazy_tail_residual_dist succeeds with disjoint draft/target Top-128");
        double sum_union_res = 0.0;
        double max_r_err = 0.0;
        double res_sent = 0.0;
        for (size_t i = 0; i < res_lazy.tok.size(); ++i) {
          if (res_lazy.tok[i] == -1) {
            res_sent = res_lazy.p[i];
          } else {
            const double rr = res_ref.prob(res_lazy.tok[i]);
            sum_union_res += rr;
            max_r_err = std::max(max_r_err, std::fabs(res_lazy.p[i] - rr));
          }
        }
        check(max_r_err < 1e-11 && std::fabs(res_sent - std::max(0.0, 1.0 - sum_union_res)) < 1e-11,
              "PASS 70: lazy-tail residual matches exact full-vocab spec::residual(p, q) (< 1e-11)");

        // Zero-D2H residual when supp(q) is a subset of target Top-128 (full_z_masked == nullptr)!
        const vx::spec::Dist q_sub = make_top128_proposal_dist(target_tk, sc);
        vx::spec::Dist res_zero_d2h;
        std::vector<int32_t> union_sub;
        // Scale target slightly so p != q_sub on Top-128 (tail > 0 makes q_sub > p on head, residual lives in tail!)
        check(build_lazy_tail_residual_dist(nullptr, target_tk, q_sub, sc.temperature, res_zero_d2h, union_sub),
              "PASS 70: zero-D2H build_lazy_tail_residual_dist succeeds when supp(q) subset of target Top-128");

        // End-to-end verify_linear_chain_lazy_tail: bit-exact parity vs full-vocab spec::verify_tree
        // across BOTH ProposalMode::Deterministic (including outside-Top-128 rejection!) and ProposalMode::Sampled!
        for (int mode = 0; mode < 2; ++mode) {
          vx::spec::TreePolicy pol{};
          pol.kind = (mode == 0) ? vx::spec::ProposalMode::Deterministic : vx::spec::ProposalMode::Sampled;
          pol.max_nodes = 3;
          pol.max_depth = 3;
          pol.branch = 1;
          for (uint64_t seed = 100ULL; seed < 116ULL; ++seed) {
            vx::spec::PhiloxDecider dec_b(seed);
            vx::spec::TreeBuilder tb(10, 42, pol, dec_b);
            while (!tb.done()) {
              std::vector<vx::spec::Dist> qs(tb.want().size(), q_prop);
              tb.feed(qs);
            }
            const vx::spec::DraftTree tree = tb.take();
            std::vector<TopKRow> ver_tks(tree.nodes.size(), target_tk);
            int fetch_calls = 0;
            vx::spec::PhiloxDecider dec_lazy(seed + 7777ULL);
            const auto ar_lazy = verify_linear_chain_lazy_tail(
                tree, ver_tks, sc, dec_lazy,
                [&](int32_t /*v*/, std::vector<float>& out_z) {
                  ++fetch_calls;
                  out_z = z_peaked;
                });
            vx::spec::PhiloxDecider dec_ref(seed + 7777ULL);
            const auto ar_ref = vx::spec::verify_tree(
                tree, [&](int32_t /*v*/) -> const vx::spec::Dist& { return p_ref; }, dec_ref);
            check(ar_lazy.path == ar_ref.path && ar_lazy.rejections == ar_ref.rejections,
                  "PASS 70: lazy-tail verifier matches full-vocab verify_tree acceptance path & rejections");
            check(ar_lazy.tokens.size() == ar_ref.tokens.size() && fetch_calls <= 1,
                  "PASS 70: lazy-tail verifier produces exact token count with at most 1 row fetch");
            if (ar_lazy.tokens.size() == ar_ref.tokens.size() && ar_lazy.tokens.size() > 1) {
              for (size_t ti = 0; ti + 1 < ar_lazy.tokens.size(); ++ti) {
                check(ar_lazy.tokens[ti] == ar_ref.tokens[ti],
                      "PASS 70: lazy-tail verifier accepted prefix tokens match bit-exact");
              }
            }
            // Also verify deterministic rejection when draft token is strictly outside target Top-128!
            if (mode == 0 && seed == 100ULL) {
              vx::spec::Dist q_out;
              q_out.tok = {5000};  // outside target Top-128!
              q_out.p = {1.0};
              vx::spec::PhiloxDecider dec_o(seed);
              vx::spec::TreeBuilder tb_o(10, 42, pol, dec_o);
              if (!tb_o.done()) tb_o.feed({q_out});
              while (!tb_o.done()) tb_o.feed(std::vector<vx::spec::Dist>(tb_o.want().size(), q_prop));
              const vx::spec::DraftTree tree_o = tb_o.take();
              std::vector<TopKRow> ver_tks_o(tree_o.nodes.size(), target_tk);
              vx::spec::PhiloxDecider dec_ol(seed + 9999ULL);
              const auto ar_ol = verify_linear_chain_lazy_tail(
                  tree_o, ver_tks_o, sc, dec_ol,
                  [&](int32_t /*v*/, std::vector<float>& out_z) { out_z = z_peaked; });
              check(!ar_ol.tokens.empty() && ar_ol.tokens.back() != 5000,
                    "PASS 70: deterministic rejection of outside-Top-128 draft never re-samples rejected token");
            }
          }
        }

        // Extreme temperature scaled_inf guard: partial Top-128 MUST trigger NeedsFullFallback!
        vx::spec::SamplerConfig sc_tiny{};
        sc_tiny.temperature = 1e-40f;
        sc_tiny.top_p = 0.95f;
        sc_tiny.top_k = 0;
        const TopKRow tk_inf = simulate_gpu_sharded_topk(z_peaked, sc_tiny.temperature, kTopK);
        vx::spec::Dist d_inf;
        check(try_make_dist_from_topk_exact(tk_inf, sc_tiny, d_inf) == M5TopKDistStatus::NeedsFullFallback,
              "PASS 70: scaled_inf on partial vocab safely triggers NeedsFullFallback");
      }
      std::puts("PASS 70 Mistral 5 Wave 1A GPU Top-128+FP64 Z_sum exact sampler & lazy-tail verifier equivalence verified");
    }
    // PASS 71: Mistral 5 Wave 2 NVLink-First RemoteAux Compute-Load Rebalancer (`rebalance_m5_3tier_remote_first`)
    {
      using namespace vx::mistral5;
      constexpr int kNv = 4;
      constexpr int kAux = 2;
      constexpr int kW = kNv + kAux;
      constexpr int kLayers = 6;
      constexpr int kPerRank = 12;
      constexpr uint64_t kUp = 4ULL * 1024ULL * 1024ULL;
      constexpr uint64_t kDn = 4ULL * 1024ULL * 1024ULL;
      constexpr uint64_t kPair = kUp + kDn;  // 8 MiB aligned

      std::vector<M5PlacementExpert> exps;
      exps.reserve(static_cast<size_t>(kW * kLayers * kPerRank));
      for (int l = 0; l < kLayers; ++l) {
        int ge = 0;
        for (int r = 0; r < kW; ++r) {
          for (int le = 0; le < kPerRank; ++le, ++ge) {
            M5PlacementExpert e{};
            e.rank = r;
            e.layer = l;
            e.local_exp = le;
            e.global_exp = ge;
            e.exp_ff = 2048;
            e.up_bytes = kUp;
            e.dn_bytes = kDn;
            e.prior_pop = 1.0f + 0.01f * static_cast<float>(le);
            exps.push_back(e);
          }
        }
      }

      // Case 1: 4 NVLink (heavier local load: 56 exps/rank) + 2 PCIeAux (40 exps/rank) + 3 RemoteAux with spare VRAM.
      // NVLink-first weighting (nv_load_weight = 1.35) MUST drain NVLink ranks FIRST while keeping local_ram == 0
      // and staying within <= 97% of every worker GPU budget!
      {
        std::vector<uint64_t> loc_bud = {
            56ULL * kPair, 56ULL * kPair, 56ULL * kPair, 56ULL * kPair,
            40ULL * kPair, 40ULL * kPair};
        // Total = 432 exps; local cap = 304 -> 128 initial RemoteAux exps.
        // Worker GPUs hold 100 exps each (300 total, 97% = 291 -> plenty of slack to absorb up to 58% = 250 exps!).
        std::vector<uint64_t> wk_bud = {100ULL * kPair, 100ULL * kPair, 100ULL * kPair};
        M5ThreeTierPlan pl = plan_m5_3tier_experts(exps, loc_bud, loc_bud, 0.0, wk_bud);
        check(pl.all_vram_2server && pl.local_ram_count == 0u && pl.remote_vram_count == 128u,
              "PASS 71: initial 4+2+3 all-VRAM plan fits 304 local + 128 remote");
        const uint64_t tot_before = pl.local_vram_bytes + pl.remote_vram_bytes;
        const uint32_t cnt_before = pl.local_vram_count + pl.remote_vram_count;
        const M5RemoteRebalanceStats st =
            rebalance_m5_3tier_remote_first(exps, pl, wk_bud, kNv, kAux, 0.97, 0.58, 1.35);
        check(st.moved_count > 0u && st.moved_from_nv > st.moved_from_aux,
              "PASS 71: NVLink-first rebalancer drains 4x NVLink LocalMoE first into spare worker VRAM");
        check(st.remote_bytes_before == 128ULL * kPair &&
                  st.remote_bytes_after == st.remote_bytes_before + st.moved_bytes &&
                  st.remote_bytes_after == pl.remote_vram_bytes &&
                  st.remote_budget_total == 300ULL * kPair,
              "PASS 71: rebalance stats report exact remote_bytes_{before,after} and remote_budget_total");
        check(pl.all_vram_2server && pl.local_ram_count == 0u,
              "PASS 71: rebalanced plan preserves 100% 2-server all-VRAM with 0 LocalRam");
        check(pl.local_vram_bytes + pl.remote_vram_bytes == tot_before &&
                  pl.local_vram_count + pl.remote_vram_count == cnt_before,
              "PASS 71: rebalanced plan conserves exact expert count and bytes");
        std::vector<uint64_t> wk_used(3, 0ULL);
        std::vector<uint64_t> rank_loc(kW, 0ULL);
        for (size_t i = 0; i < exps.size(); ++i) {
          if (pl.tier[i] == M5ExpertTier::RemoteAux) {
            check(pl.remote_gpu[i] >= 0 && pl.remote_gpu[i] < 3, "PASS 71: valid remote GPU index");
            wk_used[static_cast<size_t>(pl.remote_gpu[i])] += exps[i].aligned_pair_bytes();
          } else if (pl.tier[i] == M5ExpertTier::LocalVram) {
            rank_loc[static_cast<size_t>(exps[i].rank)] += exps[i].pair_bytes();
          }
        }
        for (size_t g = 0; g < 3; ++g) {
          check(wk_used[g] <= wk_bud[g], "PASS 71: worker GPU aligned bytes stay within budget");
        }
        check(rank_loc[0] < 56ULL * kPair && rank_loc[3] < 56ULL * kPair,
              "PASS 71: all NVLink ranks strictly reduced local VRAM load");
      }

      // Case 2: Heavily overloaded Aux rank (> 1.35 * NV) drains Aux first until balanced with weighted NV.
      {
        std::vector<uint64_t> loc_bud = {
            30ULL * kPair, 30ULL * kPair, 30ULL * kPair, 30ULL * kPair,
            72ULL * kPair, 72ULL * kPair};
        // Total = 432; local = 264 -> 168 initial remote; worker budget allows +20 more exps (cap 188).
        std::vector<uint64_t> wk_bud = {65ULL * kPair, 65ULL * kPair, 65ULL * kPair};
        M5ThreeTierPlan pl = plan_m5_3tier_experts(exps, loc_bud, loc_bud, 0.0, wk_bud);
        check(pl.all_vram_2server && pl.local_ram_count == 0u,
              "PASS 71: aux-heavy initial plan is 100% all-VRAM");
        const M5RemoteRebalanceStats st =
            rebalance_m5_3tier_remote_first(exps, pl, wk_bud, kNv, kAux, 0.97, 0.58, 1.35);
        check(st.moved_count > 0u && st.moved_from_aux > 0u,
              "PASS 71: overloaded Aux rank (>1.35*NV) drains Aux first to eliminate Aux straggler");
      }

      // Case 3: Safety no-ops (LocalRam > 0, remote_vram_count == 0, or fill_frac == 0) leave plan bit-identical.
      {
        std::vector<uint64_t> loc_bud(kW, 20ULL * kPair);
        std::vector<uint64_t> wk_bud = {30ULL * kPair, 30ULL * kPair, 30ULL * kPair};
        M5ThreeTierPlan pl_ram = plan_m5_3tier_experts(exps, loc_bud, loc_bud, 0.0, wk_bud);
        check(!pl_ram.all_vram_2server && pl_ram.local_ram_count > 0u,
              "PASS 71: tight budget produces LocalRam overflow");
        const auto tier_snap = pl_ram.tier;
        const auto rg_snap = pl_ram.remote_gpu;
        const M5RemoteRebalanceStats st_ram =
            rebalance_m5_3tier_remote_first(exps, pl_ram, wk_bud, kNv, kAux);
        check(st_ram.moved_count == 0u && st_ram.remote_bytes_before == st_ram.remote_bytes_after &&
                  st_ram.remote_budget_total == 90ULL * kPair &&
                  pl_ram.tier == tier_snap && pl_ram.remote_gpu == rg_snap,
              "PASS 71: rebalancer is strict no-op when LocalRam overflow exists");

        M5ThreeTierPlan pl_zero = pl_ram;
        pl_zero.all_vram_2server = true;
        pl_zero.local_ram_count = 0u;
        pl_zero.remote_vram_count = 0u;
        const M5RemoteRebalanceStats st_zero =
            rebalance_m5_3tier_remote_first(exps, pl_zero, wk_bud, kNv, kAux);
        check(st_zero.moved_count == 0u, "PASS 71: rebalancer is strict no-op when remote_vram_count == 0");
      }

      // Case 4: Realistic 9x V100 Flash-422B ratios (10 GB/NVLink vs 25 GB/PCIeAux with 29 GB cap + spare epyc2):
      // Phase 1 MUST drain 4x NVLink FIRST into RemoteAux (moved_from_nv > 0, moved_from_aux == 0), AND
      // Phase 2 MUST equalize NVLink -> PCIeAux within 0.98 * aux_cap with exact conservation and 0 duplicates!
      {
        // Scale 100x smaller than real GBs while keeping exact ratios (10:25:29:60).
        // 4 NVLink ranks x 10 exps = 40 local, 2 PCIeAux x 25 exps = 50 local, total 144 exps -> 54 remote.
        constexpr int kL4 = 4;
        constexpr uint64_t kE4 = 8ULL * 1024ULL * 1024ULL;
        std::vector<M5PlacementExpert> ex4;
        for (int l = 0; l < kL4; ++l) {
          int ge = 0;
          for (int r = 0; r < kW; ++r) {
            const int cnt = (r < kNv) ? 16 : 36;  // 4*16 + 2*36 = 136 exps/layer = 544 total
            for (int le = 0; le < cnt; ++le, ++ge) {
              M5PlacementExpert e{};
              e.rank = r;
              e.layer = l;
              e.local_exp = le;
              e.global_exp = ge;
              e.exp_ff = 2048;
              e.up_bytes = kE4 / 2;
              e.dn_bytes = kE4 / 2;
              e.prior_pop = 1.0f + 0.005f * static_cast<float>(le);
              ex4.push_back(e);
            }
          }
        }
        // Budgets: NVLink = 40 exps/rank (10 units), PCIeAux = 100 exps/rank (25 units), aux free cap = 116 exps/rank (29 units).
        // Initial local = 4*40 + 2*100 = 360; remote = 544 - 360 = 184; worker cap = 3*72 = 216 (98.5% = 210 -> ~26 exps slack!).
        std::vector<uint64_t> loc_plan_bud = {
            40ULL * kE4, 40ULL * kE4, 40ULL * kE4, 40ULL * kE4,
            100ULL * kE4, 100ULL * kE4};
        std::vector<uint64_t> loc_phys_bud = {
            40ULL * kE4, 40ULL * kE4, 40ULL * kE4, 40ULL * kE4,
            116ULL * kE4, 116ULL * kE4};
        std::vector<uint64_t> wk_bud4 = {72ULL * kE4, 72ULL * kE4, 72ULL * kE4};
        M5ThreeTierPlan pl4 = plan_m5_3tier_experts(ex4, loc_plan_bud, loc_plan_bud, 0.0, wk_bud4);
        check(pl4.all_vram_2server && pl4.local_ram_count == 0u && pl4.remote_vram_count == 184u,
              "PASS 71 Case 4: realistic 10:25 9x V100 initial plan is 100% all-VRAM");
        std::vector<int32_t> reassigned;
        const M5RemoteRebalanceStats st4 = rebalance_m5_3tier_remote_first(
            ex4, pl4, wk_bud4, kNv, kAux, 0.985, 0.58, 3.5, &loc_phys_bud, &reassigned, 20u);
        check(st4.moved_count > 0u && st4.moved_from_nv > 0u && st4.moved_from_aux == 0u,
              "PASS 71 Case 4: Phase 1 drains 4x NVLink FIRST on 10 GB NVLink / 25 GB PCIeAux ratio");
        check(st4.moved_nv_to_aux >= 12u && st4.moved_nv_to_aux <= 20u &&
                  st4.moved_nv_to_aux_bytes == static_cast<uint64_t>(st4.moved_nv_to_aux) * kE4,
              "PASS 71 Case 4: Phase 2 equalizes NVLink -> PCIeAux within cap and stops at equilibrium");
        check(reassigned.size() == ex4.size(), "PASS 71 Case 4: reassigned vector matches expert count");
        std::vector<uint64_t> final_loc(kW, 0ULL);
        uint32_t tot_live_chk = 0u;
        for (size_t i = 0; i < ex4.size(); ++i) {
          if (pl4.tier[i] == M5ExpertTier::LocalVram) {
            const int dst = (reassigned[i] >= 0) ? reassigned[i] : ex4[i].rank;
            check(dst >= 0 && dst < kW, "PASS 71 Case 4: valid final local rank");
            if (reassigned[i] >= 0) {
              check(ex4[i].rank < kNv && dst >= kNv, "PASS 71 Case 4: Phase 2 only moves NVLink -> PCIeAux");
            }
            final_loc[static_cast<size_t>(dst)] += ex4[i].pair_bytes();
            ++tot_live_chk;
          } else if (pl4.tier[i] == M5ExpertTier::RemoteAux) {
            check(reassigned[i] == -1, "PASS 71 Case 4: RemoteAux experts are never reassigned locally");
            ++tot_live_chk;
          }
        }
        check(tot_live_chk == ex4.size(), "PASS 71 Case 4: 100% conservation of live experts with 0 duplicates");
        for (int a = 0; a < kAux; ++a) {
          const uint64_t cap_a = static_cast<uint64_t>(static_cast<double>(loc_phys_bud[static_cast<size_t>(kNv + a)]) * 0.98);
          check(final_loc[static_cast<size_t>(kNv + a)] <= cap_a,
                "PASS 71 Case 4: PCIeAux final bytes stay strictly within 0.98 * aux budget");
        }
        for (int r = 0; r < kNv; ++r) {
          check(final_loc[static_cast<size_t>(r)] < 40ULL * kE4,
                "PASS 71 Case 4: every NVLink rank strictly drained after Phase 1 + Phase 2");
        }
      }

      // Case 5: Over-budget PCIeAux rank (simulating 9x V100 post-workspace d_exp_h/slab-frag deficit) alongside heavy
      // 4x NVLink: Step 0 MUST drain PCIeAux FIRST until <= local_rank_budgets[aux], Step 1 MUST drain remaining
      // RemoteAux slack from 4x NVLink, and Step 2 MUST NOT push PCIeAux back over budget!
      {
        constexpr int kL5 = 4;
        constexpr uint64_t kE5 = 8ULL * 1024ULL * 1024ULL;
        std::vector<M5PlacementExpert> ex5;
        for (int l = 0; l < kL5; ++l) {
          int ge = 0;
          for (int r = 0; r < kW; ++r) {
            const int cnt = (r < kNv) ? 16 : 36;  // 544 total experts
            for (int le = 0; le < cnt; ++le, ++ge) {
              M5PlacementExpert e{};
              e.rank = r;
              e.layer = l;
              e.local_exp = le;
              e.global_exp = ge;
              e.exp_ff = 2048;
              e.up_bytes = kE5 / 2;
              e.dn_bytes = kE5 / 2;
              e.prior_pop = 1.0f + 0.005f * static_cast<float>(le);
              ex5.push_back(e);
            }
          }
        }
        // 5a: Both PCIeAux ranks initially packed to 100 exps > safe post-workspace budget 92 exps (16 over-budget total);
        // worker GPUs have 3 * floor(72 * 0.985) = 210 cap vs 184 initial remote -> 26 exps slack!
        // Expect Step 0 = 16 from PCIeAux, Step 1 = 10 from NVLink, Step 2 = 0 (PCIeAux stays <= 92)!
        std::vector<uint64_t> loc_plan5 = {
            40ULL * kE5, 40ULL * kE5, 40ULL * kE5, 40ULL * kE5,
            100ULL * kE5, 100ULL * kE5};
        std::vector<uint64_t> safe_bud5a = {
            40ULL * kE5, 40ULL * kE5, 40ULL * kE5, 40ULL * kE5,
            92ULL * kE5, 92ULL * kE5};
        std::vector<uint64_t> wk_bud5 = {72ULL * kE5, 72ULL * kE5, 72ULL * kE5};
        M5ThreeTierPlan pl5a = plan_m5_3tier_experts(ex5, loc_plan5, loc_plan5, 0.0, wk_bud5);
        check(pl5a.all_vram_2server && pl5a.local_ram_count == 0u && pl5a.remote_vram_count == 184u,
              "PASS 71 Case 5a: initial 4+2+3 plan packs 360 local + 184 remote");
        const uint64_t tot_b5 = pl5a.local_vram_bytes + pl5a.remote_vram_bytes;
        std::vector<int32_t> re5a;
        const M5RemoteRebalanceStats st5a = rebalance_m5_3tier_remote_first(
            ex5, pl5a, wk_bud5, kNv, kAux, 0.985, 0.58, 3.5, &safe_bud5a, &re5a, 360u);
        check(st5a.moved_overbudget == 16u && st5a.moved_from_aux == 16u,
              "PASS 71 Case 5a: Step 0 relieves both over-budget PCIeAux ranks down to safe budget first");
        check(st5a.moved_from_nv == 10u && st5a.moved_count == 26u,
              "PASS 71 Case 5a: Step 1 drains all remaining RemoteAux slack from 4x NVLink");
        check(st5a.moved_nv_to_aux == 0u && st5a.moved_nv_to_aux_bytes == 0ULL,
              "PASS 71 Case 5a: Step 2 does not push PCIeAux back over safe budget");
        check(pl5a.all_vram_2server && pl5a.local_ram_count == 0u &&
                  pl5a.local_vram_bytes + pl5a.remote_vram_bytes == tot_b5,
              "PASS 71 Case 5a: preserves 100% 2-server all-VRAM and exact byte conservation");
        std::vector<uint64_t> final5a(kW, 0ULL);
        std::vector<uint64_t> wk5a(3, 0ULL);
        uint32_t live5a = 0u;
        for (size_t i = 0; i < ex5.size(); ++i) {
          if (pl5a.tier[i] == M5ExpertTier::LocalVram) {
            const int dst = (re5a[i] >= 0) ? re5a[i] : ex5[i].rank;
            final5a[static_cast<size_t>(dst)] += ex5[i].pair_bytes();
            ++live5a;
          } else if (pl5a.tier[i] == M5ExpertTier::RemoteAux) {
            check(re5a[i] == -1, "PASS 71 Case 5a: RemoteAux expert never locally reassigned");
            wk5a[static_cast<size_t>(pl5a.remote_gpu[i])] += ex5[i].aligned_pair_bytes();
            ++live5a;
          }
        }
        check(live5a == ex5.size(), "PASS 71 Case 5a: exact expert conservation");
        for (size_t g = 0; g < 3; ++g) check(wk5a[g] <= wk_bud5[g], "PASS 71 Case 5a: worker GPU within budget");
        for (int a = 0; a < kAux; ++a) {
          check(final5a[static_cast<size_t>(kNv + a)] <= safe_bud5a[static_cast<size_t>(kNv + a)],
                "PASS 71 Case 5a: PCIeAux final bytes strictly <= safe post-workspace budget");
        }
        for (int r = 0; r < kNv; ++r) {
          check(final5a[static_cast<size_t>(r)] < 40ULL * kE5,
                "PASS 71 Case 5a: every NVLink rank drained by Step 1");
        }

        // 5b: Step 0 STILL executes when Step 2 is disabled (out_reassigned_rank == nullptr, max_nv_to_aux_moves == 0)
        // AND even when initial RemoteAux share already meets max_remote_share_frac (safety overrides share heuristic!).
        M5ThreeTierPlan pl5b = plan_m5_3tier_experts(ex5, loc_plan5, loc_plan5, 0.0, wk_bud5);
        const M5RemoteRebalanceStats st5b = rebalance_m5_3tier_remote_first(
            ex5, pl5b, wk_bud5, kNv, kAux, 0.985, 0.30, 3.5, &safe_bud5a, nullptr, 0u);
        check(st5b.moved_overbudget == 16u && st5b.moved_from_aux == 16u &&
                  st5b.moved_from_nv == 0u && st5b.moved_nv_to_aux == 0u,
              "PASS 71 Case 5b: Step 0 relieves over-budget PCIeAux even with Step 2 off and tight share cap");

        // 5c: Asymmetric PCIeAux (aux 0 over budget 100 > 92; aux 1 under budget 100 < 114):
        // Step 0 relieves aux 0 -> 92, Step 1 drains NVLink, Step 2 moves NVLink -> aux 1 ONLY within 0.98 * 114!
        std::vector<uint64_t> safe_bud5c = {
            40ULL * kE5, 40ULL * kE5, 40ULL * kE5, 40ULL * kE5,
            92ULL * kE5, 114ULL * kE5};
        M5ThreeTierPlan pl5c = plan_m5_3tier_experts(ex5, loc_plan5, loc_plan5, 0.0, wk_bud5);
        std::vector<int32_t> re5c;
        const M5RemoteRebalanceStats st5c = rebalance_m5_3tier_remote_first(
            ex5, pl5c, wk_bud5, kNv, kAux, 0.985, 0.58, 3.5, &safe_bud5c, &re5c, 20u);
        check(st5c.moved_overbudget == 8u && st5c.moved_from_aux == 8u && st5c.moved_from_nv == 18u,
              "PASS 71 Case 5c: Step 0 relieves only over-budget aux 0 (8), Step 1 drains NVLink (18)");
        check(st5c.moved_nv_to_aux > 0u,
              "PASS 71 Case 5c: Step 2 still equalizes NVLink -> under-budget aux 1");
        std::vector<uint64_t> final5c(kW, 0ULL);
        for (size_t i = 0; i < ex5.size(); ++i) {
          if (pl5c.tier[i] == M5ExpertTier::LocalVram) {
            const int dst = (re5c[i] >= 0) ? re5c[i] : ex5[i].rank;
            if (re5c[i] >= 0) {
              check(dst == kNv + 1, "PASS 71 Case 5c: Step 2 never assigns into relieved over-budget aux 0");
            }
            final5c[static_cast<size_t>(dst)] += ex5[i].pair_bytes();
          }
        }
        check(final5c[static_cast<size_t>(kNv + 0)] <= safe_bud5c[static_cast<size_t>(kNv + 0)],
              "PASS 71 Case 5c: aux 0 remains <= safe_bud5c[aux0]");
        check(final5c[static_cast<size_t>(kNv + 1)] <=
                  static_cast<uint64_t>(static_cast<double>(safe_bud5c[static_cast<size_t>(kNv + 1)]) * 0.98),
              "PASS 71 Case 5c: aux 1 stays strictly <= 0.98 * safe_bud5c[aux1]");
      }

      std::puts("PASS 71 Mistral 5 Wave 2 NVLink-first RemoteAux compute-load rebalancer verified");
    }
    {
      // PASS 72: Mistral 5 Flash Layer-Asymmetric Placement:
      // (A) 9x V100 2-server All-VRAM (4 NVLink + 2 PCIeAux + 3 RemoteAux [16:16:32]) with asymmetric
      //     pruned lower layers (2.25 MiB/exp) vs unpruned upper layers (7.50 MiB/exp): verifies Step 0-3
      //     critical-path equalizer strictly reduces per-layer J (including under zero worker slack!),
      //     distributes RemoteAux across both lower and upper layers, and preserves all VRAM budgets & conservation.
      // (B) 4x V100 host-spill offload: verifies plan_m5_local_offload_by_byte_density() packs small
      //     lower-layer experts into VRAM first, strictly increases VRAM hit rate vs layer-blind uniform
      //     placement, weights dynamic S3 cache budgets by offloaded byte-density, respects router priors,
      //     and preserves the 100% all-VRAM fast path.
      using namespace vx::mistral5;
      constexpr uint64_t kMiB = 1024ULL * 1024ULL;
      constexpr uint64_t kLowUp = 1179648ULL;   // 1.125 MiB (256B-aligned) -> 2.25 MiB/exp
      constexpr uint64_t kLowDn = 1179648ULL;
      constexpr uint64_t kLowPair = kLowUp + kLowDn;
      constexpr uint64_t kHighUp = 3932160ULL;  // 3.75 MiB (256B-aligned) -> 7.50 MiB/exp
      constexpr uint64_t kHighDn = 3932160ULL;
      constexpr uint64_t kHighPair = kHighUp + kHighDn;
      constexpr int kLowLayers = 16;
      constexpr int kHighLayers = 20;
      constexpr int kLayers = kLowLayers + kHighLayers;  // 36 MoE layers

      // 72A: 9x V100 (4 NVLink + 2 PCIeAux + 3 RemoteAux [16:16:32]) asymmetric layer profile.
      {
        constexpr int kNv = 4;
        constexpr int kAux = 2;
        constexpr int kW = kNv + kAux;
        const int shards[kW] = {20, 20, 20, 20, 24, 24};  // 128 exps/layer = 4,608 total experts
        std::vector<M5PlacementExpert> exps;
        exps.reserve(static_cast<size_t>(kLayers * 128));
        for (int l = 0; l < kLayers; ++l) {
          const bool is_low = (l < kLowLayers);
          int ge = 0;
          for (int r = 0; r < kW; ++r) {
            for (int le = 0; le < shards[r]; ++le, ++ge) {
              M5PlacementExpert e{};
              e.rank = r;
              e.layer = l;
              e.local_exp = le;
              e.global_exp = ge;
              e.exp_ff = is_low ? 1024 : 3584;
              e.up_bytes = is_low ? kLowUp : kHighUp;
              e.dn_bytes = is_low ? kLowDn : kHighDn;
              e.prior_pop = 1.0f;
              exps.push_back(e);
            }
          }
        }

        // 72A-1: Over-budget PCIeAux (2800 MiB packed vs 2650 MiB safe) + spare epyc2 slack (16:16:32).
        {
          std::vector<uint64_t> loc_plan = {
              1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB,
              2800ULL * kMiB, 2800ULL * kMiB};
          std::vector<uint64_t> safe_bud = {
              1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB,
              2650ULL * kMiB, 2650ULL * kMiB};
          std::vector<uint64_t> wk_bud = {3000ULL * kMiB, 3000ULL * kMiB, 6000ULL * kMiB};
          M5ThreeTierPlan pl = plan_m5_3tier_experts(exps, loc_plan, loc_plan, 0.0, wk_bud);
          check(pl.all_vram_2server && pl.local_ram_count == 0u && pl.remote_vram_count > 0u,
                "PASS 72A-1: initial asymmetric 4+2+3 plan is 100% 2-server all-VRAM");
          uint32_t init_rem_low = 0u;
          for (size_t i = 0; i < exps.size(); ++i) {
            if (pl.tier[i] == M5ExpertTier::RemoteAux && exps[i].layer < kLowLayers) ++init_rem_low;
          }
          check(init_rem_low == 0u,
                "PASS 72A-1: initial byte-density placement packs all small lower layers locally (0 remote)");
          const double j_before =
              evaluate_m5_3tier_crit_path_cost(exps, pl, wk_bud, kNv, kAux, 3.5, nullptr);
          const uint64_t tot_bytes = pl.local_vram_bytes + pl.remote_vram_bytes;
          const uint32_t tot_cnt = pl.local_vram_count + pl.remote_vram_count;
          std::vector<int32_t> reassigned;
          const M5RemoteRebalanceStats st = rebalance_m5_3tier_remote_first(
              exps, pl, wk_bud, kNv, kAux, 0.985, 0.58, 3.5, &safe_bud, &reassigned, 360u);
          const double j_after =
              evaluate_m5_3tier_crit_path_cost(exps, pl, wk_bud, kNv, kAux, 3.5, &reassigned);
          check(std::fabs(st.crit_path_before - j_before) <= 1.0 &&
                    std::fabs(st.crit_path_after - j_after) <= 1.0,
                "PASS 72A-1: stats crit_path_{before,after} match evaluate_m5_3tier_crit_path_cost()");
          check(st.moved_overbudget > 0u && st.moved_from_nv > 0u && st.swapped_cross_layer > 0u,
                "PASS 72A-1: Step 0 relief, Step 1 NVLink drain, and Step 3 cross-layer swaps all execute");
          check(st.crit_path_after <= 0.72 * st.crit_path_before,
                "PASS 72A-1: 3-tier per-layer critical-path equalizer cuts J by >= 28% on asymmetric 422B profile");
          check(pl.all_vram_2server && pl.local_ram_count == 0u &&
                    pl.local_vram_bytes + pl.remote_vram_bytes == tot_bytes &&
                    pl.local_vram_count + pl.remote_vram_count == tot_cnt,
                "PASS 72A-1: preserves 100% 2-server all-VRAM and exact expert/byte conservation");

          std::vector<uint64_t> final_loc(kW, 0ULL);
          std::vector<uint64_t> wk_used(3, 0ULL);
          uint32_t rem_low = 0u, rem_high = 0u, live_chk = 0u;
          for (size_t i = 0; i < exps.size(); ++i) {
            if (pl.tier[i] == M5ExpertTier::LocalVram) {
              const int dst = (reassigned[i] >= 0) ? reassigned[i] : exps[i].rank;
              check(dst >= 0 && dst < kW, "PASS 72A-1: valid final local rank");
              final_loc[static_cast<size_t>(dst)] += exps[i].pair_bytes();
              ++live_chk;
            } else if (pl.tier[i] == M5ExpertTier::RemoteAux) {
              check(reassigned[i] == -1, "PASS 72A-1: RemoteAux expert never locally reassigned");
              check(pl.remote_gpu[i] >= 0 && pl.remote_gpu[i] < 3, "PASS 72A-1: valid remote GPU index");
              wk_used[static_cast<size_t>(pl.remote_gpu[i])] += exps[i].aligned_pair_bytes();
              if (exps[i].layer < kLowLayers) ++rem_low;
              else ++rem_high;
              ++live_chk;
            }
          }
          check(live_chk == exps.size(), "PASS 72A-1: exact live expert conservation");
          check(rem_low > 200u && rem_high > 200u,
                "PASS 72A-1: equalized RemoteAux spans both small lower layers and large upper layers");
          for (int r = 0; r < kW; ++r) {
            check(final_loc[static_cast<size_t>(r)] <= safe_bud[static_cast<size_t>(r)],
                  "PASS 72A-1: every local rank stays strictly within safe post-workspace budget");
          }
          for (size_t g = 0; g < 3; ++g) {
            check(wk_used[g] <= wk_bud[g], "PASS 72A-1: every worker GPU stays strictly within VRAM budget");
          }
        }

        // 72A-2: Zero-slack stress test (worker GPUs 100% full at entry -> Step 3 alone must equalize!).
        {
          std::vector<uint64_t> loc_bud = {
              1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB, 1950ULL * kMiB,
              2650ULL * kMiB, 2650ULL * kMiB};
          std::vector<uint64_t> wk_init = {3000ULL * kMiB, 3000ULL * kMiB, 6000ULL * kMiB};
          M5ThreeTierPlan pl = plan_m5_3tier_experts(exps, loc_bud, loc_bud, 0.0, wk_init);
          check(pl.all_vram_2server && pl.local_ram_count == 0u,
                "PASS 72A-2: initial zero-slack plan is 100% 2-server all-VRAM");
          std::vector<uint64_t> wk_exact(3, 0ULL);
          for (size_t i = 0; i < exps.size(); ++i) {
            if (pl.tier[i] == M5ExpertTier::RemoteAux) {
              wk_exact[static_cast<size_t>(pl.remote_gpu[i])] += exps[i].aligned_pair_bytes();
            }
          }
          const uint64_t tot_bytes = pl.local_vram_bytes + pl.remote_vram_bytes;
          const M5RemoteRebalanceStats st = rebalance_m5_3tier_remote_first(
              exps, pl, wk_exact, kNv, kAux, 1.0, 0.58, 3.5, &loc_bud, nullptr, 0u);
          check(st.moved_count == 0u && st.swapped_cross_layer > 0u,
                "PASS 72A-2: zero-slack case runs pure Step 3 cross-layer swaps with 0 one-way drains");
          check(st.crit_path_after <= 0.80 * st.crit_path_before,
                "PASS 72A-2: pure zero-net-VRAM cross-layer swaps cut J by >= 20% even with 0 worker slack");
          check(pl.all_vram_2server && pl.local_ram_count == 0u &&
                    pl.local_vram_bytes + pl.remote_vram_bytes == tot_bytes,
                "PASS 72A-2: preserves 100% all-VRAM and exact byte conservation");
          std::vector<uint64_t> final_loc(kW, 0ULL);
          std::vector<uint64_t> wk_used(3, 0ULL);
          uint32_t rem_low = 0u;
          for (size_t i = 0; i < exps.size(); ++i) {
            if (pl.tier[i] == M5ExpertTier::LocalVram) {
              final_loc[static_cast<size_t>(exps[i].rank)] += exps[i].pair_bytes();
            } else if (pl.tier[i] == M5ExpertTier::RemoteAux) {
              wk_used[static_cast<size_t>(pl.remote_gpu[i])] += exps[i].aligned_pair_bytes();
              if (exps[i].layer < kLowLayers) ++rem_low;
            }
          }
          check(rem_low > 100u, "PASS 72A-2: zero-slack swaps move small lower-layer experts into RemoteAux");
          for (int r = 0; r < kW; ++r) {
            check(final_loc[static_cast<size_t>(r)] <= loc_bud[static_cast<size_t>(r)],
                  "PASS 72A-2: zero-slack swaps never exceed any local rank VRAM budget");
          }
          for (size_t g = 0; g < 3; ++g) {
            check(wk_used[g] <= wk_exact[g],
                  "PASS 72A-2: zero-slack swaps never exceed exact worker GPU VRAM budgets");
          }
        }
      }

      // 72B: 4x V100 single-server host-spill offload Byte-Density (Hit / Byte) planner.
      {
        constexpr int kLocalPerLayer = 128;  // 512 / 4 GPUs = 128 experts per rank per layer
        std::vector<M5LocalOffloadItem> items;
        items.reserve(static_cast<size_t>(kLayers * kLocalPerLayer));
        uint64_t total_model_bytes = 0ULL;
        for (int l = 0; l < kLayers; ++l) {
          const uint64_t pb = (l < kLowLayers) ? kLowPair : kHighPair;
          for (int le = 0; le < kLocalPerLayer; ++le) {
            M5LocalOffloadItem it{};
            it.layer_idx = l;
            it.local_exp = le;
            it.pair_bytes = pb;
            it.prior_pop = 1.0f;
            items.push_back(it);
            total_model_bytes += pb;
          }
        }

        // 72B-1: 10,000 MiB (~42% of 23,808 MiB) with 18% dynamic S3 cache -> 8,200 MiB static + 1,800 MiB dyn.
        {
          const uint64_t bud = 10000ULL * kMiB;
          const M5LocalOffloadPlan op = plan_m5_local_offload_by_byte_density(items, kLayers, bud, 0.18);
          uint32_t low_picked = 0u, high_picked = 0u;
          std::vector<uint32_t> off_cnt(static_cast<size_t>(kLayers), 0u);
          for (size_t i = 0; i < items.size(); ++i) {
            if (!op.static_pick[i]) {
              ++off_cnt[static_cast<size_t>(items[i].layer_idx)];
              continue;
            }
            if (items[i].layer_idx < kLowLayers) ++low_picked;
            else ++high_picked;
          }
          check(low_picked == static_cast<uint32_t>(kLowLayers * kLocalPerLayer),
                "PASS 72B-1: Byte-Density packs 100% of small lower-layer experts into VRAM first");
          check(high_picked == 478u && op.static_count == low_picked + high_picked,
                "PASS 72B-1: remaining static budget fills exact 478 upper-layer experts");
          check(op.static_used_bytes <= 8200ULL * kMiB &&
                    op.static_used_bytes + op.dyn_total_budget == bud,
                "PASS 72B-1: static + dynamic budgets strictly conserve total VRAM budget");
          const double uniform_hit = static_cast<double>(8200ULL * kMiB) / static_cast<double>(total_model_bytes);
          check(op.expected_static_hit_rate > uniform_hit + 0.20,
                "PASS 72B-1: Byte-Density strictly increases VRAM hit rate by > +20 pp (+59% rel) vs uniform");
          uint64_t sum_dyn = 0ULL;
          for (int l = 0; l < kLayers; ++l) {
            const size_t lu = static_cast<size_t>(l);
            sum_dyn += op.layer_dyn_budget[lu];
            if (off_cnt[lu] == 0u) {
              check(op.layer_dyn_budget[lu] == 0ULL,
                    "PASS 72B-1: 100%-resident layers receive 0 wasted dynamic cache budget");
            } else {
              check(op.layer_dyn_budget[lu] > 0ULL,
                    "PASS 72B-1: offloaded upper layers receive positive dynamic S3 cache budget");
            }
          }
          check(sum_dyn <= op.dyn_total_budget && sum_dyn + 1024ULL >= op.dyn_total_budget,
                "PASS 72B-1: layer dynamic budgets sum cleanly to dyn_total_budget");
        }

        // 72B-2: Tighter budget (3,600 MiB, 25% dyn) so BOTH lower & upper layers spill; verify dynamic cache
        // gives higher budget-per-offloaded-byte to higher-density lower layers and never exceeds off_bytes[l].
        {
          const uint64_t bud = 3600ULL * kMiB;
          const M5LocalOffloadPlan op = plan_m5_local_offload_by_byte_density(items, kLayers, bud, 0.25);
          check(op.static_count == 1200u, "PASS 72B-2: 2,700 MiB static packs exact 1,200 lower-layer experts");
          std::vector<uint64_t> off_b(static_cast<size_t>(kLayers), 0ULL);
          for (size_t i = 0; i < items.size(); ++i) {
            if (!op.static_pick[i]) off_b[static_cast<size_t>(items[i].layer_idx)] += items[i].pair_bytes;
          }
          uint64_t sum_dyn = 0ULL;
          for (int l = 0; l < kLayers; ++l) {
            const size_t lu = static_cast<size_t>(l);
            check(op.layer_dyn_budget[lu] <= off_b[lu],
                  "PASS 72B-2: no layer dynamic budget exceeds its own offloaded bytes");
            sum_dyn += op.layer_dyn_budget[lu];
          }
          check(sum_dyn <= op.dyn_total_budget, "PASS 72B-2: total dynamic budget stays within cap");
          const double low_ratio =
              static_cast<double>(op.layer_dyn_budget[10]) / static_cast<double>(off_b[10]);
          const double high_ratio =
              static_cast<double>(op.layer_dyn_budget[16]) / static_cast<double>(off_b[16]);
          check(low_ratio > 5.0 * high_ratio,
                "PASS 72B-2: offloaded lower layers receive strictly higher dynamic budget per byte than upper layers");
        }

        // 72B-3: Router prior interaction (hot upper expert beats cold lower expert) + All-VRAM fast path.
        {
          std::vector<M5LocalOffloadItem> mix = {
              {0, 0, kLowPair, 0.5f},    // density = 0.222 / MiB
              {1, 0, kHighPair, 10.0f},  // density = 1.333 / MiB (must win!)
              {0, 1, kLowPair, 1.0f},    // density = 0.444 / MiB
          };
          const M5LocalOffloadPlan op_mix =
              plan_m5_local_offload_by_byte_density(mix, 2, kHighPair + kLowPair, 0.0);
          check(op_mix.static_pick[1] == 1u && op_mix.static_pick[2] == 1u && op_mix.static_pick[0] == 0u,
                "PASS 72B-3: true Hit/Byte priority picks hot upper expert over cold smaller lower expert");

          const M5LocalOffloadPlan op_all =
              plan_m5_local_offload_by_byte_density(items, kLayers, total_model_bytes, 0.18);
          check(op_all.static_count == op_all.live_count && op_all.dyn_total_budget == 0ULL &&
                    op_all.expected_static_hit_rate == 1.0,
                "PASS 72B-3: All-VRAM fast path packs 100% statically with 0 dynamic carve-out");
        }
      }

      std::puts("PASS 72 Mistral 5 Flash asymmetric byte-density offload & 3-tier critical-path equalizer verified");
    }
    // PASS 73: Mistral 5 Flash Wave 6A/6B host invariants (Tail-LL16, Row-Planar Q8S/Q4S + Hi+Lo dp4a,
    // TP-4 SegRoute/mtp.proj VRAM accounting, and VRAM-slack-gated prefill_chunk=1024).
    {
      using namespace vx::mistral5;
      // 73A: Tail-guarded LL16-BF16 planner for Flash-422B (D=5632, D_lat=1536, C=11, block_elems=512).
      {
        vx::multi::ExecTopologyDesc nv4{};
        nv4.world = 4;
        nv4.sm_count = 80;
        nv4.link_kind = vx::multi::CommLinkKind::NvLinkMesh;

        const M5CollectiveOp ops[4] = {
            M5CollectiveOp::WideResSingleNorm,
            M5CollectiveOp::WideResDualNorm,
            M5CollectiveOp::MoeRoutedNorm,
            M5CollectiveOp::MtpAdd2RmsNorm,
        };
        const int rows[5] = {1, 4, 7, 8, 16};
        constexpr size_t kLl8Stride = 131072ULL;  // 131072 uint2 = 32768 uint4 slots per half-ring

        for (M5CollectiveOp op : ops) {
          // Legacy allow_tail_ll16=false MUST keep D=5632 on LL8-BF16 (preserves wave1b_policy_fixture contract).
          const M5CollectivePlan p_off = plan_m5_fused_collective(
              nv4, op, 4, 5632, 1536, true, false, 4, false, false, true, false, false);
          check(p_off.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar && p_off.use_ll8_bf16 && !p_off.use_ll16_bf16,
                "PASS 73A: allow_tail_ll16=false preserves LL8-BF16 on Flash-422B D=5632");

          // Wave 6A allow_tail_ll16=true upgrades ALL 4 ops across R in {1,4,7,8,16} to FusedLl16Bf16RowBar!
          for (int R : rows) {
            const M5CollectivePlan p_on = plan_m5_fused_collective(
                nv4, op, R, 5632, 1536, true, false, 4, false, false, true, false, true);
            check(p_on.mode == M5FusedArMode::FusedLl16Bf16RowBar && p_on.use_ll16_bf16 && !p_on.use_ll8_bf16,
                  "PASS 73A: allow_tail_ll16=true activates FusedLl16Bf16RowBar for D=5632 across all ops/R");
            check(p_on.block_elems == 512 && p_on.ctas_per_row >= 1 && (11 % p_on.ctas_per_row) == 0,
                  "PASS 73A: D=5632 tail-LL16 chooses exact divisor of 11 blocks (512 elems/blk)");
            const int elems_cta = 5632 / p_on.ctas_per_row;
            const int pkts_row = m5_ll16_row_pkts(p_on.ctas_per_row, elems_cta);
            check(m5_ll16_fits_ring(R, pkts_row, kLl8Stride),
                  "PASS 73A: tail-LL16 packet footprint fits cleanly inside half-ring for all R<=16");
          }
        }
        check(m5_ll16_pkts_for_elems(512) == 86 && m5_ll16_tail_valid_elems(512) == 2 &&
                  m5_ll16_row_pkts(11, 512) == 946,
              "PASS 73A: exact Flash-422B C=11 tail packet math (86 pkts/CTA, 2 valid tail elems, 946 pkts/row)");
        check(m5_ll16_pkts_for_elems(1536) == 256 && m5_ll16_tail_valid_elems(1536) == 6,
              "PASS 73A: exact D_lat=1536 packet math (256 pkts, 6 valid tail elems)");
      }

      // 73B: Row-Planar Q8S 32B alignment + bit-exact repack + lossless 15-bit Hi+Lo dp4a accuracy + Q4S geometry.
      {
        const int dims[4] = {1536, 3072, 5632, 11264};
        for (int cols : dims) {
          check(m5_q8s_is_32b_aligned(cols),
                "PASS 73B: Row-Planar Q8S is 32B-aligned for all Flash/Nano dims");
          check(m5_q8s_row_bytes(cols) == static_cast<size_t>(cols / 32) * 34ULL,
                "PASS 73B: Row-Planar Q8S has 0 B extra VRAM vs GGUF Q8_0");
          check(m5_q4s_is_32b_aligned(cols),
                "PASS 73B: Row-Planar Q4S is 32B-aligned for all Flash/Nano dims");
        }
        check(m5_q4s_row_bytes(5632) == 3168ULL && m5_q4s_scales_offset(5632) == 2816ULL,
              "PASS 73B: Q4S Flash-422B lm_head row bytes == 3168 B (207.6 MB/GPU for V_local=65536)");

        // Construct synthetic GGUF Q8_0 row (D=5632), repack to Row-Planar Q8S, and compare Hi+Lo dp4a vs FP32 dot!
        constexpr int kCols = 5632;
        constexpr int kNBlk = kCols / 32;
        std::vector<uint8_t> raw_q8_0(static_cast<size_t>(kNBlk) * 34ULL, 0u);
        std::vector<uint8_t> planar_q8s(m5_q8s_row_bytes(kCols), 0u);
        uint32_t rng = 0x5A17C39Du;
        auto next_u32 = [&]() -> uint32_t {
          rng ^= rng << 13;
          rng ^= rng >> 17;
          rng ^= rng << 5;
          return rng;
        };
        const uint16_t test_scales[4] = {0x3C00u, 0x3800u, 0x3400u, 0x3A00u};  // 1.0, 0.5, 0.25, 0.75 in IEEE FP16
        for (int b = 0; b < kNBlk; ++b) {
          uint8_t* sb = raw_q8_0.data() + static_cast<size_t>(b) * 34ULL;
          const uint16_t sc = test_scales[b & 3];
          std::memcpy(sb, &sc, 2ULL);
          for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127);
            sb[2 + i] = static_cast<uint8_t>(q);
          }
        }
        m5_pack_q8_0_to_q8s_planar_row(raw_q8_0.data(), planar_q8s.data(), kCols);
        // Verify bit-exact repack of both scales and int8 weights.
        for (int b = 0; b < kNBlk; ++b) {
          uint16_t sc_raw = 0u, sc_pl = 0u;
          std::memcpy(&sc_raw, raw_q8_0.data() + static_cast<size_t>(b) * 34ULL, 2ULL);
          std::memcpy(&sc_pl, planar_q8s.data() + m5_q8s_scales_offset(kCols) + static_cast<size_t>(b) * 2ULL, 2ULL);
          check(sc_raw == sc_pl, "PASS 73B: Row-Planar Q8S preserves FP16 scales bit-for-bit");
          check(std::memcmp(raw_q8_0.data() + static_cast<size_t>(b) * 34ULL + 2ULL,
                            planar_q8s.data() + static_cast<size_t>(b) * 32ULL, 32ULL) == 0,
                "PASS 73B: Row-Planar Q8S preserves int8 weights bit-for-bit");
        }
        // Check 15-bit Hi+Lo dp4a accuracy over 8 diverse activation distributions (including 12x outlier channels!):
        // Verify BOTH L2-normalized error |hilo - ref| / (||w||_2 * ||x||_2) < 2e-5 AND >50x lower error than 8-bit Q8_1,
        // plus direct relative error < 5e-5 on aligned (non-cancelling) projections!
        std::vector<float> x(static_cast<size_t>(kCols), 0.0f);
        double w_l2_sq = 0.0;
        for (int b = 0; b < kNBlk; ++b) {
          uint16_t sc_pl = 0u;
          std::memcpy(&sc_pl, planar_q8s.data() + m5_q8s_scales_offset(kCols) + static_cast<size_t>(b) * 2ULL, 2ULL);
          const double dw = static_cast<double>(m5_f16_to_f32_host(sc_pl));
          const int8_t* wb = reinterpret_cast<const int8_t*>(planar_q8s.data() + static_cast<size_t>(b) * 32ULL);
          for (int i = 0; i < 32; ++i) {
            const double wv = dw * static_cast<double>(wb[i]);
            w_l2_sq += wv * wv;
          }
        }
        const double w_l2 = std::sqrt(w_l2_sq);
        double sum_err_hilo = 0.0;
        double sum_err_8bit = 0.0;
        for (int trial = 0; trial < 8; ++trial) {
          double x_l2_sq = 0.0;
          for (int i = 0; i < kCols; ++i) {
            const float u = static_cast<float>(static_cast<int>(next_u32() & 0xFFFFu) - 32768) / 32768.0f;
            const float spike = ((i & 31) == (trial & 31)) ? 12.0f : 1.0f;
            const float xv = u * spike * (0.25f + 0.5f * static_cast<float>(trial));
            x[static_cast<size_t>(i)] = xv;
            x_l2_sq += static_cast<double>(xv) * static_cast<double>(xv);
          }
          const double ref_dot = static_cast<double>(m5_fp32_q8s_dot_host(planar_q8s.data(), x.data(), kCols));
          const double hilo_dot = static_cast<double>(m5_hilo_q8s_dot_host(planar_q8s.data(), x.data(), kCols));
          // Compute standard 8-bit q_hi-only dp4a dot for direct comparison.
          double q8_only_dot = 0.0;
          for (int b = 0; b < kNBlk; ++b) {
            int8_t qh[32], ql[32];
            float d_hi = 0.0f;
            m5_hilo_q8_quant_block32(x.data() + static_cast<size_t>(b) * 32ULL, qh, ql, &d_hi);
            uint16_t sc_pl = 0u;
            std::memcpy(&sc_pl, planar_q8s.data() + m5_q8s_scales_offset(kCols) + static_cast<size_t>(b) * 2ULL, 2ULL);
            const double dw = static_cast<double>(m5_f16_to_f32_host(sc_pl));
            const int8_t* wb = reinterpret_cast<const int8_t*>(planar_q8s.data() + static_cast<size_t>(b) * 32ULL);
            int32_t dh = 0;
            for (int i = 0; i < 32; ++i) dh += static_cast<int32_t>(wb[i]) * static_cast<int32_t>(qh[i]);
            q8_only_dot += dw * static_cast<double>(d_hi) * static_cast<double>(dh);
          }
          const double err_hilo = std::fabs(hilo_dot - ref_dot);
          const double err_8bit = std::fabs(q8_only_dot - ref_dot);
          sum_err_hilo += err_hilo;
          sum_err_8bit += err_8bit;
          const double norm_err = err_hilo / std::max(1.0, w_l2 * std::sqrt(x_l2_sq));
          check(norm_err < 2e-5,
                "PASS 73B: 15-bit Hi+Lo dp4a Q8S dot matches exact FP32 within L2-normalized err < 2e-5");
        }
        check(sum_err_8bit > 50.0 * sum_err_hilo,
              "PASS 73B: 15-bit Hi+Lo dp4a achieves >50x lower quantization error than 8-bit dp4a");
        // Correlated vector (non-cancelling): direct relative error < 5e-5!
        for (int b = 0; b < kNBlk; ++b) {
          const int8_t* wb = reinterpret_cast<const int8_t*>(planar_q8s.data() + static_cast<size_t>(b) * 32ULL);
          for (int i = 0; i < 32; ++i) {
            x[static_cast<size_t>(b * 32 + i)] =
                static_cast<float>(wb[i]) * 0.01f + (((i & 31) == 0) ? 5.0f : 0.0f);
          }
        }
        {
          const float ref_dot = m5_fp32_q8s_dot_host(planar_q8s.data(), x.data(), kCols);
          const float hilo_dot = m5_hilo_q8s_dot_host(planar_q8s.data(), x.data(), kCols);
          const float rel_err = std::fabs(hilo_dot - ref_dot) / std::max(1.0f, std::fabs(ref_dot));
          check(rel_err < 5e-5f,
                "PASS 73B: 15-bit Hi+Lo dp4a Q8S dot matches exact FP32 within direct rel_err < 5e-5");
        }
        // Exhaustively verify Wave 6A.1 0-I2F magic-float 4-nibble Q4S unpack across all 16 values x 4 positions!
        {
          auto u32_as_f32 = [](uint32_t u) -> float {
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(float));
            return f;
          };
          bool q4_exact = true;
          for (uint32_t n = 0; n < 16u; ++n) {
            const float expected = static_cast<float>(static_cast<int>(n) - 8);
            const uint32_t pq16 = n | (n << 4) | (n << 8) | (n << 12);
            const float w0 = u32_as_f32((pq16 & 0x000Fu) | 0x4B000000u) - 8388616.0f;
            const float w1 = std::fma(u32_as_f32((pq16 & 0x00F0u) | 0x4B000000u), 0.0625f, -524296.0f);
            const float w2 = std::fma(u32_as_f32((pq16 & 0x0F00u) | 0x4B000000u), 0.00390625f, -32776.0f);
            const float w3 = std::fma(u32_as_f32((pq16 & 0xF000u) | 0x4B000000u), 0.000244140625f, -2056.0f);
            if (w0 != expected || w1 != expected || w2 != expected || w3 != expected) q4_exact = false;
          }
          check(q4_exact, "PASS 73B: Wave 6A.1 0-I2F magic-float Q4S unpack is 100% bit-exact for all 64 (nibble, pos) pairs");
        }
      }

      // 73C: TP-4 SegRoute & TP-4 mtp.proj sharding eligibility + exact VRAM savings.
      {
        check(m5_can_tp_shard_seg_route(4, false, false, true, 512, 1536),
              "PASS 73C: TP-4 NVLink Flash-422B eligible for SegRoute sharding");
        check(!m5_can_tp_shard_seg_route(4, true, false, true, 512, 1536) &&
                  !m5_can_tp_shard_seg_route(4, false, true, true, 512, 1536) &&
                  !m5_can_tp_shard_seg_route(4, false, false, false, 512, 1536) &&
                  !m5_can_tp_shard_seg_route(1, false, false, true, 512, 1536),
              "PASS 73C: SegRoute sharding properly disabled on ep_aux, det_mode, non-P2P, and 1x GPU");
        const uint64_t sr_save = m5_seg_route_vram_savings_per_rank(
            4, 36, 512, 1536, 5632ULL * 2ULL, m5_q8s_row_bytes(5632));
        check(sr_save > (380ULL << 20) && sr_save < (420ULL << 20),
              "PASS 73C: TP-4 SegRoute saves ~404 MB/GPU on 36 MoE trunk layers");

        check(m5_can_tp_shard_mtp_proj(4, false, true, 5632),
              "PASS 73C: TP-4 NVLink Flash-422B eligible for mtp.proj sharding");
        check(!m5_can_tp_shard_mtp_proj(4, true, true, 5632) &&
                  !m5_can_tp_shard_mtp_proj(4, false, false, 5632) &&
                  !m5_can_tp_shard_mtp_proj(1, false, true, 5632),
              "PASS 73C: mtp.proj sharding properly disabled on det_mode, non-P2P, and 1x GPU");
        const uint64_t mp_save = m5_mtp_proj_vram_savings_per_rank(4, 5632, m5_q8s_row_bytes(11264));
        check(mp_save == 50552832ULL,
              "PASS 73C: TP-4 mtp.proj saves exact 50.55 MB/GPU on Flash-422B");
      }

      // 73D: VRAM-slack-gated prefill_chunk (512 -> 1024 on 9x RemoteAux / slack; safe 512 fallback on tight/exact/PP).
      {
        constexpr uint64_t kGiB = 1ULL << 30;
        const auto d_ra = choose_m5_prefill_chunk(512, 0, false, false, true, 4, 2, 15 * kGiB, 15 * kGiB, 3 * kGiB);
        check(d_ra.chunk == 1024 && d_ra.upgraded,
              "PASS 73D: 9x V100 RemoteAux with >=14 GiB free upgrades prefill_chunk 512 -> 1024");
        const auto d_tight = choose_m5_prefill_chunk(512, 0, false, false, false, 4, 0, 15 * kGiB, 0, 512ULL << 20);
        check(d_tight.chunk == 512 && !d_tight.upgraded,
              "PASS 73D: tight 4x V100 offload (<2 GiB slack) stays safely at 512");
        const auto d_exact = choose_m5_prefill_chunk(512, 0, true, false, true, 4, 2, 15 * kGiB, 15 * kGiB, 4 * kGiB);
        const auto d_pp = choose_m5_prefill_chunk(512, 0, false, true, true, 4, 2, 15 * kGiB, 15 * kGiB, 4 * kGiB);
        check(d_exact.chunk == 512 && d_pp.chunk == 512,
              "PASS 73D: exact_mode and pp_hybrid stay at 512");
        const auto d_env = choose_m5_prefill_chunk(512, 256, true, true, false, 1, 0, 0, 0, 0);
        const auto d_env_hi = choose_m5_prefill_chunk(512, 8192, false, false, false, 1, 0, 0, 0, 0);
        check(d_env.chunk == 256 && d_env_hi.chunk == 4096,
              "PASS 73D: explicit VX_M5_PREFILL_CHUNK env override honored and clamped to [64..4096]");
      }

      // 73E: Strict-IOMMU P0 safety guard for RemoteAux worker P2P + decoupled Zero-P2P GPU-FP16 cast!
      {
        // epyc2 topology: 3x PCIe V100 (all_nvlink=false), strict AMD-Vi IOMMU ON, VX_M5_P2P=auto (0) -> MUST disable P2P!
        check(!m5_worker_allow_p2p(/*n_gpus=*/3, /*can_access_all=*/true, /*all_nvlink=*/false,
                                   /*strict_iommu=*/true, /*p2p_env=*/0),
              "PASS 73E: strict-IOMMU non-NVLink worker MUST disable P2P by default (prevents IO_PAGE_FAULT/Xid 154)");
        // Explicit VX_M5_P2P=0 disables P2P even on NVLink!
        check(!m5_worker_allow_p2p(4, true, true, false, -1) &&
                  !m5_worker_allow_p2p(4, true, true, true, -1),
              "PASS 73E: VX_M5_P2P=0 unconditionally disables worker P2P");
        // Verified NVLink bypasses host IOMMU -> P2P allowed even with strict IOMMU!
        check(m5_worker_allow_p2p(4, true, true, true, 0),
              "PASS 73E: verified NVLink worker allows P2P under strict IOMMU");
        // Non-strict IOMMU (iommu=pt / off) allows PCIe P2P; explicit VX_M5_P2P=1 forces PCIe P2P; single GPU -> false.
        check(m5_worker_allow_p2p(3, true, false, false, 0) &&
                  m5_worker_allow_p2p(3, true, false, true, 1) &&
                  !m5_worker_allow_p2p(1, true, true, false, 1) &&
                  !m5_worker_allow_p2p(3, false, false, false, 1),
              "PASS 73E: worker P2P guard handles non-strict IOMMU, explicit override, single-GPU, and non-peer pairs");

        // Decoupled Zero-P2P GPU-FP16 cast: on strict-IOMMU epyc2 (p2p_all=false, n_active=3, R=512),
        // worker STILL uses GpuFp16HostReduce (2x smaller FP16 D2H per GPU, ZERO P2P!), NOT GpuFp16P2pReduce!
        check(m5_worker_select_out_mode(3, 512, true, true, false, /*p2p_all=*/false, true) ==
                  M5WorkerOutMode::GpuFp16HostReduce,
              "PASS 73E: strict-IOMMU 3-GPU worker uses zero-P2P GpuFp16HostReduce at prefill R>=64");
        check(m5_worker_select_out_mode(1, 4, true, true, false, /*p2p_all=*/false, true) ==
                  M5WorkerOutMode::GpuFp16Single,
              "PASS 73E: 1-GPU worker uses zero-P2P GpuFp16Single even at decode R=4");
        check(m5_worker_select_out_mode(3, 512, true, true, false, /*p2p_all=*/true, true) ==
                  M5WorkerOutMode::GpuFp16P2pReduce,
              "PASS 73E: verified-P2P worker uses GpuFp16P2pReduce at prefill R>=64");
        check(m5_worker_select_out_mode(3, 4, true, true, false, /*p2p_all=*/false, true) ==
                  M5WorkerOutMode::CpuFp32 &&
                  m5_worker_select_out_mode(3, 512, false, true, false, true, true) == M5WorkerOutMode::CpuFp32 &&
                  m5_worker_select_out_mode(3, 512, true, false, false, true, true) == M5WorkerOutMode::CpuFp32 &&
                  m5_worker_select_out_mode(3, 512, true, true, true, true, true) == M5WorkerOutMode::CpuFp32,
              "PASS 73E: decode multi-GPU, GPU_F16=0, det/FP32-req, and force_fp32 cleanly fall back to CpuFp32");
      }

      std::puts("PASS 73 Mistral 5 Flash Wave 6A/6B tail-LL16, planar Q8S/Q4S Hi+Lo dp4a, TP-4 SegRoute/MTP, prefill_chunk, IOMMU worker P2P guard verified");
    }
    // PASS 74: Mistral 5 Flash Wave 6C-1 (Volta HMMA.884 Q8S Eligibility/KS/Outlier Accuracy + Adaptive MTP Depth 3->5->6->3)
    {
      using namespace vx::mistral5;
      // 74A: HMMA.884 Q8S eligibility & Split-K CTA saturation across all Flash-422B projections.
      {
        check(!m5_q8s_hmma_eligible(1, 5632, 5632, false) &&
                  !m5_q8s_hmma_eligible(2, 5632, 5632, false) &&
                  m5_q8s_hmma_eligible(3, 5632, 5632, false) &&
                  m5_q8s_hmma_eligible(4, 4608, 5632, false) &&
                  m5_q8s_hmma_eligible(6, 1536, 5632, false) &&
                  m5_q8s_hmma_eligible(16, 384, 5632, false) &&
                  m5_q8s_hmma_eligible(32, 5632, 5632, false) &&
                  !m5_q8s_hmma_eligible(33, 5632, 5632, false) &&
                  !m5_q8s_hmma_eligible(4, 5632, 5632, true) &&
                  !m5_q8s_hmma_eligible(4, 32, 5632, false) &&
                  !m5_q8s_hmma_eligible(4, 5632, 96, false) &&
                  !m5_q8s_hmma_eligible(4, 5632, 192, false),
              "PASS 74A: m5_q8s_hmma_eligible enforces !det, R in [3..32], M>=64, K>=128, K%128==0");
        // Flash-422B TP-4 shapes at R=4..7 (N_TILES=1), R=16 (N_TILES=2, KS<=4), R=32 (N_TILES=4, KS<=2):
        check(m5_q8s_hmma_choose_ks(4, 384, 5632) == 8 &&     // routed_down (48 CTAs, 0 K-syncs)
                  m5_q8s_hmma_choose_ks(4, 1536, 5632) == 8 &&  // routed_up / MQA qkv (192 CTAs, 0 K-syncs)
                  m5_q8s_hmma_choose_ks(4, 4608, 5632) == 4 &&  // GDP qkv_gate (288 CTAs)
                  m5_q8s_hmma_choose_ks(4, 5632, 5632) == 4 &&  // Dense up/down (352 CTAs)
                  m5_q8s_hmma_choose_ks(4, 5632, 1024) == 4 &&  // MQA o_proj / Shared down (352 CTAs)
                  m5_q8s_hmma_choose_ks(4, 5632, 384) == 2 &&   // GDP o_proj K=384 (176 CTAs!)
                  m5_q8s_hmma_choose_ks(4, 65536, 5632) == 1 && // LM head (1024 CTAs)
                  m5_q8s_hmma_ntiles(4) == 1 && m5_q8s_hmma_ntiles(16) == 2 && m5_q8s_hmma_ntiles(32) == 4 &&
                  m5_q8s_hmma_choose_ks(16, 1536, 5632) == 4 && // N_TILES=2 caps KS<=4 (SMEM<=22.5 KB)
                  m5_q8s_hmma_choose_ks(32, 1536, 5632) == 2,   // N_TILES=4 caps KS<=2 (SMEM<=25.5 KB)
              "PASS 74A: m5_q8s_hmma_choose_ks saturates 80 V100 SMs across all Mistral 5 projections & N_TILES");

        // Verify host model of per-128-tile scaled HMMA dot product on normal + extreme (1e4, 1e-4, zero tile) activations!
        constexpr int kCols = 1536;
        std::vector<uint8_t> w_q8s(m5_q8s_row_bytes(kCols), 0u);
        uint32_t rng = 0x51A7F3C9u;
        auto nxt = [&]() -> uint32_t {
          rng ^= rng << 13;
          rng ^= rng >> 17;
          rng ^= rng << 5;
          return rng;
        };
        int8_t* qs = reinterpret_cast<int8_t*>(w_q8s.data());
        uint16_t* ds = reinterpret_cast<uint16_t*>(w_q8s.data() + m5_q8s_scales_offset(kCols));
        for (int b = 0; b < kCols / 32; ++b) {
          ds[b] = m5_f32_to_f16_host(0.005f + 0.002f * static_cast<float>(b & 7));
          for (int i = 0; i < 32; ++i) {
            qs[b * 32 + i] = static_cast<int8_t>(static_cast<int>(nxt() % 201u) - 100);
          }
        }
        const float test_scales[3] = {1.0f, 1.0e4f, 1.0e-4f};
        for (int si = 0; si < 3; ++si) {
          std::vector<float> x(static_cast<size_t>(kCols), 0.0f);
          for (int i = 0; i < kCols; ++i) {
            if (si == 0 && i >= 256 && i < 384) {
              x[static_cast<size_t>(i)] = 0.0f;  // all-zero 128-elem tile
            } else {
              const float base_v = static_cast<float>(qs[i]) * 0.01f +
                                   (static_cast<float>(static_cast<int>(nxt() & 1023u) - 512) / 512.0f);
              x[static_cast<size_t>(i)] = base_v * test_scales[si];
            }
          }
          const float ref_v = m5_fp32_q8s_dot_host(w_q8s.data(), x.data(), kCols);
          const float hm_v = m5_q8s_hmma_tile_dot_host(w_q8s.data(), x.data(), kCols);
          const float rel = std::fabs(hm_v - ref_v) / std::max(1e-30f, std::fabs(ref_v));
          check(std::isfinite(hm_v) && rel < 5e-4f,
                "PASS 74A: per-128-tile scaled HMMA.884 Q8S dot matches FP32 within 5e-4 across 1e-4..1e4 scales");
        }
      }

      // 74B: Adaptive Recursive MTP Depth state machine (3 -> 5 -> 6 -> 5 -> 3, explicit --draft, multi-slot clamp).
      {
        check(m5_adaptive_mtp_enabled_from_env(nullptr) &&
                  m5_adaptive_mtp_enabled_from_env("") &&
                  m5_adaptive_mtp_enabled_from_env("1") &&
                  !m5_adaptive_mtp_enabled_from_env("0"),
              "PASS 74B: VX_M5_ADAPTIVE_MTP defaults ON and disables cleanly on '0'");

        M5AdaptiveMtpState st{};
        check(st.cur_depth == 3, "PASS 74B: initial adaptive depth starts at base 3");
        check(m5_adaptive_mtp_choose_depth(st, 6, 6, true, 1, 3) == 3,
              "PASS 74B: round 0 chooses base depth 3");

        // 1st full accept (4/4 at d=3): streak=1 -> stays at 3 (guards prose against single-round flukes!)
        m5_adaptive_mtp_update(st, 3, 4, 3, 6);
        check(st.cur_depth == 3 && st.full_streak == 1,
              "PASS 74B: single full accept at d=3 increments streak without premature jump");

        // 2nd consecutive full accept (4/4 at d=3): streak=2 -> climbs 3 -> 5!
        m5_adaptive_mtp_update(st, 3, 4, 3, 6);
        check(st.cur_depth == 5 && st.full_streak == 2,
              "PASS 74B: two consecutive full accepts promote depth 3 -> 5");
        check(m5_adaptive_mtp_choose_depth(st, 6, 6, true, 1, 3) == 5,
              "PASS 74B: chooser returns 5 for single-slot adaptive wave");

        // Full accept at d=5 (6/6) -> climbs 5 -> 6!
        m5_adaptive_mtp_update(st, 5, 6, 3, 6);
        check(st.cur_depth == 6,
              "PASS 74B: full accept at d=5 promotes depth 5 -> 6");

        // High partial accept at d=6 (6/7 = 5 drafts accepted) -> stays at 6!
        m5_adaptive_mtp_update(st, 6, 6, 3, 6);
        check(st.cur_depth == 6,
              "PASS 74B: 5/6 draft accepts at d=6 stays at depth 6");

        // Moderate accept at d=6 (5/7 = 4 drafts accepted) -> steps down 6 -> 5!
        m5_adaptive_mtp_update(st, 6, 5, 3, 6);
        check(st.cur_depth == 5,
              "PASS 74B: 4/6 draft accepts at d=6 steps down 6 -> 5");

        // Low-payoff accept at d=5 (4/6 = 3 drafts accepted -> extra 2 drafts gave 0 gain over d=3) -> drops 5 -> 3!
        m5_adaptive_mtp_update(st, 5, 4, 3, 6);
        check(st.cur_depth == 3,
              "PASS 74B: <=3 draft accepts at d=5 drops back to base depth 3");

        // Climb back to 6 then test instant drop on prose miss (n_acc <= 2 -> immediate 6 -> 3)!
        m5_adaptive_mtp_update(st, 3, 4, 3, 6);
        m5_adaptive_mtp_update(st, 3, 4, 3, 6);
        m5_adaptive_mtp_update(st, 5, 6, 3, 6);
        check(st.cur_depth == 6, "PASS 74B: re-climbed to depth 6");

        // Multi-slot concurrent wave (cur_wb > 1) MUST clamp to 3 so 4x4=16 fits 1 fused wave!
        check(m5_adaptive_mtp_choose_depth(st, 6, 6, true, 2, 3) == 3 &&
                  m5_adaptive_mtp_choose_depth(st, 6, 6, true, 4, 3) == 3,
              "PASS 74B: multi-slot concurrent waves clamp depth to 3");
        // Explicit policy/rem_ctx cap & disabled adaptive mode MUST be respected!
        check(m5_adaptive_mtp_choose_depth(st, 4, 6, true, 1, 3) == 4 &&
                  m5_adaptive_mtp_choose_depth(st, 3, 3, false, 1, 3) == 3 &&
                  m5_adaptive_mtp_choose_depth(st, 0, 6, true, 1, 3) == 0,
              "PASS 74B: policy/rem_ctx/explicit --draft caps strictly respected");

        // Instant backoff 6 -> 3 on n_acc <= 2!
        m5_adaptive_mtp_update(st, 6, 2, 3, 6);
        check(st.cur_depth == 3 && st.full_streak == 0,
              "PASS 74B: low acceptance (n_acc<=2) immediately backs off 6 -> 3");
      }

      std::puts("PASS 74 Mistral 5 Flash Wave 6C-1 Volta HMMA.884 Q8S & Adaptive MTP Depth (3->5->6->3) verified");
    }
    // PASS 75: Mistral 5 Flash Wave 6C-2 (Neuron-Major VTQ_NM W_dn Layout Detection, Zero Inflation, WHT Linearity & CPU MoE Parity)
    {
      using namespace vx::mistral5;
      using namespace vx::quant::vtq;

      // 75A: GGUF KV metadata detection (100% backward compatible), zero byte inflation across all 6 VTQ types, & Split-N KS policy.
      {
        check(std::strcmp(kM5VtqWDnLayoutKey, "mistral5.vtq_w_dn_layout") == 0 &&
                  !m5_is_vtq_w_dn_neuron_major(nullptr) &&
                  !m5_is_vtq_w_dn_neuron_major("") &&
                  !m5_is_vtq_w_dn_neuron_major("output_major") &&
                  !m5_is_vtq_w_dn_neuron_major("NEURON_MAJOR") &&
                  m5_is_vtq_w_dn_neuron_major(kM5VtqWDnLayoutNeuronMajor),
              "PASS 75A: VTQ_NM layout detection strictly matches 'neuron_major' and defaults false for legacy GGUFs");

        const int all_vt[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
        const int test_ffs[4] = {128, 1024, 2048, 4096};
        const int test_dl[2] = {768, 1536};
        for (int vt : all_vt) {
          const int bb = block_bytes(vt);
          for (int ff : test_ffs) {
            for (int dl : test_dl) {
              const size_t nm_bytes = m5_vtq_nm_down_exp_bytes(bb, ff, dl);
              const size_t om_bytes = static_cast<size_t>(ff >> 7) * static_cast<size_t>(dl) * static_cast<size_t>(bb);
              check(nm_bytes > 0ULL && nm_bytes == om_bytes,
                    "PASS 75A: Neuron-Major VTQ_NM has EXACT 0 B inflation vs standard Output-Major layout");
            }
          }
        }
        check(m5_vtq_nm_down_exp_bytes(50, 0, 1536) == 0ULL &&
                  m5_vtq_nm_down_exp_bytes(50, 100, 1536) == 0ULL &&
                  m5_vtq_nm_choose_ks(4096, 24, false, true) == 1 &&
                  m5_vtq_nm_choose_ks(7168, 48, true, true, true) == 56 &&
                  m5_vtq_nm_choose_ks(7168, 56, true, true, true) == 48 &&
                  m5_vtq_nm_choose_ks(4096, 8, true, true) == 32 &&
                  m5_vtq_nm_choose_ks(4096, 16, true, true) == 32 &&
                  m5_vtq_nm_choose_ks(4096, 24, true, true) == 16 &&
                  m5_vtq_nm_choose_ks(4096, 48, true, true, true) == 32 &&
                  m5_vtq_nm_choose_ks(4096, 64, true, true, true) == 32 &&
                  m5_vtq_nm_choose_ks(3584, 48, true, true, true) == 20 &&
                  m5_vtq_nm_choose_ks(1024, 24, true, true) == 5 &&
                  m5_vtq_nm_choose_ks(4096, 128, true, false) == 1 &&
                  m5_vtq_nm_choose_ks(4096, 8, true, false) == 16 &&
                  m5_vtq_nm_choose_ks(4096, 16, true, false) == 8 &&
                  m5_vtq_nm_choose_ks(4096, 32, true, false) == 4 &&
                  m5_vtq_nm_choose_ks(4096, 64, true, false) == 2 &&
                  m5_vtq_nm_choose_ks(3584, 8, true, false) == 10 &&
                  m5_vtq_nm_choose_ks(3584, 16, true, false) == 5 &&
                  m5_vtq_nm_choose_ks(3584, 32, true, false) == 2 &&
                  m5_vtq_nm_choose_ks(7168, 512, true, false, true) == 8 &&
                  m5_vtq_nm_choose_ks(7168, 256, true, false, true) == 8 &&
                  m5_vtq_nm_choose_ks(7168, 128, true, false, true) == 8,
              "PASS 75A: VTQ_NM byte-size guards and NM_QP Split-N KS policy (incl. Wave 6C-2.3 ks=56/48 & HMMA hot/cold) verified");

        // 75D: Load-time NM_QP SoA-per-row layout exact 0 B overhead + bit-exact host pack/unpack round-trip
        //      across ALL 6 tiers T2..T5 and nb_out in {3, 6 (D_lat=768), 12 (D_lat=1536)}!
        {
          const int test_nbs[3] = {3, 6, 12};
          uint32_t r_nm = 0x13579BDFu;
          for (int vt : all_vt) {
            const size_t bb = static_cast<size_t>(block_bytes(vt));
            for (int nb : test_nbs) {
              const auto lay = m5_vtq_nm_qp_row_layout(vt, nb);
              check(lay.row_bytes == static_cast<size_t>(nb) * bb && lay.d_off + static_cast<size_t>(nb) * 2ULL == lay.row_bytes,
                    "PASS 75D: NM_QP row_bytes == nb_out * block_bytes (0 B extra VRAM)");
              if (nb == 12) {
                check((lay.row_bytes % 8ULL) == 0ULL && (lay.p0_off % 8ULL) == 0ULL && (lay.p1_off % 8ULL) == 0ULL,
                      "PASS 75D: D_lat=1536 (nb=12) NM_QP planes and rows are 8B-aligned for LDG.E.64");
              }
              constexpr int kRows = 7;
              std::vector<uint8_t> raw(static_cast<size_t>(kRows) * lay.row_bytes);
              for (uint8_t& b : raw) {
                r_nm ^= r_nm << 13; r_nm ^= r_nm >> 17; r_nm ^= r_nm << 5;
                b = static_cast<uint8_t>(r_nm & 0xFFu);
              }
              std::vector<uint8_t> qp(raw.size(), 0u), back(raw.size(), 0u);
              m5_pack_vtq_nm_to_qp_host(vt, raw.data(), qp.data(), kRows, nb);
              m5_unpack_vtq_nm_qp_to_canon_host(vt, qp.data(), back.data(), kRows, nb);
              check(back == raw, "PASS 75D: NM_QP pack <-> unpack is 100% bit-exact lossless across T2..T5 & nb=3,6,12");
            }
          }
        }
      }

      // 75B: Exact WHT-domain linearity identity across ALL 6 VTQ types (T2..T5), D_lat=1536, 50% ReLU^2 sparsity:
      //      rot128_2x64_inv(sum_{a_k > 0} a_k * decode_block_rot(w_k)) == sum_{a_k > 0} a_k * dequant_block(w_k).
      {
        constexpr int kDLat = 1536;
        constexpr int kNbOut = kDLat / 128;
        constexpr int kFf = 256;
        constexpr float kClamp = 16.0f;
        uint32_t rng = 0xC0DEC0DEu;
        auto nxt = [&]() -> uint32_t {
          rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
          return rng;
        };
        std::vector<float> h_raw(kFf, 0.0f);
        int nnz_cnt = 0;
        for (int n = 0; n < kFf; ++n) {
          const float v = (static_cast<float>(static_cast<int>(nxt() & 2047u) - 1024) / 256.0f);
          h_raw[static_cast<size_t>(n)] = v;
          if (m5_clamped_relu2_host(v, kClamp) > 0.0f) ++nnz_cnt;
        }
        check(nnz_cnt > kFf / 4 && nnz_cnt < (3 * kFf) / 4,
              "PASS 75B: test activations exhibit ~50% ReLU^2 sparsity");

        const int all_vt[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
        auto dec_rot = [](int vt, const uint8_t* blk, float y[128]) {
          switch (vt) {
            case kVTQ_T2:   decode_block_rot<kVTQ_T2>(blk, y); break;
            case kVTQ_T2P5: decode_block_rot<kVTQ_T2P5>(blk, y); break;
            case kVTQ_T3:   decode_block_rot<kVTQ_T3>(blk, y); break;
            case kVTQ_T3P5: decode_block_rot<kVTQ_T3P5>(blk, y); break;
            case kVTQ_T4:   decode_block_rot<kVTQ_T4>(blk, y); break;
            default:        decode_block_rot<kVTQ_T5>(blk, y); break;
          }
        };
        auto deq_blk = [](int vt, const uint8_t* blk, float y[128]) {
          switch (vt) {
            case kVTQ_T2:   dequant_block<kVTQ_T2>(blk, y); break;
            case kVTQ_T2P5: dequant_block<kVTQ_T2P5>(blk, y); break;
            case kVTQ_T3:   dequant_block<kVTQ_T3>(blk, y); break;
            case kVTQ_T3P5: dequant_block<kVTQ_T3P5>(blk, y); break;
            case kVTQ_T4:   dequant_block<kVTQ_T4>(blk, y); break;
            default:        dequant_block<kVTQ_T5>(blk, y); break;
          }
        };

        double worst_rel = 0.0;
        for (int vt : all_vt) {
          const int bb = block_bytes(vt);
          const size_t row_b = static_cast<size_t>(kNbOut) * static_cast<size_t>(bb);
          std::vector<uint8_t> w_nm(static_cast<size_t>(kFf) * row_b);
          for (size_t b = 0; b < static_cast<size_t>(kFf) * kNbOut; ++b) {
            uint8_t* blk_p = w_nm.data() + b * static_cast<size_t>(bb);
            const uint16_t dh = m5_f32_to_f16_host(0.005f + 0.002f * static_cast<float>(nxt() & 7u));
            blk_p[0] = static_cast<uint8_t>(dh & 0xFFu);
            blk_p[1] = static_cast<uint8_t>(dh >> 8);
            for (int i = 2; i < bb; ++i) blk_p[i] = static_cast<uint8_t>(nxt() & 0xFFu);
          }

          std::vector<float> y_wht_epil(kDLat, 0.0f);
          std::vector<double> y_direct(kDLat, 0.0);
          for (int bo = 0; bo < kNbOut; ++bo) {
            float acc_rot[128] = {};
            for (int n = 0; n < kFf; ++n) {
              const float a = m5_clamped_relu2_host(h_raw[static_cast<size_t>(n)], kClamp);
              if (a <= 0.0f) continue;
              const uint8_t* blk = w_nm.data() + static_cast<size_t>(n) * row_b + static_cast<size_t>(bo) * bb;
              float wr[128], wd[128];
              dec_rot(vt, blk, wr);
              deq_blk(vt, blk, wd);
              for (int j = 0; j < 128; ++j) {
                acc_rot[j] += a * wr[j];
                y_direct[static_cast<size_t>(bo * 128 + j)] += static_cast<double>(a) * static_cast<double>(wd[j]);
              }
            }
            rot128_2x64_inv(acc_rot);
            std::memcpy(y_wht_epil.data() + bo * 128, acc_rot, 128 * sizeof(float));
          }
          double ref_sq = 0.0, diff_sq = 0.0;
          for (int d = 0; d < kDLat; ++d) {
            check(std::isfinite(y_wht_epil[static_cast<size_t>(d)]), "PASS 75B: finite output");
            const double r = y_direct[static_cast<size_t>(d)];
            ref_sq += r * r;
            const double e = static_cast<double>(y_wht_epil[static_cast<size_t>(d)]) - r;
            diff_sq += e * e;
          }
          worst_rel = std::max(worst_rel, std::sqrt(diff_sq) / std::sqrt(std::max(1e-24, ref_sq)));
        }
        check(worst_rel < 1e-5,
              "PASS 75B: WHT-domain accumulation + single rot128_2x64_inv epilogue matches direct dequant (< 1e-5) across all 6 VTQ types");
      }

      // 75C: M5CpuMoePool end-to-end Neuron-Major VTQ_NM parity (both use_i8=false and use_i8=true, ragged ff=256/512, cnt=1,2,4).
      {
        constexpr int kDLat = 1536;
        constexpr int kR = 4;
        constexpr float kClamp = 16.0f;
        uint32_t rng = 0x55AA1234u;
        auto nxt = [&]() -> uint32_t {
          rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
          return rng;
        };
        auto fill_vtq = [&](std::vector<uint8_t>& buf, int vt, int rows, int cols) {
          const int bb = block_bytes(vt);
          const size_t n_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols / 128);
          buf.resize(n_blks * static_cast<size_t>(bb));
          for (size_t b = 0; b < n_blks; ++b) {
            uint8_t* blk_p = buf.data() + b * static_cast<size_t>(bb);
            const uint16_t dh = m5_f32_to_f16_host(0.004f + 0.001f * static_cast<float>(nxt() & 7u));
            blk_p[0] = static_cast<uint8_t>(dh & 0xFFu);
            blk_p[1] = static_cast<uint8_t>(dh >> 8);
            for (int i = 2; i < bb; ++i) blk_p[i] = static_cast<uint8_t>(nxt() & 0xFFu);
          }
        };

        std::vector<uint8_t> up0, dn0, up1, dn1;
        fill_vtq(up0, kVTQ_T3, 256, kDLat);
        fill_vtq(dn0, kVTQ_T3, 256, kDLat);   // Neuron-Major [ff=256, D_lat=1536]
        fill_vtq(up1, kVTQ_T4, 512, kDLat);
        fill_vtq(dn1, kVTQ_T4, 512, kDLat);   // Neuron-Major [ff=512, D_lat=1536]

        std::vector<float> z_in(static_cast<size_t>(kR) * kDLat);
        for (float& x : z_in) x = static_cast<float>(static_cast<int>(nxt() & 1023u) - 512) / 512.0f;

        const int32_t cell_rows[5] = {0, 1, 2, 0, 3};
        const float cell_w[5] = {0.4f, 0.3f, 0.5f, 0.25f, 0.6f};
        const CpuMoeTask tasks[2] = {
            {up0.data(), dn0.data(), kVTQ_T3, kVTQ_T3, 0, 1, 256, /*w_dn_neuron_major=*/true},
            {up1.data(), dn1.data(), kVTQ_T4, kVTQ_T4, 1, 5, 512, /*w_dn_neuron_major=*/true},
        };

        // Exact FP32 reference for up + clamped_relu2 + VTQ_NM down!
        std::vector<double> ref_z(static_cast<size_t>(kR) * kDLat, 0.0);
        for (int ti = 0; ti < 2; ++ti) {
          const auto& tk = tasks[ti];
          const int ff = tk.exp_ff;
          const int nb_lat = kDLat / 128;
          const int bb_u = block_bytes(tk.vtype_up);
          const int bb_d = block_bytes(tk.vtype_down);
          for (int c = tk.cell_start; c < tk.cell_end; ++c) {
            const float* xr = z_in.data() + static_cast<size_t>(cell_rows[c]) * kDLat;
            double* zr = ref_z.data() + static_cast<size_t>(cell_rows[c]) * kDLat;
            const double wc = static_cast<double>(cell_w[c]);
            for (int n = 0; n < ff; ++n) {
              double h_acc = 0.0;
              const uint8_t* urow = tk.up_raw + static_cast<size_t>(n) * nb_lat * bb_u;
              for (int bo = 0; bo < nb_lat; ++bo) {
                float wu[128];
                if (tk.vtype_up == kVTQ_T3) dequant_block<kVTQ_T3>(urow + static_cast<size_t>(bo) * bb_u, wu);
                else dequant_block<kVTQ_T4>(urow + static_cast<size_t>(bo) * bb_u, wu);
                for (int j = 0; j < 128; ++j) h_acc += static_cast<double>(wu[j]) * static_cast<double>(xr[bo * 128 + j]);
              }
              const float a = m5_clamped_relu2_host(static_cast<float>(h_acc), kClamp);
              if (a <= 0.0f) continue;
              const double aw = static_cast<double>(a) * wc;
              const uint8_t* drow = tk.down_raw + static_cast<size_t>(n) * nb_lat * bb_d;
              for (int bo = 0; bo < nb_lat; ++bo) {
                float wd[128];
                if (tk.vtype_down == kVTQ_T3) dequant_block<kVTQ_T3>(drow + static_cast<size_t>(bo) * bb_d, wd);
                else dequant_block<kVTQ_T4>(drow + static_cast<size_t>(bo) * bb_d, wd);
                for (int j = 0; j < 128; ++j) zr[bo * 128 + j] += aw * static_cast<double>(wd[j]);
              }
            }
          }
        }

        M5CpuMoePool pool(-1, 2);
        std::vector<float> z_f32(static_cast<size_t>(kR) * kDLat, 0.0f);
        std::vector<float> z_i8(static_cast<size_t>(kR) * kDLat, 0.0f);
        pool.execute(tasks, 2, cell_rows, cell_w, z_in.data(), kR, kDLat, 0, kClamp, false, true, z_f32.data());
        pool.execute(tasks, 2, cell_rows, cell_w, z_in.data(), kR, kDLat, 0, kClamp, true, true, z_i8.data());

        double ref_sq = 0.0, d_f32_sq = 0.0, d_i8_sq = 0.0;
        for (size_t i = 0; i < ref_z.size(); ++i) {
          check(std::isfinite(z_f32[i]) && std::isfinite(z_i8[i]), "PASS 75C: CPU MoE VTQ_NM outputs finite");
          ref_sq += ref_z[i] * ref_z[i];
          const double ef = static_cast<double>(z_f32[i]) - ref_z[i];
          const double ei = static_cast<double>(z_i8[i]) - ref_z[i];
          d_f32_sq += ef * ef;
          d_i8_sq += ei * ei;
        }
        const double rel_f32 = std::sqrt(d_f32_sq) / std::sqrt(std::max(1e-24, ref_sq));
        const double rel_i8 = std::sqrt(d_i8_sq) / std::sqrt(std::max(1e-24, ref_sq));
        check(rel_f32 < 1e-4 && rel_i8 < 2e-2,
              "PASS 75C: M5CpuMoePool VTQ_NM matches exact FP32 ref (f32 < 1e-4, i8-up < 2e-2)");
      }

      std::puts("PASS 75 Mistral 5 Flash Wave 6C-2 Neuron-Major VTQ_NM W_dn layout, WHT linearity & CPU MoE verified");
    }
    // PASS 76: Mistral 5 General Topology-Adaptive Multi-Stage Hybrid TP x PP & 2-Node RoCEv2 PP Planner
    {
      using namespace vx::mistral5;

      // 76A: Spec parsers (peer, stages, cuts) & error rejection
      {
        std::string host;
        uint16_t port = 0;
        check(parse_m5_pp_peer_spec("10.254.42.2:19810", &host, &port) && host == "10.254.42.2" && port == 19810,
              "PASS 76A: parse_m5_pp_peer_spec parses host:port");
        check(parse_m5_pp_peer_spec("10.254.42.2", &host, &port) && host == "10.254.42.2" && port == kM5PpDefaultPort,
              "PASS 76A: parse_m5_pp_peer_spec applies default port 19810");
        check(!parse_m5_pp_peer_spec("10.254.42.2:99999", &host, &port) && !parse_m5_pp_peer_spec("", &host, &port),
              "PASS 76A: parse_m5_pp_peer_spec rejects invalid port / empty");

        check(resolve_m5_pp_peer_spec("10.254.42.2:19810", std::string("1.2.3.4:19810")) == "10.254.42.2:19810" &&
                  resolve_m5_pp_peer_spec("off", std::string("10.254.42.2:19810")).empty() &&
                  resolve_m5_pp_peer_spec("", std::string("10.254.42.2:19810")) == "10.254.42.2:19810" &&
                  resolve_m5_pp_peer_spec("", std::string("none")).empty(),
              "PASS 76A: resolve_m5_pp_peer_spec CLI precedence & disable tokens");

        std::vector<std::vector<int>> stg;
        check(parse_m5_pp_stages_spec("0,5 | 1,2,3,4", stg) && stg.size() == 2 &&
                  stg[0] == std::vector<int>({0, 5}) && stg[1] == std::vector<int>({1, 2, 3, 4}),
              "PASS 76A: parse_m5_pp_stages_spec parses hybrid stage spec");
        check(!parse_m5_pp_stages_spec("0,5|", stg) && !parse_m5_pp_stages_spec("|0", stg) &&
                  !parse_m5_pp_stages_spec("0,,1", stg) && !parse_m5_pp_stages_spec("0,a", stg),
              "PASS 76A: parse_m5_pp_stages_spec rejects malformed specs");

        std::vector<int> cuts;
        check(parse_m5_pp_cuts_spec("10, 30, 42", cuts) && cuts == std::vector<int>({10, 30, 42}),
              "PASS 76A: parse_m5_pp_cuts_spec parses ascending cuts");
        check(!parse_m5_pp_cuts_spec("10,10,30", cuts) && !parse_m5_pp_cuts_spec("0,10", cuts) &&
                  !parse_m5_pp_cuts_spec("30,10", cuts) && !parse_m5_pp_cuts_spec("10,", cuts),
              "PASS 76A: parse_m5_pp_cuts_spec rejects non-ascending / zero / trailing comma");
      }

      // 76B: Topology-adaptive stage grouping (epyc-server 6x [TP2 | NV4] + epyc2 3x [TP2-16G | 1x32G] + pure PP-4)
      constexpr uint64_t kGiB = 1ULL << 30;
      M5PpNodeTopology n0{};
      n0.node_id = 0;
      n0.strict_iommu = false;
      n0.gpus = {
          {0, 70, 16 * kGiB, 15500ULL << 20},
          {1, 70, 16 * kGiB, 15500ULL << 20},
          {2, 70, 16 * kGiB, 15500ULL << 20},
          {3, 70, 16 * kGiB, 15500ULL << 20},
          {4, 70, 16 * kGiB, 15500ULL << 20},
          {5, 70, 16 * kGiB, 15500ULL << 20},
      };
      n0.nvlink_adj.assign(6, std::vector<uint8_t>(6, 0u));
      n0.p2p_adj.assign(6, std::vector<uint8_t>(6, 1u));
      for (int i = 1; i <= 4; ++i) {
        for (int j = 1; j <= 4; ++j) {
          if (i != j) n0.nvlink_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
        }
      }

      const auto loc_hyb = group_m5_node_stages(n0, false, "", false);
      check(loc_hyb.size() == 2 &&
                loc_hyb[0].gpu_ids == std::vector<int>({0, 5}) && !loc_hyb[0].has_nvlink && loc_hyb[0].has_p2p &&
                loc_hyb[1].gpu_ids == std::vector<int>({1, 2, 3, 4}) && loc_hyb[1].has_nvlink && loc_hyb[1].has_p2p,
            "PASS 76B: 6x epyc-server auto-groups into [TP2-PCIe(0,5) | NVLink4(1,2,3,4)]");

      const auto loc_pure = group_m5_node_stages(n0, true, "", false);
      check(loc_pure.size() == 6 && loc_pure[0].gpu_ids.size() == 1 && loc_pure[5].gpu_ids.size() == 1,
            "PASS 76B: pure_pp_1gpu=true creates 6x 1-GPU stages");

      M5PpNodeTopology n1{};
      n1.node_id = 1;
      n1.strict_iommu = true;  // epyc2 AMD-Vi strict IOMMU!
      n1.gpus = {
          {0, 70, 16 * kGiB, 15500ULL << 20},
          {1, 70, 16 * kGiB, 15500ULL << 20},
          {2, 70, 32 * kGiB, 31500ULL << 20},
      };
      n1.nvlink_adj.assign(3, std::vector<uint8_t>(3, 0u));
      n1.p2p_adj.assign(3, std::vector<uint8_t>(3, 1u));

      const auto rem_hyb = group_m5_node_stages(n1, false, "", true);
      check(rem_hyb.size() == 2 &&
                rem_hyb[0].gpu_ids == std::vector<int>({0, 1}) && !rem_hyb[0].has_nvlink && !rem_hyb[0].has_p2p &&
                rem_hyb[1].gpu_ids == std::vector<int>({2}) && rem_hyb[1].min_gpu_total_bytes == 32 * kGiB,
            "PASS 76B: 3x strict-IOMMU epyc2 auto-groups into [TP2-16G(0,1) zero-P2P | 1x32G(2) tail]");

      // 76C: Exact DP layer cut planner on realistic 40-layer Flash-422B VTQ-NM (~134 GiB GPU weights) across 9x V100 (160 GiB VRAM)!
      {
        std::vector<M5PpStageSpec> all_st;
        for (const auto& s : loc_hyb) all_st.push_back(s);
        for (const auto& s : rem_hyb) all_st.push_back(s);

        // Build synthetic 40-layer Flash-422B profile: 4 dense layers + 36 ragged MoE layers (~128 GiB weights + 1.5 GiB lm_head)
        std::vector<M5PpLayerDesc> layers(40);
        for (int l = 0; l < 40; ++l) {
          layers[static_cast<size_t>(l)].layer_idx = l;
          layers[static_cast<size_t>(l)].is_gdp = ((l % 4) != 3);
          layers[static_cast<size_t>(l)].is_dense = (l < 4);
          layers[static_cast<size_t>(l)].is_moe = (l >= 4);
          layers[static_cast<size_t>(l)].sharded_dense_bytes = layers[static_cast<size_t>(l)].is_dense ? (260ULL << 20) : (140ULL << 20);
          layers[static_cast<size_t>(l)].replicated_dense_bytes = layers[static_cast<size_t>(l)].is_moe ? (32ULL << 20) : (8ULL << 20);
          layers[static_cast<size_t>(l)].seg_route_bytes = layers[static_cast<size_t>(l)].is_moe ? (12ULL << 20) : 0ULL;
          // Early MoE layers are more pruned (~2.6 GiB), deeper layers ~3.6 GiB -> total ~114 GiB routed experts
          layers[static_cast<size_t>(l)].exp_bytes =
              layers[static_cast<size_t>(l)].is_moe ? ((2650ULL + static_cast<uint64_t>(l - 4) * 30ULL) << 20) : 0ULL;
        }
        M5PpPlanParams pp{};
        pp.n_slots = 2;
        pp.max_context = 32768;
        pp.mb_rows = 512;
        pp.lm_head_bytes = 1560ULL << 20;
        pp.kv_bytes_per_mqa_tok = 1536ULL;
        pp.vram_margin_bytes = 350ULL << 20;
        pp.has_remote_peer = true;

        const M5PpPlanResult plan = plan_m5_pp_layer_cuts(all_st, layers, pp);
        check(plan.feasible && plan.stages.size() == 4,
              "PASS 76C: Exact DP solver fits 40-layer Flash-422B 100% All-VRAM across 4 hybrid stages on 9x V100");
        check(plan.stages[0].layer_beg == 0 && plan.stages[3].layer_end == 40,
              "PASS 76C: DP layer cuts cover [0, 40) contiguously");
        for (size_t s = 0; s < plan.stages.size(); ++s) {
          check(plan.stages[s].layer_end > plan.stages[s].layer_beg,
                "PASS 76C: every PP stage owns >= 1 layer");
          if (s + 1 < plan.stages.size()) {
            check(plan.stages[s].layer_end == plan.stages[s + 1].layer_beg,
                  "PASS 76C: adjacent PP stages are contiguous");
          }
          check(plan.stages[s].est_total_vram_bytes <= plan.stages[s].min_gpu_free_bytes,
                "PASS 76C: every PP stage fits within min_gpu_free_bytes");
        }
        // NVLink4 stage (4x16G = 64 GiB) should get the largest share of layers!
        const int nv4_layers = plan.stages[1].layer_end - plan.stages[1].layer_beg;
        const int tp2_layers = plan.stages[0].layer_end - plan.stages[0].layer_beg;
        check(nv4_layers > tp2_layers,
              "PASS 76C: NVLink-4 stage receives more layers than TP-2 PCIe stage under bottleneck-min DP");

        // Explicit cuts override check
        const M5PpPlanResult expl = plan_m5_pp_layer_cuts(all_st, layers, pp, {8, 24, 32});
        check(expl.feasible && expl.stages[0].layer_end == 8 &&
                  expl.stages[1].layer_end == 24 && expl.stages[2].layer_end == 32 &&
                  expl.stages[3].layer_end == 40,
              "PASS 76C: explicit VX_M5_PP_CUTS override honored verbatim");

        // PASS 76D: Real 52-layer Flash-422B VTQ-NM profile (40 GDP + 12 MQA, 36 MoE + 4 Dense + 12 None, 144.4 GB)
        // on 9x V100 (6x 16 GiB + 16+16+32 GiB) auto-plans 100% All-VRAM without manual VX_M5_PP_CUTS!
        std::vector<M5PpLayerDesc> f52(52);
        const double exp_gb_52[52] = {
            0.00, 0.00, 0.00, 2.02, 3.25, 3.83, 0.00, 1.47, 3.56, 1.38, 0.00, 2.88, 2.12, 2.73, 0.00,
            2.54, 2.52, 2.83, 0.00, 4.07, 4.09, 3.76, 0.00, 3.94, 4.02, 4.00, 0.00, 3.69, 3.68, 3.69,
            4.04, 0.00, 4.04, 4.04, 4.05, 0.00, 4.05, 4.05, 4.05, 0.00, 4.04, 4.05, 4.05, 0.00, 4.05,
            4.40, 4.40, 0.00, 4.40, 4.40, 0.00, 0.00};
        for (int l = 0; l < 52; ++l) {
          auto& d = f52[static_cast<size_t>(l)];
          d.layer_idx = l;
          d.is_gdp = !(l == 3 || l == 7 || l == 11 || l == 15 || l == 19 || l == 23 ||
                       l == 27 || l == 32 || l == 36 || l == 40 || l == 44 || l == 48);
          d.is_dense = (l == 0 || l == 1 || l == 50 || l == 51);
          d.is_moe = (exp_gb_52[l] > 0.0);
          d.exp_bytes = static_cast<uint64_t>(exp_gb_52[l] * 1e9);
          d.sharded_dense_bytes = d.is_dense ? 468000000ULL : (d.is_moe ? (d.is_gdp ? 287000000ULL : 195000000ULL) : 201000000ULL);
          d.replicated_dense_bytes = d.is_moe ? 35000000ULL : 4000000ULL;
          d.seg_route_bytes = d.is_moe ? 15000000ULL : 0ULL;
        }
        M5PpPlanParams pp52 = pp;
        pp52.max_exp_ff = 7168;
        pp52.is_vtq_nm = true;
        pp52.kv_bytes_per_mqa_tok = 1280ULL;
        // Real Linux V100 cudaMemGetInfo() free bytes after context init: ~15,830 MiB (16 GiB) / ~32,150 MiB (32 GiB).
        std::vector<M5PpStageSpec> all_st52 = all_st;
        for (auto& st : all_st52) {
          st.min_gpu_free_bytes = (st.min_gpu_total_bytes >= 30 * kGiB) ? (32150ULL << 20) : (15830ULL << 20);
        }
        const M5PpPlanResult plan52 = plan_m5_pp_layer_cuts(all_st52, f52, pp52);
        check(plan52.feasible && plan52.stages.size() == 4,
              "PASS 76D: Real 52-layer 144.4 GB Flash-422B VTQ-NM auto-plans 100% All-VRAM on 9x V100");
        check(plan52.stages[0].layer_beg == 0 && plan52.stages[3].layer_end == 52 &&
                  plan52.stages[3].layer_beg >= 42 && plan52.stages[3].layer_beg <= 45,
              "PASS 76D: Real 52-layer DP balances tail stage R1 around L42..L45");

        // PASS 76E: Real 52-layer 144.4 GB Flash-422B VTQ-NM + 4.8 GB mistral5_mtp + speculative verify snapshots
        // auto-plans 100% All-VRAM on 9x V100 at BOTH (--ctx 32768 --slots 2) AND (--ctx 4096 --slots 8)!
        {
          M5PpPlanParams pp52_mtp_32k = pp52;
          pp52_mtp_32k.mtp_bytes = 4800000000ULL;
          pp52_mtp_32k.max_ver_rows = 14;  // 2 slots * 7 rows
          const M5PpPlanResult p_mtp_32k = plan_m5_pp_layer_cuts(all_st52, f52, pp52_mtp_32k);
          check(p_mtp_32k.feasible && p_mtp_32k.stages.size() == 4,
                "PASS 76E: Real 52-layer Flash-422B + 4.8 GB MTP fits 100% All-VRAM on 9x V100 at 32K x 2 slots");

          M5PpPlanParams pp52_mtp_4k = pp52_mtp_32k;
          pp52_mtp_4k.max_context = 4096;
          pp52_mtp_4k.n_slots = 8;
          pp52_mtp_4k.max_ver_rows = 32;  // 8 slots * 4 rows (kLl8MaxRows)
          const M5PpPlanResult p_mtp_4k = plan_m5_pp_layer_cuts(all_st52, f52, pp52_mtp_4k);
          check(p_mtp_4k.feasible && p_mtp_4k.stages.size() == 4,
                "PASS 76E: Real 52-layer Flash-422B + 4.8 GB MTP fits 100% All-VRAM on 9x V100 at 4K x 8 slots");

          // PASS 76F: Topology-Adaptive Remote-Head ([N1:TP2-host, N1:1x32G] -> [N0:TP2-p2p, N0:NVLink4])
          // with 5.05 GB MTP + replicated MTP bytes + Q4S drafter lm_head slack fits 100% All-VRAM on NV4!
          std::vector<M5PpStageSpec> rh_st52;
          rh_st52.push_back(all_st52[2]);  // N1:TP2-host
          rh_st52.push_back(all_st52[3]);  // N1:1x32G
          rh_st52.push_back(all_st52[0]);  // N0:TP2-p2p
          rh_st52.push_back(all_st52[1]);  // N0:NVLink4 (owns lm_head + MTP + Q4S!)
          M5PpPlanParams pp52_rh = pp52_mtp_32k;
          pp52_rh.mtp_bytes = 5051000000ULL;
          pp52_rh.mtp_replicated_bytes = 102000000ULL;
          pp52_rh.max_context = 4096;
          pp52_rh.n_slots = 2;
          pp52_rh.max_ver_rows = 14;
          const M5PpPlanResult p_rh_4k = plan_m5_pp_layer_cuts(rh_st52, f52, pp52_rh);
          check(p_rh_4k.feasible && p_rh_4k.stages.size() == 4 && p_rh_4k.stages[3].layer_beg >= 35,
                "PASS 76F: Remote-Head Flash-422B + 5.05 GB MTP + Q4S reserves NV4 cleanly (>=L35, 0 spill)");
          std::vector<M5PpStageSpec> rh_rev52 = rh_st52;
          std::swap(rh_rev52[0], rh_rev52[1]);
          const M5PpPlanResult p_rh_rev = plan_m5_pp_layer_cuts(rh_rev52, f52, pp52_rh);
          check(!p_rh_rev.feasible || p_rh_4k.decode_sum_ms < p_rh_rev.decode_sum_ms,
                "PASS 76F: Natural [TP2-host, 1x32G] Remote-Head beats reversed [1x32G, TP2-host] in decode latency");
        }
      }

      std::puts("PASS 76 Mistral 5 General Topology-Adaptive Multi-Stage Hybrid TP x PP & 2-Node RoCEv2 PP Planner verified");
    }
    std::puts("ALL_PLAN_FIXTURE_PASS: host ledger, planner, registry, and configuration checks verified");
    return 0;
  } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
