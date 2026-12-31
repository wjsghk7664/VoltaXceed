#include "arch/execution_tier.h"
#include "arch/rank_route.h"
#include "core/env_registry.h"
#include "core/parse_util.h"
#include "mistral5/mistral5_env.h"
#include "mistral5/mistral5_spec_plan.h"
#include "mistral5/vtq_mod/mistral5_pp_plan.h"
#include "serve/anthropic.h"
#include "serve/backend.h"
#include "serve/bundle_discovery.h"
#include "serve/chat_template.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/logprobs.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/prefix_disk_cache.h"
#include "serve/remote_image.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/think_tracker.h"
#include "serve/tokenizer.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"
#include "spec/prose.h"
#include "spec/sampler.h"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg = "", std::source_location loc = std::source_location::current()) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL check #" << g_checks << " (" << loc.file_name() << ":" << loc.line() << ") " << msg << std::endl;
    throw std::runtime_error(std::string("check failed: ") + msg);
  }
}

vx::serve::VocabData make_test_vocab(const std::string& tmpl) {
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
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_sp("<|endoftext|>", vx::serve::kTokControl);
  (void)add_sp("<|im_start|>", vx::serve::kTokControl);
  const int32_t eos = add_sp("<|im_end|>", vx::serve::kTokControl);
  (void)add_sp("<think>", vx::serve::kTokUserDefined);
  (void)add_sp("</think>", vx::serve::kTokUserDefined);
  (void)add_sp("<tool_call>", vx::serve::kTokUserDefined);
  (void)add_sp("</tool_call>", vx::serve::kTokUserDefined);
  vd.eos = eos;
  vd.chat_template = tmpl;
  return vd;
}

// Deterministic scripted backend: emits an exact sequence of token IDs one token per decode step.
struct ScriptedBackend : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu;
  std::vector<int32_t> script;
  std::vector<size_t> pos_by_slot;
  std::vector<size_t> script_idx;
  std::vector<bool> in_use;
  std::vector<int32_t> last_prompt;
  std::shared_ptr<const vx::spec::Grammar> last_grammar;
  vx::serve::BackendStats st;
  bool throw_fault = false;
  int decode_delay_ms = 0;
  std::atomic<int> decode_calls{0};

  explicit ScriptedBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "scripted-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
    bi.max_rows = 8;
    bi.logprobs = true;
    bi.mode = "default";
    pos_by_slot.assign(4, 0);
    script_idx.assign(4, 0);
    in_use.assign(4, false);
  }

  void set_script(std::vector<int32_t> toks) {
    std::lock_guard lk(mu);
    script = std::move(toks);
  }

  const vx::serve::BackendInfo& info() const override { return bi; }

  int open() override {
    std::lock_guard lk(mu);
    for (int i = 0; i < bi.max_slots; ++i) {
      if (!in_use[static_cast<size_t>(i)]) {
        in_use[static_cast<size_t>(i)] = true;
        pos_by_slot[static_cast<size_t>(i)] = 0;
        script_idx[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }

  void close(int slot) override {
    std::lock_guard lk(mu);
    if (slot >= 0 && slot < bi.max_slots) {
      in_use[static_cast<size_t>(slot)] = false;
      pos_by_slot[static_cast<size_t>(slot)] = 0;
      script_idx[static_cast<size_t>(slot)] = 0;
    }
  }

  int position(int slot) const override {
    std::lock_guard lk(mu);
    return (slot >= 0 && slot < static_cast<int>(pos_by_slot.size()))
               ? static_cast<int>(pos_by_slot[static_cast<size_t>(slot)])
               : 0;
  }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard lk(mu);
    if (throw_fault) throw std::runtime_error("CUDA illegal memory access during prefill");
    for (auto& it : items) {
      last_prompt = it.tokens;
      pos_by_slot[static_cast<size_t>(it.slot)] += it.tokens.size();
      st.prefill_tokens += it.tokens.size();
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
        const int32_t first = script.empty() ? bi.eos[0] : script[0];
        script_idx[static_cast<size_t>(it.slot)] = script.empty() ? 0 : 1;
        if (first >= 0 && first < bi.n_vocab) it.logits[static_cast<size_t>(first)] = 20.f;
      }
    }
  }

  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    int delay_ms = 0;
    {
      std::lock_guard lk(mu);
      delay_ms = decode_delay_ms;
    }
    if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    std::lock_guard lk(mu);
    ++st.windows;
    decode_calls.fetch_add(1, std::memory_order_release);
    for (auto& it : items) {
      ++st.decode_rows;
      if (it.cfg && it.cfg->grammar) last_grammar = it.cfg->grammar;
      pos_by_slot[static_cast<size_t>(it.slot)] += 1;
      size_t& idx = script_idx[static_cast<size_t>(it.slot)];
      const int32_t nxt = idx < script.size() ? script[idx++] : bi.eos[0];
      it.out = {nxt};
      if (it.want_top_logprobs >= 0) {
        std::vector<float> z(static_cast<size_t>(bi.n_vocab), -10.f);
        if (nxt >= 0 && nxt < bi.n_vocab) z[static_cast<size_t>(nxt)] = 20.f;
        it.logprobs.push_back(vx::serve::compute_token_logprob(z.data(), z.size(), nxt, it.want_top_logprobs));
      }
    }
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(mu);
    return st;
  }
};

// Holds the engine mutex throughout a gated prefill while publishing observability
// snapshots through the same independent lock/atomic scheme as Mistral5GpuBackend.
struct BlockingPrefillSnapshotBackend final : public vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  vx::serve::BackendStats st_{};
  vx::serve::BackendStats cached_st_{};
  uint64_t engine_prefill_tokens_ = 0;
  uint64_t cached_engine_prefill_tokens_ = 0;
  int engine_mtp_depth_ = 0;
  int cached_mtp_depth_ = 0;
  std::atomic<bool> sleeping_{false};

  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  bool prefill_entered = false;
  bool release_prefill_requested = false;
  bool slot_open = false;
  size_t slot_position = 0;

  // Status gate: armed once and consumed by the first status_json() call, the same
  // one-shot scheme Gemma4StatusSnapshotBackend uses.
  mutable std::mutex status_gate_mu_;
  mutable std::condition_variable status_gate_cv_;
  mutable bool status_gate_armed_ = false;
  mutable bool status_gate_entered_ = false;
  mutable bool status_gate_released_ = false;

  BlockingPrefillSnapshotBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "blocking-prefill-snapshot";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 1;
    bi.max_context = 4096;
    bi.max_rows = 4;
    bi.prefill_rows = 4096;
    bi.mode = "default";
  }

  const vx::serve::BackendInfo& info() const override { return bi; }

  int open() override {
    std::lock_guard lk(mu_);
    if (slot_open || sleeping_.load(std::memory_order_acquire)) return -1;
    slot_open = true;
    slot_position = 0;
    return 0;
  }

  void close(int slot) override {
    std::lock_guard lk(mu_);
    if (slot == 0) {
      slot_open = false;
      slot_position = 0;
    }
  }

  int position(int slot) const override {
    std::lock_guard lk(mu_);
    return slot == 0 ? static_cast<int>(slot_position) : 0;
  }

  bool wait_until_prefill_entered() {
    std::unique_lock lk(gate_mu_);
    return gate_cv_.wait_for(lk, std::chrono::seconds(5), [&] { return prefill_entered; });
  }

  void release_prefill() {
    {
      std::lock_guard lk(gate_mu_);
      release_prefill_requested = true;
    }
    gate_cv_.notify_all();
  }

  void sync_cached_stats_locked() {
    std::lock_guard lk(stat_mu_);
    cached_st_ = st_;
    cached_engine_prefill_tokens_ = engine_prefill_tokens_;
  }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard engine_lk(mu_);
    {
      std::unique_lock gate_lk(gate_mu_);
      prefill_entered = true;
      gate_cv_.notify_all();
      (void)gate_cv_.wait_for(gate_lk, std::chrono::seconds(10), [&] { return release_prefill_requested; });
    }
    for (auto& it : items) {
      slot_position += it.tokens.size();
      st_.prefill_tokens += it.tokens.size();
      engine_prefill_tokens_ += it.tokens.size();
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
        it.logits[static_cast<size_t>(bi.eos[0])] = 20.f;
      }
    }
    st_.prefill_ms += 25.0;
    sync_cached_stats_locked();
  }

  bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
    std::lock_guard engine_lk(mu_);
    engine_prefill_tokens_ += tokens.size();
    out.assign(8, 0.5f);
    sync_cached_stats_locked();
    return true;
  }

  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    std::lock_guard engine_lk(mu_);
    ++st_.windows;
    st_.decode_rows += items.size();
    for (auto& it : items) it.out = {bi.eos[0]};
    sync_cached_stats_locked();
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return cached_st_;
  }

  bool sleep() override {
    std::lock_guard lk(mu_);
    {
      std::lock_guard stat_lk(stat_mu_);
      sleeping_.store(true, std::memory_order_release);
    }
    return true;
  }

  bool wake() override {
    std::lock_guard lk(mu_);
    return wake_with_engine_locked(engine_mtp_depth_, 0);
  }

  bool wake_with_engine(int mtp_depth, uint64_t engine_prefill_tokens) {
    std::lock_guard lk(mu_);
    return wake_with_engine_locked(mtp_depth, engine_prefill_tokens);
  }

  bool sleeping() const override { return sleeping_.load(std::memory_order_acquire); }

  std::string status_json() const override {
    if (sleeping_.load(std::memory_order_acquire)) {
      return "{\"arch\":\"mistral5\",\"sleeping\":true}";
    }
    {
      std::unique_lock gate_lk(status_gate_mu_);
      if (status_gate_armed_) {
        status_gate_armed_ = false;
        status_gate_entered_ = true;
        status_gate_cv_.notify_all();
        if (!status_gate_cv_.wait_for(gate_lk, std::chrono::seconds(5), [&] { return status_gate_released_; })) {
          throw std::runtime_error("mistral5 status gate release timed out");
        }
      }
    }
    uint64_t prefill_tokens = 0;
    int mtp_depth = 0;
    {
      std::lock_guard stat_lk(stat_mu_);
      if (sleeping_.load(std::memory_order_relaxed)) {
        return "{\"arch\":\"mistral5\",\"sleeping\":true}";
      }
      prefill_tokens = cached_engine_prefill_tokens_;
      mtp_depth = cached_mtp_depth_;
    }
    return std::format("{{\"arch\":\"mistral5\",\"sleeping\":false,\"mtp_depth\":{},\"prefill_tokens\":{}}}",
                       mtp_depth, prefill_tokens);
  }

  void pause_status_after_first_check() {
    std::lock_guard lk(status_gate_mu_);
    status_gate_armed_ = true;
    status_gate_entered_ = false;
    status_gate_released_ = false;
  }

  bool wait_until_status_first_check() {
    std::unique_lock lk(status_gate_mu_);
    return status_gate_cv_.wait_for(lk, std::chrono::seconds(5), [&] { return status_gate_entered_; });
  }

  void release_status_after_first_check() {
    {
      std::lock_guard lk(status_gate_mu_);
      status_gate_released_ = true;
    }
    status_gate_cv_.notify_all();
  }

  // Seeds one completed prefill of n tokens so stats() and the status snapshot share a known old value.
  void seed_prefill(size_t n) {
    release_prefill();
    vx::serve::PrefillItem item;
    item.slot = 0;
    item.tokens.assign(n, 3);
    item.want_logits = true;
    std::vector<vx::serve::PrefillItem> items{item};
    prefill(items);
  }

 private:
  // Caller holds mu_. Publishes depth, cached stats, engine tokens and awake in one critical section.
  bool wake_with_engine_locked(int mtp_depth, uint64_t engine_prefill_tokens) {
    engine_mtp_depth_ = mtp_depth;
    engine_prefill_tokens_ = engine_prefill_tokens;
    const int depth = engine_mtp_depth_;
    const uint64_t tokens = engine_prefill_tokens_;
    {
      std::lock_guard stat_lk(stat_mu_);
      cached_mtp_depth_ = depth;
      cached_st_ = st_;
      cached_engine_prefill_tokens_ = tokens;
      sleeping_.store(false, std::memory_order_release);
    }
    return true;
  }
};

std::shared_ptr<const vx::serve::VocabTrie> make_trie(const vx::serve::Tokenizer& tok) {
  std::vector<std::string> bytes(static_cast<size_t>(tok.n_vocab()));
  std::vector<int32_t> specials;
  for (int32_t i = 0; i < tok.n_vocab(); ++i) {
    bytes[static_cast<size_t>(i)] = tok.token_bytes(i);
    if (tok.is_special(i) || tok.type(i) == vx::serve::kTokUnused) specials.push_back(i);
  }
  return vx::serve::build_vocab_trie(bytes, specials);
}

bool grammar_accepts_text(const vx::serve::Tokenizer& tok,
                          const std::shared_ptr<const vx::serve::VocabTrie>& trie,
                          const std::string& gbnf,
                          const std::string& text) {
  vx::serve::GrammarSpec gs;
  gs.gbnf = gbnf;
  gs.root = "root";
  gs.end_tokens = {tok.data().eos};
  auto g = vx::serve::make_grammar(gs, trie);
  auto st = g->start();
  const auto ids = tok.encode(text, true);
  std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
  for (int32_t tid : ids) {
    g->allowed(st, allow);
    if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
    st = g->advance(st, tid);
  }
  g->allowed(st, allow);
  return allow[static_cast<size_t>(tok.data().eos)] != 0;
}

void test_think_without_prefill_and_budget() {
  // Template intentionally does NOT prefill <think>; model itself emits <think>...</think>
  static constexpr const char* kNoPrefillTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kNoPrefillTmpl));
  vx::serve::ChatTemplate tmpl(kNoPrefillTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  // 1) Model emits leading <think>plan</think>\nFinal answer -> cleanly split & reasoning_tokens > 0
  auto seq = tok.encode("<think>plan</think>\nFinal answer", true);
  seq.push_back(tok.data().eos);
  backend.set_script(seq);
  const std::string req_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto res = api.chat(req_body);
  check(res.reply.status == 200, "think split status 200");
  const json j = json::parse(res.reply.body);
  check(j["choices"][0]["message"]["reasoning_content"] == "plan", "reasoning_content extracted without prefill");
  check(j["choices"][0]["message"]["content"] == "Final answer", "content cleaned of <think>");
  check(j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 4,
        "reasoning_tokens counts bytes inside <think>");

  // 2) Reasoning budget cap forces </think> even when template did NOT prefill <think>
  auto long_think = tok.encode("<think>abcdefghij", true);
  long_think.push_back(tok.data().eos);
  backend.set_script(long_think);
  const std::string budget_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "budget test"}}})},
      {"temperature", 0},
      {"reasoning_budget_tokens", 3},
      {"stream", false},
  }.dump();
  auto bres = api.chat(budget_body);
  check(bres.reply.status == 200, "budget status 200");
  const json bj = json::parse(bres.reply.body);
  check(bj["choices"][0]["message"]["reasoning_content"] == "ab", "reasoning stopped at budget via forced </think>");
  check(bj["choices"][0]["message"]["content"] == "defghij", "post-budget tokens routed to content");
  check(bj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "reasoning_tokens capped at 3");

  // 2b) Leading >= 6 whitespace tokens before <think> still track reasoning & enforce budget
  auto ws_think = tok.encode("\n\n\n\n\n\n<think>abcdefgh", true);
  ws_think.push_back(tok.data().eos);
  backend.set_script(ws_think);
  auto wres = api.chat(budget_body);
  check(wres.reply.status == 200, "leading-ws think status 200");
  const json wj = json::parse(wres.reply.body);
  check(wj["choices"][0]["message"]["reasoning_content"] == "ab", "leading >=6 ws before <think> still capped");
  check(wj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "leading-ws reasoning_tokens == 3");

  // 2c) Non-whitespace token before <think> must NOT enter reasoning or inject </think> under budget
  auto literal_think = tok.encode("Use <think>abcdefgh", true);
  literal_think.push_back(tok.data().eos);
  backend.set_script(literal_think);
  auto lres = api.chat(budget_body);
  check(lres.reply.status == 200, "literal <think> status 200");
  const json lj = json::parse(lres.reply.body);
  check(!lj["choices"][0]["message"].contains("reasoning_content"), "literal <think> after content is not reasoning");
  check(lj["choices"][0]["message"]["content"] == "Use <think>abcdefgh", "literal <think> content uncorrupted");
  check(lj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "literal <think> reasoning_tokens == 0");

  // 2d) response_format: json_object with <think> inside value is never hijacked by budget guard
  auto json_think = tok.encode(R"({"t":"<think>abcdef"})", true);
  json_think.push_back(tok.data().eos);
  backend.set_script(json_think);
  const std::string jf_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "json"}}})},
      {"response_format", {{"type", "json_object"}}},
      {"reasoning_budget_tokens", 2},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto jfres = api.chat(jf_body);
  check(jfres.reply.status == 200, "json_object <think> status 200");
  const json jfj = json::parse(jfres.reply.body);
  check(jfj["choices"][0]["message"]["content"] == R"({"t":"<think>abcdef"})", "json_object output uncorrupted");
  check(jfj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "json_object reasoning_tokens == 0");

  // 3) Unclosed <think> in an earlier assistant turn must NOT trigger reasoning_start on the new turn
  static constexpr const char* kMultiTurnTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{% if message['role'] == 'assistant' %}<think>old{% endif %}"
      "{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::ChatTemplate mt_tmpl(kMultiTurnTmpl, "", "<|im_end|>");
  vx::serve::Api mt_api(sched, tok, &mt_tmpl, trie, ac);
  auto plain_seq = tok.encode("Plain reply", true);
  plain_seq.push_back(tok.data().eos);
  backend.set_script(plain_seq);
  const std::string mt_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages",
       json::array({json{{"role", "user"}, {"content", "q1"}},
                    json{{"role", "assistant"}, {"content", "a1"}},
                    json{{"role", "user"}, {"content", "q2"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto mt_res = mt_api.chat(mt_body);
  check(mt_res.reply.status == 200, "multi-turn status 200");
  const json mtj = json::parse(mt_res.reply.body);
  check(!mtj["choices"][0]["message"].contains("reasoning_content"), "earlier unclosed <think> must not hijack new turn");
  check(mtj["choices"][0]["message"]["content"] == "Plain reply", "plain reply stays in content");

  sched.stop();
}

void test_streaming_tool_calls_json_fallback_and_gbnf() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = false;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({json{
      {"type", "function"},
      {"function",
       {{"name", "write_file"},
        {"description", "Write a file"},
        {"parameters",
         {{"type", "object"},
          {"properties",
           {{"path", {{"type", "string"}}},
            {"content", {{"type", "string"}}},
            {"line_count", {{"type", "integer"}}}}},
          {"required", json::array({"path", "content"})}}}}}}});

  // 1) Verify tool_gbnf allows HTML/JSX/C++ \n< lines and enforces required parameters
  const std::string gbnf = api.render_tool_gbnf(tools.dump(), "write_file", false);
  const std::string html_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "<parameter=content>\n<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>\n</parameter>\n"
      "<parameter=line_count>\n7\n</parameter>\n"
      "</function>\n</tool_call>";
  check(grammar_accepts_text(tok, trie, gbnf, html_call), "tool_gbnf accepts HTML/JSX/C++/conflict-marker \\n< lines");

  const std::string missing_req_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "</function>\n</tool_call>";
  check(!grammar_accepts_text(tok, trie, gbnf, missing_req_call), "tool_gbnf rejects missing required parameter");

  // 2) Incremental SSE streaming of XML tool_call arguments matches non-streaming byte-for-byte
  auto xml_toks = tok.encode(html_call, true);
  xml_toks.push_back(tok.data().eos);
  backend.set_script(xml_toks);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write app.tsx"}}})},
      {"tools", tools},
      {"temperature", 0},
  };
  json nonstream_req = base_req;
  nonstream_req["stream"] = false;
  auto ns_res = api.chat(nonstream_req.dump());
  check(ns_res.reply.status == 200, "non-stream tool call status 200");
  const json ns_j = json::parse(ns_res.reply.body);
  check(ns_j["choices"][0]["finish_reason"] == "tool_calls", "non-stream finish_reason tool_calls");
  const std::string ns_args = ns_j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
  const json ns_args_obj = json::parse(ns_args);
  check(ns_args_obj["path"] == "app.tsx", "parsed path");
  check(ns_args_obj["content"] == "<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>",
        "parsed multi-line HTML/JSX content");
  check(ns_args_obj["line_count"] == 7, "parsed integer schema type");

  // Streaming version: verify multiple argument delta events arrive incrementally
  backend.set_script(xml_toks);
  json stream_req = base_req;
  stream_req["stream"] = true;
  auto st_res = api.chat(stream_req.dump());
  check(st_res.stream != nullptr, "stream tool call returns EventQueue");
  std::string streamed_name, streamed_id, streamed_args, streamed_finish;
  int arg_chunks = 0;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!st_res.stream->pop(ev, 5000, to)) {
      check(!to, "stream timed out");
      break;
    }
    if (ev == "[DONE]") break;
    const json c = json::parse(ev);
    if (!c.contains("choices") || c["choices"].empty()) continue;
    const json& ch = c["choices"][0];
    if (ch.contains("finish_reason") && ch["finish_reason"].is_string())
      streamed_finish = ch["finish_reason"].get<std::string>();
    const json& dl = ch["delta"];
    if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
      const json& tc = dl["tool_calls"][0];
      if (tc.contains("id") && tc["id"].is_string()) streamed_id = tc["id"].get<std::string>();
      const json& fn = tc["function"];
      if (fn.contains("name") && fn["name"].is_string()) streamed_name = fn["name"].get<std::string>();
      if (fn.contains("arguments") && fn["arguments"].is_string() && !fn["arguments"].get<std::string>().empty()) {
        streamed_args += fn["arguments"].get<std::string>();
        ++arg_chunks;
      }
    }
  }
  check(!streamed_id.empty(), "streamed tool call id emitted");
  check(streamed_name == "write_file", "streamed tool call name emitted");
  check(arg_chunks >= 4, "tool call arguments streamed incrementally across multiple SSE chunks");
  check(streamed_args == ns_args, "concatenated streamed tool args match non-streaming byte-for-byte");
  check(streamed_finish == "tool_calls", "streamed finish_reason == tool_calls");

  // 3) Ollama /api/chat streaming reassembles incremental tool deltas into a valid JSON object
  backend.set_script(xml_toks);
  const std::string ol_req = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
      {"tools", tools},
      {"options", {{"temperature", 0}}},
      {"stream", true},
  }.dump();
  auto ol_res = vx::serve::ollama_chat(api, ol_req, "qwen4-35b-a3b");
  check(ol_res.stream != nullptr, "ollama streaming returns queue");
  json ol_tool_args;
  bool ol_saw_tool = false;
  bool ol_saw_done = false;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!ol_res.stream->pop(ev, 5000, to)) {
      check(!to, "ollama stream timed out");
      break;
    }
    const std::string line = ol_res.line(ev);
    if (line.empty()) continue;
    const json lj = json::parse(line);
    if (lj.contains("message") && lj["message"].contains("tool_calls")) {
      ol_saw_tool = true;
      ol_tool_args = lj["message"]["tool_calls"][0]["function"]["arguments"];
    }
    if (lj.value("done", false)) ol_saw_done = true;
  }
  check(ol_saw_tool && ol_saw_done, "ollama streaming emitted reassembled tool_calls + done line");
  check(ol_tool_args.is_object() && ol_tool_args["path"] == "app.tsx" && ol_tool_args["line_count"] == 7,
        "ollama streaming tool arguments parsed as JSON object");

  // 4) JSON <tool_call>{"name":...,"arguments":...}</tool_call> fallback
  const std::string json_call = R"(<tool_call>{"name":"write_file","arguments":{"path":"b.py","content":"x=1","line_count":1}}</tool_call>)";
  auto json_toks = tok.encode(json_call, true);
  json_toks.push_back(tok.data().eos);
  backend.set_script(json_toks);
  auto jres = api.chat(nonstream_req.dump());
  check(jres.reply.status == 200, "JSON tool_call fallback status 200");
  const json jj = json::parse(jres.reply.body);
  check(jj["choices"][0]["finish_reason"] == "tool_calls", "JSON fallback finish_reason == tool_calls");
  check(jj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file", "JSON fallback name");
  const json jargs = json::parse(jj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
  check(jargs["path"] == "b.py" && jargs["line_count"] == 1, "JSON fallback arguments");

  // 5) Omitted </tool_call> after </function> must NOT erase subsequent text or second tool call
  const std::string two_calls_omitted_close =
      "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n"
      "Next:\n"
      "<tool_call>\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>";
  auto two_toks = tok.encode(two_calls_omitted_close, true);
  two_toks.push_back(tok.data().eos);
  backend.set_script(two_toks);
  auto two_res = api.chat(nonstream_req.dump());
  check(two_res.reply.status == 200, "omitted </tool_call> status 200");
  const json two_j = json::parse(two_res.reply.body);
  check(two_j["choices"][0]["message"]["tool_calls"].size() == 2, "both tool calls preserved when first omits </tool_call>");
  check(two_j["choices"][0]["message"]["content"] == "Next:", "intervening text preserved");

  // 6) Malformed <parameter=foo\n</function>\n</tool_call> does not swallow subsequent assistant content
  const std::string malformed_param =
      "<tool_call>\n<function=write_file>\n<parameter=path\n</function>\n</tool_call>\nRecovered text";
  auto mf_toks = tok.encode(malformed_param, true);
  mf_toks.push_back(tok.data().eos);
  backend.set_script(mf_toks);
  auto mf_res = api.chat(nonstream_req.dump());
  check(mf_res.reply.status == 200, "malformed <parameter= status 200");
  const json mf_j = json::parse(mf_res.reply.body);
  check(mf_j["choices"][0]["message"]["content"] == "Recovered text", "content after malformed parameter preserved");

  // 7) P1-8 regression: truncated DSML <invoke>/<parameter> (e.g. max_tokens cut) must NOT fabricate tool_calls
  const std::string dsml_trunc =
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"write_file\">"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"path\" string=\"true\">app.ts";
  auto dsml_trunc_toks = tok.encode(dsml_trunc, true);
  dsml_trunc_toks.push_back(tok.data().eos);
  backend.set_script(dsml_trunc_toks);
  auto dt_res = api.chat(nonstream_req.dump());
  check(dt_res.reply.status == 200, "truncated DSML status 200");
  const json dt_j = json::parse(dt_res.reply.body);
  check(!dt_j["choices"][0]["message"].contains("tool_calls") ||
            dt_j["choices"][0]["message"]["tool_calls"].empty(),
        "truncated DSML does not fabricate completed tool_calls");
  check(dt_j["choices"][0]["message"]["content"].is_string() &&
            dt_j["choices"][0]["message"]["content"].get<std::string>().find("app.ts") != std::string::npos,
        "truncated DSML raw text preserved in content");

  const std::string dsml_ok =
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"write_file\">"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"path\" string=\"true\">app.ts"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter>"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>";
  auto dsml_ok_toks = tok.encode(dsml_ok, true);
  dsml_ok_toks.push_back(tok.data().eos);
  backend.set_script(dsml_ok_toks);
  auto dok_res = api.chat(nonstream_req.dump());
  check(dok_res.reply.status == 200, "complete DSML status 200");
  const json dok_j = json::parse(dok_res.reply.body);
  check(dok_j["choices"][0]["finish_reason"] == "tool_calls" &&
            dok_j["choices"][0]["message"]["tool_calls"].size() == 1 &&
            dok_j["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file",
        "complete DSML parsed into tool_calls");
  const json dok_args = json::parse(dok_j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
  check(dok_args["path"] == "app.ts", "complete DSML parameter value preserved");

  sched.stop();
}

void test_http_endpoints_and_metadata() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.model_meta.size_bytes = 21'000'000'000ULL;
  ac.model_meta.n_layer = 40;
  ac.model_meta.n_embd = 2048;
  ac.model_meta.parameter_size = "35B";
  ac.model_meta.quantization_level = "FITQ";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());
  {
    auto r = cli.Get("/");
    check(r && r->status == 200 && r->body == "Ollama is running", "GET / Ollama readiness");
  }
  {
    auto r = cli.Get("/v1/models/qwen4-35b-a3b");
    check(r && r->status == 200, "GET /v1/models/:id found");
    const json mj = json::parse(r->body);
    check(mj["id"] == "qwen4-35b-a3b" && mj["object"] == "model", "GET /v1/models/:id body");
  }
  {
    auto r = cli.Get("/v1/models/nonexistent-model");
    check(r && r->status == 404, "GET /v1/models/:id 404 for unknown model");
    const json ej = json::parse(r->body);
    check(ej["error"]["code"] == "model_not_found", "404 model_not_found code");
  }
  {
    auto r = cli.Get("/metrics");
    check(r && r->status == 200, "GET /metrics status 200");
    check(r->body.find("vx_up 1\n") != std::string::npos, "/metrics has vx_up 1");
    check(r->body.find("vx_requests_submitted_total ") != std::string::npos, "/metrics has submitted counter");
    check(r->body.find("vx_context_max_tokens 4096\n") != std::string::npos, "/metrics has context max tokens");
  }
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/chat/completions", h);
    check(r && r->status == 204, "CORS preflight 204");
    const std::string allow_hdrs = r->get_header_value("Access-Control-Allow-Headers");
    check(allow_hdrs.find("x-stainless-lang") != std::string::npos, "CORS allows OpenAI JS SDK x-stainless-*");
    check(allow_hdrs.find("x-api-key") != std::string::npos, "CORS allows x-api-key");
  }
  {
    auto r = cli.Post("/api/show", "{}", "application/json");
    check(r && r->status == 200, "POST /api/show 200");
    const json sj = json::parse(r->body);
    check(sj["model_info"]["qwen4exp.context_length"] == 4096, "/api/show exposes real context_length");
    check(sj["details"]["parameter_size"] == "35B", "/api/show exposes parameter_size");
    check(sj["details"]["quantization_level"] == "FITQ", "/api/show exposes quantization_level");
  }
  {
    auto r = cli.Get("/api/tags");
    check(r && r->status == 200, "GET /api/tags 200");
    const json tj = json::parse(r->body);
    check(tj["models"][0]["size"].get<uint64_t>() == 21'000'000'000ULL, "/api/tags exposes real size");
  }
  {
    auto r = cli.Get("/api/ps");
    check(r && r->status == 200, "GET /api/ps 200");
    const json pj = json::parse(r->body);
    check(pj["models"][0]["context_length"] == 4096, "/api/ps exposes context_length");
  }
  {
    // Trigger sticky backend fault: /health must return 503 while /metrics must STILL return 200 with vx_up 0
    {
      std::lock_guard lk(backend.mu);
      backend.throw_fault = true;
    }
    const std::string bad_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "boom"}}})},
        {"stream", false},
    }.dump();
    auto fr = api.chat(bad_req);
    check(fr.reply.status == 503, "faulted chat returns 503");
    auto hr = cli.Get("/health");
    check(hr && hr->status == 503, "/health returns 503 when faulted");
    auto mr = cli.Get("/metrics");
    check(mr && mr->status == 200, "/metrics still returns HTTP 200 when faulted so Prometheus ingests vx_up 0");
    check(mr->body.find("vx_up 0\n") != std::string::npos, "/metrics reports vx_up 0 when faulted");
  }

  sched.stop();
  svr.stop();
}

void test_metrics_nonblocking_during_prefill() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  BlockingPrefillSnapshotBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "metrics-lock-split";
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(api, hc);
  svr.start();
  httplib::Client cli("127.0.0.1", svr.port());
  cli.set_read_timeout(2, 0);

  int chat_status = -1;
  std::thread chat_th([&] {
    try {
      const std::string req = json{
          {"model", "metrics-lock-split"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hold prefill"}}})},
          {"max_tokens", 1},
          {"temperature", 0},
          {"stream", false},
      }.dump();
      chat_status = api.chat(req).reply.status;
    } catch (const std::exception&) {
      chat_status = -1;
    }
  });

  const bool entered = backend.wait_until_prefill_entered();
  const auto metric_at = [&](const char* path) {
    const auto t0 = std::chrono::steady_clock::now();
    auto result = cli.Get(path);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return std::pair{std::move(result), elapsed_ms};
  };
  auto [metrics_during, metrics_during_ms] = metric_at("/metrics");
  auto [status_during, status_during_ms] = metric_at("/v1/status");
  auto [slots_during, slots_during_ms] = metric_at("/slots");

  backend.release_prefill();
  chat_th.join();
  auto [metrics_after, metrics_after_ms] = metric_at("/metrics");
  (void)metrics_after_ms;
  auto status_before_embed = cli.Get("/v1/status");
  auto embed_completed = cli.Post("/v1/embeddings", R"({"model":"metrics-lock-split","input":"embed stats"})",
                                  "application/json");
  auto status_after_embed = cli.Get("/v1/status");

  auto wait_sleep_state = [&](bool expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (backend.sleeping() != expected && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return backend.sleeping() == expected;
  };
  sched.request_sleep();
  const bool sleep_entered = wait_sleep_state(true);
  auto metrics_sleep = cli.Get("/metrics");
  auto status_sleep = cli.Get("/v1/status");
  sched.request_wake();
  const bool wake_entered = wait_sleep_state(false);
  auto metrics_wake = cli.Get("/metrics");

  sched.stop();
  svr.stop();

  // 1. The background request reached the gated prefill and completed after release.
  check(entered && chat_status == 200, "metrics lock split #1: gated prefill entered and chat completed");

  // 2. /metrics avoids mu_ and returns the previous complete snapshot promptly while prefill is blocked.
  check(metrics_during && metrics_during->status == 200 && metrics_during_ms < 1500.0 &&
            metrics_during->body.find("vx_up 1\n") != std::string::npos &&
            metrics_during->body.find("vx_sleeping 0\n") != std::string::npos &&
            metrics_during->body.find("vx_prefill_tokens_total 0\n") != std::string::npos,
        "metrics lock split #2: /metrics is nonblocking and returns the previous snapshot");

  // 3. /v1/status and /slots also stay responsive while the engine mutex is held.
  const json status_during_json = status_during && status_during->status == 200 ? json::parse(status_during->body) : json{};
  const json slots_during_json = slots_during && slots_during->status == 200 ? json::parse(slots_during->body) : json{};
  check(status_during && status_during->status == 200 && status_during_ms < 1500.0 &&
            slots_during && slots_during->status == 200 && slots_during_ms < 1500.0 &&
            status_during_json.contains("engine_detail") &&
            status_during_json["engine_detail"].value("arch", "") == "mistral5" &&
            slots_during_json.is_array() && !slots_during_json.empty(),
        "metrics lock split #3: /v1/status and /slots are nonblocking with valid JSON");

  // 4. Releasing prefill publishes the new cumulative token and duration snapshot.
  const auto completed_stats = backend.stats();
  const std::string token_metric = std::format("vx_prefill_tokens_total {}\n", completed_stats.prefill_tokens);
  const std::string duration_metric =
      std::format("vx_prefill_duration_seconds_total {:.6f}\n", completed_stats.prefill_ms / 1000.0);
  check(metrics_after && metrics_after->status == 200 && completed_stats.prefill_tokens > 0 && completed_stats.prefill_ms > 0 &&
            metrics_after->body.find(token_metric) != std::string::npos &&
            metrics_after->body.find(duration_metric) != std::string::npos,
        "metrics lock split #4: completed prefill publishes token and duration counters");

  // 5. Embedding publishes the engine prefill-token snapshot through /v1/status.
  const json status_before_embed_json =
      status_before_embed && status_before_embed->status == 200 ? json::parse(status_before_embed->body) : json{};
  const json status_after_embed_json =
      status_after_embed && status_after_embed->status == 200 ? json::parse(status_after_embed->body) : json{};
  const uint64_t prefill_before_embed =
      status_before_embed_json.contains("engine_detail")
          ? status_before_embed_json["engine_detail"].value("prefill_tokens", uint64_t{0})
          : uint64_t{0};
  const uint64_t prefill_after_embed =
      status_after_embed_json.contains("engine_detail")
          ? status_after_embed_json["engine_detail"].value("prefill_tokens", uint64_t{0})
          : uint64_t{0};
  check(status_before_embed && status_before_embed->status == 200 && embed_completed && embed_completed->status == 200 &&
            status_after_embed && status_after_embed->status == 200 &&
            status_before_embed_json.contains("engine_detail") && status_after_embed_json.contains("engine_detail") &&
            prefill_after_embed > prefill_before_embed,
        "metrics lock split #5: embedding publishes engine prefill_tokens through /v1/status");

  // 6. Sleep/wake transitions are deadline-polled before checking metrics/status.
  const json status_sleep_json = status_sleep && status_sleep->status == 200 ? json::parse(status_sleep->body) : json{};
  check(sleep_entered && wake_entered && metrics_sleep && metrics_sleep->status == 200 &&
            metrics_sleep->body.find("vx_sleeping 1\n") != std::string::npos &&
            metrics_sleep->body.find(token_metric) != std::string::npos &&
            status_sleep_json.contains("engine_detail") && status_sleep_json["engine_detail"].value("sleeping", false) &&
            metrics_wake && metrics_wake->status == 200 && metrics_wake->body.find("vx_sleeping 0\n") != std::string::npos,
        "metrics lock split #6: sleep preserves counters and wake restores vx_sleeping 0");
}

struct Gemma4StatusSnapshotBackend final : public vx::serve::Backend {
  struct CachedEngineInfo {
    int world_size = 2;
    bool p2p_nvlink = true;
    int kv_ram_layers = 0;
    int dflash_block_size = 16;
  };
  struct CachedEngineStats {
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;
    uint64_t dflash_windows = 4;
    uint64_t dflash_accepted = 8;
  };

  vx::serve::BackendInfo info_;
  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  vx::serve::BackendStats st_{};
  vx::serve::BackendStats cached_st_{};
  CachedEngineInfo cached_ei_{};
  CachedEngineStats cached_es_{};
  std::atomic<bool> sleeping_{false};
  int generation_ = 2;

  mutable std::mutex gate_mu_;
  mutable std::condition_variable gate_cv_;
  mutable bool gate_armed_ = false;
  mutable bool gate_entered_ = false;
  mutable bool gate_released_ = false;

  Gemma4StatusSnapshotBackend() {
    info_.name = "gemma4-status-snapshot";
    info_.n_vocab = 8;
    info_.eos = {1};
    info_.max_slots = 1;
    info_.max_context = 4096;
    info_.max_rows = 1;
    publish_engine_state_locked(2, 120, 45);
  }

  const vx::serve::BackendInfo& info() const override { return info_; }
  int open() override { return sleeping() ? -1 : 0; }
  void close(int slot) override { (void)slot; }
  int position(int slot) const override { return slot == 0 ? 0 : -1; }
  void prefill(std::vector<vx::serve::PrefillItem>& items) override { (void)items; }
  void decode(std::vector<vx::serve::DecodeItem>& items) override { (void)items; }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return cached_st_;
  }

  bool sleep() override {
    std::lock_guard engine_lk(mu_);
    if (sleeping_.load(std::memory_order_relaxed)) return true;
    std::lock_guard stat_lk(stat_mu_);
    sleeping_.store(true, std::memory_order_release);
    return true;
  }

  bool wake() override {
    std::lock_guard engine_lk(mu_);
    if (!sleeping_.load(std::memory_order_relaxed)) return true;
    const int next = generation_ + 1;
    publish_engine_state_locked(next, static_cast<uint64_t>(next) * 100, static_cast<uint64_t>(next) * 10);
    return true;
  }

  bool wake_with_stats(int kv_ram_layers, uint64_t prefill_tokens, uint64_t decode_tokens) {
    std::lock_guard engine_lk(mu_);
    publish_engine_state_locked(kv_ram_layers, prefill_tokens, decode_tokens);
    return true;
  }

  bool sleeping() const override { return sleeping_.load(std::memory_order_acquire); }

  std::string status_json() const override {
    if (sleeping_.load(std::memory_order_acquire)) {
      return "{\"arch\":\"gemma4\",\"sleeping\":true}";
    }
    {
      std::unique_lock gate_lk(gate_mu_);
      if (gate_armed_) {
        gate_armed_ = false;
        gate_entered_ = true;
        gate_cv_.notify_all();
        if (!gate_cv_.wait_for(gate_lk, std::chrono::seconds(5), [&] { return gate_released_; })) {
          throw std::runtime_error("gemma4 status gate release timed out");
        }
      }
    }
    CachedEngineStats es{};
    CachedEngineInfo ei{};
    {
      std::lock_guard stat_lk(stat_mu_);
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
        ei.world_size,
        ei.p2p_nvlink ? "true" : "false",
        "false",
        1.0,
        ei.kv_ram_layers,
        "true",
        ei.dflash_block_size,
        etau,
        es.prefill_tokens,
        es.decode_tokens);
  }

  void pause_status_after_first_check() {
    std::lock_guard lk(gate_mu_);
    gate_armed_ = true;
    gate_entered_ = false;
    gate_released_ = false;
  }

  bool wait_until_status_first_check() {
    std::unique_lock lk(gate_mu_);
    return gate_cv_.wait_for(lk, std::chrono::seconds(5), [&] { return gate_entered_; });
  }

  void release_status_after_first_check() {
    {
      std::lock_guard lk(gate_mu_);
      gate_released_ = true;
    }
    gate_cv_.notify_all();
  }

 private:
  void publish_engine_state_locked(int kv_ram_layers, uint64_t prefill_tokens, uint64_t decode_tokens) {
    CachedEngineInfo new_ei{};
    new_ei.kv_ram_layers = kv_ram_layers;
    CachedEngineStats new_es{};
    new_es.prefill_tokens = prefill_tokens;
    new_es.decode_tokens = decode_tokens;
    std::lock_guard stat_lk(stat_mu_);
    cached_ei_ = new_ei;
    cached_st_ = st_;
    cached_es_ = new_es;
    sleeping_.store(false, std::memory_order_release);
    generation_ = kv_ram_layers;
  }
};

struct Hy4StatsOnlySnapshotBackend final : public vx::serve::Backend {
  vx::serve::BackendInfo info_;
  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  vx::serve::BackendStats stats_{};
  vx::serve::BackendStats cached_stats_{};

  Hy4StatsOnlySnapshotBackend() {
    info_.name = "hy4-stats-only-snapshot";
    info_.n_vocab = 8;
    info_.eos = {1};
    info_.max_slots = 1;
    info_.max_context = 4096;
    info_.max_rows = 1;
  }

  const vx::serve::BackendInfo& info() const override { return info_; }
  int open() override { return 0; }
  void close(int slot) override { (void)slot; }
  int position(int slot) const override { return slot == 0 ? 0 : -1; }
  void prefill(std::vector<vx::serve::PrefillItem>& items) override { (void)items; }
  void decode(std::vector<vx::serve::DecodeItem>& items) override { (void)items; }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return cached_stats_;
  }

  void set_prefill_tokens(uint64_t value) {
    std::lock_guard engine_lk(mu_);
    stats_.prefill_tokens = value;
    sync_cached_stats_locked();
  }

 private:
  void sync_cached_stats_locked() {
    std::lock_guard stat_lk(stat_mu_);
    cached_stats_ = stats_;
  }
};

void test_mistral5_status_json_wake_snapshot_consistency() {
  // 1. A query paused immediately after its first false load must recheck sleep under stat_mu_.
  BlockingPrefillSnapshotBackend sleep_backend(8, 1);
  sleep_backend.seed_prefill(7);
  sleep_backend.pause_status_after_first_check();
  std::string sleep_response;
  std::string sleep_error;
  std::thread sleep_query([&] {
    try {
      sleep_response = sleep_backend.status_json();
    } catch (const std::exception& e) {
      sleep_error = e.what();
    }
  });
  const bool sleep_gate_entered = sleep_backend.wait_until_status_first_check();
  const bool sleep_ok = sleep_backend.sleep();
  sleep_backend.release_status_after_first_check();
  sleep_query.join();
  const json sleep_json = sleep_error.empty() ? json::parse(sleep_response) : json{};
  const auto sleep_stats = sleep_backend.stats();
  check(sleep_gate_entered && sleep_ok && sleep_error.empty() && sleep_json.value("sleeping", false) &&
            !sleep_json.contains("prefill_tokens") && sleep_stats.prefill_tokens == 7,
        "mistral5 snapshot race #1: stat_mu_ recheck hides the old engine after sleep");

  // 2. A sleep/wake pair while paused must publish exactly one complete new generation, never a mixed pair.
  BlockingPrefillSnapshotBackend wake_backend(8, 1);
  wake_backend.seed_prefill(7);
  wake_backend.pause_status_after_first_check();
  std::string wake_response;
  std::string wake_error;
  std::thread wake_query([&] {
    try {
      wake_response = wake_backend.status_json();
    } catch (const std::exception& e) {
      wake_error = e.what();
    }
  });
  const bool wake_gate_entered = wake_backend.wait_until_status_first_check();
  const bool transition_sleep_ok = wake_backend.sleep();
  const bool transition_wake_ok = wake_backend.wake_with_engine(6, 0);
  wake_backend.release_status_after_first_check();
  wake_query.join();
  const json wake_json = wake_error.empty() ? json::parse(wake_response) : json{};
  const int wake_depth = wake_json.value("mtp_depth", -1);
  const uint64_t wake_prefill = wake_json.value("prefill_tokens", uint64_t{0});
  const auto wake_stats = wake_backend.stats();
  check(wake_gate_entered && transition_sleep_ok && transition_wake_ok && wake_error.empty() &&
            !wake_json.value("sleeping", true) && wake_depth == 6 && wake_prefill == 0 &&
            !(wake_depth == 6 && wake_prefill == 7) && wake_stats.prefill_tokens == 7,
        "mistral5 snapshot race #2: wake publishes new engine info and stats in one critical section");

  // 3. Every observed generation must satisfy the deterministic info/stat mapping under parallel transitions.
  BlockingPrefillSnapshotBackend stress_backend(8, 1);
  stress_backend.seed_prefill(7);
  stress_backend.sleep();
  stress_backend.wake_with_engine(1, 100);
  std::atomic<bool> stress_stop{false};
  std::atomic<int> observed_generation{1};
  std::atomic<int> awake_responses{0};
  std::atomic<int> mixed_responses{0};
  std::string stress_error;
  std::thread stress_query([&] {
    try {
      while (!stress_stop.load(std::memory_order_acquire)) {
        const json current = json::parse(stress_backend.status_json());
        if (current.value("sleeping", false)) continue;
        const int depth = current.value("mtp_depth", -1);
        const uint64_t tokens = current.value("prefill_tokens", uint64_t{0});
        const auto st = stress_backend.stats();
        ++awake_responses;
        if (depth < 1 || tokens != static_cast<uint64_t>(depth) * 100 || st.prefill_tokens != 7 ||
            st.prefill_ms != 25.0) {
          ++mixed_responses;
        }
        observed_generation.store(depth, std::memory_order_release);
      }
    } catch (const std::exception& e) {
      stress_error = e.what();
    }
  });
  bool stress_completed = true;
  for (int generation = 2; generation <= 256; ++generation) {
    if (!stress_backend.sleep() ||
        !stress_backend.wake_with_engine(generation, static_cast<uint64_t>(generation) * 100)) {
      stress_completed = false;
      break;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (observed_generation.load(std::memory_order_acquire) != generation &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    if (observed_generation.load(std::memory_order_acquire) != generation) {
      stress_completed = false;
      break;
    }
  }
  stress_stop.store(true, std::memory_order_release);
  stress_query.join();
  check(stress_completed && stress_error.empty() && awake_responses.load() >= 255 && mixed_responses.load() == 0,
        "mistral5 snapshot race #3: 255 parallel sleep/wake generations never mix engine info and stats");
}

void test_gemma4_status_json_wake_snapshot_consistency() {
  // 1. A query paused immediately after its first false load must recheck sleep under stat_mu_.
  Gemma4StatusSnapshotBackend sleep_backend;
  sleep_backend.pause_status_after_first_check();
  std::string sleep_response;
  std::string sleep_error;
  std::thread sleep_query([&] {
    try {
      sleep_response = sleep_backend.status_json();
    } catch (const std::exception& e) {
      sleep_error = e.what();
    }
  });
  const bool sleep_gate_entered = sleep_backend.wait_until_status_first_check();
  const bool sleep_ok = sleep_backend.sleep();
  sleep_backend.release_status_after_first_check();
  sleep_query.join();
  const json sleep_json = sleep_error.empty() ? json::parse(sleep_response) : json{};
  check(sleep_gate_entered && sleep_ok && sleep_error.empty() && sleep_json.value("sleeping", false),
        "gemma4 snapshot race #1: stat_mu_ recheck hides the old engine after sleep");

  // 2. A sleep/wake pair while paused must publish exactly one complete new generation, never a mixed pair.
  Gemma4StatusSnapshotBackend wake_backend;
  wake_backend.pause_status_after_first_check();
  std::string wake_response;
  std::string wake_error;
  std::thread wake_query([&] {
    try {
      wake_response = wake_backend.status_json();
    } catch (const std::exception& e) {
      wake_error = e.what();
    }
  });
  const bool wake_gate_entered = wake_backend.wait_until_status_first_check();
  const bool transition_sleep_ok = wake_backend.sleep();
  const bool transition_wake_ok = wake_backend.wake_with_stats(6, 0, 0);
  wake_backend.release_status_after_first_check();
  wake_query.join();
  const json wake_json = wake_error.empty() ? json::parse(wake_response) : json{};
  const int wake_kv = wake_json.value("kv_ram_layers", -1);
  const uint64_t wake_prefill = wake_json.value("prefill_tokens", uint64_t{0});
  const uint64_t wake_decode = wake_json.value("decode_tokens", uint64_t{0});
  check(wake_gate_entered && transition_sleep_ok && transition_wake_ok && wake_error.empty() &&
            wake_json.size() == 11 && wake_kv == 6 && wake_prefill == 0 && wake_decode == 0 &&
            !(wake_kv == 6 && wake_prefill == 120),
        "gemma4 snapshot race #2: wake publishes new engine info and stats in one critical section");

  // 3. Every observed generation must satisfy the deterministic info/stat mapping under parallel transitions.
  Gemma4StatusSnapshotBackend stress_backend;
  stress_backend.sleep();
  stress_backend.wake_with_stats(1, 100, 10);
  std::atomic<bool> stress_stop{false};
  std::atomic<int> observed_generation{1};
  std::atomic<int> awake_responses{0};
  std::atomic<int> mixed_responses{0};
  std::string stress_error;
  std::thread stress_query([&] {
    try {
      while (!stress_stop.load(std::memory_order_acquire)) {
        const json current = json::parse(stress_backend.status_json());
        if (current.value("sleeping", false)) continue;
        const int kv = current.value("kv_ram_layers", -1);
        const uint64_t prefill = current.value("prefill_tokens", uint64_t{0});
        const uint64_t decode = current.value("decode_tokens", uint64_t{0});
        ++awake_responses;
        if (kv < 1 || prefill != static_cast<uint64_t>(kv) * 100 || decode != static_cast<uint64_t>(kv) * 10) {
          ++mixed_responses;
        }
        observed_generation.store(kv, std::memory_order_release);
      }
    } catch (const std::exception& e) {
      stress_error = e.what();
    }
  });
  bool stress_completed = true;
  for (int generation = 2; generation <= 256; ++generation) {
    if (!stress_backend.sleep() ||
        !stress_backend.wake_with_stats(generation, static_cast<uint64_t>(generation) * 100,
                                        static_cast<uint64_t>(generation) * 10)) {
      stress_completed = false;
      break;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (observed_generation.load(std::memory_order_acquire) != generation &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    if (observed_generation.load(std::memory_order_acquire) != generation) {
      stress_completed = false;
      break;
    }
  }
  stress_stop.store(true, std::memory_order_release);
  stress_query.join();
  check(stress_completed && stress_error.empty() && awake_responses.load() >= 255 && mixed_responses.load() == 0,
        "gemma4 snapshot race #3: 255 parallel sleep/wake generations never mix engine info and stats");

  // 4. HY4 keeps the base sleep/status contract and stats() does not wait for the engine mutex.
  Hy4StatsOnlySnapshotBackend hy4_backend;
  hy4_backend.set_prefill_tokens(77);
  std::mutex hy4_done_mu;
  std::condition_variable hy4_done_cv;
  bool hy4_returned = false;
  uint64_t hy4_prefill = 0;
  bool hy4_timely = false;
  {
    std::unique_lock engine_hold(hy4_backend.mu_);
    std::thread hy4_stats_query([&] {
      const auto snapshot = hy4_backend.stats();
      {
        std::lock_guard lk(hy4_done_mu);
        hy4_prefill = snapshot.prefill_tokens;
        hy4_returned = true;
      }
      hy4_done_cv.notify_all();
    });
    {
      std::unique_lock hy4_done_lk(hy4_done_mu);
      hy4_timely = hy4_done_cv.wait_for(hy4_done_lk, std::chrono::milliseconds(2000), [&] { return hy4_returned; });
    }
    engine_hold.unlock();
    hy4_stats_query.join();
  }
  check(hy4_timely && hy4_returned && hy4_prefill == 77 && !hy4_backend.sleeping() && hy4_backend.status_json() == "{}",
        "hy4 snapshot race #4: stats is nonblocking and base sleeping/status_json remain unchanged");
}

void test_dmtp_policy_host() {
  using namespace vx::spec::dflash2;
  // Qwen4 H=2048 defaults to attn_mix + {20, 24, 28, 32, 36}
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(tc.attn_mix, "Qwen4 H=2048 defaults to attn_mix");
    check((tc.layers == std::array<int, 5>{20, 24, 28, 32, 36}), "Qwen4 default tap layers");
    check(tc.slot_for_layer(28) == 2 && tc.is_last_tap_layer(36), "TapConfig lookup helpers");
  }
  // Flash-Next H=2560 defaults to hc4_mean + {5, 15, 25, 35, 45}
  {
    TapConfigInputs in;
    in.hidden_size = 2560;
    in.target_body_layers = 48;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(!tc.attn_mix, "Flash-Next H=2560 defaults to hc4_mean");
    check((tc.layers == std::array<int, 5>{5, 15, 25, 35, 45}), "Flash-Next default tap layers");
  }
  // Out-of-range layer (e.g. nextn layer 40 on 40-layer Qwen4) throws
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,28,32,40";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "out-of-range tap layer rejected");
  }
  // Non-ascending tap layers rejected
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,24,32,36";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "duplicate tap layer rejected");
  }
  // Discrete bucket-aware DMTP cutoff selects longer chain on high confidence and stops at EOS
  {
    DmtpBucketCostParams p;
    p.r2_ms = 11.0f;
    p.r4_ms = 13.5f;
    p.r8_ms = 17.0f;
    p.r16_ms = 24.0f;
    p.draft_wait_ms = 0.8;
    const std::array<int32_t, 6> hi_toks = {10, 11, 12, 13, 14, 15};
    const std::array<float, 6> hi_probs = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.90f};
    const int n_hi = choose_dmtp_ext_len(p, 0.98f, hi_toks.data(), hi_probs.data(), 6, 999);
    check(n_hi == 6, "high-confidence chain fills R=8 bucket (6 ext tokens)");

    const std::array<float, 6> lo_probs = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int n_lo = choose_dmtp_ext_len(p, 0.60f, hi_toks.data(), lo_probs.data(), 6, 999);
    check(n_lo == 0, "low-confidence continuation stops at 0 ext tokens");

    const std::array<int32_t, 6> eos_toks = {10, 999, 12, 13, 14, 15};
    const int n_eos = choose_dmtp_ext_len(p, 0.98f, eos_toks.data(), hi_probs.data(), 6, 999);
    check(n_eos <= 2, "EOS stops continuation early");

    // R=3 bucket awareness: when r3_ms is cheaper than r4_ms, moderate T2 / low T3 picks n_ext=1 (R=3)
    DmtpBucketCostParams p3 = p;
    p3.r2_ms = 6.10f;
    p3.r3_ms = 6.30f;
    p3.r4_ms = 8.50f;
    p3.r8_ms = 11.50f;
    p3.draft_wait_ms = 0.5;
    const std::array<float, 6> r3_probs = {0.75f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f};
    const int n_r3 = choose_dmtp_ext_len(p3, 0.90f, hi_toks.data(), r3_probs.data(), 6, 999);
    check(n_r3 == 1, "R=3 bucket selects 1 ext token without overpaying for R=4");
  }
  // Online EWMA tracker converges, respects env locks, ignores R=1, winsorizes spikes while converging on slow GPUs
  {
    DmtpBucketEwma ewma;
    ewma.init(6.5f, 7.0f, 7.5f, 10.5f, 14.5f, /*lock2=*/true, false, false, false, false);
    ewma.observe(1, 2.0);   // R=1 single-row window -> ignored
    ewma.observe(8, 22.0);  // >1.75x cold CUDA-graph capture spike on n=0 -> winsorized, not poisoning prior
    check(ewma.r_ms[3] < 10.9f, "EWMA damps cold CUDA-graph capture spike on first observation");
    for (int i = 0; i < 12; ++i) {
      ewma.observe(2, 4.0);   // env-locked -> must remain 6.5
      ewma.observe(3, 6.2);   // converges toward 6.2, monotonic floor clamps to 6.5 in fill_params
      ewma.observe(4, 7.1);
      ewma.observe(8, 9.2);
      ewma.observe(12, 11.2);
      ewma.observe(16, 13.0);
    }
    ewma.observe(8, 90.0);  // >2.5x outlier spike -> winsorized gently
    DmtpBucketCostParams fp;
    ewma.fill_params(fp);
    check(std::fabs(fp.r2_ms - 6.5f) < 1e-4f, "EWMA respects env-locked R=2");
    check(fp.r3_ms >= fp.r2_ms && fp.r4_ms >= fp.r3_ms && fp.r8_ms >= fp.r4_ms &&
          fp.r12_ms >= fp.r8_ms && fp.r16_ms >= fp.r12_ms,
          "EWMA fill_params enforces monotonicity across R=2..16 (incl. R=12)");
    check(fp.r8_ms < 10.5f, "EWMA converged R=8 below prior and damped 90ms outlier");
    check(fp.r12_ms < 12.2f && fp.r12_ms > 9.5f, "EWMA converged R=12 toward live 11.2ms");
    check(fp.r16_ms < 13.6f, "EWMA converged R=16 toward live 13.0ms");

    // Slow GPU / offload convergence: 2-sample confirmation converges rapidly without flat-clamp inversion
    DmtpBucketEwma slow_ewma;
    slow_ewma.init(6.4f, 6.75f, 7.1f, 9.3f, 13.5f);
    for (int i = 0; i < 60; ++i) slow_ewma.observe(8, 22.0);
    check(slow_ewma.r_ms[3] > 20.0f, "EWMA converges upward on genuinely slower GPUs");

    // Offload-aware adaptive verify depth: rapid 2-round convergence, proportional unobserved scaling,
    // selects shallow R<=4 on prose and deep R=16 on high-confidence structured prompts!
    DmtpBucketEwma off_ewma;
    off_ewma.init(6.2f, 6.5f, 6.75f, 8.4f, 12.2f);
    off_ewma.configure_offload(0.42);  // RTX 3060 12 GB 4.2bpw offload coverage
    check(off_ewma.offload_mode, "configure_offload(0.42) enables offload_mode");
    off_ewma.observe(4, 38.0, 4);
    off_ewma.observe(4, 36.0, 4);
    DmtpBucketCostParams ofp;
    off_ewma.fill_params(ofp);
    check(ofp.offload_mode && ofp.r4_ms > 30.0f && ofp.r8_ms > ofp.r4_ms * 1.4f && ofp.r16_ms > ofp.r8_ms * 1.4f,
          "Offload EWMA proportionally rescales unobserved R=8/R=16 instead of flat-clamping to R=4");
    check(eval_bucket_cost_ms(ofp, 6) > eval_bucket_cost_ms(ofp, 4) + 5.0 &&
          eval_bucket_cost_ms(ofp, 8) > eval_bucket_cost_ms(ofp, 6) + 5.0,
          "Offload cost model interpolates smoothly across live rows instead of flat bucket steps");
    ofp.cutoff_mode = 2;
    ofp.dmtp_bucket_cost = true;
    ofp.gamma = 1.2f;
    ofp.draft_wait_ms = 2.5;
    const std::array<int32_t, 14> toks14 = {1,2,3,4,5,6,7,8,9,10,11,12,13,14};
    const std::array<float, 14> prose_p = {0.72f, 0.58f, 0.45f, 0.35f, 0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f};
    const std::array<float, 14> struct_p = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const int n_prose_off = choose_dmtp_ext_len(ofp, 0.80f, toks14.data(), prose_p.data(), 14, 999);
    const int n_struct_off = choose_dmtp_ext_len(ofp, 0.99f, toks14.data(), struct_p.data(), 14, 999);
    check(n_prose_off <= 3, "Offload adaptive policy picks shallow depth (<=R5) on low-confidence prose");
    check(n_struct_off >= 12, "Offload adaptive policy retains deep depth (R14..16) on high-confidence structured");

    // NaN probabilities must not poison cutoff or knapsack selection
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::array<int32_t, 3> nt = {10, 11, 12};
    const std::array<float, 3> np = {qnan, 0.9f, 0.9f};
    const int n_nan = choose_dmtp_ext_len(fp, qnan, nt.data(), np.data(), 3, 999);
    check(n_nan == 0, "NaN probabilities safely choose 0 extension tokens");
  }
  // Free-slot Top-2 tree branching fills unused slots in R=8 bucket without exceeding max_branches
  {
    const std::array<int32_t, 3> ext_t = {100, 101, 102};
    const std::array<float, 3> ext_p = {0.70f, 0.65f, 0.60f};
    const std::array<int32_t, 3> alt_t = {200, 101, 202};  // idx 1 duplicates ext_t[1] -> skipped
    const std::array<float, 3> alt_p = {0.25f, 0.30f, 0.20f};
    // used_rows = 2 + 3 = 5, bucket = 8 -> 3 free slots, 2 distinct valid alt branches
    const auto br = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                   alt_t.data(), alt_p.data(),
                                                   3, /*verify_bucket_rows=*/8, /*max_branches=*/4,
                                                   1.0f, 0.04f, 999);
    check(br.size() == 2 && br[0].chain_ext_idx == 0 && br[0].token == 200 &&
          br[1].chain_ext_idx == 2 && br[1].token == 202,
          "free-slot Top-2 branches select non-duplicate high-EV siblings");
    const auto br_cap1 = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                        alt_t.data(), alt_p.data(),
                                                        3, /*verify_bucket_rows=*/8, /*max_branches=*/1,
                                                        1.0f, 0.04f, 999);
    check(br_cap1.size() == 1 && br_cap1[0].chain_ext_idx == 0,
          "free-slot Top-2 branches respect max_branches cap and pick highest EV");
  }
  // Joint N=2 shared-bucket knapsack allocates rows to higher-confidence request without spilling R=8
  {
    DmtpBucketEwma bewma;
    bewma.init(6.1f, 6.4f, 6.8f, 9.5f, 16.0f);
    const std::array<int32_t, 4> t0 = {10, 11, 12, 13};
    const std::array<float, 4> p0 = {0.95f, 0.94f, 0.93f, 0.92f};  // high confidence
    const std::array<int32_t, 4> t1 = {20, 21, 22, 23};
    const std::array<float, 4> p1 = {0.20f, 0.15f, 0.10f, 0.10f};  // low confidence
    std::vector<DmtpBatchItemPolicy> items(2);
    items[0] = {0.96f, t0.data(), p0.data(), 4, 999, 1.0f};
    items[1] = {0.80f, t1.data(), p1.data(), 4, 999, 1.0f};
    const auto lens = choose_dmtp_batch_ext_lens(items, bewma, /*max_total_rows=*/8, 0.8, false, 2, 0.05f);
    check(lens.size() == 2 && lens[0] >= 3 && lens[0] > lens[1] && (4 + lens[0] + lens[1]) <= 8,
          "joint N=2 knapsack shifts shared R=8 budget toward high-confidence request");
  }
}

void test_parse_util_and_env_registry() {
  using namespace vx::cli;
  check(trim_ascii("  \t hello \r\n ") == "hello", "trim_ascii strips surrounding whitespace");
  check(trim_ascii("   ").empty(), "trim_ascii handles whitespace-only string");

  check(norm_bool01("1") == std::optional<std::string>("1"), "norm_bool01 1");
  check(norm_bool01("True") == std::optional<std::string>("1"), "norm_bool01 True");
  check(norm_bool01("ON") == std::optional<std::string>("1"), "norm_bool01 ON");
  check(norm_bool01("0") == std::optional<std::string>("0"), "norm_bool01 0");
  check(norm_bool01("false") == std::optional<std::string>("0"), "norm_bool01 false");
  check(norm_bool01("Off") == std::optional<std::string>("0"), "norm_bool01 Off");
  check(!norm_bool01("yes").has_value() && !norm_bool01("").has_value(), "norm_bool01 rejects invalid tokens");

  check(parse_strict_int(" -42 ", "--x") == -42, "parse_strict_int valid");
  check(parse_strict_i64(" 9000000000 ", "--x") == 9000000000LL, "parse_strict_i64 valid");
  check(parse_strict_u64(" 18446744073709551615 ", "--x") == std::numeric_limits<uint64_t>::max(), "parse_strict_u64 max");
  check(std::fabs(parse_strict_double(" 3.5 ", "--x") - 3.5) < 1e-9, "parse_strict_double valid");

  auto expect_throw = [](auto fn, const char* msg) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const vx::Error&) {
      threw = true;
    }
    check(threw, msg);
  };
  expect_throw([] { return parse_strict_int("", "--x"); }, "parse_strict_int empty");
  expect_throw([] { return parse_strict_int("12abc", "--x"); }, "parse_strict_int trailing chars");
  expect_throw([] { return parse_strict_int("99999999999999999999", "--x"); }, "parse_strict_int overflow");
  expect_throw([] { return parse_strict_i64("7.5", "--x"); }, "parse_strict_i64 float trailing");
  expect_throw([] { return parse_strict_u64("-1", "--x"); }, "parse_strict_u64 negative");
  expect_throw([] { return parse_strict_u64("12x", "--x"); }, "parse_strict_u64 trailing");
  expect_throw([] { return parse_strict_double("nan", "--x"); }, "parse_strict_double NaN");
  expect_throw([] { return parse_strict_double("inf", "--x"); }, "parse_strict_double Inf");
  expect_throw([] { return parse_strict_double("1.2ms", "--x"); }, "parse_strict_double trailing");

  // Validate central public VX_* environment variable registry invariants
  std::set<std::string_view> seen;
  bool api_key_secret = false;
  for (const auto& ev : vx::kPublicEnvVars) {
    check(ev.name.rfind("VX_", 0) == 0, "env registry names must start with VX_");
    check(seen.insert(ev.name).second, "env registry names must be unique");
    check(!ev.category.empty() && !ev.summary.empty(), "env registry entries must have category and summary");
    if (ev.name == "VX_API_KEY") api_key_secret = ev.secret;
  }
  check(seen.size() == vx::kPublicEnvVars.size() && seen.size() >= 45, "env registry populated");
  check(api_key_secret, "VX_API_KEY must be marked secret for redaction");

  // Validate VoltaXceed v0.4.5 Mistral 5 Multi-Stage PP VX_M5_PP_* public env var entries & parsers
  {
    using namespace vx::mistral5;
    int pp_checked = 0;
    for (const auto& ev : vx::kPublicEnvVars) {
      const std::string def_s(ev.default_val);
      if (ev.name == "VX_M5_PP_PEER") {
        std::string host;
        uint16_t port = 0;
        check(def_s.empty() && !parse_m5_pp_peer_spec(def_s, &host, &port),
              "VX_M5_PP_PEER default is empty (disabled)");
        check(parse_m5_pp_peer_spec("10.254.42.2:19810", &host, &port) &&
                  host == "10.254.42.2" && port == 19810u,
              "VX_M5_PP_PEER host:port parses cleanly");
        ++pp_checked;
      } else if (ev.name == "VX_M5_PP" || ev.name == "VX_M5_PP_FP32") {
        const M5TriState ts = parse_m5_tristate_env(ev.name, def_s.c_str());
        check(ts == M5TriState::Off, "VX_M5_PP / VX_M5_PP_FP32 default parses as Off");
        ++pp_checked;
      } else if (ev.name == "VX_M5_PP_MB") {
        const auto v = parse_m5_auto_positive_int_env(ev.name, def_s.c_str());
        check(v.has_value() && *v == 512, "VX_M5_PP_MB default parses as 512");
        ++pp_checked;
      } else if (ev.name == "VX_M5_PP_STAGES" || ev.name == "VX_M5_PP_REMOTE_STAGES") {
        std::vector<std::vector<int>> stg;
        check(def_s.empty() && !parse_m5_pp_stages_spec(def_s, stg),
              "VX_M5_PP_*STAGES default is empty (auto)");
        check(parse_m5_pp_stages_spec("0,5|1,2,3,4", stg) && stg.size() == 2,
              "VX_M5_PP_*STAGES sample parses cleanly");
        ++pp_checked;
      } else if (ev.name == "VX_M5_PP_CUTS") {
        std::vector<int> cuts;
        check(def_s.empty() && !parse_m5_pp_cuts_spec(def_s, cuts),
              "VX_M5_PP_CUTS default is empty (DP)");
        check(parse_m5_pp_cuts_spec("8,24,32", cuts) && cuts.size() == 3,
              "VX_M5_PP_CUTS sample parses cleanly");
        ++pp_checked;
      }
    }
    check(pp_checked == 7, "all 7 v0.4.5 public VX_M5_PP_* env vars registered and parsed");
  }
}

void test_grammar_fast_helpers_exact_parity() {
  // Build a compact vocabulary covering ASCII, multi-byte UTF-8 (Korean), empty token, specials, and EOS.
  std::vector<std::string> vocab = {
      "<|im_end|>",       // 0: EOS (special)
      "<|trigger|>",      // 1: trigger (special)
      "",                 // 2: empty bytes
      "{",                // 3
      "}",                // 4
      "\"name\"",         // 5
      ":",                // 6
      "\"",               // 7
      "a",                // 8
      "b",                // 9
      ",",                // 10
      "\"n\"",            // 11
      "1",                // 12
      "23",               // 13
      " ",                // 14
      "\xED",             // 15: UTF-8 lead byte of '한' (ED 95 9C)
      "\x95",             // 16: UTF-8 mid continuation byte
      "\x9C",             // 17: UTF-8 final continuation byte
      "\xED\x95\x9C",     // 18: complete '한'
      "\xEA\xB0",         // 19: partial '가' (EA B0 80)
      "\x80",             // 20: final byte of '가'
      "<|lit|>",          // 21: special token referenced literally
      "x",                // 22
  };
  const int32_t V = static_cast<int32_t>(vocab.size());
  auto trie = vx::serve::build_vocab_trie(vocab, {0, 1, 21});

  auto verify_state_exact = [&](const vx::spec::Grammar& g, uint64_t st, const char* label) {
    // 1. Cold is_allowed() BEFORE allowed() populates the full mask cache
    std::vector<uint8_t> cold(static_cast<size_t>(V), 0);
    for (int32_t t = 0; t < V; ++t) cold[static_cast<size_t>(t)] = g.is_allowed(st, t) ? 1u : 0u;
    check(!g.is_allowed(st, -1) && !g.is_allowed(st, V), "is_allowed rejects out-of-range tokens");

    // 2. Compare against full allowed() bit-for-bit
    std::vector<uint8_t> ref;
    g.allowed(st, ref);
    check(static_cast<int32_t>(ref.size()) == V, label);
    int32_t ref_unique = -1, ref_cnt = 0;
    for (int32_t t = 0; t < V; ++t) {
      check(cold[static_cast<size_t>(t)] == ref[static_cast<size_t>(t)], label);
      if (ref[static_cast<size_t>(t)]) {
        ref_unique = t;
        ++ref_cnt;
      }
    }

    // 3. Warm is_allowed() after mask cache population
    for (int32_t t = 0; t < V; ++t) {
      check((g.is_allowed(st, t) ? 1u : 0u) == ref[static_cast<size_t>(t)], label);
    }

    // 4. Packed u32 bitmask copy parity (including tail-bit masking when V is not a multiple of 32)
    std::vector<uint32_t> u32(static_cast<size_t>((V + 31) / 32), 0xAAAAAAAAu);
    check(g.copy_allowed_u32(st, u32.data(), V), label);
    for (int32_t t = 0; t < V; ++t) {
      const uint8_t bit = static_cast<uint8_t>((u32[static_cast<size_t>(t >> 5)] >> (t & 31)) & 1u);
      check(bit == ref[static_cast<size_t>(t)], label);
    }
    if ((V & 31) != 0) {
      const uint32_t tail_mask = ~((1u << (V & 31)) - 1u);
      check((u32.back() & tail_mask) == 0u, "copy_allowed_u32 clears padding tail bits");
    }

    // 5. Unique-token fast check parity
    const int32_t got_unique = g.unique_allowed_token(st);
    check(got_unique == (ref_cnt == 1 ? ref_unique : -1), label);
  };

  // A. Strict JSON schema grammar walking ASCII + split UTF-8 Hangul + forced tokens + EOS
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    // Sequence: { "name" : " [ED] [95] [9C] a " , "n" : 1 23 }
    const std::vector<int32_t> seq = {3, 5, 6, 7, 15, 16, 17, 8, 7, 10, 11, 6, 12, 13, 4};
    for (int32_t tid : seq) {
      verify_state_exact(*g, st, "json schema state parity");
      check(g->is_allowed(st, tid), "sequence token allowed");
      st = g->advance(st, tid);
    }
    verify_state_exact(*g, st, "json schema terminal state parity");
    check(g->is_allowed(st, 0), "EOS allowed at JSON end");
    check(g->unique_allowed_token(st) == 0, "unique EOS at JSON end");
  }

  // B. Lazy grammar (kWaiting before trigger, then strict literal special + forced token)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= \"<|lit|>\" \"x\"";
    gs.root = "root";
    gs.trigger = 1;
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "lazy waiting state parity");
    st = g->advance(st, 1);
    verify_state_exact(*g, st, "lazy post-trigger literal special parity");
    check(g->unique_allowed_token(st) == 21, "unique special literal token");
    st = g->advance(st, 21);
    verify_state_exact(*g, st, "lazy post-special parity");
    check(g->unique_allowed_token(st) == 22, "unique 'x' token");
    st = g->advance(st, 22);
    verify_state_exact(*g, st, "lazy terminal state parity");
  }

  // C. Token-element grammar (<[id]> and !<[id]>)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= <[8]> !<[9]>";
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "token-elem <[8]> parity");
    check(g->unique_allowed_token(st) == 8, "unique <[8]> token");
    st = g->advance(st, 8);
    verify_state_exact(*g, st, "token-elem !<[9]> parity");
    check(!g->is_allowed(st, 9) && !g->is_allowed(st, 2) && g->is_allowed(st, 8), "!<[9]> excludes 9 and empty");
  }
}

void test_mode_presets_and_selection_opts() {
  using namespace vx::serve;
  using namespace vx::kern;

  // 1. --mode default: strictly lossless greedy relax=0.0 by default
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && !s.fast_preset && !s.lossless_preset, "default mode preset");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "default mode keeps greedy speculative verification strictly lossless (relax=0)");
  }

  // 2. --mode fast: bundles pf_hi, pf_far, relax=0.30/0.10, individually overridable
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && s.fast_preset && s.has_opt_in("pf_hi") &&
              s.has_opt_in("pf_far") && s.has_opt_in("relax"),
          "fast mode injects pf_hi, pf_far, relax opt-ins");
    float rr = 0.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(std::fabs(rr - 0.30f) < 1e-5f && std::fabs(rp - 0.10f) < 1e-5f,
          "fast mode enables default greedy relax (0.30 / 0.10)");
  }
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}, {"no-relax", "1"}, {"pf-far-topk", "0"}};
    const Selection s = build_serve_selection(opts);
    check(s.fast_preset && s.has_disable("relax") && s.has_disable("pf_far") && s.pf_far_topk == 0,
          "fast mode respects individual --no-relax and --pf-far-topk 0 overrides");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "fast mode with --no-relax disables relax cleanly");
  }

  // 3. --mode lossless: Mode::Exact + lossless_preset=true (admits kcheck_compat lossless formats & dense2 on Ampere!)
  {
    const std::map<std::string, std::string> opts = {{"mode", "lossless"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Exact && s.lossless_preset && !s.fast_preset && !s.has_disable("*/dense2", false),
          "lossless mode sets Exact + lossless_preset and preserves lossless dense2");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f, "lossless mode keeps relax=0");
  }

  // 4. --route-tau validation (allowed in default/fast, rejected in exact/lossless/reproducible)
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}, {"route-tau", "0.04"}};
    const Selection s = build_serve_selection(opts);
    check(std::fabs(s.route_tau - 0.04f) < 1e-5f && s.has_opt_in("route-tau"),
          "--route-tau auto-opts-in route-tau in default mode");
  }
  {
    bool threw = false;
    try {
      (void)build_serve_selection({{"mode", "lossless"}, {"route-tau", "0.04"}});
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "--route-tau rejected in lossless mode");
  }
}

void test_v042_jump_forward_and_anthropic_api() {
  // 1) Grammar Jump-Forward (forced_tokens) over multi-token JSON Schema literal keys where unique_allowed_token() == -1
  {
    const std::vector<std::string> vocab = {
        "<|im_end|>",    // 0: special EOS
        "{",             // 1
        "\"",            // 2
        "g",             // 3: prefix of gpuIndex (forces unique_allowed_token == -1!)
        "gpu",           // 4: longest-match part 1
        "Index",         // 5: longest-match part 2
        "\":",           // 6
        " ",             // 7
        "0",             // 8
        "1",             // 9
        "}",             // 10
        ",",             // 11
    };
    auto trie = vx::serve::build_vocab_trie(vocab, {0});
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"gpuIndex":{"type":"integer"}},"required":["gpuIndex"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);

    uint64_t st = g->start();
    // Advance '{' and '"' -> now grammar forces literal bytes `gpuIndex"`!
    st = g->advance(st, 1);  // '{'
    st = g->advance(st, 2);  // '"'
    // Because both "g" (3) and "gpu" (4) are valid prefixes, unique_allowed_token() returns -1,
    // yet forced_tokens() jumps the entire mandatory key + colon (`gpu` + `Index` + `":`) in O(1)!
    check(g->unique_allowed_token(st) == -1, "BPE prefix split causes unique_allowed_token == -1");
    const auto jf = g->forced_tokens(st, 8);
    check(jf.size() == 3 && jf[0] == 4 && jf[1] == 5 && jf[2] == 6,
          "forced_tokens jumps entire mandatory JSON key + colon ('gpu' + 'Index' + '\":')");
    for (int32_t ft : jf) {
      check(g->is_allowed(st, ft), "every jump-forward token is strictly allowed");
      st = g->advance(st, ft);
    }
    // After `":`, integer digits `[0-9]` / optional whitespace branch -> forced_tokens returns empty cleanly
    check(g->forced_tokens(st, 8).empty(), "forced_tokens returns empty at branching integer value state");
  }

  // 2) Anthropic /v1/messages (non-stream, SSE streaming with thinking+text+tool_use, count_tokens, error envelope, HTTP CORS)
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();
  httplib::Client cli("127.0.0.1", svr.port());

  // 2a. CORS allows anthropic-version & anthropic-beta
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/messages", h);
    check(r && r->status == 204, "OPTIONS /v1/messages CORS 204");
    const std::string ah = r->get_header_value("Access-Control-Allow-Headers");
    check(ah.find("anthropic-version") != std::string::npos && ah.find("anthropic-beta") != std::string::npos,
          "CORS exposes anthropic-version & anthropic-beta");
  }

  // 2b. Missing max_tokens returns Anthropic error envelope
  {
    const std::string bad = json{{"model", "qwen4-35b-a3b"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}}.dump();
    auto r = cli.Post("/v1/messages", bad, "application/json");
    check(r && r->status == 400, "POST /v1/messages missing max_tokens -> 400");
    const json ej = json::parse(r->body);
    check(ej["type"] == "error" && ej["error"]["type"] == "invalid_request_error",
          "Anthropic error envelope format");
  }

  // 2c. POST /v1/messages/count_tokens
  {
    const std::string ct_body = json{
        {"model", "qwen4-35b-a3b"},
        {"system", json::array({json{{"type", "text"}, {"text", "You are helpful."}, {"cache_control", {{"type", "ephemeral"}}}}})},
        {"messages", json::array({json{{"role", "user"}, {"content", "hello world"}}})},
    }.dump();
    auto r = cli.Post("/v1/messages/count_tokens", ct_body, "application/json");
    check(r && r->status == 200, "POST /v1/messages/count_tokens -> 200");
    const json cj = json::parse(r->body);
    check(cj.contains("input_tokens") && cj["input_tokens"].get<int64_t>() > 0,
          "count_tokens returns positive input_tokens");
  }

  // 2d. Non-streaming /v1/messages with thinking + text + tool_use + multi-turn tool_result
  const json anth_tools = json::array({
      json{{"name", "write_file"},
           {"description", "Write file"},
           {"input_schema",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}, {"line_count", {{"type", "integer"}}}}},
             {"required", {"path"}}}}},
  });
  const std::string scripted =
      "<think>plan</think>Done!\n<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=line_count>\n3\n</parameter>\n</function>\n</tool_call>";
  auto script_toks = tok.encode(scripted, true);
  script_toks.push_back(tok.data().eos);
  backend.set_script(script_toks);

  const json msg_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 256},
      {"system", json::array({json{{"type", "text"}, {"text", "Be concise."}, {"cache_control", {{"type", "ephemeral"}}}}})},
      {"messages",
       json::array({
           json{{"role", "user"}, {"content", "init"}},
           json{{"role", "assistant"},
                {"content",
                 json::array({json{{"type", "thinking"}, {"thinking", "ok"}},
                              json{{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "write_file"}, {"input", {{"path", "x.py"}}}}})}},
           json{{"role", "user"},
                {"content",
                 json::array({json{{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"content", "ok"}},
                              json{{"type", "text"}, {"text", "next"}}})}},
       })},
      {"tools", anth_tools},
      {"tool_choice", {{"type", "auto"}}},
      {"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}},
      {"temperature", 0},
      {"stream", false},
  };
  {
    auto r = cli.Post("/v1/messages", msg_req.dump(), "application/json");
    check(r && r->status == 200, "POST /v1/messages non-stream -> 200");
    const json aj = json::parse(r->body);
    check(aj["type"] == "message" && aj["role"] == "assistant" && aj["stop_reason"] == "tool_use",
          "Anthropic non-stream type/role/stop_reason");
    check(aj["content"].size() == 3 &&
              aj["content"][0]["type"] == "thinking" && aj["content"][0]["thinking"] == "plan" &&
              aj["content"][1]["type"] == "text" && aj["content"][1]["text"] == "Done!" &&
              aj["content"][2]["type"] == "tool_use" && aj["content"][2]["name"] == "write_file" &&
              aj["content"][2]["input"]["path"] == "a.py" && aj["content"][2]["input"]["line_count"] == 3,
          "Anthropic non-stream thinking + text + tool_use blocks exact");
    check(aj["usage"]["input_tokens"].get<int64_t>() > 0 && aj["usage"]["output_tokens"].get<int64_t>() > 0,
          "Anthropic usage populated");
  }

  // 2e. Streaming SSE /v1/messages emits canonical Anthropic SSE lifecycle
  {
    backend.set_script(script_toks);
    json sreq = msg_req;
    sreq["stream"] = true;
    auto ar = vx::serve::anthropic_messages(api, sreq.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "Anthropic streaming returns queue");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    check(full_sse.find("event: message_start\n") != std::string::npos, "SSE has message_start");
    check(full_sse.find("\"type\":\"thinking_delta\"") != std::string::npos, "SSE has thinking_delta");
    check(full_sse.find("\"type\":\"text_delta\"") != std::string::npos, "SSE has text_delta");
    check(full_sse.find("\"type\":\"tool_use\"") != std::string::npos, "SSE has tool_use block");
    check(full_sse.find("\"type\":\"input_json_delta\"") != std::string::npos, "SSE has input_json_delta");
    check(full_sse.find("event: content_block_stop\n") != std::string::npos, "SSE has content_block_stop");
    check(full_sse.find("event: message_delta\n") != std::string::npos && full_sse.find("\"stop_reason\":\"tool_use\"") != std::string::npos,
          "SSE has message_delta with stop_reason=tool_use");
    check(full_sse.find("event: message_stop\n") != std::string::npos, "SSE has message_stop");
  }

  // 2f. OpenAI API top_nsigma & xtc validation (valid 200 vs invalid 400)
  {
    auto ok_toks = tok.encode("hi", true);
    ok_toks.push_back(tok.data().eos);
    backend.set_script(ok_toks);
    const std::string ok_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"top_nsigma", 1.2},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.1},
        {"stream", false},
    }.dump();
    auto r_ok = api.chat(ok_req);
    check(r_ok.reply.status == 200, "OpenAI chat accepts valid top_nsigma + xtc");
    const std::string bad_xtc = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.9},
        {"stream", false},
    }.dump();
    auto r_bad = api.chat(bad_xtc);
    check(r_bad.reply.status == 400, "OpenAI chat rejects xtc_threshold > 0.5");
  }

  sched.stop();
  svr.stop();
}

void test_v050_m3_hicache_radix_l2_l3() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_v050_m3_hicache";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage usage{};
    std::vector<int32_t> tokens;
    bool on_tokens(const int32_t* t, size_t n) override {
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int max_tok = 4) {
    auto sink = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = max_tok;
    gr.sampler.temperature = 0.f;
    gr.seed = 42;
    gr.reuse = true;
    gr.sink = sink;
    sched.submit(std::move(gr));
    sink->wait();
    return sink;
  };

  // Build two distinct 128-token prompts (2 KV pages each at page_tokens=64).
  std::vector<int32_t> pA(128), pB(128), pC(128);
  for (int i = 0; i < 128; ++i) {
    pA[static_cast<size_t>(i)] = 10 + (i % 50);
    pB[static_cast<size_t>(i)] = 100 + (i % 50);
    pC[static_cast<size_t>(i)] = 200 + (i % 50);
  }

  // Phase 1: Tight VRAM KV pool (5 pages total, page_tokens=64) with L2 RAM + L3 NVMe enabled.
  // Running pA (2 pages), pB (2 pages), pC (2 pages) MUST trigger L1->L2 demotion to free VRAM pages,
  // then re-running pA MUST hit L2 Host RAM with 100% prefix reuse (0 prefill tokens) and exact same output!
  std::vector<int32_t> expected_out_A;
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 5;  // Only 5 VRAM pages total -> forces L1->L2 demotion!
    mc.salt = 0x12345678ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;  // Disable slot parking so every hit goes through Radix HiCache!
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.max_radix_nodes = 16;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA1 = run_one(sched, pA, 4);
    check(rA1->done && rA1->fin == vx::serve::Finish::Length, "M3 phase1 pA1 finishes cleanly");
    check(rA1->usage.reused == 0, "M3 phase1 pA1 starts cold");
    expected_out_A = rA1->tokens;

    auto rB1 = run_one(sched, pB, 4);
    check(rB1->done && rB1->fin == vx::serve::Finish::Length, "M3 phase1 pB1 finishes cleanly");

    auto rC1 = run_one(sched, pC, 4);
    check(rC1->done && rC1->fin == vx::serve::Finish::Length, "M3 phase1 pC1 finishes cleanly under tight VRAM");

    const auto st_after_c = sched.stats();
    check(st_after_c.radix_demotions > 0, "M3 tight VRAM triggered L1->L2 Radix demotion");
    check(st_after_c.radix_disk_writes >= 3, "M3 write-through persisted checkpoints to L3 NVMe dir");

    // Re-run pA: must hit L2 Host RAM with 100% reused prefix and bit-exact output!
    auto rA2 = run_one(sched, pA, 4);
    check(rA2->done && rA2->fin == vx::serve::Finish::Length, "M3 phase1 pA2 finishes cleanly");
    check(rA2->usage.reused == 128, "M3 phase1 pA2 reused 100% of prompt from L2 RAM");
    check(rA2->tokens == expected_out_A, "M3 phase1 pA2 output matches cold run bit-exact");
    check(sched.stats().radix_l2_hits >= 1, "M3 recorded radix_l2_hits >= 1");

    sched.stop();
  }

  // Phase 2: Cold Server Restart Recovery! Fresh Backend + Scheduler pointing to the SAME cache_dir.
  // pA MUST hit L3 NVMe disk cache on the very first request with 0 prefill tokens and exact same output!
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x12345678ULL;  // Same compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_cold = run_one(sched, pA, 4);
    check(rA_cold->done && rA_cold->fin == vx::serve::Finish::Length, "M3 phase2 cold-restart pA finishes cleanly");
    check(rA_cold->usage.reused == 128, "M3 phase2 cold-restart pA reused 100% of prompt from L3 NVMe");
    check(rA_cold->tokens == expected_out_A, "M3 phase2 cold-restart pA output bit-exact with Phase 1");
    check(sched.stats().radix_l3_hits >= 1, "M3 phase2 recorded radix_l3_hits >= 1");
    check(sched.stats().prefill_tokens == 0, "M3 phase2 ran ZERO prompt prefill tokens on exact L3 hit");

    sched.stop();
  }

  // Phase 3: Compatibility Guard! Different model salt -> stale disk files must be safely ignored.
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x99999999ULL;  // Different compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_diff = run_one(sched, pA, 4);
    check(rA_diff->done && rA_diff->fin == vx::serve::Finish::Length, "M3 phase3 mismatched compat_hash runs cleanly");
    check(rA_diff->usage.reused == 0 && sched.stats().radix_l3_hits == 0,
          "M3 phase3 mismatched compat_hash safely ignored stale L3 files");

    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_v050_m4_async_cpu_overlap() {
  struct SlowOverlapSink final : public vx::serve::Sink {
    bool allow_async = true;
    int cpu_ms_per_batch = 15;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool saw_tokens_after_done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    std::vector<int32_t> tokens;
    bool supports_async_delivery() const override { return allow_async; }
    bool on_tokens(const int32_t* t, size_t n) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(cpu_ms_per_batch));
      std::lock_guard lk(mu);
      if (done) saw_tokens_after_done = true;
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_mode = [](bool overlap_on, std::vector<int32_t>& out_toks, uint64_t& async_batches) -> double {
    vx::serve::MockConfig mc;
    mc.n_vocab = 256;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 256;
    mc.max_rows = 4;
    mc.window_ms = 15.0;  // 15 ms simulated GPU decode window
    mc.salt = 0x55AA55AAULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.async_overlap = overlap_on;
    sc.reproducible = false;
    vx::serve::Scheduler sched(*backend, sc);

    auto sink = std::make_shared<SlowOverlapSink>();
    sink->allow_async = true;
    sink->cpu_ms_per_batch = 15;

    vx::serve::GenRequest gr;
    gr.prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    gr.max_tokens = 10;
    gr.sampler.temperature = 0.f;
    gr.seed = 77;
    gr.reuse = false;
    gr.sink = sink;

    const auto t0 = std::chrono::steady_clock::now();
    sched.submit(std::move(gr));
    sink->wait();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(sink->done && sink->fin == vx::serve::Finish::Length, "M4 request finishes cleanly");
    check(!sink->saw_tokens_after_done, "M4 strict FIFO guarantees on_tokens strictly precedes on_done");
    out_toks = sink->tokens;
    async_batches = sched.stats().async_deliver_batches;
    sched.stop();
    return ms;
  };

  std::vector<int32_t> toks_sync, toks_async;
  uint64_t b_sync = 0, b_async = 0;
  const double ms_sync = run_mode(false, toks_sync, b_sync);
  const double ms_async = run_mode(true, toks_async, b_async);

  check(toks_sync == toks_async && toks_sync.size() == 10, "M4 async overlap produces bit-exact identical tokens");
  check(b_sync == 0 && b_async == 10, "M4 async_deliver_batches tracks overlapped batches accurately");
  check(ms_async < ms_sync * 0.78, "M4 async CPU-GPU overlap measurably accelerates end-to-end latency");
}

void test_v050_m6_lora_and_model_hotswap() {
  // Custom mock backend with hot-scalable LoRA adapter table
  struct LoraMockBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float adapter_scale = 1.0f;
    explicit LoraMockBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 12}};
    }
    std::string lora_json() const override {
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":12}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mcA;
  mcA.n_vocab = tok.n_vocab();
  mcA.eos = {tok.data().eos};
  mcA.max_slots = 4;
  mcA.max_context = 512;
  mcA.max_rows = 4;
  mcA.salt = 101;
  auto bA = std::make_unique<LoraMockBackend>(mcA);
  vx::serve::SchedConfig sc;
  auto sA = std::make_unique<vx::serve::Scheduler>(*bA, sc);
  vx::serve::ApiConfig acA;
  acA.model_id = "model-alpha-v1";
  auto apiA = std::make_unique<vx::serve::Api>(*sA, tok, &tmpl, trie, acA);

  // Model B holder allocated on live swap
  std::unique_ptr<LoraMockBackend> bB;
  std::unique_ptr<vx::serve::Scheduler> sB;
  std::unique_ptr<vx::serve::Api> apiB;

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(*apiA, hc);
  svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
    const json j = json::parse(body);
    const std::string next_id = j.value("model", "");
    if (next_id.empty()) return vx::serve::HttpReply{400, "application/json", R"({"error":"missing model"})"};
    publish(nullptr);
    sA->stop();
    vx::serve::MockConfig mcB = mcA;
    mcB.salt = 202;
    bB = std::make_unique<LoraMockBackend>(mcB);
    sB = std::make_unique<vx::serve::Scheduler>(*bB, sc);
    vx::serve::ApiConfig acB = acA;
    acB.model_id = next_id;
    apiB = std::make_unique<vx::serve::Api>(*sB, tok, &tmpl, trie, acB);
    publish(apiB.get());
    return vx::serve::HttpReply{200, "application/json", json{{"status", "swapped"}, {"model", next_id}}.dump()};
  });
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());

  // 1) Verify Model A active + GET /v1/lora + POST /v1/lora live hot-scale
  auto r_m1 = cli.Get("/v1/models");
  check(r_m1 && r_m1->status == 200 && json::parse(r_m1->body)["data"][0]["id"] == "model-alpha-v1",
        "M6 initial model is model-alpha-v1");

  auto r_l1 = cli.Get("/v1/lora");
  check(r_l1 && r_l1->status == 200 && json::parse(r_l1->body)["adapters"][0]["name"] == "coder_v1",
        "M6 GET /v1/lora returns loaded adapters");

  auto r_l2 = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_l2 && r_l2->status == 200 && std::fabs(bA->adapter_scale - 0.25f) < 1e-5f,
        "M6 POST /v1/lora dynamically scales adapter at runtime");

  // 2) Live Model Hot-Swap on the SAME open HTTP port -> model-beta-v2!
  auto r_sw = cli.Post("/v1/models/swap", R"({"model":"model-beta-v2"})", "application/json");
  check(r_sw && r_sw->status == 200 && json::parse(r_sw->body)["status"] == "swapped",
        "M6 POST /v1/models/swap succeeds with 200 OK");

  auto r_m2 = cli.Get("/v1/models");
  check(r_m2 && r_m2->status == 200 && json::parse(r_m2->body)["data"][0]["id"] == "model-beta-v2",
        "M6 GET /v1/models reflects swapped model-beta-v2 on same port");

  auto r_chat = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0})",
                         "application/json");
  check(r_chat && r_chat->status == 200 && json::parse(r_chat->body)["model"] == "model-beta-v2",
        "M6 POST /v1/chat/completions serves cleanly from hot-swapped model-beta-v2");

  // P1 #4 regression: explicit dry_multiplier=0 and repetition_penalty=1.1 in JSON override server ApiConfig defaults cleanly.
  auto r_samp = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"repetition_penalty":1.1,"dry_multiplier":0.0})",
                         "application/json");
  check(r_samp && r_samp->status == 200,
        "POST /v1/chat/completions accepts explicit repetition_penalty and dry_multiplier=0.0");

  if (sB) sB->stop();
  svr.stop();
}

void test_pr48_p0_01_prefix_disk_cache_ownership() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vx_test_pr48_p0_01_pfx_own";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  // Filename grammar checks
  uint64_t parsed_hex = 0;
  check(vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcdef.vxp", &parsed_hex) &&
            parsed_hex == 0x0123456789abcdefULL,
        "P0-01: valid owned filename parses exact 64-bit hex hash");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("other.vxp"),
        "P0-01: rejects unrelated .vxp filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789ABCDEF.vxp"),
        "P0-01: rejects uppercase hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcde.vxp"),
        "P0-01: rejects short hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename(".tmp_0123456789abcdef.vxp"),
        "P0-01: rejects temp filename");

  // Unrelated 2 MiB user file with .vxp extension
  const fs::path other_vxp = dir / "other.vxp";
  {
    std::ofstream out(other_vxp, std::ios::binary | std::ios::trunc);
    std::vector<char> payload(2u * 1024u * 1024u, 'U');
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    check(out.good(), "P0-01: created unrelated 2 MiB other.vxp");
  }

  // Collision file with exact vx_pfx_<hash>.vxp name for tokens_colliding, but invalid/non-cache header
  const std::vector<int32_t> tokens_colliding = {11, 22, 33, 44, 55, 66, 77, 88};
  const uint64_t th_coll = vx::serve::PrefixDiskCache::hash_tokens(tokens_colliding, vx::serve::PrefillPath::Existing);
  const std::string fake_content = "NOT_A_VOLTAXCEED_CACHE_FILE_DO_NOT_DELETE_OR_OVERWRITE";
  const fs::path fake_owned_name = dir / std::format("vx_pfx_{:016x}.vxp", th_coll);
  {
    std::ofstream out(fake_owned_name, std::ios::binary | std::ios::trunc);
    out.write(fake_content.data(), static_cast<std::streamsize>(fake_content.size()));
    check(out.good(), "P0-01: created unowned fake vx_pfx_<hex>.vxp");
  }

  // Tight cap (1024 bytes): would immediately delete other.vxp (2 MiB) & fake_owned_name if unguarded!
  vx::serve::PrefixDiskCache cache(dir.string(), 1024);
  check(!cache.verify_owned_cache_file(other_vxp), "P0-01: other.vxp fails ownership verification");
  check(!cache.verify_owned_cache_file(fake_owned_name), "P0-01: fake vx_pfx_<hex>.vxp fails ownership verification");

  // 1) save() colliding with an unowned file at the target path MUST refuse to overwrite/delete it
  const std::vector<uint8_t> small_blob(128, 0xAB);
  const std::string coll_res = cache.save(0xCAFEBABEULL, tokens_colliding, vx::serve::PrefillPath::Existing, {}, false, small_blob);
  check(coll_res.empty(), "P0-01: save() refuses to overwrite unowned file at target path");
  check(fs::exists(fake_owned_name, ec), "P0-01: unowned fake vx_pfx_<hex>.vxp still exists after colliding save()");
  {
    std::ifstream in(fake_owned_name, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(got == fake_content, "P0-01: unowned fake vx_pfx_<hex>.vxp content untouched");
  }

  // 2) Saving real cache entries triggers prune_lru(), which evicts ONLY old owned cache files, NEVER other.vxp or fake_owned_name
  const std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int32_t> t2 = {9, 10, 11, 12, 13, 14, 15, 16};
  const std::vector<uint8_t> blob600(600, 0x33);
  const std::string p1 = cache.save(0xCAFEBABEULL, t1, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p1.empty() && fs::exists(p1, ec), "P0-01: first owned cache file saved");
  check(cache.verify_owned_cache_file(p1), "P0-01: first owned cache file passes verify_owned_cache_file");

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const std::string p2 = cache.save(0xCAFEBABEULL, t2, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p2.empty() && fs::exists(p2, ec), "P0-01: second owned cache file saved");
  check(!fs::exists(p1, ec), "P0-01: prune_lru evicted older owned cache file exceeding 1024-byte cap");
  check(fs::exists(other_vxp, ec) && fs::file_size(other_vxp, ec) == 2u * 1024u * 1024u,
        "P0-01: prune_lru NEVER deleted unrelated 2 MiB other.vxp");
  check(fs::exists(fake_owned_name, ec) && fs::file_size(fake_owned_name, ec) == fake_content.size(),
        "P0-01: prune_lru NEVER deleted fake vx_pfx_<hex>.vxp with invalid header");

  // 3) scan() ignores both unowned files and returns only valid owned file p2
  const auto scanned = cache.scan(0xCAFEBABEULL);
  check(scanned.size() == 1 && scanned[0].tokens == t2, "P0-01: scan() returns only verified owned cache file");

  // 4) No leftover temp files from refused save()
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    const std::string fn = de.path().filename().string();
    check(fn.rfind(".tmp_", 0) != 0, "P0-01: no leftover .tmp_* files after refused save");
  }

  fs::remove_all(dir, ec);
}

void test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_03_noreuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 32;
  mc.salt = 0x4803ULL;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 16;
  sc.max_snapshots = 8;
  sc.park_slots = 2;
  sc.radix_cache = true;
  sc.hicache_ram_mb = 32;
  sc.prefix_cache_dir = cache_dir.string();
  sc.prefix_cache_max_gb = 1.0;

  vx::serve::Scheduler sched(*backend, sc);

  std::vector<int32_t> secret_prompt(96);
  for (int i = 0; i < 96; ++i) secret_prompt[static_cast<size_t>(i)] = 20 + i;

  auto s1 = std::make_shared<DoneSink>();
  {
    vx::serve::GenRequest req;
    req.prompt = secret_prompt;
    req.max_tokens = 4;
    req.sampler.temperature = 0.0f;
    req.seed = 1;
    req.reuse = false;
    req.shared_prefix = 64;
    req.sink = s1;
    sched.submit(std::move(req));
  }
  s1->wait();
  check(s1->done && s1->fin == vx::serve::Finish::Length, "P1-03: no-reuse request finishes cleanly");

  const auto st = sched.stats();
  check(st.radix_nodes == 0 && st.radix_disk_writes == 0 && st.snapshots == 0 && st.snapshots_held == 0 && st.parked == 0,
        "P1-03: reuse=false request with shared_prefix>0 creates ZERO radix nodes, ZERO snapshots, ZERO disk writes");

  size_t vxp_files = 0;
  if (fs::exists(cache_dir, ec)) {
    for (const auto& de : fs::directory_iterator(cache_dir, ec)) {
      if (de.path().extension() == ".vxp") ++vxp_files;
    }
  }
  check(vxp_files == 0, "P1-03: no .vxp files written to prefix_cache_dir for reuse=false request");

  {
    vx::serve::MockConfig mc2 = mc;
    mc2.window_ms = 20.0;
    auto b2 = vx::serve::make_mock_backend(mc2);
    vx::serve::SchedConfig sc2 = sc;
    sc2.prefix_cache_dir.clear();
    vx::serve::Scheduler sched2(*b2, sc2);

    std::vector<int32_t> p_no_reuse(96), p_reuse(96);
    for (int i = 0; i < 64; ++i) p_no_reuse[static_cast<size_t>(i)] = p_reuse[static_cast<size_t>(i)] = 30 + i;
    for (int i = 64; i < 96; ++i) {
      p_no_reuse[static_cast<size_t>(i)] = 200 + i;
      p_reuse[static_cast<size_t>(i)] = 300 + i;
    }
    auto sa = std::make_shared<DoneSink>();
    auto sb = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rA;
      rA.prompt = p_no_reuse;
      rA.max_tokens = 6;
      rA.reuse = false;
      rA.shared_prefix = 0;
      rA.sink = sa;
      sched2.submit(std::move(rA));
    }
    {
      vx::serve::GenRequest rB;
      rB.prompt = p_reuse;
      rB.max_tokens = 2;
      rB.reuse = true;
      rB.shared_prefix = 0;
      rB.sink = sb;
      sched2.submit(std::move(rB));
    }
    sa->wait();
    sb->wait();
    std::vector<int32_t> p_probe = p_no_reuse;
    p_probe[64] = 450;
    auto sc_sink = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rC;
      rC.prompt = p_probe;
      rC.max_tokens = 2;
      rC.reuse = true;
      rC.sink = sc_sink;
      sched2.submit(std::move(rC));
    }
    sc_sink->wait();
    check(sc_sink->done && sc_sink->u.reuse_kind != "shared",
          "P1-03: reuse=false request prompt was never snapshotted as shared LCP for another request");
    sched2.stop();
  }

  sched.stop();
  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_05_l3_promotion_respects_ram_cap() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_05_ramcap";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SizedHiCacheBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    uint64_t l2_bytes_per_prefix = 0;
    mutable std::mutex mu;
    std::set<vx::serve::PrefixId> l2_pids;
    SizedHiCacheBackend(const vx::serve::MockConfig& mc, uint64_t per_l2_bytes)
        : inner(vx::serve::make_mock_backend(mc)), l2_bytes_per_prefix(per_l2_bytes) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override { return inner->save_prefix(slot); }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      {
        std::lock_guard lk(mu);
        l2_pids.erase(id);
      }
      inner->drop_prefix(id);
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      std::lock_guard lk(mu);
      if (id < 0) return static_cast<uint64_t>(l2_pids.size()) * l2_bytes_per_prefix;
      return l2_pids.count(id) ? l2_bytes_per_prefix : 0ULL;
    }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_compat_hash() const override { return inner->prefix_compat_hash(); }
    std::vector<uint8_t> export_prefix_blob(vx::serve::PrefixId id) override { return inner->export_prefix_blob(id); }
    vx::serve::PrefixId import_prefix_blob(const uint8_t* data, size_t n) override {
      const auto id = inner->import_prefix_blob(data, n);
      if (id >= 0) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return id;
    }
  };

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& s, const std::vector<int32_t>& prompt) {
    auto sk = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.sampler.temperature = 0.0f;
    gr.seed = 7;
    gr.reuse = true;
    gr.sink = sk;
    s.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> pA(64), pB(64), pC(64);
  for (int i = 0; i < 64; ++i) {
    pA[static_cast<size_t>(i)] = 10 + i;
    pB[static_cast<size_t>(i)] = 100 + i;
    pC[static_cast<size_t>(i)] = 200 + i;
  }

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 256;
  mc.max_rows = 4;
  mc.page_tokens = 64;
  mc.kv_pool_pages = 8;
  mc.salt = 0x4805ULL;

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 16;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    check(run_one(sched, pA)->done, "P1-05: seed pA");
    check(run_one(sched, pB)->done, "P1-05: seed pB");
    check(run_one(sched, pC)->done, "P1-05: seed pC");
    check(sched.stats().radix_disk_writes >= 3, "P1-05: persisted 3 L3 entries");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 2ULL * 1024ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    auto r = run_one(sched, pA);
    check(r->done && r->u.reused == 64, "P1-05A: oversized L3 entry still restores cleanly");
    const auto st = sched.stats();
    check(st.radix_l3_hits >= 1, "P1-05A: recorded L3 hit");
    check(st.radix_l2_nodes == 0 && b.prefix_host_bytes() == 0,
          "P1-05A: oversized L3 checkpoint was NOT retained in L2 RAM (temp pid dropped)");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    for (const auto* prm : {&pA, &pB, &pC}) {
      auto r = run_one(sched, *prm);
      check(r->done && r->u.reused == 64, "P1-05B: L3 hit restores cleanly");
      check(b.prefix_host_bytes() <= 1024ULL * 1024ULL,
            "P1-05B: L2 RAM usage stays strictly <= hicache_ram_mb (1 MiB) after every L3->L2 promotion");
    }
    const auto st = sched.stats();
    check(st.radix_l3_hits == 3, "P1-05B: all 3 cold prompts hit L3");
    check(st.radix_l2_nodes <= 1 && st.radix_l3_nodes >= 2,
          "P1-05B: trim_radix_cache demoted evicted L2 entries back to L3");
    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_08_lora_conflict_while_active() {
  struct ActiveLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    int32_t eos_id = 0;
    mutable std::mutex lora_mu;
    float adapter_scale = 1.0f;
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool in_decode = false;
    std::atomic<bool> allow_finish{false};
    ActiveLoraBackend(const vx::serve::MockConfig& mc, int32_t eos)
        : inner(vx::serve::make_mock_backend(mc)), eos_id(eos) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      {
        std::lock_guard lk(gate_mu);
        in_decode = true;
      }
      gate_cv.notify_all();
      if (!allow_finish.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        for (auto& it : items) {
          it.out = {static_cast<int32_t>('a')};
        }
        return;
      }
      for (auto& it : items) {
        it.out = {eos_id};
      }
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      std::lock_guard lk(lora_mu);
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 4}};
    }
    std::string lora_json() const override {
      std::lock_guard lk(lora_mu);
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":4}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      std::lock_guard lk(lora_mu);
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.salt = 4808;
  auto b = std::make_unique<ActiveLoraBackend>(mc, tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "lora-busy-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  std::thread req_th([&] {
    httplib::Client c_req("127.0.0.1", svr.port());
    auto r = c_req.Post("/v1/chat/completions",
                        R"({"model":"lora-busy-model","messages":[{"role":"user","content":"hello"}],"max_tokens":200,"temperature":0})",
                        "application/json");
    check(r && r->status == 200, "P1-08: active request completes cleanly after release");
  });

  {
    std::unique_lock lk(b->gate_mu);
    check(b->gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return b->in_decode; }),
          "P1-08: request entered active decode");
  }

  httplib::Client cli("127.0.0.1", svr.port());
  auto r_busy = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_busy && r_busy->status == 409, "P1-08: POST /v1/lora returns 409 Conflict while request is active");

  b->allow_finish.store(true, std::memory_order_release);
  req_th.join();

  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 1.0f) < 1e-6f, "P1-08: LoRA scale remained unchanged after 409 Conflict");
  }

  auto r_ok = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_ok && r_ok->status == 200, "P1-08: POST /v1/lora succeeds with 200 once idle");
  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 0.25f) < 1e-6f, "P1-08: LoRA scale updated cleanly once idle");
  }
  const auto r_get = cli.Get("/v1/lora");
  check(r_get && r_get->status == 200 && std::fabs(json::parse(r_get->body)["adapters"][0]["scale"].get<double>() - 0.25) < 1e-5,
        "P1-09: GET /v1/lora reflects updated cached snapshot");

  sched.stop();
  svr.stop();
}

void test_pr48_p1_12_draft_explicit_zero() {
  struct InspectDraftBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<int> max_seen_draft_nodes{0};
    explicit InspectDraftBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      for (const auto& it : items) {
        int cur = max_seen_draft_nodes.load();
        while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
      }
      inner->decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(5), [&] { return done; });
    }
  };

  struct AllowAllGrammar final : public vx::spec::Grammar {
    int32_t v = 64;
    uint64_t start() const override { return 0; }
    void allowed(uint64_t, std::vector<uint8_t>& ok) const override { ok.assign(static_cast<size_t>(v), 1u); }
    uint64_t advance(uint64_t s, int32_t) const override { return s; }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 64;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 128;
  mc.max_rows = 16;

  auto run_case = [&](bool draft_explicit, bool with_grammar) -> int {
    InspectDraftBackend b(mc);
    vx::serve::SchedConfig sc;
    sc.policy.max_nodes = 0;
    sc.policy.max_depth = 1;
    sc.draft_explicit = draft_explicit;
    sc.reproducible = false;
    vx::serve::Scheduler sched(b, sc);
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest req;
    req.prompt = {5, 6, 7, 8};
    req.max_tokens = 4;
    req.draft_nodes = -1;
    if (with_grammar) req.sampler.grammar = std::make_shared<AllowAllGrammar>();
    req.sink = sk;
    sched.submit(std::move(req));
    sk->wait();
    check(sk->done, "P1-12: request completes");
    sched.stop();
    return b.max_seen_draft_nodes.load();
  };

  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/false) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 without grammar (blocks suffix auto-draft)");
  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/true) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 with grammar (blocks grammar-jump auto-draft)");
  check(run_case(/*draft_explicit=*/false, /*with_grammar=*/true) > 0,
        "P1-12: implicit max_nodes == 0 (no explicit --draft) still permits grammar-jump auto-draft");
}

void test_pr48_p1_15_anthropic_stream_input_and_cache_tokens() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 16;
  mc.kv_pool_pages = 32;
  mc.salt = 4815;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 8;
  sc.radix_cache = true;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*backend, sc);

  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 5},
      {"system", "You are a concise assistant that follows instructions carefully."},
      {"messages", json::array({json{{"role", "user"}, {"content", "Explain prefix caching briefly in one sentence."}}})},
      {"temperature", 0},
  };

  auto parse_anth_sse = [](const std::string& sse, json& msg_start_out, json& msg_delta_out, bool& saw_error) {
    msg_start_out = json();
    msg_delta_out = json();
    saw_error = false;
    size_t pos = 0;
    while (pos < sse.size()) {
      size_t end = sse.find("\n\n", pos);
      if (end == std::string::npos) end = sse.size();
      const std::string frame = sse.substr(pos, end - pos);
      pos = (end < sse.size()) ? (end + 2) : sse.size();
      std::string ev_name, data_str;
      size_t lp = 0;
      while (lp < frame.size()) {
        size_t le = frame.find('\n', lp);
        if (le == std::string::npos) le = frame.size();
        const std::string line = frame.substr(lp, le - lp);
        lp = (le < frame.size()) ? (le + 1) : frame.size();
        if (line.rfind("event: ", 0) == 0) ev_name = line.substr(7);
        else if (line.rfind("data: ", 0) == 0) data_str = line.substr(6);
      }
      if (ev_name == "message_start" && !data_str.empty()) msg_start_out = json::parse(data_str);
      else if (ev_name == "message_delta" && !data_str.empty()) msg_delta_out = json::parse(data_str);
      else if (ev_name == "error") saw_error = true;
    }
  };

  auto run_stream = [&](const json& req_j, json& ms, json& md, bool& saw_err) {
    auto ar = vx::serve::anthropic_messages(api, req_j.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "P1-15: Anthropic stream created");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "P1-15: Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    parse_anth_sse(full_sse, ms, md, saw_err);
  };

  json req_ns = base_req;
  req_ns["stream"] = false;
  auto ns_res = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
  check(ns_res.reply.status == 200, "P1-15: non-streaming request succeeds");
  const json ns_j = json::parse(ns_res.reply.body);
  const int64_t expected_in = ns_j["usage"]["input_tokens"].get<int64_t>();
  check(expected_in > 0 && ns_j["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
        "P1-15: cold non-streaming reports full uncached input_tokens and 0 cache_read_input_tokens");

  {
    json req_cold = base_req;
    req_cold["messages"] = json::array({json{{"role", "user"}, {"content", "Cold prompt with different content."}}});
    req_cold["stream"] = true;
    req_cold["vx_reuse"] = false;
    json ct_req = req_cold;
    const auto ct_rep = vx::serve::anthropic_count_tokens(api, ct_req.dump(), "qwen4-35b-a3b");
    check(ct_rep.status == 200, "P1-15: count_tokens succeeds");
    const int64_t cold_in = json::parse(ct_rep.body)["input_tokens"].get<int64_t>();

    json ms, md;
    bool saw_err = false;
    run_stream(req_cold, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: cold stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == cold_in && cold_in > 0,
          "P1-15: cold stream message_start reports exact non-zero input_tokens");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
          "P1-15: cold stream message_start reports 0 cache_read_input_tokens");
    check(md["usage"]["input_tokens"].get<int64_t>() == cold_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: cold stream message_delta reports exact input_tokens and output_tokens");
  }

  {
    // Warm non-streaming cache hit: input_tokens is uncached portion (0), cache_read_input_tokens is expected_in (no double-count).
    auto ns_warm = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
    check(ns_warm.reply.status == 200, "P1-15: warm non-streaming request succeeds");
    const json nsw_j = json::parse(ns_warm.reply.body);
    check(nsw_j["usage"]["input_tokens"].get<int64_t>() == 0 &&
              nsw_j["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm non-streaming separates uncached input_tokens (0) from cache_read_input_tokens");
  }

  {
    json req_warm = base_req;
    req_warm["stream"] = true;
    json ms, md;
    bool saw_err = false;
    run_stream(req_warm, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: warm stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == 0,
          "P1-15: warm stream message_start separates uncached input_tokens (0) on full cache hit");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm stream message_start reports exact cache_read_input_tokens on cache hit");
    check(md["usage"]["input_tokens"].get<int64_t>() == 0 &&
              md["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: warm stream message_delta separates uncached input_tokens from cache_read_input_tokens");
  }

  {
    // P0-3: Streaming over-context MUST return synchronous HTTP 400 invalid_request_error
    // BEFORE opening an SSE stream (never HTTP 200 SSE)!
    json req_huge = base_req;
    req_huge["stream"] = true;
    req_huge["messages"] = json::array({json{{"role", "user"}, {"content", std::string(1024, 'a')}}});
    auto ar_huge = vx::serve::anthropic_messages(api, req_huge.dump(), "qwen4-35b-a3b");
    check(ar_huge.stream == nullptr && ar_huge.reply.status == 400,
          "P1-15: streaming over-context returns HTTP 400 before SSE headers");
    const json eh = json::parse(ar_huge.reply.body);
    check(eh["type"] == "error" && eh["error"]["type"] == "invalid_request_error",
          "P1-15: streaming over-context returns Anthropic invalid_request_error envelope");
  }

  sched.stop();
}

void test_pr48_r2_l1_to_l2_eviction_respects_ram_cap() {
  struct SizedPrefixBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    vx::serve::BackendInfo bi;
    uint64_t demoted_bytes_each = 2ULL << 20;
    std::map<vx::serve::PrefixId, bool> on_host_map;
    uint64_t peak_host_bytes = 0;
    explicit SizedPrefixBackend(const vx::serve::MockConfig& mc, uint64_t demoted_b, bool zero_kv_bpt = false)
        : inner(vx::serve::make_mock_backend(mc)), bi(inner->info()), demoted_bytes_each(demoted_b) {
      if (zero_kv_bpt) bi.kv_bytes_per_token = 0;
    }
    void update_peak() {
      const uint64_t cur = prefix_host_bytes(-1);
      if (cur > peak_host_bytes) peak_host_bytes = cur;
    }
    const vx::serve::BackendInfo& info() const override { return bi; }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override {
      const auto id = inner->save_prefix(slot);
      if (id >= 0) {
        on_host_map[id] = false;
        update_peak();
      }
      return id;
    }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      on_host_map.erase(id);
      inner->drop_prefix(id);
      update_peak();
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        on_host_map[id] = true;
        update_peak();
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      if (id >= 0) {
        auto it = on_host_map.find(id);
        if (it == on_host_map.end()) return 0;
        return it->second ? demoted_bytes_each : 64ull;
      }
      uint64_t total = 0;
      for (const auto& [k, h] : on_host_map) {
        (void)k;
        total += h ? demoted_bytes_each : 64ull;
      }
      return total;
    }
    uint64_t prefix_demoted_bytes(vx::serve::PrefixId id) const override {
      return on_host_map.count(id) ? demoted_bytes_each : 0ull;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4824;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 2ULL << 20);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    json r1 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(70, 'A')}}})},
               {"max_tokens", 2},
               {"temperature", 0}};
    check(api.chat(r1.dump()).reply.status == 200, "R2 #4A: first request caches L1 radix prefix");
    json r2 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(80, 'B')}}})},
               {"max_tokens", 2},
               {"temperature", 0},
               {"vx_reuse", false}};
    check(api.chat(r2.dump()).reply.status == 200, "R2 #4A: second vx_reuse=false request forces VRAM eviction");
    const auto st = sched.stats();
    check(st.radix_l2_nodes == 0 && b->prefix_host_bytes() <= (1ULL << 20),
          "R2 #4A: oversized L1 checkpoint must not exceed 1 MiB RAM cap after VRAM-pressure eviction");
    sched.stop();
  }

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4825;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-b";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    for (char ch : {'X', 'Y', 'Z'}) {
      json r = {{"model", "r2-ram-cap-b"},
                {"messages", json::array({{{"role", "user"}, {"content", std::string(72, ch)}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_reuse", ch != 'Z'}};
      check(api.chat(r.dump()).reply.status == 200, "R2 #4B: request succeeds under tight KV pool");
    }
    const auto st = sched.stats();
    check(st.radix_l2_nodes <= 1 && b->prefix_host_bytes() <= (1ULL << 20) && b->peak_host_bytes <= (1ULL << 20),
          "R2 #4B: repeated VRAM-pressure L1->L2 demotions must trim L2 and keep peak RAM <= 1 MiB");
    sched.stop();
  }

  {
    struct DoneSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      vx::serve::Finish fin = vx::serve::Finish::None;
      bool on_tokens(const int32_t*, size_t) override { return true; }
      void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        fin = f;
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.eos_after = 1;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4833;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10, /*zero_kv_bpt=*/true);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);

    auto run_raw = [&](const std::vector<int32_t>& prompt, bool reuse) {
      auto sk = std::make_shared<DoneSink>();
      vx::serve::GenRequest gr;
      gr.prompt = prompt;
      gr.max_tokens = 1;
      gr.sampler.temperature = 0.0f;
      gr.seed = 9;
      gr.reuse = reuse;
      gr.sink = sk;
      sched.submit(std::move(gr));
      sk->wait();
      return sk;
    };

    for (int k = 0; k < 3; ++k) {
      std::vector<int32_t> p(32);
      for (int i = 0; i < 32; ++i) p[static_cast<size_t>(i)] = 20 + k * 100 + i;
      auto sk = run_raw(p, /*reuse=*/true);
      check(sk->done && sk->fin != vx::serve::Finish::Error, "R3 P1-03: seed L1 checkpoint succeeds");
    }
    const auto stats_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_pre = sched.stats();
    while (st_pre.radix_nodes < 3 && std::chrono::steady_clock::now() < stats_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_pre = sched.stats();
    }
    check(st_pre.radix_nodes == 3 && st_pre.radix_l2_nodes == 0,
          "R3 P1-03: all 3 distinct 2-page checkpoints reside in L1 before single-call burst eviction");

    std::vector<int32_t> p_burst(112);
    for (int i = 0; i < 112; ++i) p_burst[static_cast<size_t>(i)] = 350 + (i % 100);
    auto sk_burst = run_raw(p_burst, /*reuse=*/false);
    check(sk_burst->done && sk_burst->fin != vx::serve::Finish::Error,
          "R3 P1-03: 112-token 7-page burst request succeeds after single-call multi-leaf eviction");
    const auto st_post = sched.stats();
    check(b->peak_host_bytes <= (1ULL << 20),
          "R3 P1-03: peak L2 RAM NEVER spiked above 1 MiB during single-call multi-leaf L1->L2 demotion");
    check(b->prefix_host_bytes() <= (1ULL << 20) && st_post.radix_l2_nodes <= 1 && st_post.radix_demotions >= 1,
          "R3 P1-03: final L2 RAM stays <= 1 MiB with <= 1 retained L2 checkpoint");
    sched.stop();
  }
}

void test_pr48_r2_atomic_lora_batch_and_multireplica() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.lora_adapters = {
        vx::serve::LoraAdapterState{"adapter_a", "", 1.0f, 16.0f, 8},
        vx::serve::LoraAdapterState{"adapter_b", "", 0.5f, 16.0f, 8},
    };
    auto b0 = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-lora-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0},{"name":"missing","scale":1}]})");
    check(rep.status == 404, "R2 #9A: invalid second adapter in batch returns 404");
    const auto st = sched.lora_adapters_state();
    check(st.size() == 2 && std::fabs(st[0].scale - 1.0f) < 1e-6f && std::fabs(st[1].scale - 0.5f) < 1e-6f,
          "R2 #9A: adapter 0 scale remains 1.0 (zero partial mutation on failed multi-adapter batch)");
    const auto ok_rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0.25},{"name":"adapter_b","scale":0.75}]})");
    check(ok_rep.status == 200, "R2 #9A: valid multi-adapter batch returns 200");
    const auto st2 = sched.lora_adapters_state();
    check(st2.size() == 2 && std::fabs(st2[0].scale - 0.25f) < 1e-6f && std::fabs(st2[1].scale - 0.75f) < 1e-6f,
          "R2 #9A: valid multi-adapter batch updates both adapters");
    sched.stop();
  }

  {
    std::atomic<bool> fail_rep1{true};
    vx::serve::MockConfig mc0;
    mc0.n_vocab = tok.n_vocab();
    mc0.eos = {tok.data().eos};
    mc0.max_slots = 4;
    mc0.max_context = 512;
    mc0.max_rows = 4;
    mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
    vx::serve::MockConfig mc1 = mc0;
    mc1.lora_scale_hook = [&](const std::string&, float) { return !fail_rep1.load(std::memory_order_acquire); };
    auto b0 = vx::serve::make_mock_backend(mc0);
    auto b1 = vx::serve::make_mock_backend(mc1);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"0", 0.0f}});
    check(st != vx::serve::LoraScaleStatus::Ok, "R2 #9B: replica 1 failure rejects batch");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R2 #9B: replica 0 rolled back cleanly so both replicas retain scale=1.0");
    fail_rep1.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.3f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.3f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.3f) < 1e-6f,
          "R2 #9B: subsequent batch updates both replicas atomically to 0.3");
    sched.stop();
  }
}

void test_pr48_r2_ko_en_penalty_force_propagation() {
  check(vx::spec::is_embedded_drafter_spec("@embedded") && vx::spec::is_embedded_drafter_spec("embedded") &&
            !vx::spec::is_embedded_drafter_spec("mtp.vxd") && !vx::spec::is_embedded_drafter_spec(""),
        "R2 #1: is_embedded_drafter_spec distinguishes @embedded/embedded from file paths");

  struct ForceCaptureBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float last_pf_ov = -99.f;
    bool last_pf_force = false;
    float last_lg_ov = -99.f;
    bool last_lg_force = false;
    explicit ForceCaptureBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      for (const auto& it : items) {
        last_pf_ov = it.ko_en_penalty_override;
        last_pf_force = it.ko_en_penalty_force;
      }
      inner->prefill(items);
    }
    bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                      bool has_grammar, std::vector<float>& logits,
                                      bool has_tools = false,
                                      float ko_en_penalty_override = -1.f,
                                      bool ko_en_penalty_force = false) override {
      last_lg_ov = ko_en_penalty_override;
      last_lg_force = ko_en_penalty_force;
      return inner->apply_first_token_lang_guard(slot, prompt, has_grammar, logits, has_tools,
                                                 ko_en_penalty_override, ko_en_penalty_force);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  auto b = std::make_unique<ForceCaptureBackend>(mc);
  vx::serve::SchedConfig sc;
  sc.radix_cache = false;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "r2-force-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello world"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", "force:3.0"}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: string vx_ko_en_penalty='force:3.0' succeeds");
    check(std::fabs(b->last_lg_ov - 3.0f) < 1e-5f && b->last_lg_force &&
              std::fabs(b->last_pf_ov - 3.0f) < 1e-5f && b->last_pf_force,
          "R2 #10: string 'force:3.0' propagates override=3.0 and force=true to prefill & first-token guard");
  }
  {
    b->last_lg_ov = -99.f;
    b->last_lg_force = false;
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello again"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5},
                {"vx_ko_en_penalty_force", true}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: numeric + vx_ko_en_penalty_force=true succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && b->last_lg_force && b->last_pf_force,
          "R2 #10: numeric + vx_ko_en_penalty_force=true propagates override=2.5 and force=true");
  }
  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello plain"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: plain numeric vx_ko_en_penalty succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && !b->last_lg_force && !b->last_pf_force,
          "R2 #10: plain numeric vx_ko_en_penalty leaves force=false");
  }
  {
    json areq = {{"model", "r2-force-model"},
                 {"max_tokens", 2},
                 {"messages", json::array({{{"role", "user"}, {"content", "Hello anthropic"}}})},
                 {"vx_ko_en_penalty", 3.5},
                 {"vx_ko_en_penalty_force", true}};
    const auto ares = vx::serve::anthropic_messages(api, areq.dump(), "r2-force-model");
    check(ares.reply.status == 200 && std::fabs(b->last_lg_ov - 3.5f) < 1e-5f && b->last_lg_force,
          "R2 #10: Anthropic endpoint forwards vx_ko_en_penalty_force=true");
  }
  sched.stop();
}

void test_pr48_r3_sleep_lora_concurrent_request() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool rep1_in_hook = false;
  bool release_rep1 = false;

  vx::serve::MockConfig mc0;
  mc0.n_vocab = tok.n_vocab();
  mc0.eos = {tok.data().eos};
  mc0.eos_after = 2;
  mc0.max_slots = 4;
  mc0.max_context = 512;
  mc0.max_rows = 4;
  mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
  vx::serve::MockConfig mc1 = mc0;
  mc1.lora_scale_hook = [&](const std::string&, float) {
    std::unique_lock lk(hook_mu);
    rep1_in_hook = true;
    hook_cv.notify_all();
    hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_rep1; });
    return true;
  };

  auto b0 = vx::serve::make_mock_backend(mc0);
  auto b1 = vx::serve::make_mock_backend(mc1);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b0, sc);
  sched.add_replica(*b1);
  vx::serve::ApiConfig ac;
  ac.model_id = "r3-sleep-lora";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  sched.request_sleep();
  const auto sleep_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R3 P1-01: both replicas entered sleeping state");

  vx::serve::LoraScaleStatus lora_st = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th([&] {
    lora_st = sched.set_lora_scales_batch({{"shared_lora", 0.4f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R3 P1-01: replica 1 entered LoRA scale hook while admission paused");
  }

  const auto mid_ads = sched.lora_adapters_state();
  check(mid_ads.size() == 1 && std::fabs(mid_ads[0].scale - 1.0f) < 1e-6f,
        "R3 P2-1: primary /v1/lora state stays at 1.0 until every replica commits");

  int chat_status = 0;
  std::thread chat_th([&] {
    json req = {{"model", "r3-sleep-lora"},
                {"messages", json::array({{{"role", "user"}, {"content", "wake up cleanly"}}})},
                {"max_tokens", 2},
                {"temperature", 0}};
    chat_status = api.chat(req.dump()).reply.status;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th.join();
  chat_th.join();

  check(lora_st == vx::serve::LoraScaleStatus::Ok, "R3 P1-01: concurrent LoRA batch succeeds");
  check(chat_status == 200, "R3 P1-01: request arriving while sleeping + LoRA paused wakes and returns 200 (not 503)");
  check(std::fabs(b0->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(b1->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(sched.lora_adapters_state()[0].scale - 0.4f) < 1e-6f,
        "R3 P1-01/P2-1: both replicas and published primary state converge to 0.4");

  sched.request_sleep();
  const auto sleep2_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep2_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R4 P1-01: both replicas re-entered sleeping state");
  {
    std::lock_guard lk(hook_mu);
    rep1_in_hook = false;
    release_rep1 = false;
  }
  vx::serve::LoraScaleStatus lora_st2 = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th2([&] {
    lora_st2 = sched.set_lora_scales_batch({{"shared_lora", 0.7f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R4 P1-01: replica 1 entered second LoRA scale hook");
  }
  sched.request_wake();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th2.join();
  check(lora_st2 == vx::serve::LoraScaleStatus::Ok, "R4 P1-01: second concurrent LoRA batch succeeds");
  const auto wake_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while ((b0->sleeping() || b1->sleeping()) && std::chrono::steady_clock::now() < wake_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(!b0->sleeping() && !b1->sleeping(),
        "R4 P1-01: explicit request_wake() arriving during LoRA pause wakes BOTH replicas cleanly (never lost)");
  sched.stop();
}

void test_pr48_r3_lora_post_mutation_throw_and_fault_latch() {
  struct MutateThenThrowLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<bool> throw_on_apply{false};
    std::atomic<bool> throw_on_rollback{false};
    std::atomic<int> prefill_calls{0};
    float original_scale = 1.0f;
    explicit MutateThenThrowLoraBackend(const vx::serve::MockConfig& mc)
        : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      prefill_calls.fetch_add(1, std::memory_order_acq_rel);
      inner->prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override { return inner->lora_adapters_state(); }
    std::string lora_json() const override { return inner->lora_json(); }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      const bool is_rb = (std::fabs(scale - original_scale) < 1e-6f);
      if (is_rb && throw_on_rollback.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated rollback runtime_error");
      }
      const bool ok = inner->set_lora_scale(name_or_idx, scale);
      if (!is_rb && throw_on_apply.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated post-mutation runtime_error");
      }
      return ok;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04A: post-mutation runtime_error returns Faulted status");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(sched.lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04A: BOTH replica 0 and failing replica 1 rolled back cleanly to 1.0");
    check(!sched.backend_faulted(),
          "R3 P1-04A: verified rollback keeps healthy replicas unfaulted");
    b1->throw_on_apply.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.5f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.5f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.5f) < 1e-6f,
          "R3 P1-04A: subsequent LoRA update succeeds atomically across both replicas");
    sched.stop();
  }

  {
    auto b = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b->throw_on_apply.store(true, std::memory_order_release);
    b->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b, sc);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted && sched.backend_faulted(),
          "R3 P1-04B: unrecoverable rollback failure latches backend_faulted() even on plain runtime_error");
    sched.stop();
  }

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    b1->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r3-lora-isolate";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04C: multi-replica rollback failure returns Faulted");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04C: healthy replica 0 rolled back cleanly to 1.0");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r3-lora-isolate"},
                  {"messages", json::array({{{"role", "user"}, {"content", "hello " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R3 P1-04C: healthy replica 0 serves request cleanly");
    }
    check(b1->prefill_calls.load(std::memory_order_acquire) == 0,
          "R3 P1-04C: fault-latched replica 1 received ZERO requests after rollback failure");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_apply.store(true, std::memory_order_release);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r4-primary-lora-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R4 P1-03D: primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R4 P1-03D: healthy replica 1 was never mutated and stays at 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R4 P1-03D: published primary lora_adapters_state()/lora_json() preserve clean 1.0 (NOT polluted with failed 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r4-primary-lora-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "primary fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R4 P1-03D: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R4 P1-03D: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r5-primary-comp-rb-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R5 P1-2E: compensating primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R5 P1-2E: healthy replica 1 rolled back cleanly to 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R5 P1-2E: published primary lora_adapters_state()/lora_json() stay at 1.0 (NEVER leak uncommitted 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r5-primary-comp-rb-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "comp fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R5 P1-2E: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R5 P1-2E: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }
}

void test_pr48_r4_prefix_compat_hash_chunk_max() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r4_chunk_compat";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 2;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 16;
  mc.salt = 0x4842ULL;

  std::vector<int32_t> prompt(96);
  for (int i = 0; i < 96; ++i) prompt[static_cast<size_t>(i)] = 15 + i;

  uint64_t hash_4096 = 0;
  uint64_t hash_1024 = 0;

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_4096 = sched.prefix_compat_hash();
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->fin != vx::serve::Finish::Error && sched.stats().radix_disk_writes >= 1,
          "R4 P1-02A: saved L3 checkpoint under prefill_chunk_max=4096");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    check(sched.prefix_compat_hash() == hash_4096,
          "R4 P1-02A: matching chunk_max=4096 reproduces identical prefix_compat_hash()");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 96 && sched.stats().radix_l3_hits >= 1,
          "R4 P1-02A: matching chunk_max=4096 hits L3 checkpoint cleanly");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 1024;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_1024 = sched.prefix_compat_hash();
    check(hash_4096 != 0 && hash_1024 != 0 && hash_4096 != hash_1024,
          "R4 P1-02A: Scheduler::prefix_compat_hash() differs between chunk_max=4096 and chunk_max=1024");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R4 P1-02A: restart with chunk_max=1024 rejected chunk_max=4096 L3 checkpoint");
    sched.stop();
  }
}

void test_pr48_r5_exact_prompt_reuse_only_for_pf_far() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r5_pf_far_exact_reuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct CollectSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    std::vector<int32_t> out_toks;
    bool on_tokens(const int32_t* t, size_t n) override {
      std::lock_guard lk(mu);
      out_toks.insert(out_toks.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 1024;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 64;
  mc.salt = 0x4851ULL;
  mc.exact_prompt_reuse_only = true;

  std::vector<int32_t> p_a(256);
  for (int i = 0; i < 256; ++i) p_a[static_cast<size_t>(i)] = 20 + (i % 100);

  std::vector<int32_t> p_b(p_a.begin(), p_a.begin() + 64);
  for (int i = 0; i < 32; ++i) p_b.push_back(250 + i);

  std::vector<int32_t> p_c = p_a;
  for (int i = 0; i < 64; ++i) p_c.push_back(300 + i);

  auto submit_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int shared_pfx = 0) {
    auto sk = std::make_shared<CollectSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.shared_prefix = shared_pfx;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> gen_a;
  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    auto r_a = submit_one(sched, p_a, /*shared_pfx=*/64);
    check(r_a->done && r_a->fin != vx::serve::Finish::Error && r_a->u.reused == 0,
          "R5 P1-1: cold chunked prompt A completes cleanly");
    gen_a = r_a->out_toks;
    const auto st_a_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_a = sched.stats();
    while (st_a.radix_nodes < 1 && std::chrono::steady_clock::now() < st_a_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_a = sched.stats();
    }
    check(st_a.radix_nodes == 1 && st_a.parked == 0,
          "R5 P1-1: only 1 full-prompt radix node saved (0 intermediate chunk nodes, 0 shared partial nodes, 0 parked slots)");

    auto r_b = submit_one(sched, p_b);
    check(r_b->done && r_b->u.reused == 0,
          "R5 P1-1: shorter prompt B sharing prefix with A gets ZERO partial reuse");

    auto r_c = submit_one(sched, p_c);
    check(r_c->done && r_c->u.reused == 0,
          "R5 P1-1: longer prompt C extending A gets ZERO prefix reuse");

    auto r_a2 = submit_one(sched, p_a);
    check(r_a2->done && r_a2->u.reused == 256 && r_a2->out_toks == gen_a,
          "R5 P1-1: exact full-prompt repeat A' hits cache (reused == 256)");

    std::vector<int32_t> p_d = p_a;
    p_d.insert(p_d.end(), gen_a.begin(), gen_a.end());
    auto r_d = submit_one(sched, p_d);
    check(r_d->done && r_d->u.reused == 0,
          "R5 P1-1: post-decode continuation prompt D gets ZERO reuse (no parked post-decode state)");

    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    std::vector<int32_t> p_b_novel(p_a.begin(), p_a.begin() + 64);
    for (int i = 0; i < 32; ++i) p_b_novel.push_back(400 + i);
    auto r_bn = submit_one(sched, p_b_novel);
    check(r_bn->done && r_bn->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R5 P1-1: cold restart rejects partial prefix L3 reuse for different-length prompt");

    auto r_a_l3 = submit_one(sched, p_a);
    check(r_a_l3->done && r_a_l3->u.reused == 256 && sched.stats().radix_l3_hits >= 1,
          "R5 P1-1: cold restart hits L3 cleanly for exact full-prompt match A");
    sched.stop();
  }
}

std::string to_gpt2_byte_alphabet(std::string_view raw) {
  std::array<uint32_t, 256> alpha{};
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    alpha[b] = printable ? b : (256u + extra++);
  }
  std::string out;
  for (unsigned char ch : raw) {
    const uint32_t cp = alpha[ch];
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

vx::serve::VocabData make_mistral_test_vocab(const std::string& pre, const std::string& tmpl, bool add_bos = true) {
  vx::serve::VocabData vd;
  vd.model = "gpt2";
  vd.pre = pre;
  vd.add_bos = add_bos;
  for (uint32_t b = 0; b < 256; ++b) {
    const char ch = static_cast<char>(b);
    vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
    vd.types.push_back(vx::serve::kTokNormal);
  }
  auto add_norm = [&](std::string_view raw) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
    vd.types.push_back(vx::serve::kTokNormal);
    return id;
  };
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_norm("Hello");
  (void)add_norm(" world");
  (void)add_norm("123");
  (void)add_norm("456");
  (void)add_norm("789");
  (void)add_norm("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C");  // "서울시"
  vd.bos = add_sp("<s>", vx::serve::kTokControl);
  vd.eos = add_sp("</s>", vx::serve::kTokControl);
  (void)add_sp("[INST]", vx::serve::kTokControl);
  (void)add_sp("[/INST]", vx::serve::kTokControl);
  (void)add_sp("[SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[/SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[THINK]", vx::serve::kTokControl);
  (void)add_sp("[/THINK]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_CALLS]", vx::serve::kTokControl);
  (void)add_sp("[CALL_ID]", vx::serve::kTokControl);
  (void)add_sp("[ARGS]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_RESULTS]", vx::serve::kTokControl);
  (void)add_sp("[/TOOL_RESULTS]", vx::serve::kTokControl);
  vd.chat_template = tmpl;
  return vd;
}

void test_mistral5_tekken_and_serve_protocol() {
#if defined(_WIN32)
  _putenv_s("VX_M5_SPLIT_USER_CHARS", "800000");
#else
  ::setenv("VX_M5_SPLIT_USER_CHARS", "800000", 1);  // read once, at the first Mistral chat request
#endif
  using vs = std::vector<std::string>;
  // 1) Tekken v15 (tekken-num3 & tekken) pre-split, ignore_merges, special tokens
  {
    vx::serve::Tokenizer tok3(make_mistral_test_vocab("tekken-num3", "", true));
    check(tok3.pre_split("HTTPRequest") == vs{"HTTPRequest"}, "tekken-num3: HTTPRequest stays one piece");
    check(tok3.pre_split("camelCase") == vs{"camel", "Case"}, "tekken-num3: camelCase splits before Upper");
    check(tok3.pre_split("HTTP") == vs{"HTTP"}, "tekken-num3: ALLCAPS via Alt 2");
    check(tok3.pre_split(" HTTPRequest") == vs{" HTTPRequest"}, "tekken-num3: leading space + HTTPRequest");
    check(tok3.pre_split("!ABC") == vs{"!ABC"}, "tekken-num3: leading punct + ALLCAPS via Alt 2");
    check(tok3.pre_split("aB") == vs{"a", "B"}, "tekken-num3: lower then upper");
    check(tok3.pre_split("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C") == vs{"\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C"},
          "tekken-num3: Hangul Lo run stays together");
    check(tok3.pre_split("\xEC\x84\x9C" "A") == vs{"\xEC\x84\x9C", "A"},
          "tekken-num3: Lo followed by Lu backtracks U* cleanly");
    check(tok3.pre_split("Stra\xC3\x9F" "e") == vs{"Stra\xC3\x9F" "e"},
          "tekken-num3: German ss (kExtraLower) stays in word");
    check(tok3.pre_split("1") == vs{"1"}, "tekken-num3: 1 digit");
    check(tok3.pre_split("12") == vs{"12"}, "tekken-num3: 2 digits");
    check(tok3.pre_split("123") == vs{"123"}, "tekken-num3: 3 digits");
    check(tok3.pre_split("1234") == vs{"1", "234"}, "tekken-num3: 4 digits right-aligned");
    check(tok3.pre_split("12345") == vs{"12", "345"}, "tekken-num3: 5 digits right-aligned");
    check(tok3.pre_split("123456") == vs{"123", "456"}, "tekken-num3: 6 digits right-aligned");
    check(tok3.pre_split("1234567") == vs{"1", "234", "567"}, "tekken-num3: 7 digits right-aligned");
    check(tok3.pre_split("1234567890") == vs{"1", "234", "567", "890"}, "tekken-num3: 10 digits right-aligned");
    check(tok3.pre_split(" /foo") == vs{" /", "foo"}, "tekken-num3: leading space + slash + word");
    check(tok3.pre_split("://\n") == vs{"://\n"}, "tekken-num3: punct + trailing newline");
    check(tok3.pre_split("!\n//\n") == vs{"!\n//\n"}, "tekken-num3: punct + mixed newline/slash tail");

    vx::serve::Tokenizer tok1(make_mistral_test_vocab("tekken", "", true));
    check(tok1.pre_split("1234567") == vs{"1", "2", "3", "4", "5", "6", "7"},
          "tekken: single-digit splitting when num3=false");

    const auto ids_hw = tok3.encode("Hello world", false);
    check(ids_hw.size() == 2 && tok3.decode(ids_hw) == "Hello world",
          "tekken-num3: ignore_merges matches whole normal tokens directly");
    const auto ids_ko = tok3.encode("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C", false);
    check(ids_ko.size() == 1 && tok3.decode(ids_ko) == "\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C",
          "tekken-num3: ignore_merges matches whole UTF-8 Hangul normal token");

    const auto ids_sp = tok3.encode("<s>[INST]Hello[/INST][THINK][TOOL_CALLS]", true);
    check(ids_sp.size() == 6 && ids_sp[0] == tok3.find("<s>") && ids_sp[1] == tok3.find("[INST]") &&
              ids_sp[3] == tok3.find("[/INST]") && ids_sp[4] == tok3.find("[THINK]") &&
              ids_sp[5] == tok3.find("[TOOL_CALLS]"),
          "tekken-num3: Mistral v15 control tokens encode to exact special ids");
  }

  // 1b) Tekken without tokenizer.ggml.merges runs exact rank-based BPE (lower normal token ID merges first)
  {
    auto make_rank_vocab = [](std::initializer_list<std::pair<std::string, vx::serve::TokenType>> lead_specials,
                              std::initializer_list<std::string> extra_normal) {
      vx::serve::VocabData vd;
      vd.model = "gpt2";
      vd.pre = "tekken-num3";
      vd.add_bos = false;
      for (const auto& [txt, tp] : lead_specials) {
        vd.tokens.push_back(txt);
        vd.types.push_back(tp);
      }
      for (uint32_t b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      for (const auto& raw : extra_normal) {
        vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      return vd;
    };

    {
      vx::serve::Tokenizer tr(make_rank_vocab({}, {"whole", "ab"}));
      const int32_t id_whole = tr.find(to_gpt2_byte_alphabet("whole"));
      const int32_t id_ab = tr.find(to_gpt2_byte_alphabet("ab"));
      const int32_t id_c = tr.find(to_gpt2_byte_alphabet("c"));
      check(tr.encode("whole", false) == std::vector<int32_t>{id_whole},
            "tekken rank-BPE: whole-piece match");
      const auto ids_abc = tr.encode("abc", false);
      check(ids_abc == std::vector<int32_t>({id_ab, id_c}) && tr.decode(ids_abc) == "abc",
            "tekken rank-BPE: partial merge abc -> [ab, c] instead of raw bytes");
    }

    {
      vx::serve::Tokenizer tr_ab(make_rank_vocab({}, {"ab", "bc"}));
      const auto ids_ab = tr_ab.encode("abc", false);
      check(ids_ab == std::vector<int32_t>({tr_ab.find("ab"), tr_ab.find("c")}) && tr_ab.decode(ids_ab) == "abc",
            "tekken rank-BPE: lower rank ab merges before bc");

      vx::serve::Tokenizer tr_bc(make_rank_vocab({}, {"bc", "ab"}));
      const auto ids_bc = tr_bc.encode("abc", false);
      check(ids_bc == std::vector<int32_t>({tr_bc.find("a"), tr_bc.find("bc")}) && tr_bc.decode(ids_bc) == "abc",
            "tekken rank-BPE: lower rank bc merges before ab");

      vx::serve::Tokenizer tr_chain(make_rank_vocab({}, {"ab", "cd", "bc"}));
      const auto ids_abab = tr_chain.encode("abab", false);
      check(ids_abab == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("ab")}),
            "tekken rank-BPE: leftmost tie-breaking merges ab+ab");
      const auto ids_abcd = tr_chain.encode("abcd", false);
      check(ids_abcd == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("cd")}),
            "tekken rank-BPE: rank order ab < cd < bc yields [ab, cd]");
    }

    {
      const std::string kSeoul = "\xEC\x84\x9C\xEC\x9A\xB8";
      const std::string kSi = "\xEC\x8B\x9C";
      const std::string kSeoulFull = "\xEC\x84\x9C\xEC\x9A\xB8\xED\x8A\xB9\xEB\xB3\x84\xEC\x8B\x9C";
      const std::string kEacute = "\xC3\xA9";
      vx::serve::Tokenizer tr_utf8(make_rank_vocab(
          {},
          {
              std::string("\xEC\x84"), std::string("\xEC\x84\x9C"),
              std::string("\xEC\x9A"), std::string("\xEC\x9A\xB8"),
              kSeoul,
              std::string("\xEC\x8B"), kSi,
              "ca", "caf", kEacute,
          }));
      const int32_t id_seoul = tr_utf8.find(to_gpt2_byte_alphabet(kSeoul));
      const int32_t id_si = tr_utf8.find(to_gpt2_byte_alphabet(kSi));
      const auto ids_ko = tr_utf8.encode(kSeoulFull, false);
      check(ids_ko.size() == 8 && ids_ko.front() == id_seoul && ids_ko.back() == id_si &&
                tr_utf8.decode(ids_ko) == kSeoulFull,
            "tekken rank-BPE: multi-byte UTF-8 Hangul partial merge");
      const auto ids_cafe = tr_utf8.encode(std::string("caf") + kEacute, false);
      check(ids_cafe == std::vector<int32_t>({tr_utf8.find(to_gpt2_byte_alphabet("caf")),
                                              tr_utf8.find(to_gpt2_byte_alphabet(kEacute))}) &&
                tr_utf8.decode(ids_cafe) == std::string("caf") + kEacute,
            "tekken rank-BPE: multi-byte UTF-8 cafe partial merge");
    }

    {
      vx::serve::Tokenizer tr_ctrl(make_rank_vocab({{"xy", vx::serve::kTokControl}}, {"yz"}));
      const auto ids_xyz = tr_ctrl.encode("xyz", false);
      const int32_t id_ctrl_xy = tr_ctrl.find("xy");
      const int32_t id_x = tr_ctrl.find("x");
      const int32_t id_yz = tr_ctrl.find("yz");
      check(id_ctrl_xy == 0 && ids_xyz == std::vector<int32_t>({id_x, id_yz}) && tr_ctrl.decode(ids_xyz) == "xyz",
            "tekken rank-BPE: low-ID control token is never merged during normal BPE");
    }

    {
      vx::serve::Tokenizer tr_heap(make_rank_vocab({}, {"ab", "abab"}));
      std::string long_w;
      for (int i = 0; i < 45; ++i) long_w += "ab";
      const auto ids_long = tr_heap.encode(long_w, false);
      const int32_t id_ab = tr_heap.find("ab");
      const int32_t id_abab = tr_heap.find("abab");
      std::vector<int32_t> expected(22, id_abab);
      expected.push_back(id_ab);
      check(ids_long == expected && tr_heap.decode(ids_long) == long_w,
            "tekken rank-BPE: heap path (>64 bytes) matches exact lowest-rank leftmost merges");
    }
  }

  // 2) Mistral v15 ChatTemplate + add_bos (no double-BOS) + [THINK] + multi-call [TOOL_CALLS] (non-stream & stream) + GBNF + logprobs
  static constexpr const char* kMistralTmpl =
      "{{- bos_token }}"
      "{% for message in messages %}"
      "{% if message['role'] == 'system' %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
      "{% elif message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
      "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
      "{% endif %}"
      "{% endfor %}";
  vx::serve::Tokenizer tok(make_mistral_test_vocab("tekken-num3", kMistralTmpl, true));
  vx::serve::ChatTemplate tmpl(kMistralTmpl, "<s>", "</s>");
  auto trie = make_trie(tok);

  struct PromptCaptureBackend final : vx::serve::Backend {
    ScriptedBackend inner;
    mutable std::mutex cap_mu;
    std::vector<int32_t> last_prompt;
    std::shared_ptr<const vx::spec::Grammar> last_grammar;
    explicit PromptCaptureBackend(int32_t nv, int32_t eos_id) : inner(nv, eos_id) {}
    const vx::serve::BackendInfo& info() const override { return inner.info(); }
    int open() override { return inner.open(); }
    void close(int slot) override { inner.close(slot); }
    int position(int slot) const override { return inner.position(slot); }
    void clear_grammar() {
      std::lock_guard lk(cap_mu);
      last_grammar.reset();
    }
    std::shared_ptr<const vx::spec::Grammar> grammar_copy() const {
      std::lock_guard lk(cap_mu);
      return last_grammar;
    }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      if (!items.empty()) last_prompt = items[0].tokens;
      inner.prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      if (!items.empty() && items[0].cfg) {
        std::lock_guard lk(cap_mu);
        last_grammar = items[0].cfg->grammar;
      }
      inner.decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner.stats(); }
  };

  PromptCaptureBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "mistral5-nano-95b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({
      json{{"type", "function"},
           {"function", {{"name", "fn"}, {"parameters", {{"type", "object"}, {"properties", {{"x", {{"type", "integer"}}}}}}}}}},
      json{{"type", "function"},
           {"function", {{"name", "fn2"}, {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "integer"}}}}}}}}}},
  });

  // 2-) VX_M5_SPLIT_USER_CHARS: a very long user message is split once near its end, with its start repeated
  {
    auto render_user = [&](const std::string& text) {
      return api.render_chat(json{{"model", "mistral5-nano-95b"},
                                  {"messages", json::array({json{{"role", "user"}, {"content", text}}})}}.dump());
    };
    auto count = [](const std::string& s, std::string_view what) {
      size_t n = 0;
      for (size_t p = 0; (p = s.find(what, p)) != std::string::npos; p += what.size()) ++n;
      return n;
    };
    std::string text = "FIRST QUESTION\n\n";
    while (text.size() < 700000) text += "Some paragraph of a long document.\n\n";
    const std::string p_short = render_user(text + "LAST QUESTION");
    check(count(p_short, "[INST]") == 1 && p_short.find(text + "LAST QUESTION") != std::string::npos,
          "mistral5 long message: below the limit it is unchanged");
    while (text.size() < 900000) text += "Some paragraph of a long document.\n\n";
    const std::string p_long = render_user(text + "LAST QUESTION");
    const size_t second = p_long.rfind("[INST]");
    check(count(p_long, "[INST]") == 2 && count(p_long, "LAST QUESTION") == 1 && count(p_long, "FIRST QUESTION") == 2,
          "mistral5 long message: split once, start repeated");
    check(second != std::string::npos && p_long.find("FIRST QUESTION", second) != std::string::npos &&
              p_long.find("LAST QUESTION", second) != std::string::npos && p_long.size() - second < 50000,
          "mistral5 long message: last part holds the repeated start and the end");
  }

  // 2a) Non-streaming: [THINK]...[/THINK] + content + multi-call [TOOL_CALLS] + single BOS check
  {
    const std::string reply_text =
        "[THINK]plan step[/THINK]Calling tools."
        "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto res = api.chat(req);
    check(res.reply.status == 200, "mistral5 chat status 200");
    check(backend.last_prompt.size() >= 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] != tok.data().bos,
          "mistral5 chat: no double-BOS when template emits bos_token");
    const json j = json::parse(res.reply.body);
    const json& ch0 = j["choices"][0];
    check(ch0["finish_reason"] == "tool_calls", "mistral5 chat: finish_reason == tool_calls");
    check(ch0["message"]["reasoning_content"] == "plan step", "mistral5 chat: [THINK] extracted to reasoning_content");
    check(ch0["message"]["content"] == "Calling tools.", "mistral5 chat: content extracted cleanly");
    check(ch0["message"]["tool_calls"].is_array() && ch0["message"]["tool_calls"].size() == 2,
          "mistral5 chat: 2 consecutive [TOOL_CALLS] parsed");
    check(ch0["message"]["tool_calls"][0]["id"] == "abc" &&
              ch0["message"]["tool_calls"][0]["function"]["name"] == "fn" &&
              ch0["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":1}",
          "mistral5 chat: first tool call preserves [CALL_ID] and JSON args");
    check(ch0["message"]["tool_calls"][1]["id"].get<std::string>().rfind("call_", 0) == 0 &&
              ch0["message"]["tool_calls"][1]["function"]["name"] == "fn2" &&
              ch0["message"]["tool_calls"][1]["function"]["arguments"] == "{\"y\":2}",
          "mistral5 chat: second tool call without [CALL_ID] gets generated id and JSON args");
  }

  // 2b) Streaming: incremental [THINK], content, and nested/escaped multi-call [TOOL_CALLS] deltas
  {
    const std::string reply_text =
        "[THINK]stream think[/THINK]"
        "[TOOL_CALLS]fn[CALL_ID]cid99[ARGS]{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", true},
    }.dump();
    auto res = api.chat(req);
    check(res.stream != nullptr, "mistral5 streaming chat opens EventQueue");
    std::string acc_reason, acc_content;
    std::vector<std::string> tc_ids(2), tc_names(2), tc_args(2);
    int arg_delta_events = 0;
    std::string fin_reason;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!res.stream->pop(ev, 5000, timed_out)) break;
      if (ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (!cj.contains("choices") || cj["choices"].empty()) continue;
      const json& c0 = cj["choices"][0];
      if (c0.contains("finish_reason") && c0["finish_reason"].is_string()) fin_reason = c0["finish_reason"].get<std::string>();
      const json& d = c0["delta"];
      if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) acc_reason += d["reasoning_content"].get<std::string>();
      if (d.contains("content") && d["content"].is_string()) acc_content += d["content"].get<std::string>();
      if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
        for (const auto& tcd : d["tool_calls"]) {
          const int idx = tcd["index"].get<int>();
          check(idx == 0 || idx == 1, "mistral5 stream: tool call index in range");
          if (tcd.contains("id") && tcd["id"].is_string()) tc_ids[static_cast<size_t>(idx)] = tcd["id"].get<std::string>();
          if (tcd.contains("function") && tcd["function"].is_object()) {
            const auto& f = tcd["function"];
            if (f.contains("name") && f["name"].is_string()) tc_names[static_cast<size_t>(idx)] = f["name"].get<std::string>();
            if (f.contains("arguments") && f["arguments"].is_string()) {
              const std::string ad = f["arguments"].get<std::string>();
              if (!ad.empty()) {
                ++arg_delta_events;
                tc_args[static_cast<size_t>(idx)] += ad;
              }
            }
          }
        }
      }
    }
    check(acc_reason == "stream think", "mistral5 stream: reasoning_content reconstructed");
    check(acc_content.empty(), "mistral5 stream: no spurious whitespace content around tool calls");
    check(fin_reason == "tool_calls", "mistral5 stream: finish_reason == tool_calls");
    check(arg_delta_events > 2, "mistral5 stream: JSON arguments streamed incrementally across multiple deltas");
    check(tc_ids[0] == "cid99" && tc_names[0] == "fn" &&
              tc_args[0] == "{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}",
          "mistral5 stream: call 0 escaped braces/quotes reconstructed intact");
    check(tc_ids[1].rfind("call_", 0) == 0 && tc_names[1] == "fn2" && tc_args[1] == "{\"y\":2}",
          "mistral5 stream: call 1 reconstructed intact");
  }

  // 2c) Raw /v1/completions prepends BOS when add_bos=true, and still rejects empty prompt with 400
  {
    auto seq = tok.encode(" world", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto r_cmpl = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", "Hello"}, {"temperature", 0}}.dump());
    check(r_cmpl.reply.status == 200, "mistral5 completions status 200");
    check(backend.last_prompt.size() == 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] == tok.find("Hello"),
          "mistral5 completions: add_bos prepends single BOS on raw string prompt");
    auto r_empty = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", ""}, {"temperature", 0}}.dump());
    check(r_empty.reply.status == 400, "mistral5 completions: empty string prompt still rejected with 400");
  }

  // 2d) Template-prefilled [THINK] after [/INST] vs earlier-turn [THINK]
  {
    static constexpr const char* kPrefillThinkTmpl =
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
        "{% elif message['role'] == 'assistant' %}[THINK]old[/THINK]{{ message['content'] }}</s>"
        "{% endif %}"
        "{% endfor %}[THINK]";
    vx::serve::ChatTemplate pt(kPrefillThinkTmpl, "<s>", "</s>");
    vx::serve::Api api_pt(sched, tok, &pt, trie, ac);
    auto seq = tok.encode("prefilled thought[/THINK]Final", true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res = api_pt.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
    }.dump());
    check(res.reply.status == 200, "mistral5 prefilled [THINK] status 200");
    check(!backend.last_prompt.empty() && backend.last_prompt[0] == tok.data().bos,
          "mistral5 chat without template bos_token still gets single BOS via add_bos");
    const json j = json::parse(res.reply.body);
    check(j["choices"][0]["message"]["reasoning_content"] == "prefilled thought" &&
              j["choices"][0]["message"]["content"] == "Final",
          "mistral5 prefilled [THINK] after [/INST] splits reasoning/content");
  }

  // 2e) Mistral v15 tool_gbnf validation (parallel=true and single function only="fn", parallel=false)
  {
    const std::string g_par = api.render_tool_gbnf(tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(parallel=true): accepts multi-call with and without [CALL_ID]");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared property for schema-constrained fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 tool_gbnf(parallel=true): rejects wrong property type for fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]undeclared[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared function name");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{bad}"),
          "mistral5 tool_gbnf(parallel=true): rejects malformed JSON args");

    const json any_tools = json::array({
        json{{"type", "function"}, {"function", {{"name", "fn_any"}, {"parameters", {{"type", "object"}}}}}},
    });
    const std::string g_any = api.render_tool_gbnf(any_tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_any, "[TOOL_CALLS]fn_any[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf: unconstrained object schema accepts rich JSON args");

    const std::string g_one = api.render_tool_gbnf(tools.dump(), "fn", false);
    check(grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[CALL_ID]cid_1[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): accepts fn");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects other function");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[ARGS]{\"x\":1}[TOOL_CALLS]fn[ARGS]{\"x\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects second call when parallel=false");
  }

  // 2f) Mistral forced tool calling enforces declared parameters JSON Schema & strict:true validation
  {
    const json strict_tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "fn"},
               {"strict", true},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"x", {{"type", "integer"}}}}},
                 {"required", json::array({"x"})},
                 {"additionalProperties", false}}}}}},
    });
    const std::string g_strict = api.render_tool_gbnf(strict_tools.dump(), "", true);
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{}"),
          "mistral5 strict tool_gbnf: rejects missing required field x");
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 strict tool_gbnf: rejects string for integer field x");
    check(grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
          "mistral5 strict tool_gbnf: accepts valid integer x=42");

    {
      auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
      seq.push_back(tok.data().eos);
      backend.inner.set_script(seq);
      auto res = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "required"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res.reply.status == 200, "mistral5 strict required tool_choice chat returns 200");
      const json j = json::parse(res.reply.body);
      check(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict required tool_choice returns exact schema-valid arguments");
    }

    {
      const json ref_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "fn_int"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "integer"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
          json{{"type", "function"},
               {"function",
                {{"name", "fn_str"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "string"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
      });
      const std::string g_refs = api.render_tool_gbnf(ref_tools.dump(), "", true);
      check(grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":7}[TOOL_CALLS]fn_str[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: isolated per-function $defs/$ref schemas accept matching types");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: fn_int rejects string even when fn_str defines $defs/Item as string");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_str[ARGS]{\"v\":7}"),
            "mistral5 tool_gbnf: fn_str rejects integer even when fn_int defines $defs/Item as integer");
    }

    {
      const json bad_strict_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "bad_fn"},
                 {"strict", true},
                 {"parameters", {{"type", "object"}, {"not", {{"type", "string"}}}}}}}},
      });
      for (const char* tc : {"required", "auto"}) {
        auto res = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", bad_strict_tools},
            {"tool_choice", tc},
            {"temperature", 0},
        }.dump());
        const std::string msg =
            std::string("mistral5 strict unsupported schema rejected with 400 under tool_choice=") + tc;
        check(res.reply.status == 400, msg.c_str());
      }
    }

    // 2f-ii) tool_choice="auto" (and omitted) with strict:true installs lazy grammar triggered on [TOOL_CALLS]
    {
      auto captured_grammar_accepts = [&](const std::shared_ptr<const vx::spec::Grammar>& g,
                                          const std::string& text) -> bool {
        if (!g) return false;
        auto st = g->start();
        const auto ids = tok.encode(text, true);
        std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
        for (int32_t tid : ids) {
          g->allowed(st, allow);
          if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
          st = g->advance(st, tid);
        }
        g->allowed(st, allow);
        return allow[static_cast<size_t>(tok.data().eos)] != 0;
      };

      // Plain text reply succeeds without tool calls AND DecodeItem received the active lazy strict grammar
      backend.clear_grammar();
      {
        auto seq = tok.encode("Hello", false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_plain = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_plain.reply.status == 200, "mistral5 strict auto: plain text reply returns 200");
      const json j_plain = json::parse(res_plain.reply.body);
      check(!j_plain["choices"][0]["message"].contains("tool_calls") &&
                j_plain["choices"][0]["message"]["content"] == "Hello",
            "mistral5 strict auto: plain text reply preserves content without tool_calls");
      const auto g_auto = backend.grammar_copy();
      check(g_auto != nullptr, "mistral5 strict auto: DecodeItem receives non-null lazy grammar");
      check(captured_grammar_accepts(g_auto, "Hello"),
            "mistral5 strict auto: lazy grammar permits plain text before [TOOL_CALLS]");
      check(captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar accepts valid strict tool call");
      check(captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar permits [THINK] before valid strict tool call");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
            "mistral5 strict auto: lazy grammar rejects wrong argument type after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{}"),
            "mistral5 strict auto: lazy grammar rejects missing required field after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"bad\"}"),
            "mistral5 strict auto: lazy grammar rejects invalid strict tool call after [THINK]");

      // Valid tool call with omitted tool_choice returns 200 with exact schema-valid arguments
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_call = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_call.reply.status == 200, "mistral5 strict omitted tool_choice: valid tool call returns 200");
      const json j_call = json::parse(res_call.reply.body);
      check(j_call["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict omitted tool_choice: returns exact schema-valid arguments");

      // Combining response_format with strict tools under tool_choice="auto" now builds a composite union GBNF (v0.8.0),
      // while tool_choice="required" + response_format remains HTTP 400.
      {
        auto seq_j = tok.encode("{\"ok\":true}", true);
        seq_j.push_back(tok.data().eos);
        backend.inner.set_script(seq_j);
        auto res_rf = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"response_format", {{"type", "json_object"}}},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_rf.reply.status == 200, "mistral5 strict auto + response_format=json_object accepted with composite union GBNF");
        check(backend.inner.last_grammar != nullptr, "mistral5 composite union grammar attached");
        auto gr_accepts = [&](const std::string& s) {
          auto st = backend.inner.last_grammar->start();
          std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
          for (int32_t tid : tok.encode(s, true)) {
            backend.inner.last_grammar->allowed(st, allow);
            if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || !allow[static_cast<size_t>(tid)]) return false;
            st = backend.inner.last_grammar->advance(st, tid);
          }
          backend.inner.last_grammar->allowed(st, allow);
          return allow[static_cast<size_t>(tok.data().eos)] != 0;
        };
        check(gr_accepts("{\"ok\":true}"), "mistral5 composite union GBNF accepts valid JSON object");
        check(gr_accepts("[TOOL_CALLS]fn[ARGS]{\"x\":42}"), "mistral5 composite union GBNF accepts valid strict tool call");
        check(!gr_accepts("plain text not json"), "mistral5 composite union GBNF rejects plain text");
        check(!gr_accepts("[TOOL_CALLS]fn[ARGS]{\"x\":\"bad\"}"), "mistral5 composite union GBNF rejects schema-invalid tool call");

        auto res_rf_req = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"response_format", {{"type", "json_object"}}},
            {"temperature", 0},
        }.dump());
        check(res_rf_req.reply.status == 400, "mistral5 strict required + response_format=json_object still rejected with 400");
      }

      for (const char* tc : {"auto", "required"}) {
        auto res_stop = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", tc},
            {"stop", json::array({"}"})},
            {"temperature", 0},
        }.dump());
        check(res_stop.reply.status == 200, "P1-8: mistral5 strict tool_choice + stop sequence accepted cleanly (no hard 400)");
      }

      // Multi-token plain ASCII "[TOOL_CALLS]..." (WITHOUT single control token ID) must NOT be parsed as tool_calls
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ascii = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ascii.reply.status == 200, "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] returns 200");
        const json ja = json::parse(res_ascii.reply.body);
        check(!ja["choices"][0]["message"].contains("tool_calls") &&
                  ja["choices"][0]["finish_reason"] == "stop",
              "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] stays plain content without tool_calls");
      }

      // Truncated strict tool call (unclosed JSON, e.g. max_tokens) must NOT emit partial tool_calls (non-stream & stream)
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_tr = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr.reply.status == 200, "mistral5 strict auto: truncated call non-stream returns 200");
        const json jtr = json::parse(res_tr.reply.body);
        check(!jtr["choices"][0]["message"].contains("tool_calls") &&
                  jtr["choices"][0]["finish_reason"] != "tool_calls",
              "mistral5 strict auto: truncated JSON never finalizes as tool_calls (non-stream)");

        backend.inner.set_script(seq);
        auto res_tr_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr_s.stream != nullptr, "mistral5 strict auto: truncated call stream opens");
        bool saw_tc_delta = false;
        std::string fin_tr;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_tr_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) saw_tc_delta = true;
          if (!ch["finish_reason"].is_null()) fin_tr = ch["finish_reason"].get<std::string>();
        }
        check(!saw_tc_delta && fin_tr != "tool_calls",
              "mistral5 strict auto: truncated JSON never streams tool_calls delta or finish_reason=tool_calls");
      }

      // Complete strict auto tool call in streaming mode emits tool_calls delta + finish_reason="tool_calls"
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ok_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ok_s.stream != nullptr, "mistral5 strict auto: valid call stream opens");
        std::string streamed_args, fin_ok;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_ok_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                streamed_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) fin_ok = ch["finish_reason"].get<std::string>();
        }
        check(streamed_args == "{\"x\":42}" && fin_ok == "tool_calls",
              "mistral5 strict auto: valid streaming call emits complete arguments and finish_reason=tool_calls");
      }

      // v0.8.0: Qwen4 dialect supports lazy strict:true under tool_choice="auto" when <tool_call> trigger token exists,
      // and rejects with HTTP 400 when the trigger token is absent from vocabulary.
      static constexpr const char* kQwenTmpl =
          "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      vx::serve::Tokenizer qtok(make_test_vocab(kQwenTmpl));
      vx::serve::ChatTemplate qtmpl(kQwenTmpl, "", "<|im_end|>");
      auto qtrie = make_trie(qtok);
      ScriptedBackend qbackend(qtok.n_vocab(), qtok.data().eos);
      vx::serve::SchedConfig qsc;
      qsc.park_slots = 0;
      qsc.max_snapshots = 0;
      vx::serve::Scheduler qsched(qbackend, qsc);
      vx::serve::ApiConfig qac;
      qac.model_id = "qwen4-test";
      qac.reuse = false;
      vx::serve::Api qapi(qsched, qtok, &qtmpl, qtrie, qac);
      {
        auto q_auto_seq = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>", true);
        q_auto_seq.push_back(qtok.data().eos);
        qbackend.set_script(q_auto_seq);
        auto res_q = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_q.reply.status == 200, "qwen4 dialect supports lazy strict:true under tool_choice=auto (200)");
        const json jq = json::parse(res_q.reply.body);
        check(jq["choices"][0]["finish_reason"] == "tool_calls" &&
                  jq["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
              "qwen4 lazy strict auto parses schema-valid tool call");
      }
      {
        auto vd_notrig = make_test_vocab(kQwenTmpl);
        for (auto& t : vd_notrig.tokens) {
          if (t == "<tool_call>") t = "<unused_tc>";
        }
        vx::serve::Tokenizer nt_tok(std::move(vd_notrig));
        auto nt_trie = make_trie(nt_tok);
        ScriptedBackend nt_be(nt_tok.n_vocab(), nt_tok.data().eos);
        vx::serve::Scheduler nt_sc(nt_be, qsc);
        vx::serve::Api nt_api(nt_sc, nt_tok, &qtmpl, nt_trie, qac);
        auto res_nt = nt_api.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
        }.dump());
        check(res_nt.reply.status == 400, "strict:true under tool_choice=auto returns 400 when trigger token is missing");
        nt_sc.stop();
      }

      // Qwen4 strict required streaming must hold back deltas until complete call (no partial tool_calls on truncation)
      {
        auto q_trunc = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42", true);
        q_trunc.push_back(qtok.data().eos);
        qbackend.set_script(q_trunc);
        auto rq_ns = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ns.reply.status == 200, "qwen4 strict required truncated non-stream returns 200");
        const json jq_ns = json::parse(rq_ns.reply.body);
        check(!jq_ns["choices"][0]["message"].contains("tool_calls"),
              "qwen4 strict required truncated non-stream omits incomplete tool_calls");

        qbackend.set_script(q_trunc);
        auto rq_st = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_st.stream != nullptr, "qwen4 strict required truncated stream opens");
        bool q_saw_tc = false;
        std::string q_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_st.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) q_saw_tc = true;
          if (!ch["finish_reason"].is_null()) q_fin = ch["finish_reason"].get<std::string>();
        }
        check(!q_saw_tc && q_fin != "tool_calls",
              "qwen4 strict required truncated stream emits zero partial tool_calls deltas");

        auto q_ok = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>", true);
        q_ok.push_back(qtok.data().eos);
        qbackend.set_script(q_ok);
        auto rq_ok = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ok.stream != nullptr, "qwen4 strict required complete stream opens");
        std::string q_args, q_ok_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_ok.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                q_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) q_ok_fin = ch["finish_reason"].get<std::string>();
        }
        check(q_args == "{\"x\":42}" && q_ok_fin == "tool_calls",
              "qwen4 strict required complete stream emits full arguments and finish_reason=tool_calls");
      }
      qsched.stop();

      // Selecting a non-strict function B when sibling A is strict:true must allow stop sequences (no false 400)
      {
        const json mixed_tools = json::array({
            strict_tools[0],
            json{{"type", "function"},
                 {"function",
                  {{"name", "fn_non_strict"},
                   {"strict", false},
                   {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "string"}}}}}}}}}},
        });
        auto seq_b = tok.encode("[TOOL_CALLS]fn_non_strict[ARGS]{\"y\":\"ok\"}", true);
        seq_b.push_back(tok.data().eos);
        backend.inner.set_script(seq_b);
        auto res_b = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn_non_strict"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_b.reply.status == 200,
              "selecting non-strict function B with stop sequence succeeds even when sibling A is strict:true");

        auto res_a = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_a.reply.status == 200,
              "P1-8: selecting strict function A with stop sequence accepted cleanly (no hard 400)");
      }

      // Prefilled [THINK] + strict tool_choice="required": multi-token ASCII "[/THINK][TOOL_CALLS]..." must NOT exit reasoning
      {
        static constexpr const char* kPrefillThinkTmpl =
            "{{- bos_token }}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
            "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}[THINK]{% endif %}";
        vx::serve::Tokenizer ptok(make_mistral_test_vocab("tekken-num3", kPrefillThinkTmpl, true));
        vx::serve::ChatTemplate ptmpl(kPrefillThinkTmpl, "<s>", "</s>");
        auto ptrie = make_trie(ptok);
        ScriptedBackend pbackend(ptok.n_vocab(), ptok.data().eos);
        vx::serve::SchedConfig psc;
        psc.park_slots = 0;
        psc.max_snapshots = 0;
        vx::serve::Scheduler psched(pbackend, psc);
        vx::serve::ApiConfig pac;
        pac.model_id = "mistral5-think";
        pac.thinking_default = true;
        pac.reuse = false;
        vx::serve::Api papi(psched, ptok, &ptmpl, ptrie, pac);

        // Multi-token ASCII (parse_special=false) does NOT trigger think_end token ID -> stays in reasoning, zero tool_calls
        auto bad_seq = ptok.encode("[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        bad_seq.push_back(ptok.data().eos);
        pbackend.set_script(bad_seq);
        auto res_spoof = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_spoof.reply.status == 200, "prefilled [THINK] strict required ASCII spoof returns 200");
        const json jsp = json::parse(res_spoof.reply.body);
        check(!jsp["choices"][0]["message"].contains("tool_calls") &&
                  jsp["choices"][0]["finish_reason"] != "tool_calls",
              "prefilled [THINK] strict required ignores multi-token ASCII [/THINK] and registers zero tool_calls");

        // Real single control token [/THINK] triggers grammar + reasoning end -> valid strict tool call emitted
        auto good_seq = ptok.encode("thought[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        good_seq.push_back(ptok.data().eos);
        pbackend.set_script(good_seq);
        auto res_ok_th = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_ok_th.reply.status == 200, "prefilled [THINK] strict required real [/THINK] token returns 200");
        const json jok = json::parse(res_ok_th.reply.body);
        check(jok["choices"][0]["message"]["reasoning_content"] == "thought" &&
                  jok["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}" &&
                  jok["choices"][0]["finish_reason"] == "tool_calls",
              "prefilled [THINK] strict required real [/THINK] token parses reasoning + schema-valid tool_calls");
        psched.stop();
      }
    }
  }

  // 2g) AmpereXceed logprobs parity on Mistral 5 chat endpoint & HTTP 400 on vision image without vision backend
  {
    auto seq = tok.encode("Hello", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res_lp = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
        {"logprobs", true},
        {"top_logprobs", 2},
    }.dump());
    check(res_lp.reply.status == 200, "mistral5 chat with logprobs returns 200");
    const json jlp = json::parse(res_lp.reply.body);
    check(jlp["choices"][0].contains("logprobs") && jlp["choices"][0]["logprobs"]["content"].is_array() &&
              !jlp["choices"][0]["logprobs"]["content"].empty(),
          "mistral5 chat emits OpenAI logprobs payload cleanly");

    auto res_img = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"},
                                       {"content", json::array({json{{"type", "image_url"},
                                                                     {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}}})},
        {"temperature", 0},
    }.dump());
    check(res_img.reply.status == 400, "mistral5 chat rejects image_url cleanly with 400 when vision backend is absent");

    // Per-request vx_ko_en_penalty rejected with HTTP 400 when backend sets supports_ko_en_penalty=false
    backend.inner.bi.supports_ko_en_penalty = false;
    auto res_kp_force = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "force:3.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_force.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty='force:3.0' with 400");
    auto res_kp_num = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 1.5},
        {"temperature", 0},
    }.dump());
    check(res_kp_num.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty=1.5 with 400");
    auto res_kp_flag = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty_force", true},
        {"temperature", 0},
    }.dump());
    check(res_kp_flag.reply.status == 400, "mistral5 chat rejects vx_ko_en_penalty_force=true with 400");
    backend.inner.set_script(seq);
    auto res_kp_zero = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 0.0},
        {"temperature", 0},
    }.dump());
    check(res_kp_zero.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty=0.0");
    backend.inner.set_script(seq);
    auto res_kp_str0 = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "0.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_str0.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty='0.0'");
  }

  sched.stop();

  // 3) Reproducible mode batch invariance: stochastic (T > 0) requests stay on plain 1-token decode
  //    even when explicit --draft 1 is configured and concurrency exceeds max_rows.
  {
    struct InspectReproBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<int> max_seen_draft_nodes{0};
      explicit InspectReproBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (const auto& it : items) {
          int cur = max_seen_draft_nodes.load();
          while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
        }
        inner->decode(items);
      }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
    };
    struct CollectSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      std::vector<int32_t> tokens;
      bool on_tokens(const int32_t* t, size_t n) override {
        std::lock_guard lk(mu);
        tokens.insert(tokens.end(), t, t + n);
        return true;
      }
      void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };

    auto run_batch = [&](int n_req, int& max_draft_seen) -> std::vector<int32_t> {
      vx::serve::MockConfig mc;
      mc.n_vocab = 64;
      mc.eos = {1};
      mc.max_slots = 6;
      mc.max_context = 128;
      mc.max_rows = 4;
      mc.salt = 2026;
      InspectReproBackend rb(mc);
      vx::serve::SchedConfig rsc;
      rsc.reproducible = true;
      rsc.draft_explicit = true;
      rsc.policy.max_nodes = 1;
      rsc.policy.max_depth = 1;
      rsc.park_slots = 0;
      rsc.max_snapshots = 0;
      vx::serve::Scheduler rsched(rb, rsc);
      std::vector<std::shared_ptr<CollectSink>> sinks;
      for (int i = 0; i < n_req; ++i) {
        auto sk = std::make_shared<CollectSink>();
        vx::serve::GenRequest req;
        req.prompt = {5, 6, 7, 8};
        req.max_tokens = 12;
        req.draft_nodes = 1;
        req.sampler.temperature = 0.7f;
        req.seed = 3;
        req.reuse = false;
        req.sink = sk;
        sinks.push_back(sk);
        rsched.submit(std::move(req));
      }
      for (auto& sk : sinks) {
        sk->wait();
        check(sk->done, "reproducible stochastic batch: request completed");
      }
      max_draft_seen = rb.max_seen_draft_nodes.load();
      std::vector<int32_t> first_toks = sinks[0]->tokens;
      for (int i = 1; i < n_req; ++i) {
        check(sinks[i]->tokens == first_toks, "reproducible stochastic batch: all identical peers match bit-identically");
      }
      rsched.stop();
      return first_toks;
    };

    int d1 = -1, d5 = -1;
    const auto out_n1 = run_batch(1, d1);
    const auto out_n5 = run_batch(5, d5);
    check(d1 == 0 && d5 == 0,
          "reproducible stochastic batch: explicit --draft 1 stays on plain 1-token decode (max_nodes==0) for N=1 and N=5");
    check(out_n1 == out_n5 && !out_n1.empty(),
          "reproducible stochastic batch: N=1 and N=5 (max_rows=4, T=0.7, seed=3) produce bit-identical tokens");
  }
}

void test_configurable_http_limits() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "test-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  check(hc.write_timeout_s == 600 && hc.payload_max_mib == 64,
        "HttpConfig defaults preserve 600s write timeout and 64 MiB payload limit");
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.write_timeout_s = 1200;
  hc.payload_max_mib = 1;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());
  {
    auto ok = cli.Get("/");
    check(ok && ok->status == 200, "HttpServer starts and responds with custom write_timeout_s/payload_max_mib");
  }
  {
    std::string big_body(static_cast<size_t>(1u << 20) + 1024u, 'x');
    auto r = cli.Post("/v1/chat/completions", big_body, "application/json");
    check(r && r->status == 413, "HttpServer rejects request exceeding configured payload_max_mib (1 MiB) with 413");
  }
  svr.stop();
  sched.stop();
}

void test_v061_cross_audit_regressions() {
  // 1) [P1-A1] ProseTable::from_tokens recognizes Mistral 5 [THINK]/[/THINK] and JSON braces for FITQ models
  {
    const std::vector<std::string> toks = {"hello", "[THINK]", "[/THINK]", "{", "}", "world"};
    auto pt = vx::spec::ProseTable::from_tokens(
        toks.size(),
        [&](size_t i) -> std::string_view { return toks[i]; },
        [&](size_t i) -> bool { return i == 1 || i == 2; });
    check(pt != nullptr && pt->think_tag[1] == 1 && pt->think_tag[2] == 2 && pt->br[3] == 1 && pt->br[4] == -1,
          "v0.6.1 P1-A1: ProseTable::from_tokens classifies [THINK]/[/THINK] and JSON braces");
    vx::spec::ProseState ps(pt);
    ps.push(1);  // [THINK]
    check(ps.domain(false) == vx::spec::RelaxDomain::Reasoning &&
              vx::spec::domain_relax_threshold(ps.domain(false), 0.30f, 0.10f) == 0.f,
          "v0.6.1 P1-A1: inside [THINK] forces strictly lossless Reasoning domain (R=0)");
    ps.push(2);  // [/THINK]
    ps.push(3);  // {
    check(ps.domain(false) == vx::spec::RelaxDomain::Json &&
              vx::spec::domain_relax_threshold(ps.domain(false), 0.30f, 0.10f) == 0.f,
          "v0.6.1 P1-A1: inside JSON braces forces strictly lossless Json domain (R=0)");
  }

  // 2) [P1-A2] Lazy [TOOL_CALLS] GBNF stays dormant inside [THINK]...[/THINK] and activates only after [/THINK]
  {
    const std::vector<std::string> gtoks = {"<eos>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "{", "}", "\"", "a", ":", "1"};
    auto gtrie = vx::serve::build_vocab_trie(gtoks, {0, 1, 2, 3});
    vx::serve::GrammarSpec spec;
    spec.gbnf = "root ::= \"{\" \"\\\"a\\\"\" \":\" \"1\" \"}\"";
    spec.trigger = 3;         // [TOOL_CALLS]
    spec.think_open = 1;      // [THINK]
    spec.think_close = 2;     // [/THINK]
    spec.start_in_think = true;
    spec.end_tokens = {0};
    auto g = vx::serve::make_grammar(spec, gtrie);
    uint64_t st = g->start();
    // Emit [TOOL_CALLS] inside [THINK]: must stay waiting-in-think and still allow [/THINK]
    st = g->advance(st, 3);
    std::vector<uint8_t> mask;
    g->allowed(st, mask);
    check(mask.size() == gtoks.size() && mask[2] == 1 && mask[7] == 1,
          "v0.6.1 P1-A2: [TOOL_CALLS] inside [THINK] does not prematurely activate strict grammar");
    // Emit [/THINK], then [TOOL_CALLS]: now strict grammar activates and requires '{' (token 4)
    st = g->advance(st, 2);
    st = g->advance(st, 3);
    g->allowed(st, mask);
    check(mask.size() == gtoks.size() && mask[4] == 1 && mask[7] == 0,
          "v0.6.1 P1-A2: [TOOL_CALLS] after [/THINK] activates strict grammar");
  }

  // 3) [P1-A5 / P1-A7] tool_choice:"none" omits tools, empty arguments:"" replays cleanly, Ollama keeps tool_calls[].id
  {
    static constexpr const char* kTmpl =
        "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}"
        "{% if m.get('tool_calls') %}{% for tc in m['tool_calls'] %}[TC:{{ tc['id'] }}:{{ tc['function']['name'] }}:{{ tc['function']['arguments'] }}]{% endfor %}{% endif %}\n"
        "{% endfor %}{% if tools %}TOOLS_PRESENT{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "m-test";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 3a) tool_choice: "none" must not inject tools into the rendered template
    const std::string req_none =
        R"({"model":"m-test","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"none","max_tokens":2,"temperature":0})";
    auto r_none = api.chat(req_none);
    check(!r_none.stream && r_none.reply.status == 200, "v0.6.1 P1-A5: tool_choice=none returns 200");
    const std::string rendered_none = tok.decode(backend.last_prompt);
    check(rendered_none.find("TOOLS_PRESENT") == std::string::npos,
          "v0.6.1 P1-A5: tool_choice=none suppresses tool definitions in rendered prompt");

    // 3b) Assistant message with empty string arguments "" is accepted (normalized to "{}")
    const std::string req_empty_args =
        R"({"model":"m-test","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_custom_42","type":"function","function":{"name":"ping","arguments":""}}]},{"role":"tool","tool_call_id":"call_custom_42","content":"ok"}],"max_tokens":2,"temperature":0})";
    auto r_ea = api.chat(req_empty_args);
    check(!r_ea.stream && r_ea.reply.status == 200,
          "v0.6.1 P1-A7: multi-turn assistant tool_call with empty arguments string succeeds");

    // 3c) Ollama chat preserves existing tool_calls[].id on multi-turn replay
    const std::string req_oll =
        R"({"model":"m-test","stream":false,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"orig_id_99","function":{"name":"ping","arguments":{}}}]},{"role":"tool","tool_call_id":"orig_id_99","content":"ok"}]})";
    auto r_oll = vx::serve::ollama_chat(api, req_oll, "m-test");
    check(!r_oll.stream && r_oll.reply.status == 200, "v0.6.1 P1-A7: Ollama multi-turn with tool_calls[].id returns 200");
    const std::string rendered_oll = tok.decode(backend.last_prompt);
    check(rendered_oll.find("orig_id_99") != std::string::npos,
          "v0.6.1 P1-A7: Ollama chat preserves existing tool_calls[].id instead of overwriting with call_0");

    // 3d) [P0-4] HttpServer::begin_shutdown + JSON-escaped swap exception
    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    vx::serve::HttpServer svr(api, hc);
    svr.set_swap_handler([](const std::string&, std::function<void(vx::serve::Api*)>) -> vx::serve::HttpReply {
      throw std::runtime_error("quoted \"err\"\nline2");
    });
    svr.start();
    httplib::Client cli("127.0.0.1", svr.port());
    auto r_sw_err = cli.Post("/v1/models/swap", R"({"model":"x"})", "application/json");
    check(r_sw_err && r_sw_err->status == 500, "v0.6.1 P0-4/P1-C7: swap throw returns 500");
    bool valid_err_json = false;
    try {
      const json ej = json::parse(r_sw_err->body);
      valid_err_json = ej.contains("error") && ej["error"]["message"].get<std::string>().find("quoted \"err\"") != std::string::npos;
    } catch (...) {}
    check(valid_err_json, "v0.6.1 P0-4/P1-C7: swap exception message is properly JSON-escaped");
    svr.begin_shutdown([&]() { sched.stop(); });
    svr.stop();
  }

  // 4) [P1-C8] Sampler O(W) penalties with penalty_last_n=-1 & restrict_to zero-mass guard (no NaN)
  {
    vx::spec::SamplerConfig sc;
    sc.repeat_penalty = 1.25f;
    sc.presence_penalty = 0.2f;
    sc.frequency_penalty = 0.1f;
    sc.penalty_last_n = -1;
    sc.dry_multiplier = 0.8f;
    sc.dry_base = 1.75f;
    sc.dry_allowed_length = 2;
    vx::spec::SamplerState st;
    st.base = std::make_shared<std::vector<int32_t>>();
    st.base->reserve(4096);
    for (int i = 0; i < 4096; ++i) st.base->push_back(i % 256);
    st.nbase = st.base->size();
    std::vector<float> z(512, 2.0f);
    vx::spec::apply_mask_and_penalties(z, sc, st);
    // Token 0 appears 16 times in [0..4095]: 2.0/1.25 - 16*0.1 - 0.2 = -0.2 (plus DRY if suffix repeats)
    check(std::isfinite(z[0]) && z[0] < z[300] && std::fabs(z[300] - 2.0f) < 1e-6f,
          "v0.6.1 P1-C8: O(W) repeat/frequency/presence/DRY penalties compute finite exact deltas");

    vx::spec::Dist d;
    d.tok = {1, 2};
    d.p = {0.5, 0.5};
    std::vector<uint8_t> keep(10, 0);
    const vx::spec::Dist empty_r = vx::spec::restrict_to(d, keep);
    check(empty_r.empty(), "v0.6.1 P1-C8: restrict_to with zero kept mass returns empty Dist without NaN");
  }

  // 5) [Codex R1-P1 #2] XML tool-call parser preserves inner `</function>` / `</tool_call>` payloads
  //    in non-streaming, chunked SSE streaming, non-string JSON params, and strict mode, while still
  //    recovering genuine missing `</parameter>` at EOF or before a subsequent `<tool_call>`.
  {
    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-xml-test";
    ac.thinking_default = false;
    ac.reuse = false;
    ac.share_system_prompt = false;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json tools = json::array({json{
        {"type", "function"},
        {"function",
         {{"name", "write_file"},
          {"description", "Write a file"},
          {"parameters",
           {{"type", "object"},
            {"properties",
             {{"body", {{"type", "string"}}},
              {"path", {{"type", "string"}}},
              {"meta", {{"type", "object"}}},
              {"count", {{"type", "integer"}}}}},
            {"required", json::array({"body"})}}}}}}});

    // 5a) Valid XML containing inner `<function>run</function>` followed by another parameter (non-streaming + SSE streaming)
    const std::string xml_with_fn =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\n<root><function>run</function></root>\n</parameter>\n"
        "<parameter=path>\na.xml\n</parameter>\n"
        "<parameter=meta>\n{\"xml\":\"<function>run</function>\"}\n</parameter>\n"
        "</function>\n</tool_call>";
    auto toks_5a = tok.encode(xml_with_fn, true);
    toks_5a.push_back(tok.data().eos);

    const json req_ns = {
        {"model", "qwen4-xml-test"},
        {"messages", json::array({json{{"role", "user"}, {"content", "write xml"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", false},
    };
    backend.set_script(toks_5a);
    auto res_ns = api.chat(req_ns.dump());
    check(res_ns.reply.status == 200, "R1-P1 #2: non-stream XML with inner </function> status 200");
    const json j_ns = json::parse(res_ns.reply.body);
    check(j_ns["choices"][0]["finish_reason"] == "tool_calls", "R1-P1 #2: non-stream finish_reason tool_calls");
    const json args_ns = json::parse(j_ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_ns["body"] == "<root><function>run</function></root>",
          "R1-P1 #2: non-stream preserves inner </function> inside string parameter");
    check(args_ns["path"] == "a.xml", "R1-P1 #2: non-stream preserves subsequent parameter after inner </function>");
    check(args_ns["meta"]["xml"] == "<function>run</function>",
          "R1-P1 #2: non-stream preserves inner </function> inside non-string JSON parameter");

    // 1-byte-per-token incremental SSE streaming check (make_test_vocab tokenizes byte-by-byte)
    backend.set_script(toks_5a);
    json req_st = req_ns;
    req_st["stream"] = true;
    auto res_st = api.chat(req_st.dump());
    check(res_st.stream != nullptr, "R1-P1 #2: stream returns EventQueue");
    std::string st_args;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!res_st.stream->pop(ev, 5000, to)) { check(!to, "R1-P1 #2: stream timed out"); break; }
      if (ev == "[DONE]") break;
      const json c = json::parse(ev);
      if (!c.contains("choices") || c["choices"].empty()) continue;
      const json& dl = c["choices"][0]["delta"];
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
        const json& fn = dl["tool_calls"][0]["function"];
        if (fn.contains("arguments") && fn["arguments"].is_string()) st_args += fn["arguments"].get<std::string>();
      }
    }
    const json args_st = json::parse(st_args);
    check(args_st == args_ns, "R1-P1 #2: byte-chunked SSE streaming matches non-streaming XML payload identically");

    // 5b) Nested `<tool_call><function=a></function></tool_call>` inside `<parameter=body>...</parameter>`
    const std::string xml_nested_tc =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\nExample:\n<tool_call><function=a></function></tool_call>\nEnd.\n</parameter>\n"
        "</function>\n</tool_call>";
    auto toks_5b = tok.encode(xml_nested_tc, true);
    toks_5b.push_back(tok.data().eos);
    backend.set_script(toks_5b);
    auto res_5b = api.chat(req_ns.dump());
    check(res_5b.reply.status == 200, "R1-P1 #2: nested <tool_call>...</tool_call> inside param status 200");
    const json args_5b = json::parse(
        json::parse(res_5b.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5b["body"] == "Example:\n<tool_call><function=a></function></tool_call>\nEnd.",
          "R1-P1 #2: nested </function></tool_call> inside valid parameter preserved verbatim");

    // 5c) Missing `</parameter>` before `</function></tool_call>` at EOS recovers cleanly in non-strict mode
    const std::string xml_missing_close =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=body>\nhello world\n</function>\n</tool_call>";
    auto toks_5c = tok.encode(xml_missing_close, true);
    toks_5c.push_back(tok.data().eos);
    backend.set_script(toks_5c);
    auto res_5c = api.chat(req_ns.dump());
    check(res_5c.reply.status == 200, "R1-P1 #2: missing </parameter> at EOS status 200");
    const json args_5c = json::parse(
        json::parse(res_5c.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5c["body"] == "hello world", "R1-P1 #2: missing </parameter> at EOS strips trailing </function></tool_call>");

    // 5d) Missing `</parameter>` between two consecutive tool calls recovers BOTH calls cleanly
    const std::string xml_two_calls =
        "<tool_call>\n<function=write_file>\n<parameter=body>\nfirst\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=write_file>\n<parameter=body>\nsecond\n</parameter>\n</function>\n</tool_call>";
    auto toks_5d = tok.encode(xml_two_calls, true);
    toks_5d.push_back(tok.data().eos);
    backend.set_script(toks_5d);
    auto res_5d = api.chat(req_ns.dump());
    const json tcs_5d = json::parse(res_5d.reply.body)["choices"][0]["message"]["tool_calls"];
    check(tcs_5d.is_array() && tcs_5d.size() == 2 &&
              json::parse(tcs_5d[0]["function"]["arguments"].get<std::string>())["body"] == "first" &&
              json::parse(tcs_5d[1]["function"]["arguments"].get<std::string>())["body"] == "second",
          "R1-P1 #2: missing </parameter> before next <tool_call> recovers both calls cleanly");

    // 5e) Strict mode preserves inner </function> when </parameter> is present, and drops missing </parameter>
    json strict_tools = tools;
    strict_tools[0]["function"]["strict"] = true;
    json req_strict = req_ns;
    req_strict["tools"] = strict_tools;
    req_strict["tool_choice"] = "required";
    backend.set_script(toks_5a);
    auto res_5e_ok = api.chat(req_strict.dump());
    check(res_5e_ok.reply.status == 200, "R1-P1 #2: strict tool mode valid XML status 200");
    const json args_5e = json::parse(
        json::parse(res_5e_ok.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5e["body"] == "<root><function>run</function></root>",
          "R1-P1 #2: strict tool mode preserves inner </function> inside valid </parameter>");

    backend.set_script(toks_5c);
    auto res_5e_drop = api.chat(req_strict.dump());
    check(res_5e_drop.reply.status == 200, "R1-P1 #2: strict missing </parameter> returns 200 without crashing");
    const json j_5e_drop = json::parse(res_5e_drop.reply.body);
    check(!j_5e_drop["choices"][0]["message"].contains("tool_calls") &&
              j_5e_drop["choices"][0]["finish_reason"] != "tool_calls",
          "R1-P1 #2: strict mode drops tool call with missing </parameter> instead of recovering");

    // 5f) Non-string parameter with missing </parameter> at EOS recovers cleanly in non-strict mode
    const std::string xml_nonstring_eof =
        "<tool_call>\n<function=write_file>\n<parameter=count>\n7\n</function>\n</tool_call>";
    auto toks_5f = tok.encode(xml_nonstring_eof, true);
    toks_5f.push_back(tok.data().eos);
    backend.set_script(toks_5f);
    auto res_5f = api.chat(req_ns.dump());
    const json args_5f = json::parse(
        json::parse(res_5f.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
    check(args_5f["count"] == 7, "R1-P1 #2: non-string parameter with missing </parameter> recovers cleanly at EOS");

    sched.stop();
  }

  // 6) [Codex R1-P1 #3] Plain-text requests with identical system prompt populate shared_prefix & reuse snapshots
  {
    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.salt = 0x6103ULL;
    auto backend = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.radix_cache = false;
    sc.park_slots = 0;
    sc.max_snapshots = 4;
    sc.min_reuse_tokens = 4;
    vx::serve::Scheduler sched(*backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "plain-reuse-test";
    ac.thinking_default = false;
    ac.reuse = true;
    ac.share_system_prompt = true;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const std::string sys_text = "You are a concise system assistant following fixed policy rules.";
    const std::string r1_body = json{
        {"model", "plain-reuse-test"},
        {"messages", json::array({json{{"role", "system"}, {"content", sys_text}},
                                  json{{"role", "user"}, {"content", "alpha question"}}})},
        {"max_tokens", 2},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    const std::string r2_body = json{
        {"model", "plain-reuse-test"},
        {"messages", json::array({json{{"role", "system"}, {"content", sys_text}},
                                  json{{"role", "user"}, {"content", "beta completely different"}}})},
        {"max_tokens", 2},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto r1 = api.chat(r1_body);
    check(r1.reply.status == 200, "R1-P1 #3: first plain-text chat succeeds");
    check(sched.stats().snapshots >= 1,
          "R1-P1 #3: first plain-text request snapshots shared system prompt (img_pfx empty regression)");
    auto r2 = api.chat(r2_body);
    check(r2.reply.status == 200, "R1-P1 #3: second plain-text chat succeeds");
    check(r2.reused_tokens && r2.reused_tokens->load() > 0,
          "R1-P1 #3: second plain-text request reuses shared system prompt tokens");
    sched.stop();
  }

  // 7) [Codex R1-P1 #4 & #5] validate_swap_path accepts FITQ model directories & enforces --swap-dir containment
  {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "vx_test_v061_swap_path";
    const fs::path root = base / "allowed";
    const fs::path outside = base / "outside";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(root / "fitq_ok", ec);
    fs::create_directories(root / "fitq_empty", ec);
    fs::create_directories(root / "fitq_two", ec);
    fs::create_directories(root / "dflash_ok", ec);
    fs::create_directories(root / "dflash_incomplete", ec);
    fs::create_directories(outside / "fitq_out", ec);
    fs::create_directories(outside / "dflash_out", ec);

    auto touch = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      f << "FITQ";
    };
    touch(root / "model.gguf");
    touch(root / "fitq_ok" / "model.fitq");
    touch(root / "fitq_two" / "a.fitq");
    touch(root / "fitq_two" / "b.fitq");
    touch(root / "dflash_ok" / "config.json");
    touch(root / "dflash_ok" / "model.safetensors");
    touch(root / "dflash_incomplete" / "config.json");
    touch(outside / "escape.gguf");
    touch(outside / "fitq_out" / "model.fitq");
    touch(outside / "dflash_out" / "config.json");
    touch(outside / "dflash_out" / "model.safetensors");

    std::string err;
    check(vx::serve::validate_swap_path((root / "model.gguf").string(), "model", root, true, true, err),
          "R1-P1 #4: regular GGUF inside --swap-dir accepted");
    check(vx::serve::validate_swap_path((root / "fitq_ok").string(), "model", root, true, true, err),
          "R1-P1 #4: FITQ model directory inside --swap-dir accepted for model");
    check(vx::serve::validate_swap_path((root / "fitq_ok").string(), "model", {}, true, true, err),
          "R1-P1 #4: FITQ model directory accepted without --swap-dir");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "lora", root, true, false, err),
          "R1-P1 #4: FITQ directory rejected for lora (regular file only)");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "drafter", {}, true, false, err),
          "R1-P1 #4: FITQ directory rejected for drafter (regular file only)");
    check(!vx::serve::validate_swap_path((root / "fitq_empty").string(), "model", root, true, true, err),
          "R1-P1 #4: empty directory rejected for model");
    check(!vx::serve::validate_swap_path((root / "fitq_two").string(), "model", root, true, true, err),
          "R1-P1 #4: ambiguous 2-.fitq directory rejected for model");
    check(!vx::serve::validate_swap_path((outside / "escape.gguf").string(), "model", root, true, true, err) &&
              err.find("escapes") != std::string::npos,
          "R1-P1 #5: outside GGUF rejected by --swap-dir");
    check(!vx::serve::validate_swap_path((outside / "fitq_out").string(), "model", root, true, true, err) &&
              err.find("escapes") != std::string::npos,
          "R1-P1 #5: outside FITQ directory rejected by --swap-dir");
    // [Codex R2 P1-4] Official HF SafeTensors DFlash directory swap validation + --swap-dir containment
    check(vx::serve::validate_swap_path((root / "dflash_ok").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: HF SafeTensors DFlash directory inside --swap-dir accepted for drafter");
    check(vx::serve::validate_swap_path((root / "dflash_ok").string(), "drafter", {}, true, false, err, true),
          "R2-P1 #4: HF SafeTensors DFlash directory accepted for drafter without --swap-dir");
    check(!vx::serve::validate_swap_path((root / "dflash_incomplete").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: directory missing model.safetensors rejected for drafter");
    check(!vx::serve::validate_swap_path((root / "fitq_ok").string(), "drafter", root, true, false, err, true),
          "R2-P1 #4: FITQ directory without config.json+model.safetensors rejected for drafter");
    check(!vx::serve::validate_swap_path((outside / "dflash_out").string(), "drafter", root, true, false, err, true) &&
              err.find("escapes") != std::string::npos,
          "R2-P1 #4: outside HF SafeTensors DFlash directory rejected by --swap-dir");

    fs::remove_all(base, ec);
  }

  // 8) [Codex R1-P1 #6] publish(nullptr) drains in-flight POST /v1/lora before swap snapshots prev_lora
  {
    struct SlowLoraBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<float> scale{1.0f};
      std::mutex gate_mu;
      std::condition_variable gate_cv;
      bool lora_entered = false;
      bool allow_lora_finish = false;
      explicit SlowLoraBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
      std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
        return {vx::serve::LoraAdapterState{"a0", "", scale.load(), 16.0f, 4}};
      }
      std::string lora_json() const override { return R"({"adapters":[{"index":0,"name":"a0"}]})"; }
      bool set_lora_scale(const std::string& id, float s) override {
        if (id != "0" && id != "a0") return false;
        {
          std::unique_lock lk(gate_mu);
          lora_entered = true;
          gate_cv.notify_all();
          gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return allow_lora_finish; });
        }
        scale.store(s);
        return true;
      }
    };

    static constexpr const char* kTmpl =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 2;
    mc.max_context = 128;
    mc.max_rows = 2;
    mc.salt = 0x6106ULL;
    SlowLoraBackend backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "lora-race-test";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    vx::serve::HttpServer svr(api, hc);
    float snap_after_drain = -1.f;
    svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      publish(nullptr);
      const auto st = sched.lora_adapters_state();
      if (!st.empty()) snap_after_drain = st[0].scale;
      publish(&api);
      return vx::serve::HttpReply{500, "application/json", R"({"error":{"message":"simulated rollback"}})"};
    });
    svr.start();

    std::atomic<int> lora_status{0};
    std::thread t_lora([&] {
      httplib::Client c("127.0.0.1", svr.port());
      auto r = c.Post("/v1/lora", R"({"name":"a0","scale":0.5})", "application/json");
      if (r) lora_status.store(r->status);
    });
    {
      std::unique_lock lk(backend.gate_mu);
      backend.gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return backend.lora_entered; });
    }
    std::atomic<int> swap_status{0};
    std::thread t_swap([&] {
      httplib::Client c("127.0.0.1", svr.port());
      auto r = c.Post("/v1/models/swap", R"({"model":"x"})", "application/json");
      if (r) swap_status.store(r->status);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    {
      std::lock_guard lk(backend.gate_mu);
      backend.allow_lora_finish = true;
      backend.gate_cv.notify_all();
    }
    t_lora.join();
    t_swap.join();
    check(lora_status.load() == 200 && swap_status.load() == 500,
          "R1-P1 #6: concurrent POST /v1/lora (200) and failing swap (500) both complete");
    check(std::fabs(snap_after_drain - 0.5f) < 1e-5f,
          "R1-P1 #6: prev_lora snapshot after publish(nullptr) observes completed POST /v1/lora scale 0.5");

    svr.stop();
    sched.stop();
  }
}

void test_v070_gemma4_spm_and_serve_protocol() {
  static constexpr const char* kG4Tmpl =
      "{{- bos_token }}"
      "{% for message in messages %}"
      "<|turn>{{ message['role'] }}\n{{ message['content'] }}<turn|>\n"
      "{% endfor %}"
      "{% if add_generation_prompt %}<|turn>model\n{% endif %}";

  auto make_g4_vocab = [&](bool use_scores_only) {
    vx::serve::VocabData vd;
    vd.model = "llama";
    vd.pre = "gemma4";
    vd.add_bos = true;
    vd.add_space_prefix = false;  // Gemma 4 uses prepend_scheme="never" (▁ only for actual spaces)
    auto add_tok = [&](std::string s, vx::serve::TokenType tp, float score = -10.0f) -> int32_t {
      const int32_t id = static_cast<int32_t>(vd.tokens.size());
      vd.tokens.push_back(std::move(s));
      vd.types.push_back(tp);
      vd.scores.push_back(score);
      return id;
    };
    vd.pad = add_tok("<pad>", vx::serve::kTokControl);
    vd.eos = add_tok("<eos>", vx::serve::kTokControl);
    vd.bos = add_tok("<bos>", vx::serve::kTokControl);
    (void)add_tok("<unk>", vx::serve::kTokUnknown);
    (void)add_tok("<|turn>", vx::serve::kTokControl);
    (void)add_tok("<turn|>", vx::serve::kTokControl);
    (void)add_tok("<|channel>", vx::serve::kTokControl);
    (void)add_tok("<channel|>", vx::serve::kTokControl);
    (void)add_tok("<|tool_call>", vx::serve::kTokControl);
    (void)add_tok("<tool_call|>", vx::serve::kTokControl);
    (void)add_tok("<|tool_response>", vx::serve::kTokControl);
    (void)add_tok("<|\"|>", vx::serve::kTokControl);
    // 256 hex byte fallback tokens <0x00>..<0xFF>
    for (int b = 0; b < 256; ++b) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      (void)add_tok(buf, vx::serve::kTokByte, -100.0f);
    }
    // Metaspace ▁ (E2 96 81) and printable ASCII chars
    const std::string meta = "\xE2\x96\x81";
    (void)add_tok(meta, vx::serve::kTokNormal, -5.0f);
    for (int c = 0x21; c <= 0x7E; ++c) {
      (void)add_tok(std::string(1, static_cast<char>(c)), vx::serve::kTokNormal, -5.0f);
    }
    (void)add_tok("\n", vx::serve::kTokNormal, -5.0f);
    // Merged SPM pieces
    (void)add_tok("he", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("ll", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("hell", vx::serve::kTokNormal, -1.5f);
    (void)add_tok("hello", vx::serve::kTokNormal, -1.0f);
    (void)add_tok(meta + "world", vx::serve::kTokNormal, -1.0f);
    (void)add_tok("th", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("ou", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("gh", vx::serve::kTokNormal, -2.0f);
    (void)add_tok("thou", vx::serve::kTokNormal, -1.5f);
    (void)add_tok("though", vx::serve::kTokNormal, -1.2f);
    (void)add_tok("thought", vx::serve::kTokNormal, -1.0f);
    if (!use_scores_only) {
      vd.merges = {
          "h e",
          "l l",
          "he ll",
          "hell o",
          "t h",
          "o u",
          "g h",
          "th ou",
          "thou gh",
          "though t",
      };
      vd.scores.clear();
    }
    vd.chat_template = kG4Tmpl;
    return vd;
  };

  // 1) SPM-BPE merges round-trip (ASCII + metaspace + <0xNN> Korean UTF-8 byte fallback + special tokens)
  {
    vx::serve::Tokenizer tok(make_g4_vocab(false));
    const std::string ko_s = "hello \xED\x95\x9C\xEA\xB8\x80!";
    const auto ids = tok.encode(ko_s, false);
    check(!ids.empty(), "gemma4 SPM encodes ASCII + Korean UTF-8 byte fallback");
    check(tok.decode(ids) == ko_s, "gemma4 SPM round-trips ASCII + Korean UTF-8 exactly");

    // add_space_prefix must apply ONLY at segment 0, never after special tokens (<|turn>model\n)
    const std::string sp_s = "<|turn>model\nhello<turn|>";
    const auto sp_ids = tok.encode(sp_s, true);
    check(tok.decode(sp_ids) == sp_s,
          "gemma4 SPM preserves special tokens without injecting stray leading spaces after <|turn>");

    // ProseTable::from_tokens recognizes <|channel> / <channel|> as lossless Reasoning markers
    const auto pt = vx::spec::ProseTable::from_tokens(
        static_cast<size_t>(tok.n_vocab()),
        [&](size_t i) -> std::string_view { return tok.token_bytes(static_cast<int32_t>(i)); },
        [&](size_t i) -> bool { return tok.is_special(static_cast<int32_t>(i)); });
    const int32_t ch_open_id = tok.find("<|channel>");
    const int32_t ch_close_id = tok.find("<channel|>");
    check(pt && ch_open_id >= 0 && ch_close_id >= 0 &&
              pt->think_tag[static_cast<size_t>(ch_open_id)] == 1 &&
              pt->think_tag[static_cast<size_t>(ch_close_id)] == 2,
          "gemma4 ProseTable::from_tokens detects <|channel> and <channel|> reasoning delimiters");
  }

  // 2) Scores-only SPM fallback when tokenizer.ggml.merges is absent
  {
    vx::serve::Tokenizer tok(make_g4_vocab(true));
    const auto ids = tok.encode("hello", false);
    check(tok.decode(ids) == "hello", "gemma4 scores-only SPM encodes and decodes cleanly");
  }

  // 3) HF tokenizer.json loader for Gemma 4 Metaspace + BPE + added_tokens
  {
    namespace fs = std::filesystem;
    const fs::path tj_p = fs::temp_directory_path() / "vx_test_g4_tokenizer.json";
    {
      std::ofstream f(tj_p, std::ios::binary | std::ios::trunc);
      f << R"({
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "added_tokens": [
          {"id": 0, "content": "<pad>", "special": true},
          {"id": 1, "content": "<eos>", "special": true},
          {"id": 2, "content": "<bos>", "special": true},
          {"id": 4, "content": "<turn|>", "special": true}
        ],
        "model": {
          "type": "BPE",
          "vocab": {
            "<pad>": 0, "<eos>": 1, "<bos>": 2, "\u2581": 3, "<turn|>": 4,
            "h": 5, "i": 6, "\u2581h": 7, "\u2581hi": 8
          },
          "merges": [["\u2581", "h"], ["\u2581h", "i"]]
        }
      })";
    }
    const auto vd = vx::serve::load_vocab_hf_tokenizer_json(tj_p);
    check(vd.pre == "gemma4" && vd.bos == 2 && vd.eos == 1 && vd.tokens.size() == 9 && vd.merges.size() == 2,
          "load_vocab_hf_tokenizer_json parses Gemma 4 Metaspace BPE & added_tokens");
    vx::serve::Tokenizer htok(vd);
    const auto ids = htok.encode("hi", false);
    check(ids.size() == 1 && ids[0] == 8 && htok.decode(ids) == " hi",
          "HF tokenizer.json Metaspace prepend_scheme=always encodes 'hi' to single ▁hi token 8");
    const auto after_sp = htok.encode("<turn|>hi", true);
    check(after_sp.size() == 3 && after_sp[0] == 4 && htok.decode(after_sp) == "<turn|>hi",
          "HF tokenizer.json add_space_prefix applies only at segment 0, never after special tokens");
    std::error_code ec;
    fs::remove(tj_p, ec);
  }

  // 4) OpenAI Gemma 4 Serving Dialect: <|channel>thought\n...<channel|> + <|tool_call>call:NAME{...}<tool_call|>
  {
    vx::serve::Tokenizer tok(make_g4_vocab(false));
    vx::serve::ChatTemplate tmpl(kG4Tmpl, "<bos>", "<turn|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), 5);  // <turn|> = id 5
    const int32_t g4_tr_eos = tok.find("<|tool_response>");
    check(g4_tr_eos >= 0, "gemma4 test vocab contains <|tool_response>");
    backend.bi.eos = {tok.data().eos, 5, g4_tr_eos};
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "gemma4-26b-a4b";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "get_weather"},
               {"description", "Weather lookup"},
               {"parameters",
                {{"type", "object"},
                 {"properties",
                  {{"city", {{"type", "string"}}},
                   {"days", {{"type", "integer"}}},
                   {"metric", {{"type", "boolean"}}},
                   {"tags", {{"type", "array"}}},
                   {"meta", {{"type", "object"}}}}},
                 {"required", {"city"}}}}}}},
    });

    const std::string scripted =
        "<|channel>thought\nplan step 1<channel|>Checking!\n"
        "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,metric:true,"
        "tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],meta:{unit:<|\"|>C<|\"|>}}<tool_call|>";
    auto script_toks = tok.encode(scripted, true);
    script_toks.push_back(5);  // <turn|>

    // 4a. Non-streaming thinking + Gemma 4 DSL tool call
    backend.set_script(script_toks);
    const json req_ns = {
        {"model", "gemma4-26b-a4b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Seoul weather?"}}})},
        {"tools", tools},
        {"tool_choice", "auto"},
        {"temperature", 0},
        {"stream", false},
    };
    auto res_ns = api.chat(req_ns.dump());
    check(res_ns.reply.status == 200, "gemma4 non-stream chat returns 200");
    const json j_ns = json::parse(res_ns.reply.body);
    check(j_ns["choices"][0]["finish_reason"] == "tool_calls", "gemma4 non-stream finish_reason=tool_calls");
    check(j_ns["choices"][0]["message"]["reasoning_content"] == "plan step 1",
          "gemma4 non-stream extracts <|channel>thought\\n...<channel|> into reasoning_content");
    check(j_ns["choices"][0]["message"]["content"] == "Checking!",
          "gemma4 non-stream extracts visible content cleanly");
    const json& tc0 = j_ns["choices"][0]["message"]["tool_calls"][0];
    check(tc0["function"]["name"] == "get_weather", "gemma4 non-stream parses tool function name");
    const json args0 = json::parse(tc0["function"]["arguments"].get<std::string>());
    check(args0["city"] == "Seoul" && args0["days"] == 3 && args0["metric"] == true &&
              args0["tags"].size() == 2 && args0["tags"][0] == "a" && args0["tags"][1] == "b" &&
              args0["meta"]["unit"] == "C",
          "gemma4 non-stream parses nested strings, numbers, bools, arrays, and objects from call:NAME{...}");

    // 4b. Token-by-token SSE streaming parity
    backend.set_script(script_toks);
    json req_st = req_ns;
    req_st["stream"] = true;
    auto res_st = api.chat(req_st.dump());
    check(res_st.stream != nullptr, "gemma4 stream opens EventQueue");
    std::string st_reason, st_content, st_name, st_args, st_fin;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!res_st.stream->pop(ev, 5000, to)) { check(!to, "gemma4 stream timed out"); break; }
      if (ev == "[DONE]") break;
      const json c = json::parse(ev);
      if (!c.contains("choices") || c["choices"].empty()) continue;
      const json& ch = c["choices"][0];
      const json& dl = ch["delta"];
      if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string())
        st_reason += dl["reasoning_content"].get<std::string>();
      if (dl.contains("content") && dl["content"].is_string())
        st_content += dl["content"].get<std::string>();
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
        const json& fn = dl["tool_calls"][0]["function"];
        if (fn.contains("name") && fn["name"].is_string()) st_name += fn["name"].get<std::string>();
        if (fn.contains("arguments") && fn["arguments"].is_string()) st_args += fn["arguments"].get<std::string>();
      }
      if (!ch["finish_reason"].is_null()) st_fin = ch["finish_reason"].get<std::string>();
    }
    check(st_reason == "plan step 1" && st_name == "get_weather" && st_fin == "tool_calls" &&
              json::parse(st_args) == args0,
          "gemma4 SSE streaming matches non-streaming reasoning + tool_calls identically");

    // 4c. reasoning_budget_tokens closes <|channel>thought automatically with <channel|>
    auto long_think = tok.encode("<|channel>thought\nabcdefghijklmnopqrstuvwxyz", true);
    long_think.push_back(5);
    backend.set_script(long_think);
    json req_bud = {
        {"model", "gemma4-26b-a4b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
        {"reasoning_budget_tokens", 4},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stream", false},
    };
    auto res_bud = api.chat(req_bud.dump());
    check(res_bud.reply.status == 200, "gemma4 reasoning_budget_tokens request returns 200");
    const json j_bud = json::parse(res_bud.reply.body);
    check(j_bud["choices"][0]["message"].contains("reasoning_content") &&
              j_bud["choices"][0]["message"]["reasoning_content"] == "ab" &&
              j_bud["choices"][0]["message"]["content"].is_string() &&
              !j_bud["choices"][0]["message"]["content"].get<std::string>().empty(),
          "gemma4 reasoning_budget_tokens injects <channel|> and transitions to visible content");

    // 4d. Even reasoning_budget_tokens=1 preserves the "thought" channel header before injecting <channel|>
    backend.set_script(long_think);
    req_bud["reasoning_budget_tokens"] = 1;
    auto res_bud1 = api.chat(req_bud.dump());
    check(res_bud1.reply.status == 200, "gemma4 reasoning_budget_tokens=1 returns 200");
    const json j_bud1 = json::parse(res_bud1.reply.body);
    check(j_bud1["choices"][0]["message"]["content"].is_string() &&
              j_bud1["choices"][0]["message"]["content"].get<std::string>().find("<|channel>") == std::string::npos &&
              !j_bud1["choices"][0]["message"]["content"].get<std::string>().empty(),
          "gemma4 reasoning_budget_tokens=1 does not leak <|channel> into visible content");

    // 4e. [Codex R1 #7] <|tool_response> terminates Gemma 4 tool generation in both non-stream & SSE stream with zero trailing leak
    {
      auto tr_toks = tok.encode("<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|><|tool_response>LEAKED_AFTER_TR", true);
      tr_toks.push_back(5);
      backend.set_script(tr_toks);
      auto res_tr = api.chat(req_ns.dump());
      check(res_tr.reply.status == 200, "gemma4 <|tool_response> EOS non-stream returns 200");
      const json j_tr = json::parse(res_tr.reply.body);
      const auto& msg_tr = j_tr["choices"][0]["message"];
      check(j_tr["choices"][0]["finish_reason"] == "tool_calls" &&
                msg_tr["tool_calls"].size() == 1 &&
                msg_tr["tool_calls"][0]["function"]["name"] == "get_weather" &&
                (msg_tr["content"].is_null() || msg_tr["content"].get<std::string>().find("LEAKED_AFTER_TR") == std::string::npos),
            "gemma4 <|tool_response> stops non-stream cleanly with finish_reason=tool_calls and no trailing text");

      backend.set_script(tr_toks);
      json req_tr_st = req_ns;
      req_tr_st["stream"] = true;
      auto res_tr_st = api.chat(req_tr_st.dump());
      check(res_tr_st.stream != nullptr, "gemma4 <|tool_response> SSE stream opens EventQueue");
      std::string tr_content, tr_name, tr_fin;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!res_tr_st.stream->pop(ev, 5000, to)) { check(!to, "gemma4 <|tool_response> stream timed out"); break; }
        if (ev == "[DONE]") break;
        const json c = json::parse(ev);
        if (!c.contains("choices") || c["choices"].empty()) continue;
        const json& ch = c["choices"][0];
        const json& dl = ch["delta"];
        if (dl.contains("content") && dl["content"].is_string()) tr_content += dl["content"].get<std::string>();
        if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
          const json& fn = dl["tool_calls"][0]["function"];
          if (fn.contains("name") && fn["name"].is_string()) tr_name += fn["name"].get<std::string>();
        }
        if (!ch["finish_reason"].is_null()) tr_fin = ch["finish_reason"].get<std::string>();
      }
      check(tr_fin == "tool_calls" && tr_name == "get_weather" && tr_content.find("LEAKED_AFTER_TR") == std::string::npos,
            "gemma4 <|tool_response> stops SSE stream cleanly with finish_reason=tool_calls and no trailing leak");
    }

    // 4f. [Codex R1 #8] strict:true Gemma 4 per-function schema GBNF + runtime validation + unsupported schema HTTP 400
    {
      const json strict_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "get_weather"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"properties",
                    {{"city", {{"type", "string"}}},
                     {"days", {{"type", "integer"}}},
                     {"unit", {{"type", "string"}, {"enum", {"C", "F"}}}}}},
                   {"required", {"city"}},
                   {"additionalProperties", false}}}}}},
      });

      auto valid_call_toks = tok.encode(
          "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,unit:<|\"|>C<|\"|>}<tool_call|>", true);
      valid_call_toks.push_back(g4_tr_eos);
      backend.last_grammar.reset();
      backend.set_script(valid_call_toks);
      const json req_strict = {
          {"model", "gemma4-26b-a4b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Seoul weather?"}}})},
          {"tools", strict_tools},
          {"tool_choice", "required"},
          {"temperature", 0},
          {"stream", false},
      };
      auto res_strict = api.chat(req_strict.dump());
      check(res_strict.reply.status == 200, "gemma4 strict:true tool_choice=required returns 200");
      const json j_strict = json::parse(res_strict.reply.body);
      check(j_strict["choices"][0]["finish_reason"] == "tool_calls" &&
                j_strict["choices"][0]["message"]["tool_calls"].size() == 1,
            "gemma4 strict:true valid call emits tool_calls");
      const auto g_strict = backend.last_grammar;
      check(g_strict != nullptr, "gemma4 strict:true tool_choice=required attaches compiled GBNF grammar");

      auto compiled_accepts = [&](const std::shared_ptr<const vx::spec::Grammar>& gr, const std::string& text) -> bool {
        auto st = gr->start();
        const auto ids = tok.encode(text, true);
        std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
        for (int32_t tid : ids) {
          gr->allowed(st, allow);
          if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
          st = gr->advance(st, tid);
        }
        gr->allowed(st, allow);
        return allow[static_cast<size_t>(g4_tr_eos)] != 0;
      };
      check(compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF accepts required-only valid call");
      check(compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:3,unit:<|\"|>F<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF accepts valid required+optional+enum call");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{}<tool_call|>"),
            "gemma4 strict GBNF rejects call missing required 'city'");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:123}<tool_call|>"),
            "gemma4 strict GBNF rejects wrong type (integer for string 'city')");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,unit:<|\"|>K<|\"|>}<tool_call|>"),
            "gemma4 strict GBNF rejects value outside enum ['C','F']");
      check(!compiled_accepts(g_strict, "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,extra:1}<tool_call|>"),
            "gemma4 strict GBNF rejects undeclared property under additionalProperties=false");

      // Defense-in-depth: even if backend ignores grammar mask and emits invalid call, Router::finish_tool_call rejects it
      auto bad_call_toks = tok.encode("<|tool_call>call:get_weather{}<tool_call|>", true);
      bad_call_toks.push_back(g4_tr_eos);
      backend.set_script(bad_call_toks);
      auto res_bad = api.chat(req_strict.dump());
      check(res_bad.reply.status == 200, "gemma4 strict post-parse guard completes without crash");
      const json j_bad = json::parse(res_bad.reply.body);
      check(!j_bad["choices"][0]["message"].contains("tool_calls") &&
                j_bad["choices"][0]["finish_reason"] == "stop",
            "gemma4 strict finish_tool_call suppresses invalid call missing required key");

      // HTTP 400 on unsatisfiable parameters:false, unsupported strict keyword 'pattern',
      // and strict:true with declared properties missing additionalProperties:false (Codex R2 P1-2)
      json req_false = req_strict;
      req_false["tools"][0]["function"]["parameters"] = false;
      check(api.chat(req_false.dump()).reply.status == 400,
            "gemma4 rejects unsatisfiable parameters:false with HTTP 400");
      json req_pat = req_strict;
      req_pat["tools"][0]["function"]["parameters"]["properties"]["city"]["pattern"] = "^[A-Z]+$";
      check(api.chat(req_pat.dump()).reply.status == 400,
            "gemma4 strict:true rejects unsupported JSON Schema keyword 'pattern' with HTTP 400");
      json req_open_ap = req_strict;
      req_open_ap["tools"][0]["function"]["parameters"].erase("additionalProperties");
      check(api.chat(req_open_ap.dump()).reply.status == 400,
            "R2-P1 #2: gemma4 strict:true with declared properties and omitted additionalProperties returns HTTP 400");
      json req_true_ap = req_strict;
      req_true_ap["tools"][0]["function"]["parameters"]["additionalProperties"] = true;
      check(api.chat(req_true_ap.dump()).reply.status == 400,
            "R2-P1 #2: gemma4 strict:true with declared properties and additionalProperties:true returns HTTP 400");
    }

    sched.stop();
  }
}

void test_v080_production_completeness() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

  // 1. Tokenizer fallback pre-tokenizers (qwen2, default, empty) + make_fallback_chat_template + load_cli_prompt_file
  {
    for (const char* pre_name : {"qwen2", "default", ""}) {
      auto vd = make_test_vocab(kTmpl);
      vd.pre = pre_name;
      vx::serve::Tokenizer ft(std::move(vd));
      const auto ids = ft.encode("Hello 123!", false);
      check(ft.decode(ids) == "Hello 123!", "fallback pre-tokenizer roundtrip");
    }
    auto vd_notmpl = make_test_vocab("");
    vx::serve::Tokenizer tok_nt(std::move(vd_notmpl));
    auto fb_tmpl = vx::serve::make_fallback_chat_template(tok_nt, false, false);
    const std::string rendered = fb_tmpl->render(
        json::array({json{{"role", "user"}, {"content", "hi"}}}), json(nullptr), true, json{{"enable_thinking", false}});
    check(rendered.find("<|im_start|>user\nhi<|im_end|>") != std::string::npos, "fallback ChatML renders user message");

    const auto tmp_json = std::filesystem::temp_directory_path() /
                          ("vx-cli-prompts-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    {
      std::ofstream out(tmp_json);
      out << R"({"name":"test","items":[{"id":"a","tokens":[65,66,67]},{"id":"b","tokens":[68,69]}]})";
    }
    struct TmpDel {
      std::filesystem::path p;
      ~TmpDel() { std::error_code ec; std::filesystem::remove(p, ec); }
    } del{tmp_json};
    const auto seqs = vx::serve::load_cli_prompt_file(tmp_json.string());
    check(seqs.size() == 2 && seqs[0].tokens == std::vector<int32_t>{65, 66, 67} &&
              seqs[1].tokens == std::vector<int32_t>{68, 69},
          "load_cli_prompt_file parses multi-item JSON token sequences");
  }

  // 2. Multi-choice n=1..16, multi-prompt completions, /slots, /props, /v1/embeddings, /tokenize, /metrics, runtime LoRA
  {
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 8;
    mc.max_context = 4096;
    mc.max_rows = 8;
    mc.eos_after = 3;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-v080-test";
    ac.model_path = "/models/qwen4.gguf";
    ac.reuse = false;
    ac.temperature = 0.0f;
    ac.validate_lora_path = [](const std::string& p, std::string& err) -> bool {
      if (p.find("blocked") != std::string::npos) {
        err = "blocked by path policy";
        return false;
      }
      return true;
    };
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 2a. n=3 non-stream chat completions
    {
      auto r = api.chat(json{
          {"model", "qwen4-v080-test"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"n", 3},
          {"max_tokens", 4},
          {"temperature", 0.7},
          {"seed", 42},
          {"stream", false},
      }.dump());
      check(r.reply.status == 200, "chat n=3 non-stream returns 200");
      const json j = json::parse(r.reply.body);
      check(j["choices"].size() == 3 && j["choices"][0]["index"] == 0 &&
                j["choices"][1]["index"] == 1 && j["choices"][2]["index"] == 2,
            "chat n=3 returns 3 indexed choices");
      check(j["usage"]["completion_tokens"].get<int>() >= 3, "chat n=3 aggregates completion_tokens");
    }

    // 2b. n=2 streaming chat completions (single [DONE] + choice indices 0 & 1)
    {
      auto r = api.chat(json{
          {"model", "qwen4-v080-test"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"n", 2},
          {"max_tokens", 3},
          {"temperature", 0.7},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      }.dump());
      check(r.stream != nullptr, "chat n=2 stream opens");
      std::set<int> seen_idx;
      int done_count = 0;
      bool saw_usage = false;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!r.stream->pop(ev, 5000, to)) break;
        if (ev == "[DONE]") { ++done_count; continue; }
        const json cj = json::parse(ev);
        if (cj.contains("choices")) {
          for (const auto& ch : cj["choices"]) seen_idx.insert(ch["index"].get<int>());
        }
        if (cj.contains("usage") && !cj["usage"].is_null()) saw_usage = true;
      }
      check(seen_idx.count(0) && seen_idx.count(1) && done_count == 1 && saw_usage,
            "chat n=2 stream emits both choice indices, aggregated usage, and single [DONE]");
    }

    // 2c. n=0 and n=17 rejected with 400
    check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":0})").reply.status == 400, "chat n=0 -> 400");
    check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":17})").reply.status == 400, "chat n=17 -> 400");

    // 2d. Multi-item prompt array + n=2 on /v1/completions (non-stream & stream)
    {
      auto r = api.completions(json{
          {"model", "qwen4-v080-test"},
          {"prompt", json::array({"alpha", "beta"})},
          {"n", 2},
          {"max_tokens", 3},
          {"stream", false},
      }.dump());
      check(r.reply.status == 200, "completions multi-prompt x n=2 non-stream returns 200");
      const json j = json::parse(r.reply.body);
      check(j["choices"].size() == 4 && j["choices"][3]["index"] == 3,
            "completions 2 prompts x n=2 returns 4 indexed choices");

      auto rs = api.completions(json{
          {"model", "qwen4-v080-test"},
          {"prompt", json::array({json::array({65, 66}), json::array({67, 68})})},
          {"n", 1},
          {"max_tokens", 2},
          {"stream", true},
      }.dump());
      check(rs.stream != nullptr, "completions multi-token-array stream opens");
      std::set<int> cidx;
      int dones = 0;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!rs.stream->pop(ev, 5000, to)) break;
        if (ev == "[DONE]") { ++dones; continue; }
        const json cj = json::parse(ev);
        if (cj.contains("choices")) {
          for (const auto& ch : cj["choices"]) cidx.insert(ch["index"].get<int>());
        }
      }
      check(cidx.count(0) && cidx.count(1) && dones == 1,
            "completions multi-token-array stream emits both indices and single [DONE]");
    }

    // 2e. /slots, /props, /tokenize (add_special + with_pieces), /metrics (histograms + vx_model_info)
    {
      const auto sl = api.slots();
      check(sl.status == 200, "GET /slots returns 200");
      const json jsl = json::parse(sl.body);
      check(jsl.is_array() && jsl.size() == 8 && jsl[0].contains("is_processing") && jsl[0].contains("n_ctx"),
            "GET /slots returns 8 slot objects with required fields");

      const auto pr = api.props();
      check(pr.status == 200, "GET /props returns 200");
      const json jpr = json::parse(pr.body);
      check(jpr["total_slots"] == 8 && jpr["model_path"] == "/models/qwen4.gguf" &&
                jpr["default_generation_settings"]["n_ctx"] == 4096 && jpr["modalities"].contains("vision"),
            "GET /props returns total_slots, model_path, default_generation_settings, modalities");

      const auto tk = api.tokenize(R"({"content":"hi","add_special":true,"with_pieces":true})");
      check(tk.status == 200, "POST /tokenize with_pieces returns 200");
      const json jtk = json::parse(tk.body);
      check(jtk["tokens"].is_array() && jtk["tokens"].size() == 2 &&
                jtk["tokens"][0].is_object() && jtk["tokens"][0]["piece"] == "h",
            "POST /tokenize with_pieces returns {id, piece} objects");

      const auto mt = api.metrics();
      check(mt.status == 200, "GET /metrics returns 200");
      check(mt.body.find("vx_model_info{") != std::string::npos, "GET /metrics exposes vx_model_info");
      check(mt.body.find("vx_time_to_first_token_seconds_bucket{") != std::string::npos,
            "GET /metrics exposes TTFT Prometheus histogram");
      check(mt.body.find("vx_time_per_output_token_seconds_bucket{") != std::string::npos,
            "GET /metrics exposes ITL Prometheus histogram");
      check(mt.body.find("vx_time_to_first_token_seconds_count{") != std::string::npos,
            "GET /metrics exposes TTFT observation count");
    }

    // 2f. POST /v1/embeddings (float, array, tokens, base64, Matryoshka dimensions)
    {
      const auto e1 = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello world"})");
      check(e1.status == 200, "POST /v1/embeddings single string returns 200");
      const json je1 = json::parse(e1.body);
      check(je1["object"] == "list" && je1["data"].size() == 1 && je1["data"][0]["embedding"].size() == 64,
            "embeddings returns 64-dim vector");
      double norm2 = 0.0;
      for (const auto& v : je1["data"][0]["embedding"]) norm2 += v.get<double>() * v.get<double>();
      check(std::abs(std::sqrt(norm2) - 1.0) < 1e-4, "embeddings output is L2-normalized");

      const auto e2 = api.embeddings(R"({"model":"qwen4-v080-test","input":["alpha","beta"]})");
      check(e2.status == 200, "POST /v1/embeddings batch array returns 200");
      const json je2 = json::parse(e2.body);
      check(je2["data"].size() == 2 && je2["data"][0]["index"] == 0 && je2["data"][1]["index"] == 1 &&
                je2["data"][0]["embedding"] != je2["data"][1]["embedding"],
            "embeddings batch produces distinct indexed vectors");

      const auto e_tok = api.embeddings(R"({"model":"qwen4-v080-test","input":[65,66,67]})");
      check(e_tok.status == 200, "POST /v1/embeddings token-id array returns 200");

      const auto e_b64 = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","encoding_format":"base64"})");
      check(e_b64.status == 200, "POST /v1/embeddings base64 returns 200");
      const json jeb = json::parse(e_b64.body);
      check(jeb["data"][0]["embedding"].is_string() && jeb["data"][0]["embedding"].get<std::string>().size() == 344,
            "embeddings base64 encodes 64 float32 values (256 bytes -> 344 base64 chars)");

      const auto e_dim = api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","dimensions":16})");
      check(e_dim.status == 200, "POST /v1/embeddings Matryoshka dimensions=16 returns 200");
      const json jed = json::parse(e_dim.body);
      check(jed["data"][0]["embedding"].size() == 16, "embeddings Matryoshka truncated to 16 dims");
      double dnorm2 = 0.0;
      for (const auto& v : jed["data"][0]["embedding"]) dnorm2 += v.get<double>() * v.get<double>();
      check(std::abs(std::sqrt(dnorm2) - 1.0) < 1e-4, "embeddings Matryoshka re-normalized to unit L2 norm");

      check(api.embeddings(R"({"model":"qwen4-v080-test","input":"hello","dimensions":128})").status == 400,
            "embeddings dimensions > model dim returns 400");
    }

    // 2g. Runtime LoRA hot-load & hot-unload via POST /v1/lora
    {
      const auto blk = api.lora_update(R"({"action":"load","path":"/tmp/blocked.gguf","scale":1.0})");
      check(blk.status == 400, "POST /v1/lora load rejected by validate_lora_path (400)");

      const auto ld = api.lora_update(R"({"action":"load","path":"/models/style_a.gguf","scale":0.75})");
      check(ld.status == 200, "POST /v1/lora action=load returns 200");
      const json jld = json::parse(ld.body);
      check(jld["loaded"] == true && jld["adapters"].size() == 1 && jld["adapters"][0]["name"] == "style_a",
            "POST /v1/lora action=load registers adapter");

      const auto dup = api.lora_update(R"({"action":"load","path":"/models/style_a.gguf","scale":1.0})");
      check(dup.status == 400, "POST /v1/lora duplicate load rejected with 400");

      const auto ul = api.lora_update(R"({"action":"unload","name":"style_a"})");
      check(ul.status == 200, "POST /v1/lora action=unload returns 200");
      const json jul = json::parse(ul.body);
      check(jul["unloaded"] == true && jul["adapters"].empty(), "POST /v1/lora action=unload removes adapter");

      const auto nf = api.lora_update(R"({"action":"unload","name":"nonexistent"})");
      check(nf.status == 404, "POST /v1/lora unload missing adapter returns 404");
    }

    // 2h. Qwen nested object/array tool schema + composite tools + response_format union grammar
    {
      const json nested_tools = json::array({json{
          {"type", "function"},
          {"function", {
              {"name", "deploy"},
              {"strict", true},
              {"parameters", {
                  {"type", "object"},
                  {"properties", {
                      {"ports", {{"type", "array"}, {"items", {{"type", "integer"}}}}},
                      {"meta", {
                          {"type", "object"},
                          {"properties", {{"prod", {{"type", "boolean"}}}}},
                          {"required", json::array({"prod"})},
                          {"additionalProperties", false},
                      }},
                  }},
                  {"required", json::array({"ports", "meta"})},
                  {"additionalProperties", false},
              }},
          }},
      }});
      const std::string qg = api.render_tool_gbnf(nested_tools.dump(), "deploy", false);
      check(grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[80, 443]\n</parameter>\n<parameter=meta>\n{\"prod\":true}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF accepts schema-valid nested call");
      check(!grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[\"bad\"]\n</parameter>\n<parameter=meta>\n{\"prod\":true}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF rejects string inside integer array");
      check(!grammar_accepts_text(
                tok, trie, qg,
                "<tool_call>\n<function=deploy>\n<parameter=ports>\n[80]\n</parameter>\n<parameter=meta>\n{\"prod\":123}\n</parameter>\n</function>\n</tool_call>"),
            "Qwen nested object/array tool GBNF rejects wrong type inside nested object");
    }

    sched.stop();
  }

  // 3. Gemma 4 `vxg4str` allows '<' characters while rejecting embedded `<|"|>`
  {
    auto vd = make_test_vocab(kTmpl);
    // Remove Qwen special tokens so Api::Impl activates gemma4_dialect (matching real Gemma 4 GGUF vocab).
    for (auto& t : vd.tokens) {
      if (t == "<think>") t = "<unused_th0>";
      else if (t == "</think>") t = "<unused_th1>";
      else if (t == "<tool_call>") t = "<unused_tc0>";
      else if (t == "</tool_call>") t = "<unused_tc1>";
    }
    auto add_sp = [&](const char* txt) {
      vd.tokens.emplace_back(txt);
      vd.types.push_back(vx::serve::kTokControl);
    };
    add_sp("<|turn>");
    add_sp("<turn|>");
    add_sp("<|channel>");
    add_sp("<channel|>");
    add_sp("<|tool_call>");
    add_sp("<tool_call|>");
    add_sp("<|\"|>");
    vx::serve::Tokenizer gtok(std::move(vd));
    auto gtrie = make_trie(gtok);
    ScriptedBackend gbe(gtok.n_vocab(), gtok.data().eos);
    vx::serve::SchedConfig gsc;
    gsc.park_slots = 0;
    gsc.max_snapshots = 0;
    vx::serve::Scheduler gsched(gbe, gsc);
    vx::serve::ApiConfig gac;
    gac.model_id = "gemma4-26b-a4b";
    vx::serve::Api gapi(gsched, gtok, nullptr, gtrie, gac);

    // Unsupported backend returns HTTP 501 for /v1/embeddings
    check(gapi.embeddings(R"({"input":"hello"})").status == 501,
          "POST /v1/embeddings returns 501 when backend does not support embeddings");

    const json g_tools = json::array({json{
        {"type", "function"},
        {"function", {
            {"name", "eval_code"},
            {"strict", true},
            {"parameters", {
                {"type", "object"},
                {"properties", {{"code", {{"type", "string"}}}}},
                {"required", json::array({"code"})},
                {"additionalProperties", false},
            }},
        }},
    }});
    const std::string g4_gbnf = gapi.render_tool_gbnf(g_tools.dump(), "eval_code", false);
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>if (a < b && c < 10) { return <div>ok</div>; }<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts '<' and HTML tags inside string parameter");
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>edge<|\"|<|<|<|<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts partial delimiter prefixes '<|\"|' followed by '<'");
    check(grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>tail<|\"|<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str accepts trailing '<|\"|' immediately before closing delimiter");
    check(!grammar_accepts_text(gtok, gtrie, g4_gbnf, "<|tool_call>call:eval_code{code:<|\"|>bad<|\"|>extra<|\"|>}<tool_call|>"),
          "Gemma 4 vxg4str still rejects unescaped embedded '<|\"|>' delimiter");
    gsched.stop();
  }

  // 4. Logprobs stop-sequence tail trimming + /v1/completions echo prompt logprobs alignment
  {
    struct LogprobScriptedBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      std::vector<int32_t> script;
      size_t idx = 0;
      int pos = 0;
      bool used = false;
      vx::serve::BackendStats st;
      LogprobScriptedBackend(int32_t nv, int32_t eos) {
        bi.name = "lp-scripted";
        bi.n_vocab = nv;
        bi.eos = {eos};
        bi.max_slots = 2;
        bi.max_context = 1024;
        bi.max_rows = 2;
        bi.logprobs = true;
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override { if (used) return -1; used = true; pos = 0; idx = 0; return 0; }
      void close(int) override { used = false; pos = 0; idx = 0; }
      int position(int) const override { return pos; }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        for (auto& it : items) {
          pos += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
            const int32_t t0 = idx < script.size() ? script[idx++] : bi.eos[0];
            it.logits[static_cast<size_t>(t0)] = 10.f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) {
          ++pos;
          const int32_t tok = idx < script.size() ? script[idx++] : bi.eos[0];
          it.out = {tok};
          if (it.want_top_logprobs >= 0) {
            std::vector<float> z(static_cast<size_t>(bi.n_vocab), -10.f);
            z[static_cast<size_t>(tok)] = 10.f;
            it.logprobs.push_back(vx::serve::compute_token_logprob(z.data(), z.size(), tok, it.want_top_logprobs));
          }
        }
      }
      vx::serve::BackendStats stats() const override { return st; }
    };

    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    LogprobScriptedBackend be(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "lp-test";
    ac.reuse = false;
    ac.temperature = 0.0f;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    // 4a. Stop sequence "STOP" trimmed from both content AND logprobs.content
    be.script = tok.encode("helloSTOP", false);
    be.script.push_back(tok.data().eos);
    auto rc = api.chat(json{
        {"model", "lp-test"},
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"stop", json::array({"STOP"})},
        {"logprobs", true},
        {"top_logprobs", 1},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(rc.reply.status == 200, "stop+logprobs chat returns 200");
    const json jrc = json::parse(rc.reply.body);
    check(jrc["choices"][0]["message"]["content"] == "hello", "stop trimmed from content");
    check(jrc["choices"][0]["logprobs"]["content"].size() == 5,
          "stop sequence tokens trimmed from logprobs.content");

    // 4b. /v1/completions echo:true prepends prompt tokens with null logprobs & monotonic offsets
    be.script = tok.encode("cd", false);
    be.script.push_back(tok.data().eos);
    auto rcm = api.completions(json{
        {"model", "lp-test"},
        {"prompt", "ab"},
        {"echo", true},
        {"logprobs", 1},
        {"max_tokens", 4},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(rcm.reply.status == 200, "completions echo+logprobs returns 200");
    const json jcm = json::parse(rcm.reply.body);
    const json& clp = jcm["choices"][0]["logprobs"];
    check(clp["tokens"].size() == 4 && clp["tokens"][0] == "a" && clp["tokens"][1] == "b" &&
              clp["tokens"][2] == "c" && clp["tokens"][3] == "d",
          "echo logprobs includes prompt + completion tokens in order");
    check(clp["token_logprobs"][0].is_null() && clp["token_logprobs"][1].is_null() &&
              clp["token_logprobs"][2].is_number() && clp["token_logprobs"][3].is_number(),
          "echo logprobs sets null for prompt tokens and numeric logprobs for generated tokens");
    check(clp["text_offset"][0] == 0 && clp["text_offset"][1] == 1 &&
              clp["text_offset"][2] == 2 && clp["text_offset"][3] == 3,
          "echo logprobs text_offset aligns continuously across prompt and completion");

    sched.stop();
  }

  // 5. Live HTTP Keep-Alive, /slots, /props, /v1/embeddings, and 503 server_busy overload guard while /health stays 200
  {
    vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 8;
    mc.max_context = 2048;
    mc.max_rows = 8;
    mc.window_ms = 60;
    mc.eos_after = 20;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "http-v080-test";
    ac.model_path = "/models/test.gguf";
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;  // max_concurrent_req = 4 (+2 reserved threads for /health, /slots, /props, /metrics)
    hc.keep_alive_timeout_s = 30;
    hc.keep_alive_max_count = 100;
    vx::serve::HttpServer srv(api, hc);
    srv.start();
    const int port = srv.port();

    // 5a. Keep-Alive reuse across /health, /slots, /props, /v1/embeddings
    {
      httplib::Client cli("127.0.0.1", port);
      cli.set_keep_alive(true);
      auto r_h = cli.Get("/health");
      auto r_s = cli.Get("/slots");
      auto r_p = cli.Get("/props");
      auto r_e = cli.Post("/v1/embeddings", R"({"input":"keepalive"})", "application/json");
      check(r_h && r_h->status == 200 && r_s && r_s->status == 200 &&
                r_p && r_p->status == 200 && r_e && r_e->status == 200,
            "HTTP Keep-Alive serves /health, /slots, /props, /v1/embeddings over one connection");
    }

    // 5b. Saturate all 4 worker streams -> 5th generation returns 503 server_busy while /health & /slots stay 200
    {
      std::atomic<int> streams_started{0};
      std::atomic<bool> release_streams{false};
      std::vector<std::thread> workers;
      const std::string body = R"({"model":"http-v080-test","messages":[{"role":"user","content":"slow"}],"stream":true,"max_tokens":20})";
      for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, port]() {
          httplib::Client c("127.0.0.1", port);
          c.set_read_timeout(10);
          bool counted = false;
          (void)c.Post("/v1/chat/completions", httplib::Headers{}, body, "application/json", [&](const char*, size_t) {
            if (!counted) {
              counted = true;
              streams_started.fetch_add(1, std::memory_order_release);
            }
            return !release_streams.load(std::memory_order_acquire);
          });
        });
      }
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (streams_started.load(std::memory_order_acquire) < 4 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      check(streams_started.load(std::memory_order_acquire) == 4, "4 concurrent SSE streams established");

      httplib::Client probe("127.0.0.1", port);
      probe.set_read_timeout(5);
      auto r_busy = probe.Post("/v1/chat/completions",
                               R"({"model":"http-v080-test","messages":[{"role":"user","content":"overflow"}],"stream":false,"max_tokens":2})",
                               "application/json");
      check(r_busy && r_busy->status == 503 && r_busy->body.find("server_busy") != std::string::npos &&
                r_busy->get_header_value("Retry-After") == "1",
            "5th request under full stream saturation returns HTTP 503 server_busy with Retry-After");

      auto r_health = probe.Get("/health");
      auto r_slots = probe.Get("/slots");
      check(r_health && r_health->status == 200 && r_slots && r_slots->status == 200,
            "/health and /slots stay 200 responsive on reserved threads during 100% stream saturation");

      release_streams.store(true, std::memory_order_release);
      for (auto& th : workers) th.join();

      // Wait briefly for server stream completion deleters to release active_streams
      bool recovered = false;
      for (int attempt = 0; attempt < 30; ++attempt) {
        auto r_ok = probe.Post("/v1/embeddings", R"({"input":"recovered"})", "application/json");
        if (r_ok && r_ok->status == 200) {
          recovered = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      check(recovered, "HTTP server recovers immediately after saturated streams close");
    }

    srv.begin_shutdown([&]() { sched.stop(); });
  }
}

void test_v080_codex_r1_regressions() {
  struct WaitSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int32_t> toks;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage usage{};
    std::string err;
    bool done = false;
    bool on_tokens(const int32_t* t, size_t n) override {
      std::lock_guard lk(mu);
      toks.insert(toks.end(), t, t + n);
      return true;
    }
    bool cancelled() const override { return false; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string& e) override {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      err = e;
      done = true;
      cv.notify_all();
    }
    bool wait_ms(int ms = 5000) {
      std::unique_lock lk(mu);
      return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done; });
    }
  };

  // 1) [P0 #1] Sleep/wake snapshot ID collision guard when snapshots_survive_sleep == false (Gemma4/Mistral5 contract)
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 128;
    mc.eos = {1};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 8;
    mc.kv_bytes_per_token = 4096;  // positive like Gemma4 & Mistral5!
    mc.clear_snapshots_on_sleep = true;
    auto be = vx::serve::make_mock_backend(mc);
    check(!be->info().snapshots_survive_sleep && be->info().kv_bytes_per_token == 4096,
          "R1-1: backend declares snapshots_survive_sleep=false with positive kv_bytes_per_token");

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 4;
    sc.min_reuse_tokens = 16;
    vx::serve::Scheduler sched(*be, sc);

    auto run_prompt = [&](const std::vector<int32_t>& prompt, bool reuse) {
      auto sk = std::make_shared<WaitSink>();
      vx::serve::GenRequest g;
      g.prompt = prompt;
      g.max_tokens = 6;
      g.seed = 42;
      g.reuse = reuse;
      g.sink = sk;
      (void)sched.submit(std::move(g));
      check(sk->wait_ms(5000) && sk->fin == vx::serve::Finish::Length, "R1-1: request completed");
      return std::make_pair(sk->toks, sk->usage.reused);
    };

    std::vector<int32_t> prompt_a, prompt_b;
    for (int i = 0; i < 24; ++i) {
      prompt_a.push_back(10 + i);
      prompt_b.push_back(50 + i);
    }
    std::vector<int32_t> prompt_a_ext = prompt_a;
    prompt_a_ext.push_back(99);

    // Baseline without reuse
    const auto [ref_toks, ref_reused] = run_prompt(prompt_a_ext, false);
    check(ref_reused == 0 && ref_toks.size() == 6, "R1-1: baseline prompt A+suffix produced 6 tokens");

    // Save snapshot for Prompt A (ID=1), sleep (destroys snapshots & resets ID counter to 1), wake via Prompt B (gets ID=1!)
    (void)run_prompt(prompt_a, true);
    sched.request_sleep();
    const auto sleep_dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!be->sleeping() && std::chrono::steady_clock::now() < sleep_dl) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(be->sleeping(), "R1-1: backend entered sleep");
    (void)run_prompt(prompt_b, true);
    check(!be->sleeping(), "R1-1: backend woke for prompt B");

    // Now run Prompt A + suffix with reuse=true: MUST NOT restore Prompt B's KV via collided snapshot ID=1!
    const auto [post_toks, post_reused] = run_prompt(prompt_a_ext, true);
    check(post_reused == 0 && post_toks == ref_toks,
          "R1-1 [P0]: post-sleep Prompt A+suffix does not collide with Prompt B snapshot ID=1");
    sched.stop();
  }

  // 2) [P1 #3] Multi-replica LoRA hot-load & hot-unload atomic rollback + faulted-replica exclusion
  {
    std::atomic<bool> fail_rep1_unload{false};
    std::atomic<bool> fail_rep1_load{false};
    std::atomic<bool> fail_rep0_load{false};

    vx::serve::MockConfig mc0;
    mc0.n_vocab = 64;
    mc0.eos = {1};
    mc0.max_slots = 4;
    mc0.lora_adapters = {
        vx::serve::LoraAdapterState{"ad_a", "/tmp/ad_a.gguf", 0.5f, 16.0f, 4},
        vx::serve::LoraAdapterState{"ad_b", "/tmp/ad_b.gguf", 1.25f, 16.0f, 4},
    };
    mc0.lora_load_hook = [&](const std::string&, float, std::string& e) -> bool {
      if (fail_rep0_load.load(std::memory_order_acquire)) {
        e = "injected rep0 rollback load failure";
        return false;
      }
      return true;
    };
    vx::serve::MockConfig mc1 = mc0;
    mc1.lora_load_hook = [&](const std::string&, float, std::string& e) -> bool {
      if (fail_rep1_load.load(std::memory_order_acquire)) {
        e = "injected rep1 load failure";
        return false;
      }
      return true;
    };
    mc1.lora_unload_hook = [&](const std::string&, std::string& e) -> bool {
      if (fail_rep1_unload.load(std::memory_order_acquire)) {
        e = "injected rep1 unload failure";
        return false;
      }
      return true;
    };

    auto be0 = vx::serve::make_mock_backend(mc0);
    auto be1 = vx::serve::make_mock_backend(mc1);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be0, sc);
    sched.add_replica(*be1);

    // 2a. Middle-adapter unload failure on replica 1 -> replica 0 rolls back to exact [ad_a (0.5), ad_b (1.25)] order & scales
    fail_rep1_unload.store(true, std::memory_order_release);
    std::string err;
    const auto ust = sched.unload_lora_adapter("ad_a", err);
    check(ust != vx::serve::LoraScaleStatus::Ok, "R1-2a: multi-replica unload fails when replica 1 fails");
    const auto ads0_after_u = be0->lora_adapters_state();
    const auto ads1_after_u = be1->lora_adapters_state();
    check(ads0_after_u.size() == 2 && ads1_after_u.size() == 2 &&
              ads0_after_u[0].name == "ad_a" && std::fabs(ads0_after_u[0].scale - 0.5f) < 1e-5f &&
              ads0_after_u[1].name == "ad_b" && std::fabs(ads0_after_u[1].scale - 1.25f) < 1e-5f &&
              !sched.backend_faulted(),
          "R1-2a: replica 0 rolled back middle-adapter unload preserving exact order & scales");
    fail_rep1_unload.store(false, std::memory_order_release);

    // 2b. Hot-load failure on replica 1 -> replica 0 rolls back to exact [ad_a, ad_b]
    fail_rep1_load.store(true, std::memory_order_release);
    err.clear();
    const auto lst = sched.load_lora_adapter("/tmp/ad_c.gguf", 0.75f, err);
    check(lst != vx::serve::LoraScaleStatus::Ok, "R1-2b: multi-replica load fails when replica 1 fails");
    const auto ads0_after_l = be0->lora_adapters_state();
    check(ads0_after_l.size() == 2 && ads0_after_l[0].name == "ad_a" && ads0_after_l[1].name == "ad_b" &&
              !sched.backend_faulted(),
          "R1-2b: replica 0 rolled back failed multi-replica load cleanly");
    fail_rep1_load.store(false, std::memory_order_release);

    // 2c. Rollback itself fails on replica 0 -> replica 0 latched faulted & requests route strictly to healthy replica 1
    fail_rep1_unload.store(true, std::memory_order_release);
    fail_rep0_load.store(true, std::memory_order_release);
    err.clear();
    const auto fst = sched.unload_lora_adapter("ad_b", err);
    check(fst == vx::serve::LoraScaleStatus::Faulted && !sched.backend_faulted() &&
              sched.backend_fault_message().find("rollback failed") != std::string::npos,
          "R1-2c: failed rollback latches fault on diverged replica 0 while healthy replica 1 stays alive");
    // [Codex R2 P1-3] Verify public LoRA state & API /v1/lora NEVER expose uncommitted state [ad_a] after failed rollback!
    {
      const std::string lj = sched.lora_json();
      const auto lads = sched.lora_adapters_state();
      check(lads.size() == 2 && lads[0].name == "ad_a" && lads[1].name == "ad_b" &&
                lj.find("\"ad_a\"") != std::string::npos && lj.find("\"ad_b\"") != std::string::npos,
            "R1-2c: sched.lora_json() and lora_adapters_state() preserve committed [ad_a, ad_b] after failed rollback");
      vx::serve::VocabData vd_l = make_test_vocab("");
      vx::serve::Tokenizer tok_l(vd_l);
      vx::serve::ApiConfig ac_l;
      ac_l.model_id = "lora-rb-test";
      vx::serve::Api api_l(sched, tok_l, nullptr, nullptr, ac_l);
      const auto rep_lora = api_l.lora_list();
      check(rep_lora.status == 200 &&
                rep_lora.body.find("\"ad_a\"") != std::string::npos &&
                rep_lora.body.find("\"ad_b\"") != std::string::npos,
            "R1-2c: GET /v1/lora API still reports committed [ad_a, ad_b] from healthy replica 1");
    }
    const uint64_t w0_before = be0->stats().windows;
    const uint64_t w1_before = be1->stats().windows;
    // Send 4 requests through scheduler -> ALL must route exclusively to healthy replica 1 (0 windows on faulted replica 0)!
    for (int i = 0; i < 4; ++i) {
      auto sk = std::make_shared<WaitSink>();
      vx::serve::GenRequest g;
      g.prompt = {5, 6, 7};
      g.max_tokens = 2;
      g.seed = static_cast<uint64_t>(100 + i);
      g.sink = sk;
      (void)sched.submit(std::move(g));
      check(sk->wait_ms(5000) && sk->fin == vx::serve::Finish::Length,
            "R1-2c: request routes cleanly to healthy replica 1 while faulted replica 0 is excluded");
    }
    check(be0->stats().windows == w0_before && be1->stats().windows > w1_before,
          "R1-2c: faulted replica 0 received 0 windows while healthy replica 1 served all requests");
    sched.stop();
  }

  // 3) [P1 #4] Backend exception inside decode_wait() during concurrent /v1/embeddings must NOT std::terminate
  {
    std::atomic<bool> arm_fault{false};
    std::atomic<bool> fired{false};
    vx::serve::MockConfig mc;
    mc.n_vocab = 64;
    mc.eos = {1};
    mc.max_slots = 4;
    mc.max_rows = 8;
    mc.lanes = 2;
    mc.window_ms = 25.0;
    mc.decode_wait_hook = [&](int) {
      if (arm_fault.load(std::memory_order_acquire) && !fired.exchange(true, std::memory_order_acq_rel)) {
        throw vx::DeviceFaultError(-1, "injected async lane fault during embed drain_lanes");
      }
    };
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.stagger = 1;  // force 2-lane async decode
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);

    auto sk0 = std::make_shared<WaitSink>();
    auto sk1 = std::make_shared<WaitSink>();
    for (auto* skp : {&sk0, &sk1}) {
      vx::serve::GenRequest g;
      g.prompt = {5, 6, 7};
      g.max_tokens = 20;
      g.seed = 7;
      g.sink = *skp;
      (void)sched.submit(std::move(g));
    }
    // Wait for the scheduler to actively enter decode (avoids 15ms startup race under heavy parallel CTest load).
    const auto wait_start = std::chrono::steady_clock::now();
    while (be->stats().windows < 1 &&
           std::chrono::steady_clock::now() - wait_start < std::chrono::milliseconds(2000)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    arm_fault.store(true, std::memory_order_release);

    std::vector<float> emb;
    std::string eerr;
    int estatus = 0;
    const bool eok = sched.embed({5, 6, 7}, emb, eerr, &estatus);
    check(!eok && estatus == 503 && sched.backend_faulted(),
          "R1-3: DeviceFaultError in decode_wait() during embed returns 503 and latches fault without terminating");
    check(sk0->wait_ms(5000) && sk0->fin == vx::serve::Finish::Error &&
              sk1->wait_ms(5000) && sk1->fin == vx::serve::Finish::Error,
          "R1-3: concurrent active decode requests fail cleanly after lane fault");
    sched.stop();
  }

  // 4) [P1 #9] Default Keep-Alive = 5s/100 & idle Keep-Alive clients must NOT starve /health or new requests
  {
    vx::serve::HttpConfig def_hc;
    check(def_hc.keep_alive_timeout_s == 5 && def_hc.keep_alive_max_count == 100,
          "R1-4: HttpConfig defaults restore safe Keep-Alive timeout (5s) and max count (100)");

    vx::serve::VocabData vd = make_test_vocab("");
    vx::serve::Tokenizer tok(vd);

    vx::serve::MockConfig mc;
    mc.n_vocab = static_cast<int32_t>(vd.tokens.size());
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "keepalive-test";
    vx::serve::Api api(sched, tok, nullptr, nullptr, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;
    vx::serve::HttpServer srv(api, hc);
    srv.start();
    const int port = srv.port();

    // Open 8 independent persistent Keep-Alive clients (2x --threads) and leave all 8 idle sockets open!
    std::vector<std::unique_ptr<httplib::Client>> idle_clients;
    for (int i = 0; i < 8; ++i) {
      auto c = std::make_unique<httplib::Client>("127.0.0.1", port);
      c->set_keep_alive(true);
      c->set_read_timeout(3);
      auto r = c->Get("/health");
      check(r && r->status == 200, "R1-4: idle Keep-Alive client established");
      idle_clients.push_back(std::move(c));
    }

    // 9th client must get /health and /v1/embeddings immediately (< 1500 ms, NOT blocked for 5s/60s!)
    const auto t0 = std::chrono::steady_clock::now();
    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(3);
    auto rh = probe.Get("/health");
    auto re = probe.Post("/v1/embeddings", R"({"input":"ab"})", "application/json");
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    check(rh && rh->status == 200 && re && re->status == 200 && dt_ms < 1500,
          "R1-4: 8 idle Keep-Alive connections on --threads 4 do not starve /health or /v1/embeddings");

    idle_clients.clear();
    srv.begin_shutdown([&]() { sched.stop(); });
  }

  // 5) [P1 #11] /v1/completions echo:true + logprobs with add_bos=true excludes auto-BOS and aligns text_offset
  {
    vx::serve::VocabData vd = make_test_vocab("");
    vd.bos = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("<bos>");
    vd.types.push_back(vx::serve::kTokControl);
    vd.add_bos = true;
    vx::serve::Tokenizer tok(vd);

    vx::serve::MockConfig mc;
    mc.n_vocab = static_cast<int32_t>(vd.tokens.size());
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "bos-echo-test";
    vx::serve::Api api(sched, tok, nullptr, nullptr, ac);

    const auto r = api.completions(
        R"({"model":"bos-echo-test","prompt":"ab","echo":true,"logprobs":1,"max_tokens":2,"temperature":0})");
    check(r.reply.status == 200, "R1-5: echo+logprobs completion with add_bos=true returned 200");
    const auto j = json::parse(r.reply.body);
    const std::string text = j["choices"][0]["text"].get<std::string>();
    const auto& lp = j["choices"][0]["logprobs"];
    check(text.rfind("ab", 0) == 0 && text.find("<bos>") == std::string::npos,
          "R1-5: echoed completion text starts with 'ab' without '<bos>'");
    bool has_bos_lp = false;
    for (const auto& t : lp["tokens"]) {
      if (t.get<std::string>() == "<bos>") has_bos_lp = true;
    }
    check(!has_bos_lp && lp["tokens"].size() >= 3 &&
              lp["text_offset"][0].get<int>() == 0 &&
              lp["text_offset"][2].get<int>() == 2,
          "R1-5: echo logprobs excludes auto-prepended BOS and aligns first generated token text_offset to 2");

    // Verify streaming echo+logprobs first generated token offset == 2 as well
    const auto rs = api.completions(
        R"({"model":"bos-echo-test","prompt":"ab","echo":true,"logprobs":1,"max_tokens":1,"temperature":0,"stream":true})");
    check(rs.stream != nullptr, "R1-5: streaming echo+logprobs opened");
    int first_gen_off = -1;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!rs.stream->pop(ev, 5000, timed_out)) break;
      if (timed_out) break;
      if (!ev.empty() && ev[0] == '{') {
        const auto sj = json::parse(ev);
        if (sj.contains("choices") && !sj["choices"].empty() &&
            sj["choices"][0].contains("logprobs") && sj["choices"][0]["logprobs"].is_object()) {
          first_gen_off = sj["choices"][0]["logprobs"]["text_offset"][0].get<int>();
          break;
        }
      }
    }
    check(first_gen_off == 2, "R1-5: streaming echo+logprobs aligns first generated token text_offset to 2");
    sched.stop();
  }
}

void test_v040_usability_suite() {
  namespace fs = std::filesystem;

  // 1) Shared bundle_discovery, cache list/rm, TOML/JSON config, Levenshtein + parse_serve_argv
  {
    const fs::path tmp = fs::temp_directory_path() / "vx_v040_usability_disc";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path d_gguf = tmp / "qwen-split";
    const fs::path d_fitq = tmp / "muse-fitq";
    fs::create_directories(d_gguf, ec);
    fs::create_directories(d_fitq, ec);
    auto write_min_gguf = [](const fs::path& p, size_t total_size = 24) {
      std::ofstream f(p, std::ios::binary);
      const uint32_t ver = 3;
      const uint64_t zero = 0;
      f.write("GGUF", 4);
      f.write(reinterpret_cast<const char*>(&ver), 4);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      if (total_size > 24) {
        std::string pad(total_size - 24, '\0');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }
    };
    {
      write_min_gguf(d_gguf / "qwen-Q4_K_M-00001-of-00002.gguf", 1000);
      write_min_gguf(d_gguf / "qwen-Q4_K_M-00002-of-00002.gguf", 1500);
      std::ofstream(d_gguf / "qwen-mtp.vxd", std::ios::binary) << std::string(128, 'M');
      std::ofstream(d_gguf / "qwen-mmproj.gguf", std::ios::binary) << std::string(256, 'V');
      std::ofstream(d_fitq / "muse-FITQ_T3P5.fitq", std::ios::binary) << std::string(2048, 'F');
    }

    const auto b1 = vx::serve::discover_serve_bundle(d_gguf, false, false);
    check(b1.model_path.filename() == "qwen-Q4_K_M-00001-of-00002.gguf" && b1.shard_count == 2 && b1.total_bytes == 2500,
          "v040: discover_serve_bundle resolves split GGUF shard 1 and sums bytes");
    check(b1.drafter_path.filename() == "qwen-mtp.vxd" && b1.vision_path.filename() == "qwen-mmproj.gguf",
          "v040: discover_serve_bundle finds sibling .vxd drafter and mmproj");
    const auto b1_no = vx::serve::discover_serve_bundle(d_gguf, true, true);
    check(b1_no.drafter_path.empty() && b1_no.vision_path.empty(),
          "v040: discover_serve_bundle respects no_drafter and no_vision");
    const auto b2 = vx::serve::discover_serve_bundle(d_fitq, false, false);
    check(b2.is_fitq && b2.model_path.filename() == "muse-FITQ_T3P5.fitq",
          "v040: discover_serve_bundle detects .fitq");
    // Mistral 5 auto-discovery must never attach a partial/corrupt mmproj GGUF (P1 #3)
    {
      const auto d_m5 = tmp / "m5-corrupt-mmproj";
      fs::create_directories(d_m5);
      std::ofstream(d_m5 / "NemoChonk-Nano.fitq", std::ios::binary) << std::string(2048, 'F');
      std::ofstream(d_m5 / "mmproj-F16.gguf", std::ios::binary) << std::string(128, 'X');
      const auto bm5 = vx::serve::discover_serve_bundle(d_m5 / "NemoChonk-Nano.fitq", false, false);
      check(bm5.vision_path.empty(),
            "v040: mistral5 discover_serve_bundle ignores unreadable/partial mmproj-F16.gguf");
      fs::remove_all(d_m5);
    }

    const auto scanned = vx::serve::scan_serve_models_dir(tmp);
    check(scanned.size() == 2, "v040: scan_serve_models_dir discovers 2 distinct bundles");

    const auto listed = vx::serve::list_cached_serve_models({}, tmp);
    check(listed.size() == 2, "v040: list_cached_serve_models finds 2 cached models");
    std::string removed_id, rm_err;
    check(!vx::serve::remove_cached_serve_model("muse", removed_id, rm_err, tmp),
          "v040: remove_cached_serve_model refuses fuzzy substring 'muse'");
    check(vx::serve::remove_cached_serve_model("muse-FITQ_T3P5", removed_id, rm_err, tmp) &&
              removed_id == "muse-fitq/muse-FITQ_T3P5",
          "v040: remove_cached_serve_model deletes unique bare match and reports stable subdir-qualified ID");
    check(vx::serve::list_cached_serve_models({}, tmp).size() == 1,
          "v040: 1 cached model remains after remove");

    // TOML + JSON config loading + parse_serve_argv integration (`--config`, `--ctx auto`, `--cors-origin`, `--alias`, typo hint)
    const fs::path cfg_toml = tmp / "vx.toml";
    const fs::path cfg_json = tmp / "vx.json";
    {
      std::ofstream(cfg_toml, std::ios::binary)
          << "[serve]\nport = 8123\ncors_origin = \"https://ui.local\"\nctx = \"auto\"\nalias = \"cfg-model\"\n";
      std::ofstream(cfg_json, std::ios::binary)
          << R"({"host":"127.0.0.1","port":8124,"no_vision":true,"models_dir":"./m"})";
    }
    std::map<std::string, std::string> kv;
    std::string cerr;
    check(vx::serve::load_serve_config_file(cfg_toml, kv, cerr) && kv["port"] == "8123" && kv["cors-origin"] == "https://ui.local",
          "v040: load_serve_config_file parses TOML");
    check(vx::serve::load_serve_config_file(cfg_json, kv, cerr) && kv["port"] == "8124" && kv["no-vision"] == "true",
          "v040: load_serve_config_file parses JSON");

    auto run_parse = [](std::vector<std::string> args) {
      std::vector<char*> ptrs;
      for (auto& s : args) ptrs.push_back(s.data());
      return vx::serve::parse_serve_argv(static_cast<int>(ptrs.size()), ptrs.data(), 0);
    };
    const auto parsed = run_parse({"--config", cfg_toml.string(), "--port", "9001"});
    check(parsed.at("port") == "9001" && parsed.at("cors-allow-origin") == "https://ui.local" &&
              parsed.at("model-id") == "cfg-model" && parsed.at("ctx-auto") == "1" && !parsed.count("ctx"),
          "v040: parse_serve_argv loads --config, CLI overrides config, normalizes --ctx auto / --cors-origin / --alias");

    bool saw_typo_hint = false;
    try {
      (void)run_parse({"--prot", "8080"});
    } catch (const std::exception& e) {
      saw_typo_hint = std::string(e.what()).find("did you mean '--port'") != std::string::npos;
    }
    check(saw_typo_hint, "v040: parse_serve_argv emits Levenshtein did-you-mean hint for unknown flag");
    fs::remove_all(tmp, ec);
  }

  // 2) Live HTTP server tests:
  //    - Async early startup (/health -> 503 {"status":"loading"} -> publish_api -> 200 {"status":"ok"})
  //    - Content-negotiated GET / (HTML WebUI vs "Ollama is running") + unconditional GET /ui
  //    - OpenAI Responses API: POST /v1/responses (non-stream + SSE + reasoning + tool_calls + previous_response_id + store:false), GET/DELETE /v1/responses/{id}
  //    - Ollama /api/embed (single + batch + dimensions) and /api/embeddings
  //    - Router Mode: multi-model catalog on /v1/models & /api/tags, POST /v1/models/load & /v1/models/unload, --cors-origin
  {
    const std::string tmpl_src =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);

    struct EmbedScriptedBackend final : ScriptedBackend {
      using ScriptedBackend::ScriptedBackend;
      bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
        out.assign(8, 0.0f);
        double n2 = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
          out[i] = static_cast<float>((tokens.empty() ? 1 : tokens[i % tokens.size()]) + static_cast<int>(i) + 1);
          n2 += static_cast<double>(out[i]) * static_cast<double>(out[i]);
        }
        const float inv = (n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
        for (float& v : out) v *= inv;
        return true;
      }
    };
    EmbedScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 4;
    sc.park_slots = 0;
    vx::serve::Scheduler sched(backend, sc);

    vx::serve::ApiConfig ac;
    ac.model_id = "qwen4-usability";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.cors_allow_origin = "*";
    hc.threads = 8;

    // Start server in async loading state (nullptr Api*)
    vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
    svr.set_loading_state(true, "qwen4-usability");
    svr.set_model_catalog({
        vx::serve::HttpModelEntry{"qwen4-usability", vx::serve::ModelMeta{}, false},
        vx::serve::HttpModelEntry{"gemma4-31b-local", vx::serve::ModelMeta{}, false},
    });
    svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      const auto j = json::parse(body);
      const std::string target = j.value("model", "");
      if (target.empty()) return vx::serve::HttpReply{400, "application/json", R"({"error":{"message":"model required"}})"};
      publish(&api);
      return vx::serve::HttpReply{200, "application/json", json{{"status", "loaded"}, {"model", target}, {"loaded", true}}.dump()};
    });
    svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      publish(nullptr);
      return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
    });
    svr.start();

    httplib::Client cli("127.0.0.1", svr.port());
    cli.set_read_timeout(10);

    // 2a. Early loading state -> /health returns 503 {"status":"loading","model":"qwen4-usability"}
    {
      auto r = cli.Get("/health");
      check(r && r->status == 503, "v040: /health returns 503 while loading");
      const json hj = json::parse(r->body);
      check(hj["status"] == "loading" && hj["model"] == "qwen4-usability", "v040: /health loading payload matches");
      check(r->get_header_value("Access-Control-Allow-Origin") == "*", "v040: default CORS header is '*'");
    }

    // 2b. Content-negotiated GET / (HTML vs Ollama plain text) + unconditional GET /ui
    {
      auto r_plain = cli.Get("/");
      check(r_plain && r_plain->status == 200 && r_plain->body == "Ollama is running",
            "v040: GET / without text/html returns Ollama plain text");
      auto r_html = cli.Get("/", httplib::Headers{{"Accept", "text/html,application/xhtml+xml"}});
      check(r_html && r_html->status == 200 &&
                r_html->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_html->body.find("CUDAXceed WebUI") != std::string::npos &&
                r_html->body.find("I18N") != std::string::npos,
            "v040: GET / with Accept: text/html serves CUDAXceed bilingual WebUI");
      auto r_ui = cli.Get("/ui");
      check(r_ui && r_ui->status == 200 &&
                r_ui->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_ui->body.find("CUDAXceed WebUI") != std::string::npos &&
                r_ui->body.find("editingState") != std::string::npos &&
                r_ui->body.find("editBanner") != std::string::npos &&
                r_ui->body.find("clearEditMode") != std::string::npos &&
                r_ui->body.find("Browser storage is full") != std::string::npos &&
                r_ui->body.find("chats.slice(0, 40)") == std::string::npos,
            "v040: GET /ui serves R2/R12 hardened CUDAXceed WebUI with editingState + #editBanner + storage-full warning");
    }

    // 2c. Publish active API -> /health becomes 200 ok; /v1/models & /api/tags list full multi-model catalog
    svr.publish_api(&api);
    {
      auto r_h = cli.Get("/health");
      check(r_h && r_h->status == 200 && json::parse(r_h->body)["status"] == "ok",
            "v040: /health flips to 200 ok after publish_api");
      auto r_m = cli.Get("/v1/models");
      check(r_m && r_m->status == 200, "v040: GET /v1/models -> 200");
      const json mj = json::parse(r_m->body);
      check(mj["data"].size() == 2 && mj["data"][0]["loaded"] == true && mj["data"][1]["loaded"] == false,
            "v040: /v1/models lists full catalog with loaded state");
      auto r_t = cli.Get("/api/tags");
      check(r_t && r_t->status == 200 && json::parse(r_t->body)["models"].size() == 2,
            "v040: /api/tags lists all catalog models");
    }

    // 2d. OpenAI Responses API: non-stream + previous_response_id + GET + DELETE + store:false + SSE
    {
      auto t1 = tok.encode("<think>step1</think>Answer One", true);
      t1.push_back(tok.data().eos);
      backend.set_script(t1);
      auto r1 = cli.Post("/v1/responses",
                         R"({"model":"qwen4-usability","instructions":"Be concise.","input":"First question","temperature":0})",
                         "application/json");
      check(r1 && r1->status == 200, "v040: POST /v1/responses non-stream -> 200");
      const json j1 = json::parse(r1->body);
      const std::string id1 = j1["id"].get<std::string>();
      check(j1["object"] == "response" && j1["status"] == "completed" && j1["output_text"] == "Answer One",
            "v040: /v1/responses returns canonical object + output_text");

      // GET /v1/responses/{id}
      auto rg = cli.Get(("/v1/responses/" + id1).c_str());
      check(rg && rg->status == 200 && json::parse(rg->body)["id"] == id1,
            "v040: GET /v1/responses/{id} retrieves stored response");

      // Multi-turn continuation via previous_response_id
      auto t2 = tok.encode("Answer Two", true);
      t2.push_back(tok.data().eos);
      backend.set_script(t2);
      auto r2 = cli.Post("/v1/responses",
                         json{{"model", "qwen4-usability"}, {"previous_response_id", id1}, {"input", "Follow up"}, {"temperature", 0}}.dump(),
                         "application/json");
      check(r2 && r2->status == 200, "v040: POST /v1/responses with previous_response_id -> 200");
      const json j2 = json::parse(r2->body);
      check(j2["previous_response_id"] == id1 && j2["output_text"] == "Answer Two",
            "v040: previous_response_id echoes and continues turn");

      // Unknown previous_response_id -> 400
      auto r_bad_prev = cli.Post("/v1/responses",
                                 R"({"model":"qwen4-usability","previous_response_id":"resp_nonexistent","input":"hi"})",
                                 "application/json");
      check(r_bad_prev && r_bad_prev->status == 400, "v040: unknown previous_response_id -> 400");

      // DELETE /v1/responses/{id} -> 200 then GET -> 404
      auto rd = cli.Delete(("/v1/responses/" + id1).c_str());
      check(rd && rd->status == 200 && json::parse(rd->body)["deleted"] == true,
            "v040: DELETE /v1/responses/{id} returns deleted=true");
      auto rg404 = cli.Get(("/v1/responses/" + id1).c_str());
      check(rg404 && rg404->status == 404, "v040: GET deleted response returns 404");

      // store: false does not persist
      auto t3 = tok.encode("Ephemeral", true);
      t3.push_back(tok.data().eos);
      backend.set_script(t3);
      auto r3 = cli.Post("/v1/responses",
                         R"({"model":"qwen4-usability","input":"temp","store":false,"temperature":0})",
                         "application/json");
      check(r3 && r3->status == 200, "v040: store:false -> 200");
      const std::string id3 = json::parse(r3->body)["id"].get<std::string>();
      auto rg3 = cli.Get(("/v1/responses/" + id3).c_str());
      check(rg3 && rg3->status == 404, "v040: store:false response is not persisted");

      // Streaming SSE /v1/responses with reasoning + text + tool_call
      const std::string s_script =
          "<think>plan</think>Hi\n<tool_call>\n<function=lookup>\n<parameter=q>\ntest\n</parameter>\n</function>\n</tool_call>";
      auto ts = tok.encode(s_script, true);
      ts.push_back(tok.data().eos);
      backend.set_script(ts);
      const json sreq = {
          {"model", "qwen4-usability"},
          {"input", "run tool"},
          {"stream", true},
          {"temperature", 0},
          {"tools", json::array({json{{"type", "function"}, {"name", "lookup"},
                                      {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
      };
      auto rs = cli.Post("/v1/responses", sreq.dump(), "application/json");
      check(rs && rs->status == 200, "v040: POST /v1/responses stream=true -> 200");
      check(rs->body.find("event: response.created\n") != std::string::npos &&
                rs->body.find("event: response.reasoning_summary_text.delta\n") != std::string::npos &&
                rs->body.find("event: response.output_text.delta\n") != std::string::npos &&
                rs->body.find("event: response.function_call_arguments.delta\n") != std::string::npos &&
                rs->body.find("event: response.completed\n") != std::string::npos,
            "v040: /v1/responses SSE emits full lifecycle events");

      // R12: Responses SSE persists stored record BEFORE emitting response.completed (0ms immediate GET + previous_response_id)
      const size_t ev_pos = rs->body.find("event: response.completed\ndata: ");
      check(ev_pos != std::string::npos, "v040-r12: found response.completed SSE event payload");
      const size_t line_start = ev_pos + std::strlen("event: response.completed\ndata: ");
      const size_t line_end = rs->body.find('\n', line_start);
      const json comp_ev = json::parse(rs->body.substr(line_start, line_end - line_start));
      const std::string sse_resp_id = comp_ev["response"]["id"].get<std::string>();
      auto r_imm = cli.Get(("/v1/responses/" + sse_resp_id).c_str());
      check(r_imm && r_imm->status == 200 && json::parse(r_imm->body)["id"] == sse_resp_id,
            "v040-r12: immediate GET /v1/responses/{id} succeeds right after SSE response.completed");
      auto t_follow = tok.encode("Continued", true);
      t_follow.push_back(tok.data().eos);
      backend.set_script(t_follow);
      auto r_follow = cli.Post("/v1/responses",
                               json{{"model", "qwen4-usability"},
                                    {"previous_response_id", sse_resp_id},
                                    {"input", "next turn"},
                                    {"temperature", 0}}.dump(),
                               "application/json");
      check(r_follow && r_follow->status == 200 && json::parse(r_follow->body)["output_text"] == "Continued",
            "v040-r12: immediate previous_response_id continuation succeeds right after SSE response.completed");
    }

    // 2e. Ollama /api/embed (single + batch + dimensions) & /api/embeddings
    {
      auto re1 = cli.Post("/api/embed", R"({"model":"qwen4-usability","input":["hello","world"],"dimensions":4})", "application/json");
      check(re1 && re1->status == 200, "v040: POST /api/embed batch -> 200");
      const json ej1 = json::parse(re1->body);
      check(ej1["embeddings"].is_array() && ej1["embeddings"].size() == 2 && ej1["embeddings"][0].size() == 4,
            "v040: /api/embed returns 2 vectors truncated to dimensions=4");

      auto re2 = cli.Post("/api/embeddings", R"({"model":"qwen4-usability","prompt":"hello"})", "application/json");
      check(re2 && re2->status == 200, "v040: POST /api/embeddings -> 200");
      const json ej2 = json::parse(re2->body);
      check(ej2["embedding"].is_array() && ej2["embedding"].size() == 8,
            "v040: /api/embeddings returns 8-dim vector");
    }

    // 2f. Router Mode POST /v1/models/unload -> /health 200 loaded:false -> POST /v1/models/load -> /health 200 ok
    {
      auto ru = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru && ru->status == 200 && json::parse(ru->body)["loaded"] == false,
            "v040: POST /v1/models/unload -> 200 unloaded");
      auto rh_un = cli.Get("/health");
      check(rh_un && rh_un->status == 200 && json::parse(rh_un->body)["loaded"] == false,
            "v040: /health reports 200 loaded=false in idle Router Mode");
      auto rl = cli.Post("/v1/models/load", R"({"model":"qwen4-usability"})", "application/json");
      check(rl && rl->status == 200 && json::parse(rl->body)["loaded"] == true,
            "v040: POST /v1/models/load reloads model");
      auto rh_re = cli.Get("/health");
      check(rh_re && rh_re->status == 200 && json::parse(rh_re->body)["status"] == "ok",
            "v040: /health is 200 ok after reload");
    }

    sched.stop();
    svr.stop();
  }

  // 3) Part B Codex R1-R12 Hardening Regressions:
  //    - bundle_discovery: incomplete split rejection, (stem, total) coexistence + invariant shard-1 stem IDs,
  //      bare m.gguf vs split m.gguf-00001-of-00002 ambiguous rm refusal, trailing-slash/`.`, repo-slug conflict refusal,
  //      multi-model subdir single-model deletion + empty subdir pruning.
  {
    const fs::path rtmp = fs::temp_directory_path() / "vx_v040_r12_hardening";
    std::error_code ec;
    fs::remove_all(rtmp, ec);
    fs::create_directories(rtmp / "org__demo", ec);
    fs::create_directories(rtmp / "org__multi", ec);
    auto write_min_gguf = [](const fs::path& p, size_t total_size = 24) {
      std::ofstream f(p, std::ios::binary);
      const uint32_t ver = 3;
      const uint64_t zero = 0;
      f.write("GGUF", 4);
      f.write(reinterpret_cast<const char*>(&ver), 4);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      if (total_size > 24) {
        std::string pad(total_size - 24, '\0');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }
    };
    {
      // Incomplete split (missing shard 2) must be rejected
      write_min_gguf(rtmp / "broken-00001-of-00002.gguf");
      // Coexisting (coex, 2) and (coex, 3) split groups
      write_min_gguf(rtmp / "coex-00001-of-00002.gguf");
      write_min_gguf(rtmp / "coex-00002-of-00002.gguf");
      write_min_gguf(rtmp / "coex-00001-of-00003.gguf");
      write_min_gguf(rtmp / "coex-00002-of-00003.gguf");
      write_min_gguf(rtmp / "coex-00003-of-00003.gguf");
      // Single m.gguf + split m.gguf-00001-of-00002.gguf collision
      write_min_gguf(rtmp / "m.gguf");
      write_min_gguf(rtmp / "m.gguf-00001-of-00002.gguf");
      write_min_gguf(rtmp / "m.gguf-00002-of-00002.gguf");
      // Repo-slug vs root model conflict
      write_min_gguf(rtmp / "org__demo.gguf");
      write_min_gguf(rtmp / "org__demo" / "inner.gguf");
      // Multi-model subdir
      write_min_gguf(rtmp / "org__multi" / "a.gguf");
      std::ofstream(rtmp / "org__multi" / "a.gguf.vx_rev", std::ios::binary) << "revA";
      write_min_gguf(rtmp / "org__multi" / "b.gguf");
    }

    check(vx::serve::discover_serve_bundle(rtmp / "broken-00001-of-00002.gguf").model_path.empty(),
          "v040-r12: discover_serve_bundle rejects incomplete split GGUF");
    const auto scanned = vx::serve::scan_serve_models_dir(rtmp);
    auto has_id = [&](std::string_view id) {
      return std::any_of(scanned.begin(), scanned.end(), [&](const auto& b) { return b.model_id == id; });
    };
    check(!has_id("broken-00001-of-00002") && !has_id("broken"),
          "v040-r12: scan_serve_models_dir rejects incomplete split GGUF");
    check(has_id("coex-00001-of-00002") && has_id("coex-00001-of-00003"),
          "v040-r12: coexisting (stem, 2) and (stem, 3) split groups get distinct invariant shard-1 IDs");

    std::string rem_id, rem_err;
    check(!vx::serve::remove_cached_serve_model("m.gguf", rem_id, rem_err, rtmp) &&
              rem_err.find("ambiguous") != std::string::npos,
          "v040-r12: remove_cached_serve_model refuses ambiguous bare m.gguf colliding with split short stem");
    check(!vx::serve::remove_cached_serve_model("org__demo", rem_id, rem_err, rtmp) &&
              rem_err.find("hf:org/repo") != std::string::npos,
          "v040-r12: remove_cached_serve_model refuses bare org__demo colliding with repo dir and root model");
    check(vx::serve::remove_cached_serve_model("hf:org/demo", rem_id, rem_err, rtmp) &&
              !fs::exists(rtmp / "org__demo", ec) && fs::exists(rtmp / "org__demo.gguf", ec),
          "v040-r12: explicit hf:org/demo removes repo dir without touching root org__demo.gguf");

    const fs::path trailing_slash = rtmp / "";
    const fs::path dot_root = rtmp / ".";
    check(vx::serve::remove_cached_serve_model("coex-00001-of-00002", rem_id, rem_err, trailing_slash) &&
              !fs::exists(rtmp / "coex-00001-of-00002.gguf", ec) &&
              !fs::exists(rtmp / "coex-00002-of-00002.gguf", ec) &&
              fs::exists(rtmp / "coex-00001-of-00003.gguf", ec),
          "v040-r12: trailing-slash remove deletes only target (stem, 2) split shards");
    const auto after_del = vx::serve::scan_serve_models_dir(rtmp);
    check(std::any_of(after_del.begin(), after_del.end(),
                      [](const auto& b) { return b.model_id == "coex-00001-of-00003"; }),
          "v040-r12: sibling split retains invariant shard-1 stem ID after deletion");

    check(vx::serve::remove_cached_serve_model("a", rem_id, rem_err, dot_root) &&
              !fs::exists(rtmp / "org__multi" / "a.gguf", ec) &&
              !fs::exists(rtmp / "org__multi" / "a.gguf.vx_rev", ec) &&
              fs::exists(rtmp / "org__multi" / "b.gguf", ec),
          "v040-r12: removing single model in multi-model subdir preserves sibling and cleans .vx_rev");
    check(vx::serve::remove_cached_serve_model("org__multi/b", rem_id, rem_err, rtmp) &&
              !fs::exists(rtmp / "org__multi", ec),
          "v040-r12: removing last model in subdir prunes empty directory");

    fs::remove_all(rtmp, ec);
  }

  // 4) Part B Codex R12: Initial startup load serialization under swap_mu with concurrent /v1/models/load
  {
    const std::string tmpl_src = "{%- for m in messages -%}{{ m['content'] }}{%- endfor -%}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 2;
    sc.park_slots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "init-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;

    vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
    svr.set_loading_state(true, "init-model");
    std::atomic<bool> init_done{false};
    std::atomic<bool> swap_saw_init_done{false};
    svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
      swap_saw_init_done.store(init_done.load(std::memory_order_acquire), std::memory_order_release);
      publish(&api);
      return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","loaded":true,"model":"second-model"})"};
    });
    svr.start();

    std::string init_err;
    std::thread init_th([&]() {
      (void)svr.load_initial_api(
          "init-model",
          [&]() -> vx::serve::Api* {
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
            init_done.store(true, std::memory_order_release);
            return &api;
          },
          init_err);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    httplib::Client cli_h("127.0.0.1", svr.port());
    cli_h.set_read_timeout(10);
    auto r_h = cli_h.Get("/health");
    check(r_h && r_h->status == 503 && json::parse(r_h->body)["status"] == "loading",
          "v040-r12: /health returns 503 loading while load_initial_api is active");

    // Fire concurrent /v1/models/load while load_initial_api holds swap_mu -> must serialize strictly after init_done!
    auto r_l = cli_h.Post("/v1/models/load", R"({"model":"second-model"})", "application/json");
    init_th.join();
    check(r_l && r_l->status == 200 && swap_saw_init_done.load(),
          "v040-r12: /v1/models/load serializes cleanly behind load_initial_api under swap_mu");

    sched.stop();
    svr.stop();
  }

  // 5) Codex R1 P0/P1 Hardening Regressions (Part B):
  //    - P0-1: Cache-external symlink/junction deletion guard in bundle_discovery
  //    - AXD P0-2: Stable directory-qualified IDs in scan_serve_models_dir + bare rm ambiguity
  //    - P1-6: Single-model unload refused (501) when no swap_fn is registered
  //    - P1-8: /v1/responses validates model (404 unknown without unloading live model) & records actual runtime model_id
  //    - P1-9: HttpServer shutdown during initial load + waiting /v1/models/load finishes cleanly with zero deadlock
  //    - P1-10: Unified WebUI auto-loads unloaded model before chat + multi-tab localStorage sync
  //    - P1-16: parallel_tool_calls:false enforces <=1 tool call + interleaved Text A -> Tool -> Text B in Responses SSE
  {
    // 5a. P0-1 & AXD P0-2 in bundle_discovery
    const fs::path p0tmp = fs::temp_directory_path() / "vx_codex_r1_partb_disc";
    const fs::path cache_d = p0tmp / "cache";
    const fs::path outside_d = p0tmp / "outside_secret";
    std::error_code ec;
    fs::remove_all(p0tmp, ec);
    fs::create_directories(cache_d, ec);
    fs::create_directories(outside_d, ec);
    auto write_min_gguf = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary);
      const uint32_t ver = 3;
      const uint64_t zero = 0;
      f.write("GGUF", 4);
      f.write(reinterpret_cast<const char*>(&ver), 4);
      f.write(reinterpret_cast<const char*>(&zero), 8);
      f.write(reinterpret_cast<const char*>(&zero), 8);
    };
    write_min_gguf(outside_d / "secret.gguf");
    const fs::path link_repo = cache_d / "ext__repo";
    bool link_ok = false;
#if defined(_WIN32)
    {
      const std::string cmd = "cmd /c mklink /J \"" + vx::platform::path_to_utf8(link_repo) + "\" \"" +
                              vx::platform::path_to_utf8(outside_d) + "\" >NUL 2>&1";
      link_ok = (std::system(cmd.c_str()) == 0);
    }
#else
    fs::create_directory_symlink(outside_d, link_repo, ec);
    link_ok = !ec;
#endif
    if (link_ok) {
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("hf:ext/repo", rid, rerr, cache_d) &&
                fs::exists(outside_d / "secret.gguf", ec),
            "P0-1(serve): remove_cached_serve_model(hf:ext/repo) refuses cache-external symlink/junction");
      check(!vx::serve::remove_cached_serve_model("ext__repo/secret", rid, rerr, cache_d) &&
                fs::exists(outside_d / "secret.gguf", ec),
            "P0-1(serve): remove_cached_serve_model refuses file inside cache-external symlink/junction");
      fs::remove(link_repo, ec);
    }

    fs::create_directories(cache_d / "b__repo", ec);
    write_min_gguf(cache_d / "b__repo" / "m.gguf");
    const auto s1 = vx::serve::scan_serve_models_dir(cache_d);
    check(s1.size() == 1 && s1[0].model_id == "b__repo/m",
          "AXD P0-2(serve): lone subdir model gets stable ID 'b__repo/m'");
    fs::create_directories(cache_d / "a__repo", ec);
    write_min_gguf(cache_d / "a__repo" / "m.gguf");
    const auto s2 = vx::serve::scan_serve_models_dir(cache_d);
    check(s2.size() == 2 &&
              std::any_of(s2.begin(), s2.end(), [](const auto& b) { return b.model_id == "a__repo/m"; }) &&
              std::any_of(s2.begin(), s2.end(), [](const auto& b) { return b.model_id == "b__repo/m"; }),
          "AXD P0-2(serve): adding a__repo/m.gguf keeps b__repo/m ID invariant");
    std::string rid, rerr;
    check(!vx::serve::remove_cached_serve_model("m", rid, rerr, cache_d) &&
              rerr.find("ambiguous") != std::string::npos,
          "AXD P0-2(serve): bare rm 'm' refuses when ambiguous across subdirs");
    write_min_gguf(cache_d / "m.gguf");
    check(vx::serve::remove_cached_serve_model("m", rid, rerr, cache_d) && rid == "m" &&
              !fs::exists(cache_d / "m.gguf", ec) &&
              fs::exists(cache_d / "a__repo" / "m.gguf", ec) &&
              fs::exists(cache_d / "b__repo" / "m.gguf", ec),
          "AXD P0-2(serve): bare rm 'm' deletes ONLY exact root match");
    fs::remove_all(p0tmp, ec);

    // 5b. P1-6 (unload without swap_fn -> 501), P1-8 (/v1/responses unknown model 404 + actual model_id),
    //     P1-10 (WebUI auto-load + multi-tab sync), P1-16 (parallel_tool_calls:false + interleaved Text A -> Tool -> Text B)
    const std::string tmpl_src =
        "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 2;
    sc.park_slots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "actual-runtime-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 4;
    vx::serve::HttpServer svr(&api, hc);
    // Register unload WITHOUT swap_fn -> must refuse 501 (P1-6)
    svr.set_unload_handler([](std::function<void(vx::serve::Api*)>) -> vx::serve::HttpReply {
      return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded"})"};
    });
    svr.start();
    httplib::Client cli("127.0.0.1", svr.port());
    cli.set_read_timeout(10);

    auto r_un501 = cli.Post("/v1/models/unload", "{}", "application/json");
    check(r_un501 && r_un501->status == 501,
          "P1-6(serve): POST /v1/models/unload returns 501 when swap_fn is absent");

    // P1-4: single-model mode /v1/responses accepts any model alias string (matching /v1/chat/completions)
    // and records the actual runtime model_id; Router Mode (non-empty catalog) rejects unknown models with 404.
    auto tok_alias = tok.encode("AliasOK", true);
    tok_alias.push_back(tok.data().eos);
    backend.set_script(tok_alias);
    auto r_alias1 = cli.Post("/v1/responses", R"({"model":"codex-default-alias","input":"hi","temperature":0})", "application/json");
    auto r_alias2 = cli.Post("/v1/responses", R"({"model":"codex-default-alias","input":"hi","temperature":0,"stream":true})", "application/json");
    check(r_alias1 && r_alias1->status == 200 && json::parse(r_alias1->body)["model"] == "actual-runtime-model" &&
              r_alias2 && r_alias2->status == 200,
          "P1-4(serve): /v1/responses accepts single-model alias and reports actual runtime model_id");
    auto r_ok_health = cli.Get("/health");
    check(r_ok_health && r_ok_health->status == 200,
          "P1-4(serve): live model remains healthy after aliased /v1/responses request");

    // P1-8: omitted model returns actual runtime model_id in non-stream and stream
    auto tok_hi = tok.encode("Hello", true);
    tok_hi.push_back(tok.data().eos);
    backend.set_script(tok_hi);
    auto r_def = cli.Post("/v1/responses", R"({"input":"hi","temperature":0})", "application/json");
    check(r_def && r_def->status == 200 && json::parse(r_def->body)["model"] == "actual-runtime-model",
          "P1-8(serve): /v1/responses non-stream reports actual runtime model_id");

    // P1-16: parallel_tool_calls:false enforces <=1 tool call even under non-strict tool_choice=auto
    auto tok_2tc = tok.encode(
        "<tool_call>\n<function=lookup>\n<parameter=q>\nfirst\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=lookup>\n<parameter=q>\nsecond\n</parameter>\n</function>\n</tool_call>",
        true);
    tok_2tc.push_back(tok.data().eos);
    backend.set_script(tok_2tc);
    const json p_req = {
        {"model", "actual-runtime-model"},
        {"messages", {{{"role", "user"}, {"content", "call tools"}}}},
        {"parallel_tool_calls", false},
        {"temperature", 0},
        {"tools", json::array({json{{"type", "function"},
                                    {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}}})},
    };
    auto r_np = cli.Post("/v1/chat/completions", p_req.dump(), "application/json");
    check(r_np && r_np->status == 200 && json::parse(r_np->body)["choices"][0]["message"]["tool_calls"].size() == 1,
          "P1-16(serve): parallel_tool_calls=false limits non-strict auto tool calls to at most 1");

    // P1-16: Interleaved Text A -> Tool call -> Text B in /v1/responses SSE produces distinct message IDs & per-segment text
    auto tok_il = tok.encode(
        "PartA<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>PartB",
        true);
    tok_il.push_back(tok.data().eos);
    backend.set_script(tok_il);
    const json il_req = {
        {"model", "actual-runtime-model"},
        {"input", "interleave"},
        {"stream", true},
        {"temperature", 0},
        {"tools", json::array({json{{"type", "function"}, {"name", "lookup"},
                                    {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
    };
    auto r_il = cli.Post("/v1/responses", il_req.dump(), "application/json");
    check(r_il && r_il->status == 200, "P1-16(serve): interleaved /v1/responses stream -> 200");
    {
      const size_t pos = r_il->body.find("event: response.completed\ndata: ");
      check(pos != std::string::npos, "P1-16(serve): interleaved stream ends with response.completed");
      const size_t ls = pos + std::strlen("event: response.completed\ndata: ");
      const size_t le = r_il->body.find('\n', ls);
      const json ev = json::parse(r_il->body.substr(ls, le - ls));
      const json& out = ev["response"]["output"];
      check(ev["response"]["model"] == "actual-runtime-model" && out.is_array() && out.size() == 3 &&
                out[0]["type"] == "message" && out[0]["content"][0]["text"] == "PartA" &&
                out[1]["type"] == "function_call" &&
                out[2]["type"] == "message" && out[2]["content"][0]["text"] == "PartB" &&
                out[0]["id"] != out[2]["id"],
            "P1-16(serve): interleaved Text A -> Tool -> Text B produces distinct message IDs & per-segment text");
    }

    // P1-10 + R3 P0-1/P0-2/P1-5: Unified WebUI includes Web Lock serialization, message tombstones, zero text-length heuristic
    auto r_ui = cli.Get("/ui");
    check(r_ui && r_ui->status == 200 &&
              r_ui->body.find("loadedModels") != std::string::npos &&
              r_ui->body.find("needsLoad") != std::string::npos &&
              r_ui->body.find("cx_chat_migrated_v2") != std::string::npos &&
              r_ui->body.find("withStorageLock") != std::string::npos &&
              r_ui->body.find("navigator.locks") != std::string::npos &&
              r_ui->body.find("deletedMsgIds") != std::string::npos &&
              r_ui->body.find("parentUserMsgId") != std::string::npos &&
              r_ui->body.find("sameChatContent") != std::string::npos &&
              r_ui->body.find("Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0") != std::string::npos &&
              r_ui->body.find("parsedMaxTok >= 1") != std::string::npos &&
              r_ui->body.find("replaceMsgId") != std::string::npos &&
              r_ui->body.find("sawDone && sawFinishReason") != std::string::npos &&
              r_ui->body.find("hasFinalOutput") != std::string::npos &&
              r_ui->body.find("buildEffectiveChat") != std::string::npos &&
              r_ui->body.find("sendingPending") != std::string::npos &&
              r_ui->body.find("activeSendToken") != std::string::npos &&
              r_ui->body.find("baseDiskRev") != std::string::npos &&
              r_ui->body.find("chatDrafts") != std::string::npos &&
              r_ui->body.find("storageWarnBanner") != std::string::npos &&
              r_ui->body.find("recoveredDraftBanner") != std::string::npos &&
              r_ui->body.find("recoveredDrafts") != std::string::npos &&
              r_ui->body.find("_saveFailed") != std::string::npos &&
              r_ui->body.find("draftEpoch") != std::string::npos &&
              r_ui->body.find("showEditConflictBanner") != std::string::npos &&
              r_ui->body.find("edit_conflict") != std::string::npos &&
              r_ui->body.find("pinnedChatId") != std::string::npos &&
              r_ui->body.find("cm.text.length > ex.text.length") == std::string::npos &&
              r_ui->body.find("chosenModel !== \"default\"") == std::string::npos,
          "R3/R4/R5 + BX WebUI(serve): Unified WebUI includes Web Lock serialization, tombstones, final-output Regen guard, _dirty merge, send guard, draftEpoch, foreign-edit block, and quota fallback");

    // R2 Hygiene #9 + R3 P1-4: Default HttpConfig CORS is disabled (""), SAME-ORIGIN browser POSTs SUCCEED (200)
    // without emitting ACAO, while CROSS-ORIGIN browser POSTs are BLOCKED (403 forbidden_origin)!
    {
      vx::serve::HttpConfig default_hc;
      default_hc.host = "127.0.0.1";
      default_hc.port = 0;
      check(default_hc.cors_allow_origin.empty(),
            "R2 Hygiene #9: default HttpConfig::cors_allow_origin is empty per SECURITY.md");

      vx::serve::HttpServer svr_same(api, default_hc);
      svr_same.set_model_catalog({vx::serve::HttpModelEntry{"actual-runtime-model", vx::serve::ModelMeta{}, true}});
      svr_same.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(&api);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"actual-runtime-model","loaded":true})"};
      });
      svr_same.start();

      httplib::Client cs("127.0.0.1", svr_same.port());
      cs.set_read_timeout(10);
      const std::string same_origin = "http://127.0.0.1:" + std::to_string(svr_same.port());
      const httplib::Headers h_same = {{"Origin", same_origin}};

      auto ru_def = cs.Get("/ui");
      check(ru_def && ru_def->status == 200, "R3 P1-4: default server GET /ui -> 200");
      auto rm_def = cs.Get("/v1/models", h_same);
      check(rm_def && rm_def->status == 200 && rm_def->get_header_value("Access-Control-Allow-Origin").empty(),
            "R3 P1-4: same-origin GET /v1/models -> 200 without Access-Control-Allow-Origin");
      auto rload_same = cs.Post("/v1/models/load", h_same, R"({"model":"actual-runtime-model"})", "application/json");
      check(rload_same && rload_same->status == 200 && rload_same->get_header_value("Access-Control-Allow-Origin").empty(),
            "R3 P1-4: same-origin POST /v1/models/load -> 200 under default cors_allow_origin=\"\"");

      auto chat_toks = tok.encode("SameOriginOK", true);
      chat_toks.push_back(tok.data().eos);
      backend.set_script(chat_toks);
      auto rchat_same = cs.Post("/v1/chat/completions", h_same,
                                R"({"model":"actual-runtime-model","messages":[{"role":"user","content":"hi"}],"temperature":0})",
                                "application/json");
      check(rchat_same && rchat_same->status == 200 && rchat_same->get_header_value("Access-Control-Allow-Origin").empty(),
            "R3 P1-4: same-origin POST /v1/chat/completions -> 200 under default cors_allow_origin=\"\"");

      // Cross-origin, wrong-port, and null origins MUST still be rejected with 403 forbidden_origin!
      auto r_evil = cs.Post("/v1/chat/completions", httplib::Headers{{"Origin", "http://evil.example"}},
                            R"({"model":"actual-runtime-model","messages":[{"role":"user","content":"hi"}]})",
                            "application/json");
      check(r_evil && r_evil->status == 403 && r_evil->body.find("forbidden_origin") != std::string::npos,
            "R3 P1-4: cross-origin http://evil.example rejected with 403 forbidden_origin");
      auto r_port = cs.Post("/v1/chat/completions", httplib::Headers{{"Origin", "http://127.0.0.1:9"}},
                            R"({"model":"actual-runtime-model","messages":[{"role":"user","content":"hi"}]})",
                            "application/json");
      check(r_port && r_port->status == 403 && r_port->body.find("forbidden_origin") != std::string::npos,
            "R3 P1-4: mismatched-port localhost Origin rejected with 403 forbidden_origin");
      auto r_null = cs.Post("/v1/models/load", httplib::Headers{{"Origin", "null"}},
                            R"({"model":"actual-runtime-model"})", "application/json");
      check(r_null && r_null->status == 403 && r_null->body.find("forbidden_origin") != std::string::npos,
            "R3 P1-4: Origin: null rejected with 403 forbidden_origin");

      svr_same.stop();

      svr.set_model_catalog({vx::serve::HttpModelEntry{"other-model", vx::serve::ModelMeta{}, false}});
      auto rm = cli.Get("/v1/models");
      check(rm && rm->status == 200, "R2 Hygiene #9: GET /v1/models active-not-in-catalog -> 200");
      const json mj = json::parse(rm->body);
      check(mj["data"].is_array() && mj["data"].size() == 2 && mj["data"][0].is_object() &&
                mj["data"][0]["id"] == "actual-runtime-model" && mj["data"][0]["loaded"] == true,
            "R2 Hygiene #9: active model not in catalog inserts a single valid JSON object at data[0]");
    }

    sched.stop();
    svr.stop();

    // 5d. Codex R2 P1-4 + P1-5:
    //     - Concurrent streaming /v1/responses on Api A + auto-swap to DISTINCT Api B waits for stream A to complete!
    //     - Server-lifetime ResponseStore survives A -> B -> A swaps (with destroyed & recreated Api A2) and partitions by model_id!
    //     - Cancelled /v1/responses SSE stream emits response.incomplete (reason=cancelled), NEVER response.completed, and is NOT stored!
    {
      vx::serve::SchedConfig sc2;
      sc2.max_active = 4;
      sc2.park_slots = 0;

      auto be_a = std::make_unique<ScriptedBackend>(tok.n_vocab(), tok.data().eos);
      be_a->decode_delay_ms = 12;
      auto s_toks = tok.encode("StreamA_01 StreamA_02 StreamA_03 StreamA_04 END_A", true);
      s_toks.push_back(tok.data().eos);
      be_a->set_script(s_toks);
      auto sched_a = std::make_unique<vx::serve::Scheduler>(*be_a, sc2);
      vx::serve::ApiConfig ac_a;
      ac_a.model_id = "model-a";
      ac_a.thinking_default = false;
      ac_a.reuse = false;
      auto api_a = std::make_unique<vx::serve::Api>(*sched_a, tok, &tmpl, trie, ac_a);

      auto be_b = std::make_unique<ScriptedBackend>(tok.n_vocab(), tok.data().eos);
      auto b_toks = tok.encode("ReplyFromModelB", true);
      b_toks.push_back(tok.data().eos);
      be_b->set_script(b_toks);
      auto sched_b = std::make_unique<vx::serve::Scheduler>(*be_b, sc2);
      vx::serve::ApiConfig ac_b;
      ac_b.model_id = "model-b";
      ac_b.thinking_default = false;
      ac_b.reuse = false;
      auto api_b = std::make_unique<vx::serve::Api>(*sched_b, tok, &tmpl, trie, ac_b);

      std::unique_ptr<ScriptedBackend> be_a2;
      std::unique_ptr<vx::serve::Scheduler> sched_a2;
      std::unique_ptr<vx::serve::Api> api_a2;

      vx::serve::HttpConfig hc2;
      hc2.host = "127.0.0.1";
      hc2.port = 0;
      hc2.threads = 8;
      vx::serve::HttpServer svr_r2(*api_a, hc2);
      svr_r2.set_model_catalog({
          vx::serve::HttpModelEntry{"model-a", vx::serve::ModelMeta{}, true},
          vx::serve::HttpModelEntry{"model-b", vx::serve::ModelMeta{}, false},
      });
      std::atomic<bool> swap_tore_down_a{false};
      svr_r2.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        const auto j = json::parse(body);
        const std::string target = j.value("model", "");
        if (target == "model-b") {
          // publish(nullptr) MUST block until active stream on model-a completes!
          publish(nullptr);
          if (sched_a) sched_a->stop();
          api_a.reset();
          sched_a.reset();
          be_a.reset();
          swap_tore_down_a.store(true, std::memory_order_release);
          publish(api_b.get());
          return vx::serve::HttpReply{200, "application/json", R"({"status":"swapped","model":"model-b","loaded":true})"};
        }
        if (target == "model-a") {
          publish(nullptr);
          be_a2 = std::make_unique<ScriptedBackend>(tok.n_vocab(), tok.data().eos);
          auto a2_toks = tok.encode("ContinuedOnModelA2", true);
          a2_toks.push_back(tok.data().eos);
          be_a2->set_script(a2_toks);
          sched_a2 = std::make_unique<vx::serve::Scheduler>(*be_a2, sc2);
          api_a2 = std::make_unique<vx::serve::Api>(*sched_a2, tok, &tmpl, trie, ac_a);
          publish(api_a2.get());
          return vx::serve::HttpReply{200, "application/json", R"({"status":"swapped","model":"model-a","loaded":true})"};
        }
        return vx::serve::HttpReply{404, "application/json", R"({"error":{"message":"unknown model"}})"};
      });
      svr_r2.start();

      // Thread 1: long streaming /v1/responses on model-a (store=true)
      std::string stream_a_body;
      int stream_a_status = 0;
      std::thread t_stream_a([&]() {
        httplib::Client ca("127.0.0.1", svr_r2.port());
        ca.set_read_timeout(10);
        auto r = ca.Post("/v1/responses",
                         R"({"model":"model-a","input":"say long text","stream":true,"store":true,"temperature":0})",
                         "application/json");
        if (r) {
          stream_a_status = r->status;
          stream_a_body = r->body;
        }
      });

      // Wait until model-a is actively mid-stream before issuing concurrent auto-swap to model-b!
      for (int i = 0; i < 200 && be_a && be_a->decode_calls.load(std::memory_order_acquire) < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      httplib::Client cb("127.0.0.1", svr_r2.port());
      cb.set_read_timeout(10);
      auto r_b = cb.Post("/v1/responses",
                         R"({"model":"model-b","input":"hello B","temperature":0})",
                         "application/json");
      t_stream_a.join();

      check(stream_a_status == 200 &&
                stream_a_body.find("END_A") != std::string::npos &&
                stream_a_body.find("event: response.completed\n") != std::string::npos &&
                stream_a_body.find("event: response.incomplete\n") == std::string::npos,
            "R2 P1-4: concurrent auto-swap waits for active stream on model-a to finish cleanly with response.completed");
      check(r_b && r_b->status == 200 && json::parse(r_b->body)["model"] == "model-b" &&
                json::parse(r_b->body)["output_text"] == "ReplyFromModelB" && swap_tore_down_a.load(),
            "R2 P1-4: after stream A finishes, swap cleanly activates distinct Api model-b");

      // Extract response ID saved by model-a before model-a was destroyed!
      const size_t cpos = stream_a_body.find("event: response.completed\ndata: ");
      check(cpos != std::string::npos, "R2 P1-5: found response.completed payload from model-a");
      const size_t cls = cpos + std::strlen("event: response.completed\ndata: ");
      const size_t cle = stream_a_body.find('\n', cls);
      const std::string id_a = json::parse(stream_a_body.substr(cls, cle - cls))["response"]["id"].get<std::string>();

      // While model-b is active, cross-model previous_response_id must be rejected with 400!
      auto r_cross = cb.Post("/v1/responses",
                             json{{"model", "model-b"}, {"previous_response_id", id_a}, {"input", "wrong model"}}.dump(),
                             "application/json");
      check(r_cross && r_cross->status == 400,
            "R2 P1-5: previous_response_id from model-a is rejected on model-b (model_id partition)");

      // Swap back to a BRAND-NEW Api instance for model-a (api_a2) -> GET and previous_response_id MUST SUCCEED!
      auto r_get_a = cb.Get(("/v1/responses/" + id_a).c_str());
      check(r_get_a && r_get_a->status == 200 && json::parse(r_get_a->body)["id"] == id_a,
            "R2 P1-5: GET /v1/responses/{id} survives model-a destruction across swap to model-b");
      auto r_cont_a2 = cb.Post("/v1/responses",
                               json{{"model", "model-a"},
                                    {"previous_response_id", id_a},
                                    {"input", "follow up after swap back"},
                                    {"temperature", 0}}.dump(),
                               "application/json");
      check(r_cont_a2 && r_cont_a2->status == 200 &&
                json::parse(r_cont_a2->body)["model"] == "model-a" &&
                json::parse(r_cont_a2->body)["previous_response_id"] == id_a &&
                json::parse(r_cont_a2->body)["output_text"] == "ContinuedOnModelA2",
            "R2 P1-5: A -> B -> A swap into brand-new Api instance preserves previous_response_id history");

      // P1-4 Cancelled streaming /v1/responses: cancel mid-stream via POST /v1/cancel!
      be_a2->decode_delay_ms = 25;
      auto slow_cancel_toks = tok.encode("One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve", true);
      slow_cancel_toks.push_back(tok.data().eos);
      be_a2->set_script(slow_cancel_toks);
      be_a2->decode_calls.store(0, std::memory_order_release);

      std::string cancel_body;
      int cancel_status = 0;
      std::atomic<uint64_t> cancel_req_id{0};
      std::thread t_cancel_stream([&]() {
        httplib::Client cc("127.0.0.1", svr_r2.port());
        cc.set_read_timeout(10);
        httplib::Request creq;
        creq.method = "POST";
        creq.path = "/v1/responses";
        creq.body = R"({"model":"model-a","input":"long cancel test","stream":true,"store":true,"temperature":0})";
        creq.headers.emplace("Content-Type", "application/json");
        creq.response_handler = [&](const httplib::Response& resp) {
          cancel_status = resp.status;
          const std::string hdr_rid = resp.get_header_value("X-VX-Request");
          if (!hdr_rid.empty()) cancel_req_id.store(std::stoull(hdr_rid), std::memory_order_release);
          return true;
        };
        creq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) {
          cancel_body.append(data, len);
          return true;
        };
        auto r = cc.send(creq);
        (void)r;
      });
      for (int i = 0; i < 200 && (cancel_req_id.load(std::memory_order_acquire) == 0 ||
                                  be_a2->decode_calls.load(std::memory_order_acquire) < 2);
           ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      const uint64_t cancel_rid = cancel_req_id.load(std::memory_order_acquire);
      check(cancel_rid > 0, "R2 P1-4(cancel): captured active X-VX-Request id for mid-stream cancel");
      auto r_can = cb.Post("/v1/cancel", json{{"request", cancel_rid}}.dump(), "application/json");
      check(r_can && r_can->status == 200, "R2 P1-4(cancel): POST /v1/cancel -> 200");
      t_cancel_stream.join();

      check(cancel_status == 200 &&
                cancel_body.find("event: response.incomplete\n") != std::string::npos &&
                cancel_body.find("\"reason\":\"cancelled\"") != std::string::npos &&
                cancel_body.find("event: response.completed\n") == std::string::npos,
            "R2 P1-4(cancel): cancelled Responses SSE emits response.incomplete (reason=cancelled) and NEVER response.completed");
      const size_t icpos = cancel_body.find("event: response.incomplete\ndata: ");
      check(icpos != std::string::npos, "R2 P1-4(cancel): found response.incomplete payload");
      const size_t icls = icpos + std::strlen("event: response.incomplete\ndata: ");
      const size_t icle = cancel_body.find('\n', icls);
      const std::string cancelled_id = json::parse(cancel_body.substr(icls, icle - icls))["response"]["id"].get<std::string>();
      auto r_get_can = cb.Get(("/v1/responses/" + cancelled_id).c_str());
      check(r_get_can && r_get_can->status == 404,
            "R2 P1-4(cancel): cancelled response is NOT persisted as completed in ResponseStore");

      if (sched_a) sched_a->stop();
      if (sched_b) sched_b->stop();
      if (sched_a2) sched_a2->stop();
      svr_r2.stop();
    }

    // 5c. P1-9: Shutdown deadlock test (state_mu -> swap_mu inversion fixed!)
    {
      vx::serve::HttpServer svr_dl(static_cast<vx::serve::Api*>(nullptr), hc);
      svr_dl.set_loading_state(true, "slow-init");
      std::mutex gate_mu;
      std::condition_variable gate_cv;
      bool release_init = false;
      std::atomic<bool> in_loader{false};
      svr_dl.set_swap_handler([](const std::string&, std::function<void(vx::serve::Api*)>) -> vx::serve::HttpReply {
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded"})"};
      });
      svr_dl.start();

      std::string dl_err;
      std::thread t_init([&]() {
        (void)svr_dl.load_initial_api(
            "slow-init",
            [&]() -> vx::serve::Api* {
              in_loader.store(true, std::memory_order_release);
              std::unique_lock lk(gate_mu);
              gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return release_init; });
              return nullptr;
            },
            dl_err);
      });
      while (!in_loader.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }

      std::atomic<int> load_status{0};
      std::thread t_load([&]() {
        httplib::Client c2("127.0.0.1", svr_dl.port());
        c2.set_read_timeout(5);
        auto r = c2.Post("/v1/models/load", R"({"model":"other"})", "application/json");
        load_status.store(r ? r->status : -1, std::memory_order_release);
      });
      std::this_thread::sleep_for(std::chrono::milliseconds(40));

      // Trigger stop() while t_init holds swap_mu and t_load is blocked on load_cv inside wait_for_initial_load_and_lock_swap!
      // Previously this caused a hard ABBA deadlock (state_mu -> swap_mu vs swap_mu -> state_mu)!
      std::thread t_stop([&]() { svr_dl.stop(); });
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      {
        std::lock_guard lk(gate_mu);
        release_init = true;
      }
      gate_cv.notify_all();
      t_init.join();
      t_load.join();
      t_stop.join();
      check(load_status.load() == 503 || load_status.load() == -1,
            "P1-9(serve): shutdown during active load_initial_api + queued /v1/models/load completes without deadlock");
    }
  }
}

void test_v100_wave2_serve_convergence() {
  // 1. PR #58 logprobs.h token_logprob exactness, tie-break, and floor clamping
  {
    const float logits[4] = {1.0f, 3.0f, 3.0f, -1e9f};
    const auto lp = vx::serve::token_logprob(logits, 4, 1, 3);
    check(lp.token == 1, "logprobs: chosen token id preserved");
    check(lp.top.size() == 3, "logprobs: top_k returns 3 entries");
    check(lp.top[0].first == 1 && lp.top[1].first == 2 && lp.top[2].first == 0,
          "logprobs: descending logit order with lowest-id tie-break");
    check(std::fabs(lp.logprob - lp.top[0].second) < 1e-6f, "logprobs: chosen matches top[0]");
    check(lp.logprob < 0.0f && lp.logprob > -1.0f, "logprobs: finite negative log-probability");
    const auto lp_empty = vx::serve::token_logprob(nullptr, 0, 0, 5);
    check(lp_empty.logprob == vx::serve::kLogprobFloor && lp_empty.top.empty(),
          "logprobs: null/empty returns kLogprobFloor");
  }
  // 2. remote_image.h strict SSRF validation (loopback, metadata, userinfo, file://, disabled)
  {
    std::vector<uint8_t> out_img;
    std::string img_err;
    int http_st = 0;
    check(!vx::serve::fetch_remote_image_ssrf_safe("file:///etc/passwd", 1024, out_img, img_err, &http_st) && http_st == 400,
          "remote_image: blocks file:// scheme");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://user:pass@8.8.8.8/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "remote_image: blocks credentialed URL");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://127.0.0.1:8080/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "remote_image: blocks IPv4 loopback");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://169.254.169.254/latest/meta-data", 1024, out_img, img_err, &http_st) && http_st == 400,
          "remote_image: blocks cloud metadata link-local");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://[::1]/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "remote_image: blocks IPv6 loopback");
    check(!vx::serve::fetch_remote_image_ssrf_safe("https://8.8.8.8/a.png", 1024, out_img, img_err, &http_st, false) && http_st == 400,
          "remote_image: respects allow_remote=false");
  }
  // 3. think_tracker.h fenced code block & mid-think guard
  {
    vx::serve::ThinkFenceTracker tt;
    tt.reset(/*in_reasoning=*/false, /*enable_tool_tracking=*/false, /*mistral_dialect=*/false);
    check(tt.can_reenter_after(), "think_tracker: clean state allows think entry");
    tt.feed_content("```python\nprint('<think>')\n");
    check(!tt.can_reenter_after(), "think_tracker: inside fenced code block suppresses think re-entry");
    tt.feed_content("```\n");
    check(tt.can_reenter_after(), "think_tracker: closing fence restores think re-entry");
  }
  // 4. Hardened multi-root scan_serve_models_dirs deterministic disambiguation
  {
#if defined(_WIN32)
    const auto pid_tag = static_cast<long long>(_getpid());
#else
    const auto pid_tag = static_cast<long long>(::getpid());
#endif
    const auto ts_tag = static_cast<long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto root = std::filesystem::temp_directory_path() /
                      ("vx_wave2_multiroot_test_" + std::to_string(pid_tag) + "_" + std::to_string(ts_tag));
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    const auto d1 = root / "alpha";
    const auto d2 = root / "beta";
    std::filesystem::create_directories(d1, ec);
    std::filesystem::create_directories(d2, ec);
    // Write minimal valid GGUF magic headers in both roots with colliding filename
    auto write_min_gguf = [](const std::filesystem::path& p) {
      std::ofstream f(p, std::ios::binary);
      const uint32_t hdr[6] = {0x46554747u, 3u, 0u, 0u, 0u, 0u};
      f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    };
    write_min_gguf(d1 / "dup-q4.gguf");
    write_min_gguf(d2 / "dup-q4.gguf");
    const auto found = vx::serve::scan_serve_models_dirs({d1, d2}, true, true);
    check(found.size() == 2, "bundle_discovery: multi-root scan retains both colliding bundles");
    check(found[0].model_id != found[1].model_id, "bundle_discovery: colliding IDs across roots are deterministically disambiguated");
    std::filesystem::remove_all(root, ec);
  }
  // 5. VoltaXceed v0.4.5 Mistral 5 C=8 / 32-row fused MTP wave planner
  {
    using namespace vx::mistral5;
    check(resolve_m5_fused_wave_depth({3, 3, 3, 3}, 16) == 3, "resolve_m5_fused_wave_depth accepts 4x d=3 (16 rows)");
    check(resolve_m5_fused_wave_depth({3, 3, 3, 3, 3}, 16) == 0, "resolve_m5_fused_wave_depth rejects 5x d=3 (20 rows)");
    check(resolve_m5_fused_wave_depth({3, 3, 3, 3, 3, 3, 3, 3}, 32) == 3,
          "resolve_m5_fused_wave_depth accepts 8x d=3 (32 rows)");
    check(resolve_m5_fused_wave_depth({3, 2, 3}, 16) == 0, "resolve_m5_fused_wave_depth rejects non-uniform depths");
    check(resolve_m5_fused_wave_depth({0, 0}, 16) == 0, "resolve_m5_fused_wave_depth rejects zero depth");
    const std::vector<int> slots8 = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> pos8(8, 100);
    const std::vector<uint8_t> act8(8, 1u);
    const auto p8 = plan_m5_fused_verify_batch(slots8, pos8, act8, 3, 0, 32, 8, 8, 640, 10, 128, 8192, 2048, false);
    check(p8.eligible && p8.batch_size == 8 && p8.total_rows == 32,
          "plan_m5_fused_verify_batch supports C=8 (32 rows) in v0.4.5");
  }
}

void test_v100_audit_moe_serve_regressions() {
  // 1. OpenAI logprobs contract: reject logprobs=true/N with HTTP 400 when backend advertises info_.logprobs == false
  {
    const std::string kSimpleTmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const auto vd = make_test_vocab(kSimpleTmpl);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(kSimpleTmpl, "", "<|im_end|>");
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {vd.eos};
    mc.max_slots = 2;
    mc.max_context = 256;
    mc.max_rows = 2;
    mc.logprobs = false;
    auto be = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "ds41-no-lp";
    ac.temperature = 0.0f;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    const auto chat_lp = api.chat(
        R"({"model":"ds41-no-lp","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"logprobs":true,"stream":false})");
    check(chat_lp.reply.status == 400 && chat_lp.reply.body.find("logprobs") != std::string::npos,
          "logprobs contract: chat logprobs=true returns HTTP 400 when backend.info().logprobs == false");

    const auto cmpl_lp = api.completions(
        R"({"model":"ds41-no-lp","prompt":"hi","max_tokens":2,"logprobs":2,"stream":false})");
    check(cmpl_lp.reply.status == 400 && cmpl_lp.reply.body.find("logprobs") != std::string::npos,
          "logprobs contract: completions logprobs=2 returns HTTP 400 when backend.info().logprobs == false");

    const auto chat_ok = api.chat(
        R"({"model":"ds41-no-lp","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"logprobs":false,"stream":false})");
    check(chat_ok.reply.status == 200,
          "logprobs contract: chat logprobs=false still returns HTTP 200 when backend.info().logprobs == false");
    sched.stop();
  }

  // 2. DeepSeekV41 ExecutionTier & RankRoute gating on CX_ENABLE_DS41 and volta pack
  {
    const auto ds_v100 = vx::arch::query_model_support(vx::arch::ModelFamily::DeepSeekV41, 7, 0);
    const auto ds_5090 = vx::arch::query_model_support(vx::arch::ModelFamily::DeepSeekV41, 12, 0);
    const auto rr_v100 = vx::arch::resolve_rank_route(
        vx::arch::ModelFamily::DeepSeekV41, 0, 0, 7, 0, 80, 0, 32ULL << 30, 900.0, "V100");
#if defined(CX_ENABLE_DS41)
    const bool has_v = vx::arch::is_pack_compiled("volta");
    const bool has_b = vx::arch::is_pack_compiled("blackwell");
    check(ds_v100.tier == (has_v ? vx::arch::ExecutionTier::NativeSpecialized : vx::arch::ExecutionTier::PortableCompat),
          "DeepSeekV41 sm_70 tier gated on volta pack when CX_ENABLE_DS41=ON");
    check(ds_5090.tier == (has_b ? vx::arch::ExecutionTier::NativeSpecialized : vx::arch::ExecutionTier::PortableCompat),
          "DeepSeekV41 sm_120 tier gated on blackwell pack when CX_ENABLE_DS41=ON");
    check(std::string(rr_v100.active_pack) == (has_v ? "volta" : "portable"),
          "DeepSeekV41 sm_70 rank_route active_pack requires volta pack");
#else
    check(ds_v100.tier == vx::arch::ExecutionTier::Unsupported,
          "DeepSeekV41 sm_70 returns Unsupported when CX_ENABLE_DS41=OFF");
    check(ds_5090.tier == vx::arch::ExecutionTier::Unsupported,
          "DeepSeekV41 sm_120 returns Unsupported when CX_ENABLE_DS41=OFF");
    check(rr_v100.tier == vx::arch::ExecutionTier::Unsupported && std::string(rr_v100.active_pack) == "none",
          "DeepSeekV41 rank_route returns Unsupported/none when CX_ENABLE_DS41=OFF");
#endif
  }

  // 3. ThinkFenceTracker embedded lead-byte rescan on mismatched think_tag_tail
  {
    vx::serve::ThinkFenceTracker tt;
    tt.reset(/*in_reasoning=*/false, /*enable_tool_tracking=*/false, /*mistral_dialect=*/false);
    bool open_allowed = true;
    // Enter once, exit, then feed embedded double-lead "<<think>" across chunks: must rescan and enter!
    check(tt.feed_content_check_open_think("<think>", open_allowed, true),
          "think_tracker: initial <think> opens reasoning");
    check(tt.feed_reasoning_token("</think>").closed, "think_tracker: </think> closes reasoning");
    check(!tt.feed_content_check_open_think("<<", open_allowed, true),
          "think_tracker: '<<' shifts first '<' and retains second '<'");
    check(tt.feed_content_check_open_think("think>", open_allowed, true),
          "think_tracker: trailing 'think>' completes re-entry");
    check(tt.feed_reasoning_token("</think>").closed, "think_tracker: second </think> closes reasoning");
    check(!tt.feed_content_check_open_think("<t<thi", open_allowed, true),
          "think_tracker: '<t<thi' rescans to '<thi'");
    check(tt.feed_content_check_open_think("nk>", open_allowed, true),
          "think_tracker: 'nk>' completes '<think>' after '<t<thi'");
  }
  {
    vx::serve::ThinkFenceTracker tt;
    tt.reset(/*in_reasoning=*/false, /*enable_tool_tracking=*/false, /*mistral_dialect=*/false);
    bool open_allowed = true;
    // Line-start rescan after newline inside partial tag: "<t\n<think>"
    check(!tt.feed_content_check_open_think("<t\n<thi", open_allowed, true),
          "think_tracker: '<t\\n<thi' rescans at newline boundary");
    check(tt.feed_content_check_open_think("nk>", open_allowed, true),
          "think_tracker: newline-preceded '<think>' enters reasoning");
  }

  // 4. R3-4: Router Mode atomic model-ID verification + inflight lease under concurrent A/B requests
  {
    const std::string kSimpleTmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const auto vd = make_test_vocab(kSimpleTmpl);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(kSimpleTmpl, "", "<|im_end|>");
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    mc.max_context = 256;
    mc.max_rows = 4;
    auto be_a = vx::serve::make_mock_backend(mc);
    auto be_b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched_a(*be_a, sc);
    vx::serve::Scheduler sched_b(*be_b, sc);
    vx::serve::ApiConfig ac_a;
    ac_a.model_id = "router-model-a";
    ac_a.temperature = 0.0f;
    vx::serve::ApiConfig ac_b;
    ac_b.model_id = "router-model-b";
    ac_b.temperature = 0.0f;
    vx::serve::Api api_a(sched_a, tok, &tmpl, nullptr, ac_a);
    vx::serve::Api api_b(sched_b, tok, &tmpl, nullptr, ac_b);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 8;
    vx::serve::HttpServer svr(&api_a, hc);
    vx::serve::HttpModelEntry e_a;
    e_a.id = "router-model-a";
    vx::serve::HttpModelEntry e_b;
    e_b.id = "router-model-b";
    svr.set_model_catalog({e_a, e_b});
    svr.set_swap_handler([&](const std::string& body,
                             const std::function<void(vx::serve::Api*)>& publish) -> vx::serve::HttpReply {
      const json j = json::parse(body);
      const std::string want = j.value("model", "");
      if (want != "router-model-a" && want != "router-model-b") {
        return {404, "application/json", R"({"error":{"message":"not found","type":"invalid_request_error"}})"};
      }
      publish(nullptr);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      publish(want == "router-model-a" ? &api_a : &api_b);
      return {200, "application/json", json{{"ok", true}, {"model", want}}.dump()};
    });
    svr.start();

    std::atomic<int> mismatches{0};
    std::atomic<int> bad_status{0};
    auto worker = [&](const std::string& target_model) {
      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(15, 0);
      const std::string payload = json{
          {"model", target_model},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"max_tokens", 2},
          {"stream", false},
      }.dump();
      for (int i = 0; i < 8; ++i) {
        auto r = cli.Post("/v1/chat/completions", payload, "application/json");
        if (!r || r->status != 200) {
          ++bad_status;
          continue;
        }
        const json rj = json::parse(r->body);
        if (rj.value("model", "") != target_model) ++mismatches;
      }
    };
    std::thread ta(worker, "router-model-a");
    std::thread tb(worker, "router-model-b");
    ta.join();
    tb.join();
    check(bad_status.load() == 0, "router atomic lease: concurrent A/B requests all succeed with HTTP 200");
    check(mismatches.load() == 0, "router atomic lease: every concurrent A/B response matches requested model_id");

    httplib::Client cli("127.0.0.1", svr.port());
    auto r404 = cli.Post("/v1/chat/completions",
                         R"({"model":"router-unknown","messages":[{"role":"user","content":"hi"}],"stream":false})",
                         "application/json");
    check(r404 && r404->status == 404, "router atomic lease: unknown model returns 404 without unloading active model");

    svr.stop();
    sched_a.stop();
    sched_b.stop();
  }
}

}  // namespace


void test_utf8_partial_truncation_at_max_tokens() {
  // Build a minimal byte-level vocabulary where "OK" is token 0, each test byte is its own
  // token, "Z" is a trailing ASCII token, and "<|im_end|>" is EOS.
  const char* kTmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
  vx::serve::VocabData vd = make_test_vocab(kTmpl);
  const int32_t eos_id = vd.eos;
  const std::vector<std::string> cases = {
      "\xc2\xa2",          // 2-byte UTF-8: ¢
      "\xed\x95\x9c",      // 3-byte UTF-8: 한
      "\xf0\x9f\x98\x80",  // 4-byte UTF-8: 😀
      "\xef\xbf\xbd",      // literal U+FFFD (must survive when complete)
  };

  vx::serve::Tokenizer tok(vd);
  vx::serve::ChatTemplate tmpl(vd.chat_template, "", "<|im_end|>");
  auto trie = make_trie(tok);

  struct ScriptedBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::vector<int32_t> script;
    std::map<int, size_t> pos;
    int32_t eos_tok = 0;
    explicit ScriptedBackend(const vx::serve::MockConfig& c) : inner(vx::serve::make_mock_backend(c)), eos_tok(c.eos.empty() ? 0 : c.eos[0]) {}
    void set_script(std::vector<int32_t> s) { script = std::move(s); }
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      inner->prefill(items);
      for (auto& it : items) {
        pos[it.slot] = 0;
        if (it.want_logits && !script.empty()) {
          std::fill(it.logits.begin(), it.logits.end(), -10.f);
          it.logits[static_cast<size_t>(script[0])] = 10.f;
          pos[it.slot] = 1;
        }
      }
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      inner->decode(items);
      for (auto& it : items) {
        const size_t p = pos[it.slot];
        const int32_t next = (p < script.size()) ? script[p] : eos_tok;
        pos[it.slot] = p + 1;
        it.out = {next};
        it.drafted = 0;
      }
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {eos_id};
  mc.eos_after = 64;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  auto b = std::make_unique<ScriptedBackend>(mc);
  vx::serve::SchedConfig sc;
  sc.radix_cache = false;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "utf8-trunc-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const auto ok_toks = tok.encode("OK", false);
  const auto z_toks = tok.encode("Z", false);
  for (const std::string& ch : cases) {
    const auto ch_toks = tok.encode(ch, false);
    check(ch_toks.size() == ch.size(), "UTF-8 truncation test expects 1 byte per token");
    std::vector<int32_t> script = ok_toks;
    script.insert(script.end(), ch_toks.begin(), ch_toks.end());
    script.insert(script.end(), z_toks.begin(), z_toks.end());
    script.push_back(eos_id);
    b->set_script(script);

    for (size_t n = 1; n <= ch.size(); ++n) {
      const std::string expected = (n == ch.size()) ? ("OK" + ch) : "OK";
      const int limit = static_cast<int>(ok_toks.size() + n);
      const json creq = {{"model", "utf8-trunc-model"},
                         {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                         {"max_tokens", limit},
                         {"temperature", 0}};
      const auto cres = api.chat(creq.dump());
      check(cres.reply.status == 200, "UTF-8 truncation chat status 200");
      const json cbody = json::parse(cres.reply.body);
      const json cch = cbody["choices"][0];
      check(cch["finish_reason"] == "length", "UTF-8 truncation chat hits length");
      check(cch["message"]["content"] == expected, "UTF-8 truncation chat keeps only complete UTF-8");

      const json rreq = {{"model", "utf8-trunc-model"},
                         {"prompt", "hi"},
                         {"max_tokens", limit},
                         {"temperature", 0}};
      const auto rres = api.completions(rreq.dump());
      check(rres.reply.status == 200, "UTF-8 truncation completions status 200");
      const json rbody = json::parse(rres.reply.body);
      const json rch = rbody["choices"][0];
      check(rch["finish_reason"] == "length", "UTF-8 truncation completions hits length");
      check(rch["text"] == expected, "UTF-8 truncation completions keeps only complete UTF-8");
    }
  }
}

void test_v101_server_coding_agents_and_webui() {
  // Template inspecting enable_thinking & ChatML framing for reasoning_effort + assistant prefill tests.
  const std::string kTmpl =
      "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n"
      "{% if enable_thinking is defined and enable_thinking == false %}<think>\n</think>\n"
      "{% else %}<think>\n{% endif %}{% endif %}";
  vx::serve::VocabData vd = make_test_vocab(kTmpl);
  const int32_t eos_id = vd.eos;
  vx::serve::Tokenizer tok(vd);
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  struct ScriptedThinkingBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::vector<int32_t> script;
    std::map<int, size_t> pos;
    int32_t eos_tok = 0;
    explicit ScriptedThinkingBackend(const vx::serve::MockConfig& c)
        : inner(vx::serve::make_mock_backend(c)), eos_tok(c.eos.empty() ? 0 : c.eos[0]) {}
    void set_script(std::vector<int32_t> s) { script = std::move(s); }
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    bool embed(const std::vector<int32_t>& ids, std::vector<float>& out) override {
      (void)ids;
      out.assign(4, 0.5f);
      return true;
    }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      inner->prefill(items);
      for (auto& it : items) {
        pos[it.slot] = 0;
        if (it.want_logits && !script.empty()) {
          std::fill(it.logits.begin(), it.logits.end(), -10.f);
          it.logits[static_cast<size_t>(script[0])] = 10.f;
          pos[it.slot] = 1;
        }
      }
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      inner->decode(items);
      for (auto& it : items) {
        const size_t p = pos[it.slot];
        const int32_t next = (p < script.size()) ? script[p] : eos_tok;
        pos[it.slot] = p + 1;
        it.out = {next};
        it.drafted = 0;
      }
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {eos_id};
  mc.eos_after = 64;
  mc.max_slots = 4;
  mc.max_context = 256;
  mc.max_rows = 4;
  auto be = std::make_unique<ScriptedThinkingBackend>(mc);
  // Prompt already ends with "<think>\n", so script emits reasoning body, closing tag, then final answer.
  std::vector<int32_t> think_script = tok.encode("step1</think>final", false);
  think_script.push_back(eos_id);
  be->set_script(think_script);

  vx::serve::SchedConfig sc;
  sc.radix_cache = false;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*be, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "v101-model";
  ac.temperature = 0.0f;
  ac.thinking_default = true;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  // 1. reasoning_effort: "none" sets enable_thinking=false on non-Hy4 models; "high" sets true; explicit wins.
  {
    const std::string p_none = api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})");
    check(p_none.find("<think>\n</think>\n") != std::string::npos,
          "v1.0.1 P0-2: reasoning_effort='none' propagates enable_thinking=false to non-Hy4 chat template");

    const std::string p_high = api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]})");
    check(p_high.find("<think>\n</think>\n") == std::string::npos &&
              p_high.ends_with("<think>\n"),
          "v1.0.1 P0-2: reasoning_effort='high' propagates enable_thinking=true");

    const std::string p_explicit = api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"hi"}]})");
    check(p_explicit.find("<think>\n</think>\n") == std::string::npos,
          "v1.0.1 P0-2: explicit chat_template_kwargs.enable_thinking overrides reasoning_effort");

    // 1b. Live-caught Qwen4 strict Jinja guard: rejects 'none' & 'medium' and conflicts between enable_thinking & reasoning_effort.
    const std::string kStrictQwen4Tmpl =
        "{%- set enable_thinking = enable_thinking | default(none) -%}"
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}{%- endif -%}"
        "{%- if enable_thinking is not none and enable_thinking and reasoning_effort == 'off' -%}"
        "{{- raise_exception('Conflicting thinking settings') -}}{%- endif -%}"
        "{%- if enable_thinking is not none and not enable_thinking and reasoning_effort is not none and reasoning_effort != 'off' -%}"
        "{{- raise_exception('Conflicting thinking settings') -}}{%- endif -%}"
        "{%- set eff = 'off' if (enable_thinking is not none and not enable_thinking) else (reasoning_effort if reasoning_effort is not none else 'high') -%}"
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% if eff == 'off' %}<think>\n</think>\n{% else %}<think>\n[EFF={{ eff }}]{% endif %}{% endif %}";
    vx::serve::ChatTemplate q4_tmpl(kStrictQwen4Tmpl, "", "<|im_end|>");
    vx::serve::Api q4_api(sched, tok, &q4_tmpl, trie, ac);
    const std::string q4_none = q4_api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})");
    check(q4_none.find("<think>\n</think>\n") != std::string::npos,
          "v1.0.1 P0-2b: strict Qwen4 template accepts reasoning_effort='none' by mapping to 'off'");
    const std::string q4_med = q4_api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"medium","messages":[{"role":"user","content":"hi"}]})");
    check(q4_med.find("[EFF=high]") != std::string::npos,
          "v1.0.1 P0-2b: strict Qwen4 template accepts reasoning_effort='medium' by mapping to 'high'");
    const std::string q4_override = q4_api.render_chat(
        R"({"model":"v101-model","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"hi"}]})");
    check(q4_override.find("[EFF=high]") != std::string::npos,
          "v1.0.1 P0-2b: strict Qwen4 template reconciles reasoning_effort='none' + enable_thinking=true without conflict");
  }

  // 2. Assistant prefill continuation: trailing role='assistant' without tool_calls omits <|im_end|> & gen prompt.
  {
    const std::string p_cont = api.render_chat(
        R"({"model":"v101-model","messages":[{"role":"user","content":"2+2="},{"role":"assistant","content":"The answer is "}]})");
    check(p_cont.ends_with("The answer is "),
          "v1.0.1 P1-1: assistant prefill continuation strips trailing turn-end token and omits generation prompt");
    check(p_cont.rfind("<|im_start|>assistant") == p_cont.find("<|im_start|>assistant"),
          "v1.0.1 P1-1: assistant prefill does not append a duplicate assistant header");

    const std::string p_norm = api.render_chat(
        R"({"model":"v101-model","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"},{"role":"user","content":"next"}]})");
    check(p_norm.find("<|im_start|>assistant\n<think>") != std::string::npos,
          "v1.0.1 P1-1: non-trailing assistant message still adds generation prompt");
  }

  // 3. /v1/models context_length & max_model_len (single-model).
  {
    const auto mr = api.models();
    check(mr.status == 200, "v1.0.1 P1-2: api.models() returns 200");
    const json mj = json::parse(mr.body);
    check(mj["data"][0].value("context_length", 0) == 256 &&
              mj["data"][0].value("max_model_len", 0) == 256,
          "v1.0.1 P1-2: /v1/models exposes context_length and max_model_len");

    const auto m1 = api.model_by_id("v101-model");
    check(m1.status == 200, "v1.0.1 P1-2: api.model_by_id() returns 200");
    const json m1j = json::parse(m1.body);
    check(m1j.value("context_length", 0) == 256 && m1j.value("max_model_len", 0) == 256,
          "v1.0.1 P1-2: /v1/models/:id exposes context_length and max_model_len");
  }

  // 4. Standard OpenAI "code": "context_length_exceeded" across chat, completions, responses, embeddings.
  {
    const std::string huge(400, 'a');
    const auto r_chat = api.chat(
        json{{"model", "v101-model"},
             {"messages", json::array({{{"role", "user"}, {"content", huge}}})},
             {"max_tokens", 4},
             {"stream", false}}.dump());
    check(r_chat.reply.status == 400 &&
              json::parse(r_chat.reply.body)["error"].value("code", "") == "context_length_exceeded",
          "v1.0.1 P1-3: chat over-context returns error.code == context_length_exceeded");

    const auto r_cmpl = api.completions(
        json{{"model", "v101-model"}, {"prompt", huge}, {"max_tokens", 4}, {"stream", false}}.dump());
    check(r_cmpl.reply.status == 400 &&
              json::parse(r_cmpl.reply.body)["error"].value("code", "") == "context_length_exceeded",
          "v1.0.1 P1-3: completions over-context returns error.code == context_length_exceeded");

    const auto r_resp = api.responses(
        json{{"model", "v101-model"}, {"input", huge}, {"max_output_tokens", 4}, {"stream", false}}.dump());
    check(r_resp.reply.status == 400 &&
              json::parse(r_resp.reply.body)["error"].value("code", "") == "context_length_exceeded",
          "v1.0.1 P1-3: responses over-context returns error.code == context_length_exceeded");

    const auto r_emb = api.embeddings(
        json{{"model", "v101-model"}, {"input", huge}}.dump());
    check(r_emb.status == 400 &&
              json::parse(r_emb.body)["error"].value("code", "") == "context_length_exceeded",
          "v1.0.1 P1-3: embeddings over-context returns error.code == context_length_exceeded");
  }

  // 5. type: "output_text" & unknown content-part types tolerated without 400.
  {
    const json req = {
        {"model", "v101-model"},
        {"max_tokens", 4},
        {"stream", false},
        {"messages",
         json::array({
             {{"role", "user"},
              {"content",
               json::array({
                   {{"type", "input_text"}, {"text", "q1"}},
                   {{"type", "custom_opaque"}, {"payload", 123}},
               })}},
             {{"role", "assistant"},
              {"content",
               json::array({
                   {{"type", "output_text"}, {"text", "a1"}},
                   {{"type", "refusal"}, {"refusal", "declined"}},
               })}},
             {{"role", "user"}, {"content", "q2"}},
         })},
    };
    const std::string rendered = api.render_chat(req.dump());
    check(rendered.find("q1") != std::string::npos && rendered.find("a1") != std::string::npos &&
              rendered.find("declined") != std::string::npos,
          "v1.0.1 P1-5: output_text, refusal, and unknown content parts are accepted cleanly");
    const auto cres = api.chat(req.dump());
    check(cres.reply.status == 200, "v1.0.1 P1-5: chat with output_text & unknown content parts returns 200");
  }

  // 6. HTTP layer: Anthropic 401 envelope, signature + signature_delta, enriched /health, /v1/health,
  //    Router Mode /v1/models context_length, /api/show model lookup, /api/version auth parity, WebUI markers.
  {
    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.api_key = "v101-secret";
    hc.threads = 4;
    vx::serve::HttpServer svr(api, hc);
    vx::serve::HttpModelEntry e_active;
    e_active.id = "v101-model";
    e_active.loaded = true;
    vx::serve::HttpModelEntry e_alt;
    e_alt.id = "v101-alt";
    e_alt.meta.context_length = 8192;
    e_alt.loaded = false;
    svr.set_model_catalog({e_active, e_alt});
    svr.start();

    httplib::Client cli("127.0.0.1", svr.port());
    cli.set_read_timeout(10, 0);

    // 6a. Anthropic 401 envelope on /v1/messages without key.
    auto r401 = cli.Post("/v1/messages",
                         R"({"model":"v101-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})",
                         "application/json");
    check(r401 && r401->status == 401, "v1.0.1 P0-4: /v1/messages without key returns HTTP 401");
    if (r401) {
      const json ej = json::parse(r401->body);
      check(ej.value("type", "") == "error" &&
                ej["error"].value("type", "") == "authentication_error",
            "v1.0.1 P0-4: /v1/messages 401 uses Anthropic authentication_error envelope");
    }

    // 6b. /api/version exempt from auth (parity with Dense), /health and /v1/health enriched.
    auto rver = cli.Get("/api/version");
    check(rver && rver->status == 200, "v1.0.1 P1-7: GET /api/version succeeds without API key");

    auto rh1 = cli.Get("/health");
    auto rh2 = cli.Get("/v1/health");
    check(rh1 && rh1->status == 200 && rh2 && rh2->status == 200,
          "v1.0.1 P1-7: /health and /v1/health both return 200");
    if (rh1) {
      const json hj = json::parse(rh1->body);
      check(hj.value("model", "") == "v101-model" && hj.value("loaded", false) &&
                hj.value("max_context", 0) == 256 && hj.contains("vision") &&
                hj.contains("kv_mode") && hj.contains("drafter") &&
                hj.value("max_slots", 0) >= 1 && hj.contains("active_slots") &&
                hj.value("default_max_tokens", 0) > 0 && hj.contains("kv_used_pct"),
            "v1.0.1 P0-5: MoE /health exposes full telemetry fields including default_max_tokens and kv_used_pct");
    }

    httplib::Headers auth_hdrs = {{"Authorization", "Bearer v101-secret"}, {"x-api-key", "v101-secret"}};

    // 6c. Router Mode /v1/models context_length & max_model_len.
    auto rmods = cli.Get("/v1/models", auth_hdrs);
    check(rmods && rmods->status == 200, "v1.0.1 P1-2: Router Mode GET /v1/models returns 200");
    if (rmods) {
      const json mj = json::parse(rmods->body);
      bool saw_active = false, saw_alt = false;
      for (const auto& item : mj["data"]) {
        if (item.value("id", "") == "v101-model") {
          saw_active = (item.value("context_length", 0) == 256 && item.value("max_model_len", 0) == 256);
        } else if (item.value("id", "") == "v101-alt") {
          saw_alt = (item.value("context_length", 0) == 8192 && item.value("max_model_len", 0) == 8192);
        }
      }
      check(saw_active && saw_alt, "v1.0.1 P1-2: Router Mode /v1/models includes context_length & max_model_len for active and catalog entries");
    }

    // 6d. POST /api/show parses req.body & Router Mode catalog.
    auto rshow_ok = cli.Post("/api/show", auth_hdrs, R"({"model":"v101-alt"})", "application/json");
    auto rshow_404 = cli.Post("/api/show", auth_hdrs, R"({"model":"does-not-exist"})", "application/json");
    check(rshow_ok && rshow_ok->status == 200 && rshow_404 && rshow_404->status == 404,
          "v1.0.1 P1-7: POST /api/show resolves Router Mode catalog model and returns 404 on unknown model");

    // 6e. Anthropic non-stream & stream thinking block deterministic signature & signature_delta before content_block_stop.
    const std::string anth_req_ns =
        R"({"model":"v101-model","max_tokens":32,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"solve"}]})";
    auto r_ns = cli.Post("/v1/messages", auth_hdrs, anth_req_ns, "application/json");
    check(r_ns && r_ns->status == 200, "v1.0.1 P0-4: Anthropic non-stream with thinking returns 200");
    if (r_ns) {
      const json rj = json::parse(r_ns->body);
      bool found_sig = false;
      for (const auto& blk : rj["content"]) {
        if (blk.value("type", "") == "thinking") {
          const std::string sig = blk.value("signature", "");
          found_sig = (sig.rfind("vx_sig_", 0) == 0 && sig.size() > 16);
        }
      }
      check(found_sig, "v1.0.1 P0-4: Anthropic non-stream thinking block carries deterministic non-empty signature");
    }

    const std::string anth_req_st =
        R"({"model":"v101-model","max_tokens":32,"stream":true,"thinking":{"type":"enabled","budget_tokens":16},"messages":[{"role":"user","content":"solve"}]})";
    auto r_st = cli.Post("/v1/messages", auth_hdrs, anth_req_st, "application/json");
    check(r_st && r_st->status == 200, "v1.0.1 P0-4: Anthropic stream with thinking returns 200");
    if (r_st) {
      const size_t sig_pos = r_st->body.find("\"type\":\"signature_delta\"");
      const size_t stop_pos = r_st->body.find("\"type\":\"content_block_stop\",\"index\":0");
      const size_t stop_pos_alt = r_st->body.find("\"index\":0,\"type\":\"content_block_stop\"");
      const size_t first_stop = std::min(stop_pos, stop_pos_alt);
      check(sig_pos != std::string::npos && first_stop != std::string::npos && sig_pos < first_stop &&
                r_st->body.find("\"signature\":\"vx_sig_") != std::string::npos,
            "v1.0.1 P0-4: Anthropic stream emits non-empty signature_delta before thinking content_block_stop");
    }

    // 6f. WebUI P0-5 markers (usage.vx telemetry, /slots array parser, tool_calls index merge, API key bar, separate uiErrorBanner, clipboard fallback).
    auto r_ui = cli.Get("/ui");
    check(r_ui && r_ui->status == 200 &&
              r_ui->body.find("ev.usage.vx") != std::string::npos &&
              r_ui->body.find("Array.isArray(sd)") != std::string::npos &&
              r_ui->body.find("mergeToolCallDelta") != std::string::npos &&
              r_ui->body.find("cx_api_key") != std::string::npos &&
              r_ui->body.find("uiErrorBanner") != std::string::npos &&
              r_ui->body.find("authBanner") != std::string::npos &&
              r_ui->body.find("execCommand") != std::string::npos,
          "v1.0.1 P0-5: Unified WebUI contains telemetry usage.vx, /slots array parser, tool_calls delta merge, API key auth bar, isolated uiErrorBanner, and clipboard fallback");

    svr.stop();
  }

  // 7. Non-loopback bind refusal without api_key unless allow_unauthenticated is true.
  {
    vx::serve::HttpConfig hc_refuse;
    hc_refuse.host = "0.0.0.0";
    hc_refuse.port = 0;
    hc_refuse.api_key = "";
    hc_refuse.allow_unauthenticated = false;
    vx::serve::HttpServer svr_refuse(api, hc_refuse);
    bool refused = false;
    try {
      svr_refuse.start();
    } catch (const std::exception& e) {
      refused = (std::string(e.what()).find("--allow-unauthenticated") != std::string::npos);
    }
    check(refused, "v1.0.1 P0-6: non-loopback bind without api_key fails with --allow-unauthenticated guidance");
  }

  sched.stop();
}

void test_v101_codex_r1_fixes() {
  // P1 #3: Api::health() reads KV page telemetry exclusively from scheduler-published SchedStats
  // (zero unsynchronized backend().kv_free_pages() / kv_total_pages() calls from HTTP threads!).
  {
    const std::string kTmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const auto vd = make_test_vocab(kTmpl);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {vd.eos};
    mc.max_slots = 4;
    mc.max_context = 256;
    mc.max_rows = 4;
    mc.kv_pool_pages = 32;

    struct ThreadCheckedKvBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<bool> armed{false};
      std::thread::id forbidden_tid{};
      mutable std::atomic<int> forbidden_calls{0};
      explicit ThreadCheckedKvBackend(const vx::serve::MockConfig& c) : inner(vx::serve::make_mock_backend(c)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
      int kv_total_pages() const override {
        if (armed.load(std::memory_order_acquire) && std::this_thread::get_id() == forbidden_tid) {
          forbidden_calls.fetch_add(1, std::memory_order_relaxed);
        }
        return inner->kv_total_pages();
      }
      int kv_free_pages() const override {
        if (armed.load(std::memory_order_acquire) && std::this_thread::get_id() == forbidden_tid) {
          forbidden_calls.fetch_add(1, std::memory_order_relaxed);
        }
        return inner->kv_free_pages();
      }
    };

    ThreadCheckedKvBackend be(mc);
    vx::serve::SchedConfig sc;
    sc.radix_cache = false;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(be, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r1-kv-health";
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    be.forbidden_tid = std::this_thread::get_id();
    be.armed.store(true, std::memory_order_release);

    const vx::serve::SchedStats st = sched.stats();
    check(st.kv_total_pages == 32 && st.kv_free_pages == 32,
          "R1 P1 #3: SchedStats publishes initial kv_total_pages/kv_free_pages snapshot");

    for (int i = 0; i < 8; ++i) {
      const auto hr = api.health();
      check(hr.status == 200, "R1 P1 #3: Api::health() returns 200");
      const json hj = json::parse(hr.body);
      check(hj.contains("kv_used_pct") && hj["kv_used_pct"].is_number(),
            "R1 P1 #3: Api::health() emits numeric kv_used_pct");
    }
    check(be.forbidden_calls.load() == 0,
          "R1 P1 #3: Api::health() NEVER calls backend().kv_free_pages()/kv_total_pages() directly from caller/HTTP thread");

    sched.stop();
  }

  // P1 #8: --config defaults cleanly yield to ALL CLI aliases (no false conflict), while genuine
  // CLI-only conflicting alias pairs are still rejected!
  {
    const auto ts_tag = static_cast<long long>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto cfg_path = std::filesystem::temp_directory_path() / ("vx_r1_alias_cfg_" + std::to_string(ts_tag) + ".json");
    {
      std::ofstream out(cfg_path, std::ios::binary);
      out << R"({
        "slots": 4,
        "stages": "0,1",
        "temperature": 0.7,
        "template": "cfg.jinja",
        "kv": "f16",
        "ctx": 8192,
        "cors-allow-origin": "https://cfg.example",
        "model-id": "cfg-model",
        "drafter": "cfg-draft.gguf",
        "max-think-tokens": 128
      })";
    }
    auto run_parse = [](std::vector<std::string> args) {
      std::vector<char*> ptrs;
      ptrs.reserve(args.size());
      for (auto& s : args) ptrs.push_back(s.data());
      return vx::serve::parse_serve_argv(static_cast<int>(ptrs.size()), ptrs.data(), 0);
    };

    const auto opts = run_parse({
        "--config", cfg_path.string(),
        "--max-slots", "1",
        "--devices", "0",
        "--temp", "0.2",
        "--chat-template", "cli.jinja",
        "--kv-mode", "int8",
        "--max-context", "4096",
        "--cors-origin", "https://cli.example",
        "--alias", "cli-model",
        "--dflash", "cli-draft.gguf",
        "--reasoning-budget-tokens", "64",
    });
    check(opts.at("slots") == "1" && opts.at("stages") == "0" && opts.at("temperature") == "0.2" &&
              opts.at("template") == "cli.jinja" && opts.at("kv") == "i8" && opts.at("ctx") == "4096" &&
              opts.at("cors-allow-origin") == "https://cli.example" && opts.at("model-id") == "cli-model" &&
              opts.at("drafter") == "cli-draft.gguf" && opts.at("max-think-tokens") == "64",
          "R1 P1 #8: CLI aliases override --config canonical defaults without conflict");

    // Verify config-only alias normalization (e.g. kv-mode: "int8" in config -> kv == "i8").
    const auto cfg_alias_path = std::filesystem::temp_directory_path() / ("vx_r1_cfg_alias_" + std::to_string(ts_tag) + ".json");
    {
      std::ofstream out(cfg_alias_path, std::ios::binary);
      out << R"({"max-slots": 3, "kv-mode": "int8", "temp": 0.4})";
    }
    const auto cfg_only = run_parse({"--config", cfg_alias_path.string()});
    check(cfg_only.at("slots") == "3" && cfg_only.at("kv") == "i8" && cfg_only.at("temperature") == "0.4",
          "R1 P1 #8: --config aliases normalize identically to CLI aliases");

    // Verify genuine CLI-only self-conflicts are still rejected.
    const std::vector<std::vector<std::string>> bad_cli_pairs = {
        {"--slots", "4", "--max-slots", "1"},
        {"--kv", "f16", "--kv-mode", "int8"},
        {"--temperature", "0.7", "--temp", "0.2"},
        {"--stages", "0,1", "--devices", "0"},
        {"--template", "a.jinja", "--chat-template", "b.jinja"},
        {"--ctx", "8192", "--max-context", "4096"},
    };
    for (const auto& pair : bad_cli_pairs) {
      bool threw_conflict = false;
      try {
        (void)run_parse(pair);
      } catch (const std::exception& e) {
        threw_conflict = (std::string(e.what()).find("conflicting options") != std::string::npos);
      }
      check(threw_conflict, "R1 P1 #8: genuine CLI self-conflict rejected");
    }

    // Identical canonicalized kv values on CLI (--kv int8 --kv-mode i8) do not falsely conflict.
    const auto same_kv = run_parse({"--kv", "int8", "--kv-mode", "i8"});
    check(same_kv.at("kv") == "i8", "R1 P1 #8: identical canonicalized --kv/--kv-mode values accepted");

    std::error_code ec;
    std::filesystem::remove(cfg_path, ec);
    std::filesystem::remove(cfg_alias_path, ec);
  }
}

void test_v110_muse_glimmer_reasoning_split() {
  static constexpr const char* kMuseTmpl =
      "{% for message in messages %}<|start|>{{ message['role'] }}<|message|>{{ message['content'] }}<|eot|>{% endfor %}"
      "{% if add_generation_prompt %}<|start|>assistant{% endif %}";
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
  auto add_sp = [&](const char* txt) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(vx::serve::kTokControl);
    return id;
  };
  (void)add_sp("<|begin_of_text|>");
  (void)add_sp("<|end_of_text|>");
  (void)add_sp("<|start|>");
  (void)add_sp("<|message|>");
  (void)add_sp("<|eom|>");
  const int32_t eot = add_sp("<|eot|>");
  vd.eos = eot;
  vd.chat_template = kMuseTmpl;

  vx::serve::Tokenizer tok(vd);
  vx::serve::ChatTemplate tmpl(kMuseTmpl, "", "<|eot|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), eot);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "muse-glimmer-1.5-30b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  // 1) Non-streaming: to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>... splits cleanly!
  auto seq = tok.encode(" to=self<|message|>Check 2+2=4.<|eom|><|start|>assistant to=user<|message|>The answer is 4.", true);
  seq.push_back(eot);
  backend.set_script(seq);
  const std::string req_ns = json{
      {"model", "muse-glimmer-1.5-30b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "2+2?"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto r_ns = api.chat(req_ns);
  check(r_ns.reply.status == 200, "muse non-stream status 200");
  const json j_ns = json::parse(r_ns.reply.body);
  check(j_ns["choices"][0]["message"]["reasoning_content"] == "Check 2+2=4.",
        "muse non-stream reasoning_content parsed");
  check(j_ns["choices"][0]["message"]["content"] == "The answer is 4.",
        "muse non-stream content stripped of to=self/to=user tags");
  check(j_ns["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() > 0,
        "muse non-stream reasoning_tokens > 0");

  // 2) Streaming (byte-by-byte tokens!): reasoning_content and content deltas match non-streaming exactly!
  backend.set_script(seq);
  const std::string req_st = json{
      {"model", "muse-glimmer-1.5-30b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "2+2?"}}})},
      {"temperature", 0},
      {"stream", true},
  }.dump();
  auto r_st = api.chat(req_st);
  check(r_st.stream != nullptr, "muse stream queue created");
  std::string st_reason, st_content;
  for (;;) {
    std::string ev;
    bool timed_out = false;
    if (!r_st.stream->pop(ev, 5000, timed_out) || timed_out) break;
    if (ev == "[DONE]") break;
    const json cj = json::parse(ev);
    if (!cj.contains("choices") || cj["choices"].empty()) continue;
    const json& d = cj["choices"][0]["delta"];
    if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
      st_reason += d["reasoning_content"].get<std::string>();
    }
    if (d.contains("content") && d["content"].is_string()) {
      st_content += d["content"].get<std::string>();
    }
  }
  check(st_reason == "Check 2+2=4.", "muse stream reasoning_content matches");
  check(st_content == "The answer is 4.", "muse stream content matches");

  // 3) Direct to=user without to=self: no reasoning_content key, clean content!
  auto seq_u = tok.encode(" to=user<|message|>Hello!", true);
  seq_u.push_back(eot);
  backend.set_script(seq_u);
  auto r_u = api.chat(req_ns);
  check(r_u.reply.status == 200, "muse user-only status 200");
  const json j_u = json::parse(r_u.reply.body);
  check(!j_u["choices"][0]["message"].contains("reasoning_content"),
        "muse user-only omits reasoning_content");
  check(j_u["choices"][0]["message"]["content"] == "Hello!", "muse user-only content clean");

  // 4) Multiple to=self segments join with "\n\n", plain non-Muse JSON response falls through untouched!
  auto seq_m = tok.encode(" to=self<|message|>Step 1<|eom|><|start|>assistant to=self<|message|>Step 2<|eom|><|start|>assistant to=user<|message|>Done", true);
  seq_m.push_back(eot);
  backend.set_script(seq_m);
  auto r_m = api.chat(req_ns);
  const json j_m = json::parse(r_m.reply.body);
  check(j_m["choices"][0]["message"]["reasoning_content"] == "Step 1\n\nStep 2", "muse multi-self joined");
  check(j_m["choices"][0]["message"]["content"] == "Done", "muse multi-self content");

  auto seq_json = tok.encode(R"({"ok":true})", true);
  seq_json.push_back(eot);
  backend.set_script(seq_json);
  auto r_j = api.chat(req_ns);
  check(r_j.reply.status == 200, "muse plain JSON fallback status 200");
  const json j_j = json::parse(r_j.reply.body);
  check(!j_j["choices"][0]["message"].contains("reasoning_content"), "muse plain JSON fallback no reasoning");
  check(j_j["choices"][0]["message"]["content"] == R"({"ok":true})", "muse plain JSON fallback untouched");

  sched.stop();
}

void test_v110_benchmark_arena_compliance() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  // 1) MockBackend with eos_after=3: paired A/B tests for ignore_eos & min_tokens + HTTP GET /version
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 3;
    mc.max_slots = 4;
    mc.max_context = 4096;
    mc.max_rows = 8;
    auto mb = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(*mb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "arena-test-model";
    ac.thinking_default = false;
    ac.reuse = false;
    ac.share_system_prompt = false;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 1a) Control (ignore_eos=false) stops early on mock EOS
    auto r_ctrl = api.completions(json{
        {"model", "arena-test-model"},
        {"prompt", "Benchmark control prompt"},
        {"max_tokens", 10},
        {"temperature", 0},
        {"ignore_eos", false},
        {"stream", false},
    }.dump());
    check(r_ctrl.reply.status == 200, "arena control status 200");
    const json j_ctrl = json::parse(r_ctrl.reply.body);
    check(j_ctrl["choices"][0]["finish_reason"] == "stop", "arena control finishes with stop on EOS");
    check(j_ctrl["usage"]["completion_tokens"].get<int>() < 10, "arena control stops before max_tokens");

    // 1b) ignore_eos=true continues past EOS to exact max_tokens on /v1/completions
    auto r_ig = api.completions(json{
        {"model", "arena-test-model"},
        {"prompt", "Benchmark control prompt"},
        {"max_tokens", 10},
        {"temperature", 0},
        {"ignore_eos", true},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_ig.reply.status == 200, "arena ignore_eos=true status 200");
    const json j_ig = json::parse(r_ig.reply.body);
    check(j_ig["choices"][0]["finish_reason"] == "length", "arena ignore_eos=true finishes with length");
    check(j_ig["usage"]["completion_tokens"].get<int>() == 10, "arena ignore_eos=true reaches exact max_tokens=10");
    check(j_ig["choices"][0].contains("token_ids") && j_ig["choices"][0]["token_ids"].size() == 10,
          "arena ignore_eos=true returns all 10 token_ids");

    // 1c) ignore_eos=true also works on /v1/chat/completions
    auto r_ig_chat = api.chat(json{
        {"model", "arena-test-model"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"max_tokens", 9},
        {"temperature", 0},
        {"ignore_eos", true},
        {"stream", false},
    }.dump());
    check(r_ig_chat.reply.status == 200, "arena chat ignore_eos=true status 200");
    const json j_ig_chat = json::parse(r_ig_chat.reply.body);
    check(j_ig_chat["choices"][0]["finish_reason"] == "length", "arena chat ignore_eos=true finishes with length");
    check(j_ig_chat["usage"]["completion_tokens"].get<int>() == 9, "arena chat ignore_eos=true hits max_tokens=9");

    // 1d) min_tokens=6 masks EOS through token 6, then allows EOS stop immediately after (visible tokens == 6),
    // and top_logprobs reflects the post-mask distribution (EOS must not appear as top_logprob while masked).
    auto r_min = api.completions(json{
        {"model", "arena-test-model"},
        {"prompt", "Benchmark control prompt"},
        {"min_tokens", 6},
        {"max_tokens", 10},
        {"temperature", 0},
        {"logprobs", 1},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_min.reply.status == 200, "arena min_tokens=6 status 200");
    const json j_min = json::parse(r_min.reply.body);
    check(j_min["choices"][0]["finish_reason"] == "stop", "arena min_tokens=6 stops after min_tokens on EOS");
    check(j_min["choices"][0]["token_ids"].size() == 6, "arena min_tokens=6 emits exactly 6 non-EOS tokens");
    for (const auto& tid : j_min["choices"][0]["token_ids"]) {
      check(tid.get<int32_t>() != tok.data().eos, "arena min_tokens=6 masks EOS from first 6 emitted tokens");
    }
    const std::string eos_str = tok.token_bytes(tok.data().eos);
    const auto& min_top_lps = j_min["choices"][0]["logprobs"]["top_logprobs"];
    check(min_top_lps.is_array() && min_top_lps.size() == 6, "arena min_tokens=6 returns 6 logprob entries");
    for (size_t li = 0; li < min_top_lps.size(); ++li) {
      check(!min_top_lps[li].contains(eos_str), "arena min_tokens=6 masked EOS excluded from top_logprobs");
    }

    // 1e) min_tokens validation errors (HTTP 400)
    check(api.completions(json{{"prompt", "hi"}, {"min_tokens", -1}, {"max_tokens", 8}}.dump()).reply.status == 400,
          "arena min_tokens < 0 rejected with 400");
    check(api.completions(json{{"prompt", "hi"}, {"min_tokens", 12}, {"max_tokens", 8}}.dump()).reply.status == 400,
          "arena min_tokens > max_tokens rejected with 400");
    check(api.completions(json{{"prompt", "hi"}, {"min_tokens", "bad"}, {"max_tokens", 8}}.dump()).reply.status == 400,
          "arena non-int min_tokens rejected with 400");
    check(api.completions(json{{"prompt", "hi"}, {"ignore_eos", "yes"}, {"max_tokens", 8}}.dump()).reply.status == 400,
          "arena non-bool ignore_eos rejected with 400");

    // 1f) min_tokens + grammar where grammar only allows EOS after 1 char must stop cleanly without leaking EOS
    auto r_mg = api.completions(json{
        {"model", "arena-test-model"},
        {"prompt", "hi"},
        {"min_tokens", 4},
        {"max_tokens", 6},
        {"temperature", 0},
        {"grammar", R"(root ::= "A")"},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_mg.reply.status == 200, "arena min_tokens + tight grammar succeeds without mask exhaustion");
    const json j_mg = json::parse(r_mg.reply.body);
    check(j_mg["choices"][0]["text"] == "A", "arena min_tokens + tight grammar does not leak EOS into body");
    check(j_mg["choices"][0]["finish_reason"] == "stop", "arena min_tokens + tight grammar stops cleanly");
    check(j_mg["choices"][0]["token_ids"].get<std::vector<int32_t>>() == tok.encode("A", false),
          "arena min_tokens + tight grammar token_ids excludes EOS");

    // 1f2) ignore_eos=true + grammar / structured output is rejected with HTTP 400 (fail-closed)
    check(api.completions(json{
              {"model", "arena-test-model"},
              {"prompt", "hi"},
              {"ignore_eos", true},
              {"grammar", R"(root ::= "A")"},
              {"max_tokens", 6},
          }.dump()).reply.status == 400,
          "arena completions ignore_eos=true + grammar rejected with 400");
    check(api.chat(json{
              {"model", "arena-test-model"},
              {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
              {"ignore_eos", true},
              {"response_format", {{"type", "json_object"}}},
              {"max_tokens", 6},
          }.dump()).reply.status == 400,
          "arena chat ignore_eos=true + response_format rejected with 400");

    // 1g) HTTP GET /version works without API key (even when api_key is configured)
    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.api_key = "secret-arena-key";
    vx::serve::HttpServer srv(api, hc);
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port());
    auto rver = cli.Get("/version");
    check(rver && rver->status == 200, "GET /version returns 200 without auth");
    const json jver = json::parse(rver->body);
    check(jver.contains("version") && jver["version"].is_string() && !jver["version"].get<std::string>().empty(),
          "GET /version contains non-empty version");
    check(jver.contains("engine") && jver["engine"].is_string() && !jver["engine"].get<std::string>().empty(),
          "GET /version contains engine slug");
    srv.stop();
    sched.stop();
  }

  // 2) ScriptedBackend exact token_ids / delta_token_ids (incl. split UTF-8 bytes & stop-string trimming)
  {
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "arena-scripted";
    ac.thinking_default = false;
    ac.reuse = false;
    ac.share_system_prompt = false;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // UTF-8 multi-byte string "Hi 한!" (Hangul '한' = 3 single-byte tokens in make_test_vocab)
    const std::vector<int32_t> expected = tok.encode("Hi \xED\x95\x9C!", false);
    check(expected.size() == 7, "test_vocab encodes 'Hi 한!' as 7 byte tokens");
    std::vector<int32_t> seq = expected;
    seq.push_back(tok.data().eos);

    // 2a) Non-streaming vx_return_token_ids=true vs omitted
    backend.set_script(seq);
    auto r_default = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(r_default.reply.status == 200, "arena default completions status 200");
    const json j_def = json::parse(r_default.reply.body);
    check(!j_def["choices"][0].contains("token_ids"), "default completions omits token_ids");

    backend.set_script(seq);
    auto r_tids = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_tids.reply.status == 200, "arena vx_return_token_ids non-stream status 200");
    const json j_tids = json::parse(r_tids.reply.body);
    check(j_tids["choices"][0]["text"] == "Hi \xED\x95\x9C!", "arena non-stream UTF-8 text exact");
    check(j_tids["choices"][0]["token_ids"].get<std::vector<int32_t>>() == expected,
          "arena non-stream token_ids exact 1:1 match");

    // 2b) Streaming SSE delta_token_ids matches exact sequence across multi-byte UTF-8 boundaries
    backend.set_script(seq);
    auto r_st = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"vx_return_token_ids", true},
        {"stream", true},
    }.dump());
    check(r_st.stream != nullptr, "arena streaming queue created");
    std::vector<int32_t> streamed_ids;
    std::string streamed_text;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!r_st.stream->pop(ev, 5000, timed_out) || timed_out) break;
      if (ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (!cj.contains("choices") || cj["choices"].empty()) continue;
      const json& ch = cj["choices"][0];
      if (ch.contains("text") && ch["text"].is_string()) streamed_text += ch["text"].get<std::string>();
      if (ch.contains("delta_token_ids") && ch["delta_token_ids"].is_array()) {
        for (const auto& tid : ch["delta_token_ids"]) streamed_ids.push_back(tid.get<int32_t>());
      }
    }
    check(streamed_text == "Hi \xED\x95\x9C!", "arena streaming UTF-8 text exact");
    check(streamed_ids == expected, "arena streaming delta_token_ids exact 1:1 match");

    // 2c) Stop string trimming strips stopped tokens from token_ids cleanly (both non-stream & streaming)
    const std::vector<int32_t> stop_full = tok.encode("abcSTOPxyz", false);
    const std::vector<int32_t> stop_keep = tok.encode("abc", false);
    backend.set_script(stop_full);
    auto r_stop = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stop", json::array({"STOP"})},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_stop.reply.status == 200, "arena stop trim status 200");
    const json j_stop = json::parse(r_stop.reply.body);
    check(j_stop["choices"][0]["text"] == "abc", "arena stop trim text exact");
    check(j_stop["choices"][0]["token_ids"].get<std::vector<int32_t>>() == stop_keep,
          "arena stop trim token_ids exact");

    // 2d) Overlapping stop-prefix ('EEND' with stop='END') must never leak held stop-prefix IDs in streaming or non-stream
    const std::vector<int32_t> ov_full = tok.encode("EEND", false);
    const std::vector<int32_t> ov_keep = tok.encode("E", false);
    backend.set_script(ov_full);
    auto r_ov_ns = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stop", json::array({"END"})},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_ov_ns.reply.status == 200, "arena stop-overlap non-stream status 200");
    const json j_ov_ns = json::parse(r_ov_ns.reply.body);
    check(j_ov_ns["choices"][0]["text"] == "E", "arena stop-overlap non-stream text == 'E'");
    check(j_ov_ns["choices"][0]["token_ids"].get<std::vector<int32_t>>() == ov_keep,
          "arena stop-overlap non-stream token_ids == [E]");

    backend.set_script(ov_full);
    auto r_ov_st = api.completions(json{
        {"model", "arena-scripted"},
        {"prompt", "test"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"stop", json::array({"END"})},
        {"vx_return_token_ids", true},
        {"stream", true},
    }.dump());
    check(r_ov_st.stream != nullptr, "arena stop-overlap streaming queue created");
    std::vector<int32_t> ov_st_ids;
    std::string ov_st_text;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!r_ov_st.stream->pop(ev, 5000, timed_out) || timed_out) break;
      if (ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (!cj.contains("choices") || cj["choices"].empty()) continue;
      const json& ch = cj["choices"][0];
      if (ch.contains("text") && ch["text"].is_string()) ov_st_text += ch["text"].get<std::string>();
      if (ch.contains("delta_token_ids") && ch["delta_token_ids"].is_array()) {
        for (const auto& tid : ch["delta_token_ids"]) ov_st_ids.push_back(tid.get<int32_t>());
      }
    }
    check(ov_st_text == "E", "arena stop-overlap streaming text == 'E'");
    check(ov_st_ids == ov_keep, "arena stop-overlap streaming delta_token_ids == [E] (no stop-prefix leak)");

    // 2e) Control triggers ([/THINK] + [TOOL_CALLS]) with held stop-prefix ('\n' vs stop='\n\n')
    // must keep routed_bytes in lockstep with fed_bytes so the final token ID is never dropped in SSE.
    {
      static constexpr const char* kPrefillThinkTmpl =
          "{{- bos_token }}"
          "{% for message in messages %}"
          "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
          "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
          "{% endif %}"
          "{% endfor %}"
          "{% if add_generation_prompt %}[THINK]{% endif %}";
      vx::serve::Tokenizer mtok(make_mistral_test_vocab("tekken-num3", kPrefillThinkTmpl, true));
      vx::serve::ChatTemplate mtmpl(kPrefillThinkTmpl, "<s>", "</s>");
      auto mtrie = make_trie(mtok);
      ScriptedBackend mbackend(mtok.n_vocab(), mtok.data().eos);
      vx::serve::SchedConfig msc;
      msc.park_slots = 0;
      msc.max_snapshots = 0;
      vx::serve::Scheduler msched(mbackend, msc);
      vx::serve::ApiConfig mac;
      mac.model_id = "arena-mistral-trigger";
      mac.thinking_default = true;
      mac.reuse = false;
      mac.share_system_prompt = false;
      mac.temperature = 0.f;
      vx::serve::Api mapi(msched, mtok, &mtmpl, mtrie, mac);

      std::vector<int32_t> mseq = mtok.encode("thought\n[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
      const std::vector<int32_t> mexpected = mseq;
      mseq.push_back(mtok.data().eos);

      const json req_base = json::parse(R"({
        "model": "arena-mistral-trigger",
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{
          "type": "function",
          "function": {
            "name": "fn",
            "strict": true,
            "parameters": {
              "type": "object",
              "properties": {"x": {"type": "integer"}},
              "required": ["x"],
              "additionalProperties": false
            }
          }
        }],
        "tool_choice": "required",
        "stop": ["\n\n"],
        "max_tokens": 64,
        "temperature": 0,
        "vx_return_token_ids": true
      })");

      json req_ns = req_base;
      req_ns["stream"] = false;
      mbackend.set_script(mseq);
      auto r_m_ns = mapi.chat(req_ns.dump());
      check(r_m_ns.reply.status == 200, "arena trigger+stop non-stream status 200");
      const json j_m_ns = json::parse(r_m_ns.reply.body);
      check(j_m_ns["choices"][0]["message"]["reasoning_content"] == "thought\n" &&
                j_m_ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}" &&
                j_m_ns["choices"][0]["finish_reason"] == "tool_calls",
            "arena trigger+stop non-stream parses reasoning + tool_calls");
      check(j_m_ns["choices"][0]["token_ids"].get<std::vector<int32_t>>() == mexpected,
            "arena trigger+stop non-stream token_ids exact (incl. trailing '}')");

      json req_st = req_base;
      req_st["stream"] = true;
      mbackend.set_script(mseq);
      auto r_m_st = mapi.chat(req_st.dump());
      check(r_m_st.stream != nullptr, "arena trigger+stop streaming queue created");
      std::vector<int32_t> mst_ids;
      for (;;) {
        std::string ev;
        bool timed_out = false;
        if (!r_m_st.stream->pop(ev, 5000, timed_out) || timed_out) break;
        if (ev == "[DONE]") break;
        const json cj = json::parse(ev);
        if (!cj.contains("choices") || cj["choices"].empty()) continue;
        const json& ch = cj["choices"][0];
        if (ch.contains("delta_token_ids") && ch["delta_token_ids"].is_array()) {
          for (const auto& tid : ch["delta_token_ids"]) mst_ids.push_back(tid.get<int32_t>());
        }
      }
      check(mst_ids == mexpected,
            "arena trigger+stop streaming delta_token_ids matches non-stream exact (no dropped final token)");
      msched.stop();
    }

    sched.stop();
  }

  // 3) Speculative decoding window caps under min_tokens: max_nodes/max_depth/max_tokens_rem must not cross min_tokens
  {
    struct MinTokSpecProbeBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      int n_vocab = 0;
      int32_t eos_id = 0;
      int step = 0;
      bool slot_open = false;
      int pos = 0;
      std::vector<int> seen_max_nodes;
      std::vector<int> seen_max_depth;
      std::vector<int> seen_hard_max_draft;
      std::vector<int> seen_max_tokens_rem;
      std::vector<bool> seen_eos_masked;

      MinTokSpecProbeBackend(int nv, int32_t eos) : n_vocab(nv), eos_id(eos) {
        bi.name = "min-tok-spec-probe";
        bi.n_vocab = nv;
        bi.eos = {eos};
        bi.max_slots = 2;
        bi.max_context = 512;
        bi.max_rows = 8;
        bi.drafter = true;
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override { slot_open = true; pos = 0; step = 0; return 0; }
      void close(int) override { slot_open = false; }
      int position(int) const override { return pos; }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        for (auto& it : items) {
          pos += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(n_vocab), -10.f);
            it.logits[static_cast<size_t>('1')] = 10.f;  // first token = '1'
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) {
          seen_max_nodes.push_back(it.policy.max_nodes);
          seen_max_depth.push_back(it.policy.max_depth);
          seen_hard_max_draft.push_back(it.policy.hard_max_draft);
          seen_max_tokens_rem.push_back(it.max_tokens_rem);
          bool eos_banned = false;
          if (it.cfg) {
            for (const auto& kv : it.cfg->logit_bias) {
              if (kv.first == eos_id && std::isinf(kv.second) && kv.second < 0.f) eos_banned = true;
            }
          }
          seen_eos_masked.push_back(eos_banned);
          // Emit up to 1 + min(max_nodes, max_depth) tokens in this window, respecting active sampler mask
          const int win_emit = 1 + std::min(it.policy.max_nodes, it.policy.max_depth);
          const int32_t seq_toks[] = {static_cast<int32_t>('A'), static_cast<int32_t>('2'), eos_id, static_cast<int32_t>('!')};
          it.out.clear();
          for (int k = 0; k < win_emit && step < 4; ++k) {
            int32_t cand = seq_toks[step++];
            if (cand == eos_id && eos_banned) cand = static_cast<int32_t>('!');
            it.out.push_back(cand);
            ++pos;
          }
        }
      }
      vx::serve::BackendStats stats() const override { return {}; }
    };

    MinTokSpecProbeBackend probe_backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.policy.max_nodes = 4;
    sc.policy.max_depth = 4;
    vx::serve::Scheduler sched(probe_backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "arena-spec-probe";
    ac.thinking_default = false;
    ac.reuse = false;
    ac.share_system_prompt = false;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    auto r_sp = api.completions(json{
        {"model", "arena-spec-probe"},
        {"prompt", "hi"},
        {"min_tokens", 3},
        {"max_tokens", 4},
        {"temperature", 0},
        {"vx_return_token_ids", true},
        {"stream", false},
    }.dump());
    check(r_sp.reply.status == 200, "arena min_tokens spec probe status 200");
    const json j_sp = json::parse(r_sp.reply.body);
    check(j_sp["choices"][0]["text"] == "1A2", "arena min_tokens spec stops cleanly at token 4 EOS -> '1A2'");
    check(j_sp["choices"][0]["finish_reason"] == "stop", "arena min_tokens spec finish_reason == stop");
    check(probe_backend.seen_max_nodes.size() >= 2, "arena min_tokens spec ran separate boundary window");
    // Window 0 (generated=1, min_tokens=3): draft cap & hard_max_draft MUST be min_tokens - generated - 1 == 1
    check(probe_backend.seen_max_nodes[0] <= 1, "arena min_tokens spec clamps max_nodes <= min_tokens - generated - 1");
    check(probe_backend.seen_max_depth[0] <= 1, "arena min_tokens spec clamps max_depth <= min_tokens - generated - 1");
    check(probe_backend.seen_hard_max_draft[0] == 1, "arena min_tokens spec sets hard_max_draft == min_tokens - generated - 1");
    check(probe_backend.seen_max_tokens_rem[0] <= 2, "arena min_tokens spec clamps max_tokens_rem <= min_tokens - generated");
    check(probe_backend.seen_eos_masked[0] == true, "arena min_tokens spec masks EOS before min_tokens");
    // Window 1 (generated=3 == min_tokens): EOS mask & hard_max_draft MUST be cleared
    check(probe_backend.seen_eos_masked[1] == false, "arena min_tokens spec clears EOS mask at min_tokens boundary");
    check(probe_backend.seen_hard_max_draft[1] < 0, "arena min_tokens spec clears hard_max_draft at min_tokens boundary");
    sched.stop();
  }
}

int main() {
  try {
    test_think_without_prefill_and_budget();
    test_streaming_tool_calls_json_fallback_and_gbnf();
    test_http_endpoints_and_metadata();
    test_metrics_nonblocking_during_prefill();
    test_mistral5_status_json_wake_snapshot_consistency();
    test_gemma4_status_json_wake_snapshot_consistency();
    test_configurable_http_limits();
    test_v061_cross_audit_regressions();
    test_dmtp_policy_host();
    test_parse_util_and_env_registry();
    test_grammar_fast_helpers_exact_parity();
    test_mode_presets_and_selection_opts();
    test_v042_jump_forward_and_anthropic_api();
    test_v050_m3_hicache_radix_l2_l3();
    test_v050_m4_async_cpu_overlap();
    test_v050_m6_lora_and_model_hotswap();
    test_pr48_p0_01_prefix_disk_cache_ownership();
    test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp();
    test_pr48_p1_05_l3_promotion_respects_ram_cap();
    test_pr48_p1_08_lora_conflict_while_active();
    test_pr48_p1_12_draft_explicit_zero();
    test_pr48_p1_15_anthropic_stream_input_and_cache_tokens();
    test_pr48_r2_l1_to_l2_eviction_respects_ram_cap();
    test_pr48_r2_atomic_lora_batch_and_multireplica();
    test_pr48_r2_ko_en_penalty_force_propagation();
    test_pr48_r3_sleep_lora_concurrent_request();
    test_pr48_r3_lora_post_mutation_throw_and_fault_latch();
    test_pr48_r4_prefix_compat_hash_chunk_max();
    test_pr48_r5_exact_prompt_reuse_only_for_pf_far();
    test_mistral5_tekken_and_serve_protocol();
    test_v070_gemma4_spm_and_serve_protocol();
    test_v080_production_completeness();
    test_v080_codex_r1_regressions();
    test_v040_usability_suite();
    test_v100_wave2_serve_convergence();
    test_v100_audit_moe_serve_regressions();
    test_utf8_partial_truncation_at_max_tokens();
    test_v101_server_coding_agents_and_webui();
    test_v101_codex_r1_fixes();
    test_v110_muse_glimmer_reasoning_split();
    test_v110_benchmark_arena_compliance();
    std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "serve_protocol_fixture uncaught exception: " << e.what() << std::endl;
    return 1;
  }
}
