#include "core/env_registry.h"
#include "core/parse_util.h"
#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"
#include "gguf/gguf.h"
#include "mistral5/mistral5_cpu_moe.h"
#include "mistral5/mistral5_env.h"
#include "mistral5/mistral5_ep_aux.h"
#include "mistral5/mistral5_remote_aux.h"
#include "mistral5/mistral5_spec_plan.h"
#include "probe/probe.h"
#include "platform/platform.h"
#include "quant/vtq.h"
#include "serve/anthropic.h"
#include "serve/backend.h"
#include "serve/bundle_discovery.h"
#include "serve/chat_template.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/prefix_disk_cache.h"
#include "serve/remote_image.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "serve/webui_html.h"
#include "spec/adaptive_relax.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"
#include "spec/lang_guard.h"
#include "spec/prose.h"

#include <httplib/httplib.h>
#ifdef _WIN32
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#endif
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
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
  vx::serve::BackendStats st;
  bool throw_fault = false;
  bool throw_resource_once = false;
  std::vector<int32_t> last_prompt;
  float last_cfg_relax_r = -1.f;
  float last_cfg_relax_prose = -2.f;
  int max_spec_emit = 1;
  int max_window_out = 0;

  explicit ScriptedBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "scripted-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
    bi.logprobs = true;
    bi.max_rows = 8;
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
      if (it.chunk_start_pos == 0) last_prompt = it.tokens;
      else last_prompt.insert(last_prompt.end(), it.tokens.begin(), it.tokens.end());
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
    std::lock_guard lk(mu);
    ++st.windows;
    if (throw_resource_once && !items.empty()) {
      throw_resource_once = false;
      vx::fail_resource(items.back().slot, "grammar: mask computation budget exceeded");
    }
    for (auto& it : items) {
      ++st.decode_rows;
      if (it.cfg) {
        last_cfg_relax_r = it.cfg->relax_r;
        last_cfg_relax_prose = it.cfg->relax_r_prose;
      }
      int eff_draft = 0;
      if (max_spec_emit > 1) {
        eff_draft = std::min(it.policy.max_nodes, it.policy.max_depth);
        if (it.policy.burst_max_nodes > eff_draft) eff_draft = it.policy.burst_max_nodes;
        if (it.policy.hard_max_draft >= 0) eff_draft = std::min(eff_draft, it.policy.hard_max_draft);
      }
      const int want_out = (max_spec_emit > 1) ? std::min(max_spec_emit, 1 + std::max(0, eff_draft)) : 1;
      size_t& idx = script_idx[static_cast<size_t>(it.slot)];
      it.out.clear();
      it.out_logprobs.clear();
      it.out.reserve(static_cast<size_t>(want_out));
      if (it.top_logprobs >= 0) it.out_logprobs.reserve(static_cast<size_t>(want_out));
      for (int k = 0; k < want_out; ++k) {
        const int32_t nxt = idx < script.size() ? script[idx++] : bi.eos[0];
        it.out.push_back(nxt);
        if (it.top_logprobs >= 0) {
          vx::serve::TokenLogprob tlp;
          tlp.token = nxt;
          tlp.logprob = -0.05f;
          for (int tk = 0; tk < it.top_logprobs && tk < bi.n_vocab; ++tk) {
            const int32_t cand = (tk == 0) ? nxt : static_cast<int32_t>((nxt + tk) % bi.n_vocab);
            tlp.top.emplace_back(cand, -0.05f - 0.5f * static_cast<float>(tk));
          }
          it.out_logprobs.push_back(std::move(tlp));
        }
        if (nxt == bi.eos[0]) break;
      }
      pos_by_slot[static_cast<size_t>(it.slot)] += it.out.size();
      it.drafted = std::max(0, static_cast<int>(it.out.size()) - 1);
      if (static_cast<int>(it.out.size()) > max_window_out) max_window_out = static_cast<int>(it.out.size());
    }
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(mu);
    return st;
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
  // Mistral 5 H=3072 (40 layers) defaults to wide_res_readout (attn_mix=false) + {4, 12, 20, 28, 36}
  {
    TapConfigInputs in;
    in.hidden_size = 3072;
    in.target_body_layers = 40;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(!tc.attn_mix, "Mistral 5 H=3072 defaults to attn_mix=false");
    check((tc.layers == std::array<int, 5>{4, 12, 20, 28, 36}), "Mistral 5 default tap layers");
    check(tc.slot_for_layer(20) == 2 && tc.is_last_tap_layer(36), "Mistral 5 TapConfig lookup helpers");
  }
  // Mistral 5 H=3072 with explicit attn_mix shifts defaults to {5, 13, 21, 29, 37} (all < 40)
  {
    TapConfigInputs in;
    in.hidden_size = 3072;
    in.target_body_layers = 40;
    in.env_tap_mode = "attn_mix";
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(tc.attn_mix, "Mistral 5 explicit attn_mix honored");
    check((tc.layers == std::array<int, 5>{5, 13, 21, 29, 37}), "Mistral 5 attn_mix tap layers");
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

    // Slow GPU / offload convergence: steady 22ms observations must converge upward instead of stalling forever
    DmtpBucketEwma slow_ewma;
    slow_ewma.init(6.4f, 6.75f, 7.1f, 9.3f, 13.5f);
    for (int i = 0; i < 60; ++i) slow_ewma.observe(8, 22.0);
    check(slow_ewma.r_ms[3] > 20.0f, "EWMA converges upward on genuinely slower GPUs");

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

  // Feed every registered Mistral 5 public VX_M5_* default straight from kPublicEnvVars into the real parsers
  {
    using namespace vx::mistral5;
    int m5_checked = 0;
    for (const auto& ev : vx::kPublicEnvVars) {
      if (ev.category != "mistral5") continue;
      const std::string def_s(ev.default_val);
      if (ev.name == "VX_M5_EP_AUX") {
        check(parse_m5_tristate_env(ev.name, def_s.c_str()) == M5TriState::Auto, "VX_M5_EP_AUX default parses as Auto");
      } else if (ev.name == "VX_M5_P2P") {
        check(parse_m5_tristate_env(ev.name, def_s.c_str()) == M5TriState::Auto, "VX_M5_P2P default parses as Auto");
      } else if (ev.name == "VX_M5_EP_AUX_EXPS") {
        check(!parse_m5_auto_positive_int_env(ev.name, def_s.c_str()).has_value(),
              "VX_M5_EP_AUX_EXPS default 'auto' parses as unset");
      } else if (ev.name == "VX_M5_CPU_THREADS") {
        check(!parse_m5_auto_positive_int_env(ev.name, def_s.c_str(), true).has_value(),
              "VX_M5_CPU_THREADS default 'auto' parses as unset");
      } else if (ev.name == "VX_M5_PREFILL_CPU_PCT") {
        check(!parse_m5_auto_nonneg_int_env(ev.name, def_s.c_str()).has_value(),
              "VX_M5_PREFILL_CPU_PCT default 'auto' parses as unset");
      } else if (ev.name == "VX_M5_LL128") {
        const auto v = parse_m5_auto_nonneg_int_env(ev.name, def_s.c_str());
        check(v.has_value() && *v == 1, "VX_M5_LL128 default parses as 1");
      } else if (ev.name == "VX_M5_REMOTE_AUX") {
        std::string host;
        uint16_t port = 0;
        check(def_s.empty() && !parse_m5_remote_aux_spec(def_s, &host, &port),
              "VX_M5_REMOTE_AUX default is empty (disabled)");
        check(parse_m5_remote_aux_spec("10.254.42.2:19800", &host, &port) &&
                  host == "10.254.42.2" && port == 19800u,
              "VX_M5_REMOTE_AUX host:port parses cleanly");
      } else if (ev.name == "VX_M5_REMOTE_AUX_TIMEOUT_MS") {
        const auto v = parse_m5_auto_positive_int_env(ev.name, def_s.c_str());
        check(v.has_value() && *v == 60000, "VX_M5_REMOTE_AUX_TIMEOUT_MS default parses as 60000");
      } else if (ev.name == "VX_M5_REMOTE_AUX_SPIN_MS") {
        const auto v = parse_m5_auto_nonneg_int_env(ev.name, def_s.c_str());
        check(v.has_value() && *v == 25, "VX_M5_REMOTE_AUX_SPIN_MS default parses as 25");
      } else {
        const M5TriState ts = parse_m5_tristate_env(ev.name, def_s.c_str());
        check(ts == M5TriState::On || ts == M5TriState::Off || ts == M5TriState::Auto,
              "VX_M5_* tristate default parses cleanly");
      }
      ++m5_checked;
    }
    check(m5_checked == 17, "all 17 public VX_M5_* env vars verified against real parsers");
    check(parse_m5_tristate_env("VX_M5_P2P", "AUTO") == M5TriState::Auto, "VX_M5_P2P uppercase AUTO");
    check(parse_m5_tristate_env("VX_M5_P2P", "0") == M5TriState::Off, "VX_M5_P2P 0 -> Off");
    check(parse_m5_tristate_env("VX_M5_P2P", "1") == M5TriState::On, "VX_M5_P2P 1 -> On");
    check(parse_m5_auto_positive_int_env("VX_M5_EP_AUX_EXPS", "112") == 112, "VX_M5_EP_AUX_EXPS 112");
    check(!parse_m5_auto_positive_int_env("VX_M5_CPU_THREADS", "0", true).has_value(), "VX_M5_CPU_THREADS 0 -> auto");
    expect_throw([] { return parse_m5_auto_positive_int_env("VX_M5_EP_AUX_EXPS", "0"); },
                 "VX_M5_EP_AUX_EXPS=0 rejected");
    expect_throw([] { return parse_m5_auto_positive_int_env("VX_M5_EP_AUX_EXPS", "invalid"); },
                 "VX_M5_EP_AUX_EXPS=invalid rejected");
    expect_throw([] { return parse_m5_tristate_env("VX_M5_P2P", "bogus"); }, "VX_M5_P2P=bogus rejected");
    expect_throw([] { return parse_m5_tristate_env("VX_M5_EP_AUX", "-1"); }, "VX_M5_EP_AUX=-1 rejected");
  }

  // Validate shared Selection builder (`vx serve` + `vx bench`) batch-invariance propagation
  {
    const auto s_def = vx::serve::build_serve_selection({});
    check(!s_def.require_batch_invariance, "default selection leaves require_batch_invariance off");

    const auto s_ci = vx::serve::build_serve_selection({{"check-invariance", "1"}});
    check(s_ci.require_batch_invariance, "--check-invariance enables require_batch_invariance");

    const auto s_chk = vx::serve::build_serve_selection({{"check", "1"}});
    check(s_chk.require_batch_invariance, "--check enables require_batch_invariance");

    const auto s_rep = vx::serve::build_serve_selection({{"reproducible", "1"}});
    check(s_rep.require_batch_invariance, "--reproducible enables require_batch_invariance");

    const auto s_topt = vx::serve::build_serve_selection({{"track-opt", "s2:foo=1|s3:bar=0;repro=1"}});
    check(s_topt.require_batch_invariance, "--track-opt s3:...;repro=1 enables require_batch_invariance");

    // S3 '+' merge syntax (`s3:+repro=1`), bare `repro`, last-value-wins (`repro=1;repro=0`), `VX_S3` env merge,
    // `off=1` / `builtin_moe=1`, and `--track-off s3` suppression:
    const std::map<std::string, std::string> plus_opts = {{"track-opt", "s3:+repro=1"}};
    const auto s_plus = vx::serve::build_serve_selection(plus_opts);
    check(s_plus.require_batch_invariance, "--track-opt s3:+repro=1 enables require_batch_invariance");
    {
      float rr_p = -1.0f, rp_p = -9.0f;
      vx::serve::resolve_serve_relax_defaults(plus_opts, s_plus, rr_p, rp_p);
      check(rr_p == 0.0f && rp_p == 0.0f, "--track-opt s3:+repro=1 disables default relax_r and relax_prose");
    }
    check(vx::serve::track_opt_requests_s3_repro("s3:+repro"), "bare s3:+repro treated as repro=1");
    check(!vx::serve::track_opt_requests_s3_repro("s3:repro=1;repro=0"), "last-value-wins repro=1;repro=0 -> off");
    check(vx::serve::track_opt_requests_s3_repro("s3:repro=0;repro=1"), "last-value-wins repro=0;repro=1 -> on");
    check(vx::serve::track_opt_requests_s3_repro("s3:+cpus=0,2,4", "", "repro=1"),
          "VX_S3=repro=1 preserved by s3:+cpus=0,2,4 merge (commas inside cpus list preserved)");
    check(!vx::serve::track_opt_requests_s3_repro("s3:cpus=0,2,4", "", "repro=1"),
          "non-'+' s3:cpus=0,2,4 replaces VX_S3=repro=1");
    check(!vx::serve::track_opt_requests_s3_repro("s3:+repro=0", "", "repro=1"),
          "s3:+repro=0 overrides VX_S3=repro=1");
    check(!vx::serve::track_opt_requests_s3_repro("s3:+repro=1", "s5, s3"),
          "--track-off 's5, s3' (with whitespace) disables S3 repro batch-invariance force");
    {
      const auto off_toks = vx::cli::parse_track_off_csv(" s5 , s3 , none , ");
      check(off_toks.size() == 2 && off_toks[0] == "s5" && off_toks[1] == "s3",
            "parse_track_off_csv trims whitespace and drops empty/none items");
    }
    check(!vx::serve::track_opt_requests_s3_repro("s3:off=1;repro=1"),
          "s3:off=1 skips S3 and does not force batch invariance");
    check(vx::serve::track_opt_requests_s3_repro("s3:+repro=1; off=0", "", "off=1"),
          "s3:+repro=1; off=0 trims whitespace and overrides VX_S3=off=1");
    check(vx::serve::track_opt_requests_s3_repro("s3:builtin_moe=1;repro=1"),
          "s3:builtin_moe=1 still runs S3 prepare_state and honors repro=1");

    // Multi-segment --track-opt parsing + relax default suppression when s3:repro=1 is in a non-first segment
    std::map<std::string, std::string> topts;
    vx::cli::parse_track_opts("s5:ple_ahead=0|s3:cpus=0-3;repro=1", topts);
    check(topts["s5"] == "ple_ahead=0" && topts["s3"] == "cpus=0-3;repro=1",
          "parse_track_opts splits '|'-separated track options");
    check(vx::cli::track_opts_s3_repro(topts), "track_opts_s3_repro detects repro=1 in multi-segment track-opt");
    {
      std::map<std::string, std::string> rep_seg;
      vx::cli::parse_track_opts("s3:+cpus=0-3|s3:+repro=1", rep_seg);
      check(vx::cli::track_opts_s3_repro(rep_seg, "", "tier=0"),
            "repeated s3:+...|s3:+repro=1 preserves leading '+' merge and repro=1");
      std::map<std::string, std::string> concat_seg;
      vx::cli::parse_track_opts("s3:cpus=0-3|s3:repro=1", concat_seg);
      const auto resolved_concat = vx::cli::resolve_s3_opts_map(concat_seg, "");
      check(resolved_concat.at("cpus") == "0-3" && resolved_concat.at("repro") == "1",
            "repeated non-'+' s3 segments concatenate and preserve earlier keys");
    }

    float rr = -1.0f, rp = -9.0f;
    const std::map<std::string, std::string> multi_topt_opts = {{"track-opt", "s5:ple_ahead=0|s3:repro=1"}};
    const auto s_multi = vx::serve::build_serve_selection(multi_topt_opts);
    check(s_multi.require_batch_invariance, "multi-segment s5:...|s3:repro=1 sets require_batch_invariance");
    vx::serve::resolve_serve_relax_defaults(multi_topt_opts, s_multi, rr, rp);
    check(rr == 0.0f && rp == 0.0f, "multi-segment s5:...|s3:repro=1 disables default relax_r and relax_prose");

    // Unified `--mode lossless` (= Mode::Exact + lossless_preset) and `--mode fast` presets + individual option overrides:
    const auto s_lossless = vx::serve::build_serve_selection({{"mode", "lossless"}});
    check(s_lossless.mode == vx::kern::Mode::Exact && s_lossless.lossless_preset && !s_lossless.fast_preset &&
              !s_lossless.has_disable("*/dense2", false) && s_lossless.route_tau == 0.0f,
          "--mode lossless resolves to Mode::Exact with lossless_preset=true, keeps lossless dense2, and disables fast_preset");
    {
      vx::kern::Registry reg;
      vx::kern::register_s1_kernels(reg, 64);
      vx::kern::apply_s1_verdicts(reg, 64);
      vx::kern::register_s4_prefill_entries(reg);
      vx::kern::CardKey v100;
      v100.name = "V100-SXM2-16GB";
      v100.cc_major = 7;
      v100.cc_minor = 0;
      v100.vram = 16ull << 30;
      const auto s_exact = vx::serve::build_serve_selection({{"mode", "exact"}});
      // --mode exact strictly rejects kcheck_compat (Unverified full-model) formats like VTQ_T5 (format id 69),
      // while --mode lossless admits lossless kcheck_compat S1 / pf_gemm_hilo kernels and still blocks all lossy ops.
      check(reg.find("expert_gate_up", 69u, 1, v100, s_exact) == nullptr,
            "--mode exact keeps strict rejection of kcheck_compat VTQ_T5");
      check(reg.find("expert_gate_up", 69u, 1, v100, s_lossless) != nullptr,
            "--mode lossless allows kcheck_compat lossless S1 VTQ_T5");
      check(reg.find("pf_gemm_hilo", 69u, 2048, v100, s_lossless) != nullptr,
            "--mode lossless allows kcheck_compat lossless pf_gemm_hilo VTQ_T5");
      check(reg.find("pf_gemm_hi", 69u, 2048, v100, s_lossless) == nullptr,
            "--mode lossless still blocks lossy pf_gemm_hi");
      check(reg.find("kv", vx::kern::kv_format(1u, 1u), 1, v100, s_lossless) == nullptr,
            "--mode lossless still blocks lossy FP16 KV");
      check(reg.find("kv", vx::kern::kv_format(0u, 0u), 1, v100, s_lossless) != nullptr,
            "--mode lossless selects exact FP32 KV");
    }
    {
      float lrr = -1.0f, lrp = -9.0f;
      vx::serve::resolve_serve_relax_defaults({{"mode", "lossless"}}, s_lossless, lrr, lrp);
      check(lrr == 0.0f && lrp == 0.0f, "--mode lossless disables relax_r and relax_prose");
    }
    bool lossless_rejected_tau = false;
    try {
      (void)vx::serve::build_serve_selection({{"mode", "lossless"}, {"route-tau", "0.13"}});
    } catch (const std::exception&) {
      lossless_rejected_tau = true;
    }
    check(lossless_rejected_tau, "--mode lossless rejects lossy --route-tau");

    bool lossless_rejected_far = false;
    try {
      (void)vx::serve::build_serve_selection({{"mode", "lossless"}, {"pf-far-topk", "2"}});
    } catch (const std::exception&) {
      lossless_rejected_far = true;
    }
    check(lossless_rejected_far, "--mode lossless rejects lossy --pf-far-topk");

    const std::map<std::string, std::string> fast_opts = {{"mode", "fast"}};
    const auto s_fast = vx::serve::build_serve_selection(fast_opts);
    check(s_fast.mode == vx::kern::Mode::Default && s_fast.fast_preset,
          "--mode fast resolves to Default with fast_preset=true");
    check(s_fast.has_opt_in("pf_hi") && s_fast.has_opt_in("pf_far") && s_fast.has_opt_in("relax"),
          "--mode fast bundles pf_hi, pf_far, and relax");
    {
      float frr = -1.0f, frp = -9.0f;
      vx::serve::resolve_serve_relax_defaults(fast_opts, s_fast, frr, frp);
      check(frr > 0.29f && frr < 0.31f && frp > 0.09f && frp < 0.11f,
            "--mode fast defaults to relax 0.30 / prose 0.10");
    }

    // Individual overrides on top of `--mode fast`:
    const std::map<std::string, std::string> fast_ov = {
        {"mode", "fast"}, {"no-relax", "1"}, {"pf-far-topk", "0"}, {"pf-lastdead", "0"}, {"route-tau", "0.13"}};
    const auto s_fast_ov = vx::serve::build_serve_selection(fast_ov);
    check(s_fast_ov.has_opt_in("pf_hi") && !s_fast_ov.has_opt_in("pf_far") && s_fast_ov.has_disable("pf_far") &&
              !s_fast_ov.has_opt_in("relax") && s_fast_ov.has_disable("relax") && s_fast_ov.pf_lastdead == 0 &&
              s_fast_ov.route_tau > 0.129f && s_fast_ov.route_tau < 0.131f && s_fast_ov.has_opt_in("route-tau"),
          "--mode fast allows individual override of no-relax, pf-far-topk=0, pf-lastdead=0, and route-tau");
    {
      float orr = -1.0f, orp = -9.0f;
      vx::serve::resolve_serve_relax_defaults(fast_ov, s_fast_ov, orr, orp);
      check(orr == 0.0f && orp == 0.0f, "--mode fast --no-relax turns off relax cleanly");
    }
    // --mode default is lossless (0.0f / 0.0f), and explicit --relax 0 zeros both relax_r and relax_r_prose
    {
      const std::map<std::string, std::string> def_opts;
      const auto s_def_relax = vx::serve::build_serve_selection(def_opts);
      float drr = -1.0f, drp = -9.0f;
      vx::serve::resolve_serve_relax_defaults(def_opts, s_def_relax, drr, drp);
      check(drr == 0.0f && drp == 0.0f, "--mode default is lossless (relax_r=0, relax_r_prose=0)");

      const std::map<std::string, std::string> zero_fast = {{"mode", "fast"}, {"relax", "0"}};
      const auto s_zf = vx::serve::build_serve_selection(zero_fast);
      float zrr = -1.0f, zrp = -9.0f;
      vx::serve::resolve_serve_relax_defaults(zero_fast, s_zf, zrr, zrp);
      check(zrr == 0.0f && zrp == 0.0f, "--mode fast --relax 0 zeros both relax_r and relax_r_prose");
    }

    // Individual opt-ins on top of default mode:
    const auto s_ind = vx::serve::build_serve_selection(
        {{"pf-far-topk", "2"}, {"pf-far-near", "4096"}, {"pf-lastdead", "1"}, {"route-tau", "0.10"}});
    check(s_ind.pf_far_topk == 2 && s_ind.pf_far_near == 4096 && s_ind.pf_lastdead == 1 &&
              s_ind.has_opt_in("pf_far") && s_ind.has_opt_in("route-tau") && s_ind.route_tau > 0.099f,
          "individual flags enable pf_far, pf_lastdead, and route-tau cleanly in default mode");
  }

  // Validate `vx bench --backend mock` CLI safeguards & JSON fields (`--each-item` + `--check-invariance` rejection,
  // `invariance_checked` / `invariance_comparisons`, `sample_token_ids`, and relative/absolute `--out` collision check).
  {
    auto run_bench_args = [](std::vector<std::string> args) -> int {
      std::vector<char*> argv;
      argv.reserve(args.size());
      for (auto& s : args) argv.push_back(s.data());
      return vx::serve::command("bench", static_cast<int>(argv.size()), argv.data(), nullptr);
    };

    check(run_bench_args({"vx", "bench", "--backend", "mock", "--each-item", "--check-invariance", "--n", "1",
                          "--max-tokens", "4"}) != 0,
          "vx bench rejects --each-item combined with --check-invariance");
    check(run_bench_args({"vx", "bench", "--backend", "mock", "--mode", "lossless", "--n", "1",
                          "--max-tokens", "4"}) == 0,
          "vx bench accepts --mode lossless end-to-end");
    check(run_bench_args({"vx", "bench", "--backend", "mock", "--mode", "fast", "--n", "1",
                          "--max-tokens", "4"}) == 0,
          "vx bench accepts --mode fast end-to-end");
    check(run_bench_args({"vx", "bench", "--backend", "mock", "--repeat-penalty", "1.05", "--dry-multiplier", "0.6",
                          "--n", "1", "--max-tokens", "4"}) == 0,
          "vx bench/serve parser accepts --repeat-penalty and --dry-multiplier flags");

    namespace fs = std::filesystem;
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("vx_serve_fixture_bench_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path rep_no_inv = tmp_dir / "no_inv.json";
    const fs::path rep_with_inv = tmp_dir / "with_inv.json";
    const fs::path rep_each = tmp_dir / "each_item.json";

    // Relative vs absolute duplicate `--out` alias detection on a non-existent file (and `--set` collision check)
    {
      const fs::path set_a = tmp_dir / "set_a.json";
      const fs::path set_b = tmp_dir / "set_b.json";
      {
        std::ofstream fa(set_a);
        fa << R"([{"id":"p1","kind":"en","p":"hello"}])";
        std::ofstream fb(set_b);
        fb << R"([{"id":"p2","kind":"code","p":"world"}])";
      }
      const std::string two_sets = vx::platform::path_to_utf8(set_a) + ";" + vx::platform::path_to_utf8(set_b);
      const fs::path prev_cwd = fs::current_path(ec);
      if (!ec) {
        fs::current_path(tmp_dir, ec);
        if (!ec) {
          const std::string distinct_out = "./alias_ok_a.json;" + vx::platform::path_to_utf8(tmp_dir / "alias_ok_b.json");
          const int ok_rc = run_bench_args(
              {"vx", "bench", "--backend", "mock", "--set", two_sets, "--n", "1", "--max-tokens", "2", "--out", distinct_out});
          const std::string dup_out = "./alias_dup.json;" + vx::platform::path_to_utf8(tmp_dir / "alias_dup.json");
          const int dup_rc = run_bench_args(
              {"vx", "bench", "--backend", "mock", "--set", two_sets, "--n", "1", "--max-tokens", "2", "--out", dup_out});
          const std::string collide_set_out = "./set_a.json;" + vx::platform::path_to_utf8(tmp_dir / "alias_ok_c.json");
          const int collide_rc = run_bench_args({"vx", "bench", "--backend", "mock", "--set", two_sets, "--n", "1",
                                                 "--max-tokens", "2", "--out", collide_set_out});
          fs::current_path(prev_cwd, ec);
          check(ok_rc == 0, "vx bench multi-set succeeds when --out paths are distinct");
          check(dup_rc != 0, "vx bench rejects relative and absolute --out aliases to the same file");
          check(collide_rc != 0, "vx bench rejects relative --out alias colliding with absolute --set input file");
        }
      }
    }

    check(run_bench_args({"vx", "bench", "--backend", "mock", "--n", "1", "--reps", "1", "--max-tokens", "6", "--out",
                          vx::platform::path_to_utf8(rep_no_inv)}) == 0,
          "vx bench --backend mock without --check-invariance succeeds");
    {
      std::ifstream f(rep_no_inv);
      const json jr = json::parse(f);
      check(jr["invariance_checked"] == false && jr["invariance_comparisons"] == 0 &&
                jr["invariance_mismatches"].is_null(),
            "non-invariance bench report records invariance_checked=false and null mismatches");
      const auto& tids = jr["runs"][0]["requests"][0]["sample_token_ids"];
      check(tids.is_array() && tids.size() == 6, "bench report emits sample_token_ids array");
    }

    check(run_bench_args({"vx", "bench", "--backend", "mock", "--n", "1,2", "--reps", "1", "--max-tokens", "6",
                          "--check-invariance", "--out", vx::platform::path_to_utf8(rep_with_inv)}) == 0,
          "vx bench --backend mock --check-invariance succeeds");
    {
      std::ifstream f(rep_with_inv);
      const json jr = json::parse(f);
      check(jr["invariance_checked"] == true && jr["invariance_comparisons"] == 3 && jr["invariance_mismatches"] == 0,
            "invariance bench report records exact comparison count (1+2=3) and 0 mismatches");
    }

    check(run_bench_args({"vx", "bench", "--backend", "mock", "--each-item", "--reps", "1", "--max-tokens", "5",
                          "--out", vx::platform::path_to_utf8(rep_each)}) == 0,
          "vx bench --backend mock --each-item succeeds");
    {
      std::ifstream f(rep_each);
      const json jr = json::parse(f);
      check(jr["invariance_checked"] == false && jr["invariance_comparisons"] == 0 &&
                jr["invariance_mismatches"].is_null(),
            "--each-item bench report records invariance_checked=false");
      check(jr["runs"][0]["sample_token_ids"].is_array() && jr["runs"][0]["sample_token_ids"].size() == 5,
            "--each-item bench report emits sample_token_ids on final rep");
    }
    fs::remove_all(tmp_dir, ec);
  }
}

void test_grammar_fast_helpers_exact_parity() {
  const std::vector<std::string> vocab = {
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
    // 1. Cold direct-DFA is_token_allowed() BEFORE allowed() must NOT expand the full vocab mask!
    const uint64_t computed_before = vx::serve::grammar_stats(g).mask_computed;
    std::vector<uint8_t> cold(static_cast<size_t>(V), 0);
    for (int32_t t = 0; t < V; ++t) cold[static_cast<size_t>(t)] = g.is_token_allowed(st, t, V) ? 1u : 0u;
    check(!g.is_token_allowed(st, -1, V) && !g.is_token_allowed(st, V, V), "is_token_allowed rejects out-of-range tokens");
    check(vx::serve::grammar_stats(g).mask_computed == computed_before,
          "cold direct-DFA is_token_allowed must never expand full vocab mask");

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

    // 3. Warm is_token_allowed() after mask cache population
    for (int32_t t = 0; t < V; ++t) {
      check((g.is_token_allowed(st, t, V) ? 1u : 0u) == ref[static_cast<size_t>(t)], label);
    }

    // 4. Packed u32 bitmask copy parity (including tail-bit masking when V is not a multiple of 32)
    std::vector<uint32_t> u32(static_cast<size_t>((V + 31) / 32), 0xAAAAAAAAu);
    check(g.allowed_bits32(st, V, u32.data(), u32.size()) == V, label);
    for (int32_t t = 0; t < V; ++t) {
      const uint8_t bit = static_cast<uint8_t>((u32[static_cast<size_t>(t >> 5)] >> (t & 31)) & 1u);
      check(bit == ref[static_cast<size_t>(t)], label);
    }
    if ((V & 31) != 0) {
      const uint32_t tail_mask = ~((1u << (V & 31)) - 1u);
      check((u32.back() & tail_mask) == 0u, "allowed_bits32 clears padding tail bits");
    }

    // 5. Unique-token fast check parity
    const int32_t got_unique = g.single_allowed_token(st, V);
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
    const std::vector<int32_t> seq = {3, 5, 6, 7, 15, 16, 17, 8, 7, 10, 11, 6, 12, 13, 4};
    for (int32_t tid : seq) {
      verify_state_exact(*g, st, "json schema state parity");
      check(g->is_token_allowed(st, tid, V), "sequence token allowed");
      st = g->advance(st, tid);
    }
    verify_state_exact(*g, st, "json schema terminal state parity");
    check(g->is_token_allowed(st, 0, V), "EOS allowed at JSON end");
    check(g->single_allowed_token(st, V) == 0, "unique EOS at JSON end");
  }

  // B. Lazy grammar (waiting before trigger, then strict literal special + forced token)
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
    check(g->single_allowed_token(st, V) == 21, "unique special literal token");
    st = g->advance(st, 21);
    verify_state_exact(*g, st, "lazy post-special parity");
    check(g->single_allowed_token(st, V) == 22, "unique 'x' token");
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
    check(g->single_allowed_token(st, V) == 8, "unique <[8]> token");
    st = g->advance(st, 8);
    verify_state_exact(*g, st, "token-elem !<[9]> parity");
    check(!g->is_token_allowed(st, 9, V) && !g->is_token_allowed(st, 2, V) && g->is_token_allowed(st, 8, V),
          "!<[9]> excludes 9 and empty");
  }
}

void test_wave1_jump_forward_and_anthropic_api() {
  // 1) Lossless Grammar Jump-Forward (forced_tokens) where single_allowed_token() == -1
  {
    const std::vector<std::string> vocab = {
        "<|im_end|>",    // 0: special EOS
        "{",             // 1
        "\"",            // 2
        "g",             // 3: prefix of gpuIndex (forces single_allowed_token == -1)
        "gpu",           // 4: longest-match part 1
        "Index",         // 5: longest-match part 2
        "\":",           // 6
        " ",             // 7
        "0",             // 8
        "1",             // 9
        "}",             // 10
        ",",             // 11
    };
    const int32_t V = static_cast<int32_t>(vocab.size());
    auto trie = vx::serve::build_vocab_trie(vocab, {0});
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"gpuIndex":{"type":"integer"}},"required":["gpuIndex"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);

    uint64_t st = g->start();
    st = g->advance(st, 1);  // '{'
    st = g->advance(st, 2);  // '"'
    check(g->single_allowed_token(st, V) == -1, "BPE prefix split causes single_allowed_token == -1");
    const auto jf = g->forced_tokens(st, 8);
    check(jf.size() == 3 && jf[0] == 4 && jf[1] == 5 && jf[2] == 6,
          "forced_tokens jumps entire mandatory JSON key + colon ('gpu' + 'Index' + '\":')");
    for (int32_t ft : jf) {
      check(g->is_token_allowed(st, ft, V), "every jump-forward token is strictly allowed");
      st = g->advance(st, ft);
    }
    check(g->forced_tokens(st, 8).empty(), "forced_tokens returns empty at branching integer value state");
  }

  // 2) Native Anthropic /v1/messages & /v1/messages/count_tokens + OpenAI top_nsigma/xtc validation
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
  hc.api_key = "test-anth-secret";
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();
  httplib::Client cli("127.0.0.1", svr.port());
  const httplib::Headers auth_h = {{"x-api-key", "test-anth-secret"}};

  // 2a. CORS allows anthropic-version & anthropic-beta
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/messages", h);
    check(r && r->status == 204, "OPTIONS /v1/messages CORS 204");
    const std::string ah = r->get_header_value("Access-Control-Allow-Headers");
    check(ah.find("anthropic-version") != std::string::npos && ah.find("anthropic-beta") != std::string::npos,
          "CORS exposes anthropic-version & anthropic-beta");
  }

  // 2b. Missing auth -> 401; missing max_tokens -> 400 Anthropic error envelope; image block -> clean 400
  {
    const std::string bad = json{{"model", "qwen4-35b-a3b"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}}.dump();
    auto r_noauth = cli.Post("/v1/messages", bad, "application/json");
    check(r_noauth && r_noauth->status == 401, "POST /v1/messages without x-api-key -> 401");
    auto r = cli.Post("/v1/messages", auth_h, bad, "application/json");
    check(r && r->status == 400, "POST /v1/messages missing max_tokens -> 400");
    const json ej = json::parse(r->body);
    check(ej["type"] == "error" && ej["error"]["type"] == "invalid_request_error",
          "Anthropic error envelope format");

    const std::string img_req = json{
        {"model", "qwen4-35b-a3b"},
        {"max_tokens", 16},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content",
                            json::array({json{{"type", "image"},
                                              {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", "AA=="}}}},
                                         json{{"type", "text"}, {"text", "describe"}}})}}})},
    }.dump();
    auto r_img = cli.Post("/v1/messages", auth_h, img_req, "application/json");
    check(r_img && r_img->status == 400, "POST /v1/messages image block cleanly returns 400 on text-only VoltaXceed");
    const json ij = json::parse(r_img->body);
    check(ij["type"] == "error" && ij["error"]["type"] == "invalid_request_error",
          "Anthropic image-unsupported error uses Anthropic error envelope");
  }

  // 2c. POST /v1/messages/count_tokens
  {
    const std::string ct_body = json{
        {"model", "qwen4-35b-a3b"},
        {"system", json::array({json{{"type", "text"}, {"text", "You are helpful."}, {"cache_control", {{"type", "ephemeral"}}}}})},
        {"messages", json::array({json{{"role", "user"}, {"content", "hello world"}}})},
    }.dump();
    auto r = cli.Post("/v1/messages/count_tokens", auth_h, ct_body, "application/json");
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
    auto r = cli.Post("/v1/messages", auth_h, msg_req.dump(), "application/json");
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

void test_wave1_async_cpu_overlap() {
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
    mc.window_ms = 15.0;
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
    check(sink->done && sink->fin == vx::serve::Finish::Length, "async overlap request finishes cleanly");
    check(!sink->saw_tokens_after_done, "strict FIFO guarantees on_tokens strictly precedes on_done");
    out_toks = sink->tokens;
    async_batches = sched.stats().async_deliver_batches;
    sched.stop();
    return ms;
  };

  std::vector<int32_t> toks_sync, toks_async;
  uint64_t b_sync = 0, b_async = 0;
  const double ms_sync = run_mode(false, toks_sync, b_sync);
  const double ms_async = run_mode(true, toks_async, b_async);

  check(toks_sync == toks_async && toks_sync.size() == 10, "async overlap produces bit-exact identical tokens");
  check(b_sync == 0 && b_async == 10, "async_deliver_batches tracks overlapped batches accurately");
  check(ms_async < ms_sync * 0.78, "async CPU-GPU overlap measurably accelerates end-to-end latency");
}

void test_wave1_model_hotswap() {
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
  auto bA = vx::serve::make_mock_backend(mcA);
  vx::serve::SchedConfig sc;
  auto sA = std::make_unique<vx::serve::Scheduler>(*bA, sc);
  vx::serve::ApiConfig acA;
  acA.model_id = "model-alpha-v1";
  auto apiA = std::make_unique<vx::serve::Api>(*sA, tok, &tmpl, trie, acA);

  std::unique_ptr<vx::serve::Backend> bB;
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
    bB = vx::serve::make_mock_backend(mcB);
    sB = std::make_unique<vx::serve::Scheduler>(*bB, sc);
    vx::serve::ApiConfig acB = acA;
    acB.model_id = next_id;
    apiB = std::make_unique<vx::serve::Api>(*sB, tok, &tmpl, trie, acB);
    publish(apiB.get());
    return vx::serve::HttpReply{200, "application/json", json{{"status", "swapped"}, {"model", next_id}}.dump()};
  });
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());

  auto r_m1 = cli.Get("/v1/models");
  check(r_m1 && r_m1->status == 200 && json::parse(r_m1->body)["data"][0]["id"] == "model-alpha-v1",
        "initial model is model-alpha-v1");

  auto r_sw = cli.Post("/v1/models/swap", R"({"model":"model-beta-v2"})", "application/json");
  check(r_sw && r_sw->status == 200 && json::parse(r_sw->body)["status"] == "swapped",
        "POST /v1/models/swap succeeds with 200 OK");

  auto r_m2 = cli.Get("/v1/models");
  check(r_m2 && r_m2->status == 200 && json::parse(r_m2->body)["data"][0]["id"] == "model-beta-v2",
        "GET /v1/models reflects swapped model-beta-v2 on same port");

  auto r_chat = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0})",
                         "application/json");
  check(r_chat && r_chat->status == 200 && json::parse(r_chat->body)["model"] == "model-beta-v2",
        "POST /v1/chat/completions serves cleanly from hot-swapped model-beta-v2");

  if (sB) sB->stop();
  svr.stop();
}

void test_wave2_hicache_radix_l2_l3() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_wave2_hicache";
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

  std::vector<int32_t> pA(128), pB(128), pC(128);
  for (int i = 0; i < 128; ++i) {
    pA[static_cast<size_t>(i)] = 10 + (i % 50);
    pB[static_cast<size_t>(i)] = 100 + (i % 50);
    pC[static_cast<size_t>(i)] = 200 + (i % 50);
  }

  // Phase 1: Tight VRAM KV pool (5 pages, page_tokens=64) -> forces L1->L2 demotion + L3 write-through
  std::vector<int32_t> expected_out_A;
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 5;
    mc.salt = 0x12345678ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.max_radix_nodes = 16;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA1 = run_one(sched, pA, 4);
    check(rA1->done && rA1->fin == vx::serve::Finish::Length, "HiCache phase1 pA1 finishes cleanly");
    check(rA1->usage.reused == 0, "HiCache phase1 pA1 starts cold");
    expected_out_A = rA1->tokens;

    auto rB1 = run_one(sched, pB, 4);
    check(rB1->done && rB1->fin == vx::serve::Finish::Length, "HiCache phase1 pB1 finishes cleanly");

    auto rC1 = run_one(sched, pC, 4);
    check(rC1->done && rC1->fin == vx::serve::Finish::Length, "HiCache phase1 pC1 finishes cleanly under tight VRAM");

    const auto st_after_c = sched.stats();
    check(st_after_c.radix_demotions > 0, "HiCache tight VRAM triggered L1->L2 Radix demotion");
    check(st_after_c.radix_disk_writes >= 3, "HiCache write-through persisted checkpoints to L3 NVMe dir");

    auto rA2 = run_one(sched, pA, 4);
    check(rA2->done && rA2->fin == vx::serve::Finish::Length, "HiCache phase1 pA2 finishes cleanly");
    check(rA2->usage.reused == 128, "HiCache phase1 pA2 reused 100% of prompt from L2 RAM");
    check(rA2->tokens == expected_out_A, "HiCache phase1 pA2 output matches cold run bit-exact");
    check(sched.stats().radix_l2_hits >= 1, "HiCache recorded radix_l2_hits >= 1");

    sched.stop();
  }

  // Phase 2: Cold Server Restart Recovery (same compat_hash -> L3 hit with 0 prefill tokens)
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x12345678ULL;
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
    check(rA_cold->done && rA_cold->fin == vx::serve::Finish::Length, "HiCache phase2 cold-restart pA finishes cleanly");
    check(rA_cold->usage.reused == 128, "HiCache phase2 cold-restart pA reused 100% from L3 NVMe");
    check(rA_cold->tokens == expected_out_A, "HiCache phase2 cold-restart pA bit-exact with phase1");
    check(sched.stats().radix_l3_hits >= 1, "HiCache phase2 recorded radix_l3_hits >= 1");
    check(sched.stats().prefill_tokens == 0, "HiCache phase2 ran ZERO prompt prefill tokens on exact L3 hit");

    sched.stop();
  }

  // Phase 3: Compatibility Guard (different model salt -> stale disk files safely ignored)
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x99999999ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_diff = run_one(sched, pA, 4);
    check(rA_diff->done && rA_diff->fin == vx::serve::Finish::Length, "HiCache phase3 mismatched compat_hash runs cleanly");
    check(rA_diff->usage.reused == 0 && sched.stats().radix_l3_hits == 0,
          "HiCache phase3 mismatched compat_hash ignored stale L3 files");

    sched.stop();
  }

  // Phase 4: Corruption guard (bit-flip in .vxp payload -> checksum rejects and falls back to fresh prefill)
  {
    for (const auto& de : fs::directory_iterator(cache_dir, ec)) {
      if (de.is_regular_file(ec) && de.path().extension() == ".vxp") {
        std::fstream f(de.path(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(0, std::ios::end);
        const std::streamoff sz = static_cast<std::streamoff>(f.tellg());
        if (sz > 80) {
          f.seekg(sz - std::streamoff{4});
          char b = 0;
          f.read(&b, 1);
          b ^= 0x5A;
          f.seekp(sz - std::streamoff{4});
          f.write(&b, 1);
        }
      }
    }
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x12345678ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);
    auto rA_corrupt = run_one(sched, pA, 4);
    check(rA_corrupt->done && rA_corrupt->fin == vx::serve::Finish::Length,
          "HiCache phase4 corrupted .vxp falls back cleanly to fresh prefill");
    check(rA_corrupt->usage.reused == 0 && rA_corrupt->tokens == expected_out_A,
          "HiCache phase4 corrupted .vxp produces exact output via clean fallback");
    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_wave2_lora_http_and_ko_en_penalty() {
  struct LoraMockBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float adapter_scale = 1.0f;
    float last_ko_en_override = -99.0f;
    bool last_ko_en_force = false;
    bool last_prefill_ko_en_force = false;
    float last_prefill_ko_en_override = -99.0f;
    explicit LoraMockBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      for (const auto& it : items) {
        last_prefill_ko_en_override = it.ko_en_penalty_override;
        last_prefill_ko_en_force = it.ko_en_penalty_force;
      }
      inner->prefill(items);
    }
    bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                      bool has_grammar, std::vector<float>& logits,
                                      bool has_tools = false,
                                      float ko_en_penalty_override = -1.f,
                                      bool ko_en_penalty_force = false) override {
      last_ko_en_override = ko_en_penalty_override;
      last_ko_en_force = ko_en_penalty_force;
      return inner->apply_first_token_lang_guard(slot, prompt, has_grammar, logits, has_tools,
                                                 ko_en_penalty_override, ko_en_penalty_force);
    }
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

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.salt = 303;
  auto b = std::make_unique<LoraMockBackend>(mc);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler s(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "lora-test-model";
  vx::serve::Api api(s, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());

  // 1) GET /v1/lora + POST /v1/lora hot-scale + hot-disable + validation errors
  auto r_l1 = cli.Get("/v1/lora");
  check(r_l1 && r_l1->status == 200 && json::parse(r_l1->body)["adapters"][0]["name"] == "coder_v1",
        "Wave2 GET /v1/lora lists loaded adapters");

  auto r_l2 = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_l2 && r_l2->status == 200 && std::fabs(b->adapter_scale - 0.25f) < 1e-5f,
        "Wave2 POST /v1/lora scales adapter by name");

  auto r_l3 = cli.Post("/v1/lora", R"({"index":0,"scale":0.0})", "application/json");
  check(r_l3 && r_l3->status == 200 && std::fabs(b->adapter_scale) < 1e-6f,
        "Wave2 POST /v1/lora hot-disables adapter by index");

  auto r_bad = cli.Post("/v1/lora", R"({"name":"missing_lora","scale":1.0})", "application/json");
  check(r_bad && r_bad->status == 404, "Wave2 POST /v1/lora rejects unknown adapter with 404");

  auto r_oob = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":99.0})", "application/json");
  check(r_oob && r_oob->status == 400, "Wave2 POST /v1/lora rejects out-of-range scale with 400");

  // 2) Per-request vx_ko_en_penalty across OpenAI, Ollama, and Anthropic APIs
  auto r_oai = cli.Post("/v1/chat/completions",
                        R"({"model":"lora-test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0,"vx_ko_en_penalty":2.5})",
                        "application/json");
  check(r_oai && r_oai->status == 200 && std::fabs(b->last_ko_en_override - 2.5f) < 1e-4f,
        "Wave2 OpenAI /v1/chat/completions forwards vx_ko_en_penalty=2.5");

  auto r_oll = cli.Post("/api/chat",
                        R"({"model":"lora-test-model","messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_predict":3,"temperature":0,"vx_ko_en_penalty":0.0}})",
                        "application/json");
  check(r_oll && r_oll->status == 200 && std::fabs(b->last_ko_en_override) < 1e-5f,
        "Wave2 Ollama /api/chat forwards vx_ko_en_penalty=0.0");

  auto r_ant = cli.Post("/v1/messages",
                        R"({"model":"lora-test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0,"vx_ko_en_penalty":1.75})",
                        "application/json");
  check(r_ant && r_ant->status == 200 && std::fabs(b->last_ko_en_override - 1.75f) < 1e-4f,
        "Wave2 Anthropic /v1/messages forwards vx_ko_en_penalty=1.75");

  auto r_oai_bad = cli.Post("/v1/chat/completions",
                            R"({"model":"lora-test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":3,"vx_ko_en_penalty":99.0})",
                            "application/json");
  check(r_oai_bad && r_oai_bad->status == 400,
        "Wave2 OpenAI rejects out-of-range vx_ko_en_penalty with 400");

  s.stop();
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

  // Ensure second timestamp is strictly newer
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

  // Submit a reuse=false request WITH explicit shared_prefix > 0 (e.g. system prompt)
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

  // Also test LCP isolation: a reuse=true request sharing a prefix with an active reuse=false request
  // must NOT pick up the reuse=false request's prefix as shared_prefix via LCP scan.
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
    // If LCP had matched rA, rB would have snapshotted the 64-token prefix AND the 96-token full prompt (2+ snapshots).
    // With rA skipped, only rB's own prompt (1 page-boundary or 1 full prompt) is cached, never a shared LCP from rA.
    // Specifically, a third request matching p_no_reuse[0..64) + different suffix should NOT get a 64-token shared hit from rA.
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

  // Wrapper backend with configurable reported per-L2-prefix host byte footprint so we can test 1 MiB cap deterministically.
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

  // Populate 3 L3 disk entries on cold run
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

  // Case A: Oversized checkpoint (2 MiB > 1 MiB cap) -> temp pid restored & immediately dropped, 0 L2 retained
  {
    SizedHiCacheBackend b(mc, 2ULL * 1024ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;  // 1 MiB cap < 2 MiB checkpoint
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

  // Case B: 3 checkpoints of 600 KiB each under 1 MiB cap -> L3->L2 promotion trims LRU so total L2 RAM <= 1 MiB
  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;  // 1 MiB cap: fits at most 1 x 600 KiB checkpoint in L2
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

  // Launch an active generation request that keeps decoding until allow_finish is set
  std::thread req_th([&] {
    httplib::Client c_req("127.0.0.1", svr.port());
    auto r = c_req.Post("/v1/chat/completions",
                        R"({"model":"lora-busy-model","messages":[{"role":"user","content":"hello"}],"max_tokens":200,"temperature":0})",
                        "application/json");
    check(r && r->status == 200, "P1-08: active request completes cleanly after release");
  });

  // Wait until the request is actively decoding in the scheduler
  {
    std::unique_lock lk(b->gate_mu);
    check(b->gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return b->in_decode; }),
          "P1-08: request entered active decode");
  }

  // While active, POST /v1/lora MUST return 409 Conflict and keep scale == 1.0f
  httplib::Client cli("127.0.0.1", svr.port());
  auto r_busy = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_busy && r_busy->status == 409, "P1-08: POST /v1/lora returns 409 Conflict while request is active");

  b->allow_finish.store(true, std::memory_order_release);
  req_th.join();

  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 1.0f) < 1e-6f, "P1-08: LoRA scale remained unchanged after 409 Conflict");
  }

  // Now that the server is idle, POST /v1/lora succeeds with 200 OK and updates scale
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

  // 1) Non-streaming cold reference (warms the exact radix cache entry too)
  json req_ns = base_req;
  req_ns["stream"] = false;
  auto ns_res = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
  check(ns_res.reply.status == 200, "P1-15: non-streaming request succeeds");
  const json ns_j = json::parse(ns_res.reply.body);
  const int64_t expected_in = ns_j["usage"]["input_tokens"].get<int64_t>();
  check(expected_in > 0, "P1-15: non-streaming input_tokens > 0");

  // 2) Streaming cold request with distinct prompt -> exact non-zero input_tokens, 0 cache_read_input_tokens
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

  // 3) Streaming warm cache hit (same prompt as step 1) -> exact input_tokens AND exact non-zero cache_read_input_tokens!
  {
    json req_warm = base_req;
    req_warm["stream"] = true;
    json ms, md;
    bool saw_err = false;
    run_stream(req_warm, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: warm stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm stream message_start input_tokens matches non-streaming");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm stream message_start reports exact cache_read_input_tokens on cache hit");
    check(md["usage"]["input_tokens"].get<int64_t>() == expected_in &&
              md["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: warm stream message_delta reports exact input_tokens, cache_read_input_tokens, output_tokens");
  }

  // 4) Streaming admission error (prompt > max_context) -> emits error without spurious message_start
  {
    json req_huge = base_req;
    req_huge["stream"] = true;
    req_huge["messages"] = json::array({json{{"role", "user"}, {"content", std::string(1024, 'a')}}});
    json ms, md;
    bool saw_err = false;
    run_stream(req_huge, ms, md, saw_err);
    check(saw_err && ms.is_null(), "P1-15: admission error emits error event without spurious message_start");
  }

  sched.stop();
}

void test_pr48_r2_l1_to_l2_eviction_respects_ram_cap() {
  // PR #48 R2 #4 & R3 P1-03: VRAM-pressure L1->L2 demotion in evict_radix_leaves() must enforce --prefix-cache-ram
  // cap continuously (never transiently spiking over cap mid-loop, even when kv_bytes_per_token == 0 in pipeline mode).
  struct SizedPrefixBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    vx::serve::BackendInfo bi;
    uint64_t demoted_bytes_each = 2ULL << 20;  // 2 MiB per demoted checkpoint (> 1 MiB cap)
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

  // Case A: single checkpoint (2 MiB) exceeds 1 MiB RAM cap -> must NOT remain in L2 after VRAM-pressure eviction!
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

  // Case B: two 600 KiB checkpoints sequentially demoted under VRAM pressure with 1 MiB cap -> at most 1 kept in L2!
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

  // Case C (R3 P1-03): 3 distinct L1 checkpoints (2 pages each out of 8, 600 KiB each, kv_bytes_per_token=0 pipeline mode)
  // evicted inside ONE evict_radix_leaves() call by a 112-token (7-page) vx_reuse=false request -> peak RAM MUST NEVER exceed 1 MiB!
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
    sc.hicache_ram_mb = 1;  // 1 MiB strict peak cap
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

    // Populate 3 distinct L1 checkpoints (32 tokens = 2 pages each -> 6/8 pages in L1 VRAM)
    for (int k = 0; k < 3; ++k) {
      std::vector<int32_t> p(32);
      for (int i = 0; i < 32; ++i) p[static_cast<size_t>(i)] = 20 + k * 100 + i;
      auto sk = run_raw(p, /*reuse=*/true);
      check(sk->done && sk->fin != vx::serve::Finish::Error, "R3 P1-03: seed L1 checkpoint succeeds");
    }
    // Wait until scheduler publishes stats for all 3 seeded checkpoints (avoids racing on_done() vs stat_mu_ update).
    const auto stats_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_pre = sched.stats();
    while (st_pre.radix_nodes < 3 && std::chrono::steady_clock::now() < stats_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_pre = sched.stats();
    }
    check(st_pre.radix_nodes == 3 && st_pre.radix_l2_nodes == 0,
          "R3 P1-03: all 3 distinct 2-page checkpoints reside in L1 before single-call burst eviction");

    // Single 112-token (7-page) vx_reuse=false request forces evict_radix_leaves() to evict all 3 L1 leaves in one loop!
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
  // PR #48 R2 #9: multi-adapter partial 404 and multi-replica mid-batch failure must leave zero partial mutations.
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  // Repro A: multi-adapter update with valid index 0 followed by missing adapter -> 404, index 0 unchanged!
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

  // Repro B: 2-replica failure on replica 1 mid-update rolls back replica 0 completely so both replicas stay equal!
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
  // PR #48 R2 #10 & #1: verify vx_ko_en_penalty force flag propagation (string + bool + Anthropic) and @embedded helper.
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

  // 1) String "force:3.0"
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
  // 2) Numeric + boolean vx_ko_en_penalty_force=true (remote vx chat wire format)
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
  // 3) Numeric without force -> force stays false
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
  // 4) Anthropic /v1/messages passthrough of vx_ko_en_penalty_force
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
  // PR #48 R3 P1-01 & P2-1: Sleeping 2-replica server receiving a chat request while LoRA batch pauses admission
  // must keep the request queued (NOT 503), hide intermediate primary LoRA state until all replicas commit, and then wake & return 200 OK.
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

  // 1) Put both replicas to sleep and wait until both backends confirm sleeping().
  sched.request_sleep();
  const auto sleep_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R3 P1-01: both replicas entered sleeping state");

  // 2) Start LoRA batch update on a background thread; wait until replica 1 blocks inside hook (replica 0 already applied & admission paused).
  vx::serve::LoraScaleStatus lora_st = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th([&] {
    lora_st = sched.set_lora_scales_batch({{"shared_lora", 0.4f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R3 P1-01: replica 1 entered LoRA scale hook while admission paused");
  }

  // P2-1 check: while replica 1 has not committed yet, primary public LoRA state MUST still show 1.0 (not intermediate 0.4).
  const auto mid_ads = sched.lora_adapters_state();
  check(mid_ads.size() == 1 && std::fabs(mid_ads[0].scale - 1.0f) < 1e-6f,
        "R3 P2-1: primary /v1/lora state stays at 1.0 until every replica commits");

  // 3) Submit a chat request while replica 0 is sleeping + admission paused; let loop tick multiple times before releasing replica 1.
  int chat_status = 0;
  std::thread chat_th([&] {
    json req = {{"model", "r3-sleep-lora"},
                {"messages", json::array({{{"role", "user"}, {"content", "wake up cleanly"}}})},
                {"max_tokens", 2},
                {"temperature", 0}};
    chat_status = api.chat(req.dump()).reply.status;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  // 4) Release replica 1 -> LoRA batch commits AND queued request wakes from sleep and finishes with 200 OK (never 503).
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

  // 5) R4 P1-01: Put both replicas back to sleep, start a second LoRA batch that blocks on replica 1,
  //    and issue an EXPLICIT sched.request_wake() with ZERO inference requests queued -> explicit wake MUST NOT be lost!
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
  // Fire explicit wake while LoRA admission pause is active (no queued inference requests).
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
  // PR #48 R3 P1-04: If set_lora_scale mutates internal state BEFORE throwing a non-DeviceFaultError exception
  // (std::runtime_error), the failing item itself MUST be rolled back; if rollback also fails or cannot be verified,
  // the replica MUST be fault-latched and isolated before admission resumes.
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
        // Mutated inner state FIRST, then throw plain std::runtime_error (NOT DeviceFaultError)!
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

  // Subcase A: 2 replicas; replica 1 mutates scale 1.0 -> 0.0 and throws std::runtime_error; rollback succeeds cleanly on BOTH replicas.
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

  // Subcase B: single replica; post-mutation runtime_error AND rollback runtime_error -> MUST latch backend_faulted()!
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

  // Subcase C: 2 replicas; replica 1 post-mutation throw + rollback throw -> replica 0 restored to 1.0, replica 1 isolated from serving!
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

    // Submit 6 requests (vx_reuse=false): every request MUST route exclusively to healthy replica 0 (replica 1 isolated -> 0 prefill calls).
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

  // Subcase D (R4 P1-03): 2 replicas; PRIMARY (replica 0) mutates 1.0 -> 0.0, throws runtime_error, AND rollback fails ->
  // primary is fault-isolated, healthy replica 1 keeps serving at 1.0, AND published sched.lora_adapters_state()/lora_json()
  // MUST retain last cleanly committed 1.0 (NEVER polluted with failed 0.0 for /v1/lora or hot-swap rollback)!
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

  // Subcase E (R5 P1-2): 2 replicas; primary succeeds apply 1.0 -> 0.0, replica 1 fails apply & rolls back to 1.0,
  // THEN primary's COMPENSATING rollback (0.0 -> 1.0) throws -> primary is fault-isolated, healthy replica 1 keeps
  // serving at 1.0, AND published primary lora_adapters_state()/lora_json() MUST remain 1.0 (NOT uncommitted 0.0)!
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
  // PR #48 R4 P1-02A: Scheduler::prefix_compat_hash() must distinguish prefill_chunk_max (4096 vs 1024)
  // so L3 disk checkpoints written under --chunk-max 4096 are NEVER reused when restarted under --chunk-max 1024.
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

  // Phase 1: Write L3 checkpoint under prefill_chunk_max = 4096.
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

  // Phase 2: Restart under matching prefill_chunk_max = 4096 -> clean L3 hit!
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

  // Phase 3: Restart under prefill_chunk_max = 1024 -> distinct compat hash, 0 L3 hits!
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
  // PR #48 R5 P1-1: Under prompt-length-dependent prefill (S4 Far MoE -> BackendInfo::exact_prompt_reuse_only),
  // partial prefixes (intermediate chunk checkpoints, shared_prefix, shorter/longer prompts, post-decode parked slots)
  // MUST NOT be saved or reused across different prompt lengths, while exact full-prompt repeats STILL hit L1/L2/L3.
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

  // Prompt B (shorter, 96 tokens) shares first 64 tokens with A (regression test: A=4096 vs B=1536 sharing 1024)
  std::vector<int32_t> p_b(p_a.begin(), p_a.begin() + 64);
  for (int i = 0; i < 32; ++i) p_b.push_back(250 + i);

  // Prompt C (longer, 320 tokens) extends ALL 256 tokens of A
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
    sc.prefill_chunk_max = 64;  // Forces 4 chunks of 64 tokens for p_a (256 tokens)
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    // 1) Run A (256 tokens across 4 chunks of 64, with shared_prefix=64): must save ONLY full 256-token prompt.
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

    // 2) Shorter prompt B sharing [0..64) with A MUST NOT reuse A's partial prefix!
    auto r_b = submit_one(sched, p_b);
    check(r_b->done && r_b->u.reused == 0,
          "R5 P1-1: shorter prompt B sharing prefix with A gets ZERO partial reuse");

    // 3) Longer prompt C extending all 256 tokens of A MUST NOT reuse A's 256-token state!
    auto r_c = submit_one(sched, p_c);
    check(r_c->done && r_c->u.reused == 0,
          "R5 P1-1: longer prompt C extending A gets ZERO prefix reuse");

    // 4) Exact full-prompt repeat A' (same 256 tokens) MUST still reuse 100%!
    auto r_a2 = submit_one(sched, p_a);
    check(r_a2->done && r_a2->u.reused == 256 && r_a2->out_toks == gen_a,
          "R5 P1-1: exact full-prompt repeat A' hits cache (reused == 256)");

    // 5) Continuation prompt D = A + generated_tokens (length 256 + gen) MUST NOT hit parked post-decode slot!
    std::vector<int32_t> p_d = p_a;
    p_d.insert(p_d.end(), gen_a.begin(), gen_a.end());
    auto r_d = submit_one(sched, p_d);
    check(r_d->done && r_d->u.reused == 0,
          "R5 P1-1: post-decode continuation prompt D gets ZERO reuse (no parked post-decode state)");

    sched.stop();
  }

  // 6) Cold restart from L3 disk: exact prompt A hits L3; novel shorter prompt sharing [0..64) with A gets 0 reuse!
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
  // Whole normal tokens (matched directly via ignore_merges with empty merges list)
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
          "tekken-num3: German ß (kExtraLower) stays in word");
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

    // tekken (num3 == false) splits digits individually
    vx::serve::Tokenizer tok1(make_mistral_test_vocab("tekken", "", true));
    check(tok1.pre_split("1234567") == vs{"1", "2", "3", "4", "5", "6", "7"},
          "tekken: single-digit splitting when num3=false");

    // ignore_merges matches whole normal tokens directly without BPE merge table
    const auto ids_hw = tok3.encode("Hello world", false);
    check(ids_hw.size() == 2 && tok3.decode(ids_hw) == "Hello world",
          "tekken-num3: ignore_merges matches whole normal tokens directly");
    const auto ids_ko = tok3.encode("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C", false);
    check(ids_ko.size() == 1 && tok3.decode(ids_ko) == "\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C",
          "tekken-num3: ignore_merges matches whole UTF-8 Hangul normal token");

    // Special tokens match as single IDs when parse_special=true
    const auto ids_sp = tok3.encode("<s>[INST]Hello[/INST][THINK][TOOL_CALLS]", true);
    check(ids_sp.size() == 6 && ids_sp[0] == tok3.find("<s>") && ids_sp[1] == tok3.find("[INST]") &&
              ids_sp[3] == tok3.find("[/INST]") && ids_sp[4] == tok3.find("[THINK]") &&
              ids_sp[5] == tok3.find("[TOOL_CALLS]"),
          "tekken-num3: Mistral v15 control tokens encode to exact special ids");
  }

  // 1b) P1-10: Tekken without tokenizer.ggml.merges runs exact rank-based BPE (lower normal token ID merges first)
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

    // Whole-piece match & partial merge: "abc" -> [id("ab"), byte('c')] when "ab" exists and "abc"/"bc" do not
    {
      vx::serve::Tokenizer tr(make_rank_vocab({}, {"whole", "ab"}));
      const int32_t id_whole = tr.find(to_gpt2_byte_alphabet("whole"));
      const int32_t id_ab = tr.find(to_gpt2_byte_alphabet("ab"));
      const int32_t id_c = tr.find(to_gpt2_byte_alphabet("c"));
      check(tr.encode("whole", false) == std::vector<int32_t>{id_whole},
            "P1-10 tekken rank-BPE: whole-piece match");
      const auto ids_abc = tr.encode("abc", false);
      check(ids_abc == std::vector<int32_t>({id_ab, id_c}) && tr.decode(ids_abc) == "abc",
            "P1-10 tekken rank-BPE: partial merge abc -> [ab, c] instead of raw bytes");
    }

    // Rank priority: ab rank < bc rank vs bc rank < ab rank
    {
      vx::serve::Tokenizer tr_ab(make_rank_vocab({}, {"ab", "bc"}));
      const auto ids_ab = tr_ab.encode("abc", false);
      check(ids_ab == std::vector<int32_t>({tr_ab.find("ab"), tr_ab.find("c")}) && tr_ab.decode(ids_ab) == "abc",
            "P1-10 tekken rank-BPE: lower rank ab merges before bc");

      vx::serve::Tokenizer tr_bc(make_rank_vocab({}, {"bc", "ab"}));
      const auto ids_bc = tr_bc.encode("abc", false);
      check(ids_bc == std::vector<int32_t>({tr_bc.find("a"), tr_bc.find("bc")}) && tr_bc.decode(ids_bc) == "abc",
            "P1-10 tekken rank-BPE: lower rank bc merges before ab");

      // Tie-breaking by leftmost position & chained merges on "abab" and "abcd"
      vx::serve::Tokenizer tr_chain(make_rank_vocab({}, {"ab", "cd", "bc"}));
      const auto ids_abab = tr_chain.encode("abab", false);
      check(ids_abab == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("ab")}),
            "P1-10 tekken rank-BPE: leftmost tie-breaking merges ab+ab");
      const auto ids_abcd = tr_chain.encode("abcd", false);
      check(ids_abcd == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("cd")}),
            "P1-10 tekken rank-BPE: rank order ab < cd < bc yields [ab, cd]");
    }

    // Multi-byte UTF-8 partial merge (Hangul 3-byte chars & Latin 2-byte UTF-8)
    {
      const std::string kSeoul = "\xEC\x84\x9C\xEC\x9A\xB8";                     // "서울" (6 bytes)
      const std::string kSi = "\xEC\x8B\x9C";                                    // "시" (3 bytes)
      const std::string kSeoulFull = "\xEC\x84\x9C\xEC\x9A\xB8\xED\x8A\xB9\xEB\xB3\x84\xEC\x8B\x9C";  // "서울특별시" (15 bytes)
      const std::string kEacute = "\xC3\xA9";                                    // "é" (2 bytes)
      // Include intermediate byte pairs required to assemble multi-byte tokens bottom-up in Tiktoken/Tekken BPE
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
            "P1-10 tekken rank-BPE: multi-byte UTF-8 Hangul partial merge");
      const auto ids_cafe = tr_utf8.encode(std::string("caf") + kEacute, false);
      check(ids_cafe == std::vector<int32_t>({tr_utf8.find(to_gpt2_byte_alphabet("caf")),
                                              tr_utf8.find(to_gpt2_byte_alphabet(kEacute))}) &&
                tr_utf8.decode(ids_cafe) == std::string("caf") + kEacute,
            "P1-10 tekken rank-BPE: multi-byte UTF-8 cafe partial merge");
    }

    // Control tokens at low IDs (like Tekken v15 [0..999]) must NOT be merged as normal BPE pieces
    {
      vx::serve::Tokenizer tr_ctrl(make_rank_vocab({{"xy", vx::serve::kTokControl}}, {"yz"}));
      const auto ids_xyz = tr_ctrl.encode("xyz", false);
      const int32_t id_ctrl_xy = tr_ctrl.find("xy");
      const int32_t id_x = tr_ctrl.find("x");
      const int32_t id_yz = tr_ctrl.find("yz");
      check(id_ctrl_xy == 0 && ids_xyz == std::vector<int32_t>({id_x, id_yz}) && tr_ctrl.decode(ids_xyz) == "xyz",
            "P1-10 tekken rank-BPE: low-ID control token is never merged during normal BPE");
    }

    // Long piece (> 64 bytes) exercises the O(n log n) heap rank-BPE path identically to scan
    {
      vx::serve::Tokenizer tr_heap(make_rank_vocab({}, {"ab", "abab"}));
      std::string long_w;
      for (int i = 0; i < 45; ++i) long_w += "ab";  // 90 bytes > kScanMax (64)
      const auto ids_long = tr_heap.encode(long_w, false);
      const int32_t id_ab = tr_heap.find("ab");
      const int32_t id_abab = tr_heap.find("abab");
      std::vector<int32_t> expected(22, id_abab);
      expected.push_back(id_ab);
      check(ids_long == expected && tr_heap.decode(ids_long) == long_w,
            "P1-10 tekken rank-BPE: heap path (>64 bytes) matches exact lowest-rank leftmost merges");
    }
  }

  // 2) Mistral v15 ChatTemplate + add_bos (no double-BOS) + [THINK] + multi-call [TOOL_CALLS] (non-stream & stream) + GBNF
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

  // Capture prompt tokens submitted to backend to verify single-BOS invariant
  struct PromptCaptureBackend final : vx::serve::Backend {
    ScriptedBackend inner;
    std::vector<int32_t> last_prompt;
    explicit PromptCaptureBackend(int32_t nv, int32_t eos_id) : inner(nv, eos_id) {}
    const vx::serve::BackendInfo& info() const override { return inner.info(); }
    int open() override { return inner.open(); }
    void close(int slot) override { inner.close(slot); }
    int position(int slot) const override { return inner.position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      if (!items.empty()) last_prompt = items[0].tokens;
      inner.prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner.decode(items); }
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

  // 2a) Non-streaming: [THINK]...[/THINK] + content + multi-call [TOOL_CALLS] with and without [CALL_ID] + single BOS check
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
    // Single BOS: template emits <s> and add_bos must NOT double-prepend <s>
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
    // Template didn't emit <s> -> maybe_prepend_bos adds BOS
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

    // Unconstrained object schema (no declared properties) still accepts rich arbitrary JSON objects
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

  // 2f) P1-12: Mistral forced tool calling enforces declared parameters JSON Schema & strict:true validation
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
          "P1-12 mistral5 strict tool_gbnf: rejects missing required field x");
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "P1-12 mistral5 strict tool_gbnf: rejects string for integer field x");
    check(grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
          "P1-12 mistral5 strict tool_gbnf: accepts valid integer x=42");

    // Full api.chat with tool_choice="required" + strict:true succeeds on valid args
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
      check(res.reply.status == 200, "P1-12 mistral5 strict required tool_choice chat returns 200");
      const json j = json::parse(res.reply.body);
      check(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "P1-12 mistral5 strict required tool_choice returns exact schema-valid arguments");
    }

    // Two functions with colliding local #/$defs/Item names must stay isolated via per-function rule prefixing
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
            "P1-12 mistral5 tool_gbnf: isolated per-function $defs/$ref schemas accept matching types");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":\"hi\"}"),
            "P1-12 mistral5 tool_gbnf: fn_int rejects string even when fn_str defines $defs/Item as string");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_str[ARGS]{\"v\":7}"),
            "P1-12 mistral5 tool_gbnf: fn_str rejects integer even when fn_int defines $defs/Item as integer");
    }

    // strict:true with unsupported JSON Schema keyword must fail cleanly with HTTP 400 at request validation time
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
            std::string("P1-12 mistral5 strict unsupported schema rejected with 400 under tool_choice=") + tc;
        check(res.reply.status == 400, msg.c_str());
      }
    }
  }

  sched.stop();
}

void test_mistral5_cpu_moe_wave2_parity() {
  using namespace vx::mistral5;
  constexpr int D_lat = 256;
  constexpr int exp_ff = 256;
  constexpr int nb_lat = D_lat / 128;
  constexpr int nb_ff = exp_ff / 128;
  constexpr float clamp_c = 16.0f;

  // Deterministic synthetic VTQ experts (T3 & T4) with finite FP16 block scales (0x3400 = 0.25).
  auto make_vtq_matrix = [](int vtype, int rows, int n_blocks, uint32_t seed) {
    const size_t bb = static_cast<size_t>(vx::quant::vtq::block_bytes(vtype));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(n_blocks) * bb, 0u);
    uint32_t st = seed;
    auto next_u32 = [&]() {
      st = st * 1664525u + 1013904223u;
      return st;
    };
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + (static_cast<size_t>(r) * n_blocks + b) * bb;
        p[0] = 0x00u;
        p[1] = 0x34u;  // FP16 0.25
        for (size_t k = 2; k < bb; ++k) p[k] = static_cast<uint8_t>((next_u32() >> 16) & 0xFFu);
      }
    }
    return buf;
  };

  constexpr int kExps = 3;
  const int vtypes[kExps] = {vx::quant::vtq::kVTQ_T3, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T3P5};
  std::vector<std::vector<uint8_t>> up_raw(kExps), dn_raw(kExps);
  for (int e = 0; e < kExps; ++e) {
    up_raw[e] = make_vtq_matrix(vtypes[e], exp_ff, nb_lat, 100u + static_cast<uint32_t>(e) * 17u);
    dn_raw[e] = make_vtq_matrix(vtypes[e], D_lat, nb_ff, 500u + static_cast<uint32_t>(e) * 31u);
  }

  // Test R=35 (exercises T=32 full-mask + T=3 tail, T=17, T=3!)
  // vs R=65 (large-batch parallel reduce with identical inputs for rows 0..34) across 1t vs 4t and i8 vs f32!
  constexpr int R_small = 35;
  constexpr int R_large = 65;
  std::vector<float> z_in_large(static_cast<size_t>(R_large) * D_lat, 0.0f);
  for (int r = 0; r < R_large; ++r) {
    for (int d = 0; d < D_lat; ++d) {
      z_in_large[static_cast<size_t>(r) * D_lat + d] = std::sin(0.031f * static_cast<float>(r * 13 + d + 1)) * 0.6f;
    }
  }

  std::vector<int32_t> rows_small;
  std::vector<float> w_small;
  std::vector<CpuMoeTask> tasks_small(kExps);
  // Expert 0: all 35 rows (hits T=32 full-mask decode-once + T=3 tail!)
  // Expert 1: 17 rows (hits T=17 multi-cell decode-once!)
  // Expert 2: 3 rows (hits T=3 standard unrolled path!)
  {
    int cur = 0;
    tasks_small[0] = {up_raw[0].data(), dn_raw[0].data(), vtypes[0], vtypes[0], cur, cur + R_small};
    for (int r = 0; r < R_small; ++r) {
      rows_small.push_back(r);
      w_small.push_back(0.25f + 0.02f * static_cast<float>(r % 5));
    }
    cur += R_small;
    tasks_small[1] = {up_raw[1].data(), dn_raw[1].data(), vtypes[1], vtypes[1], cur, cur + 17};
    for (int i = 0; i < 17; ++i) {
      rows_small.push_back((i * 2) % R_small);
      w_small.push_back(0.4f + 0.03f * static_cast<float>(i));
    }
    cur += 17;
    tasks_small[2] = {up_raw[2].data(), dn_raw[2].data(), vtypes[2], vtypes[2], cur, cur + 3};
    for (int i = 0; i < 3; ++i) {
      rows_small.push_back(i * 5);
      w_small.push_back(0.35f);
    }
  }

  M5CpuMoePool pool1(-1, 1);
  M5CpuMoePool pool4(-1, 4);

  for (bool use_i8 : {true, false}) {
    // 1) Reference: execute each row r in [0..R_small) individually with R=1 (single-cell T=1 path)
    std::vector<float> z_ref(static_cast<size_t>(R_small) * D_lat, 0.0f);
    for (int r = 0; r < R_small; ++r) {
      std::vector<int32_t> r1_rows;
      std::vector<float> r1_w;
      std::vector<CpuMoeTask> r1_tasks;
      for (int e = 0; e < kExps; ++e) {
        const int cs = static_cast<int>(r1_rows.size());
        for (int c = tasks_small[e].cell_start; c < tasks_small[e].cell_end; ++c) {
          if (rows_small[static_cast<size_t>(c)] == r) {
            r1_rows.push_back(0);
            r1_w.push_back(w_small[static_cast<size_t>(c)]);
          }
        }
        const int ce = static_cast<int>(r1_rows.size());
        r1_tasks.push_back({up_raw[e].data(), dn_raw[e].data(), vtypes[e], vtypes[e], cs, ce});
      }
      pool1.execute(r1_tasks.data(), kExps, r1_rows.data(), r1_w.data(),
                    z_in_large.data() + static_cast<size_t>(r) * D_lat,
                    1, D_lat, exp_ff, clamp_c, use_i8, true, z_ref.data() + static_cast<size_t>(r) * D_lat);
    }

    // 2) Batched R=35 (4-thread work-stealing + T=5..32 decode-once) must be bit-identical!
    std::vector<float> z_small_4t(static_cast<size_t>(R_small) * D_lat, 0.0f);
    pool4.execute(tasks_small.data(), kExps, rows_small.data(), w_small.data(),
                  z_in_large.data(), R_small, D_lat, exp_ff, clamp_c, use_i8, true, z_small_4t.data());

    // 3) Batched R=65 (identical tasks on rows 0..34) must also be bit-identical!
    std::vector<float> z_large_4t(static_cast<size_t>(R_large) * D_lat, 0.0f);
    pool4.execute(tasks_small.data(), kExps, rows_small.data(), w_small.data(),
                  z_in_large.data(), R_large, D_lat, exp_ff, clamp_c, use_i8, true, z_large_4t.data());

    size_t bit_diffs_small = 0, bit_diffs_large = 0;
    for (size_t i = 0; i < z_ref.size(); ++i) {
      uint32_t u_ref = 0, u_s = 0, u_l = 0;
      std::memcpy(&u_ref, &z_ref[i], 4);
      std::memcpy(&u_s, &z_small_4t[i], 4);
      std::memcpy(&u_l, &z_large_4t[i], 4);
      if (u_ref != u_s) ++bit_diffs_small;
      if (u_ref != u_l) ++bit_diffs_large;
    }
    check(bit_diffs_small == 0,
          use_i8 ? "M5CpuMoePool Wave2 i8 R=35+T32 multi-cell matches R=1 bit-exactly"
                 : "M5CpuMoePool Wave2 f32 R=35 matches R=1 bit-exactly");
    check(bit_diffs_large == 0,
          use_i8 ? "M5CpuMoePool Wave2 i8 R=65+T32 multi-cell matches R=1 bit-exactly"
                 : "M5CpuMoePool Wave2 f32 R=65 matches R=1 bit-exactly");

    // 4) Large-batch Phase-3 parallel reduction (>65536 elements: total_cells=280, D_lat=256 => 71680 > 65536)
    //    must match 1-thread serial reduction bit-for-bit across all 260 rows AND match R=1 reference on rows 0..34!
    constexpr int R_par = 260;
    std::vector<float> z_in_par(static_cast<size_t>(R_par) * D_lat, 0.0f);
    for (int r = 0; r < R_par; ++r) {
      for (int d = 0; d < D_lat; ++d) {
        z_in_par[static_cast<size_t>(r) * D_lat + d] =
            (r < R_large) ? z_in_large[static_cast<size_t>(r) * D_lat + d]
                          : std::sin(0.031f * static_cast<float>(r * 13 + d + 1)) * 0.6f;
      }
    }
    std::vector<int32_t> rows_par;
    std::vector<float> w_par;
    std::vector<CpuMoeTask> tasks_par(kExps);
    {
      int cur = 0;
      tasks_par[0] = {up_raw[0].data(), dn_raw[0].data(), vtypes[0], vtypes[0], cur, cur + R_par};
      for (int r = 0; r < R_par; ++r) {
        rows_par.push_back(r);
        w_par.push_back(0.25f + 0.02f * static_cast<float>(r % 5));
      }
      cur += R_par;
      tasks_par[1] = {up_raw[1].data(), dn_raw[1].data(), vtypes[1], vtypes[1], cur, cur + 17};
      for (int i = 0; i < 17; ++i) {
        rows_par.push_back((i * 2) % R_small);
        w_par.push_back(0.4f + 0.03f * static_cast<float>(i));
      }
      cur += 17;
      tasks_par[2] = {up_raw[2].data(), dn_raw[2].data(), vtypes[2], vtypes[2], cur, cur + 3};
      for (int i = 0; i < 3; ++i) {
        rows_par.push_back(i * 5);
        w_par.push_back(0.35f);
      }
    }
    std::vector<float> z_par_1t(static_cast<size_t>(R_par) * D_lat, 0.0f);
    std::vector<float> z_par_4t(static_cast<size_t>(R_par) * D_lat, 0.0f);
    pool1.execute(tasks_par.data(), kExps, rows_par.data(), w_par.data(),
                  z_in_par.data(), R_par, D_lat, exp_ff, clamp_c, use_i8, true, z_par_1t.data());
    pool4.execute(tasks_par.data(), kExps, rows_par.data(), w_par.data(),
                  z_in_par.data(), R_par, D_lat, exp_ff, clamp_c, use_i8, true, z_par_4t.data());
    size_t bit_diffs_par_all = 0, bit_diffs_par_ref = 0;
    for (size_t i = 0; i < z_par_4t.size(); ++i) {
      uint32_t u1 = 0, u4 = 0;
      std::memcpy(&u1, &z_par_1t[i], 4);
      std::memcpy(&u4, &z_par_4t[i], 4);
      if (u1 != u4) ++bit_diffs_par_all;
      if (i < z_ref.size()) {
        uint32_t ur = 0;
        std::memcpy(&ur, &z_ref[i], 4);
        if (ur != u4) ++bit_diffs_par_ref;
      }
    }
    check(bit_diffs_par_all == 0 && bit_diffs_par_ref == 0,
          use_i8 ? "M5CpuMoePool i8 280-cell (>65536 elems) Phase-3 parallel reduce matches 1t & R=1 bit-exactly"
                 : "M5CpuMoePool f32 280-cell (>65536 elems) Phase-3 parallel reduce matches 1t & R=1 bit-exactly");
  }
}

void test_mistral5_fused_batch_plan_and_adaptive_relax() {
  using namespace vx::mistral5;

  // 1) Multi-slot (B = 1..4) M5FusedVerifyPlan eligibility & layout checks
  {
    const std::vector<int> pos_dense = {32, 64, 128, 256, 512};
    const std::vector<uint8_t> act_all = {1, 1, 1, 1, 1};
    for (int B = 1; B <= 4; ++B) {
      std::vector<int> sls;
      for (int b = 0; b < B; ++b) sls.push_back(b);
      const auto p = plan_m5_fused_verify_batch(sls, pos_dense, act_all, /*depth=*/3, /*verify_top_k=*/0,
                                                /*max_ll8_rows=*/16, /*max_verify_chain=*/4, /*max_ver_chains=*/8,
                                                /*min_cells_cap=*/640, /*k_top=*/10, /*max_gpu_topk=*/128,
                                                /*max_context=*/8192, /*idx_topk=*/2048, /*pp_hybrid=*/false);
      check(p.eligible && p.batch_size == B && p.depth == 3 && p.chain_len == 4 &&
                p.total_rows == B * 4 && p.total_drafts == B * 3 && !p.need_sparse,
            "fused verify batch plan accepts B=1..4 lossless dense waves");
    }

    // Relaxed / mixed VX_ADAPTIVE_RELAX C=4 wave (verify_top_k=20)
    const auto p_rel = plan_m5_fused_verify_batch({0, 1, 2, 3}, pos_dense, act_all, 3, 20,
                                                  16, 4, 8, 640, 10, 128, 8192, 2048, false);
    check(p_rel.eligible && p_rel.batch_size == 4 && p_rel.total_rows == 16 && !p_rel.need_sparse,
          "fused verify batch plan accepts B=4 relaxed/mixed wave with verify_top_k=20");

    // Mixed short + long slots (pos 100 and pos 3000): eligible with need_sparse=true (mqa_decode checks per-row!)
    const std::vector<int> pos_mixed = {100, 3000, 2048, 2500};
    const std::vector<uint8_t> act4 = {1, 1, 1, 1};
    const auto p_mix = plan_m5_fused_verify_batch({0, 1, 2, 3}, pos_mixed, act4, 3, 0,
                                                  16, 4, 8, 640, 10, 128, 8192, 2048, false);
    check(p_mix.eligible && p_mix.need_sparse && p_mix.total_rows == 16,
          "fused verify batch plan accepts mixed short+long slots when max_mp0 >= idx_topk");

    // Boundary straddling (max_end_pos > 2048 while max_mp0 < 2048) must fall back cleanly
    const std::vector<int> pos_straddle = {100, 2046};
    const std::vector<uint8_t> act2 = {1, 1};
    check(!plan_m5_fused_verify_batch({0, 1}, pos_straddle, act2, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects sparse boundary straddle");

    // Duplicate slot rejection
    check(!plan_m5_fused_verify_batch({0, 1, 0}, pos_dense, act_all, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects duplicate slot in wave");

    // Inactive slot, pos==0, max_context overflow, >16 rows, cells overflow, pp_hybrid B>1, bad top_k
    const std::vector<uint8_t> act_inact = {1, 0, 1, 1, 1};
    check(!plan_m5_fused_verify_batch({0, 1}, pos_dense, act_inact, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects inactive slot");
    check(!plan_m5_fused_verify_batch({0, 1}, {0, 32}, act2, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects slot at pos==0");
    check(!plan_m5_fused_verify_batch({0, 1}, {8190, 32}, act2, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects max_context overflow");
    check(!plan_m5_fused_verify_batch({0, 1, 2, 3, 4}, pos_dense, act_all, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects B*4=20 > max_ll8_rows=16");
    check(!plan_m5_fused_verify_batch({0, 1, 2, 3}, pos_dense, act_all, 3, 0,
                                      16, 4, 8, 120, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects total_rows*k_top > min_cells_cap");
    check(!plan_m5_fused_verify_batch({0, 1}, pos_dense, act_all, 3, 0,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, /*pp_hybrid=*/true).eligible,
          "fused verify batch plan rejects pp_hybrid with B>1");
    check(plan_m5_fused_verify_batch({0}, pos_dense, act_all, 3, 0,
                                     16, 4, 8, 640, 10, 128, 8192, 2048, /*pp_hybrid=*/true).eligible,
          "fused verify batch plan accepts pp_hybrid with B==1");
    check(!plan_m5_fused_verify_batch({0}, pos_dense, act_all, 3, 129,
                                      16, 4, 8, 640, 10, 128, 8192, 2048, false).eligible,
          "fused verify batch plan rejects verify_top_k > max_gpu_topk");

    // Uniform wave depth resolver
    check(resolve_m5_fused_wave_depth({3, 3, 3, 3}, 16) == 3, "resolve_m5_fused_wave_depth accepts 4x d=3 (16 rows)");
    check(resolve_m5_fused_wave_depth({3, 3, 3, 3, 3}, 16) == 0, "resolve_m5_fused_wave_depth rejects 5x d=3 (20 rows)");
    check(resolve_m5_fused_wave_depth({3, 2, 3}, 16) == 0, "resolve_m5_fused_wave_depth rejects non-uniform depths");
    check(resolve_m5_fused_wave_depth({0, 0}, 16) == 0, "resolve_m5_fused_wave_depth rejects zero depth");
  }

  // 2) AdaptiveRelaxState trajectories for Mistral 5 d = 3 Native MTP
  {
    using vx::spec::AdaptiveRelaxState;
    constexpr float kBaseR = 0.30f;

    // (a) High exact-hit structured/code trajectory -> bypass after warmup, periodic probe at window 8
    AdaptiveRelaxState st_code;
    check(st_code.effective_relax_r(kBaseR, /*enabled=*/true) == kBaseR,
          "AdaptiveRelax d=3 warmup window 0 keeps base_r");
    st_code.observe(/*drafted=*/3, /*accepted=*/3, /*relaxed=*/0, kBaseR);
    check(st_code.effective_relax_r(kBaseR, true) == kBaseR,
          "AdaptiveRelax d=3 warmup window 1 keeps base_r");
    st_code.observe(3, 3, 0, kBaseR);
    check(st_code.effective_relax_r(kBaseR, true) == 0.0f,
          "AdaptiveRelax d=3 high exact-hit (3/3) enters strict-exact bypass (0.0)");
    for (int w = 0; w < AdaptiveRelaxState::kProbePeriod; ++w) {
      const float r_w = st_code.effective_relax_r(kBaseR, true);
      check(r_w == 0.0f, "AdaptiveRelax d=3 stays in bypass before probe period");
      st_code.observe(3, 3, 0, r_w);
    }
    check(st_code.effective_relax_r(kBaseR, true) == kBaseR,
          "AdaptiveRelax d=3 re-probes at base_r after kProbePeriod bypass windows");

    // (b) Healthy prose rescue trajectory (1 exact + 1 relaxed of d=3, no downstream collapse) retains base_r
    AdaptiveRelaxState st_prose;
    for (int w = 0; w < 6; ++w) {
      const float r_w = st_prose.effective_relax_r(kBaseR, true);
      check(r_w >= kBaseR && r_w <= AdaptiveRelaxState::kMaxEffectiveR,
            "AdaptiveRelax d=3 prose stays within [base_r, kMaxEffectiveR] (never looser)");
      st_prose.observe(3, 2, 1, r_w);
    }
    check(st_prose.effective_relax_r(kBaseR, true) == kBaseR,
          "AdaptiveRelax d=3 healthy prose retains full base_r");

    // (c) Post-relax collapse trajectory (relaxed window followed by acc==0 collapse) backs off to bypass
    AdaptiveRelaxState st_drift;
    for (int w = 0; w < 10; ++w) {
      const float r_w = st_drift.effective_relax_r(kBaseR, true);
      if (w % 2 == 0) {
        st_drift.observe(3, 1, 1, r_w);  // relaxed accept
      } else {
        st_drift.observe(3, 0, 0, r_w);  // immediate collapse on next window
      }
    }
    check(st_drift.effective_relax_r(kBaseR, true) == 0.0f,
          "AdaptiveRelax d=3 repeated post-relax collapse backs off to 0.0 bypass");
    check(st_drift.effective_relax_r(kBaseR, /*enabled=*/false) == kBaseR,
          "AdaptiveRelax disabled returns base_r unchanged");
    check(st_drift.effective_relax_r(0.0f, true) == 0.0f,
          "AdaptiveRelax with base_r=0 always returns 0.0");
  }

  // 3) DFlash2 / D2TAP02 prefix snapshot & restore policy regression (tap-only vs live vs live+tap)
  {
    // Tap-dump-only session (VX_DFLASH2_TAP_DIR set, VX_DFLASH2_MODEL unset):
    // must NOT snapshot live KV, must NOT invalidate/bump fallback on pos > 0 restore,
    // must keep committing taps, must reset on pos == 0 restore, and disables scheduler snapshot reuse.
    check(!m5_d2_should_snapshot(/*d2_active=*/false, /*has_sess=*/true, /*slot_pos=*/64, /*d2_invalid=*/false),
          "tap-only session skips live DFlash2 snapshot_req");
    check(plan_m5_d2_restore_action(/*d2_active=*/false, /*has_sess=*/true, /*restore_pos=*/64, /*snap_valid=*/false) ==
              M5D2RestoreAction::None,
          "tap-only positive-pos restore returns None (no invalidation / no false fallback)");
    check(plan_m5_d2_restore_action(/*d2_active=*/false, /*has_sess=*/true, /*restore_pos=*/0, /*snap_valid=*/false) ==
              M5D2RestoreAction::ResetSlot,
          "tap-only pos==0 restore resets slot cleanly");
    check(m5_d2_should_commit(/*has_sess=*/true, /*has_tap_buf=*/true,
                              /*d2_active=*/false, /*d2_tap_dump=*/true, /*d2_invalid=*/false),
          "tap-only session continues D2TAP commits after positive-pos restore");
    check(!m5_backend_snapshots_allowed(/*has_dflash2_tap_dump=*/true),
          "backend disables prefix-cache snapshot reuse in D2TAP dump mode");
    check(m5_backend_snapshots_allowed(/*has_dflash2_tap_dump=*/false),
          "backend enables prefix-cache snapshots when D2TAP dump is off");

    // Live-only DFlash2 session (d2_active=true, d2_tap_dump=false):
    check(m5_d2_should_snapshot(true, true, 64, false),
          "live DFlash2 snapshots valid positive-pos slot");
    check(!m5_d2_should_snapshot(true, true, 64, true),
          "live DFlash2 skips snapshot when slot is already invalidated");
    check(plan_m5_d2_restore_action(true, true, 64, true) == M5D2RestoreAction::RestoreKv,
          "live DFlash2 restores KV when snapshot is valid");
    check(plan_m5_d2_restore_action(true, true, 64, false) == M5D2RestoreAction::InvalidateKv,
          "live DFlash2 invalidates KV on missing snapshot");
    check(plan_m5_d2_restore_action(true, true, 0, false) == M5D2RestoreAction::ResetSlot,
          "live DFlash2 resets slot when restoring pos==0 snapshot");
    check(!m5_d2_should_commit(true, true, true, false, /*d2_invalid=*/true),
          "live-only session skips commit after KV invalidation fallback");

    // Live + Tap simultaneous session (d2_active=true, d2_tap_dump=true):
    // even if live KV falls back (d2_invalid=true), D2TAP commit must remain active!
    check(m5_d2_should_commit(true, true, true, true, /*d2_invalid=*/true),
          "live+tap session preserves D2TAP recording even after live KV fallback");
  }

  // 4) Fast Path A (MtpChainVerify) policy gating regression (--depth-rule & confidence thresholds)
  {
    check(m5_fused_policy_eligible(true, false, false, 0.0f, false, 0.0, -1.0, -1.0, -1.0),
          "Fast Path A accepts unshaped greedy item without confidence/depth_rule gating");
    check(!m5_fused_policy_eligible(true, false, false, 0.0f, /*has_depth_rule=*/true, 0.0, -1.0, -1.0, -1.0),
          "Fast Path A rejects item with active --depth-rule");
    check(!m5_fused_policy_eligible(true, false, false, 0.5f, false, 0.0, -1.0, -1.0, -1.0),
          "Fast Path A rejects item with q_conf > 0");
    check(!m5_fused_policy_eligible(true, false, false, 0.0f, false, 0.25, -1.0, -1.0, -1.0),
          "Fast Path A rejects item with expand_min_path_q > 0");
    check(!m5_fused_policy_eligible(true, false, false, 0.0f, false, 0.0, 0.4, -1.0, -1.0),
          "Fast Path A rejects item with d2_qconf >= 0");
    check(!m5_fused_policy_eligible(true, false, false, 0.0f, false, 0.0, -1.0, 0.4, -1.0),
          "Fast Path A rejects item with d3_qconf >= 0");
    check(!m5_fused_policy_eligible(true, false, false, 0.0f, false, 0.0, -1.0, -1.0, 0.3),
          "Fast Path A rejects item with d3_path_q >= 0");
  }
}

void test_mistral5_ep_aux_nk_planner() {
  using namespace vx::mistral5;
  auto make_adj = [](int W, const std::vector<std::pair<int, int>>& edges) {
    std::vector<std::vector<uint8_t>> adj(static_cast<size_t>(W), std::vector<uint8_t>(static_cast<size_t>(W), 0u));
    for (auto [u, v] : edges) {
      adj[static_cast<size_t>(u)][static_cast<size_t>(v)] = 1u;
      adj[static_cast<size_t>(v)][static_cast<size_t>(u)] = 1u;
    }
    return adj;
  };
  auto clique_edges = [](const std::vector<int>& nodes) {
    std::vector<std::pair<int, int>> e;
    for (size_t i = 0; i < nodes.size(); ++i)
      for (size_t j = i + 1; j < nodes.size(); ++j) e.push_back({nodes[i], nodes[j]});
    return e;
  };

  // 1) 5x Hybrid (1x PCIe [0] + 4x NVLink [1,2,3,4]) -> 4+1
  {
    const auto topo = detect_m5_nvlink_pcie_hybrid(5, make_adj(5, clique_edges({1, 2, 3, 4})));
    check(topo.valid() && topo.nv_idx.size() == 4 && topo.pcie_idx.size() == 1 && topo.pcie_idx[0] == 0,
          "ep_aux detects 5x 1xPCIe+4xNVLink (4+1)");
    check(default_m5_ep_aux_exps(512, 4, 1) == 112, "default 5x 512E aux_exps == 112");
  }
  // 2) 6x Hybrid (2x PCIe [0,1] + 4x NVLink [2,3,4,5]) -> 4+2
  {
    const auto topo = detect_m5_nvlink_pcie_hybrid(6, make_adj(6, clique_edges({2, 3, 4, 5})));
    check(topo.valid() && topo.nv_idx == std::vector<int>({2, 3, 4, 5}) &&
              topo.pcie_idx == std::vector<int>({0, 1}),
          "ep_aux detects 6x 2xPCIe+4xNVLink (4+2)");
    const int def6 = default_m5_ep_aux_exps(512, 4, 2);
    check(def6 == 192, "default 6x 512E aux_exps == 192");
    const auto p6 = plan_m5_ep_aux_shards(512, 4, 120, {130, 130}, def6, false);
    check(p6.fits && p6.total_aux_exps == 192 && p6.nv_max_exps == 80 && p6.aux_max_exps == 96,
          "6x 512E balanced shard plan 4x80 + 2x96 fits");
    check(p6.nv_e0 == std::vector<int>({0, 80, 160, 240}) &&
              p6.aux_e0 == std::vector<int>({320, 416}) &&
              p6.aux_el == std::vector<int>({96, 96}),
          "6x 512E contiguous ranges [0..320) + [320..416) + [416..512)");
  }
  // 3) Reject disjoint NVLink islands (2+2 NVLink + 2 PCIe), pure 4x NVLink, pure 4x PCIe
  {
    auto e_disjoint = clique_edges({2, 3});
    auto e2 = clique_edges({4, 5});
    e_disjoint.insert(e_disjoint.end(), e2.begin(), e2.end());
    check(!detect_m5_nvlink_pcie_hybrid(6, make_adj(6, e_disjoint)).valid(),
          "ep_aux rejects disjoint 2+2 NVLink islands");
    check(!detect_m5_nvlink_pcie_hybrid(4, make_adj(4, clique_edges({0, 1, 2, 3}))).valid(),
          "ep_aux rejects pure 4x NVLink (0 PCIe aux)");
    check(!detect_m5_nvlink_pcie_hybrid(4, make_adj(4, {})).valid(),
          "ep_aux rejects pure 4x PCIe (0 NVLink clique)");
  }
  // 4) Tight NVLink VRAM auto-rebalancing + heterogeneous aux VRAM waterfill (e.g. 16GB + 32GB PCIe aux)
  {
    const auto p_rebal = plan_m5_ep_aux_shards(512, 4, 70, {110, 180}, 192, false);
    check(p_rebal.fits && p_rebal.total_aux_exps == 232 && p_rebal.nv_max_exps == 70,
          "ep_aux shifts experts onto heterogeneous 2x aux when NVLink is tight");
    check(p_rebal.aux_el == std::vector<int>({110, 122}) &&
              p_rebal.aux_e0[0] == 280 && p_rebal.aux_e0[1] == 390 &&
              p_rebal.aux_e0[1] + p_rebal.aux_el[1] == 512,
          "heterogeneous aux waterfill respects per-card cap [110, 122] contiguously");
  }
  // 5) Tight Aux VRAM auto-rebalancing back to NVLink (e.g. 4x32GB NVLink + 2x16GB PCIe)
  {
    const auto p_back = plan_m5_ep_aux_shards(512, 4, 150, {60, 60}, 192, false);
    check(p_back.fits && p_back.total_aux_exps == 120 && p_back.nv_max_exps == 98 &&
              p_back.aux_el == std::vector<int>({60, 60}),
          "ep_aux shifts experts back to NVLink when aux VRAM is tighter");
  }
  // 6) Overflow & explicit-override failure detection (triggers EpAuxFallbackSignal in auto mode)
  {
    const auto p_over = plan_m5_ep_aux_shards(512, 4, 60, {100, 100}, 192, false);
    check(!p_over.fits, "ep_aux detects total VRAM overflow (4x60 + 2x100 = 440 < 512)");
    const auto p_expl_fail = plan_m5_ep_aux_shards(512, 4, 75, {150, 150}, 192, true);
    check(!p_expl_fail.fits && p_expl_fail.total_aux_exps == 192,
          "explicit VX_M5_EP_AUX_EXPS is not silently overridden when NVLink cannot fit");
  }
}

void test_deepseek_v3_tokenizer_and_hf_loader() {
  vx::serve::VocabData vd = make_test_vocab("");
  vd.pre = "deepseek-v3";
  vx::serve::Tokenizer tok(std::move(vd));

  // Verified 1:1 against HuggingFace tokenizers on DeepSeek-V4.1-Flash-1214/tokenizer.json
  {
    const auto p = tok.pre_split("Hello, world! 1234567 89");
    const std::vector<std::string> exp = {"Hello", ",", " world", "!", " ", "123", "456", "7", " ", "89"};
    check(p == exp, "deepseek-v3 3-digit number split parity");
  }
  {
    const auto p = tok.pre_split(" \xE6\xBC\xA2\xE5\xAD\x97\xE3\x81\xA8\xE3\x81\xB2\xE3\x82\x89\xE3\x81\x8C\xE3\x81\xAA\xE3\x81\xA8\xE3\x82\xAB\xE3\x82\xBF\xE3\x82\xAB\xE3\x83\x8A\xE3\x81\xA8\xED\x95\x9C\xEA\xB8\x80 mixed!");
    const std::vector<std::string> exp = {
        " ",
        "\xE6\xBC\xA2\xE5\xAD\x97\xE3\x81\xA8\xE3\x81\xB2\xE3\x82\x89\xE3\x81\x8C\xE3\x81\xAA\xE3\x81\xA8\xE3\x82\xAB\xE3\x82\xBF\xE3\x82\xAB\xE3\x83\x8A\xE3\x81\xA8",
        "\xED\x95\x9C\xEA\xB8\x80",
        " mixed",
        "!"};
    check(p == exp, "deepseek-v3 CJK/Kana Stage-2 isolated split vs Hangul Stage-3 parity");
  }
  {
    const auto p = tok.pre_split("123abc 1abc !abc @Def #123 $var _name");
    const std::vector<std::string> exp = {
        "123", "abc", " ", "1", "abc", " !", "abc", " @", "Def", " #", "123", " $", "var", " _", "name"};
    check(p == exp, "deepseek-v3 ASCII punct+alpha vs space+punct precedence parity");
  }
  {
    const auto p = tok.pre_split(std::string("\x00\x01 abc \x00 \x02", 10));
    const std::vector<std::string> exp = {
        std::string("\x00\x01", 2), " abc", " ", std::string("\x00", 1), " ", std::string("\x02", 1)};
    check(p == exp, "deepseek-v3 unmatched control gap isolation parity");
  }
  {
    const auto p = tok.pre_split("def binary_search(arr: list[int], x: int) -> int:\n    lo");
    const std::vector<std::string> exp = {
        "def", " binary", "_search", "(arr", ":", " list", "[int", "],", " x", ":", " int", ")", " ->", " int", ":\n", "   ", " lo"};
    check(p == exp, "deepseek-v3 Python code pre-split parity");
  }

  // Test direct HuggingFace tokenizer.json directory loader (without vocab.json/merges.txt)
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "vx_ds41_hf_tok_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir);
  {
    nlohmann::json vocab_obj = nlohmann::json::object();
    const auto& base_toks = tok.data().tokens;
    for (int i = 0; i < 256; ++i) vocab_obj[base_toks[static_cast<size_t>(i)]] = i;
    nlohmann::json tj = {
        {"version", "1.0"},
        {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({{{"type", "Split"}, {"pattern", {{"Regex", "\\p{N}{1,3}"}}}}})}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab_obj}, {"merges", nlohmann::json::array()}}},
        {"added_tokens", nlohmann::json::array({
            {{"id", 256}, {"content", "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}, {"special", true}},
            {{"id", 257}, {"content", "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}, {"special", true}},
            {{"id", 258}, {"content", "<think>"}, {"special", false}},
            {{"id", 259}, {"content", "</think>"}, {"special", false}},
        })}
    };
    {
      std::ofstream f(tmp_dir / "tokenizer.json", std::ios::binary);
      f << tj.dump();
    }
    {
      std::ofstream f(tmp_dir / "config.json", std::ios::binary);
      f << R"({"model_type":"deepseek_v41","text_config":{"bos_token_id":256,"eos_token_id":257}})";
    }
    {
      std::ofstream f(tmp_dir / "chat_template.jinja", std::ios::binary);
      f << "{{ '<think>' }}";
    }
    const vx::serve::VocabData loaded = vx::serve::load_vocab_dir(tmp_dir);
    check(loaded.pre == "deepseek-v3", "HF dir loader auto-detects deepseek-v3 pre-tokenizer");
    check(loaded.bos == 256 && loaded.eos == 257, "HF dir loader reads text_config bos/eos ids");
    check(loaded.chat_template == "{{ '<think>' }}", "HF dir loader loads chat_template.jinja");
    vx::serve::Tokenizer hf_tok(loaded);
    const auto ids_no_sp = hf_tok.encode("<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C><think>123", false);
    const auto ids_sp = hf_tok.encode("<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C><think>123", true);
    check(ids_sp.size() == 5 && ids_sp[0] == 256 && ids_sp[1] == 258, "CONTROL + USER_DEFINED match when parse_special=true");
    check(ids_no_sp.size() > 5 && std::find(ids_no_sp.begin(), ids_no_sp.end(), 258) != ids_no_sp.end() &&
              std::find(ids_no_sp.begin(), ids_no_sp.end(), 256) == ids_no_sp.end(),
          "USER_DEFINED matches when parse_special=false while CONTROL does not");
    check(vx::ds41::is_deepseek_v41_model_path(tmp_dir), "is_deepseek_v41_model_path detects deepseek_v41 directory");
  }
  fs::remove_all(tmp_dir, ec);

  // Verify DeepSeek-V4.1 format descriptors & Raw HF Safetensors zero-copy TOC loader
  check(vx::ds41::is_vtq_dtype(vx::ds41::DType::VTQ_T3) && !vx::ds41::is_vtq_dtype(vx::ds41::DType::MXFP4_BLK32),
        "is_vtq_dtype recognizes VTQ_T2..T5");
  check(vx::ds41::vtq_block_bytes_for(vx::ds41::DType::VTQ_T3) == 50 &&
            vx::ds41::vtq_block_bytes_for(vx::ds41::DType::VTQ_T5) == 82,
        "vtq_block_bytes_for matches 8x128 Quadpair block sizes");
  check(std::string(vx::ds41::VxdsShard::dtype_name(vx::ds41::DType::VTQ_T3)) == "VTQ_T3", "VxdsShard::dtype_name VTQ_T3");
  check(std::string(vx::ds41::VxdsShard::source_format_name(vx::ds41::SourceFormat::VtqGguf)) == "VTQ_GGUF" &&
            std::string(vx::ds41::VxdsShard::source_format_name(vx::ds41::SourceFormat::RawSafetensors)) == "RAW_SAFETENSORS",
        "VxdsShard::source_format_name labels");

  // Verify Jinja `dict(mapping, **kwargs)`, `dict(d, **{k: v})`, and `str.split(sep, maxsplit)` used by DeepSeek-V4.1's chat_template.jinja
  {
    static constexpr const char* kDs41MiniTmpl =
        "{%- set mns = namespace(list=[]) -%}"
        "{%- for msg in messages -%}"
        "{%- set mns.list = mns.list + [dict(msg, content_blocks=[{'type': 'text', 'text': msg.content}])] -%}"
        "{%- endfor -%}"
        "{%- set schema = namespace(d={}) -%}"
        "{%- if tools -%}"
        "{%- set fn = tools[0].function -%}"
        "{%- for k, v in fn.items() if k != 'namespace' -%}{%- set schema.d = dict(schema.d, **{k: v}) -%}{%- endfor -%}"
        "{%- set parts = fn.name.split('::', 1) -%}"
        "{%- set schema.d = dict(schema.d, ns=parts[0], tail=parts[1]) -%}"
        "{%- endif -%}"
        "{{ mns.list[0].role }}:{{ mns.list[0].content_blocks[0].text }}|{{ schema.d.ns }}/{{ schema.d.tail }}";
    vx::serve::ChatTemplate ds_tmpl(kDs41MiniTmpl, "", "");
    const json msgs = json::array({json{{"role", "user"}, {"content", "hello ds41"}}});
    const json tools = json::array(
        {json{{"type", "function"}, {"function", {{"name", "pkg::sub::fn"}, {"description", "d"}, {"namespace", "drop"}}}}});
    const std::string rendered = ds_tmpl.render(msgs, tools, true, json::object());
    check(rendered == "user:hello ds41|pkg/sub::fn",
          "Jinja dict(mapping, **kwargs), dict(d, **{k:v}), and split('::', 1) render DeepSeek-V4.1 constructs");
  }

  // Verify DeepSeek-V4.1 DSML tool-call parsing (string="true"/"false", attribute word boundary, and forced tool_choice GBNF)
  {
    static constexpr const char* kDsmlApiTmpl =
        "{%- set DSML = '\xEF\xBD\x9C" "DSML\xEF\xBD\x9C' -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m.content }}{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>{%- endif -%}";
    vx::serve::Tokenizer api_tok(make_test_vocab(kDsmlApiTmpl));
    vx::serve::ChatTemplate api_tmpl(kDsmlApiTmpl, "", "");
    auto trie = make_trie(api_tok);
    ScriptedBackend backend(api_tok.n_vocab(), api_tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "deepseek-v4.1-flash";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, api_tok, &api_tmpl, trie, ac);

    const std::string dsml_reply =
        "plan</think><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke other_name=\"skip\" name=\"lookup\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"city\" string=\"true\">Seoul <b>KR</b></\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"days\" string=\"false\">3</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    auto dsml_ids = api_tok.encode(dsml_reply, true);
    dsml_ids.push_back(api_tok.data().eos);
    backend.set_script(dsml_ids);

    const json tools_def = json::array({json{
        {"type", "function"},
        {"function",
         {{"name", "lookup"},
          {"parameters",
           {{"type", "object"},
            {"properties", {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}},
            {"required", json::array({"city", "days"})}}}}}}});
    const std::string req_body = json{
        {"model", "deepseek-v4.1-flash"},
        {"messages", json::array({json{{"role", "user"}, {"content", "weather"}}})},
        {"tools", tools_def},
        {"tool_choice", "required"},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto res = api.chat(req_body);
    check(res.reply.status == 200, "DSML tool_choice=required request status 200");
    const json rj = json::parse(res.reply.body);
    check(rj["choices"][0]["message"]["reasoning_content"] == "plan", "DSML prefilled <think> reasoning parsed");
    check(rj["choices"][0]["finish_reason"] == "tool_calls", "DSML finish_reason == tool_calls");
    const auto& tcs = rj["choices"][0]["message"]["tool_calls"];
    check(tcs.is_array() && tcs.size() == 1 && tcs[0]["function"]["name"] == "lookup",
          "DSML invoke name parsed with attribute boundary guard");
    const json parsed_args = json::parse(tcs[0]["function"]["arguments"].get<std::string>());
    check(parsed_args["city"] == "Seoul <b>KR</b>" && parsed_args["days"] == 3,
          "DSML string and non-string parameter values decoded accurately");
  }
}

void test_ds41_r1_fixes_template_cli_and_replicas() {
  namespace fs = std::filesystem;

  // 1) End-to-end DeepSeek-V4.1 fallback chat template (tools + multi-turn tool_calls + role=tool + DSML GBNF)
  {
    // Mirrors default_deepseek_v41_chat_template() in src/serve/cli.cpp
    static constexpr const char* kDs41FallbackTmpl =
        "{{- bos_token -}}"
        "{%- set ns = namespace(sys='', past_sys=false, in_tool_results=false) -%}"
        "{%- for message in messages -%}"
        "{%- if not ns.past_sys and (message['role'] == 'system' or message['role'] == 'developer') -%}"
        "{%- if ns.sys and message['content'] -%}{%- set ns.sys = ns.sys + '\\n\\n' + message['content'] -%}"
        "{%- elif message['content'] -%}{%- set ns.sys = message['content'] -%}{%- endif -%}"
        "{%- else -%}{%- set ns.past_sys = true -%}{%- endif -%}"
        "{%- endfor -%}"
        "{{- ns.sys -}}"
        "{%- if tools is defined and tools -%}"
        "{%- if ns.sys -%}{{ '\\n\\n' }}{%- endif -%}"
        "## Tools\nYou have access to the following tools:{{ '\\n' }}"
        "{%- for tool in tools -%}"
        "{%- set fn = tool['function'] if tool['function'] is defined and tool['function'] else tool -%}"
        "{{ fn | tojson }}{{ '\\n' }}"
        "{%- endfor -%}"
        "To call a tool, respond with:\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"TOOL_NAME\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"PARAM_NAME\" string=\"true\">VALUE</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"
        "{%- endif -%}"
        "{%- set ns.past_sys = false -%}"
        "{%- for message in messages -%}"
        "{%- if ns.past_sys or (message['role'] != 'system' and message['role'] != 'developer') -%}"
        "{%- set ns.past_sys = true -%}"
        "{%- if message['role'] == 'tool' -%}"
        "{%- if not ns.in_tool_results -%}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_results>{%- set ns.in_tool_results = true -%}{%- endif -%}"
        "{{ '\\n' }}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result"
        "{%- if message['name'] is defined and message['name'] -%}{{ ' ' }}name=\"{{ message['name'] }}\"{%- endif -%}"
        "{%- if message['tool_call_id'] is defined and message['tool_call_id'] -%}{{ ' ' }}id=\"{{ message['tool_call_id'] }}\"{%- endif -%}"
        ">{{ message['content'] }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result>"
        "{%- else -%}"
        "{%- if ns.in_tool_results -%}{{ '\\n' }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_results>{%- set ns.in_tool_results = false -%}{%- endif -%}"
        "{%- if message['role'] == 'system' or message['role'] == 'developer' -%}{{ '\\n\\n' }}{{ message['content'] }}"
        "{%- elif message['role'] == 'user' -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ message['content'] }}"
        "{%- elif message['role'] == 'assistant' -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"
        "{%- if message['reasoning_content'] is defined and message['reasoning_content'] -%}<think>{{ message['reasoning_content'] }}</think>{%- else -%}</think>{%- endif -%}"
        "{{- message['content'] if message['content'] is defined and message['content'] else '' -}}"
        "{%- if message['tool_calls'] is defined and message['tool_calls'] -%}"
        "{%- if message['content'] is defined and message['content'] -%}{{ '\\n' }}{%- endif -%}"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"
        "{%- for tc in message['tool_calls'] -%}"
        "{%- set fn = tc['function'] if tc['function'] is defined and tc['function'] else tc -%}"
        "{{ '\\n' }}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"{{ fn['name'] }}\">"
        "{%- if fn['arguments'] is defined and fn['arguments'] is mapping -%}"
        "{%- for k, v in fn['arguments'].items() -%}"
        "{{ '\\n' }}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"{{ k }}\" string=\"{{ 'true' if v is string else 'false' }}\">"
        "{%- if v is string -%}{{ v }}{%- else -%}{{ v | tojson }}{%- endif -%}"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>"
        "{%- endfor -%}"
        "{%- elif fn['arguments'] is defined and fn['arguments'] is string and fn['arguments'] -%}"
        "{{ '\\n' }}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"_raw\" string=\"false\">{{ fn['arguments'] }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>"
        "{%- endif -%}"
        "{{ '\\n' }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>"
        "{%- endfor -%}"
        "{{ '\\n' }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"
        "{%- endif -%}"
        "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if ns.in_tool_results -%}{{ '\\n' }}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_results>{%- endif -%}"
        "{%- if add_generation_prompt -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"
        "{%- if (thinking_mode is defined and thinking_mode == 'chat') or (thinking is defined and not thinking) or (enable_thinking is defined and not enable_thinking) -%}</think>"
        "{%- else -%}<think>{%- endif -%}"
        "{%- endif -%}";

    vx::serve::VocabData vd = make_test_vocab(kDs41FallbackTmpl);
    vd.pre = "deepseek-v3";
    auto add_ds_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
      const int32_t id = static_cast<int32_t>(vd.tokens.size());
      vd.tokens.emplace_back(txt);
      vd.types.push_back(tp);
      return id;
    };
    vd.bos = add_ds_sp("<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>", vx::serve::kTokControl);
    vd.eos = add_ds_sp("<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>", vx::serve::kTokControl);
    (void)add_ds_sp("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>", vx::serve::kTokControl);
    (void)add_ds_sp("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", vx::serve::kTokControl);

    vx::serve::Tokenizer tok(std::move(vd));
    vx::serve::ChatTemplate tmpl(kDs41FallbackTmpl,
                                 "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
                                 "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "deepseek-v4.1-flash";
    ac.thinking_default = true;
    ac.reuse = false;
    ac.share_system_prompt = true;
    ac.temperature = 0.f;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json tools_def = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "lookup"},
               {"description", "Lookup weather"},
               {"parameters",
                {{"type", "object"},
                 {"properties",
                  {{"city", {{"type", "string"}}},
                   {"days", {{"type", "integer"}}},
                   {"exact", {{"type", "boolean"}}}}},
                 {"required", json::array({"city", "days"})}}}}}},
        json{{"type", "function"},
             {"function",
              {{"name", "ping"},
               {"description", "Health check"},
               {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });

    const json multi_turn_req = {
        {"model", "deepseek-v4.1-flash"},
        {"tools", tools_def},
        {"messages",
         json::array({
             json{{"role", "system"}, {"content", "Be helpful."}},
             json{{"role", "user"}, {"content", "Weather in Seoul for 3 days?"}},
             json{{"role", "assistant"},
                  {"reasoning_content", "Call lookup and ping."},
                  {"content", ""},
                  {"tool_calls",
                   json::array({
                       json{{"id", "call_1"},
                            {"type", "function"},
                            {"function", {{"name", "lookup"}, {"arguments", R"({"city":"Seoul","days":3,"exact":true})"}}}},
                       json{{"id", "call_2"},
                            {"type", "function"},
                            {"function", {{"name", "ping"}, {"arguments", "{}"}}}},
                   })}},
             json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"name", "lookup"}, {"content", R"({"temp_c":21})"}},
             json{{"role", "tool"}, {"tool_call_id", "call_2"}, {"name", "ping"}, {"content", "pong"}},
         })},
    };

    const std::string rendered = api.render_chat(multi_turn_req.dump());
    check(rendered.find("Be helpful.\n\n## Tools\n") != std::string::npos,
          "DS41 fallback template renders system prompt + tools section");
    check(rendered.find("\"name\": \"lookup\"") != std::string::npos &&
              rendered.find("\"name\": \"ping\"") != std::string::npos,
          "DS41 fallback template includes all declared tool schemas");
    check(rendered.find("<think>Call lookup and ping.</think>") != std::string::npos,
          "DS41 fallback template preserves assistant reasoning_content");
    check(rendered.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"lookup\">\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"city\" string=\"true\">Seoul</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"days\" string=\"false\">3</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"exact\" string=\"false\">true</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
                        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"ping\">\n"
                        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
                        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>") != std::string::npos,
          "DS41 fallback template renders multi-call assistant tool_calls with exact DSML syntax");
    check(rendered.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_results>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result name=\"lookup\" id=\"call_1\">{\"temp_c\":21}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result>\n"
                        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result name=\"ping\" id=\"call_2\">pong</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C result>\n"
                        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_results><\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>") != std::string::npos,
          "DS41 fallback template renders consecutive role=tool results inside DSML function_results before Assistant prompt");

    // Verify tool declarations still render when no system message is present
    const json no_sys_req = {
        {"model", "deepseek-v4.1-flash"},
        {"tools", tools_def},
        {"enable_thinking", false},
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
    };
    const std::string rendered_nosys = api.render_chat(no_sys_req.dump());
    check(rendered_nosys.find("## Tools\n") != std::string::npos &&
              rendered_nosys.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>hi<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>") != std::string::npos,
          "DS41 fallback template renders tools even without system message and honors enable_thinking=false");

    // Verify openai.cpp selects DSML forced tool-call grammar (NOT Qwen <tool_call>) for fallback template
    const std::string dsml_gbnf = api.render_tool_gbnf(tools_def.dump(), "lookup", false);
    check(dsml_gbnf.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>") != std::string::npos &&
              dsml_gbnf.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\\\"lookup\\\">") != std::string::npos &&
              dsml_gbnf.find("<tool_call>") == std::string::npos &&
              dsml_gbnf.find("<function=") == std::string::npos,
          "openai.cpp selects DSML GBNF (not Qwen XML) for DS41 fallback template");

    const std::string valid_dsml_call =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"lookup\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"city\" string=\"true\">Seoul</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"days\" string=\"false\">3</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    const std::string qwen_call =
        "<tool_call>\n<function=lookup>\n<parameter=city>\nSeoul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    check(grammar_accepts_text(tok, trie, dsml_gbnf, valid_dsml_call),
          "DS41 DSML tool_gbnf accepts valid DSML tool invocation");
    check(!grammar_accepts_text(tok, trie, dsml_gbnf, qwen_call),
          "DS41 DSML tool_gbnf rejects Qwen XML tool_call format");

    // End-to-end forced tool_choice="required" chat with multi-turn tool_calls + role=tool
    auto reply_ids = tok.encode("done</think>" + valid_dsml_call, true);
    reply_ids.push_back(tok.data().eos);
    backend.set_script(reply_ids);
    json forced_req = multi_turn_req;
    forced_req["tool_choice"] = "required";
    forced_req["temperature"] = 0;
    forced_req["stream"] = false;
    auto fres = api.chat(forced_req.dump());
    check(fres.reply.status == 200, "DS41 fallback template forced tool_choice=required returns 200");
    const json fj = json::parse(fres.reply.body);
    check(fj["choices"][0]["finish_reason"] == "tool_calls" &&
              fj["choices"][0]["message"]["tool_calls"].size() == 1 &&
              fj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup",
          "DS41 fallback template forced tool_choice parses DSML tool call cleanly");

    // Also verify openai.cpp selects unspaced <｜DSML｜function_calls> GBNF when template uses function_calls,
    // and selects DSML GBNF for minimal DeepSeek <｜Assistant｜> templates lacking <tool_call>
    static constexpr const char* kDsmlFuncCallsTmpl =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>{% for m in messages %}{{ m.content }}{% endfor %}";
    vx::serve::ChatTemplate fc_tmpl(kDsmlFuncCallsTmpl, "", "");
    vx::serve::Api fc_api(sched, tok, &fc_tmpl, trie, ac);
    const std::string fc_gbnf = fc_api.render_tool_gbnf(tools_def.dump(), "lookup", false);
    check(fc_gbnf.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>") != std::string::npos &&
              fc_gbnf.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\\\"lookup\\\">") != std::string::npos &&
              fc_gbnf.find("<tool_call>") == std::string::npos,
          "openai.cpp matches unspaced DSML function_calls dialect in tool_gbnf");

    static constexpr const char* kMinimalDsTmpl =
        "{% for m in messages %}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m.content }}{% endfor %}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>";
    vx::serve::ChatTemplate min_ds_tmpl(kMinimalDsTmpl, "", "");
    vx::serve::Api min_ds_api(sched, tok, &min_ds_tmpl, trie, ac);
    const std::string min_ds_gbnf = min_ds_api.render_tool_gbnf(tools_def.dump(), "lookup", false);
    check(min_ds_gbnf.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>") != std::string::npos &&
              min_ds_gbnf.find("<tool_call>") == std::string::npos,
          "openai.cpp detects DeepSeek Assistant template and avoids Qwen XML fallback");

    sched.stop();
  }

  // 2) Real cli.cpp DS41 path: --replicas auto, --no-drafter / --drafter none|OFF|0, fallback template render,
  //    and scheduler chunked prefill prompt_tokens propagation
  {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("vx_ds41_cli_r1_test_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    vx::serve::VocabData base_vd = make_test_vocab("");
    nlohmann::json vocab_obj = nlohmann::json::object();
    for (int i = 0; i < 256; ++i) vocab_obj[base_vd.tokens[static_cast<size_t>(i)]] = i;
    nlohmann::json tj = {
        {"version", "1.0"},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", nlohmann::json::array({{{"type", "Split"}, {"pattern", {{"Regex", "\\p{N}{1,3}"}}}}})}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab_obj}, {"merges", nlohmann::json::array()}}},
        {"added_tokens",
         nlohmann::json::array({
             {{"id", 256}, {"content", "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}, {"special", true}},
             {{"id", 257}, {"content", "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}, {"special", true}},
             {{"id", 258}, {"content", "<think>"}, {"special", false}},
             {{"id", 259}, {"content", "</think>"}, {"special", false}},
             {{"id", 260}, {"content", "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"}, {"special", true}},
             {{"id", 261}, {"content", "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"}, {"special", true}},
         })},
    };
    {
      std::ofstream f(tmp_dir / "tokenizer.json", std::ios::binary);
      f << tj.dump();
    }
    {
      std::ofstream f(tmp_dir / "config.json", std::ios::binary);
      f << R"({"model_type":"deepseek_v41","text_config":{"bos_token_id":256,"eos_token_id":257}})";
    }
    {
      std::ofstream f(tmp_dir / "model.safetensors", std::ios::binary);
      f << "{}";
    }
    const fs::path set_file = tmp_dir / "set.json";
    {
      std::ofstream f(set_file, std::ios::binary);
      f << R"([{"id":"p1","kind":"en","p":"Hello DeepSeek V4.1 chunked prefill test with enough tokens to split cleanly across chunks."}])";
    }

    struct CaptureState {
      int n_created = 0;
      std::map<std::string, std::string> last_opt;
      std::vector<int32_t> captured_prompt;
      std::vector<std::pair<size_t, size_t>> prefill_chunks;  // (chunk_len, prompt_tokens)
    };
    static CaptureState* g_cap = nullptr;
    CaptureState cap;
    g_cap = &cap;

    struct Ds41CaptureBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      std::vector<int32_t> eos_ids;
      int pos = 0;
      bool open_flag = false;
      explicit Ds41CaptureBackend(std::vector<int32_t> eos) : eos_ids(std::move(eos)) {
        bi.name = "ds41-capture-mock";
        bi.n_vocab = 262;
        bi.eos = eos_ids.empty() ? std::vector<int32_t>{257} : eos_ids;
        bi.max_slots = 1;
        bi.max_context = 4096;
        bi.max_rows = 8;
        bi.prefill_rows = 16;
        bi.mode = "default";
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override {
        if (open_flag) return -1;
        open_flag = true;
        pos = 0;
        return 0;
      }
      void close(int) override {
        open_flag = false;
        pos = 0;
      }
      int position(int) const override { return pos; }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        for (auto& it : items) {
          if (g_cap) {
            g_cap->prefill_chunks.emplace_back(it.tokens.size(), it.prompt_tokens);
            if (pos == 0) g_cap->captured_prompt.clear();
            g_cap->captured_prompt.insert(g_cap->captured_prompt.end(), it.tokens.begin(), it.tokens.end());
          }
          pos += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
            it.logits[static_cast<size_t>(bi.eos[0])] = 20.f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) {
          pos += 1;
          it.out = {bi.eos[0]};
        }
      }
      vx::serve::BackendStats stats() const override { return {}; }
    };

    vx::serve::GpuHooks hooks;
    hooks.probe_gpus = [](vx::probe::Result& r, const vx::probe::Options&) {
      r.gpus.clear();
      for (int i = 0; i < 4; ++i) {
        vx::probe::GpuInfo g;
        g.index = i;
        g.name = "Tesla V100-SXM2-32GB";
        g.cc_major = 7;
        g.cc_minor = 0;
        g.vram_total = 32ULL << 30;
        g.vram_free = 30ULL << 30;
        g.pcie_gen = 3;
        g.pcie_width = 16;
        g.pcie_gen_max = 3;
        g.pcie_width_max = 16;
        r.gpus.push_back(std::move(g));
      }
    };
    hooks.make_ds41_backend = [](const std::string&, const std::vector<int32_t>& eos,
                                 const std::map<std::string, std::string>& opt,
                                 std::string& notes,
                                 const vx::serve::VocabData*) -> std::unique_ptr<vx::serve::Backend> {
      if (g_cap) {
        ++g_cap->n_created;
        g_cap->last_opt = opt;
      }
      notes = "ds41-capture-mock";
      return std::make_unique<Ds41CaptureBackend>(eos);
    };

    auto run_ds41_bench = [&](std::vector<std::string> extra_args) -> int {
      cap.n_created = 0;
      cap.last_opt.clear();
      cap.captured_prompt.clear();
      cap.prefill_chunks.clear();
      std::vector<std::string> args = {
          "vx", "bench", vx::platform::path_to_utf8(tmp_dir),
          "--backend", "gpu", "--no-probe", "--set", vx::platform::path_to_utf8(set_file),
          "--max-tokens", "2"};
      args.insert(args.end(), extra_args.begin(), extra_args.end());
      std::vector<char*> argv;
      argv.reserve(args.size());
      for (auto& s : args) argv.push_back(s.data());
      return vx::serve::command("bench", static_cast<int>(argv.size()), argv.data(), &hooks);
    };

    // P1-5: --replicas auto & --replicas AUTO resolve cleanly to 1 DS41 pipeline without parse_strict_int throw
    check(run_ds41_bench({"--replicas", "auto", "--n", "1,2", "--chunk-max", "16"}) == 0,
          "DS41 --replicas auto succeeds without parse_strict_int failure");
    check(cap.n_created == 1, "DS41 --replicas auto resolves to 1 multi-GPU pipeline replica");
    check(!cap.captured_prompt.empty() && cap.captured_prompt.front() == 256 &&
              std::find(cap.captured_prompt.begin(), cap.captured_prompt.end(), 260) != cap.captured_prompt.end() &&
              std::find(cap.captured_prompt.begin(), cap.captured_prompt.end(), 261) != cap.captured_prompt.end() &&
              std::find(cap.captured_prompt.begin(), cap.captured_prompt.end(), 259) != cap.captured_prompt.end(),
          "DS41 cli.cpp fallback template renders BOS, User, Assistant, and </think> tokens cleanly");
    // P1-6: chunked prefill delivers full prompt_tokens on every chunk
    check(cap.prefill_chunks.size() >= 2, "chunked prefill splits prompt into multiple chunks");
    for (const auto& [ch_len, pt] : cap.prefill_chunks) {
      check(ch_len > 0 && pt == cap.captured_prompt.size() && pt > 16,
            "scheduler populates full prompt_tokens on every prefill chunk");
    }

    check(run_ds41_bench({"--replicas", "AUTO", "--n", "1"}) == 0 && cap.n_created == 1,
          "DS41 --replicas AUTO (case-insensitive) resolves cleanly to 1 replica");

    // P1-4: --no-drafter and --drafter none|OFF|0 all normalize cleanly to disable DSpark
    check(run_ds41_bench({"--n", "1", "--no-drafter"}) == 0 &&
              cap.last_opt.count("no-drafter") == 1 && cap.last_opt["no-drafter"] == "1" &&
              cap.last_opt.count("drafter") == 0,
          "DS41 --no-drafter sets no-drafter=1 and omits drafter");
    for (const char* off_val : {"none", "NONE", "off", "OFF", "0"}) {
      check(run_ds41_bench({"--n", "1", "--drafter", off_val}) == 0 &&
                cap.last_opt.count("no-drafter") == 1 && cap.last_opt["no-drafter"] == "1" &&
                cap.last_opt.count("drafter") == 0,
            "DS41 --drafter none|off|0 (case-insensitive) normalizes to no-drafter=1");
    }
    check(run_ds41_bench({"--n", "1", "--drafter", "custom_dspark.gguf", "--no-drafter"}) == 0 &&
              cap.last_opt.count("no-drafter") == 1 && cap.last_opt.count("drafter") == 0,
          "DS41 trailing --no-drafter overrides earlier --drafter");
    check(run_ds41_bench({"--n", "1", "--no-drafter", "--drafter", "custom_dspark.gguf"}) == 0 &&
              cap.last_opt.count("no-drafter") == 0 && cap.last_opt["drafter"] == "custom_dspark.gguf",
          "DS41 trailing --drafter <path> overrides earlier --no-drafter");

    g_cap = nullptr;
    fs::remove_all(tmp_dir, ec);
  }
}

void test_track_a_serve_dsml_thinking_vision_fixes() {
  // 1) ProseState: reset(), fullwidth '｜' (U+FF5C) as pipe/symbol, and early structured/tool/XML/JSON/DSML guard
  {
    const std::vector<std::string> toks = {
        "Hello",              // 0: plain prose
        " world",             // 1: plain prose
        "<",                  // 2: XML/HTML opener
        "{",                  // 3: JSON opener
        "[",                  // 4: array/Mistral opener
        "\xEF\xBD\x9C",       // 5: fullwidth '｜' U+FF5C
        "<tool_call>",        // 6: control tool marker
        "</think>",           // 7: control think marker
    };
    const std::vector<int32_t> types = {1, 1, 1, 1, 1, 1, 3, 3};
    auto tab = vx::spec::ProseTable::from_vocab(toks, &types);
    check(tab != nullptr, "ProseTable::from_vocab succeeds");
    check(tab->v[4 * 5 + 3] == 1 && tab->v[4 * 5 + 2] == 1, "fullwidth '｜' (U+FF5C) classified as pipe + sym");
    vx::spec::ProseState ps(tab);
    ps.push(0);
    ps.push(1);
    check(ps.prose(), "early plain prose tokens return prose=true");
    ps.push(2);  // '<'
    check(!ps.prose(), "early '<' immediately disables prose before min_ans");
    ps.reset();
    check(ps.n_ans == 0 && ps.brace_depth == 0 && !ps.early_struct, "ProseState::reset() clears all state");
    ps.push(0);
    check(ps.prose(), "ProseState recovers prose=true after reset()");
    ps.push(5);  // fullwidth '｜'
    check(!ps.prose(), "early fullwidth '｜' immediately disables prose");
    ps.reset();
    ps.push(3);  // '{'
    check(!ps.prose(), "early '{' immediately disables prose");
    ps.reset();
    ps.push(4);  // '['
    check(!ps.prose(), "early '[' immediately disables prose");
    ps.reset();
    ps.push(6);  // control <tool_call>
    check(!ps.prose(), "early control <tool_call> immediately disables prose");
  }

  // 2) DSML: all 4 open-tag variants, mismatched close tags, Jinja variable dialect, vxdsmltext << / </< / trailing <,
  //    nullable array types ["integer","null"], object/array JSON values, non-repeating optional params,
  //    omitted string="..." schema lookup, single quotes + whitespace around '=', and flush_dsml_tool EOF / truncation
  {
    static constexpr const char* kDsmlJinjaVarFc =
        "{%- set dsml_token = '\xEF\xBD\x9C" "DSML\xEF\xBD\x9C' -%}"
        "{%- if tools is defined and tools -%}<{{ dsml_token }}function_calls>{%- endif -%}"
        "{%- for m in messages -%}{{ m.content }}{%- endfor -%}"
        "{%- if add_generation_prompt -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>{%- endif -%}";
    static constexpr const char* kDsmlJinjaVarSpaced =
        "{%- set DSML = '\xEF\xBD\x9C" "DSML\xEF\xBD\x9C' -%}"
        "{%- if tools is defined and tools -%}{{ '<' ~ DSML ~ ' calls>' }}{%- endif -%}"
        "{%- for m in messages -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m.content }}{%- endfor -%}"
        "{%- if add_generation_prompt -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>{%- endif -%}";

    vx::serve::VocabData vd = make_test_vocab(kDsmlJinjaVarSpaced);
    auto add_sp = [&](const char* txt) {
      vd.tokens.emplace_back(txt);
      vd.types.push_back(vx::serve::kTokControl);
    };
    add_sp("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
    add_sp("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
    vx::serve::Tokenizer tok(std::move(vd));
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "test-model";
    ac.thinking_default = true;
    ac.reuse = false;

    vx::serve::ChatTemplate fc_tmpl(kDsmlJinjaVarFc, "", "");
    vx::serve::Api fc_api(sched, tok, &fc_tmpl, trie, ac);
    vx::serve::ChatTemplate sp_tmpl(kDsmlJinjaVarSpaced, "", "");
    vx::serve::Api sp_api(sched, tok, &sp_tmpl, trie, ac);

    const json rich_tools = json::array({json{
        {"type", "function"},
        {"function",
         {{"name", "run_code"},
          {"parameters",
           {{"type", "object"},
            {"properties",
             {{"code", {{"type", "string"}}},
              {"limit", {{"type", json::array({"integer", "null"})}}},
              {"meta", {{"type", "object"}}},
              {"tags", {{"type", "array"}}},
              {"opt_a", {{"type", "integer"}}},
              {"opt_b", {{"type", "boolean"}}}}},
            {"required", json::array({"code", "limit"})}}}}}}});

    // Jinja variable dialect detection
    const std::string g_fc = fc_api.render_tool_gbnf(rich_tools.dump(), "run_code", false);
    check(g_fc.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>") != std::string::npos,
          "Jinja variable <{{ dsml_token }}function_calls> detected as unspaced function_calls");
    const std::string g_sp = sp_api.render_tool_gbnf(rich_tools.dump(), "run_code", false);
    check(g_sp.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>") != std::string::npos,
          "Jinja variable '<' ~ DSML ~ ' calls>' detected as spaced calls");

    // vxdsmltext accepts <<, <<<<<<<, </<, trailing <, trailing </, plus nullable integer, JSON object/array
    const std::string tricky_dsml =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"run_code\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"code\" string=\"true\">std::cout << x; <<<<<<< </<a <</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"limit\" string=\"false\">null</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"meta\" string=\"false\">{\"k\":1}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"tags\" string=\"false\">[1,2]</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"opt_a\" string=\"false\">7</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    check(grammar_accepts_text(tok, trie, g_sp, tricky_dsml),
          "vxdsmltext accepts <<, <<<<<<<, </<, trailing <, nullable int=null, JSON object & array");

    // Non-JSON value in object parameter must be rejected
    const std::string bad_obj_dsml =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"run_code\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"code\" string=\"true\">ok</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"limit\" string=\"false\">1</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"meta\" string=\"false\">not_json</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    check(!grammar_accepts_text(tok, trie, g_sp, bad_obj_dsml),
          "DSML object parameter GBNF rejects non-JSON text");

    // Repeated optional parameter must be rejected
    const std::string dup_opt_dsml =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"run_code\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"code\" string=\"true\">ok</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"limit\" string=\"false\">1</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"opt_a\" string=\"false\">1</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"opt_a\" string=\"false\">2</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    check(!grammar_accepts_text(tok, trie, g_sp, dup_opt_dsml),
          "DSML tool_gbnf prevents repeating the same optional parameter");

    // All 4 open-tag spacing variants + mismatched close tags + single quotes + whitespace around '=' + omitted string attr
    const std::array<std::pair<std::string, std::string>, 4> open_close_pairs = {{
        {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>"},
        {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"},
        {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>"},
        {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>"},
    }};
    for (const auto& [op_tag, cl_tag] : open_close_pairs) {
      const std::string reply =
          "plan</think>" + op_tag + "\n"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name = 'run_code'>\n"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name='code'>hi</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter>\n"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name = \"limit\">42</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
          "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n" + cl_tag;
      auto ids = tok.encode(reply, true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      const std::string req = json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"tools", rich_tools},
          {"temperature", 0},
          {"stream", false},
      }.dump();
      auto r = sp_api.chat(req);
      check(r.reply.status == 200, "DSML variant status 200");
      const json rj = json::parse(r.reply.body);
      check(rj["choices"][0]["finish_reason"] == "tool_calls", "DSML variant parsed tool_calls");
      const json a = json::parse(rj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
      check(a["code"] == "hi" && a["limit"] == 42, "DSML variant decoded single-quote/ws attr and omitted string via schema");
    }

    // flush_dsml_tool EOF fallback without invoke emits content instead of dropping
    {
      const std::string no_inv = "ok</think><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>orphan text";
      auto ids = tok.encode(no_inv, true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      auto r = sp_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"tools", rich_tools},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      const json rj = json::parse(r.reply.body);
      check(rj["choices"][0]["message"]["content"].get<std::string>().find("orphan text") != std::string::npos,
            "flush_dsml_tool emits fallback content instead of dropping text when !tool_started_");
    }

    // Truncated DSML tool call (Finish::Length) does NOT fabricate closing '"}'
    {
      const std::string trunc_src =
          "ok</think><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"run_code\">"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"code\" string=\"true\">partial_value_that_gets_cut";
      auto ids = tok.encode(trunc_src, true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      auto r = sp_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"tools", rich_tools},
          {"max_tokens", static_cast<int>(ids.size()) - 4},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      const json rj = json::parse(r.reply.body);
      check(rj["choices"][0]["finish_reason"] == "length", "truncated DSML tool call has finish_reason=length");
      const std::string raw_args = rj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
      check(raw_args.empty() || raw_args.back() != '}', "truncated Finish::Length DSML tool call does not fabricate closing '}'");

      // Same truncated Finish::Length scenario over Ollama /api/chat (non-streaming AND streaming)
      // MUST NOT coerce incomplete JSON arguments into arguments:{} or emit premature tool_calls!
      backend.set_script(ids);
      auto ol_trunc = vx::serve::ollama_chat(
          sp_api,
          json{
              {"model", "test-model"},
              {"stream", false},
              {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
              {"tools", rich_tools},
              {"options", {{"num_predict", static_cast<int>(ids.size()) - 4}, {"temperature", 0}}},
          }.dump(),
          "test-model");
      check(ol_trunc.reply.status == 200, "Ollama non-stream truncated DSML call returns 200");
      const json otj = json::parse(ol_trunc.reply.body);
      check(otj["done_reason"] == "length", "Ollama non-stream truncated call has done_reason=length");
      check(!otj["message"].contains("tool_calls") || otj["message"]["tool_calls"].empty(),
            "Ollama non-stream drops incomplete truncated tool call instead of coercing to arguments:{}");

      backend.set_script(ids);
      auto ol_trunc_s = vx::serve::ollama_chat(
          sp_api,
          json{
              {"model", "test-model"},
              {"stream", true},
              {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
              {"tools", rich_tools},
              {"options", {{"num_predict", static_cast<int>(ids.size()) - 4}, {"temperature", 0}}},
          }.dump(),
          "test-model");
      check(ol_trunc_s.stream != nullptr, "Ollama stream truncated DSML call opens");
      bool saw_premature_tc = false;
      bool saw_done_length = false;
      for (;;) {
        std::string ev;
        bool to = false;
        if (ol_trunc_s.stream->pop(ev, 500, to)) {
          const std::string nd = ol_trunc_s.line(ev);
          if (!nd.empty()) {
            const json lj = json::parse(nd);
            if (lj.contains("message") && lj["message"].contains("tool_calls") && !lj["message"]["tool_calls"].empty()) {
              saw_premature_tc = true;
            }
            if (lj.value("done", false) && lj.value("done_reason", "") == "length") {
              saw_done_length = true;
            }
          }
          if (ev == "[DONE]") break;
        } else if (!to) {
          break;
        }
      }
      check(!saw_premature_tc && saw_done_length,
            "Ollama streaming never exposes empty-arg tool_calls on Finish::Length and ends with done_reason=length");

      // Actual generated Ollama /api/chat tool call preserves Router's call_* id in BOTH
      // non-streaming and streaming responses AND links cleanly with follow-up role:"tool" tool_call_id!
      const std::string complete_src =
          "ok</think><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"run_code\">"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"code\" string=\"true\">print(42)"
          "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter></\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke></\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
      auto cids = tok.encode(complete_src, true);
      cids.push_back(tok.data().eos);
      backend.set_script(cids);
      auto ol_gen = vx::serve::ollama_chat(
          sp_api,
          json{
              {"model", "test-model"},
              {"stream", false},
              {"messages", json::array({json{{"role", "user"}, {"content", "run"}}})},
              {"tools", rich_tools},
              {"options", {{"temperature", 0}}},
          }.dump(),
          "test-model");
      check(ol_gen.reply.status == 200, "Ollama non-stream generated tool call returns 200");
      const json ogj = json::parse(ol_gen.reply.body);
      check(ogj["message"].contains("tool_calls") && ogj["message"]["tool_calls"].size() == 1,
            "Ollama non-stream emits completed tool call");
      const std::string gen_id_ns = ogj["message"]["tool_calls"][0].value("id", std::string());
      check(gen_id_ns.rfind("call_", 0) == 0 &&
                ogj["message"]["tool_calls"][0]["function"]["name"] == "run_code" &&
                ogj["message"]["tool_calls"][0]["function"]["arguments"]["code"] == "print(42)",
            "Ollama non-stream preserves Router-generated call_* tool_calls[].id and parsed object arguments");

      backend.set_script(cids);
      auto ol_gen_s = vx::serve::ollama_chat(
          sp_api,
          json{
              {"model", "test-model"},
              {"stream", true},
              {"messages", json::array({json{{"role", "user"}, {"content", "run"}}})},
              {"tools", rich_tools},
              {"options", {{"temperature", 0}}},
          }.dump(),
          "test-model");
      check(ol_gen_s.stream != nullptr, "Ollama stream generated tool call opens");
      std::string gen_id_s;
      std::string gen_code_s;
      for (;;) {
        std::string ev;
        bool to = false;
        if (ol_gen_s.stream->pop(ev, 500, to)) {
          const std::string nd = ol_gen_s.line(ev);
          if (!nd.empty()) {
            const json lj = json::parse(nd);
            if (lj.contains("message") && lj["message"].contains("tool_calls") && !lj["message"]["tool_calls"].empty()) {
              gen_id_s = lj["message"]["tool_calls"][0].value("id", std::string());
              gen_code_s = lj["message"]["tool_calls"][0]["function"]["arguments"].value("code", std::string());
            }
          }
          if (ev == "[DONE]") break;
        } else if (!to) {
          break;
        }
      }
      check(gen_id_s.rfind("call_", 0) == 0 && gen_code_s == "print(42)",
            "Ollama streaming preserves Router-generated call_* tool_calls[].id and parsed object arguments");
    }

    sched.stop();
  }

  // 3) Thinking kwargs sync, reasoning_effort="none"/"off", --no-think override, disobeyed & interleaved <think>,
  //    tool_choice="none" prompt omission, empty arguments:"", EscapeState Qwen multi-turn </think> stripping,
  //    stop sequences ignored inside <think>, Anthropic stop_sequence, Ollama tc.id preservation, http swap JSON escape
  {
    static constexpr const char* kSyncTmpl =
        "{%- if tools is defined and tools -%}TOOLS_INJECTED|{%- endif -%}"
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'assistant' -%}"
        "{%- set c = m['content'] -%}"
        "{%- if '</think>' in c -%}{%- set c = c.split('</think>')[-1].lstrip('\\n') -%}{%- endif -%}"
        "<|im_start|>assistant\n{{ c }}"
        "{%- if m['tool_calls'] is defined and m['tool_calls'] -%}"
        "{%- for tc in m['tool_calls'] -%}[ID={{ tc['id'] }}|ARGS={{ tc['function']['arguments'] | tojson }}]{%- endfor -%}"
        "{%- endif -%}<|im_end|>\n"
        "{%- else -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n"
        "{%- if (thinking_mode is defined and thinking_mode == 'chat') or (thinking is defined and not thinking) or (enable_thinking is defined and not enable_thinking) -%}"
        "MODE_CHAT"
        "{%- else -%}MODE_THINK{%- endif -%}\n{%- endif -%}";
    vx::serve::Tokenizer tok(make_test_vocab(kSyncTmpl));
    vx::serve::ChatTemplate tmpl(kSyncTmpl, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);

    // Server with --no-think (thinking_default = false)
    vx::serve::ApiConfig ac_nothink;
    ac_nothink.model_id = "test-model";
    ac_nothink.thinking_default = false;
    ac_nothink.reuse = false;
    vx::serve::Api api_nt(sched, tok, &tmpl, trie, ac_nothink);

    // Client explicitly sets thinking_mode="thinking" -> --no-think MUST NOT override it!
    const std::string r_tm = api_nt.render_chat(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
        {"chat_template_kwargs", {{"thinking_mode", "thinking"}}},
    }.dump());
    check(r_tm.find("MODE_THINK") != std::string::npos,
          "--no-think does not override explicit client chat_template_kwargs.thinking_mode='thinking'");

    const std::string r_tb = api_nt.render_chat(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
        {"chat_template_kwargs", {{"thinking", true}}},
    }.dump());
    check(r_tb.find("MODE_THINK") != std::string::npos,
          "--no-think does not override explicit client chat_template_kwargs.thinking=true");

    // Server with thinking_default = true
    vx::serve::ApiConfig ac;
    ac.model_id = "test-model";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // reasoning_effort="none" and "off" turn off thinking even on templates that don't check reasoning_effort
    for (const char* eff : {"none", "off"}) {
      const std::string r_eff = api.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"reasoning_effort", eff},
      }.dump());
      check(r_eff.find("MODE_CHAT") != std::string::npos,
            "reasoning_effort='none'/'off' disables thinking on templates that only check enable_thinking/thinking_mode");
    }

    // Mistral v15 reasoning_effort template: --no-think and enable_thinking=false sync reasoning_effort="none"
    {
      static constexpr const char* kMistralReTmpl =
          "{%- set effort = reasoning_effort if (reasoning_effort is defined and reasoning_effort is not none and reasoning_effort != '') else 'high' -%}"
          "[MODEL_SETTINGS]{\"reasoning_effort\": \"{{ effort }}\"}[/MODEL_SETTINGS]"
          "{%- for m in messages -%}[INST]{{ m['content'] }}[/INST]{%- endfor -%}";
      vx::serve::Tokenizer tok_m(make_test_vocab(kMistralReTmpl));
      vx::serve::ChatTemplate tmpl_m(kMistralReTmpl, "", "</s>");
      auto trie_m = make_trie(tok_m);
      vx::serve::Api api_m_nt(sched, tok_m, &tmpl_m, trie_m, ac_nothink);
      const std::string r_m_nt = api_m_nt.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      }.dump());
      check(r_m_nt.find("\"reasoning_effort\": \"none\"") != std::string::npos,
            "--no-think syncs reasoning_effort='none' for Mistral v15 reasoning_effort templates");

      const std::string r_m_exp = api_m_nt.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"reasoning_effort", "medium"},
      }.dump());
      check(r_m_exp.find("\"reasoning_effort\": \"medium\"") != std::string::npos,
            "--no-think does not override explicit client reasoning_effort='medium'");

      vx::serve::Api api_m_def(sched, tok_m, &tmpl_m, trie_m, ac);
      const std::string r_m_def = api_m_def.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      }.dump());
      check(r_m_def.find("\"reasoning_effort\": \"high\"") != std::string::npos,
            "default thinking preserves Mistral v15 template default reasoning_effort='high'");

      const std::string r_m_et = api_m_def.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"enable_thinking", false},
      }.dump());
      check(r_m_et.find("\"reasoning_effort\": \"none\"") != std::string::npos,
            "enable_thinking=false syncs reasoning_effort='none' for Mistral v15 templates");

      // Regression (P1 #6): vx bench --no-think shared helper renders byte-for-byte identical prompt to OpenAI API --no-think
      json bench_kw = json::object();
      bench_kw["enable_thinking"] = false;
      vx::serve::sync_chat_template_thinking_kwargs(bench_kw, &tmpl_m);
      const std::string r_m_bench = tmpl_m.render(
          json::array({json{{"role", "user"}, {"content", "hi"}}}), json(nullptr), true, bench_kw);
      check(r_m_bench == r_m_nt,
            "vx bench --no-think shared thinking-kwargs helper matches OpenAI API render byte-for-byte on Mistral v15 template");

      // Also verify Qwen thinking_mode template parity between API and bench helper
      json bench_kw_q = json::object();
      bench_kw_q["enable_thinking"] = false;
      vx::serve::sync_chat_template_thinking_kwargs(bench_kw_q, &tmpl);
      const std::string r_q_bench = tmpl.render(
          json::array({json{{"role", "user"}, {"content", "hi"}}}), json(nullptr), true, bench_kw_q);
      const std::string r_q_api = api_nt.render_chat(json{
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      }.dump());
      check(r_q_bench == r_q_api,
            "vx bench --no-think shared thinking-kwargs helper matches OpenAI API render on thinking_mode template");
    }

    // Regression (P1 #5): --remote-aux rejects explicit multi-replica (--replicas 2 / --stages 0;1) before model load
    {
      auto run_bench_cli = [](std::vector<std::string> args) {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& s : args) argv.push_back(s.data());
        return vx::serve::command("bench", static_cast<int>(argv.size()), argv.data(), nullptr);
      };
      check(run_bench_cli({"vx", "bench", "--backend", "mock", "--remote-aux", "127.0.0.1:19800",
                           "--replicas", "2", "--n", "1", "--reps", "1", "--max-tokens", "2"}) != 0,
            "--remote-aux with explicit --replicas 2 is rejected before backend load");
      check(run_bench_cli({"vx", "bench", "--backend", "mock", "--remote-aux", "127.0.0.1:19800",
                           "--stages", "0;1", "--n", "1", "--reps", "1", "--max-tokens", "2"}) != 0,
            "--remote-aux with multi-replica --stages 0;1 is rejected before backend load");
      check(run_bench_cli({"vx", "bench", "--backend", "mock", "--remote-aux", "127.0.0.1:19800",
                           "--replicas", "auto", "--n", "1", "--reps", "1", "--max-tokens", "2"}) == 0,
            "--remote-aux with --replicas auto caps to single replica cleanly");
    }

    // tool_choice="none" omits tools from rendered prompt
    const json simple_tools = json::array({json{
        {"type", "function"}, {"function", {{"name", "f"}, {"parameters", {{"type", "object"}}}}}}});
    const std::string r_tc_none = api.render_chat(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
        {"tools", simple_tools},
        {"tool_choice", "none"},
    }.dump());
    check(r_tc_none.find("TOOLS_INJECTED") == std::string::npos,
          "tool_choice='none' omits tools from template render");

    // Empty arguments:"" and whitespace-only arguments:"  " accepted as {}
    const std::string r_empty_args = api.render_chat(json{
        {"messages",
         json::array({
             json{{"role", "user"}, {"content", "hi"}},
             json{{"role", "assistant"},
                  {"content", ""},
                  {"tool_calls",
                   json::array({json{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", ""}}}},
                                json{{"id", "c2"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", "  \n "}}}}})}},
             json{{"role", "user"}, {"content", "next"}},
         })},
    }.dump());
    check(r_empty_args.find("ARGS={}") != std::string::npos, "empty/blank tool_calls arguments decode to {}");

    // EscapeState allows Qwen multi-turn </think> stripping in assistant content while keeping user/assistant special tokens escaped
    const std::string r_qwen_strip = api.render_chat(json{
        {"messages",
         json::array({
             json{{"role", "user"}, {"content", "hi"}},
             json{{"role", "assistant"}, {"content", "<think>secret old thought</think>\nFinal answer"}},
             json{{"role", "user"}, {"content", "follow up"}},
         })},
    }.dump());
    check(r_qwen_strip.find("secret old thought") == std::string::npos &&
              r_qwen_strip.find("Final answer") != std::string::npos,
          "EscapeState preserves assistant </think> so Qwen Jinja strips prior turn thinking");

    // Disobeyed leading <think> when enable_thinking=false + multi-segment interleaved <think> + code fence preservation
    {
      auto ids = tok.encode("<think>seg1</think>Part1<think>seg2</think>Part2\n```xml\n<think>lit</think>\n```", true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      auto r = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r.reply.status == 200, "disobeyed + interleaved <think> status 200");
      const json rj = json::parse(r.reply.body);
      check(rj["choices"][0]["message"]["reasoning_content"] == "seg1seg2",
            "disobeyed and interleaved <think> segments captured into reasoning_content");
      check(rj["choices"][0]["message"]["content"] == "Part1Part2\n```xml\n<think>lit</think>\n```",
            "content preserves code-fenced literal <think> without leaking reasoning tags");
      check(rj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 8,
            "reasoning_tokens counts BOTH interleaved <think> segments (seg1+seg2=8) and excludes fenced literal <think>");

      // Cumulative reasoning_budget_tokens applies across interleaved seg1 -> Part1 -> seg2 -> Part2
      backend.set_script(ids);
      auto r_bud = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"reasoning_budget_tokens", 6},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_bud.reply.status == 200, "interleaved <think> with cumulative reasoning_budget_tokens status 200");
      const json rbj = json::parse(r_bud.reply.body);
      check(rbj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 6,
            "cumulative reasoning_tokens capped at reasoning_budget_tokens=6 across seg1+seg2");
      check(rbj["choices"][0]["message"]["reasoning_content"] == "seg1s",
            "second interleaved <think> segment forced closed via </think> at cumulative budget");
      check(rbj["choices"][0]["message"]["content"].get<std::string>().find("```xml\n<think>lit</think>\n```") != std::string::npos,
            "code-fenced literal <think> remains untouched in content under reasoning_budget_tokens");
    }

    // <think> inside tool-call arguments must NEVER enter thinking, increment reasoning_tokens, or get mutated by budget
    {
      const json write_file_tools = json::array({json{
          {"type", "function"},
          {"function",
           {{"name", "write_file"},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"content", {{"type", "string"}}}}},
              {"required", json::array({"content"})}}}}}}});
      const std::string qwen_tool_seq =
          "<think>a</think><tool_call><function=write_file><parameter=content><think>xyz</think></parameter></function></tool_call>";
      auto qids = tok.encode(qwen_tool_seq, true);
      qids.push_back(tok.data().eos);

      // 1a) Qwen XML tool arg <think> with budget
      backend.set_script(qids);
      auto r_tool_bud = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
          {"tools", write_file_tools},
          {"tool_choice", "auto"},
          {"reasoning_budget_tokens", 3},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_tool_bud.reply.status == 200, "Qwen XML tool arg <think> with budget status 200");
      const json tbj = json::parse(r_tool_bud.reply.body);
      check(tbj["choices"][0]["message"]["reasoning_content"] == "a",
            "Qwen XML reasoning_content keeps only first <think>a</think>");
      check(tbj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 1,
            "Qwen XML reasoning_tokens excludes <think>xyz</think> inside tool arg (budget on)");
      check(tbj["choices"][0]["message"]["tool_calls"].is_array() &&
                tbj["choices"][0]["message"]["tool_calls"].size() == 1 &&
                tbj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file",
            "Qwen XML tool call parsed cleanly");
      const json parsed_args = json::parse(
          tbj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
      check(parsed_args["content"] == "<think>xyz</think>",
            "Qwen XML tool argument <think>xyz</think> preserved verbatim without </think> injection");

      // 1b) Budget disabled: reasoning_tokens still excludes tool-argument <think>
      backend.set_script(qids);
      auto r_tnb = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
          {"tools", write_file_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_tnb.reply.status == 200, "Qwen XML tool arg <think> without budget status 200");
      const json tnbj = json::parse(r_tnb.reply.body);
      check(tnbj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 1,
            "Qwen XML reasoning_tokens excludes tool arg <think> even when budget is off");

      // 1c) DSML <｜DSML｜function_calls> tool-argument <think> protection + post-tool <think> re-entry
      const std::string dsml_tool_seq =
          "<think>a</think><\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"write_file\">"
          "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"content\" string=\"true\"><think>xyz</think>"
          "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter></\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>"
          "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls><think>b</think>ok";
      auto dids = tok.encode(dsml_tool_seq, true);
      dids.push_back(tok.data().eos);
      backend.set_script(dids);
      auto r_dsml = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
          {"tools", write_file_tools},
          {"tool_choice", "auto"},
          {"reasoning_budget_tokens", 3},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_dsml.reply.status == 200, "DSML tool arg <think> with budget status 200");
      const json dj = json::parse(r_dsml.reply.body);
      check(dj["choices"][0]["message"]["reasoning_content"] == "ab",
            "DSML skips tool-arg <think> and still allows post-tool <think>b</think> re-entry");
      check(dj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 2,
            "DSML reasoning_tokens counts only a+b=2");
      const json dargs = json::parse(
          dj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
      check(dargs["content"] == "<think>xyz</think>",
            "DSML tool argument <think>xyz</think> preserved verbatim");
      check(dj["choices"][0]["message"]["content"] == "ok",
            "DSML post-tool trailing content preserved");

      // 1d) Byte-split <tool_call> / </tool_call> (not single special tokens) + post-tool <think> re-entry
      vx::serve::VocabData vd_split = make_test_vocab(kSyncTmpl);
      for (size_t i = 0; i < vd_split.tokens.size(); ++i) {
        if (vd_split.tokens[i] == "<tool_call>" || vd_split.tokens[i] == "</tool_call>") {
          vd_split.tokens[i] = "SPLIT_UNUSED_" + std::to_string(i);
        }
      }
      vx::serve::Tokenizer split_tok(std::move(vd_split));
      auto split_trie = make_trie(split_tok);
      ScriptedBackend split_back(split_tok.n_vocab(), split_tok.data().eos);
      vx::serve::Scheduler split_sched(split_back, sc);
      vx::serve::Api split_api(split_sched, split_tok, &tmpl, split_trie, ac);
      auto split_ids = split_tok.encode(qwen_tool_seq + "<think>b</think>done", true);
      split_ids.push_back(split_tok.data().eos);
      split_back.set_script(split_ids);
      auto r_sp = split_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
          {"tools", write_file_tools},
          {"tool_choice", "auto"},
          {"reasoning_budget_tokens", 3},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_sp.reply.status == 200, "byte-split <tool_call> status 200");
      const json spj = json::parse(r_sp.reply.body);
      const json spargs = json::parse(
          spj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
      check(spargs["content"] == "<think>xyz</think>" &&
                spj["choices"][0]["message"]["reasoning_content"] == "ab" &&
                spj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 2 &&
                spj["choices"][0]["message"]["content"] == "done",
            "byte-split <tool_call> protects tool-arg <think> and re-enters thinking after </tool_call>");
      split_sched.stop();
    }

    // Multi-token speculative batches (M > 1, including adaptive burst_max_nodes) MUST NOT overshoot reasoning_budget_tokens
    {
      ScriptedBackend spec_back(tok.n_vocab(), tok.data().eos);
      spec_back.max_spec_emit = 5;
      vx::serve::SchedConfig spec_sc;
      spec_sc.park_slots = 0;
      spec_sc.max_snapshots = 0;
      spec_sc.policy.kind = vx::spec::ProposalMode::Deterministic;
      spec_sc.policy.branch = 1;
      spec_sc.policy.max_nodes = 4;
      spec_sc.policy.max_depth = 4;
      spec_sc.policy.burst_max_nodes = 7;
      vx::serve::Scheduler spec_sched(spec_back, spec_sc);
      vx::serve::Api spec_api(spec_sched, tok, &tmpl, trie, ac);

      // 2a) seg1 (4 toks) -> Part1 -> seg2 (4 toks) -> Part2 with budget=6 under multi-token speculation
      auto s1 = tok.encode("<think>seg1</think>Part1<think>seg2</think>Part2", true);
      s1.push_back(tok.data().eos);
      spec_back.max_window_out = 0;
      spec_back.set_script(s1);
      auto rs1 = spec_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"reasoning_budget_tokens", 6},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(rs1.reply.status == 200, "multi-token speculative budget=6 status 200");
      check(spec_back.max_window_out >= 2,
            "test actually exercised multi-token speculative windows (M > 1)");
      const json rs1j = json::parse(rs1.reply.body);
      check(rs1j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 6,
            "multi-token speculative reasoning_tokens capped at 6 (no overshoot to 8)");
      check(rs1j["choices"][0]["message"]["reasoning_content"] == "seg1s",
            "multi-token speculative second <think> cleanly forced closed at budget=6");

      // 2b) Mid-window <think> re-entry at index 0 of a speculative window (Part01 = 6 bytes -> window opens on <think>)
      auto s2 = tok.encode("<think>seg1</think>Part01<think>seg2</think>Part2", true);
      s2.push_back(tok.data().eos);
      spec_back.max_window_out = 0;
      spec_back.set_script(s2);
      auto rs2 = spec_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"reasoning_budget_tokens", 6},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(rs2.reply.status == 200 && spec_back.max_window_out >= 2,
            "mid-window re-entry budget=6 status 200 with M > 1");
      const json rs2j = json::parse(rs2.reply.body);
      check(rs2j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 6 &&
                rs2j["choices"][0]["message"]["reasoning_content"] == "seg1s",
            "mid-window <think> re-entry at index 0 clamps draft window to think_rem and never overshoots");

      // 2c) 100% exhausted budget (budget=4: '1' replaced by </think> -> "seg", think_rem=0) followed by <think>seg2</think>
      spec_back.max_window_out = 0;
      spec_back.set_script(s1);
      auto rs3 = spec_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"reasoning_budget_tokens", 4},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(rs3.reply.status == 200 && spec_back.max_window_out >= 2,
            "100% exhausted budget=4 status 200 with M > 1");
      const json rs3j = json::parse(rs3.reply.body);
      check(rs3j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 4 &&
                rs3j["choices"][0]["message"]["reasoning_content"] == "seg",
            "100% exhausted budget=4 never overshoots on mid-response <think> re-entry");

      // 2d) Natural close leaving think_rem=1 (budget=5, seg1=4) followed by <think>seg2</think> under multi-token speculation
      spec_back.max_window_out = 0;
      spec_back.set_script(s1);
      auto rs4 = spec_api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"enable_thinking", false},
          {"reasoning_budget_tokens", 5},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(rs4.reply.status == 200 && spec_back.max_window_out >= 2,
            "think_rem=1 re-entry budget=5 status 200 with M > 1");
      const json rs4j = json::parse(rs4.reply.body);
      check(rs4j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 5 &&
                rs4j["choices"][0]["message"]["reasoning_content"] == "seg1",
            "think_rem=1 forces </think> on first seg2 token without overshooting budget=5");

      spec_sched.stop();
    }

    // Stop sequences ignored inside <think> and matched in Content + exposed as Anthropic stop_sequence
    {
      auto ids = tok.encode("<think>line1\n\nline2</think>Answer1STOPAnswer2", true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      auto r_oai = api.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"stop", json::array({"\n\n", "STOP"})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      const json oj = json::parse(r_oai.reply.body);
      check(oj["choices"][0]["message"]["reasoning_content"] == "line1\n\nline2",
            "stop sequence '\\n\\n' does not truncate inside <think>");
      check(oj["choices"][0]["message"]["content"] == "Answer1", "stop sequence 'STOP' stops Content cleanly");
      check(oj["choices"][0]["stop_sequence"] == "STOP", "OpenAI response records matched stop_sequence");

      // Anthropic non-streaming & streaming stop_reason="stop_sequence" + stop_sequence="STOP"
      backend.set_script(ids);
      auto r_ant = vx::serve::anthropic_messages(
          api,
          json{{"model", "test-model"},
               {"max_tokens", 64},
               {"stop_sequences", json::array({"\n\n", "STOP"})},
               {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})}}.dump(),
          "test-model");
      check(r_ant.reply.status == 200, "Anthropic stop_sequence non-stream 200");
      const json aj = json::parse(r_ant.reply.body);
      check(aj["stop_reason"] == "stop_sequence" && aj["stop_sequence"] == "STOP",
            "Anthropic non-stream reports stop_reason='stop_sequence' and exact stop_sequence");

      backend.set_script(ids);
      auto r_ants = vx::serve::anthropic_messages(
          api,
          json{{"model", "test-model"},
               {"max_tokens", 64},
               {"stream", true},
               {"stop_sequences", json::array({"\n\n", "STOP"})},
               {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})}}.dump(),
          "test-model");
      check(r_ants.stream != nullptr, "Anthropic stop_sequence stream opens");
      std::string all_sse;
      for (;;) {
        std::string ev;
        bool to = false;
        if (r_ants.stream->pop(ev, 500, to)) {
          all_sse += r_ants.sse_chunk(ev);
          if (ev == "[DONE]") break;
        } else if (!to) {
          break;
        }
      }
      check(all_sse.find("\"stop_reason\":\"stop_sequence\"") != std::string::npos &&
                all_sse.find("\"stop_sequence\":\"STOP\"") != std::string::npos,
            "Anthropic streaming message_delta reports stop_reason='stop_sequence' and stop_sequence='STOP'");

      // Anthropic thinking.type="disabled" & Ollama think=false sync thinking_mode="chat"/thinking=false
      backend.set_script(tok.encode("ok", true));
      auto r_ant_nt = vx::serve::anthropic_messages(
          api,
          json{{"model", "test-model"},
               {"max_tokens", 4},
               {"thinking", {{"type", "disabled"}}},
               {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})}}.dump(),
          "test-model");
      check(r_ant_nt.reply.status == 200 && tok.decode(backend.last_prompt).find("MODE_CHAT") != std::string::npos,
            "Anthropic thinking.type='disabled' syncs thinking_mode='chat' / thinking=false");

      backend.set_script(tok.encode("ok", true));
      auto r_ol_nt = vx::serve::ollama_chat(
          api,
          json{{"model", "test-model"},
               {"stream", false},
               {"think", false},
               {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})}}.dump(),
          "test-model");
      check(r_ol_nt.reply.status == 200 && tok.decode(backend.last_prompt).find("MODE_CHAT") != std::string::npos,
            "Ollama think=false syncs thinking_mode='chat' / thinking=false");

      // g.has_tools keeps tool calling lossless even when ApiConfig has relax_r=0.30 unless vx_relax explicitly forced
      vx::serve::ApiConfig ac_fast = ac;
      ac_fast.relax_r = 0.30f;
      ac_fast.relax_r_prose = 0.10f;
      vx::serve::Api api_fast(sched, tok, &tmpl, trie, ac_fast);
      auto two_toks = tok.encode("ab", true);
      two_toks.push_back(tok.data().eos);
      backend.set_script(two_toks);
      backend.last_cfg_relax_r = -1.f;
      backend.last_cfg_relax_prose = -2.f;
      auto r_tool_auto = api_fast.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"tools", simple_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
          {"max_tokens", 2},
          {"stream", false},
      }.dump());
      check(r_tool_auto.reply.status == 200 && backend.last_cfg_relax_r == 0.0f && backend.last_cfg_relax_prose == 0.0f,
            "tool_choice='auto' with tools disables lossy relax unless explicitly forced");
      backend.set_script(two_toks);
      backend.last_cfg_relax_r = -1.f;
      auto r_tool_force = api_fast.chat(json{
          {"model", "test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
          {"tools", simple_tools},
          {"tool_choice", "auto"},
          {"vx_relax", 0.45},
          {"temperature", 0},
          {"max_tokens", 2},
          {"stream", false},
      }.dump());
      check(r_tool_force.reply.status == 200 && backend.last_cfg_relax_r > 0.44f,
            "explicit vx_relax overrides lossless tool_choice='auto' default");
    }

    // Ollama preserves generated call_* tool_calls[].id across turn 1 -> turn 2 tool_call_id round-trip
    {
      const std::string tc_reply = "<tool_call><function=f><parameter=x>1</parameter></function></tool_call>";
      auto tc_ids = tok.encode(tc_reply, true);
      tc_ids.push_back(tok.data().eos);
      backend.set_script(tc_ids);
      auto t1 = vx::serve::ollama_chat(
          api,
          json{
              {"model", "test-model"},
              {"stream", false},
              {"tools", simple_tools},
              {"messages", json::array({json{{"role", "user"}, {"content", "call f"}}})},
              {"options", {{"temperature", 0}}},
          }.dump(),
          "test-model");
      check(t1.reply.status == 200, "Ollama turn-1 tool call generation returns 200");
      const json t1j = json::parse(t1.reply.body);
      const std::string emitted_id = t1j["message"]["tool_calls"][0].value("id", std::string());
      check(emitted_id.rfind("call_", 0) == 0, "Ollama turn-1 response preserves Router call_* id");

      auto ids = tok.encode("ok", true);
      ids.push_back(tok.data().eos);
      backend.set_script(ids);
      const std::string ol_req = json{
          {"model", "test-model"},
          {"stream", false},
          {"messages",
           json::array({
               json{{"role", "user"}, {"content", "call f"}},
               json{{"role", "assistant"}, {"content", ""}, {"tool_calls", t1j["message"]["tool_calls"]}},
               json{{"role", "tool"}, {"tool_call_id", emitted_id}, {"content", "done"}},
           })},
      }.dump();
      auto orr = vx::serve::ollama_chat(api, ol_req, "test-model");
      check(orr.reply.status == 200, "Ollama turn-2 follow-up with generated call_* id returns 200");
      const std::string prompt_txt = tok.decode(backend.last_prompt);
      check(prompt_txt.find("ID=" + emitted_id) != std::string::npos,
            "Ollama round-trips generated call_* id and links with follow-up tool_call_id");
    }

    // http_server.cpp JSON-escapes /v1/models/swap error messages containing quotes and backslashes
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      vx::serve::HttpServer svr(api, hc);
      svr.set_swap_handler([](const std::string&, const std::function<void(vx::serve::Api*)>&) -> vx::serve::HttpReply {
        throw std::runtime_error("bad \"path\" C:\\dir\\model.gguf");
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      auto res = cli.Post("/v1/models/swap", "{}", "application/json");
      check(res && res->status == 500, "/v1/models/swap throwing returns 500");
      const json ej = json::parse(res->body);
      check(ej["error"]["message"] == "bad \"path\" C:\\dir\\model.gguf",
            "/v1/models/swap error JSON-escapes quotes and backslashes cleanly");
      svr.stop();
    }

    sched.stop();
  }

  // 4) GBNF + non-prefill thinking (Mistral5 [THINK]...[/THINK] + json_object) AND prefill <think> with missing think_end
  {
    // 4a. Non-prefill Mistral5 [THINK]...[/THINK] with response_format=json_object
    static constexpr const char* kMistralJsonTmpl =
        "{% for m in messages %}[INST]{{ m['content'] }}[/INST]{% endfor %}";
    vx::serve::VocabData vd = make_test_vocab(kMistralJsonTmpl);
    // Remove Qwen <think>/<tool_call> so mistral_dialect is selected
    for (size_t i = 0; i < vd.tokens.size(); ++i) {
      if (vd.tokens[i] == "<think>" || vd.tokens[i] == "</think>" || vd.tokens[i] == "<tool_call>") {
        vd.tokens[i] = "UNUSED_" + std::to_string(i);
      }
    }
    auto add_m = [&](const char* s) {
      vd.tokens.emplace_back(s);
      vd.types.push_back(vx::serve::kTokControl);
    };
    add_m("[THINK]");
    add_m("[/THINK]");
    add_m("[TOOL_CALLS]");
    add_m("[ARGS]");
    add_m("[INST]");
    add_m("[/INST]");
    vx::serve::Tokenizer mtok(std::move(vd));
    vx::serve::ChatTemplate mtmpl(kMistralJsonTmpl, "", "<|im_end|>");
    auto mtrie = make_trie(mtok);
    ScriptedBackend mback(mtok.n_vocab(), mtok.data().eos);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler msched(mback, sc);
    vx::serve::ApiConfig mac;
    mac.model_id = "mistral5";
    mac.thinking_default = true;
    mac.reuse = false;
    vx::serve::Api mapi(msched, mtok, &mtmpl, mtrie, mac);

    auto m_ids = mtok.encode("[THINK]plan[/THINK]{\"ok\":1}", true);
    m_ids.push_back(mtok.data().eos);
    mback.set_script(m_ids);
    auto mr = mapi.chat(json{
        {"model", "mistral5"},
        {"messages", json::array({json{{"role", "user"}, {"content", "json"}}})},
        {"response_format", {{"type", "json_object"}}},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(mr.reply.status == 200, "Mistral5 non-prefill [THINK]...[/THINK] + json_object returns 200");
    const json mj = json::parse(mr.reply.body);
    check(mj["choices"][0]["message"]["reasoning_content"] == "plan" &&
              mj["choices"][0]["message"]["content"] == "{\"ok\":1}",
          "Mistral5 non-prefill thinking + json_object splits reasoning and JSON cleanly");

    // Mistral5 [TOOL_CALLS]...[ARGS]{...} protects [THINK] inside JSON arguments + allows post-tool [THINK] re-entry
    {
      const json m_tools = json::array({json{
          {"type", "function"},
          {"function",
           {{"name", "write_file"},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"content", {{"type", "string"}}}}},
              {"required", json::array({"content"})}}}}}}});
      auto mt_ids = mtok.encode(
          "[THINK]a[/THINK][TOOL_CALLS]write_file[ARGS]{\"content\":\"[THINK]xyz[/THINK]\"}[THINK]b[/THINK]ok", true);
      mt_ids.push_back(mtok.data().eos);
      mback.set_script(mt_ids);
      auto mtr = mapi.chat(json{
          {"model", "mistral5"},
          {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
          {"tools", m_tools},
          {"tool_choice", "auto"},
          {"reasoning_budget_tokens", 3},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(mtr.reply.status == 200, "Mistral5 tool arg [THINK] with budget status 200");
      const json mtj = json::parse(mtr.reply.body);
      const json mtargs = json::parse(
          mtj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
      check(mtargs["content"] == "[THINK]xyz[/THINK]",
            "Mistral5 tool argument [THINK]xyz[/THINK] preserved verbatim");
      check(mtj["choices"][0]["message"]["reasoning_content"] == "ab" &&
                mtj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 2 &&
                mtj["choices"][0]["message"]["content"] == "ok",
            "Mistral5 excludes tool-arg [THINK] and re-enters thinking cleanly after balanced JSON args");
    }
    msched.stop();

    // 4b. Prefill <think> when tokenizer has NO </think> special token id (think_end == -1)
    static constexpr const char* kPrefillNoEndTok =
        "{% for m in messages %}{{ m['content'] }}{% endfor %}<think>";
    vx::serve::VocabData vd2 = make_test_vocab(kPrefillNoEndTok);
    for (size_t i = 0; i < vd2.tokens.size(); ++i) {
      if (vd2.tokens[i] == "</think>") vd2.tokens[i] = "NO_THINK_END";
    }
    vx::serve::Tokenizer tok2(std::move(vd2));
    vx::serve::ChatTemplate tmpl2(kPrefillNoEndTok, "", "<|im_end|>");
    auto trie2 = make_trie(tok2);
    ScriptedBackend back2(tok2.n_vocab(), tok2.data().eos);
    vx::serve::Scheduler sched2(back2, sc);
    vx::serve::Api api2(sched2, tok2, &tmpl2, trie2, mac);
    auto ids2 = tok2.encode("reasoning</think>{\"a\":2}", true);
    ids2.push_back(tok2.data().eos);
    back2.set_script(ids2);
    auto r2 = api2.chat(json{
        {"model", "m"},
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"response_format", {{"type", "json_object"}}},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(r2.reply.status == 200, "prefill <think> with think_end==-1 + json_object returns 200");
    const json j2 = json::parse(r2.reply.body);
    const int exp_reason_toks = static_cast<int>(tok2.encode("reasoning", true).size());
    check(j2["choices"][0]["message"]["reasoning_content"] == "reasoning" &&
              j2["choices"][0]["message"]["content"] == "{\"a\":2}",
          "prefill <think> with think_end==-1 waits for literal </think> before enforcing json_object");
    check(j2["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == exp_reason_toks,
          "prefill <think> with think_end==-1 counts only reasoning tokens (excludes split </think> and final JSON)");
    // Explicit reasoning_budget_tokens > 0 must be rejected with HTTP 400 when think_end == -1
    auto r2_bud = api2.chat(json{
        {"model", "m"},
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"reasoning_budget_tokens", 3},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(r2_bud.reply.status == 400,
          "explicit reasoning_budget_tokens > 0 rejected with 400 when think_end == -1");
    sched2.stop();

    // 4b-2. Inherited server default max_think_tokens > 0 (and -1 inheritance) must also reject with 400 when think_end == -1,
    //       while explicit reasoning_budget_tokens=0 overrides server default cleanly with exact unclipped reasoning_tokens.
    {
      vx::serve::SchedConfig sc_def = sc;
      sc_def.max_think_tokens = 3;
      vx::serve::ApiConfig mac_def = mac;
      mac_def.max_think_tokens = 3;
      ScriptedBackend back2d(tok2.n_vocab(), tok2.data().eos);
      vx::serve::Scheduler sched2d(back2d, sc_def);
      vx::serve::Api api2d(sched2d, tok2, &tmpl2, trie2, mac_def);
      back2d.set_script(ids2);
      auto r_inh = api2d.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_inh.reply.status == 400,
            "inherited server max_think_tokens > 0 rejected with 400 when think_end == -1");
      auto r_neg1 = api2d.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"reasoning_budget_tokens", -1},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_neg1.reply.status == 400,
            "reasoning_budget_tokens=-1 inheriting positive server default rejected with 400 when think_end == -1");
      auto r_zero = api2d.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
          {"response_format", {{"type", "json_object"}}},
          {"reasoning_budget_tokens", 0},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_zero.reply.status == 200,
            "explicit reasoning_budget_tokens=0 overrides server default on think_end == -1");
      const json jz = json::parse(r_zero.reply.body);
      check(jz["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == exp_reason_toks,
            "explicit reasoning_budget_tokens=0 counts exact unclipped reasoning_tokens on think_end == -1");
      sched2d.stop();
    }

    // 4b-3. HTML close-tag prefix (`</p>`) at reasoning_budget_tokens boundary must NEVER overshoot budget
    //       (neither single-token nor multi-token speculative decode)
    {
      static constexpr const char* kHtmlBudTmpl =
          "{% for m in messages %}{{ m['content'] }}{% endfor %}";
      vx::serve::VocabData vdh = make_test_vocab(kHtmlBudTmpl);
      vx::serve::Tokenizer tokh(std::move(vdh));
      vx::serve::ChatTemplate tmplh(kHtmlBudTmpl, "", "<|im_end|>");
      auto trieh = make_trie(tokh);
      for (int m_emit : {1, 4}) {
        vx::serve::SchedConfig sch = sc;
        if (m_emit > 1) {
          sch.policy.max_nodes = 4;
          sch.policy.max_depth = 4;
        }
        ScriptedBackend backh(tokh.n_vocab(), tokh.data().eos);
        backh.max_spec_emit = m_emit;
        vx::serve::Scheduler schedh(backh, sch);
        vx::serve::Api apih(schedh, tokh, &tmplh, trieh, mac);
        auto idsh = tokh.encode("<think>abcd</p>tail", true);
        idsh.push_back(tokh.data().eos);
        backh.set_script(idsh);
        auto rh = apih.chat(json{
            {"model", "m"},
            {"messages", json::array({json{{"role", "user"}, {"content", "html"}}})},
            {"reasoning_budget_tokens", 5},
            {"temperature", 0},
            {"stream", false},
        }.dump());
        check(rh.reply.status == 200, "HTML </p> at budget=5 returns 200");
        const json jh = json::parse(rh.reply.body);
        check(jh["choices"][0]["message"]["reasoning_content"] == "abcd" &&
                  jh["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 5,
              "HTML </p> at budget=5 stops at 4 emitted reasoning tokens ('abcd') without overshooting to 'abcd</'");
        // Also test HTML </p> mismatch right at token 5 (`ab</p>tail`, budget=5)
        auto idsh2 = tokh.encode("<think>ab</p>tail", true);
        idsh2.push_back(tokh.data().eos);
        backh.set_script(idsh2);
        auto rh2 = apih.chat(json{
            {"model", "m"},
            {"messages", json::array({json{{"role", "user"}, {"content", "html2"}}})},
            {"reasoning_budget_tokens", 5},
            {"temperature", 0},
            {"stream", false},
        }.dump());
        const json jh2 = json::parse(rh2.reply.body);
        check(rh2.reply.status == 200 &&
                  jh2["choices"][0]["message"]["reasoning_content"] == "ab</" &&
                  jh2["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 5,
              "HTML </p> mismatch at budget=5 closes cleanly at 'ab</' without overshoot");
        schedh.stop();
      }
    }

    // 4c. Mistral dialect LiteralUntilThinkEnd (think_end == -1): verifies [^\x5D\x5B] GBNF compiles & split [/THINK] accounting
    static constexpr const char* kMistralNoEndTmpl =
        "{% for m in messages %}{{ m['content'] }}{% endfor %}[THINK]";
    vx::serve::VocabData vdm = make_test_vocab(kMistralNoEndTmpl);
    for (size_t i = 0; i < vdm.tokens.size(); ++i) {
      if (vdm.tokens[i] == "<think>") vdm.tokens[i] = "[THINK]";
      else if (vdm.tokens[i] == "</think>") vdm.tokens[i] = "NO_MTHINK_END";
      else if (vdm.tokens[i] == "<tool_call>") vdm.tokens[i] = "[TOOL_CALLS]";
    }
    vx::serve::Tokenizer tokm(std::move(vdm));
    vx::serve::ChatTemplate tmplm(kMistralNoEndTmpl, "", "<|im_end|>");
    auto triem = make_trie(tokm);
    ScriptedBackend backm(tokm.n_vocab(), tokm.data().eos);
    vx::serve::Scheduler schedm(backm, sc);
    vx::serve::Api apim(schedm, tokm, &tmplm, triem, mac);
    auto idsm = tokm.encode("plan[/THINK]{\"ok\":1}", true);
    idsm.push_back(tokm.data().eos);
    backm.set_script(idsm);
    auto rm = apim.chat(json{
        {"model", "m"},
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"response_format", {{"type", "json_object"}}},
        {"temperature", 0},
        {"stream", false},
    }.dump());
    check(rm.reply.status == 200, "Mistral prefill [THINK] with think_end==-1 + json_object compiles GBNF and returns 200");
    const json jm = json::parse(rm.reply.body);
    const int exp_m_reason = static_cast<int>(tokm.encode("plan", true).size());
    check(jm["choices"][0]["message"]["reasoning_content"] == "plan" &&
              jm["choices"][0]["message"]["content"] == "{\"ok\":1}" &&
              jm["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == exp_m_reason,
          "Mistral split [/THINK] exits reasoning and counts exact reasoning_tokens");
    schedm.stop();

    // 4d. Inline Markdown backticks (`<think>`, ``<think>``) must NEVER truncate answer into reasoning_content
    {
      static constexpr const char* kInlineTmpl =
          "{% for m in messages %}{{ m['content'] }}{% endfor %}";
      vx::serve::VocabData vdi = make_test_vocab(kInlineTmpl);
      vx::serve::Tokenizer toki(std::move(vdi));
      vx::serve::ChatTemplate tmpli(kInlineTmpl, "", "<|im_end|>");
      auto triei = make_trie(toki);
      ScriptedBackend backi(toki.n_vocab(), toki.data().eos);
      vx::serve::Scheduler schedi(backi, sc);
      vx::serve::Api apii(schedi, toki, &tmpli, triei, mac);
      auto idsi = toki.encode("<think>plan</think>Use `<think>` and ``<think>`` to begin.", true);
      idsi.push_back(toki.data().eos);
      backi.set_script(idsi);
      auto ri = apii.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "explain"}}})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(ri.reply.status == 200, "inline-code <think> response returns 200");
      const json ji = json::parse(ri.reply.body);
      check(ji["choices"][0]["message"]["reasoning_content"] == "plan" &&
                ji["choices"][0]["message"]["content"] == "Use `<think>` and ``<think>`` to begin.",
            "inline backtick `<think>` and ``<think>`` stay in content without re-entering reasoning");
      // Unclosed lone backtick resets across a paragraph break (\n\n) so real interleaved <think> still works
      auto idsi2 = toki.encode("<think>p1</think>a `b\n\n<think>p2</think>done", true);
      idsi2.push_back(toki.data().eos);
      backi.set_script(idsi2);
      auto ri2 = apii.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "explain2"}}})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      const json ji2 = json::parse(ri2.reply.body);
      check(ri2.reply.status == 200 &&
                ji2["choices"][0]["message"]["reasoning_content"] == "p1p2" &&
                ji2["choices"][0]["message"]["content"] == "a `b\n\ndone",
            "unclosed backtick resets across blank line so later real <think> re-enters reasoning");
      schedi.stop();
    }

    // 4e. Unified hard_max_draft clamping helpers (clamp_draft_cap & clamp_tree_to_hard_cap)
    {
      vx::spec::TreePolicy pol{};
      pol.max_nodes = 15;
      pol.max_depth = 15;
      pol.hard_max_draft = 2;
      check(vx::spec::clamp_draft_cap(15, pol) == 2 && vx::spec::clamp_draft_cap(1, pol) == 1,
            "clamp_draft_cap enforces hard_max_draft ceiling");
      vx::spec::DraftTree dt;
      dt.root_pos = 10;
      for (int i = 0; i < 6; ++i) {
        vx::spec::DraftNode nd;
        nd.token = 100 + i;
        nd.parent = (i == 0) ? -1 : (i - 1);
        nd.depth = i;
        nd.id = i;
        nd.expanded = (i < 5);
        if (i < 5) {
          nd.children.push_back(i + 1);
          nd.order.push_back(i + 1);
        }
        dt.nodes.push_back(std::move(nd));
        if (i > 0) dt.inclusion.push_back(i);
      }
      // Also attach an extra branch off node 1 (node 6)
      vx::spec::DraftNode br;
      br.token = 200;
      br.parent = 1;
      br.depth = 2;
      br.id = 6;
      dt.nodes[1].children.push_back(6);
      dt.nodes[1].order.push_back(6);
      dt.nodes.push_back(std::move(br));
      dt.inclusion.push_back(6);
      vx::spec::clamp_tree_to_hard_cap(dt, pol);
      const auto ord = dt.dfs_order();
      check(dt.draft_nodes() == 2 && dt.nodes.size() == 3 && ord.size() == 3 &&
                dt.nodes[1].children.size() == 1 && dt.nodes[1].children[0] == 2 &&
                dt.nodes[2].children.empty() && !dt.nodes[2].expanded &&
                dt.inclusion.size() == 2,
            "clamp_tree_to_hard_cap truncates nodes/children/order/inclusion cleanly with valid dfs_order");
    }

    // 4f. Mid-window ResourceExhaustedError (e.g. verify() grammar budget exceeded) aborts window WITHOUT latching backend_faulted_
    {
      static constexpr const char* kErrTmpl =
          "{% for m in messages %}{{ m['content'] }}{% endfor %}";
      vx::serve::VocabData vde = make_test_vocab(kErrTmpl);
      vx::serve::Tokenizer toke(std::move(vde));
      vx::serve::ChatTemplate tmple(kErrTmpl, "", "<|im_end|>");
      auto triee = make_trie(toke);
      ScriptedBackend backe(toke.n_vocab(), toke.data().eos);
      backe.throw_resource_once = true;
      vx::serve::Scheduler schede(backe, sc);
      vx::serve::Api apie(schede, toke, &tmple, triee, mac);
      auto idse = toke.encode("ok", true);
      idse.push_back(toke.data().eos);
      backe.set_script(idse);
      auto r_fail = apie.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "a"}}})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_fail.reply.status == 503, "ResourceExhaustedError during verify returns 503");
      auto r_next = apie.chat(json{
          {"model", "m"},
          {"messages", json::array({json{{"role", "user"}, {"content", "b"}}})},
          {"temperature", 0},
          {"stream", false},
      }.dump());
      check(r_next.reply.status == 200,
            "subsequent request succeeds (200) after ResourceExhaustedError — backend_faulted_ NOT latched");
      schede.stop();
    }
  }

  // 5) lang_guard.cpp: fullwidth <｜User｜>/<｜Assistant｜> turns + fullwidth/Mistral special tokens
  {
    const std::vector<std::string> toks = {
        "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>",
        "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "\xEC\x95\x88\xEB\x85\x95",  // "안녕" (Korean)
        " hello",
        "\xE4\xB8\xAD\xE6\x96\x87",  // "中文" (Chinese - banned)
    };
    const std::vector<int32_t> ttypes(toks.size(), 1);
    const auto mask = vx::spec::build_lang_guard_mask_from_tokens(toks, ttypes, -1, vx::spec::LangGuardProfile::KoEn);
    check(mask.is_control(0) && mask.is_control(1) && mask.is_control(2) && mask.is_control(3) && mask.is_control(4),
          "lang_guard classifies DeepSeek <｜...｜> and Mistral [THINK]/[TOOL_CALLS] as control tokens");
    const std::vector<int32_t> ds_ko_prompt = {0, 5, 1, 2};
    check(vx::spec::should_enable_ko_en_soft_penalty(mask, ds_ko_prompt, false, false),
          "lang_guard recognizes DeepSeek <｜User｜>/<｜Assistant｜> Korean turn for ko_en_soft_penalty");
  }

  // 6) P0-7: Full Vision Multimodal Serving API Pipeline (OpenAI, Anthropic, Ollama, MockBackend expansion, LFI/SSRF/limits, anti-spoofing)
  {
    static constexpr const char* kImgTok = "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>";
    static constexpr const char* kFlatVisTmpl =
        "{% for m in messages %}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m['content'] }}{% endfor %}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
    static constexpr const char* kStructVisTmpl =
        "{%- set IMG = '<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>' -%}"
        "{%- for m in messages -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"
        "{%- if m['content'] is string -%}{{ m['content'] }}"
        "{%- else -%}{%- for p in m['content'] -%}"
        "{%- if p['type'] == 'text' -%}{{ p['text'] }}"
        "{%- elif p['type'] == 'image_url' -%}{{ IMG }}{%- endif -%}"
        "{%- endfor -%}{%- endif -%}{%- endfor -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";

    vx::serve::VocabData vd = make_test_vocab(kFlatVisTmpl);
    auto add_sp = [&](const char* txt) -> int32_t {
      const int32_t id = static_cast<int32_t>(vd.tokens.size());
      vd.tokens.emplace_back(txt);
      vd.types.push_back(vx::serve::kTokControl);
      return id;
    };
    const int32_t img_tid = add_sp(kImgTok);
    (void)add_sp("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
    (void)add_sp("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
    vx::serve::Tokenizer vtok(std::move(vd));
    vx::serve::ChatTemplate flat_tmpl(kFlatVisTmpl, "", "<|im_end|>");
    vx::serve::ChatTemplate struct_tmpl(kStructVisTmpl, "", "<|im_end|>");
    auto vtrie = make_trie(vtok);

    vx::serve::MockConfig mc;
    mc.n_vocab = vtok.n_vocab();
    mc.eos = {vtok.data().eos};
    mc.eos_after = 2;
    mc.vision = true;
    mc.image_token_id = img_tid;
    mc.image_placeholder = kImgTok;
    auto vmock = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler vsched(*vmock, sc);
    vx::serve::ApiConfig vac;
    vac.model_id = "ds41-vision";
    vac.temperature = 0.f;
    vac.allow_remote_images = false;  // verify --no-remote-images / SSRF rejection deterministically offline
    vx::serve::Api vapi_flat(vsched, vtok, &flat_tmpl, vtrie, vac);
    vx::serve::Api vapi_struct(vsched, vtok, &struct_tmpl, vtrie, vac);

    const std::string kTinyB64 = "iVBORw0KGgo=";
    const std::string kDataUri = "data:image/png;base64," + kTinyB64;

    // OpenAI image_url on flat template & structured template -> 200, prompt expanded by +3 tokens (1 placeholder -> 4)
    const int64_t text_only_toks = vapi_flat.count_chat_tokens(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "describe"}}})}}.dump());
    const std::string oai_vis_req = json{
        {"model", "ds41-vision"},
        {"max_tokens", 2},
        {"stream", false},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content",
                            json::array({json{{"type", "text"}, {"text", "describe"}},
                                         json{{"type", "image_url"}, {"image_url", {{"url", kDataUri}}}}})}}})},
    }.dump();
    auto r_flat = vapi_flat.chat(oai_vis_req);
    check(r_flat.reply.status == 200, "OpenAI vision image_url (flat template) returns 200");
    check(r_flat.prompt_tokens == text_only_toks + 4, "OpenAI vision expands placeholder into 4 tokens");
    const json rfj = json::parse(r_flat.reply.body);
    check(rfj["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>() == 0,
          "Vision requests force reuse=false to avoid cross-image KV cache collisions");

    auto r_struct = vapi_struct.chat(oai_vis_req);
    check(r_struct.reply.status == 200 && r_struct.prompt_tokens == text_only_toks + 4,
          "OpenAI vision image_url (structured DS4.1 template) returns 200 with exact 4-token expansion");

    // Anti-spoofing: literal image placeholder in user text must NOT become image_token_id
    const std::string spoof_req = json{
        {"model", "ds41-vision"},
        {"max_tokens", 2},
        {"stream", false},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content",
                            json::array({json{{"type", "text"}, {"text", std::string("fake ") + kImgTok}},
                                         json{{"type", "image_url"}, {"image_url", {{"url", kDataUri}}}}})}}})},
    }.dump();
    auto r_spoof = vapi_flat.chat(spoof_req);
    check(r_spoof.reply.status == 200,
          "User-supplied literal image_placeholder is escaped so placeholder count matches 1 real image");

    // Anthropic /v1/messages vision base64 -> 200, URL source -> 400
    const std::string ant_vis_req = json{
        {"model", "ds41-vision"},
        {"max_tokens", 2},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content",
                            json::array({json{{"type", "image"},
                                              {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", kTinyB64}}}},
                                         json{{"type", "text"}, {"text", "describe"}}})}}})},
    }.dump();
    auto r_ant_vis = vx::serve::anthropic_messages(vapi_struct, ant_vis_req, "ds41-vision");
    check(r_ant_vis.reply.status == 200, "Anthropic /v1/messages base64 image returns 200 on vision backend");

    const std::string ant_url_req = json{
        {"model", "ds41-vision"},
        {"max_tokens", 2},
        {"messages",
         json::array({json{{"role", "user"},
                           {"content",
                            json::array({json{{"type", "image"},
                                              {"source", {{"type", "url"}, {"url", "https://example.com/a.png"}}}}})}}})},
    }.dump();
    check(vx::serve::anthropic_messages(vapi_struct, ant_url_req, "ds41-vision").reply.status == 400,
          "Anthropic URL image source rejected with 400 for SSRF protection");

    // Ollama /api/chat messages[].images -> 200
    const std::string ol_vis_req = json{
        {"model", "ds41-vision"},
        {"stream", false},
        {"messages", json::array({json{{"role", "user"}, {"content", "describe"}, {"images", json::array({kTinyB64})}}})},
    }.dump();
    check(vx::serve::ollama_chat(vapi_struct, ol_vis_req, "ds41-vision").reply.status == 200,
          "Ollama /api/chat messages[].images returns 200 on vision backend");

    // Security: LFI / SSRF / invalid base64 / >16 images all rejected with HTTP 400
    for (const char* bad_uri : {"/etc/passwd", "C:\\Windows\\win.ini", "file:///etc/passwd",
                                "http://127.0.0.1/a.png", "https://evil.example/a.png",
                                "data:text/plain;base64,QQ==", "data:image/png;base64,!!!invalid!!!"}) {
      const std::string bad_req = json{
          {"model", "ds41-vision"},
          {"max_tokens", 2},
          {"messages",
           json::array({json{{"role", "user"},
                             {"content", json::array({json{{"type", "image_url"}, {"image_url", {{"url", bad_uri}}}}})}}})},
      }.dump();
      check(vapi_flat.chat(bad_req).reply.status == 400, "Vision rejects non-data/LFI/SSRF/invalid-base64 URI with 400");
    }
    json too_many = json::array();
    for (int i = 0; i < 17; ++i) {
      too_many.push_back({{"type", "image_url"}, {"image_url", {{"url", kDataUri}}}});
    }
    check(vapi_flat.chat(json{{"model", "ds41-vision"},
                              {"max_tokens", 2},
                              {"messages", json::array({json{{"role", "user"}, {"content", too_many}}})}}.dump())
                  .reply.status == 400,
          "Vision rejects >16 images per request with HTTP 400");

    // Text-only backend rejects OpenAI image_url with HTTP 400
    vx::serve::MockConfig mc_txt = mc;
    mc_txt.vision = false;
    auto tmock = vx::serve::make_mock_backend(mc_txt);
    vx::serve::Scheduler tsched(*tmock, sc);
    vx::serve::Api tapi(tsched, vtok, &flat_tmpl, vtrie, vac);
    check(tapi.chat(oai_vis_req).reply.status == 400, "Text-only backend rejects OpenAI image_url with HTTP 400");

    // P1-02: Vision VRAM OOM during prepare_multimodal_prompt maps to HTTP 503 across OpenAI, Anthropic, and Ollama!
    {
      struct VisionOomBackend final : public vx::serve::Backend {
        vx::serve::BackendInfo bi;
        explicit VisionOomBackend(int nv, int32_t eos_id, int32_t img_tid) {
          bi.name = "vision-oom-mock";
          bi.n_vocab = nv;
          bi.eos = {eos_id};
          bi.max_slots = 1;
          bi.max_context = 512;
          bi.max_rows = 4;
          bi.vision = true;
          bi.image_token_id = img_tid;
          bi.image_placeholder = "<\xEF\xBD\x9C" "deepseek_image" "\xEF\xBD\x9C>";
        }
        const vx::serve::BackendInfo& info() const override { return bi; }
        int open() override { return 0; }
        void close(int) override {}
        int position(int) const override { return 0; }
        void prefill(std::vector<vx::serve::PrefillItem>&) override {}
        void decode(std::vector<vx::serve::DecodeItem>&) override {}
        vx::serve::BackendStats stats() const override { return {}; }
        bool prepare_multimodal_prompt(std::vector<int32_t>&, const std::vector<vx::serve::VisionAttachment>&,
                                       std::vector<vx::serve::VisionEmbedSpan>&, std::string& err,
                                       int* out_http_status) override {
          if (out_http_status) *out_http_status = 503;
          err = "image[0]: vision encode failed: VisionEngine: cudaMalloc failed: out of memory";
          return false;
        }
      };
      VisionOomBackend oom_b(vtok.n_vocab(), vtok.data().eos, img_tid);
      vx::serve::Scheduler oom_sched(oom_b, sc);
      vx::serve::Api oom_api(oom_sched, vtok, &flat_tmpl, vtrie, vac);

      auto r_oai_oom = oom_api.chat(oai_vis_req);
      check(r_oai_oom.reply.status == 503, "P1-02: OpenAI vision VRAM OOM returns HTTP 503");
      const json oai_ej = json::parse(r_oai_oom.reply.body);
      check(oai_ej["error"]["type"] == "service_unavailable",
            "P1-02: OpenAI vision VRAM OOM reports error.type=service_unavailable");

      auto r_ant_oom = vx::serve::anthropic_messages(
          oom_api,
          json{{"model", "ds41-vision"},
               {"max_tokens", 4},
               {"messages",
                json::array({json{{"role", "user"},
                                  {"content",
                                   json::array({json{{"type", "image"},
                                                     {"source",
                                                      {{"type", "base64"},
                                                       {"media_type", "image/png"},
                                                       {"data", kTinyB64}}}},
                                                json{{"type", "text"}, {"text", "hi"}}})}}})}}.dump(),
          "ds41-vision");
      check(r_ant_oom.reply.status == 503, "P1-02: Anthropic messages vision VRAM OOM returns HTTP 503");
      const json ant_ej = json::parse(r_ant_oom.reply.body);
      check(ant_ej["error"]["type"] == "overloaded_error",
            "P1-02: Anthropic vision VRAM OOM reports overloaded_error");

      auto r_ant_cnt = vx::serve::anthropic_count_tokens(
          oom_api,
          json{{"model", "ds41-vision"},
               {"messages",
                json::array({json{{"role", "user"},
                                  {"content",
                                   json::array({json{{"type", "image"},
                                                     {"source",
                                                      {{"type", "base64"},
                                                       {"media_type", "image/png"},
                                                       {"data", kTinyB64}}}},
                                                json{{"type", "text"}, {"text", "hi"}}})}}})}}.dump(),
          "ds41-vision");
      check(r_ant_cnt.status == 503, "P1-02: Anthropic count_tokens vision VRAM OOM returns HTTP 503");

      auto r_ol_oom = vx::serve::ollama_chat(
          oom_api,
          json{{"model", "ds41-vision"},
               {"stream", false},
               {"messages",
                json::array({json{{"role", "user"},
                                  {"content", "hi"},
                                  {"images", json::array({kTinyB64})}}})}}.dump(),
          "ds41-vision");
      check(r_ol_oom.reply.status == 503, "P1-02: Ollama chat vision VRAM OOM returns HTTP 503");
      oom_sched.stop();
    }

    tsched.stop();
    vsched.stop();
  }
}

void test_v045_production_serving_complete() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  // Tiny valid 1x1 PNG (67 bytes) base64-encoded for Vision tests.
  static constexpr const char* kPng1x1B64 =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
  static const std::string kPng1x1DataUri = std::string("data:image/png;base64,") + kPng1x1B64;

  // Helper: decode standard base64 into bytes (for verifying IEEE-754 LE float32 embeddings).
  auto decode_b64 = [](const std::string& in) -> std::vector<uint8_t> {
    static constexpr int kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : in) {
      if (ch == '=') break;
      const int v = kDec[ch];
      if (v < 0) continue;
      acc = (acc << 6) | static_cast<uint32_t>(v);
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
      }
    }
    return out;
  };

  // Helper: check if a token sequence is accepted completely by a compiled grammar (followed by eos).
  auto grammar_accepts = [](const vx::serve::Tokenizer& t, const std::shared_ptr<const vx::spec::Grammar>& g,
                            const std::string& text) -> bool {
    const auto ids = t.encode(text, true);
    uint64_t st = g->start();
    std::vector<uint8_t> mask;
    for (int32_t id : ids) {
      g->allowed(st, mask);
      if (id < 0 || static_cast<size_t>(id) >= mask.size() || !mask[static_cast<size_t>(id)]) return false;
      st = g->advance(st, id);
    }
    g->allowed(st, mask);
    const int32_t eos = t.data().eos;
    return eos >= 0 && static_cast<size_t>(eos) < mask.size() && mask[static_cast<size_t>(eos)] != 0;
  };

  // ---- 1, 2, 3, 4: Live HttpServer + MockBackend (n>1, logprobs, multi-prompt/echo, /slots, /v1/embeddings, Ollama embed, /v1/responses, Keep-Alive) ----
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 6;
    mc.max_slots = 8;
    mc.max_context = 1024;
    mc.max_rows = 16;
    mc.salt = 4501;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    vx::serve::Scheduler sched(*backend, sc);

    vx::serve::ApiConfig ac;
    ac.model_id = "prod-test-model";
    ac.thinking_default = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.keep_alive_timeout_sec = 30;
    hc.keep_alive_max_count = 200;
    vx::serve::HttpServer svr(api, hc);
    svr.start();

    httplib::Client cli("127.0.0.1", svr.port());
    cli.set_keep_alive(true);
    cli.set_read_timeout(15, 0);

    // 1a. Chat n > 1 non-streaming: deterministic derived seeds, distinct choices, aggregated usage
    {
      const std::string body = json{
          {"model", "prod-test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "hello world"}}})},
          {"n", 3},
          {"seed", 42},
          {"temperature", 0.9},
          {"max_tokens", 5},
          {"stream", false},
      }.dump();
      auto r1 = cli.Post("/v1/chat/completions", body, "application/json");
      auto r2 = cli.Post("/v1/chat/completions", body, "application/json");
      check(r1 && r1->status == 200 && r2 && r2->status == 200, "v0.4.5: chat n=3 returns 200");
      const json j1 = json::parse(r1->body);
      const json j2 = json::parse(r2->body);
      check(j1["choices"].is_array() && j1["choices"].size() == 3, "v0.4.5: chat n=3 returns 3 choices");
      for (int i = 0; i < 3; ++i) {
        check(j1["choices"][static_cast<size_t>(i)]["index"].get<int>() == i, "v0.4.5: choice index sequential");
        check(j1["choices"][static_cast<size_t>(i)]["message"]["content"] ==
                  j2["choices"][static_cast<size_t>(i)]["message"]["content"],
              "v0.4.5: chat n=3 deterministic with explicit seed");
      }
      const std::string c0 = j1["choices"][0]["message"]["content"].get<std::string>();
      const std::string c1 = j1["choices"][1]["message"]["content"].get<std::string>();
      const std::string c2 = j1["choices"][2]["message"]["content"].get<std::string>();
      check(c0 != c1 || c1 != c2, "v0.4.5: chat n=3 produces distinct sampled outputs across derived seeds");
      check(j1["usage"]["completion_tokens"].get<int>() >= 3, "v0.4.5: chat n=3 aggregates completion_tokens");

      // Invalid n values -> 400
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":0})").reply.status == 400, "v0.4.5: n=0 -> 400");
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":17})").reply.status == 400, "v0.4.5: n=17 -> 400");
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":"2"})").reply.status == 400, "v0.4.5: n string -> 400");
    }

    // 1b. Chat n > 1 streaming with stream_options.include_usage: all indices streamed, 1 usage chunk, 1 [DONE]
    {
      const std::string body = json{
          {"model", "prod-test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "stream three"}}})},
          {"n", 3},
          {"seed", 100},
          {"temperature", 0.8},
          {"max_tokens", 4},
          {"stream", true},
          {"stream_options", {{"include_usage", true}}},
      }.dump();
      auto sr = api.chat(body);
      check(sr.stream != nullptr, "v0.4.5: chat n=3 stream created");
      std::set<int> seen_indices;
      int usage_chunks = 0;
      int done_count = 0;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!sr.stream->pop(ev, 5000, to)) {
          check(!to, "v0.4.5: chat n=3 stream timed out");
          break;
        }
        if (ev == "[DONE]") {
          ++done_count;
          break;
        }
        const json cj = json::parse(ev);
        if (cj.contains("choices") && cj["choices"].is_array()) {
          for (const auto& ch : cj["choices"]) {
            if (ch.contains("index")) seen_indices.insert(ch["index"].get<int>());
          }
        }
        if (cj.contains("usage") && !cj["usage"].is_null()) ++usage_chunks;
      }
      check(seen_indices.size() == 3 && seen_indices.count(0) && seen_indices.count(1) && seen_indices.count(2),
            "v0.4.5: chat n=3 stream tags all choice indices 0..2");
      check(usage_chunks == 1 && done_count == 1,
            "v0.4.5: chat n=3 stream emits single aggregated usage chunk and single [DONE]");
    }

    // 2a. Chat logprobs + top_logprobs (non-streaming + streaming + validation)
    {
      const std::string body = json{
          {"model", "prod-test-model"},
          {"messages", json::array({json{{"role", "user"}, {"content", "logprob check"}}})},
          {"logprobs", true},
          {"top_logprobs", 3},
          {"temperature", 0.0},
          {"max_tokens", 4},
          {"stream", false},
      }.dump();
      auto r = cli.Post("/v1/chat/completions", body, "application/json");
      check(r && r->status == 200, "v0.4.5: chat logprobs+top_logprobs returns 200");
      const json j = json::parse(r->body);
      const auto& content_lp = j["choices"][0]["logprobs"]["content"];
      check(content_lp.is_array() && content_lp.size() == 4, "v0.4.5: chat logprobs.content has 4 entries");
      for (const auto& entry : content_lp) {
        const std::string tstr = entry["token"].get<std::string>();
        const double lp = entry["logprob"].get<double>();
        check(std::isfinite(lp) && lp <= 1e-5, "v0.4.5: chat logprob is finite <= 0");
        check(entry["bytes"].is_array() && !entry["bytes"].empty(),
              "v0.4.5: chat logprob bytes is non-empty array");
        bool all_ascii = true;
        for (const auto& bv : entry["bytes"]) {
          const int bi = bv.get<int>();
          check(bi >= 0 && bi <= 255, "v0.4.5: chat logprob byte in [0, 255]");
          if (bi >= 0x80) all_ascii = false;
        }
        if (all_ascii) {
          check(entry["bytes"].size() == tstr.size(), "v0.4.5: ASCII chat logprob bytes match token length");
        }
        const auto& tops = entry["top_logprobs"];
        check(tops.is_array() && tops.size() == 3, "v0.4.5: chat top_logprobs returns exact K=3 entries");
        for (size_t k = 1; k < tops.size(); ++k) {
          check(tops[k - 1]["logprob"].get<double>() >= tops[k]["logprob"].get<double>() - 1e-6,
                "v0.4.5: chat top_logprobs sorted descending");
        }
      }

      // Streaming logprobs
      json sb = json::parse(body);
      sb["stream"] = true;
      auto sr = api.chat(sb.dump());
      check(sr.stream != nullptr, "v0.4.5: chat streaming logprobs created");
      int lp_items_streamed = 0;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!sr.stream->pop(ev, 5000, to) || ev == "[DONE]") break;
        const json cj = json::parse(ev);
        if (cj.contains("choices") && !cj["choices"].empty() && cj["choices"][0].contains("logprobs") &&
            cj["choices"][0]["logprobs"].is_object() && cj["choices"][0]["logprobs"]["content"].is_array()) {
          lp_items_streamed += static_cast<int>(cj["choices"][0]["logprobs"]["content"].size());
        }
      }
      check(lp_items_streamed == 4, "v0.4.5: chat streaming logprobs emits all 4 token logprobs");

      // Validation errors
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"top_logprobs":2})").reply.status == 400,
            "v0.4.5: top_logprobs without logprobs:true -> 400");
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21})").reply.status == 400,
            "v0.4.5: top_logprobs > 20 -> 400");
      check(api.chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":-1})").reply.status == 400,
            "v0.4.5: top_logprobs < 0 -> 400");
    }

    // 2b + 3. /v1/completions: multi-prompt string[], token-ID[], token-ID[][], n>1, echo:true, legacy logprobs
    {
      // String array x n=2 -> 4 choices
      const std::string mp_body = json{
          {"model", "prod-test-model"},
          {"prompt", json::array({"alpha", "beta"})},
          {"n", 2},
          {"seed", 7},
          {"temperature", 0.8},
          {"max_tokens", 3},
          {"stream", false},
      }.dump();
      auto r_mp = cli.Post("/v1/completions", mp_body, "application/json");
      check(r_mp && r_mp->status == 200, "v0.4.5: completions string[] x n=2 -> 200");
      const json j_mp = json::parse(r_mp->body);
      check(j_mp["choices"].size() == 4, "v0.4.5: completions string[] x n=2 returns 4 choices");
      for (int i = 0; i < 4; ++i) {
        check(j_mp["choices"][static_cast<size_t>(i)]["index"].get<int>() == i, "v0.4.5: multi-prompt choice index 0..3");
      }

      // Token-ID array & array-of-token-ID-arrays
      auto r_tid = api.completions(R"({"prompt":[65,66,67],"max_tokens":3,"stream":false})");
      check(r_tid.reply.status == 200 && json::parse(r_tid.reply.body)["choices"].size() == 1,
            "v0.4.5: completions token-ID[] returns 1 choice");
      auto r_tids = api.completions(R"({"prompt":[[65,66],[67,68]],"max_tokens":3,"stream":false})");
      check(r_tids.reply.status == 200 && json::parse(r_tids.reply.body)["choices"].size() == 2,
            "v0.4.5: completions token-ID[][] returns 2 choices");
      // Exceeding prompts * n > 32 -> 400
      json too_many = json::array();
      for (int i = 0; i < 17; ++i) too_many.push_back("x");
      check(api.completions(json{{"prompt", too_many}, {"n", 2}, {"max_tokens", 2}}.dump()).reply.status == 400,
            "v0.4.5: completions prompts.size() * n > 32 -> 400");

      // echo: true + legacy logprobs: 3 (non-streaming)
      const std::string echo_body = json{
          {"model", "prod-test-model"},
          {"prompt", "ABC"},
          {"echo", true},
          {"logprobs", 3},
          {"max_tokens", 3},
          {"temperature", 0.0},
          {"stream", false},
      }.dump();
      auto r_echo = cli.Post("/v1/completions", echo_body, "application/json");
      check(r_echo && r_echo->status == 200, "v0.4.5: completions echo+logprobs -> 200");
      const json j_echo = json::parse(r_echo->body);
      const std::string full_txt = j_echo["choices"][0]["text"].get<std::string>();
      check(full_txt.rfind("ABC", 0) == 0 && full_txt.size() > 3, "v0.4.5: completions echo prepends prompt text");
      const auto& klp = j_echo["choices"][0]["logprobs"];
      check(klp["tokens"].size() == 6 && klp["token_logprobs"].size() == 6 &&
                klp["top_logprobs"].size() == 6 && klp["text_offset"].size() == 6,
            "v0.4.5: completions echo+logprobs aligns 3 prompt + 3 gen entries");
      check(klp["token_logprobs"][0].is_null() && klp["top_logprobs"][0].is_null() &&
                klp["text_offset"][0].get<int>() == 0,
            "v0.4.5: completions echo prompt tokens have null logprob and offset 0");
      check(klp["token_logprobs"][3].is_number() && klp["top_logprobs"][3].is_object() &&
                klp["top_logprobs"][3].size() == 3 && klp["text_offset"][3].get<int>() == 3,
            "v0.4.5: completions generated tokens have finite logprob, top-3 map, and aligned text_offset");

      // echo: true streaming
      json echo_s = json::parse(echo_body);
      echo_s["stream"] = true;
      auto es = api.completions(echo_s.dump());
      check(es.stream != nullptr, "v0.4.5: completions echo stream created");
      std::string combined_stream_txt;
      for (;;) {
        std::string ev;
        bool to = false;
        if (!es.stream->pop(ev, 5000, to) || ev == "[DONE]") break;
        const json cj = json::parse(ev);
        if (cj.contains("choices") && !cj["choices"].empty() && cj["choices"][0].contains("text")) {
          combined_stream_txt += cj["choices"][0]["text"].get<std::string>();
        }
      }
      check(combined_stream_txt.rfind("ABC", 0) == 0 && combined_stream_txt.size() > 3,
            "v0.4.5: completions streaming echo emits prompt prefix first");

      // Legacy completions logprobs range check
      check(api.completions(R"({"prompt":"hi","logprobs":6,"max_tokens":2})").reply.status == 400,
            "v0.4.5: completions logprobs > 5 -> 400");
    }

    // 2c. Ollama /api/chat and /api/generate logprobs + top_logprobs
    {
      auto oc = vx::serve::ollama_chat(
          api, R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"logprobs":true,"top_logprobs":2,"options":{"num_predict":3,"temperature":0}})",
          "prod-test-model");
      check(oc.reply.status == 200, "v0.4.5: ollama /api/chat logprobs -> 200");
      const json ocj = json::parse(oc.reply.body);
      check(ocj.contains("logprobs") && ocj["logprobs"].is_array() && ocj["logprobs"].size() == 3 &&
                ocj["logprobs"][0]["top_logprobs"].size() == 2,
            "v0.4.5: ollama /api/chat returns logprobs with top_logprobs");

      auto og = vx::serve::ollama_generate(
          api, R"({"prompt":"hi","stream":false,"logprobs":true,"top_logprobs":2,"options":{"num_predict":3,"temperature":0}})",
          "prod-test-model");
      check(og.reply.status == 200, "v0.4.5: ollama /api/generate logprobs -> 200");
      const json ogj = json::parse(og.reply.body);
      check(ogj.contains("logprobs") && ogj["logprobs"].is_array() && ogj["logprobs"].size() == 3,
            "v0.4.5: ollama /api/generate returns logprobs");
    }

    // 4a. GET /slots (over same keep-alive HTTP client)
    {
      auto rs = cli.Get("/slots");
      check(rs && rs->status == 200, "v0.4.5: GET /slots returns 200");
      const json sj = json::parse(rs->body);
      check(sj.is_array() && sj.size() == 8, "v0.4.5: GET /slots reports all 8 slots");
      check(sj[0].contains("id") && sj[0].contains("is_processing") && sj[0].contains("n_ctx") &&
                sj[0].contains("n_past") && sj[0].contains("state"),
            "v0.4.5: GET /slots items carry llama.cpp-compatible fields");
    }

    // 4b. POST /v1/embeddings (float, base64, dimensions, string[], token-ID[][]) + Ollama /api/embed & /api/embeddings
    {
      auto r_flt = cli.Post("/v1/embeddings",
                            R"({"model":"prod-test-model","input":["hello","world"],"encoding_format":"float"})",
                            "application/json");
      check(r_flt && r_flt->status == 200, "v0.4.5: POST /v1/embeddings float -> 200");
      const json jf = json::parse(r_flt->body);
      check(jf["object"] == "list" && jf["data"].size() == 2 && jf["data"][0]["embedding"].size() == 64 &&
                jf["usage"]["prompt_tokens"].get<int>() > 0,
            "v0.4.5: embeddings float returns 2 x 64-d vectors with usage");
      double norm2 = 0.0;
      for (const auto& v : jf["data"][0]["embedding"]) norm2 += v.get<double>() * v.get<double>();
      check(std::fabs(std::sqrt(norm2) - 1.0) < 1e-4, "v0.4.5: embeddings vector is L2-normalized");

      // base64 bit-exact match with float
      auto r_b64 = cli.Post("/v1/embeddings",
                            R"({"model":"prod-test-model","input":["hello","world"],"encoding_format":"base64"})",
                            "application/json");
      check(r_b64 && r_b64->status == 200, "v0.4.5: POST /v1/embeddings base64 -> 200");
      const json jb = json::parse(r_b64->body);
      const auto raw = decode_b64(jb["data"][0]["embedding"].get<std::string>());
      check(raw.size() == 64 * sizeof(float), "v0.4.5: base64 embedding decodes to 64 float32s");
      for (size_t i = 0; i < 64; ++i) {
        float fv = 0.0f;
        std::memcpy(&fv, raw.data() + i * sizeof(float), sizeof(float));
        check(std::fabs(fv - jf["data"][0]["embedding"][i].get<float>()) < 1e-6f,
              "v0.4.5: base64 IEEE-754 LE float32 matches float encoding");
      }

      // dimensions truncation + L2 re-normalization & out-of-range check
      auto r_dim = cli.Post("/v1/embeddings",
                            R"({"model":"prod-test-model","input":"hello","dimensions":16})",
                            "application/json");
      check(r_dim && r_dim->status == 200, "v0.4.5: embeddings dimensions=16 -> 200");
      const json jd = json::parse(r_dim->body);
      check(jd["data"][0]["embedding"].size() == 16, "v0.4.5: embeddings truncated to dimensions=16");
      double dnorm2 = 0.0;
      for (const auto& v : jd["data"][0]["embedding"]) dnorm2 += v.get<double>() * v.get<double>();
      check(std::fabs(std::sqrt(dnorm2) - 1.0) < 1e-4, "v0.4.5: truncated embeddings re-normalized to unit L2");
      check(api.embeddings(R"({"input":"hello","dimensions":0})").status == 400, "v0.4.5: dimensions=0 -> 400");
      check(api.embeddings(R"({"input":"hello","dimensions":999})").status == 400, "v0.4.5: dimensions>n_embd -> 400");

      // Token-ID arrays
      check(api.embeddings(R"({"input":[65,66,67]})").status == 200, "v0.4.5: embeddings token-ID[] -> 200");
      check(api.embeddings(R"({"input":[[65,66],[67,68]]})").status == 200, "v0.4.5: embeddings token-ID[][] -> 200");

      // Ollama /api/embed & /api/embeddings over HTTP
      auto r_oe = cli.Post("/api/embed", R"({"model":"prod-test-model","input":["hello","world"]})", "application/json");
      check(r_oe && r_oe->status == 200, "v0.4.5: Ollama POST /api/embed -> 200");
      const json joe = json::parse(r_oe->body);
      check(joe["embeddings"].is_array() && joe["embeddings"].size() == 2 && joe["embeddings"][0].size() == 64,
            "v0.4.5: Ollama /api/embed returns 2 x 64-d embeddings");

      auto r_oe_old = cli.Post("/api/embeddings", R"({"model":"prod-test-model","prompt":"hello"})", "application/json");
      check(r_oe_old && r_oe_old->status == 200, "v0.4.5: Ollama POST /api/embeddings -> 200");
      const json joe_old = json::parse(r_oe_old->body);
      check(joe_old["embedding"].is_array() && joe_old["embedding"].size() == 64,
            "v0.4.5: Ollama /api/embeddings returns 64-d embedding");
    }

    // 4c. POST /v1/responses (non-streaming + streaming via live HTTP Keep-Alive client)
    {
      const std::string resp_req = json{
          {"model", "prod-test-model"},
          {"instructions", "Be concise."},
          {"input", "hello responses"},
          {"max_output_tokens", 16},
          {"temperature", 0.0},
          {"metadata", {{"req_tag", "t1"}}},
      }.dump();
      auto rr = cli.Post("/v1/responses", resp_req, "application/json");
      check(rr && rr->status == 200, "v0.4.5: POST /v1/responses non-streaming -> 200");
      const json jr = json::parse(rr->body);
      check(jr["object"] == "response" && jr["status"] == "completed" &&
                jr["output"].is_array() && !jr["output"].empty() &&
                jr["output_text"].is_string() && !jr["output_text"].get<std::string>().empty() &&
                jr["usage"]["input_tokens"].get<int>() > 0 && jr["usage"]["output_tokens"].get<int>() > 0 &&
                jr["metadata"]["req_tag"] == "t1",
            "v0.4.5: /v1/responses non-streaming returns spec-compliant response object");
      // Also verify max_output_tokens truncation sets status == "incomplete"
      json inc_req = json::parse(resp_req);
      inc_req["max_output_tokens"] = 2;
      auto r_inc = cli.Post("/v1/responses", inc_req.dump(), "application/json");
      check(r_inc && r_inc->status == 200 && json::parse(r_inc->body)["status"] == "incomplete",
            "v0.4.5: /v1/responses marks length-truncated output as status=incomplete");

      json sreq = json::parse(resp_req);
      sreq["stream"] = true;
      auto rrs = cli.Post("/v1/responses", sreq.dump(), "application/json");
      check(rrs && rrs->status == 200, "v0.4.5: POST /v1/responses streaming -> 200");
      check(rrs->body.find("event: response.created") != std::string::npos &&
                rrs->body.find("event: response.output_item.added") != std::string::npos &&
                rrs->body.find("event: response.output_text.delta") != std::string::npos &&
                rrs->body.find("event: response.output_item.done") != std::string::npos &&
                rrs->body.find("event: response.completed") != std::string::npos,
            "v0.4.5: /v1/responses SSE emits created, output_item.added, output_text.delta, output_item.done, completed");
    }

    // 2d. EventQueue cancel callback + sibling cancel on slow stream disconnect
    {
      vx::serve::EventQueue eq;
      std::atomic<int> cb_fires{0};
      eq.set_cancel_callback([&]() { ++cb_fires; });
      eq.client_gone();
      eq.client_gone();
      check(cb_fires.load() == 1 && eq.gone(), "v0.4.5: EventQueue::client_gone invokes cancel callback synchronously once");
    }

    svr.stop();
    sched.stop();
  }

  // ---- 2e. Fast sibling cancel on n=3 slow stream disconnect ----
  {
    vx::serve::MockConfig slow_mc;
    slow_mc.n_vocab = tok.n_vocab();
    slow_mc.eos = {tok.data().eos};
    slow_mc.eos_after = -1;
    slow_mc.max_slots = 4;
    slow_mc.max_context = 512;
    slow_mc.max_rows = 8;
    slow_mc.window_ms = 25.0;
    auto slow_b = vx::serve::make_mock_backend(slow_mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler slow_sched(*slow_b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "slow-cancel-model";
    vx::serve::Api slow_api(slow_sched, tok, &tmpl, trie, ac);

    auto sr = slow_api.chat(R"({"messages":[{"role":"user","content":"abort me"}],"n":3,"max_tokens":100,"stream":true})");
    check(sr.stream != nullptr, "v0.4.5: slow n=3 stream started");
    const auto t0 = std::chrono::steady_clock::now();
    sr.stream->client_gone();
    // Wait briefly until scheduler drains all 3 cancelled children.
    bool drained = false;
    for (int i = 0; i < 100; ++i) {
      const auto snaps = slow_sched.slots_snapshot();
      bool any_active = false;
      for (const auto& s : snaps) {
        if (s.is_processing) any_active = true;
      }
      if (!any_active && slow_sched.stats().queued == 0) {
        drained = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(drained && elapsed_ms < 1500.0 && !slow_sched.backend_faulted(),
          "v0.4.5: client_gone() immediately cancels all n=3 sibling requests cleanly");
    slow_sched.stop();
  }

  // ---- 4d + 5: ScriptedBackend for /v1/responses tool_calls, constrained nested object/array tool_gbnf, and tools(auto)+response_format union GBNF ----
  {
    vx::serve::SchedConfig sc;
    vx::serve::ApiConfig ac;
    ac.model_id = "tool-union-model";
    ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
    vx::serve::Scheduler sched(sb, sc);
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // 4d. /v1/responses with reasoning + function_call (non-streaming + streaming)
    const json flat_tools = json::array({
        {{"type", "function"},
         {"name", "get_weather"},
         {"description", "Fetch weather"},
         {"parameters",
          {{"type", "object"},
           {"properties", {{"city", {{"type", "string"}}}}},
           {"required", json::array({"city"})}}}},
    });
    auto tc_ids = tok.encode(
        "<think>need weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n</function>\n</tool_call>",
        true);
    tc_ids.push_back(tok.data().eos);
    sb.set_script(tc_ids);
    const std::string r_tc_body = json{
        {"model", "tool-union-model"},
        {"input", "Weather in Seoul?"},
        {"tools", flat_tools},
        {"temperature", 0.0},
        {"stream", false},
    }.dump();
    auto r_tc = api.responses(r_tc_body);
    check(r_tc.reply.status == 200, "v0.4.5: /v1/responses tool call non-streaming -> 200");
    const json jtc = json::parse(r_tc.reply.body);
    bool saw_reason = false, saw_fc = false;
    for (const auto& item : jtc["output"]) {
      if (item["type"] == "reasoning") saw_reason = true;
      if (item["type"] == "function_call" && item["name"] == "get_weather") {
        const json args = json::parse(item["arguments"].get<std::string>());
        if (args["city"] == "Seoul") saw_fc = true;
      }
    }
    check(saw_reason && saw_fc, "v0.4.5: /v1/responses emits reasoning + function_call output items");

    // Streaming /v1/responses function_call_arguments.delta
    sb.set_script(tc_ids);
    json s_tc = json::parse(r_tc_body);
    s_tc["stream"] = true;
    auto rs_tc = api.responses(s_tc.dump());
    check(rs_tc.stream != nullptr, "v0.4.5: /v1/responses tool call stream created");
    std::string sse_tc;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!rs_tc.stream->pop(ev, 5000, to)) break;
      sse_tc += rs_tc.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    check(sse_tc.find("event: response.function_call_arguments.delta") != std::string::npos &&
              sse_tc.find("event: response.completed") != std::string::npos,
          "v0.4.5: /v1/responses streaming emits function_call_arguments.delta + completed");

    // 5a. Constrained nested object/array tool_gbnf (Qwen dialect)
    const json nested_tools = json::array({
        {{"type", "function"},
         {"function",
          {{"name", "book_trip"},
           {"strict", true},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"dest",
                {{"type", "object"},
                 {"properties", {{"city", {{"type", "string"}}}, {"zip", {{"type", "integer"}}}}},
                 {"required", json::array({"city", "zip"})},
                 {"additionalProperties", false}}},
               {"days",
                {{"type", "array"},
                 {"items", {{"type", "integer"}}},
                 {"minItems", 1}}}}},
             {"required", json::array({"dest", "days"})}}}}}},
    });
    const std::string qwen_gbnf = api.render_tool_gbnf(nested_tools.dump(), "book_trip", false);
    check(!qwen_gbnf.empty(), "v0.4.5: constrained nested object/array Qwen tool_gbnf compiled");
    vx::serve::GrammarSpec qgs;
    qgs.gbnf = qwen_gbnf;
    qgs.end_tokens = {tok.data().eos};
    auto qg = vx::serve::make_grammar(qgs, trie);
    check(grammar_accepts(
              tok, qg,
              "<tool_call>\n<function=book_trip>\n<parameter=dest>\n{\"city\":\"Seoul\",\"zip\":12345}\n</parameter>\n"
              "<parameter=days>\n[1,2]\n</parameter>\n</function>\n</tool_call>"),
          "v0.4.5: Qwen tool_gbnf accepts valid constrained nested object + array");
    check(!grammar_accepts(
              tok, qg,
              "<tool_call>\n<function=book_trip>\n<parameter=dest>\n{\"city\":\"Seoul\",\"zip\":\"not_int\"}\n</parameter>\n"
              "<parameter=days>\n[1,2]\n</parameter>\n</function>\n</tool_call>"),
          "v0.4.5: Qwen tool_gbnf rejects invalid field type inside nested object");
    check(!grammar_accepts(
              tok, qg,
              "<tool_call>\n<function=book_trip>\n<parameter=dest>\n{\"city\":\"Seoul\",\"zip\":12345}\n</parameter>\n"
              "<parameter=days>\n[]\n</parameter>\n</function>\n</tool_call>"),
          "v0.4.5: Qwen tool_gbnf rejects empty array when minItems=1");

    // 5b. Simultaneous tools (tool_choice=auto) + response_format union GBNF (accepts EITHER tool call OR valid JSON!)
    const json strict_rf = {
        {"type", "json_schema"},
        {"json_schema",
         {{"name", "ans"},
          {"strict", true},
          {"schema",
           {{"type", "object"},
            {"properties", {{"answer", {{"type", "integer"}}}}},
            {"required", json::array({"answer"})},
            {"additionalProperties", false}}}}},
    };
    const std::string union_gbnf = api.render_auto_tool_response_format_gbnf(nested_tools.dump(), strict_rf.dump(), true);
    check(!union_gbnf.empty() && union_gbnf.find("vxauto-tool") != std::string::npos &&
              union_gbnf.find("vxauto-rf") != std::string::npos,
          "v0.4.5: tools(auto)+response_format produces union GBNF");
    vx::serve::GrammarSpec ugs;
    ugs.gbnf = union_gbnf;
    ugs.end_tokens = {tok.data().eos};
    auto ug = vx::serve::make_grammar(ugs, trie);
    check(grammar_accepts(
              tok, ug,
              "<tool_call>\n<function=book_trip>\n<parameter=dest>\n{\"city\":\"Seoul\",\"zip\":12345}\n</parameter>\n"
              "<parameter=days>\n[1]\n</parameter>\n</function>\n</tool_call>"),
          "v0.4.5: union GBNF accepts schema-valid tool call");
    check(grammar_accepts(tok, ug, "{\"answer\":42}"),
          "v0.4.5: union GBNF accepts schema-valid response_format JSON");
    check(!grammar_accepts(tok, ug, "plain prose not allowed"),
          "v0.4.5: union GBNF rejects free prose");
    check(!grammar_accepts(tok, ug, "{\"answer\":\"wrong_type\"}"),
          "v0.4.5: union GBNF rejects invalid response_format JSON");

    // End-to-end chat with tools + tool_choice=auto + response_format=json_object
    auto auto_tc_ids = tok.encode(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBusan\n</parameter>\n</function>\n</tool_call>", true);
    auto_tc_ids.push_back(tok.data().eos);
    sb.set_script(auto_tc_ids);
    const json oai_tools = json::array({
        {{"type", "function"},
         {"function",
          {{"name", "get_weather"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"city", {{"type", "string"}}}}},
             {"required", json::array({"city"})}}}}}},
    });
    auto r_both_tc = api.chat(json{
        {"model", "tool-union-model"},
        {"messages", json::array({json{{"role", "user"}, {"content", "weather?"}}})},
        {"tools", oai_tools},
        {"tool_choice", "auto"},
        {"response_format", {{"type", "json_object"}}},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(r_both_tc.reply.status == 200 &&
              json::parse(r_both_tc.reply.body)["choices"][0]["message"]["tool_calls"].is_array() &&
              json::parse(r_both_tc.reply.body)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather",
          "v0.4.5: chat with tools(auto)+response_format allows model to invoke tool");

    auto auto_json_ids = tok.encode("{\"ok\":true}", true);
    auto_json_ids.push_back(tok.data().eos);
    sb.set_script(auto_json_ids);
    auto r_both_js = api.chat(json{
        {"model", "tool-union-model"},
        {"messages", json::array({json{{"role", "user"}, {"content", "json?"}}})},
        {"tools", oai_tools},
        {"tool_choice", "auto"},
        {"response_format", {{"type", "json_object"}}},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(r_both_js.reply.status == 200 &&
              json::parse(r_both_js.reply.body)["choices"][0]["message"]["content"] == "{\"ok\":true}",
          "v0.4.5: chat with tools(auto)+response_format also allows valid JSON answer");

    sched.stop();
  }

  // 5c. DSML dialect constrained nested object/array tool_gbnf
  {
    static constexpr const char* kDsmlTmpl =
        "{% for m in messages %}{{ m['content'] }}{% endfor %}{% if tools %}<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C"
        "function_calls>{% endif %}";
    vx::serve::VocabData vdd = make_test_vocab(kDsmlTmpl);
    vx::serve::Tokenizer tokd(std::move(vdd));
    vx::serve::ChatTemplate tmpld(kDsmlTmpl, "", "<|im_end|>");
    auto tried = make_trie(tokd);
    vx::serve::MockConfig mc;
    mc.n_vocab = tokd.n_vocab();
    mc.eos = {tokd.data().eos};
    mc.max_slots = 2;
    mc.max_context = 256;
    mc.max_rows = 4;
    auto bd = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler schedd(*bd, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "dsml-model";
    vx::serve::Api apid(schedd, tokd, &tmpld, tried, ac);

    const json dsml_tools = json::array({
        {{"type", "function"},
         {"function",
          {{"name", "cfg"},
           {"strict", true},
           {"parameters",
            {{"type", "object"},
             {"properties",
              {{"opts",
                {{"type", "object"},
                 {"properties", {{"port", {{"type", "integer"}}}}},
                 {"required", json::array({"port"})},
                 {"additionalProperties", false}}}}},
             {"required", json::array({"opts"})}}}}}},
    });
    const std::string dsml_gbnf = apid.render_tool_gbnf(dsml_tools.dump(), "cfg", false);
    check(!dsml_gbnf.empty() && dsml_gbnf.find("DSML") != std::string::npos,
          "v0.4.5: DSML constrained nested object tool_gbnf compiled");
    vx::serve::GrammarSpec dgs;
    dgs.gbnf = dsml_gbnf;
    dgs.end_tokens = {tokd.data().eos};
    auto dg = vx::serve::make_grammar(dgs, tried);
    const std::string dsml_ok =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"cfg\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"opts\" string=\"false\">{\"port\":8080}</\xEF\xBD\x9C"
        "DSML\xEF\xBD\x9C" "parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
    const std::string dsml_bad =
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"cfg\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"opts\" string=\"false\">{\"port\":\"bad\"}</\xEF\xBD\x9C"
        "DSML\xEF\xBD\x9C" "parameter>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
    check(grammar_accepts(tokd, dg, dsml_ok), "v0.4.5: DSML tool_gbnf accepts valid constrained nested object");
    check(!grammar_accepts(tokd, dg, dsml_bad), "v0.4.5: DSML tool_gbnf rejects invalid type inside nested object");
    schedd.stop();
  }

  // ---- 6: SSRF Guard Unit Tests + Vision Protocol Fixes (OpenAI / Anthropic tool_result image / Ollama show+chat) ----
  {
    auto check_v4 = [](const char* ip, bool expect_blocked) {
      sockaddr_in sa{};
      sa.sin_family = AF_INET;
      check(inet_pton(AF_INET, ip, &sa.sin_addr) == 1, "v0.4.5: valid IPv4 test literal");
      std::string reason;
      check(vx::serve::is_ssrf_blocked_ip(reinterpret_cast<const sockaddr*>(&sa), &reason) == expect_blocked, ip);
    };
    auto check_v6 = [](const char* ip, bool expect_blocked) {
      sockaddr_in6 sa{};
      sa.sin6_family = AF_INET6;
      check(inet_pton(AF_INET6, ip, &sa.sin6_addr) == 1, "v0.4.5: valid IPv6 test literal");
      std::string reason;
      check(vx::serve::is_ssrf_blocked_ip(reinterpret_cast<const sockaddr*>(&sa), &reason) == expect_blocked, ip);
    };
    for (const char* ip : {"0.0.0.0", "10.0.0.1", "100.64.0.1", "127.0.0.1", "169.254.169.254", "172.16.0.1",
                           "192.0.0.1", "192.0.2.1", "192.168.1.1", "198.18.0.1", "198.51.100.1", "203.0.113.1",
                           "224.0.0.1", "240.0.0.1", "255.255.255.255"}) {
      check_v4(ip, true);
    }
    for (const char* ip : {"8.8.8.8", "1.1.1.1", "93.184.216.34", "172.32.0.1", "100.128.0.1"}) {
      check_v4(ip, false);
    }
    for (const char* ip : {"::", "::1", "fc00::1", "fd12:3456::1", "fe80::1", "ff02::1", "::ffff:127.0.0.1",
                           "::ffff:169.254.169.254", "64:ff9b::10.0.0.1", "2001:db8::1"}) {
      check_v6(ip, true);
    }
    for (const char* ip : {"2606:4700:4700::1111", "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::8.8.8.8"}) {
      check_v6(ip, false);
    }

    // Magic-byte verification
    const uint8_t png_hdr[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    const uint8_t jpg_hdr[4] = {0xFF, 0xD8, 0xFF, 0xE0};
    const uint8_t gif_hdr[6] = {'G', 'I', 'F', '8', '9', 'a'};
    const uint8_t webp_hdr[12] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'};
    const uint8_t bmp_hdr[4] = {'B', 'M', 0x10, 0x00};
    const uint8_t html_hdr[6] = {'<', 'h', 't', 'm', 'l', '>'};
    check(vx::serve::has_valid_image_magic(png_hdr, sizeof(png_hdr)) &&
              vx::serve::has_valid_image_magic(jpg_hdr, sizeof(jpg_hdr)) &&
              vx::serve::has_valid_image_magic(gif_hdr, sizeof(gif_hdr)) &&
              vx::serve::has_valid_image_magic(webp_hdr, sizeof(webp_hdr)) &&
              vx::serve::has_valid_image_magic(bmp_hdr, sizeof(bmp_hdr)) &&
              !vx::serve::has_valid_image_magic(html_hdr, sizeof(html_hdr)) &&
              !vx::serve::has_valid_image_magic(nullptr, 0),
          "v0.4.5: has_valid_image_magic validates PNG/JPEG/GIF/WebP/BMP and rejects non-images");

    // URL validation / SSRF rejection
    std::vector<uint8_t> out_img;
    std::string img_err;
    int http_st = 0;
    check(!vx::serve::fetch_remote_image_ssrf_safe("file:///etc/passwd", 1024, out_img, img_err, &http_st) && http_st == 400,
          "v0.4.5: remote image fetcher rejects file://");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://user:pass@8.8.8.8/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "v0.4.5: remote image fetcher rejects userinfo");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://127.0.0.1:8080/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "v0.4.5: remote image fetcher blocks loopback 127.0.0.1");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://169.254.169.254/latest/meta-data", 1024, out_img, img_err, &http_st) &&
              http_st == 400,
          "v0.4.5: remote image fetcher blocks AWS metadata IP 169.254.169.254");
    check(!vx::serve::fetch_remote_image_ssrf_safe("http://[::1]/a.png", 1024, out_img, img_err, &http_st) && http_st == 400,
          "v0.4.5: remote image fetcher blocks IPv6 loopback [::1]");
    check(!vx::serve::fetch_remote_image_ssrf_safe("https://8.8.8.8/a.png", 1024, out_img, img_err, &http_st, false) && http_st == 400,
          "v0.4.5: remote image fetcher honors allow_remote=false");

    // Vision-enabled vs text-only MockBackend: OpenAI data URI, Anthropic tool_result image, Ollama /api/show + /api/chat images
    vx::serve::VocabData vdv = make_test_vocab(kTmpl);
    const int32_t img_tok_id = static_cast<int32_t>(vdv.tokens.size());
    vdv.tokens.emplace_back("<|image_pad|>");
    vdv.types.push_back(vx::serve::kTokControl);
    vx::serve::Tokenizer tokv(std::move(vdv));
    auto triev = make_trie(tokv);

    vx::serve::MockConfig mcv;
    mcv.n_vocab = tokv.n_vocab();
    mcv.eos = {tokv.data().eos};
    mcv.eos_after = 3;
    mcv.max_slots = 4;
    mcv.max_context = 512;
    mcv.max_rows = 8;
    mcv.vision = true;
    mcv.image_token_id = img_tok_id;
    mcv.image_placeholder = "<|image_pad|>";
    auto bv = vx::serve::make_mock_backend(mcv);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler schedv(*bv, sc);
    vx::serve::ApiConfig acv;
    acv.model_id = "vision-mock";
    vx::serve::Api apiv(schedv, tokv, &tmpl, triev, acv);

    check(apiv.supports_vision(), "v0.4.5: vision mock reports supports_vision()==true");
    // OpenAI data URI -> 200, SSRF URL -> 400
    auto r_v_oai = apiv.chat(json{
        {"model", "vision-mock"},
        {"messages", json::array({json{
            {"role", "user"},
            {"content", json::array({
                {{"type", "text"}, {"text", "describe"}},
                {{"type", "image_url"}, {"image_url", {{"url", kPng1x1DataUri}}}},
            })}}})},
        {"max_tokens", 3},
        {"stream", false},
    }.dump());
    check(r_v_oai.reply.status == 200, "v0.4.5: OpenAI chat accepts valid data:image/png;base64 on vision backend");

    auto r_v_ssrf = apiv.chat(json{
        {"model", "vision-mock"},
        {"messages", json::array({json{
            {"role", "user"},
            {"content", json::array({
                {{"type", "image_url"}, {"image_url", {{"url", "http://127.0.0.1/secret.png"}}}},
            })}}})},
        {"max_tokens", 3},
        {"stream", false},
    }.dump());
    check(r_v_ssrf.reply.status == 400, "v0.4.5: OpenAI chat rejects SSRF image_url with 400");

    // Anthropic tool_result image block -> 200 when vision=true
    const std::string anth_tr_img = json{
        {"model", "vision-mock"},
        {"max_tokens", 3},
        {"messages", json::array({
            {{"role", "user"}, {"content", "take screenshot"}},
            {{"role", "assistant"},
             {"content", json::array({{{"type", "tool_use"}, {"id", "tu_1"}, {"name", "snap"}, {"input", json::object()}}})}},
            {{"role", "user"},
             {"content", json::array({{
                 {"type", "tool_result"},
                 {"tool_use_id", "tu_1"},
                 {"content", json::array({
                     {{"type", "text"}, {"text", "captured"}},
                     {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", kPng1x1B64}}}},
                 })},
             }})}},
        })},
        {"stream", false},
    }.dump();
    auto r_anth_v = vx::serve::anthropic_messages(apiv, anth_tr_img, "vision-mock");
    check(r_anth_v.reply.status == 200, "v0.4.5: Anthropic tool_result image block accepted on vision backend");

    // Ollama /api/show includes "vision" when vision=true, omits when false; /api/chat accepts images when vision=true
    const json show_v = json::parse(vx::serve::ollama_show("vision-mock", apiv.model_meta(), true).body);
    const json show_nv = json::parse(vx::serve::ollama_show("text-mock", apiv.model_meta(), false).body);
    auto has_cap = [](const json& j, const char* cap) {
      if (!j.contains("capabilities") || !j["capabilities"].is_array()) return false;
      for (const auto& c : j["capabilities"]) if (c == cap) return true;
      return false;
    };
    check(has_cap(show_v, "vision") && !has_cap(show_nv, "vision"),
          "v0.4.5: Ollama /api/show advertises 'vision' capability iff backend supports vision");
    auto r_oll_v = vx::serve::ollama_chat(
        apiv,
        json{{"messages", json::array({{{"role", "user"}, {"content", "see"}, {"images", json::array({kPng1x1B64})}}})},
             {"stream", false},
             {"options", {{"num_predict", 3}}}}.dump(),
        "vision-mock");
    check(r_oll_v.reply.status == 200, "v0.4.5: Ollama /api/chat images accepted on vision backend");

    // Text-only backend must still reject Anthropic tool_result image block with 400
    mcv.vision = false;
    auto bnv = vx::serve::make_mock_backend(mcv);
    vx::serve::Scheduler schednv(*bnv, sc);
    vx::serve::Api apinv(schednv, tokv, &tmpl, triev, acv);
    check(vx::serve::anthropic_messages(apinv, anth_tr_img, "text-mock").reply.status == 400,
          "v0.4.5: Anthropic tool_result image block rejected with 400 on text-only backend");

    schednv.stop();
    schedv.stop();
  }

  // ---- 7: Split GGUF (case-insensitive, 4..6 digit shard indices, split.no/split.count) + Unicode UTF-8 Paths + vx bench CLI ----
  {
    namespace fs = std::filesystem;
    const std::string uni_name = std::string("vx_v045_utf8_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8_\xE3\x82\xAD\xE3\x83\xA3\xE3\x83\x83\xE3\x82\xB7\xE3\x83\xA5_") +
                                 std::to_string(vx::platform::now_ns());
    const fs::path uni_dir = fs::temp_directory_path() / vx::platform::utf8_path(uni_name);
    std::error_code ec;
    fs::create_directories(uni_dir, ec);
    check(!ec && fs::exists(uni_dir, ec), "v0.4.5: created non-ASCII Unicode temp dir");

    // Helper: write a minimal valid GGUF v3 file with optional split.no / split.count KV metadata and 0 tensors.
    auto write_min_gguf = [](const fs::path& p, int split_no, int split_count) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      check(static_cast<bool>(f), "v0.4.5: open synthetic GGUF shard for write");
      auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
      auto put_str = [&](std::string_view s) {
        put_u64(static_cast<uint64_t>(s.size()));
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      put_u32(0x46554747u);  // "GGUF"
      put_u32(3u);           // version 3
      put_u64(0u);           // n_tensors
      uint64_t n_kv = 0;
      if (split_no >= 0) ++n_kv;
      if (split_count >= 0) ++n_kv;
      put_u64(n_kv);
      if (split_no >= 0) {
        put_str("split.no");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(static_cast<uint16_t>(split_no));
      }
      if (split_count >= 0) {
        put_str("split.count");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(static_cast<uint16_t>(split_count));
      }
      f.flush();
      check(static_cast<bool>(f), "v0.4.5: flushed synthetic GGUF shard");
    };

    // 7a. 4-digit uppercase .GGUF + -OF- with valid split.no/split.count
    {
      const fs::path s1 = uni_dir / vx::platform::utf8_path("demo-0001-OF-0002.GGUF");
      const fs::path s2 = uni_dir / vx::platform::utf8_path("demo-0002-OF-0002.GGUF");
      write_min_gguf(s1, 0, 2);
      write_min_gguf(s2, 1, 2);
      auto mf = vx::gguf::ModelFiles::open(s2);  // open from 2nd shard too
      check(mf.shards().size() == 2, "v0.4.5: split GGUF opens 4-digit uppercase .GGUF shards with valid split metadata");
    }
    // 7b. 6-digit split shards
    {
      const fs::path s1 = uni_dir / vx::platform::utf8_path("six-000001-of-000002.gguf");
      const fs::path s2 = uni_dir / vx::platform::utf8_path("six-000002-of-000002.gguf");
      write_min_gguf(s1, 0, 2);
      write_min_gguf(s2, 1, 2);
      auto mf = vx::gguf::ModelFiles::open(s1);
      check(mf.shards().size() == 2, "v0.4.5: split GGUF opens 6-digit shards");
    }
    // 7c. Mismatched split.count / split.no must throw
    {
      const fs::path b1 = uni_dir / vx::platform::utf8_path("badcnt-00001-of-00002.gguf");
      const fs::path b2 = uni_dir / vx::platform::utf8_path("badcnt-00002-of-00002.gguf");
      write_min_gguf(b1, 0, 3);
      write_min_gguf(b2, 1, 3);
      bool threw_cnt = false;
      try { (void)vx::gguf::ModelFiles::open(b1); } catch (const std::exception&) { threw_cnt = true; }
      check(threw_cnt, "v0.4.5: split GGUF rejects mismatched split.count metadata");

      const fs::path n1 = uni_dir / vx::platform::utf8_path("badno-00001-of-00002.gguf");
      const fs::path n2 = uni_dir / vx::platform::utf8_path("badno-00002-of-00002.gguf");
      write_min_gguf(n1, 0, 2);
      write_min_gguf(n2, 0, 2);  // wrong split.no (should be 1)
      bool threw_no = false;
      try { (void)vx::gguf::ModelFiles::open(n1); } catch (const std::exception&) { threw_no = true; }
      check(threw_no, "v0.4.5: split GGUF rejects mismatched split.no metadata");
    }

    // 7d. PrefixDiskCache UTF-8 round-trip inside Unicode temp directory
    {
      const std::string cache_dir_u8 = vx::platform::path_to_utf8(uni_dir / vx::platform::utf8_path("pfx_cache"));
      vx::serve::PrefixDiskCache dc(cache_dir_u8, 16ULL << 20);
      const std::vector<int32_t> ptoks = {10, 20, 30, 40};
      const std::vector<float> plogits = {0.1f, -0.2f, 0.3f};
      const std::vector<uint8_t> pblob = {1, 2, 3, 4, 5, 6, 7, 8};
      const uint64_t chash = 0xCAFEBABE12345678ULL;
      const std::string saved_path = dc.save(chash, ptoks, vx::serve::PrefillPath::Auto, plogits, false, pblob);
      check(!saved_path.empty(), "v0.4.5: PrefixDiskCache saves inside non-ASCII UTF-8 directory");
      const auto entries = dc.scan(chash);
      check(entries.size() == 1 && entries[0].tokens == ptoks, "v0.4.5: PrefixDiskCache scans non-ASCII UTF-8 directory");
      std::vector<uint8_t> loaded;
      check(dc.load_blob(entries[0].path, chash, entries[0].token_hash, loaded) && loaded == pblob,
            "v0.4.5: PrefixDiskCache load_blob round-trips inside non-ASCII UTF-8 directory");
    }

    // 7e. vx bench auto-concurrency from multi-item JSON set + mock fail-fast for --lora / --kv
    {
      auto run_bench_args = [](std::vector<std::string> args) -> int {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& s : args) argv.push_back(s.data());
        return vx::serve::command("bench", static_cast<int>(argv.size()), argv.data(), nullptr);
      };
      const fs::path set3 = uni_dir / vx::platform::utf8_path("set_c3.json");
      const fs::path out3 = uni_dir / vx::platform::utf8_path("out_c3.json");
      {
        std::ofstream sf(set3);
        sf << R"([{"id":"a","p":"hello 1"},{"id":"b","p":"hello 2"},{"id":"c","p":"hello 3"}])";
      }
      check(run_bench_args({"vx", "bench", "--backend", "mock", "--set", vx::platform::path_to_utf8(set3),
                            "--max-tokens", "2", "--out", vx::platform::path_to_utf8(out3)}) == 0,
            "v0.4.5: vx bench with 3-item set file without --n succeeds");
      {
        std::ifstream rf(out3);
        const json rj = json::parse(rf);
        bool saw_n3 = false;
        for (const auto& run : rj["runs"]) {
          if (run.contains("n") && run["n"].get<int>() == 3) saw_n3 = true;
        }
        check(saw_n3, "v0.4.5: vx bench auto-includes items.size() (n=3) when --n omitted");
      }
      check(run_bench_args({"vx", "bench", "--backend", "mock", "--lora", "dummy.gguf", "--n", "1", "--max-tokens", "2"}) != 0,
            "v0.4.5: vx bench --backend mock fails fast on unsupported --lora");
      check(run_bench_args({"vx", "bench", "--backend", "mock", "--kv", "f16", "--n", "1", "--max-tokens", "2"}) != 0,
            "v0.4.5: vx bench --backend mock fails fast on unsupported --kv");
    }

    fs::remove_all(uni_dir, ec);
  }
}

void test_v045_codex_r1_regressions() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{% if message['reasoning_content'] is defined and message['reasoning_content'] %}<think>{{ message['reasoning_content'] }}</think>{% endif %}"
      "{{ message['content'] }}"
      "{% if message['tool_calls'] is defined and message['tool_calls'] %}"
      "{% for tc in message['tool_calls'] %}<tool_call>{{ tc['function']['name'] }}</tool_call>{% endfor %}"
      "{% endif %}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  // ---- P0-1: execute_embed_on_thread() drain_lanes() DeviceFaultError must NOT terminate process ----
  {
    struct FaultyAsyncEmbedBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      mutable std::mutex mu;
      std::condition_variable cv;
      std::array<bool, 4> used{};
      std::array<int, 4> pos{};
      std::array<bool, 2> lane_active{};
      std::atomic<int> launched_lanes{0};
      std::atomic<bool> inject_fault_on_wait{false};
      std::atomic<bool> fault_thrown{false};
      vx::serve::BackendStats st{};

      explicit FaultyAsyncEmbedBackend(int32_t n_vocab, int32_t eos_id) {
        bi.name = "faulty-async-embed-mock";
        bi.n_vocab = n_vocab;
        bi.eos = {eos_id};
        bi.max_slots = 4;
        bi.max_context = 256;
        bi.max_rows = 8;
        bi.embeddings = true;
        bi.n_embd = 16;
        bi.mode = "default";
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int max_lanes() const override { return 2; }
      int open() override {
        std::lock_guard lk(mu);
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
        std::lock_guard lk(mu);
        if (slot >= 0 && slot < 4) {
          used[static_cast<size_t>(slot)] = false;
          pos[static_cast<size_t>(slot)] = 0;
        }
      }
      int position(int slot) const override {
        std::lock_guard lk(mu);
        return (slot >= 0 && slot < 4) ? pos[static_cast<size_t>(slot)] : 0;
      }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        std::lock_guard lk(mu);
        for (auto& it : items) {
          pos[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), -5.0f);
            it.logits[65] = 10.0f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) it.out = {65};
      }
      void decode_launch(int lane, std::vector<vx::serve::DecodeItem>& items) override {
        {
          std::lock_guard lk(mu);
          lane_active[static_cast<size_t>(lane)] = true;
        }
        for (auto& it : items) it.out = {65};
        launched_lanes.fetch_add(1, std::memory_order_acq_rel);
        cv.notify_all();
      }
      void decode_wait(int lane) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        {
          std::lock_guard lk(mu);
          lane_active[static_cast<size_t>(lane)] = false;
        }
        if (inject_fault_on_wait.load(std::memory_order_acquire)) {
          fault_thrown.store(true, std::memory_order_release);
          vx::fail_device(-1, "injected decode_wait DeviceFaultError during embed drain");
        }
      }
      bool compute_embedding(const std::vector<int32_t>&, std::vector<float>& out_vec, std::string&) override {
        out_vec.assign(16, 0.25f);
        return true;
      }
      vx::serve::BackendStats stats() const override { return st; }
    };

    FaultyAsyncEmbedBackend fb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.stagger = 1;  // force 2 staggered async PP lanes
    sc.async_overlap = false;
    vx::serve::Scheduler sched(fb, sc);

    struct RecSink final : vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      vx::serve::Finish fin = vx::serve::Finish::None;
      vx::serve::Usage usage{};
      std::string err;
      bool on_tokens(const int32_t*, size_t) override { return true; }
      void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string& e) override {
        {
          std::lock_guard lk(mu);
          fin = f;
          usage = u;
          err = e;
          done = true;
        }
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      bool wait_ms(int ms) {
        std::unique_lock lk(mu);
        return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done; });
      }
    };

    auto s1 = std::make_shared<RecSink>();
    auto s2 = std::make_shared<RecSink>();
    vx::serve::GenRequest g1, g2;
    g1.prompt = {65, 66, 67, 68};
    g1.max_tokens = 200;
    g1.sink = s1;
    g2.prompt = {69, 70, 71, 72};
    g2.max_tokens = 200;
    g2.sink = s2;
    sched.submit(g1);
    sched.submit(g2);

    // Wait until both staggered lanes have been launched (2 active decodes, 2 free slots remain).
    {
      std::unique_lock lk(fb.mu);
      fb.cv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return fb.launched_lanes.load() >= 2; });
    }
    check(fb.launched_lanes.load() >= 2, "R1 P0-1: 2 async PP lanes launched before embed");

    fb.inject_fault_on_wait.store(true, std::memory_order_release);
    std::vector<float> emb_vec;
    std::string emb_err;
    const bool emb_ok = sched.embed({65, 66}, emb_vec, emb_err);
    check(!emb_ok && !emb_err.empty(), "R1 P0-1: embed fails cleanly without hanging or terminating on DeviceFaultError");
    check(fb.fault_thrown.load() && sched.backend_faulted(),
          "R1 P0-1: injected decode_wait DeviceFaultError latched backend_faulted");
    check(s1->wait_ms(2000) && s1->fin == vx::serve::Finish::Error && s1->usage.error_status == 503,
          "R1 P0-1: in-flight decode request 1 finished with 503 Error");
    check(s2->wait_ms(2000) && s2->fin == vx::serve::Finish::Error && s2->usage.error_status == 503,
          "R1 P0-1: in-flight decode request 2 finished with 503 Error");
    sched.stop();
  }

  // ---- P1-2: EventQueue overflow inside ApiSink::on_done() must NEVER deadlock (n=1 and n>1, sync stop path) ----
  {
    ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.async_overlap = false;
    vx::serve::Scheduler sched(sb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "ovf-test";
    // With script={eos}, 0 content chunks are emitted: ONLY the initial role chunk (~199B) is pushed in ctor,
    // fitting cleanly under 260B, and then the terminal finish_reason chunk (~170B) inside ApiSink::on_done()
    // pushes total > 260B -> guaranteed overflow RIGHT INSIDE ApiSink::on_done()!
    ac.stream_queue_max_bytes = 260;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // n=1 with stop sequence (sync delivery on scheduler thread!) overflowing on terminal finish chunk
    sb.set_script({tok.data().eos});
    auto r1 = api.chat(R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stop":"ZZZ","max_tokens":4,"temperature":0})");
    check(r1.stream != nullptr, "R1 P1-2: n=1 small-queue stream created");
    bool drained1 = false;
    for (int i = 0; i < 200; ++i) {
      if (sched.stats().active == 0 && sched.stats().queued == 0 && r1.stream->overflowed()) {
        drained1 = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(drained1 && r1.stream->overflowed(),
          "R1 P1-2: n=1 EventQueue overflow on terminal finish event completes without deadlock");

    // n=2 with stop sequence: 2 initial role chunks (~398B) fit under 460B; first terminal chunk in on_done() overflows!
    ac.stream_queue_max_bytes = 460;
    vx::serve::Api api2(sched, tok, &tmpl, trie, ac);
    sb.set_script({tok.data().eos});
    auto r2 = api2.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":2,"stream":true,"stop":"ZZZ","max_tokens":4,"temperature":0})");
    check(r2.stream != nullptr, "R1 P1-2: n=2 small-queue stream created");
    bool drained2 = false;
    for (int i = 0; i < 200; ++i) {
      if (sched.stats().active == 0 && sched.stats().queued == 0 && r2.stream->overflowed()) {
        drained2 = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(drained2 && r2.stream->overflowed(),
          "R1 P1-2: n=2 EventQueue overflow on terminal finish event completes without deadlock");

    // n=2 Finish::Error branch inside on_done() overflowing EventQueue:
    // 2 role chunks (~398B) + 2 first-token chunks from prefill (~366B) = ~764B fit under 820B,
    // then decode() throws RequestError (throw_resource_once) and ApiSink::on_done(Finish::Error) overflows 820B!
    ac.stream_queue_max_bytes = 820;
    vx::serve::Api api_err(sched, tok, &tmpl, trie, ac);
    sb.set_script({65, 66, tok.data().eos});
    sb.throw_resource_once = true;
    auto r_err = api_err.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":2,"stream":true,"stop":"ZZZ","max_tokens":4,"temperature":0})");
    check(r_err.stream != nullptr, "R1 P1-2: n=2 error-branch small-queue stream created");
    bool drained_err = false;
    for (int i = 0; i < 200; ++i) {
      if (sched.stats().active == 0 && sched.stats().queued == 0 && r_err.stream->overflowed()) {
        drained_err = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(drained_err && r_err.stream->overflowed() && !sb.throw_resource_once,
          "R1 P1-2: n=2 EventQueue overflow on terminal error event completes without deadlock");

    // Verify scheduler is still responsive and normal n=2 stream preserves strict ordering (finish chunks -> usage -> [DONE])
    vx::serve::ApiConfig ac_ok;
    ac_ok.model_id = "ord-test";
    vx::serve::Api api_ok(sched, tok, &tmpl, trie, ac_ok);
    sb.set_script({65, 66, tok.data().eos});
    auto r_ord = api_ok.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":2,"stream":true,"stream_options":{"include_usage":true},"max_tokens":4,"temperature":0})");
    check(r_ord.stream != nullptr, "R1 P1-2: post-overflow n=2 stream starts cleanly");
    std::vector<std::string> evs;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!r_ord.stream->pop(ev, 2000, to)) break;
      evs.push_back(ev);
      if (ev == "[DONE]") break;
    }
    check(evs.size() >= 4 && evs.back() == "[DONE]", "R1 P1-2: [DONE] is strictly last event");
    const json usage_ev = json::parse(evs[evs.size() - 2]);
    check(usage_ev.contains("usage") && usage_ev["choices"].empty(),
          "R1 P1-2: usage chunk arrives strictly before [DONE]");
    int fin_chunks_before_usage = 0;
    for (size_t i = 0; i + 2 < evs.size(); ++i) {
      const json cj = json::parse(evs[i]);
      if (cj["choices"].is_array() && !cj["choices"].empty() && !cj["choices"][0]["finish_reason"].is_null()) {
        ++fin_chunks_before_usage;
      }
    }
    check(fin_chunks_before_usage == 2, "R1 P1-2: both choice finish chunks arrive strictly before usage and [DONE]");
    sched.stop();
  }

  // ---- P1-3: Host-RAM prefix backend (prefix_in_ram()==true) respects --prefix-cache-ram L2 cap & eviction ----
  {
    struct HostPrefixBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      mutable std::mutex mu;
      std::array<bool, 4> used{};
      std::array<std::vector<int32_t>, 4> ctx{};
      std::map<vx::serve::PrefixId, std::vector<int32_t>> host_snaps;
      vx::serve::PrefixId next_pid = 1;
      uint64_t bytes_per_tok = 65536;
      uint64_t peak_host_bytes = 0;
      vx::serve::BackendStats st{};

      HostPrefixBackend(int32_t n_vocab, int32_t eos_id, bool declare_ram_flag, uint64_t bpt)
          : bytes_per_tok(bpt) {
        bi.name = "mistral5-host-prefix-mock";
        bi.n_vocab = n_vocab;
        bi.eos = {eos_id};
        bi.max_slots = 4;
        bi.max_context = 512;
        bi.max_rows = 8;
        bi.snapshots = true;
        bi.radix_cache = true;
        bi.radix_prefixes_in_ram = declare_ram_flag;
        bi.kv_bytes_per_token = declare_ram_flag ? bpt : 0ULL;
        bi.snapshot_bytes = 0;
        bi.mode = "default";
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override {
        std::lock_guard lk(mu);
        for (int i = 0; i < 4; ++i) {
          if (!used[static_cast<size_t>(i)]) {
            used[static_cast<size_t>(i)] = true;
            ctx[static_cast<size_t>(i)].clear();
            return i;
          }
        }
        return -1;
      }
      void close(int slot) override {
        std::lock_guard lk(mu);
        if (slot >= 0 && slot < 4) {
          used[static_cast<size_t>(slot)] = false;
          ctx[static_cast<size_t>(slot)].clear();
        }
      }
      int position(int slot) const override {
        std::lock_guard lk(mu);
        return (slot >= 0 && slot < 4) ? static_cast<int>(ctx[static_cast<size_t>(slot)].size()) : 0;
      }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        std::lock_guard lk(mu);
        for (auto& it : items) {
          auto& c = ctx[static_cast<size_t>(it.slot)];
          c.insert(c.end(), it.tokens.begin(), it.tokens.end());
          st.prefill_tokens += it.tokens.size();
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), -5.0f);
            it.logits[bi.eos[0]] = 10.0f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) it.out = {bi.eos[0]};
      }
      vx::serve::PrefixId save_prefix(int slot) override {
        std::lock_guard lk(mu);
        const auto& c = ctx[static_cast<size_t>(slot)];
        if (c.empty()) return -1;
        const vx::serve::PrefixId pid = next_pid++;
        host_snaps[pid] = c;
        uint64_t tot = 0;
        for (const auto& [_, v] : host_snaps) tot += static_cast<uint64_t>(v.size()) * bytes_per_tok;
        if (tot > peak_host_bytes) peak_host_bytes = tot;
        return pid;
      }
      bool restore_prefix(vx::serve::PrefixId id, int slot) override {
        std::lock_guard lk(mu);
        auto it = host_snaps.find(id);
        if (it == host_snaps.end()) return false;
        ctx[static_cast<size_t>(slot)] = it->second;
        return true;
      }
      void drop_prefix(vx::serve::PrefixId id) override {
        std::lock_guard lk(mu);
        host_snaps.erase(id);
      }
      int prefix_position(vx::serve::PrefixId id) const override {
        std::lock_guard lk(mu);
        auto it = host_snaps.find(id);
        return it == host_snaps.end() ? -1 : static_cast<int>(it->second.size());
      }
      uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
        std::lock_guard lk(mu);
        if (id >= 0) {
          auto it = host_snaps.find(id);
          return it == host_snaps.end() ? 0ULL : static_cast<uint64_t>(it->second.size()) * bytes_per_tok;
        }
        uint64_t tot = 0;
        for (const auto& [_, v] : host_snaps) tot += static_cast<uint64_t>(v.size()) * bytes_per_tok;
        return tot;
      }
      bool prefix_in_ram(vx::serve::PrefixId id) const override {
        std::lock_guard lk(mu);
        return host_snaps.count(id) > 0;
      }
      vx::serve::BackendStats stats() const override { return st; }
    };

    auto run_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt) -> vx::serve::Usage {
      struct WaitSink final : vx::serve::Sink {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        vx::serve::Usage u{};
        bool on_tokens(const int32_t*, size_t) override { return true; }
        void on_done(vx::serve::Finish, const vx::serve::Usage& us, const std::string&) override {
          {
            std::lock_guard lk(mu);
            u = us;
            done = true;
          }
          cv.notify_all();
        }
        bool cancelled() const override { return false; }
      };
      auto sk = std::make_shared<WaitSink>();
      vx::serve::GenRequest g;
      g.prompt = prompt;
      g.max_tokens = 1;
      g.reuse = true;
      g.sink = sk;
      sched.submit(g);
      std::unique_lock lk(sk->mu);
      check(sk->cv.wait_for(lk, std::chrono::milliseconds(3000), [&] { return sk->done; }),
            "R1 P1-3: request completed");
      return sk->u;
    };

    // Case A: Mistral 5-like backend (radix_prefixes_in_ram=true, kv_bytes_per_token=64KiB, --prefix-cache-ram 1 --snapshots 0 --park 0)
    HostPrefixBackend hb(tok.n_vocab(), tok.data().eos, /*declare_ram_flag=*/true, 65536ULL);
    vx::serve::SchedConfig sc;
    sc.hicache_ram_mb = 1;  // 1 MiB cap
    sc.max_snapshots = 0;
    sc.park_slots = 0;
    sc.min_reuse_tokens = 4;
    vx::serve::Scheduler sched(hb, sc);

    // 24 tokens * 64 KiB = 1.5 MiB > 1 MiB cap -> must be rejected BEFORE save_prefix()!
    std::vector<int32_t> big_prompt(24, 65);
    (void)run_one(sched, big_prompt);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    check(hb.prefix_host_bytes() == 0 && hb.peak_host_bytes == 0,
          "R1 P1-3: oversized host-RAM prefix (>1 MiB) rejected before allocation");
    check(sched.stats().radix_l2_nodes == 0 && sched.stats().radix_nodes == 0,
          "R1 P1-3: oversized host-RAM prefix not registered in L1 or L2");

    // 10 tokens * 64 KiB = 640 KiB <= 1 MiB -> registered as L2 RAM (NOT L1!)
    std::vector<int32_t> pA = {65, 66, 67, 68, 69, 70, 71, 72, 73, 74};
    (void)run_one(sched, pA);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto stA = sched.stats();
    check(stA.radix_l2_nodes == 1 && stA.radix_nodes == 1 && hb.prefix_host_bytes() == 10ULL * 65536ULL,
          "R1 P1-3: host-RAM prefix accounted as L2 node (radix_l2_nodes==1, L1==0)");

    // Re-submit pA -> L2 radix hit!
    const auto uA2 = run_one(sched, pA);
    check(uA2.reused == 10 && sched.stats().radix_l2_hits >= 1,
          "R1 P1-3: host-RAM L2 prefix cache hit accounted in radix_l2_hits");

    // Distinct 10-token prompt pB (640 KiB): 640 + 640 = 1280 KiB > 1 MiB -> evicts pA BEFORE saving pB!
    std::vector<int32_t> pB = {80, 81, 82, 83, 84, 85, 86, 87, 88, 89};
    (void)run_one(sched, pB);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto stB = sched.stats();
    check(stB.radix_l2_nodes == 1 && hb.prefix_host_bytes() <= (1ULL << 20) && hb.peak_host_bytes <= (1ULL << 20),
          "R1 P1-3: L2 RAM eviction enforces 1 MiB cap with zero transient spike");
    sched.stop();

    // Case B: Post-save prefix_in_ram() guard even if backend leaves radix_prefixes_in_ram=false
    HostPrefixBackend hb2(tok.n_vocab(), tok.data().eos, /*declare_ram_flag=*/false, 65536ULL);
    vx::serve::Scheduler sched2(hb2, sc);
    (void)run_one(sched2, big_prompt);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    check(hb2.prefix_host_bytes() == 0 && sched2.stats().radix_l2_nodes == 0 && sched2.stats().radix_nodes == 0,
          "R1 P1-3: post-save prefix_in_ram() drops single host-RAM entry exceeding 1 MiB cap");
    sched2.stop();
  }

  // ---- P1-4 & P2: Canonical Mistral 5 KV mode aliases + auto_bench_default_slots ----
  {
    auto expect_ok = [](const std::string& kind, bool is_m5, const std::string& kv) {
      bool threw = false;
      try {
        vx::serve::validate_backend_kv_and_lora(kind, is_m5, kv, false);
      } catch (const std::exception&) {
        threw = true;
      }
      check(!threw, ("R1 P1-4: expected supported --kv " + kv).c_str());
    };
    auto expect_fail = [](const std::string& kind, bool is_m5, const std::string& kv) {
      bool threw = false;
      try {
        vx::serve::validate_backend_kv_and_lora(kind, is_m5, kv, false);
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, ("R1 P1-4: expected rejected --kv " + kv).c_str());
    };
    for (const char* kv : {"", "auto", "AUTO", "f16", "fp16", "kv_fp16", "kv-fp16", "KV_FP16",
                           "f32", "fp32", "exact", "EXACT", "i8", "int8", "q8", "kv_int8", "kv-int8",
                           "k16v8", "f16i8", "kv_k16v8", "kv-k16v8"}) {
      expect_ok("gpu", /*is_mistral5=*/true, kv);
    }
    for (const char* kv : {"q4", "nvfp4", "k32", "k8v4", "unknown_kv"}) {
      expect_fail("gpu", /*is_mistral5=*/true, kv);
    }
    expect_ok("gpu", /*is_mistral5=*/false, "q4");
    expect_ok("mock", false, "auto");
    expect_fail("mock", false, "exact");
    // P2: auto-bench slot default for Mistral 5 (4) vs non-Mistral5 GPU (8) vs mock (16)
    check(vx::serve::auto_bench_default_slots(true, true) == 4 &&
              vx::serve::auto_bench_default_slots(true, false) == 8 &&
              vx::serve::auto_bench_default_slots(false, false) == 16,
          "R1 P2: auto_bench_default_slots returns 4 for Mistral 5 GPU, 8 for other GPU, 16 for mock");
  }

  // ---- P1-5: Non-streaming multi-request preserves real 503 queue_full over sibling Cancel (NOT 499) ----
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 12;
    mc.max_slots = 1;
    mc.max_context = 256;
    mc.max_rows = 4;
    mc.window_ms = 25.0;
    auto mb = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.max_queue = 1;
    vx::serve::Scheduler sched(*mb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "qfull-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // Occupy the single active slot with a slow streaming request so the next request queues.
    auto hold = api.chat(R"({"messages":[{"role":"user","content":"hold slot"}],"max_tokens":12,"stream":true})");
    check(hold.stream != nullptr, "R1 P1-5: slot-holding stream started");
    for (int i = 0; i < 100 && sched.stats().active == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(sched.stats().active == 1, "R1 P1-5: single active slot occupied");

    // Non-streaming n=2: child 0 enters queue (1/1), child 1 fails with 503 queue_full -> must return 503, NOT 499!
    auto r_chat = api.chat(R"({"messages":[{"role":"user","content":"overflow"}],"n":2,"max_tokens":4,"stream":false})");
    check(r_chat.reply.status == 503 && r_chat.reply.body.find("queue_full") != std::string::npos,
          "R1 P1-5: non-streaming chat n=2 with --max-queue 1 returns 503 queue_full (not 499)");

    // Non-streaming multi-prompt /v1/completions with --max-queue 1 -> must also return 503, NOT 499!
    auto r_cmp = api.completions(R"({"prompt":["p1","p2"],"max_tokens":4,"stream":false})");
    check(r_cmp.reply.status == 503 && r_cmp.reply.body.find("queue_full") != std::string::npos,
          "R1 P1-5: non-streaming multi-prompt completions with --max-queue 1 returns 503 queue_full (not 499)");

    hold.stream->client_gone();
    sched.stop();

    // Genuine client disconnect on non-streaming n=2 MUST still return 499.
    auto mb2 = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc2;
    sc2.max_queue = 8;
    vx::serve::Scheduler sched2(*mb2, sc2);
    vx::serve::Api api2(sched2, tok, &tmpl, trie, ac);
    std::atomic<bool> disc{false};
    std::thread killer([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      disc.store(true, std::memory_order_release);
    });
    auto r_disc = api2.chat(R"({"messages":[{"role":"user","content":"disc"}],"n":2,"max_tokens":12,"stream":false})",
                            [&] { return disc.load(std::memory_order_acquire); });
    killer.join();
    check(r_disc.reply.status == 499, "R1 P1-5: genuine client disconnect on non-streaming n=2 still returns 499");
    sched2.stop();
  }

  // ---- P1-6: Explicit /v1/cancel using X-VX-Request ID cancels ALL siblings of stream:true n=3 ----
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = -1;
    mc.max_slots = 4;
    mc.max_context = 256;
    mc.max_rows = 8;
    mc.window_ms = 25.0;
    auto mb = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*mb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "cancel-grp-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    // Chat stream:true n=3 cancelled via public X-VX-Request ID while stream remains open (no client_gone)
    auto sr = api.chat(R"({"messages":[{"role":"user","content":"long stream"}],"n":3,"max_tokens":200,"stream":true})");
    check(sr.stream != nullptr && sr.request != 0, "R1 P1-6: n=3 chat stream started with public X-VX-Request ID");
    for (int i = 0; i < 100 && sched.stats().active < 3; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(sched.stats().active == 3, "R1 P1-6: all 3 chat siblings active before /v1/cancel");
    auto cr = api.cancel(json{{"request", sr.request}}.dump());
    check(cr.status == 200, "R1 P1-6: /v1/cancel returned 200");
    bool all_stopped = false;
    for (int i = 0; i < 150; ++i) {
      if (sched.stats().active == 0 && sched.stats().queued == 0) {
        all_stopped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(all_stopped, "R1 P1-6: /v1/cancel on X-VX-Request ID stopped ALL 3 chat stream siblings");
    // Drain queue to verify stream closed cleanly without hanging.
    bool stream_closed = false;
    for (int i = 0; i < 200; ++i) {
      std::string ev;
      bool to = false;
      if (!sr.stream->pop(ev, 50, to)) {
        if (!to) { stream_closed = true; break; }
      } else if (ev == "[DONE]") {
        stream_closed = true;
        break;
      }
    }
    check(stream_closed, "R1 P1-6: cancelled n=3 chat SSE queue terminated cleanly");

    // Multi-prompt /v1/completions stream cancelled via public X-VX-Request ID
    auto sc_res = api.completions(R"({"prompt":["p1","p2","p3"],"max_tokens":200,"stream":true})");
    check(sc_res.stream != nullptr && sc_res.request != 0, "R1 P1-6: multi-prompt completions stream started");
    for (int i = 0; i < 100 && sched.stats().active < 3; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(api.cancel(json{{"request", sc_res.request}}.dump()).status == 200,
          "R1 P1-6: /v1/cancel for multi-prompt completions returned 200");
    bool cmp_stopped = false;
    for (int i = 0; i < 150; ++i) {
      if (sched.stats().active == 0 && sched.stats().queued == 0) {
        cmp_stopped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(cmp_stopped, "R1 P1-6: /v1/cancel on X-VX-Request ID stopped ALL 3 multi-prompt completion siblings");
    sched.stop();
  }

  // ---- P1-7: Multi-token stop ("CD") + logprobs on "ABCDEF" (both non-streaming & streaming, chat & completions) ----
  {
    ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(sb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "stop-lp-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const std::vector<int32_t> abcdef = {65, 66, 67, 68, 69, 70, tok.data().eos};

    // 1) /v1/completions non-streaming
    sb.set_script(abcdef);
    auto c_ns = api.completions(R"({"prompt":"go","stop":"CD","logprobs":0,"max_tokens":10,"temperature":0,"stream":false})");
    check(c_ns.reply.status == 200, "R1 P1-7: completions non-stream stop+logprobs -> 200");
    const json jc_ns = json::parse(c_ns.reply.body);
    check(jc_ns["choices"][0]["text"] == "AB" && jc_ns["choices"][0]["finish_reason"] == "stop" &&
              jc_ns["choices"][0]["stop_sequence"] == "CD",
          "R1 P1-7: completions non-stream body truncated cleanly to AB");
    check(jc_ns["choices"][0]["logprobs"]["tokens"] == json::array({"A", "B"}) &&
              jc_ns["choices"][0]["logprobs"]["text_offset"] == json::array({0, 1}),
          "R1 P1-7: completions non-stream logprobs contains ONLY A, B (no C or D)");

    // 2) /v1/completions streaming
    sb.set_script(abcdef);
    auto c_st = api.completions(R"({"prompt":"go","stop":"CD","logprobs":0,"max_tokens":10,"temperature":0,"stream":true})");
    check(c_st.stream != nullptr, "R1 P1-7: completions stream stop+logprobs created");
    std::string st_text;
    std::vector<std::string> st_lp_toks;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!c_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch.contains("text") && ch["text"].is_string()) st_text += ch["text"].get<std::string>();
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["tokens"].is_array()) {
          for (const auto& tk : ch["logprobs"]["tokens"]) st_lp_toks.push_back(tk.get<std::string>());
        }
      }
    }
    check(st_text == "AB", "R1 P1-7: completions stream text == AB");
    check(st_lp_toks == std::vector<std::string>({"A", "B"}),
          "R1 P1-7: completions stream logprobs contains ONLY A, B (no C leaked on terminal chunk)");

    // 3) /v1/chat/completions non-streaming
    sb.set_script(abcdef);
    auto ch_ns = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":2,"max_tokens":10,"temperature":0,"stream":false})");
    check(ch_ns.reply.status == 200, "R1 P1-7: chat non-stream stop+logprobs -> 200");
    const json jch_ns = json::parse(ch_ns.reply.body);
    check(jch_ns["choices"][0]["message"]["content"] == "AB", "R1 P1-7: chat non-stream content == AB");
    std::vector<std::string> ch_ns_lps;
    for (const auto& entry : jch_ns["choices"][0]["logprobs"]["content"]) {
      ch_ns_lps.push_back(entry["token"].get<std::string>());
    }
    check(ch_ns_lps == std::vector<std::string>({"A", "B"}),
          "R1 P1-7: chat non-stream logprobs contains ONLY A, B (no C)");

    // 4) /v1/chat/completions streaming
    sb.set_script(abcdef);
    auto ch_st = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":10,"temperature":0,"stream":true})");
    check(ch_st.stream != nullptr, "R1 P1-7: chat stream stop+logprobs created");
    std::string ch_st_text;
    std::vector<std::string> ch_st_lps;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ch_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch["delta"].contains("content") && ch["delta"]["content"].is_string()) {
          ch_st_text += ch["delta"]["content"].get<std::string>();
        }
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["content"].is_array()) {
          for (const auto& entry : ch["logprobs"]["content"]) ch_st_lps.push_back(entry["token"].get<std::string>());
        }
      }
    }
    check(ch_st_text == "AB", "R1 P1-7: chat stream content == AB");
    check(ch_st_lps == std::vector<std::string>({"A", "B"}),
          "R1 P1-7: chat stream logprobs contains ONLY A, B (no C)");

    // 5) False-alarm partial stop ("ABCE" with stop "CD") preserves C's logprob!
    sb.set_script({65, 66, 67, 69, tok.data().eos});
    auto c_fa = api.completions(R"({"prompt":"go","stop":"CD","logprobs":0,"max_tokens":10,"temperature":0,"stream":false})");
    const json jc_fa = json::parse(c_fa.reply.body);
    check(jc_fa["choices"][0]["text"] == "ABCE" &&
              jc_fa["choices"][0]["logprobs"]["tokens"] == json::array({"A", "B", "C", "E"}),
          "R1 P1-7: false-alarm partial stop preserves C logprob");
    sched.stop();

    // 6) Exact MockBackend + GBNF grammar forcing "ABCDEF" with stop:"CD" and logprobs:0 (non-stream + stream)
    vx::serve::MockConfig gmc;
    gmc.n_vocab = tok.n_vocab();
    gmc.eos = {tok.data().eos};
    gmc.max_slots = 2;
    gmc.max_context = 256;
    gmc.max_rows = 4;
    auto gmb = vx::serve::make_mock_backend(gmc);
    vx::serve::Scheduler gsched(*gmb, sc);
    vx::serve::Api gapi(gsched, tok, &tmpl, trie, ac);
    auto g_ns = gapi.completions(R"({"prompt":"go","grammar":"root ::= \"ABCDEF\"","stop":"CD","logprobs":0,"max_tokens":10,"temperature":0,"stream":false})");
    check(g_ns.reply.status == 200, "R1 P1-7: MockBackend+GBNF non-stream stop+logprobs -> 200");
    const json jg_ns = json::parse(g_ns.reply.body);
    check(jg_ns["choices"][0]["text"] == "AB" &&
              jg_ns["choices"][0]["logprobs"]["tokens"] == json::array({"A", "B"}),
          "R1 P1-7: MockBackend+GBNF non-stream text=AB and logprobs=[A,B]");
    auto g_st = gapi.completions(R"({"prompt":"go","grammar":"root ::= \"ABCDEF\"","stop":"CD","logprobs":0,"max_tokens":10,"temperature":0,"stream":true})");
    std::string gst_text;
    std::vector<std::string> gst_lps;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!g_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch.contains("text") && ch["text"].is_string()) gst_text += ch["text"].get<std::string>();
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["tokens"].is_array()) {
          for (const auto& tk : ch["logprobs"]["tokens"]) gst_lps.push_back(tk.get<std::string>());
        }
      }
    }
    check(gst_text == "AB" && gst_lps == std::vector<std::string>({"A", "B"}),
          "R1 P1-7: MockBackend+GBNF stream text=AB and logprobs=[A,B]");
    gsched.stop();
  }

  // ---- P1-8 & P1-9: /v1/responses reasoning round-trip AND streaming max_output_tokens -> response.incomplete ----
  {
    ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(sb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "resp-r1-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const json flat_tools = json::array({
        {{"type", "function"},
         {"name", "get_weather"},
         {"description", "Fetch weather"},
         {"parameters",
          {{"type", "object"},
           {"properties", {{"city", {{"type", "string"}}}}},
           {"required", json::array({"city"})}}}},
    });
    auto tc_ids = tok.encode(
        "<think>need weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n</function>\n</tool_call>",
        true);
    tc_ids.push_back(tok.data().eos);
    sb.set_script(tc_ids);

    // Turn 1: emits reasoning + function_call
    auto t1 = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", "Weather in Seoul?"},
        {"tools", flat_tools},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(t1.reply.status == 200, "R1 P1-8: Turn 1 /v1/responses -> 200");
    const json jt1 = json::parse(t1.reply.body);
    std::string fc_call_id;
    bool has_reasoning = false;
    for (const auto& item : jt1["output"]) {
      if (item["type"] == "reasoning") has_reasoning = true;
      if (item["type"] == "function_call") fc_call_id = item["call_id"].get<std::string>();
    }
    check(has_reasoning && !fc_call_id.empty(), "R1 P1-8: Turn 1 emitted reasoning + function_call");

    // Turn 2: feed ENTIRE previous output (including type:"reasoning" + function_call) + function_call_output back!
    json t2_input = json::array();
    t2_input.push_back({{"type", "message"}, {"role", "user"}, {"content", "Weather in Seoul?"}});
    for (const auto& item : jt1["output"]) t2_input.push_back(item);
    t2_input.push_back({{"type", "function_call_output"}, {"call_id", fc_call_id}, {"output", R"({"temp_c":18})"}});

    auto ans_ids = tok.encode("It is 18C in Seoul.", true);
    ans_ids.push_back(tok.data().eos);
    sb.set_script(ans_ids);
    auto t2 = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", t2_input},
        {"tools", flat_tools},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(t2.reply.status == 200, "R1 P1-8: Turn 2 /v1/responses accepts previous reasoning + function_call output (200)");
    const json jt2 = json::parse(t2.reply.body);
    check(jt2["status"] == "completed" && jt2["output_text"] == "It is 18C in Seoul.",
          "R1 P1-8: Turn 2 round-trip completes cleanly");
    const std::string t2_prompt_str = tok.decode(sb.last_prompt);
    check(t2_prompt_str.find("need weather") != std::string::npos &&
              t2_prompt_str.find("get_weather") != std::string::npos &&
              t2_prompt_str.find("18") != std::string::npos,
          "R1 P1-8: Turn 2 prompt restored assistant reasoning_content, tool call, and tool output");

    // P1-9: Truncated /v1/responses (max_output_tokens: 2) in BOTH non-streaming and streaming
    auto long_ids = tok.encode("ABCDEFGH", true);
    long_ids.push_back(tok.data().eos);
    sb.set_script(long_ids);
    auto inc_ns = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", "count"},
        {"max_output_tokens", 2},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(inc_ns.reply.status == 200, "R1 P1-9: non-streaming truncated /v1/responses -> 200");
    const json jinc_ns = json::parse(inc_ns.reply.body);
    check(jinc_ns["status"] == "incomplete" &&
              jinc_ns["incomplete_details"]["reason"] == "max_output_tokens" &&
              !jinc_ns["output"].empty() && jinc_ns["output"].back()["status"] == "incomplete",
          "R1 P1-9: non-streaming truncated /v1/responses sets incomplete + incomplete_details + item status=incomplete");

    sb.set_script(long_ids);
    auto inc_st = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", "count"},
        {"max_output_tokens", 2},
        {"temperature", 0.0},
        {"stream", true},
    }.dump());
    check(inc_st.stream != nullptr, "R1 P1-9: streaming truncated /v1/responses created");
    std::string sse_inc;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!inc_st.stream->pop(ev, 2000, to)) break;
      sse_inc += inc_st.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    check(sse_inc.find("event: response.incomplete\n") != std::string::npos &&
              sse_inc.find("event: response.completed\n") == std::string::npos,
          "R1 P1-9: truncated /v1/responses SSE emits response.incomplete (NOT response.completed)");
    // Parse the response.output_item.done and response.incomplete JSON payloads to verify exact fields.
    auto extract_event_json = [](const std::string& sse, const std::string& ev_name) -> json {
      const std::string hdr = "event: " + ev_name + "\ndata: ";
      const size_t p = sse.find(hdr);
      if (p == std::string::npos) return json();
      const size_t s = p + hdr.size();
      const size_t e = sse.find("\n\n", s);
      return json::parse(sse.substr(s, e == std::string::npos ? std::string::npos : e - s));
    };
    const json item_done_ev = extract_event_json(sse_inc, "response.output_item.done");
    const json resp_inc_ev = extract_event_json(sse_inc, "response.incomplete");
    check(item_done_ev.is_object() && item_done_ev["item"]["status"] == "incomplete",
          "R1 P1-9: truncated /v1/responses SSE marks output item status=incomplete");
    check(resp_inc_ev.is_object() && resp_inc_ev["type"] == "response.incomplete" &&
              resp_inc_ev["response"]["status"] == "incomplete" &&
              resp_inc_ev["response"]["incomplete_details"]["reason"] == "max_output_tokens" &&
              !resp_inc_ev["response"]["output"].empty() &&
              resp_inc_ev["response"]["output"].back()["status"] == "incomplete",
          "R1 P1-9: truncated /v1/responses SSE response.incomplete matches non-streaming schema");

    // ---- R2 P1-9: Truncated /v1/responses mid-reasoning (<think>abcdef</think>XYZ, max_output_tokens=4) ----
    // Both non-streaming and streaming must emit ONLY the reasoning item with status="incomplete" (no empty message).
    auto reason_trunc_ids = tok.encode("<think>abcdef</think>XYZ", true);
    reason_trunc_ids.push_back(tok.data().eos);
    sb.set_script(reason_trunc_ids);
    auto rtr_ns = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", "think"},
        {"max_output_tokens", 4},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(rtr_ns.reply.status == 200, "R2 P1-9: non-streaming mid-reasoning truncated /v1/responses -> 200");
    const json jrtr_ns = json::parse(rtr_ns.reply.body);
    check(jrtr_ns["status"] == "incomplete" &&
              jrtr_ns["incomplete_details"]["reason"] == "max_output_tokens" &&
              jrtr_ns["output"].is_array() && jrtr_ns["output"].size() == 1 &&
              jrtr_ns["output"][0]["type"] == "reasoning" &&
              jrtr_ns["output"][0]["status"] == "incomplete",
          "R2 P1-9: non-streaming mid-reasoning truncation omits empty message and marks reasoning incomplete");

    sb.set_script(reason_trunc_ids);
    auto rtr_st = api.responses(json{
        {"model", "resp-r1-model"},
        {"input", "think"},
        {"max_output_tokens", 4},
        {"temperature", 0.0},
        {"stream", true},
    }.dump());
    check(rtr_st.stream != nullptr, "R2 P1-9: streaming mid-reasoning truncated /v1/responses created");
    std::string sse_rtr;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!rtr_st.stream->pop(ev, 2000, to)) break;
      sse_rtr += rtr_st.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    const json rtr_item_ev = extract_event_json(sse_rtr, "response.output_item.done");
    const json rtr_resp_ev = extract_event_json(sse_rtr, "response.incomplete");
    check(sse_rtr.find("event: response.incomplete\n") != std::string::npos &&
              sse_rtr.find("event: response.completed\n") == std::string::npos &&
              rtr_item_ev.is_object() && rtr_item_ev["item"]["type"] == "reasoning" &&
              rtr_item_ev["item"]["status"] == "incomplete" &&
              rtr_resp_ev.is_object() && rtr_resp_ev["response"]["output"].size() == 1 &&
              rtr_resp_ev["response"]["output"][0]["type"] == "reasoning" &&
              rtr_resp_ev["response"]["output"][0]["status"] == "incomplete",
          "R2 P1-9: streaming mid-reasoning truncation matches non-streaming (only reasoning item, status=incomplete)");
    sched.stop();
  }

  // ---- R2 P1-1: Scheduler stop_ rejection in submit_local_ex must release mu_ before on_done (re-entrant cancel) ----
  {
    ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(sb, sc);
    sched.stop();

    struct ReentrantCancelSink final : vx::serve::Sink {
      vx::serve::Scheduler* sched = nullptr;
      uint64_t sibling_rid = 0;
      std::atomic<bool> done_called{false};
      std::atomic<bool> cancel_ok{false};
      vx::serve::Finish fin = vx::serve::Finish::None;
      int err_status = 0;
      bool on_tokens(const int32_t*, size_t) override { return true; }
      void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
        fin = f;
        err_status = u.error_status;
        if (sched) cancel_ok.store(sched->cancel(sibling_rid), std::memory_order_release);
        done_called.store(true, std::memory_order_release);
      }
      bool cancelled() const override { return false; }
    };

    auto rsink = std::make_shared<ReentrantCancelSink>();
    rsink->sched = &sched;
    rsink->sibling_rid = 42;
    vx::serve::GenRequest gr;
    gr.prompt = {65, 66};
    gr.max_tokens = 4;
    gr.sink = rsink;
    const uint64_t rid = sched.submit(std::move(gr));
    check(rid == 0 && rsink->done_called.load() && rsink->cancel_ok.load() &&
              rsink->fin == vx::serve::Finish::Cancel && rsink->err_status == 503,
          "R2 P1-1: submit during shutdown calls on_done without holding mu_ (re-entrant Scheduler::cancel succeeds)");

    // Full Api stream:true, n:2 path against stopped scheduler also completes cleanly without deadlock.
    vx::serve::ApiConfig ac;
    ac.model_id = "stop-deadlock-model";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);
    auto dead_r = api.chat(R"({"messages":[{"role":"user","content":"hi"}],"n":2,"stream":true,"max_tokens":4,"temperature":0})");
    check(dead_r.reply.status == 503 || dead_r.stream != nullptr,
          "R2 P1-1: n=2 stream submission during shutdown returns cleanly without deadlock");
  }

  // ---- R2 P1-7: Leading-space single token after </think> (" OK" | "!" | "C" | "D") with stop:"CD" & logprobs ----
  {
    auto vd = make_test_vocab(kTmpl);
    // In GPT-2 byte BPE used by make_test_vocab, 0x20 (' ') maps to U+0120 ("\xC4\xA0").
    const int32_t tok_sp_ok = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("\xC4\xA0" "OK");
    vd.types.push_back(vx::serve::kTokNormal);
    const int32_t tok_sp_ok_lt = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("\xC4\xA0" "OK<");
    vd.types.push_back(vx::serve::kTokNormal);
    const int32_t tok_cout = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("cout");
    vd.types.push_back(vx::serve::kTokNormal);
    const int32_t tok_sp_lt = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("\xC4\xA0" "<");
    vd.types.push_back(vx::serve::kTokNormal);
    const int32_t tok_sp_x = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back("\xC4\xA0" "x");
    vd.types.push_back(vx::serve::kTokNormal);
    vx::serve::Tokenizer tok2(std::move(vd));
    auto trie2 = make_trie(tok2);
    check(tok2.decode({tok_sp_ok}) == " OK" && tok2.decode({tok_sp_ok_lt}) == " OK<",
          "R2 P1-7: synthetic single tokens decode to ' OK' and ' OK<'");

    ScriptedBackend sb(tok2.n_vocab(), tok2.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(sb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "stop-lp-ws-model";
    vx::serve::Api api(sched, tok2, &tmpl, trie2, ac);

    // Sequence: <think> | "a" | </think> | " OK" | "!" | "C" | "D" | EOS
    std::vector<int32_t> seq = tok2.encode("<think>a</think>", true);
    seq.push_back(tok_sp_ok);
    seq.push_back(33);  // '!'
    seq.push_back(67);  // 'C'
    seq.push_back(68);  // 'D'
    seq.push_back(tok2.data().eos);

    // Non-streaming chat
    sb.set_script(seq);
    auto r_ns = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":16,"temperature":0,"stream":false})");
    check(r_ns.reply.status == 200, "R2 P1-7: non-stream leading-space after </think> -> 200");
    const json jr_ns = json::parse(r_ns.reply.body);
    check(jr_ns["choices"][0]["message"]["reasoning_content"] == "a" &&
              jr_ns["choices"][0]["message"]["content"] == "OK!" &&
              jr_ns["choices"][0]["finish_reason"] == "stop",
          "R2 P1-7: non-stream content == 'OK!' with stop 'CD'");
    std::vector<std::string> ns_lps;
    for (const auto& e : jr_ns["choices"][0]["logprobs"]["content"]) ns_lps.push_back(e["token"].get<std::string>());
    check(ns_lps.size() >= 2 && ns_lps[ns_lps.size() - 2] == " OK" && ns_lps.back() == "!",
          "R2 P1-7: non-stream logprobs preserves ' OK' and '!' and drops 'C','D'");

    // Streaming chat
    sb.set_script(seq);
    auto r_st = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":16,"temperature":0,"stream":true})");
    check(r_st.stream != nullptr, "R2 P1-7: stream leading-space after </think> created");
    std::string st_content;
    std::vector<std::string> st_lps;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!r_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch["delta"].contains("content") && ch["delta"]["content"].is_string()) {
          st_content += ch["delta"]["content"].get<std::string>();
        }
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["content"].is_array()) {
          for (const auto& e : ch["logprobs"]["content"]) st_lps.push_back(e["token"].get<std::string>());
        }
      }
    }
    check(st_content == "OK!", "R2 P1-7: stream content == 'OK!'");
    check(st_lps == ns_lps, "R2 P1-7: stream logprobs matches non-stream (preserves ' OK' and '!', drops 'C','D')");

    // Combined stripped leading space + held partial '<' tail (" OK<" | "!" | "C" | "D")
    std::vector<int32_t> seq_lt = tok2.encode("<think>a</think>", true);
    seq_lt.push_back(tok_sp_ok_lt);
    seq_lt.push_back(33);  // '!'
    seq_lt.push_back(67);  // 'C'
    seq_lt.push_back(68);  // 'D'
    seq_lt.push_back(tok2.data().eos);
    sb.set_script(seq_lt);
    auto r_lt = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":16,"temperature":0,"stream":false})");
    const json jr_lt = json::parse(r_lt.reply.body);
    std::vector<std::string> lt_lps;
    for (const auto& e : jr_lt["choices"][0]["logprobs"]["content"]) lt_lps.push_back(e["token"].get<std::string>());
    check(jr_lt["choices"][0]["message"]["content"] == "OK<!" &&
              lt_lps.size() >= 2 && lt_lps[lt_lps.size() - 2] == " OK<" && lt_lps.back() == "!",
          "R2 P1-7: stripped leading space + held '<' tail preserves exact single ' OK<' and '!' without double-commit");

    // ---- R3 P1: Current token buffered while flushing older rb_hold_lp ("3"|" "|"<"|" "|"5"|"C"|"D" w/ tools) ----
    const json dummy_tools = json::array({
        {{"type", "function"},
         {"function",
          {{"name", "noop"},
           {"description", "noop"},
           {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
    });
    const std::vector<int32_t> seq_3lt5 = {51, 32, 60, 32, 53, 67, 68, tok2.data().eos};  // "3"," ","<"," ","5","C","D"
    sb.set_script(seq_3lt5);
    auto r_3lt5_ns = api.chat(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"tools", dummy_tools},
        {"tool_choice", "auto"},
        {"stop", "CD"},
        {"logprobs", true},
        {"top_logprobs", 1},
        {"max_tokens", 16},
        {"temperature", 0.0},
        {"stream", false},
    }.dump());
    check(r_3lt5_ns.reply.status == 200, "R3 P1: tools '3 < 5' non-stream -> 200");
    const json j3_ns = json::parse(r_3lt5_ns.reply.body);
    std::vector<std::string> lps_3_ns;
    for (const auto& e : j3_ns["choices"][0]["logprobs"]["content"]) lps_3_ns.push_back(e["token"].get<std::string>());
    check(j3_ns["choices"][0]["message"]["content"] == "3 < 5" &&
              lps_3_ns == std::vector<std::string>({"3", " ", "<", " ", "5"}),
          "R3 P1: tools '3 < 5' non-stream preserves trailing-space token logprob after '<'");

    sb.set_script(seq_3lt5);
    auto r_3lt5_st = api.chat(json{
        {"messages", json::array({json{{"role", "user"}, {"content", "go"}}})},
        {"tools", dummy_tools},
        {"tool_choice", "auto"},
        {"stop", "CD"},
        {"logprobs", true},
        {"top_logprobs", 1},
        {"max_tokens", 16},
        {"temperature", 0.0},
        {"stream", true},
    }.dump());
    std::string st_3_txt;
    std::vector<std::string> lps_3_st;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!r_3lt5_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch["delta"].contains("content") && ch["delta"]["content"].is_string())
          st_3_txt += ch["delta"]["content"].get<std::string>();
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["content"].is_array()) {
          for (const auto& e : ch["logprobs"]["content"]) lps_3_st.push_back(e["token"].get<std::string>());
        }
      }
    }
    check(st_3_txt == "3 < 5" && lps_3_st == std::vector<std::string>({"3", " ", "<", " ", "5"}),
          "R3 P1: tools '3 < 5' stream preserves trailing-space token logprob after '<'");

    // ---- R3 P1: No-tools code boundary ("cout" | " <" | "<" | " x" | "C" | "D") ----
    const std::vector<int32_t> seq_cout = {tok_cout, tok_sp_lt, 60, tok_sp_x, 67, 68, tok2.data().eos};
    sb.set_script(seq_cout);
    auto r_cout_ns = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":16,"temperature":0,"stream":false})");
    const json jc_cout_ns = json::parse(r_cout_ns.reply.body);
    std::vector<std::string> lps_cout_ns;
    for (const auto& e : jc_cout_ns["choices"][0]["logprobs"]["content"]) lps_cout_ns.push_back(e["token"].get<std::string>());
    check(jc_cout_ns["choices"][0]["message"]["content"] == "cout << x" &&
              lps_cout_ns == std::vector<std::string>({"cout", " <", "<", " x"}),
          "R3 P1: no-tools 'cout << x' non-stream preserves second '<' token logprob");

    sb.set_script(seq_cout);
    auto r_cout_st = api.chat(R"({"messages":[{"role":"user","content":"go"}],"stop":"CD","logprobs":true,"top_logprobs":1,"max_tokens":16,"temperature":0,"stream":true})");
    std::string st_cout_txt;
    std::vector<std::string> lps_cout_st;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!r_cout_st.stream->pop(ev, 2000, to) || ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (cj["choices"].is_array() && !cj["choices"].empty()) {
        const auto& ch = cj["choices"][0];
        if (ch["delta"].contains("content") && ch["delta"]["content"].is_string())
          st_cout_txt += ch["delta"]["content"].get<std::string>();
        if (ch.contains("logprobs") && ch["logprobs"].is_object() && ch["logprobs"]["content"].is_array()) {
          for (const auto& e : ch["logprobs"]["content"]) lps_cout_st.push_back(e["token"].get<std::string>());
        }
      }
    }
    check(st_cout_txt == "cout << x" && lps_cout_st == std::vector<std::string>({"cout", " <", "<", " x"}),
          "R3 P1: no-tools 'cout << x' stream preserves second '<' token logprob");
    sched.stop();
  }
}

void test_pr70_merge_codex_p1_regressions() {
  const std::string kTmpl =
      "{%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}\n{%- endfor -%}"
      "{%- if add_generation_prompt -%}assistant:{%- endif -%}";
  auto vd = make_test_vocab(kTmpl);
  const int32_t img_tid = static_cast<int32_t>(vd.tokens.size());
  vd.tokens.emplace_back("<|image_pad|>");
  vd.types.push_back(vx::serve::kTokControl);
  vx::serve::Tokenizer tok(std::move(vd));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "");
  auto trie = make_trie(tok);

  // ---- P1-01: Backends with info().logprobs == false reject logprobs with HTTP 400 across OpenAI + Ollama ----
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 4;
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.logprobs = false;
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "ds41-nolp";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    auto r_chat = api.chat(R"({"model":"ds41-nolp","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"logprobs":true,"top_logprobs":1,"stream":false})");
    check(r_chat.reply.status == 400, "PR70 P1-01: OpenAI chat rejects logprobs on logprobs=false backend with HTTP 400");
    auto r_comp = api.completions(R"({"model":"ds41-nolp","prompt":"hi","max_tokens":4,"logprobs":1,"stream":false})");
    check(r_comp.reply.status == 400, "PR70 P1-01: OpenAI completions rejects logprobs on logprobs=false backend with HTTP 400");
    auto r_ochat = vx::serve::ollama_chat(api, R"({"model":"ds41-nolp","messages":[{"role":"user","content":"hi"}],"logprobs":true,"stream":false})", "ds41-nolp");
    check(r_ochat.reply.status == 400, "PR70 P1-01: Ollama /api/chat rejects logprobs on logprobs=false backend with HTTP 400");
    auto r_ogen = vx::serve::ollama_generate(api, R"({"model":"ds41-nolp","prompt":"hi","logprobs":true,"stream":false})", "ds41-nolp");
    check(r_ogen.reply.status == 400, "PR70 P1-01: Ollama /api/generate rejects logprobs on logprobs=false backend with HTTP 400");
    // Requests without logprobs still succeed cleanly
    auto r_ok = api.chat(R"({"model":"ds41-nolp","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":false})");
    check(r_ok.reply.status == 200, "PR70 P1-01: logprobs=false backend still serves standard requests with HTTP 200");
    sched.stop();
  }

  // ---- P1-01 defense-in-depth: backend claiming logprobs=true yet omitting out_logprobs fails with HTTP 500 ----
  {
    struct BrokenLogprobsBackend final : vx::serve::Backend {
      vx::serve::BackendInfo bi;
      int pos = 0;
      explicit BrokenLogprobsBackend(int32_t nv, int32_t eos_id) {
        bi.name = "broken-lp";
        bi.n_vocab = nv;
        bi.eos = {eos_id};
        bi.max_slots = 1;
        bi.max_context = 512;
        bi.max_rows = 4;
        bi.logprobs = true;
      }
      const vx::serve::BackendInfo& info() const override { return bi; }
      int open() override { pos = 0; return 0; }
      void close(int) override { pos = 0; }
      int position(int) const override { return pos; }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override {
        for (auto& it : items) {
          pos += static_cast<int>(it.tokens.size());
          if (it.want_logits) {
            it.logits.assign(static_cast<size_t>(bi.n_vocab), 0.f);
            it.logits[3] = 5.f;
          }
        }
      }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (auto& it : items) {
          ++pos;
          it.out.assign(1, 3);
          it.out_logprobs.clear();  // intentionally violate contract
        }
      }
      vx::serve::BackendStats stats() const override { return {}; }
    };
    BrokenLogprobsBackend bb(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(bb, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "broken-lp";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);
    auto r_bad = api.completions(R"({"model":"broken-lp","prompt":"hi","max_tokens":4,"logprobs":1,"temperature":0,"stream":false})");
    check(r_bad.reply.status == 500, "PR70 P1-01: scheduler fails with HTTP 500 when backend omits decode out_logprobs");
    sched.stop();
  }

  // ---- P1-02: Shared DS4.1 KV/LoRA validation rejects incompatible swap options before teardown ----
  {
    auto throws = [](auto fn) {
      try {
        fn();
        return false;
      } catch (const std::exception&) {
        return true;
      }
    };
    for (const char* ok_kv : {"", "auto", " AUTO ", "f16", "FP16", "kv_fp16", "kv-fp16", "KV_FP16", " kv-fp16 "}) {
      check(!throws([&]() { vx::serve::validate_backend_kv_and_lora("gpu", false, ok_kv, false, true); }),
            "PR70 P1-02: DS4.1 accepts canonical auto/FP16 KV alias in pre-validation");
      check(vx::kv_option_allowed_for_ds41(ok_kv),
            "PR70 P1-02: shared kv_option_allowed_for_ds41 matches pre-validation on auto/FP16 alias");
    }
    for (const char* bad_kv : {"i8", "k16v8", "f32", "k32", "k8v4", "q4", "bogus"}) {
      check(throws([&]() { vx::serve::validate_backend_kv_and_lora("gpu", false, bad_kv, false, true); }),
            "PR70 P1-02: DS4.1 rejects unsupported/invalid KV in pre-validation");
      check(!vx::kv_option_allowed_for_ds41(bad_kv),
            "PR70 P1-02: shared kv_option_allowed_for_ds41 matches pre-validation on rejected KV");
    }
    check(throws([&]() { vx::serve::validate_backend_kv_and_lora("gpu", false, "f16", true, true); }),
          "PR70 P1-02: DS4.1 rejects inherited --lora adapters");
  }

  // ---- P1-03: DS4.1 vx bench auto-slots capped at kDs41MaxSlots (8) ----
  {
    check(vx::serve::auto_bench_default_slots(true, false, true) == 1,
          "PR70 P1-03: DS4.1 GPU default slots is 1");
    check(vx::serve::resolve_auto_bench_slots(true, false, true, 10) == 8,
          "PR70 P1-03: DS4.1 GPU auto-bench caps 10-prompt set at kDs41MaxSlots=8");
    check(vx::serve::resolve_auto_bench_slots(true, false, true, 4) == 4,
          "PR70 P1-03: DS4.1 GPU auto-bench raises 4-prompt set from 1 to 4");
    check(vx::serve::resolve_auto_bench_slots(true, true, false, 16) == 16,
          "PR70 P1-03: Mistral 5 GPU auto-bench still raises 16-prompt set to 16");
    check(vx::serve::resolve_auto_bench_slots(false, false, true, 24) == 24,
          "PR70 P1-03: mock auto-bench is not capped by DS4.1 GPU slot limit");
  }

  // ---- P1-04: Mistral 5 RemoteAux replica guard must never interfere with DS4.1 ----
  {
    check(!vx::serve::is_m5_remote_aux_active_for_model(true, false, false, "10.0.0.2:19800", "10.0.0.3:29410",
                                                        std::string("10.0.0.4:19800")),
          "PR70 P1-04: DS4.1 explicitly excluded from Mistral 5 RemoteAux single-session guard");
    check(vx::serve::is_m5_remote_aux_active_for_model(false, true, true, "", "", std::string("10.0.0.4:19800")),
          "PR70 P1-04: Mistral 5 still activates single-session RemoteAux guard with VX_M5_REMOTE_AUX");
    check(!vx::serve::is_m5_remote_aux_active_for_model(false, true, false, "", "", std::string("10.0.0.4:19800")),
          "PR70 P1-04: non-Mistral5 GGUF does not activate Mistral 5 RemoteAux guard");
  }

  // ---- P1-05: Both OpenAI top-level url on type=image_url and Anthropic omitted media_type preserved ----
  {
    vx::serve::MockConfig mcv;
    mcv.n_vocab = tok.n_vocab();
    mcv.eos = {tok.data().eos};
    mcv.eos_after = 2;
    mcv.max_slots = 2;
    mcv.max_context = 512;
    mcv.max_rows = 4;
    mcv.vision = true;
    mcv.image_token_id = img_tid;
    mcv.image_placeholder = "<|image_pad|>";
    auto bv = vx::serve::make_mock_backend(mcv);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler schedv(*bv, sc);
    vx::serve::ApiConfig acv;
    acv.model_id = "vis-p105";
    acv.allow_remote_images = false;
    vx::serve::Api apiv(schedv, tok, &tmpl, trie, acv);

    const std::string kTinyB64 = "iVBORw0KGgo=";
    const std::string kDataUri = "data:image/png;base64," + kTinyB64;

    // 1) OpenAI {"type":"image_url","url":"data:image/png;base64,..."}
    auto r_oai_top_url = apiv.chat(json{
        {"model", "vis-p105"},
        {"max_tokens", 2},
        {"stream", false},
        {"messages", json::array({json{
            {"role", "user"},
            {"content", json::array({
                {{"type", "text"}, {"text", "describe"}},
                {{"type", "image_url"}, {"url", kDataUri}},
            })}}})},
    }.dump());
    check(r_oai_top_url.reply.status == 200,
          "PR70 P1-05: OpenAI type=image_url with top-level url fallback returns 200");

    // 2) Anthropic {"type":"image","source":{"type":"base64","data":"..."}} without media_type defaults to image/png
    auto r_anth_default_mt = vx::serve::anthropic_messages(
        apiv,
        json{
            {"model", "vis-p105"},
            {"max_tokens", 2},
            {"messages", json::array({json{
                {"role", "user"},
                {"content", json::array({
                    {{"type", "image"}, {"source", {{"type", "base64"}, {"data", kTinyB64}}}},
                    {{"type", "text"}, {"text", "describe"}},
                })}}})},
        }.dump(),
        "vis-p105");
    check(r_anth_default_mt.reply.status == 200,
          "PR70 P1-05: Anthropic base64 image with omitted media_type defaults to image/png and returns 200");

    // 3) Anthropic explicit bad media_type still rejected with HTTP 400
    auto r_anth_bad_mt = vx::serve::anthropic_messages(
        apiv,
        json{
            {"model", "vis-p105"},
            {"max_tokens", 2},
            {"messages", json::array({json{
                {"role", "user"},
                {"content", json::array({
                    {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "text/plain"}, {"data", kTinyB64}}}},
                })}}})},
        }.dump(),
        "vis-p105");
    check(r_anth_bad_mt.reply.status == 400,
          "PR70 P1-05: Anthropic base64 image with explicit non-image media_type still rejected with 400");

    schedv.stop();
  }
}

void test_v040_usability_suite() {
  namespace fs = std::filesystem;

  // 1) Shared bundle_discovery, cache list/rm, TOML/JSON config, Damerau-Levenshtein + parse_serve_argv
  {
    const fs::path tmp = fs::temp_directory_path() / "vx_v040_usability_disc";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path d_gguf = tmp / "qwen-split";
    const fs::path d_fitq = tmp / "muse-fitq";
    fs::create_directories(d_gguf, ec);
    fs::create_directories(d_fitq, ec);
    {
      std::ofstream(d_gguf / "qwen-Q4_K_M-00001-of-00002.gguf", std::ios::binary) << std::string(1000, 'Q');
      std::ofstream(d_gguf / "qwen-Q4_K_M-00002-of-00002.gguf", std::ios::binary) << std::string(1500, 'W');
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

    const auto scanned = vx::serve::scan_serve_models_dir(tmp);
    check(scanned.size() == 2, "v040: scan_serve_models_dir discovers 2 distinct bundles");

    const auto listed = vx::serve::list_cached_serve_models({}, tmp);
    check(listed.size() == 2, "v040: list_cached_serve_models finds 2 cached models");
    std::string removed_id, rm_err;
    check(!vx::serve::remove_cached_serve_model("muse", removed_id, rm_err, tmp),
          "v040: remove_cached_serve_model refuses fuzzy substring 'muse'");
    check(vx::serve::remove_cached_serve_model("muse-FITQ_T3P5", removed_id, rm_err, tmp) &&
              removed_id == "muse-fitq/muse-FITQ_T3P5",
          "v040: remove_cached_serve_model deletes unique bare stem and reports stable subdir ID");
    check(vx::serve::list_cached_serve_models({}, tmp).size() == 1,
          "v040: 1 cached model remains after remove");

    // TOML + JSON config loading + parse_serve_argv integration (`--config`, `--ctx auto`, `--cors-origin`, `--alias`, `--tensor-split`, typo hint)
    const fs::path cfg_toml = tmp / "vx.toml";
    const fs::path cfg_json = tmp / "vx.json";
    {
      std::ofstream(cfg_toml, std::ios::binary)
          << "[serve]\nport = 8123\ncors_origin = \"https://ui.local\"\nctx = \"auto\"\nalias = \"cfg-model\"\ntensor_split = \"20,20\"\n";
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
              parsed.at("model-id") == "cfg-model" && parsed.at("split") == "20,20" &&
              parsed.at("ctx-auto") == "1" && !parsed.count("ctx"),
          "v040: parse_serve_argv loads --config, CLI overrides config, normalizes --ctx auto / --cors-origin / --alias / --tensor-split");

    bool saw_typo_hint = false;
    try {
      (void)run_parse({"--prot", "8080"});
    } catch (const std::exception& e) {
      saw_typo_hint = std::string(e.what()).find("did you mean '--port'") != std::string::npos;
    }
    check(saw_typo_hint, "v040: parse_serve_argv emits Damerau-Levenshtein did-you-mean hint for unknown flag");
    fs::remove_all(tmp, ec);
  }

  // 2) Live HTTP server tests:
  //    - Async early startup (/health -> 503 {"status":"loading"} -> publish_api -> 200 {"status":"ok"})
  //    - Content-negotiated GET / (HTML WebUI vs "Ollama is running") + unconditional GET /ui
  //    - GET /props metadata
  //    - OpenAI Responses API: POST /v1/responses (non-stream + SSE + reasoning + tool_calls + previous_response_id + store:false), GET/DELETE /v1/responses/{id}
  //    - Ollama /api/embed (batch + dimensions) and /api/embeddings
  //    - Router Mode: multi-model catalog on /v1/models & /api/tags, POST /v1/models/load & /v1/models/unload, default CORS `*` + DELETE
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
      explicit EmbedScriptedBackend(int32_t n_vocab, int32_t eos_id) : ScriptedBackend(n_vocab, eos_id) {
        bi.embeddings = true;
        bi.n_embd = 8;
      }
      bool compute_embedding(const std::vector<int32_t>& tokens, std::vector<float>& out, std::string&) override {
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
    ac.model_path = "/models/qwen4-usability.gguf";
    ac.thinking_default = true;
    ac.reuse = false;
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    vx::serve::HttpConfig hc;
    hc.host = "127.0.0.1";
    hc.port = 0;
    hc.threads = 8;

    // Start server in async loading state (nullptr Api*)
    vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
    svr.set_loading_state(true, "qwen4-usability");
    svr.set_model_catalog({
        vx::serve::HttpModelEntry{"qwen4-usability", vx::serve::ModelMeta{}, false},
        vx::serve::HttpModelEntry{"ds41-local", vx::serve::ModelMeta{}, false},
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

    // 2a. Early loading state -> /health returns 503 {"status":"loading","model":"qwen4-usability"} + default CORS disabled (P0-5)
    {
      auto r = cli.Get("/health");
      check(r && r->status == 503, "v040: /health returns 503 while loading");
      const json hj = json::parse(r->body);
      check(hj["status"] == "loading" && hj["model"] == "qwen4-usability", "v040: /health loading payload matches");
      check(r->get_header_value("Access-Control-Allow-Origin").empty(),
            "v040-p0-5: default CORS header is absent (disabled by default per SECURITY.md)");
      // Cross-origin browser request blocked with 403 on default localhost server
      auto r_xorig = cli.Get("/v1/models", httplib::Headers{{"Origin", "https://evil.example"}});
      check(r_xorig && r_xorig->status == 403,
            "v040-p0-5: cross-origin browser request blocked with 403 when CORS disabled");
      // Same-origin browser request from embedded /ui succeeds without CORS headers
      const std::string same_orig = "http://127.0.0.1:" + std::to_string(svr.port());
      auto r_sorig = cli.Get("/v1/models", httplib::Headers{{"Origin", same_orig}});
      check(r_sorig && r_sorig->status == 200 && r_sorig->get_header_value("Access-Control-Allow-Origin").empty(),
            "v040-p0-5: same-origin WebUI request allowed without Access-Control-Allow-Origin header");
    }

    // 2b. Content-negotiated GET / (HTML vs Ollama plain text) + unconditional GET /ui
    {
      auto r_plain = cli.Get("/");
      check(r_plain && r_plain->status == 200 && r_plain->body == "Ollama is running",
            "v040: GET / without text/html returns Ollama plain text");
      auto r_html = cli.Get("/", httplib::Headers{{"Accept", "text/html,application/xhtml+xml"}});
      check(r_html && r_html->status == 200 &&
                r_html->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_html->body.find("VoltaXceed WebUI") != std::string::npos &&
                r_html->body.find("I18N") != std::string::npos,
            "v040: GET / with Accept: text/html serves VoltaXceed bilingual WebUI");
      auto r_ui = cli.Get("/ui");
      check(r_ui && r_ui->status == 200 &&
                r_ui->get_header_value("Content-Type").find("text/html") != std::string::npos &&
                r_ui->body.find("VoltaXceed WebUI") != std::string::npos &&
                r_ui->body.find("editingState") != std::string::npos &&
                r_ui->body.find("editBanner") != std::string::npos &&
                r_ui->body.find("clearEditMode") != std::string::npos &&
                r_ui->body.find("Browser storage is full") != std::string::npos &&
                r_ui->body.find("chats.slice(0, 40)") == std::string::npos &&
                r_ui->body.find("ensureModelLoaded") != std::string::npos &&
                r_ui->body.find("modelsCatalog") != std::string::npos &&
                r_ui->body.find("mergeChats") != std::string::npos &&
                r_ui->body.find("vx_chats_deleted") != std::string::npos &&
                r_ui->body.find("addEventListener(\"storage\"") != std::string::npos &&
                r_ui->body.find("commitStreamResult") != std::string::npos &&
                r_ui->body.find("activeStream") != std::string::npos &&
                r_ui->body.find("ev && ev.error") != std::string::npos &&
                r_ui->body.find("stickyErrorBanner") != std::string::npos &&
                r_ui->body.find("entry.loaded === true") != std::string::npos &&
                r_ui->body.find("parentUserMsgId") != std::string::npos &&
                r_ui->body.find("findLiveParentIdx") != std::string::npos &&
                r_ui->body.find("navigator.locks") != std::string::npos &&
                r_ui->body.find("withStoreLock") != std::string::npos &&
                r_ui->body.find("Number.isFinite(d.default_max_tokens)") != std::string::npos &&
                r_ui->body.find("replaceMsgId") != std::string::npos &&
                r_ui->body.find("excludeFromIdx") != std::string::npos,
            "v040: GET /ui serves hardened VoltaXceed WebUI with P0-2 parent-bound stream, Web Locks, BX P0-5 non-destructive regen & BX P1-2 max_tokens guard");
    }

    // 2c. Publish active API -> /health becomes 200 ok; /props, /v1/models & /api/tags work
    svr.publish_api(&api);
    {
      auto r_h = cli.Get("/health");
      check(r_h && r_h->status == 200 && json::parse(r_h->body)["status"] == "ok",
            "v040: /health flips to 200 ok after publish_api");
      auto r_p = cli.Get("/props");
      check(r_p && r_p->status == 200, "v040: GET /props -> 200");
      const json pj = json::parse(r_p->body);
      check(pj["model_alias"] == "qwen4-usability" &&
                pj["model_path"] == "/models/qwen4-usability.gguf" &&
                pj["default_generation_settings"]["n_ctx"] == 4096 &&
                pj["total_slots"] == 4,
            "v040: GET /props returns expected model_alias, model_path, n_ctx, total_slots");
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

      // CX P1-8: /v1/responses rejects unknown model with 404 model_not_found & reports actual runtime model_id
      auto r_unk_model = cli.Post("/v1/responses",
                                  R"({"model":"unknown-ghost-model","input":"hello","temperature":0})",
                                  "application/json");
      check(r_unk_model && r_unk_model->status == 404 &&
                json::parse(r_unk_model->body)["error"]["code"] == "model_not_found",
            "v040-p1-8: POST /v1/responses rejects unknown model with 404 model_not_found");
      auto t_nomodel = tok.encode("ActiveOnly", true);
      t_nomodel.push_back(tok.data().eos);
      backend.set_script(t_nomodel);
      auto r_nomodel = cli.Post("/v1/responses", R"({"input":"who are you","temperature":0})", "application/json");
      check(r_nomodel && r_nomodel->status == 200 &&
                json::parse(r_nomodel->body)["model"] == "qwen4-usability",
            "v040-p1-8: POST /v1/responses records actual active runtime model_id");

      // CX P1-8: parallel_tool_calls=false & Anthropic disable_parallel_tool_use=true enforce <=1 tool call
      const std::string two_tc_script =
          "<tool_call>\n<function=lookup>\n<parameter=q>\nfirst\n</parameter>\n</function>\n</tool_call>\n"
          "<tool_call>\n<function=lookup>\n<parameter=q>\nsecond\n</parameter>\n</function>\n</tool_call>";
      auto t_two = tok.encode(two_tc_script, true);
      t_two.push_back(tok.data().eos);
      backend.set_script(t_two);
      const json ptc_req = {
          {"model", "qwen4-usability"},
          {"messages", json::array({json{{"role", "user"}, {"content", "call tools"}}})},
          {"temperature", 0},
          {"parallel_tool_calls", false},
          {"tools", json::array({json{{"type", "function"},
                                      {"function", {{"name", "lookup"},
                                                    {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}}}})},
      };
      auto r_ptc = cli.Post("/v1/chat/completions", ptc_req.dump(), "application/json");
      check(r_ptc && r_ptc->status == 200, "v040-p1-8: chat parallel_tool_calls=false -> 200");
      {
        const json jp = json::parse(r_ptc->body);
        const auto& msg = jp["choices"][0]["message"];
        const bool no_raw_tag = msg["content"].is_null() ||
                                msg["content"].get<std::string>().find("<tool_call>") == std::string::npos;
        check(jp["choices"][0]["finish_reason"] == "tool_calls" &&
                  msg["tool_calls"].is_array() && msg["tool_calls"].size() == 1 &&
                  msg["tool_calls"][0]["function"]["name"] == "lookup" &&
                  msg["tool_calls"][0]["function"]["arguments"].get<std::string>().find("first") != std::string::npos &&
                  no_raw_tag,
              "v040-p1-8: parallel_tool_calls=false emits strictly 1 tool call without leaking raw tag");
      }
      backend.set_script(t_two);
      const json anth_no_par = {
          {"model", "qwen4-usability"},
          {"max_tokens", 128},
          {"temperature", 0},
          {"messages", json::array({json{{"role", "user"}, {"content", "call tools"}}})},
          {"tools", json::array({json{{"name", "lookup"},
                                      {"input_schema", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
          {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}},
      };
      auto r_anth_np = cli.Post("/v1/messages", anth_no_par.dump(), "application/json");
      check(r_anth_np && r_anth_np->status == 200, "v040-p1-8: Anthropic disable_parallel_tool_use=true -> 200");
      {
        const json ja = json::parse(r_anth_np->body);
        int n_tu = 0;
        for (const auto& blk : ja["content"]) {
          if (blk.value("type", "") == "tool_use") ++n_tu;
        }
        check(ja["stop_reason"] == "tool_use" && n_tu == 1,
              "v040-p1-8: Anthropic disable_parallel_tool_use=true emits strictly 1 tool_use block");
      }

      // CX P1-8: Streaming /v1/responses `Text A -> Tool call -> Text B` output_index & isolated buffer consistency
      const std::string txt_tc_txt =
          "Alpha\n<tool_call>\n<function=lookup>\n<parameter=q>\nmid\n</parameter>\n</function>\n</tool_call>\nBeta";
      auto t_ttt = tok.encode(txt_tc_txt, true);
      t_ttt.push_back(tok.data().eos);
      backend.set_script(t_ttt);
      const json ttt_req = {
          {"model", "qwen4-usability"},
          {"input", "interleave"},
          {"stream", true},
          {"temperature", 0},
          {"tools", json::array({json{{"type", "function"}, {"name", "lookup"},
                                      {"parameters", {{"type", "object"}, {"properties", {{"q", {{"type", "string"}}}}}}}}})},
      };
      auto r_ttt = cli.Post("/v1/responses", ttt_req.dump(), "application/json");
      check(r_ttt && r_ttt->status == 200, "v040-p1-8: streaming Text A -> Tool call -> Text B -> 200");
      {
        std::vector<std::pair<int, std::string>> added_items;
        std::vector<std::pair<int, std::string>> text_dones;
        json final_comp;
        std::istringstream iss(r_ttt->body);
        std::string line, cur_ev;
        while (std::getline(iss, line)) {
          if (!line.empty() && line.back() == '\r') line.pop_back();
          if (line.rfind("event: ", 0) == 0) {
            cur_ev = line.substr(7);
          } else if (line.rfind("data: ", 0) == 0) {
            const json dj = json::parse(line.substr(6));
            if (cur_ev == "response.output_item.added") {
              added_items.emplace_back(dj["output_index"].get<int>(), dj["item"]["type"].get<std::string>());
            } else if (cur_ev == "response.output_text.done") {
              text_dones.emplace_back(dj["output_index"].get<int>(), dj["text"].get<std::string>());
            } else if (cur_ev == "response.completed") {
              final_comp = dj["response"];
            }
          }
        }
        check(added_items.size() == 3 &&
                  added_items[0] == std::make_pair(0, std::string("message")) &&
                  added_items[1] == std::make_pair(1, std::string("function_call")) &&
                  added_items[2] == std::make_pair(2, std::string("message")),
              "v040-p1-8: Text A -> Tool call -> Text B emits strictly monotonic output_index 0, 1, 2");
        check(text_dones.size() == 2 &&
                  text_dones[0] == std::make_pair(0, std::string("Alpha")) &&
                  text_dones[1] == std::make_pair(2, std::string("Beta")),
              "v040-p1-8: Text A and Text B output_text.done keep isolated per-item text buffers");
        check(final_comp.is_object() && final_comp["model"] == "qwen4-usability" &&
                  final_comp["output"].size() == 3 &&
                  final_comp["output"][0]["type"] == "message" &&
                  final_comp["output"][0]["content"][0]["text"] == "Alpha" &&
                  final_comp["output"][1]["type"] == "function_call" &&
                  final_comp["output"][2]["type"] == "message" &&
                  final_comp["output"][2]["content"][0]["text"] == "Beta",
              "v040-p1-8: response.completed preserves exact [Text A, Tool call, Text B] output order");
      }
    }

    // 2e. Ollama /api/embed (batch + dimensions) & /api/embeddings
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
    {
      // Incomplete split (missing shard 2) must be rejected
      std::ofstream(rtmp / "broken-00001-of-00002.gguf", std::ios::binary) << "BAD";
      // Coexisting (coex, 2) and (coex, 3) split groups
      std::ofstream(rtmp / "coex-00001-of-00002.gguf", std::ios::binary) << "A1";
      std::ofstream(rtmp / "coex-00002-of-00002.gguf", std::ios::binary) << "A2";
      std::ofstream(rtmp / "coex-00001-of-00003.gguf", std::ios::binary) << "B1";
      std::ofstream(rtmp / "coex-00002-of-00003.gguf", std::ios::binary) << "B2";
      std::ofstream(rtmp / "coex-00003-of-00003.gguf", std::ios::binary) << "B3";
      // Single m.gguf + split m.gguf-00001-of-00002.gguf collision
      std::ofstream(rtmp / "m.gguf", std::ios::binary) << "SINGLE";
      std::ofstream(rtmp / "m.gguf-00001-of-00002.gguf", std::ios::binary) << "SP1";
      std::ofstream(rtmp / "m.gguf-00002-of-00002.gguf", std::ios::binary) << "SP2";
      // Repo-slug vs root model conflict
      std::ofstream(rtmp / "org__demo.gguf", std::ios::binary) << "ROOT_DEMO";
      std::ofstream(rtmp / "org__demo" / "inner.gguf", std::ios::binary) << "INNER_DEMO";
      // Multi-model subdir
      std::ofstream(rtmp / "org__multi" / "a.gguf", std::ios::binary) << "MA";
      std::ofstream(rtmp / "org__multi" / "a.gguf.vx_rev", std::ios::binary) << "revA";
      std::ofstream(rtmp / "org__multi" / "b.gguf", std::ios::binary) << "MB";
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

  // 5) Proactive P0-1, P0-2, P0-3 bundle_discovery security & determinism regressions
  {
    const fs::path base = fs::temp_directory_path() / "vx_v040_p0_guards";
    std::error_code ec;
    fs::remove_all(base, ec);

    // P0-1: Cache-external symlink / Windows junction deletion guard
    {
      const fs::path cache_root = base / "cache_p01";
      const fs::path outside_dir = base / "outside_secret";
      fs::create_directories(cache_root, ec);
      fs::create_directories(outside_dir, ec);
      {
        std::ofstream(outside_dir / "victim.gguf", std::ios::binary) << "SECRET_WEIGHTS";
        std::ofstream(outside_dir / "keep.txt", std::ios::binary) << "DO_NOT_DELETE";
      }
      const fs::path link_dir = cache_root / "org__escape";
      bool link_created = false;
#if defined(_WIN32)
      const std::string mk_cmd =
          "cmd.exe /c mklink /J \"" + link_dir.string() + "\" \"" + outside_dir.string() + "\" >NUL 2>&1";
      link_created = (std::system(mk_cmd.c_str()) == 0);
#else
      fs::create_directory_symlink(outside_dir, link_dir, ec);
      link_created = !ec;
#endif
      check(link_created, "v040-p0-1: created test directory junction/symlink pointing outside cache root");
      if (link_created) {
        const auto scanned = vx::serve::scan_serve_models_dir(cache_root);
        check(scanned.empty(), "v040-p0-1: scan_serve_models_dir refuses to traverse cache-escaping junction/symlink");
        std::string rid, rerr;
        check(!vx::serve::remove_cached_serve_model("hf:org/escape", rid, rerr, cache_root) &&
                  rerr.find("outside cache") != std::string::npos,
              "v040-p0-1: remove_cached_serve_model(hf:org/escape) refuses cache-escaping junction/symlink");
        check(!vx::serve::remove_cached_serve_model("org__escape", rid, rerr, cache_root),
              "v040-p0-1: remove_cached_serve_model(org__escape) refuses cache-escaping junction/symlink");
        check(!vx::serve::remove_cached_serve_model("org__escape/victim", rid, rerr, cache_root),
              "v040-p0-1: remove_cached_serve_model(org__escape/victim) refuses deleting through junction/symlink");
        check(fs::exists(outside_dir / "victim.gguf", ec) && fs::exists(outside_dir / "keep.txt", ec),
              "v040-p0-1: external files remain 100% untouched");
        // Remove ONLY the junction/symlink entry itself before base cleanup.
        fs::remove(link_dir, ec);
      }
    }

    // P0-2: Stable directory-qualified IDs for subdirectory models + strict bare-short-stem rm
    {
      const fs::path cache_p02 = base / "cache_p02";
      fs::create_directories(cache_p02 / "b__repo", ec);
      {
        std::ofstream(cache_p02 / "b__repo" / "m.gguf", std::ios::binary) << "B_MODEL";
      }
      const auto s1 = vx::serve::scan_serve_models_dir(cache_p02);
      check(s1.size() == 1 && s1[0].model_id == "b__repo/m",
            "v040-p0-2: lone subdirectory model gets stable directory-qualified ID 'b__repo/m'");

      fs::create_directories(cache_p02 / "a__repo", ec);
      {
        std::ofstream(cache_p02 / "a__repo" / "m.gguf", std::ios::binary) << "A_MODEL";
      }
      const auto s2 = vx::serve::scan_serve_models_dir(cache_p02);
      auto has_id2 = [&](std::string_view id) {
        return std::any_of(s2.begin(), s2.end(), [&](const auto& b) { return b.model_id == id; });
      };
      check(s2.size() == 2 && has_id2("a__repo/m") && has_id2("b__repo/m"),
            "v040-p0-2: adding a__repo/m.gguf never shifts b__repo/m's canonical ID");

      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("m", rid, rerr, cache_p02) &&
                rerr.find("ambiguous") != std::string::npos &&
                fs::exists(cache_p02 / "a__repo" / "m.gguf", ec) &&
                fs::exists(cache_p02 / "b__repo" / "m.gguf", ec),
            "v040-p0-2: bare short stem 'm' refused as ambiguous when multiple subdirs contain m.gguf");

      // Exact root match takes precedence over subdir models
      {
        std::ofstream(cache_p02 / "m.gguf", std::ios::binary) << "ROOT_MODEL";
      }
      check(vx::serve::remove_cached_serve_model("m", rid, rerr, cache_p02) &&
                rid == "m" && !fs::exists(cache_p02 / "m.gguf", ec) &&
                fs::exists(cache_p02 / "a__repo" / "m.gguf", ec) &&
                fs::exists(cache_p02 / "b__repo" / "m.gguf", ec),
            "v040-p0-2: bare short stem 'm' deletes exact root match without touching subdir models");

      // Explicit qualified ID deletes only a__repo/m; then bare 'm' is strictly unique and deletes b__repo/m
      check(vx::serve::remove_cached_serve_model("a__repo/m", rid, rerr, cache_p02) &&
                rid == "a__repo/m" && !fs::exists(cache_p02 / "a__repo", ec) &&
                fs::exists(cache_p02 / "b__repo" / "m.gguf", ec),
            "v040-p0-2: qualified ID 'a__repo/m' deletes only a__repo/m and prunes empty dir");
      check(vx::serve::remove_cached_serve_model("m", rid, rerr, cache_p02) &&
                rid == "b__repo/m" && !fs::exists(cache_p02 / "b__repo", ec),
            "v040-p0-2: bare short stem 'm' succeeds once strictly unique across cache");
    }

    // P0-3: Duplicate / inconsistent split shard index guard + exact 1-per-index verified shard_paths
    {
      const fs::path cache_p03 = base / "cache_p03";
      fs::create_directories(cache_p03 / "good", ec);
      fs::create_directories(cache_p03 / "bad_oor", ec);
      fs::create_directories(cache_p03 / "bad_dup", ec);
      {
        std::ofstream(cache_p03 / "good" / "ok-00001-of-00002.gguf", std::ios::binary) << "S1";
        std::ofstream(cache_p03 / "good" / "ok-00002-of-00002.gguf", std::ios::binary) << "S2";
        std::ofstream(cache_p03 / "bad_oor" / "oor-00001-of-00002.gguf", std::ios::binary) << "O1";
        std::ofstream(cache_p03 / "bad_oor" / "oor-00002-of-00002.gguf", std::ios::binary) << "O2";
        std::ofstream(cache_p03 / "bad_oor" / "oor-00003-of-00002.gguf", std::ios::binary) << "O3";
        std::ofstream(cache_p03 / "bad_dup" / "dup-00001-of-00002.gguf", std::ios::binary) << "D1";
        std::ofstream(cache_p03 / "bad_dup" / "dup-00002-of-00002.gguf", std::ios::binary) << "D2a";
        std::ofstream(cache_p03 / "bad_dup" / "dup-00002-of-00002.GGUF", std::ios::binary) << "D2b";
      }
      const auto b_ok = vx::serve::discover_serve_bundle(cache_p03 / "good" / "ok-00001-of-00002.gguf");
      check(b_ok.shard_count == 2 && b_ok.shard_paths.size() == 2,
            "v040-p0-3: valid split GGUF populates exact 1-per-index verified shard_paths");
      check(vx::serve::discover_serve_bundle(cache_p03 / "bad_oor" / "oor-00001-of-00002.gguf").model_path.empty(),
            "v040-p0-3: split GGUF with out-of-range shard index rejected from discovery");
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("bad_oor/oor-00001-of-00002", rid, rerr, cache_p03) &&
                fs::exists(cache_p03 / "bad_oor" / "oor-00001-of-00002.gguf", ec) &&
                fs::exists(cache_p03 / "bad_oor" / "oor-00003-of-00002.gguf", ec),
            "v040-p0-3: remove_cached_serve_model refuses inconsistent split group without deleting shards");

      int dup_entries = 0;
      for (const auto& de : fs::directory_iterator(cache_p03 / "bad_dup", ec)) {
        if (de.is_regular_file(ec)) ++dup_entries;
      }
      if (dup_entries == 3) {
        // Case-sensitive filesystem: both `.gguf` and `.GGUF` shard 2 exist simultaneously!
        check(vx::serve::discover_serve_bundle(cache_p03 / "bad_dup" / "dup-00001-of-00002.gguf").model_path.empty(),
              "v040-p0-3: duplicate shard index (.gguf + .GGUF) rejected from discovery");
        check(!vx::serve::remove_cached_serve_model("bad_dup/dup-00001-of-00002", rid, rerr, cache_p03) &&
                  rerr.find("duplicate shard") != std::string::npos &&
                  fs::exists(cache_p03 / "bad_dup" / "dup-00002-of-00002.gguf", ec) &&
                  fs::exists(cache_p03 / "bad_dup" / "dup-00002-of-00002.GGUF", ec),
              "v040-p0-3: duplicate shard index group refused in remove_cached_serve_model");
      }
      check(vx::serve::remove_cached_serve_model("good/ok-00001-of-00002", rid, rerr, cache_p03) &&
                !fs::exists(cache_p03 / "good", ec),
            "v040-p0-3: valid split GGUF deletes exact verified shard_paths and prunes empty dir");
    }

    fs::remove_all(base, ec);
  }

  // 6) Proactive CX P1-9 regressions:
  //    - Strict lock ordering (swap_mu before state_mu): shutdown while load_initial_api holds swap_mu and
  //      concurrent /v1/models/load waits on load_cv MUST NOT deadlock!
  //    - Single-model mode without reload/swap handler: POST /v1/models/unload returns 501 without bricking server.
  //    - Router Mode: unknown model B returns 404 BEFORE unloading live model A; cataloged model B auto-swaps on /v1/responses.
  {
    const std::string tmpl_src =
        "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    auto vd = make_test_vocab(tmpl_src);
    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
    auto trie = make_trie(tok);
    ScriptedBackend bA(tok.n_vocab(), tok.data().eos);
    ScriptedBackend bB(tok.n_vocab(), tok.data().eos);
    vx::serve::SchedConfig sc;
    sc.max_active = 2;
    sc.park_slots = 0;
    vx::serve::Scheduler schedA(bA, sc);
    vx::serve::Scheduler schedB(bB, sc);
    vx::serve::ApiConfig acA;
    acA.model_id = "router-model-a";
    acA.reuse = false;
    vx::serve::ApiConfig acB;
    acB.model_id = "router-model-b";
    acB.reuse = false;
    vx::serve::Api apiA(schedA, tok, &tmpl, trie, acA);
    vx::serve::Api apiB(schedB, tok, &tmpl, trie, acB);

    // 6a. Shutdown deadlock regression (`state_mu` -> `swap_mu` inversion eliminated)
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);
      svr.set_loading_state(true, "router-model-a");
      svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(&apiB);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded"})"};
      });
      svr.start();
      const int port = svr.port();

      std::string init_err;
      std::thread init_th([&]() {
        (void)svr.load_initial_api(
            "router-model-a",
            [&]() -> vx::serve::Api* {
              std::this_thread::sleep_for(std::chrono::milliseconds(150));
              return &apiA;
            },
            init_err);
      });
      std::this_thread::sleep_for(std::chrono::milliseconds(20));

      std::atomic<bool> req_done{false};
      std::thread wait_req([&]() {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(5);
        (void)c.Post("/v1/models/load", R"({"model":"router-model-b"})", "application/json");
        req_done.store(true, std::memory_order_release);
      });
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      const auto t0 = std::chrono::steady_clock::now();
      svr.stop();
      init_th.join();
      wait_req.join();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      check(req_done.load() && ms < 3000.0,
            "v040-p1-9: shutdown during load_initial_api + waiting /v1/models/load finishes cleanly with zero deadlock");
    }

    // 6b. Single-model mode without reload/swap handler refuses /v1/models/unload (501) without bricking server
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(apiA, hc);
      std::atomic<int> unload_calls{0};
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        ++unload_calls;
        publish(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded"})"};
      });
      svr.start();
      httplib::Client c("127.0.0.1", svr.port());
      c.set_read_timeout(5);
      auto ru = c.Post("/v1/models/unload", "{}", "application/json");
      check(ru && ru->status == 501 && unload_calls.load() == 0,
            "v040-p1-9: single-model server without reload callback returns 501 on /v1/models/unload");
      auto rh = c.Get("/health");
      check(rh && rh->status == 200 && json::parse(rh->body)["status"] == "ok",
            "v040-p1-9: single-model server remains healthy and unbricked after refused unload");
      svr.stop();
    }

    // 6c. Router Mode: unknown model B returns 404 BEFORE unloading live model A; known B auto-swaps on /v1/responses
    {
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(apiA, hc);
      svr.set_model_catalog({
          vx::serve::HttpModelEntry{"router-model-a", vx::serve::ModelMeta{}, true},
          vx::serve::HttpModelEntry{"router-model-b", vx::serve::ModelMeta{}, false},
      });
      std::atomic<int> swap_invocations{0};
      svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        ++swap_invocations;
        const auto j = json::parse(body);
        const std::string target = j.value("model", "");
        if (target == "router-model-a") {
          publish(&apiA);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"router-model-a","loaded":true})"};
        }
        if (target == "router-model-b") {
          publish(&apiB);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"router-model-b","loaded":true})"};
        }
        return vx::serve::HttpReply{404, "application/json", R"({"error":{"code":"model_not_found"}})"};
      });
      svr.start();
      httplib::Client c("127.0.0.1", svr.port());
      c.set_read_timeout(5);

      // Unknown model on /v1/models/load, /v1/responses, /v1/chat/completions -> 404 WITHOUT calling swap or unloading A!
      auto r_unk_load = c.Post("/v1/models/load", R"({"model":"nonexistent-b"})", "application/json");
      auto r_unk_resp = c.Post("/v1/responses", R"({"model":"nonexistent-b","input":"hi"})", "application/json");
      auto r_unk_chat = c.Post("/v1/chat/completions", R"({"model":"nonexistent-b","messages":[{"role":"user","content":"hi"}]})", "application/json");
      check(r_unk_load && r_unk_load->status == 404 &&
                r_unk_resp && r_unk_resp->status == 404 &&
                r_unk_chat && r_unk_chat->status == 404 &&
                swap_invocations.load() == 0,
            "v040-p1-9: Router Mode returns 404 for unknown model B without touching or unloading live model A");

      // Verify live model A is still loaded and serving
      auto tA = tok.encode("FromA", true);
      tA.push_back(tok.data().eos);
      bA.set_script(tA);
      auto r_a = c.Post("/v1/responses", R"({"model":"router-model-a","input":"hi","temperature":0})", "application/json");
      check(r_a && r_a->status == 200 && json::parse(r_a->body)["model"] == "router-model-a" &&
                json::parse(r_a->body)["output_text"] == "FromA",
            "v040-p1-9: live model A stays active and serves requests after unknown-model 404");

      // Cataloged model B on /v1/responses triggers transparent Router swap and reports actual model B
      auto tB = tok.encode("FromB", true);
      tB.push_back(tok.data().eos);
      bB.set_script(tB);
      auto r_b = c.Post("/v1/responses", R"({"model":"router-model-b","input":"hi","temperature":0})", "application/json");
      check(r_b && r_b->status == 200 && swap_invocations.load() == 1 &&
                json::parse(r_b->body)["model"] == "router-model-b" &&
                json::parse(r_b->body)["output_text"] == "FromB",
            "v040-p1-8/p1-9: Router Mode auto-swaps to cataloged model B on /v1/responses and reports runtime model_id");
      svr.stop();
    }

    schedA.stop();
    schedB.stop();
  }

  // 7) Codex Round 1 Comprehensive Regressions (VoltaXceed R1 P0-1..P1-11 + AX R1 + BX R1)
  {
    // 7a. bundle_discovery: P0-1 (DS41 partial-owned delete preserving notes.txt & other/B.gguf),
    //     P0-2 (unified list/rm external ./models collision refusal), BX P0-1 (root dup-ext ambiguity),
    //     P0-3 (4-digit/6-digit uppercase split GGUF + partial delete failure), P1-8 (DFlash2 dir != drafter_path),
    //     P1-9 (DS41 aux GGUFs excluded), BX P1-16 (manifest.json + .vxds), BX P1-19 (nested subdir not skipped).
    {
      const fs::path cbase = fs::temp_directory_path() / "vx_codex_r1_disc";
      std::error_code ec;
      fs::remove_all(cbase, ec);

      // P0-1 + BX P1-16 + BX P1-19: DS41 dir with manifest.json + unrelated notes.txt + nested other/B.gguf
      const fs::path ds_cache = cbase / "ds_cache";
      fs::create_directories(ds_cache / "ds" / "other", ec);
      {
        std::ofstream(ds_cache / "ds" / "core.vxds", std::ios::binary) << "DS41_CORE";
        std::ofstream(ds_cache / "ds" / "manifest.json", std::ios::binary) << R"({"format":"vxds"})";
        std::ofstream(ds_cache / "ds" / "notes.txt", std::ios::binary) << "KEEP_ME";
        std::ofstream(ds_cache / "ds" / "other" / "B.gguf", std::ios::binary) << "OTHER_GGUF";
      }
      const auto ds_scan = vx::serve::scan_serve_models_dir(ds_cache);
      auto has_ds = [&](std::string_view id) {
        return std::any_of(ds_scan.begin(), ds_scan.end(), [&](const auto& b) { return b.model_id == id; });
      };
      check(has_ds("ds") && has_ds("ds/other/B"),
            "codex-r1 P0-1/BX-P1-16/BX-P1-19: DS41 bundle and nested other/B.gguf both discovered");
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds", rid, rerr, ds_cache) &&
                !fs::exists(ds_cache / "ds" / "core.vxds", ec) &&
                !fs::exists(ds_cache / "ds" / "manifest.json", ec) &&
                fs::exists(ds_cache / "ds" / "notes.txt", ec) &&
                fs::exists(ds_cache / "ds" / "other" / "B.gguf", ec),
            "codex-r1 P0-1: vx rm ds deletes ONLY DS41 owned files and preserves notes.txt & other/B.gguf");

      // P0-2: cache/other/m.gguf + external models/m.gguf -> vx rm m refused!
      const fs::path p02_cache = cbase / "p02_cache";
      const fs::path p02_ext = cbase / "p02_ext_models";
      fs::create_directories(p02_cache / "other", ec);
      fs::create_directories(p02_ext, ec);
      {
        std::ofstream(p02_cache / "other" / "m.gguf", std::ios::binary) << "CACHE_M";
        std::ofstream(p02_ext / "m.gguf", std::ios::binary) << "EXT_M";
      }
      const auto p02_listed = vx::serve::list_cached_serve_models({p02_ext}, p02_cache);
      check(p02_listed.size() == 2, "codex-r1 P0-2: list_cached_serve_models shows both cache and external model");
      check(!vx::serve::remove_cached_serve_model("m", rid, rerr, p02_cache, {p02_ext}) &&
                fs::exists(p02_cache / "other" / "m.gguf", ec) &&
                fs::exists(p02_ext / "m.gguf", ec),
            "codex-r1 P0-2: remove_cached_serve_model refuses bare 'm' when external ./models/m.gguf matches exact ID");

      // BX P0-1: root m.gguf + m.fitq + org/m.gguf -> vx rm m refused as ambiguous!
      const fs::path bxp01 = cbase / "bxp01_cache";
      fs::create_directories(bxp01 / "org", ec);
      {
        std::ofstream(bxp01 / "m.gguf", std::ios::binary) << "R_GGUF";
        std::ofstream(bxp01 / "m.fitq", std::ios::binary) << "R_FITQ";
        std::ofstream(bxp01 / "org" / "m.gguf", std::ios::binary) << "ORG_M";
      }
      check(!vx::serve::remove_cached_serve_model("m", rid, rerr, bxp01) &&
                rerr.find("ambiguous") != std::string::npos &&
                fs::exists(bxp01 / "m.gguf", ec) &&
                fs::exists(bxp01 / "m.fitq", ec) &&
                fs::exists(bxp01 / "org" / "m.gguf", ec),
            "codex-r1 BX-P0-1: bare 'm' refused as ambiguous when root m.gguf + m.fitq + org/m.gguf coexist");

      // P0-3: 4-digit uppercase split GGUF (`demo-0001-OF-0002.GGUF`) + partial delete error
      const fs::path p03 = cbase / "p03_split4";
      fs::create_directories(p03 / "s4", ec);
      {
        std::ofstream(p03 / "s4" / "demo-0001-OF-0002.GGUF", std::ios::binary) << "FOUR1";
        std::ofstream(p03 / "s4" / "demo-0002-OF-0002.GGUF", std::ios::binary) << "FOUR2";
      }
      const auto s4_scan = vx::serve::scan_serve_models_dir(p03);
      check(s4_scan.size() == 1 && s4_scan[0].shard_count == 2 && s4_scan[0].shard_paths.size() == 2,
            "codex-r1 P0-3: 4-digit uppercase split GGUF discovered as single 2-shard bundle");
#if defined(_WIN32)
      {
        // Hold an open handle on shard 2 so DeleteFile fails on Windows -> must return false (never partial success)!
        std::ifstream lock_s2(p03 / "s4" / "demo-0002-OF-0002.GGUF", std::ios::binary);
        check(!vx::serve::remove_cached_serve_model("s4/demo-0001-OF-0002", rid, rerr, p03) &&
                  rerr.find("partial split GGUF deletion failed") != std::string::npos,
              "codex-r1 P0-3: partial shard deletion returns false with error instead of silent success");
      }
#endif
      // Re-create shard 1 if Windows deleted shard 1 before failing on locked shard 2, then verify clean full delete
      if (!fs::exists(p03 / "s4" / "demo-0001-OF-0002.GGUF", ec)) {
        std::ofstream(p03 / "s4" / "demo-0001-OF-0002.GGUF", std::ios::binary) << "FOUR1";
      }
      check(vx::serve::remove_cached_serve_model("s4/demo-0001-OF-0002", rid, rerr, p03) &&
                !fs::exists(p03 / "s4", ec),
            "codex-r1 P0-3: unlocked 4-digit uppercase split GGUF deletes all shards and prunes dir");

      // P1-8: DFlash2 HF dir separated from file-based `drafter_path`
      const fs::path p18 = cbase / "p18_dflash";
      fs::create_directories(p18 / "qwen-dflash2-drafter", ec);
      {
        std::ofstream(p18 / "main-Q4_K_M.gguf", std::ios::binary) << "MAIN";
        std::ofstream(p18 / "qwen-dflash2-drafter" / "config.json", std::ios::binary) << R"({"architectures":["DFlash2"]})";
        std::ofstream(p18 / "qwen-dflash2-drafter" / "model.safetensors", std::ios::binary) << "ST";
      }
      const auto b_d2 = vx::serve::discover_serve_bundle(p18, false, false);
      check(b_d2.drafter_path.empty() && !b_d2.dflash_dir.empty() &&
                b_d2.dflash_dir.filename() == "qwen-dflash2-drafter",
            "codex-r1 P1-8: DFlash2 HF directory populates dflash_dir and leaves file drafter_path empty");

      // P1-9: DS41 auxiliary GGUFs excluded from standalone runnable catalog
      const fs::path p19 = cbase / "p19_aux";
      fs::create_directories(p19, ec);
      {
        std::ofstream(p19 / "VX-DeepSeek-V4.1-Engram.gguf", std::ios::binary) << "ENG";
        std::ofstream(p19 / "VX-DeepSeek-V4.1-DSpark.gguf", std::ios::binary) << "DSP";
        std::ofstream(p19 / "VX-DeepSeek-V4.1-Vision.gguf", std::ios::binary) << "VIS";
      }
      check(vx::serve::scan_serve_models_dir(p19).empty(),
            "codex-r1 P1-9: standalone DS41 Engram/DSpark/Vision GGUFs excluded from runnable catalog");

      // BX P1-19: Nested subdir coexistence (`org/a.gguf` + `org/repo/b.gguf`)
      const fs::path p19n = cbase / "p19_nested";
      fs::create_directories(p19n / "org" / "repo", ec);
      {
        std::ofstream(p19n / "org" / "a.gguf", std::ios::binary) << "A";
        std::ofstream(p19n / "org" / "repo" / "b.gguf", std::ios::binary) << "B";
      }
      const auto sn = vx::serve::scan_serve_models_dir(p19n);
      auto has_sn = [&](std::string_view id) {
        return std::any_of(sn.begin(), sn.end(), [&](const auto& b) { return b.model_id == id; });
      };
      check(sn.size() == 2 && has_sn("org/a") && has_sn("org/repo/b"),
            "codex-r1 BX-P1-19: nested org/a.gguf and org/repo/b.gguf both discovered");

      // P1-10 + AX P1-10 + AX P1-13 + BX P1-10 + BX P1-14: Config arrays, alias precedence, conflict rejection, --no-vision
      const fs::path cfg_j = cbase / "arr.json";
      const fs::path cfg_t = cbase / "arr.toml";
      {
        std::ofstream(cfg_j, std::ios::binary)
            << R"({"models_dir":["dirA","dirB"],"max_context":"auto","alias":"cfg-alias"})";
        std::ofstream(cfg_t, std::ios::binary)
            << "models_dir = [\"dirT1\", \"dirT2\"]\nmax_context = \"auto\"\nalias = \"cfg-t\"\n";
      }
      std::map<std::string, std::string> kv_j, kv_t;
      std::string cfg_err;
      check(vx::serve::load_serve_config_file(cfg_j, kv_j, cfg_err) && kv_j["models-dir"] == "dirA\ndirB",
            "codex-r1 AX-P1-13: JSON models_dir array joins with newline");
      check(vx::serve::load_serve_config_file(cfg_t, kv_t, cfg_err) && kv_t["models-dir"] == "dirT1\ndirT2",
            "codex-r1 AX-P1-13: TOML models_dir array joins with newline");

      auto run_parse = [](std::vector<std::string> args) {
        std::vector<char*> ptrs;
        for (auto& s : args) ptrs.push_back(s.data());
        return vx::serve::parse_serve_argv(static_cast<int>(ptrs.size()), ptrs.data(), 0);
      };
      const auto p_ov = run_parse({"--config", cfg_j.string(), "--ctx", "4096", "--alias", "cli-alias", "--no-vision",
                                   "--cors", "https://app.local"});
      check(p_ov.at("ctx") == "4096" && !p_ov.count("ctx-auto") &&
                p_ov.at("model-id") == "cli-alias" &&
                p_ov.at("mmproj") == "off" && p_ov.at("vision") == "0" &&
                p_ov.at("cors-allow-origin") == "https://app.local",
            "codex-r1 P1-10/BX-P1-10/BX-P1-14: config max_context=auto + CLI --ctx 4096 clears ctx-auto, --alias overrides cleanly, --no-vision sets mmproj=off");

      auto parse_throws = [&](std::vector<std::string> args) {
        try {
          (void)run_parse(std::move(args));
          return false;
        } catch (const std::exception&) {
          return true;
        }
      };
      check(parse_throws({"--ctx", "1024", "--max-context", "auto"}),
            "codex-r1 AX-P1-10: conflicting --ctx 1024 and --max-context auto throws");
      check(parse_throws({"--split", "1,1", "--tensor-split", "2,1"}),
            "codex-r1 AX-P1-10: conflicting --split and --tensor-split throws");

      fs::remove_all(cbase, ec);
    }

    // 7b. Live HTTP Server: P0-5 explicit CORS opt-in, P1-1 single-model /health & /v1/models loaded:true,
    //     P1-3/P1-4 streaming lease & cancelled Responses SSE, P1-5 shared ResponseStore across A->B->A swaps,
    //     P1-6 Ollama Router auto-swap + :latest strip, P1-7 /v1/models active outside catalog,
    //     AX P1-1 all routes with 2 distinct Apis, AX P1-5 sequence_number + content_part.added/done,
    //     AX P1-7 instructions non-leak & real system message preservation.
    {
      const std::string tmpl_src =
          "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      auto vd = make_test_vocab(tmpl_src);
      vx::serve::Tokenizer tok(vd);
      vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
      auto trie = make_trie(tok);

      struct RouterTestBackend final : ScriptedBackend {
        std::atomic<int> delay_ms{0};
        explicit RouterTestBackend(int32_t nv, int32_t eos_id) : ScriptedBackend(nv, eos_id) {
          bi.embeddings = true;
          bi.n_embd = 8;
        }
        void decode(std::vector<vx::serve::DecodeItem>& items) override {
          const int d = delay_ms.load(std::memory_order_relaxed);
          if (d > 0) std::this_thread::sleep_for(std::chrono::milliseconds(d));
          ScriptedBackend::decode(items);
        }
        bool compute_embedding(const std::vector<int32_t>& tokens, std::vector<float>& out, std::string&) override {
          out.assign(8, 0.25f);
          if (!tokens.empty()) out[0] = static_cast<float>(tokens[0] % 7 + 1);
          return true;
        }
      };

      RouterTestBackend bA(tok.n_vocab(), tok.data().eos);
      RouterTestBackend bB(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc;
      sc.max_active = 4;
      sc.park_slots = 0;
      vx::serve::Scheduler schedA(bA, sc);
      vx::serve::Scheduler schedB(bB, sc);

      // Explicit CORS opt-in test (P0-5)
      {
        vx::serve::ApiConfig ac_cors;
        ac_cors.model_id = "single-m";
        vx::serve::Api api_cors(schedA, tok, &tmpl, trie, ac_cors);
        vx::serve::HttpConfig hc_cors;
        hc_cors.host = "127.0.0.1";
        hc_cors.port = 0;
        hc_cors.threads = 4;
        hc_cors.cors_allow_origin = "https://ui.example";
        vx::serve::HttpServer svr_cors(api_cors, hc_cors);
        svr_cors.start();
        httplib::Client cli_c("127.0.0.1", svr_cors.port());
        cli_c.set_read_timeout(5);
        auto rh = cli_c.Get("/health");
        check(rh && rh->status == 200 &&
                  rh->get_header_value("Access-Control-Allow-Origin") == "https://ui.example" &&
                  rh->get_header_value("Access-Control-Allow-Methods").find("DELETE") != std::string::npos,
              "codex-r1 P0-5: explicit cors_allow_origin emits configured header and DELETE method");
        const json hj = json::parse(rh->body);
        check(hj["loaded"] == true && hj["model"] == "single-m",
              "codex-r1 P1-1: single-model /health reports loaded=true and active model ID");
        auto rm = cli_c.Get("/v1/models");
        check(rm && rm->status == 200 && json::parse(rm->body)["data"][0]["loaded"] == true,
              "codex-r1 P1-1: single-model /v1/models includes loaded=true");
        auto rm1 = cli_c.Get("/v1/models/single-m");
        check(rm1 && rm1->status == 200 && json::parse(rm1->body)["loaded"] == true,
              "codex-r1 P1-1: single-model /v1/models/{id} includes loaded=true");
        auto ropt = cli_c.Options("/v1/models");
        check(ropt && ropt->status == 204 &&
                  ropt->get_header_value("Access-Control-Allow-Origin") == "https://ui.example",
              "codex-r1 P0-5: explicit CORS handles OPTIONS preflight with 204");
        svr_cors.stop();
      }

      // Dual-Api Router server with shared ResponseStore
      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 8;
      vx::serve::HttpServer svr(static_cast<vx::serve::Api*>(nullptr), hc);

      vx::serve::ApiConfig acA;
      acA.model_id = "model-a";
      acA.reuse = false;
      acA.response_store = svr.response_store();
      vx::serve::ApiConfig acB;
      acB.model_id = "model-b";
      acB.reuse = false;
      acB.response_store = svr.response_store();
      vx::serve::Api apiA(schedA, tok, &tmpl, trie, acA);
      vx::serve::Api apiB(schedB, tok, &tmpl, trie, acB);

      // P1-7: Active model outside catalog must produce valid JSON object in /v1/models data[0]
      svr.set_model_catalog({vx::serve::HttpModelEntry{"model-b", vx::serve::ModelMeta{}, false}});
      svr.publish_api(&apiA);
      svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        const auto j = json::parse(body);
        const std::string target = j.value("model", "");
        if (target == "model-a") {
          publish(nullptr);
          publish(&apiA);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"model-a","loaded":true})"};
        }
        if (target == "model-b") {
          publish(nullptr);
          publish(&apiB);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","model":"model-b","loaded":true})"};
        }
        return vx::serve::HttpReply{404, "application/json", R"({"error":{"code":"model_not_found"}})"};
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(15);

      {
        auto rm_out = cli.Get("/v1/models");
        check(rm_out && rm_out->status == 200, "codex-r1 P1-7: GET /v1/models with active outside catalog -> 200");
        const json mj = json::parse(rm_out->body);
        check(mj["data"].is_array() && mj["data"].size() == 2 &&
                  mj["data"][0].is_object() && mj["data"][0]["id"] == "model-a" && mj["data"][0]["loaded"] == true &&
                  mj["data"][1].is_object() && mj["data"][1]["id"] == "model-b" && mj["data"][1]["loaded"] == false,
              "codex-r1 P1-7: active model outside catalog inserted as valid JSON object");
      }

      // Now include both model-a and model-b in catalog
      svr.set_model_catalog({
          vx::serve::HttpModelEntry{"model-a", vx::serve::ModelMeta{}, true},
          vx::serve::HttpModelEntry{"model-b", vx::serve::ModelMeta{}, false},
      });

      // AX P1-5: Responses SSE emits sequence_number (0,1,2...) and content_part.added/done around output_text
      {
        auto ts = tok.encode("Hello", true);
        ts.push_back(tok.data().eos);
        bA.set_script(ts);
        auto rs = cli.Post("/v1/responses", R"({"model":"model-a","input":"hi","stream":true,"temperature":0})", "application/json");
        check(rs && rs->status == 200, "codex-r1 AX-P1-5: streaming /v1/responses -> 200");
        std::istringstream iss(rs->body);
        std::string line, cur_ev;
        int expected_seq = 0;
        bool seq_ok = true;
        int idx_part_added = -1, idx_text_delta = -1, idx_text_done = -1, idx_part_done = -1, ev_num = 0;
        while (std::getline(iss, line)) {
          if (!line.empty() && line.back() == '\r') line.pop_back();
          if (line.rfind("event: ", 0) == 0) {
            cur_ev = line.substr(7);
          } else if (line.rfind("data: ", 0) == 0) {
            const json dj = json::parse(line.substr(6));
            if (!dj.contains("sequence_number") || !dj["sequence_number"].is_number_integer() ||
                dj["sequence_number"].get<int>() != expected_seq) {
              seq_ok = false;
            }
            ++expected_seq;
            if (cur_ev == "response.content_part.added" && idx_part_added < 0) idx_part_added = ev_num;
            if (cur_ev == "response.output_text.delta" && idx_text_delta < 0) idx_text_delta = ev_num;
            if (cur_ev == "response.output_text.done" && idx_text_done < 0) idx_text_done = ev_num;
            if (cur_ev == "response.content_part.done" && idx_part_done < 0) idx_part_done = ev_num;
            ++ev_num;
          }
        }
        check(seq_ok && expected_seq >= 6 &&
                  idx_part_added >= 0 && idx_text_delta > idx_part_added &&
                  idx_text_done > idx_text_delta && idx_part_done > idx_text_done,
              "codex-r1 AX-P1-5: Responses SSE emits monotonic sequence_number and content_part.added/done");
      }

      // AX P1-7: Ephemeral `instructions` does NOT leak into next previous_response_id turn & real `system` preserved
      std::string id_from_a;
      {
        auto t1 = tok.encode("Reply1", true);
        t1.push_back(tok.data().eos);
        bA.set_script(t1);
        const json turn1 = {
            {"model", "model-a"},
            {"instructions", "EPHEMERAL_INST_ONLY"},
            {"input", json::array({
                          json{{"role", "system"}, {"content", "REAL_PERSISTENT_SYS"}},
                          json{{"role", "user"}, {"content", "hello"}},
                      })},
            {"temperature", 0},
        };
        auto r1 = cli.Post("/v1/responses", turn1.dump(), "application/json");
        check(r1 && r1->status == 200, "codex-r1 AX-P1-7: turn 1 with instructions + system -> 200");
        id_from_a = json::parse(r1->body)["id"].get<std::string>();

        auto t2 = tok.encode("Reply2", true);
        t2.push_back(tok.data().eos);
        bA.set_script(t2);
        const json turn2 = {
            {"model", "model-a"},
            {"previous_response_id", id_from_a},
            {"input", "next"},
            {"temperature", 0},
        };
        auto r2 = cli.Post("/v1/responses", turn2.dump(), "application/json");
        check(r2 && r2->status == 200, "codex-r1 AX-P1-7: turn 2 with previous_response_id -> 200");
        std::string decoded_prompt;
        {
          std::lock_guard lk(bA.mu);
          for (int32_t tid : bA.last_prompt) decoded_prompt += tok.token_bytes(tid);
        }
        check(decoded_prompt.find("REAL_PERSISTENT_SYS") != std::string::npos &&
                  decoded_prompt.find("EPHEMERAL_INST_ONLY") == std::string::npos,
              "codex-r1 AX-P1-7: turn 2 preserves real system message and does NOT leak turn 1 instructions");
      }

      // P1-5 + AX P1-1 + P1-6: Swap A -> B across /v1/embeddings, /v1/messages, Ollama /api/*, and ResponseStore persistence!
      {
        // /v1/embeddings auto-swaps to model-b
        auto re_b = cli.Post("/v1/embeddings", R"({"model":"model-b","input":"embed me"})", "application/json");
        check(re_b && re_b->status == 200 && json::parse(re_b->body)["model"] == "model-b",
              "codex-r1 AX-P1-1: POST /v1/embeddings auto-swaps to model-b");

        // While model-b is active, GET /v1/responses/{id_from_a} STILL returns 200 (shared server ResponseStore),
        // and cross-model previous_response_id on model-b is rejected with 400!
        auto rg_across = cli.Get(("/v1/responses/" + id_from_a).c_str());
        check(rg_across && rg_across->status == 200 && json::parse(rg_across->body)["model"] == "model-a",
              "codex-r1 P1-5: GET /v1/responses/{id} survives model swap A -> B");
        auto r_cross = cli.Post("/v1/responses",
                                json{{"model", "model-b"}, {"previous_response_id", id_from_a}, {"input", "cross"}}.dump(),
                                "application/json");
        check(r_cross && r_cross->status == 400,
              "codex-r1 P1-5: cross-model previous_response_id rejected with 400");

        // /v1/messages auto-swaps back to model-a
        auto tm = tok.encode("AnthA", true);
        tm.push_back(tok.data().eos);
        bA.set_script(tm);
        auto rm_a = cli.Post("/v1/messages",
                             R"({"model":"model-a","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})",
                             "application/json");
        check(rm_a && rm_a->status == 200 && json::parse(rm_a->body)["model"] == "model-a",
              "codex-r1 AX-P1-1: POST /v1/messages auto-swaps to model-a");

        // Back on model-a: previous_response_id from BEFORE A->B->A swap still works!
        auto ta_back = tok.encode("StillHere", true);
        ta_back.push_back(tok.data().eos);
        bA.set_script(ta_back);
        auto r_back = cli.Post("/v1/responses",
                               json{{"model", "model-a"}, {"previous_response_id", id_from_a}, {"input", "after swap"}, {"temperature", 0}}.dump(),
                               "application/json");
        check(r_back && r_back->status == 200 && json::parse(r_back->body)["output_text"] == "StillHere",
              "codex-r1 P1-5: previous_response_id history preserved across A -> B -> A swaps");

        // P1-6: Ollama /api/chat, /api/generate, /api/embed auto-swap in Router Mode (with :latest strip ONLY on Ollama!)
        auto to_b = tok.encode("OllamaB", true);
        to_b.push_back(tok.data().eos);
        bB.set_script(to_b);
        auto roc = cli.Post("/api/chat",
                            R"({"model":"model-b:latest","stream":false,"messages":[{"role":"user","content":"hi"}]})",
                            "application/json");
        check(roc && roc->status == 200 && json::parse(roc->body)["model"] == "model-b",
              "codex-r1 P1-6: POST /api/chat auto-swaps to model-b stripping :latest tag");
        auto to_a = tok.encode("OllamaGenA", true);
        to_a.push_back(tok.data().eos);
        bA.set_script(to_a);
        auto rog = cli.Post("/api/generate", R"({"model":"model-a:latest","stream":false,"prompt":"hi"})", "application/json");
        check(rog && rog->status == 200 && json::parse(rog->body)["model"] == "model-a",
              "codex-r1 P1-6: POST /api/generate auto-swaps to model-a stripping :latest tag");
        auto roe = cli.Post("/api/embed", R"({"model":"model-b:latest","input":"hello"})", "application/json");
        check(roe && roe->status == 200 && json::parse(roe->body)["model"] == "model-b",
              "codex-r1 P1-6: POST /api/embed auto-swaps to model-b stripping :latest tag");
        // Verify OpenAI route does NOT strip :latest (strict 404)
        auto roai_tag = cli.Post("/v1/chat/completions",
                                 R"({"model":"model-b:latest","messages":[{"role":"user","content":"hi"}]})",
                                 "application/json");
        check(roai_tag && roai_tag->status == 404,
              "codex-r1 P1-6: OpenAI /v1/chat/completions does NOT strip :latest (returns 404)");
      }

      // P1-3 & P1-4: Concurrent streaming + swap lease protection & cancelled Responses SSE emits incomplete/cancelled
      {
        // First load model-a cleanly
        auto rl_a = cli.Post("/v1/models/load", R"({"model":"model-a"})", "application/json");
        check(rl_a && rl_a->status == 200, "codex-r1 P1-3: loaded model-a for stream+swap test");

        // 1) Slow stream on model-a while concurrent /v1/models/load model-b fires -> stream MUST complete intact!
        bA.delay_ms.store(15, std::memory_order_relaxed);
        auto slow_toks = tok.encode("one two three four five six seven eight", true);
        slow_toks.push_back(tok.data().eos);
        bA.set_script(slow_toks);

        std::string stream_body;
        int stream_status = 0;
        std::thread stream_th([&]() {
          httplib::Client cs("127.0.0.1", svr.port());
          cs.set_read_timeout(15);
          auto r = cs.Post("/v1/responses", R"({"model":"model-a","input":"count","stream":true,"temperature":0})", "application/json");
          if (r) {
            stream_status = r->status;
            stream_body = r->body;
          }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        auto r_swap_b = cli.Post("/v1/models/load", R"({"model":"model-b"})", "application/json");
        stream_th.join();
        bA.delay_ms.store(0, std::memory_order_relaxed);
        check(stream_status == 200 && stream_body.find("event: response.completed\n") != std::string::npos &&
                  r_swap_b && r_swap_b->status == 200,
              "codex-r1 P1-3: active streaming response holds ApiLease until completion while concurrent swap drains cleanly");

        // 2) Cancel streaming /v1/responses mid-flight -> emits response.incomplete (reason=cancelled), NEVER persisted!
        auto rl_a2 = cli.Post("/v1/models/load", R"({"model":"model-a"})", "application/json");
        check(rl_a2 && rl_a2->status == 200, "codex-r1 P1-4: reloaded model-a for cancel test");
        bA.delay_ms.store(25, std::memory_order_relaxed);
        std::vector<int32_t> long_toks;
        auto word = tok.encode("tok ", true);
        for (int i = 0; i < 40; ++i) long_toks.insert(long_toks.end(), word.begin(), word.end());
        long_toks.push_back(tok.data().eos);
        bA.set_script(long_toks);

        std::string cancel_body;
        int cancel_status = 0;
        std::atomic<uint64_t> active_req_id{0};
        std::thread cancel_th([&]() {
          httplib::Client cs("127.0.0.1", svr.port());
          cs.set_read_timeout(15);
          httplib::Request hreq;
          hreq.method = "POST";
          hreq.path = "/v1/responses";
          hreq.body = R"({"model":"model-a","input":"long","stream":true,"temperature":0})";
          hreq.set_header("Content-Type", "application/json");
          hreq.response_handler = [&](const httplib::Response& hres) {
            cancel_status = hres.status;
            const std::string xid = hres.get_header_value("X-VX-Request");
            if (!xid.empty()) active_req_id.store(std::stoull(xid), std::memory_order_release);
            return true;
          };
          hreq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) {
            cancel_body.append(data, len);
            return true;
          };
          (void)cs.send(hreq);
        });
        for (int wait_i = 0; wait_i < 100 && active_req_id.load(std::memory_order_acquire) == 0; ++wait_i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const uint64_t rid_to_cancel = active_req_id.load(std::memory_order_acquire);
        check(rid_to_cancel != 0, "codex-r1 P1-4: captured X-VX-Request header for active streaming response");
        if (rid_to_cancel != 0) {
          auto rc = cli.Post("/v1/cancel", json{{"request", rid_to_cancel}}.dump(), "application/json");
          check(rc && rc->status == 200, "codex-r1 P1-4: POST /v1/cancel accepted request ID");
        }
        cancel_th.join();
        bA.delay_ms.store(0, std::memory_order_relaxed);
        check(cancel_status == 200 &&
                  cancel_body.find("event: response.incomplete\n") != std::string::npos &&
                  cancel_body.find("event: response.completed\n") == std::string::npos,
              "codex-r1 P1-4: cancelled Responses SSE emits response.incomplete instead of response.completed");
        const size_t inc_pos = cancel_body.find("event: response.incomplete\ndata: ");
        check(inc_pos != std::string::npos, "codex-r1 P1-4: found response.incomplete payload");
        if (inc_pos != std::string::npos) {
          const size_t ls = inc_pos + std::strlen("event: response.incomplete\ndata: ");
          const size_t le = cancel_body.find('\n', ls);
          const json inc_ev = json::parse(cancel_body.substr(ls, le - ls));
          const std::string inc_id = inc_ev["response"]["id"].get<std::string>();
          check(inc_ev["response"]["status"] == "incomplete" &&
                    inc_ev["response"]["incomplete_details"]["reason"] == "cancelled",
                "codex-r1 P1-4: cancelled response reports status=incomplete and reason=cancelled");
          auto rg_inc = cli.Get(("/v1/responses/" + inc_id).c_str());
          check(rg_inc && rg_inc->status == 404,
                "codex-r1 P1-4: cancelled response is NOT persisted to ResponseStore");
        }
      }

      svr.stop();
      schedA.stop();
      schedB.stop();
    }
  }

  // 8) Codex Round 2 Regressions (P0-1 DS41 raw safetensors ownership, P1-1 recursive state_mu fix,
  //    P1-2 unloaded single-model /v1/models, P1-5 global multi-root catalog uniqueness + list/rm parity,
  //    P1-6 Qwen4-Revision2 non-exclusion & multi-line TOML arrays)
  {
    const fs::path r2base = fs::temp_directory_path() / "vx_codex_r2_regs";
    std::error_code ec;
    fs::remove_all(r2base, ec);

    // 8a. P0-1: DS41 Raw Safetensors deletion owns ONLY weight_map shards (or model.safetensors), preserving adapter_model.safetensors
    {
      const fs::path st_cache = r2base / "ds41_st_cache";
      fs::create_directories(st_cache / "ds_idx", ec);
      fs::create_directories(st_cache / "ds_single", ec);
      fs::create_directories(st_cache / "ds_bad_idx", ec);
      {
        std::ofstream(st_cache / "ds_idx" / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(st_cache / "ds_idx" / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"embed.weight":"model-00001-of-00002.safetensors","lm_head.weight":"model-00002-of-00002.safetensors"}})";
        std::ofstream(st_cache / "ds_idx" / "model-00001-of-00002.safetensors", std::ios::binary) << "SHARD1";
        std::ofstream(st_cache / "ds_idx" / "model-00002-of-00002.safetensors", std::ios::binary) << "SHARD2";
        std::ofstream(st_cache / "ds_idx" / "adapter_model.safetensors", std::ios::binary) << "KEEP_ADAPTER";

        std::ofstream(st_cache / "ds_single" / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(st_cache / "ds_single" / "model.safetensors", std::ios::binary) << "SINGLE_ST";
        std::ofstream(st_cache / "ds_single" / "adapter_model.safetensors", std::ios::binary) << "KEEP_SINGLE_ADAPTER";

        std::ofstream(st_cache / "ds_bad_idx" / "config.json", std::ios::binary) << R"({"model_type":"deepseek_v41"})";
        std::ofstream(st_cache / "ds_bad_idx" / "model.safetensors.index.json", std::ios::binary)
            << R"({"weight_map":{"bad":"../escape.safetensors"}})";
        std::ofstream(st_cache / "ds_bad_idx" / "adapter_model.safetensors", std::ios::binary) << "KEEP_BAD";
      }
      std::string rid, rerr;
      check(vx::serve::remove_cached_serve_model("ds_idx", rid, rerr, st_cache) &&
                !fs::exists(st_cache / "ds_idx" / "model-00001-of-00002.safetensors", ec) &&
                !fs::exists(st_cache / "ds_idx" / "model-00002-of-00002.safetensors", ec) &&
                !fs::exists(st_cache / "ds_idx" / "model.safetensors.index.json", ec) &&
                !fs::exists(st_cache / "ds_idx" / "config.json", ec) &&
                fs::exists(st_cache / "ds_idx" / "adapter_model.safetensors", ec),
            "codex-r2 P0-1: indexed DS41 safetensors deletion removes ONLY weight_map shards and preserves adapter_model.safetensors");
      check(vx::serve::remove_cached_serve_model("ds_single", rid, rerr, st_cache) &&
                !fs::exists(st_cache / "ds_single" / "model.safetensors", ec) &&
                !fs::exists(st_cache / "ds_single" / "config.json", ec) &&
                fs::exists(st_cache / "ds_single" / "adapter_model.safetensors", ec),
            "codex-r2 P0-1: single-file DS41 safetensors deletion removes ONLY model.safetensors and preserves adapter_model.safetensors");
      check(!vx::serve::remove_cached_serve_model("ds_bad_idx", rid, rerr, st_cache) &&
                fs::exists(st_cache / "ds_bad_idx" / "adapter_model.safetensors", ec),
            "codex-r2 P0-1: malformed/traversal safetensors index is refused without deleting unrelated files");
    }

    // 8b. P1-5: Globally unique multi-root catalog disambiguation (`local/m.gguf`, `mirror/m.gguf`, `mirror/local/m.gguf`)
    //     + list/rm parity on disambiguated external IDs
    {
      const fs::path root_local = r2base / "p15_roots" / "local";
      const fs::path root_mirror = r2base / "p15_roots" / "mirror";
      fs::create_directories(root_local, ec);
      fs::create_directories(root_mirror / "local", ec);
      {
        std::ofstream(root_local / "m.gguf", std::ios::binary) << "LOCAL_M";
        std::ofstream(root_mirror / "m.gguf", std::ios::binary) << "MIRROR_M";
        std::ofstream(root_mirror / "local" / "m.gguf", std::ios::binary) << "MIRROR_LOCAL_M";
      }
      const auto multi = vx::serve::scan_serve_models_dirs({root_local, root_mirror});
      std::set<std::string> uniq_ids;
      for (const auto& b : multi) uniq_ids.insert(b.model_id);
      check(multi.size() == 3 && uniq_ids.size() == 3 &&
                uniq_ids.count("local/m") == 1 && uniq_ids.count("mirror/m") == 1 &&
                uniq_ids.count("local#1/m") == 1,
            "codex-r2 P1-5: multi-root scan_serve_models_dirs yields 3 globally unique IDs with zero collisions/drops");

      // Verify `vx rm` refuses deleting an external model referenced by its disambiguated `vx list` ID
      std::string rid, rerr;
      check(!vx::serve::remove_cached_serve_model("mirror/m", rid, rerr, root_local, {root_mirror}) &&
                fs::exists(root_local / "m.gguf", ec) &&
                fs::exists(root_mirror / "m.gguf", ec),
            "codex-r2 P1-5: remove_cached_serve_model refuses disambiguated external listed ID without touching cache");
    }

    // 8c. P1-6: `Qwen4-Revision2-Q4_K_M.gguf` NOT excluded by DS41 aux filter + multi-line TOML arrays
    {
      const fs::path rev_dir = r2base / "p16_rev";
      fs::create_directories(rev_dir, ec);
      {
        std::ofstream(rev_dir / "Qwen4-Revision2-Q4_K_M.gguf", std::ios::binary) << "QWEN4_REV2";
        std::ofstream(rev_dir / "VX-DeepSeek-V4.1-Vision.gguf", std::ios::binary) << "DS41_VIS";
        std::ofstream(rev_dir / "VX-DeepSeek-V4.1-Engram.gguf", std::ios::binary) << "DS41_ENG";
        std::ofstream(rev_dir / "VX-DeepSeek-V4.1-DSpark.gguf", std::ios::binary) << "DS41_DSP";
      }
      const auto rev_b = vx::serve::discover_serve_bundle(rev_dir / "Qwen4-Revision2-Q4_K_M.gguf");
      check(!rev_b.model_path.empty() && rev_b.model_id == "Qwen4-Revision2-Q4_K_M",
            "codex-r2 P1-6: discover_serve_bundle discovers Qwen4-Revision2-Q4_K_M.gguf");
      const auto rev_scan = vx::serve::scan_serve_models_dir(rev_dir);
      check(rev_scan.size() == 1 && rev_scan[0].model_id == "Qwen4-Revision2-Q4_K_M",
            "codex-r2 P1-6: scan_serve_models_dir lists Qwen4-Revision2 while excluding DS41 Vision/Engram/DSpark");

      const fs::path ml_toml = r2base / "multiline.toml";
      {
        std::ofstream(ml_toml, std::ios::binary)
            << "[serve]\n"
            << "models_dir = [\n"
            << "  \"dirM1\", # first root\n"
            << "  \"dirM2\",\n"
            << "]\n"
            << "port = 8199\n";
      }
      std::map<std::string, std::string> ml_kv;
      std::string ml_err;
      check(vx::serve::load_serve_config_file(ml_toml, ml_kv, ml_err) &&
                ml_kv["models-dir"] == "dirM1\ndirM2" && ml_kv["port"] == "8199",
            "codex-r2 P1-6: multi-line TOML models_dir array with comments parses cleanly");
    }

    // 8d. P1-1 & P1-2: Unloaded single-model server returns HTTP 503 (NOT 500 recursive mutex deadlock!)
    //     and GET /v1/models returns 200 with reloadable public ID marked loaded:false!
    {
      const std::string tmpl_src =
          "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      auto vd = make_test_vocab(tmpl_src);
      vx::serve::Tokenizer tok(vd);
      vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
      auto trie = make_trie(tok);
      ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc;
      sc.max_active = 2;
      sc.park_slots = 0;
      vx::serve::Scheduler sched(sb, sc);
      vx::serve::ApiConfig ac;
      ac.model_id = "single-reloadable";
      vx::serve::Api api(sched, tok, &tmpl, trie, ac);

      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(api, hc);
      svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(&api);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"loaded","loaded":true,"model":"single-reloadable"})"};
      });
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(5);

      auto ru = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru && ru->status == 200, "codex-r2 P1-1: single-model /v1/models/unload -> 200");

      auto rc = cli.Post("/v1/chat/completions",
                         R"({"model":"single-reloadable","messages":[{"role":"user","content":"hi"}]})",
                         "application/json");
      auto rr = cli.Post("/v1/responses",
                         R"({"model":"single-reloadable","input":"hi"})",
                         "application/json");
      auto ro = cli.Post("/api/chat",
                         R"({"model":"single-reloadable","stream":false,"messages":[{"role":"user","content":"hi"}]})",
                         "application/json");
      check(rc && rc->status == 503 && rr && rr->status == 503 && ro && ro->status == 503,
            "codex-r2 P1-1: unloaded single-model chat/responses/ollama return 503 (zero state_mu recursive deadlock / 500)");

      auto rm = cli.Get("/v1/models");
      check(rm && rm->status == 200, "codex-r2 P1-2: unloaded single-model GET /v1/models returns 200");
      if (rm && rm->status == 200) {
        const json mj = json::parse(rm->body);
        check(mj["data"].is_array() && mj["data"].size() == 1 &&
                  mj["data"][0]["id"] == "single-reloadable" && mj["data"][0]["loaded"] == false,
              "codex-r2 P1-2: unloaded single-model /v1/models lists reloadable public ID with loaded=false");
      }

      svr.stop();
      sched.stop();
    }

    fs::remove_all(r2base, ec);
  }

  // 9. Codex Round 3 regression suite (P0-1 damaged DS41 rejected before alias fallback,
  //    P0-2 single unified catalog in remove_cached_serve_model, P0-3/P0-4/P1-3/P1-4 WebUI markers,
  //    P1-4 /v1/models 503 during startup loading, P1-1 Router custom-alias reload after unload).
  {
    const fs::path r3base = fs::temp_directory_path() / "vx_r3_regressions";
    std::error_code ec;
    fs::remove_all(r3base, ec);

    // 9a. R3 P0-1: Damaged DS41 index dir MUST be rejected BEFORE alias fallback (never delete `other/ds41.gguf`!),
    //     and rejected incomplete split GGUF MUST also be rejected BEFORE alias fallback!
    {
      const fs::path cache = r3base / "p01_cache";
      const fs::path dsdir = cache / "ds41";
      const fs::path other = cache / "other";
      fs::create_directories(dsdir, ec);
      fs::create_directories(other, ec);
      { std::ofstream f(dsdir / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(dsdir / "model.safetensors.index.json"); f << "{corrupt json"; }
      { std::ofstream f(dsdir / "model-00001-of-00002.safetensors"); f << "shard1"; }
      { std::ofstream f(other / "ds41.gguf"); f << "gguf-other"; }
      { std::ofstream f(cache / "badsplit-00001-of-00002.gguf"); f << "missing-shard2"; }
      { std::ofstream f(other / "badsplit.gguf"); f << "gguf-other-bad"; }

      std::string rm_id, rm_err;
      const bool rm_ds_ok = vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache);
      check(!rm_ds_ok && rm_err.find("damaged") != std::string::npos,
            "codex-r3 P0-1: rm 'ds41' refused with damaged DS41 error before alias fallback");
      check(fs::exists(other / "ds41.gguf") && fs::exists(dsdir / "model-00001-of-00002.safetensors"),
            "codex-r3 P0-1: other/ds41.gguf and ds41/ files preserved when ds41 index is damaged");

      const bool rm_split_ok = vx::serve::remove_cached_serve_model("badsplit", rm_id, rm_err, cache);
      check(!rm_split_ok && rm_err.find("incomplete") != std::string::npos,
            "codex-r3 P0-1: rm 'badsplit' refused with incomplete split error before alias fallback");
      check(fs::exists(other / "badsplit.gguf"),
            "codex-r3 P0-1: other/badsplit.gguf preserved when root badsplit is incomplete");

      const bool rm_explicit_ok = vx::serve::remove_cached_serve_model("other/ds41", rm_id, rm_err, cache);
      check(rm_explicit_ok && !fs::exists(other / "ds41.gguf") && fs::exists(dsdir / "config.json"),
            "codex-r3 P0-1: explicit rm 'other/ds41' deletes only other/ds41.gguf and leaves damaged ds41/ untouched");
    }

    // 9b. R3 P0-2: Unified single catalog in remove_cached_serve_model() — `models/m` deletes `models/m.gguf`
    //     (NOT `models/models/m-00001-of-00002.gguf`!) and works even without split subdir!
    {
      const fs::path models_dir = r3base / "p02" / "models";
      const fs::path sub_split = models_dir / "models";
      const fs::path mirror_dir = r3base / "p02" / "mirror";
      fs::create_directories(sub_split, ec);
      fs::create_directories(mirror_dir, ec);
      { std::ofstream f(models_dir / "m.gguf"); f << "cache-root-m"; }
      { std::ofstream f(sub_split / "m-00001-of-00002.gguf"); f << "split-s1"; }
      { std::ofstream f(sub_split / "m-00002-of-00002.gguf"); f << "split-s2"; }
      { std::ofstream f(mirror_dir / "m.gguf"); f << "mirror-m"; }

      const auto listed = vx::serve::list_cached_serve_models({mirror_dir}, models_dir);
      std::set<std::string> listed_ids;
      for (const auto& it : listed) listed_ids.insert(it.id);
      check(listed.size() == 3 &&
                listed_ids.count("models/m") == 1 &&
                listed_ids.count("models/m-00001-of-00002") == 1 &&
                listed_ids.count("mirror/m") == 1,
            "codex-r3 P0-2: unified list produces exact IDs models/m, models/m-00001-of-00002, mirror/m");

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("m", rm_id, rm_err, models_dir, {mirror_dir}),
            "codex-r3 P0-2: bare rm 'm' refused when colliding with external mirror/m");
      check(!vx::serve::remove_cached_serve_model("mirror/m", rm_id, rm_err, models_dir, {mirror_dir}),
            "codex-r3 P0-2: rm 'mirror/m' refused because mirror/m is external non-cache");
      check(fs::exists(models_dir / "m.gguf") && fs::exists(sub_split / "m-00001-of-00002.gguf") &&
                fs::exists(sub_split / "m-00002-of-00002.gguf") && fs::exists(mirror_dir / "m.gguf"),
            "codex-r3 P0-2: refused queries leave all files untouched");

      const bool ok_root = vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, models_dir, {mirror_dir});
      check(ok_root && rm_id == "models/m" && !fs::exists(models_dir / "m.gguf"),
            "codex-r3 P0-2: rm 'models/m' deletes exact root models/m.gguf");
      check(fs::exists(sub_split / "m-00001-of-00002.gguf") && fs::exists(sub_split / "m-00002-of-00002.gguf") &&
                fs::exists(mirror_dir / "m.gguf"),
            "codex-r3 P0-2: rm 'models/m' preserves split shards in models/models/ and mirror/m.gguf");

      // General multi-root collision without split subdir: listed cache ID `cache2/m` MUST be deletable!
      const fs::path cache2 = r3base / "p02_simple" / "cache2";
      const fs::path mirror2 = r3base / "p02_simple" / "mirror2";
      fs::create_directories(cache2, ec);
      fs::create_directories(mirror2, ec);
      { std::ofstream f(cache2 / "m.gguf"); f << "cache2-m"; }
      { std::ofstream f(mirror2 / "m.gguf"); f << "mirror2-m"; }
      const bool ok_simple = vx::serve::remove_cached_serve_model("cache2/m", rm_id, rm_err, cache2, {mirror2});
      check(ok_simple && rm_id == "cache2/m" && !fs::exists(cache2 / "m.gguf") && fs::exists(mirror2 / "m.gguf"),
            "codex-r3 P0-2: disambiguated cache ID 'cache2/m' deletes cache2/m.gguf while preserving mirror2/m.gguf");
    }

    // 9c & 9d. R3 P0-3, P0-4, P1-1, P1-3, P1-4 HTTP + WebUI checks:
    //     - Live `GET /ui` delivers all R3 WebUI guards (cleanComplete, tail check, loadedModel pin, provisional separation)
    //     - Single-model server during initial `loading=true` returns 503 on GET /v1/models (never leaks provisional ID!)
    //     - Router Mode recognizes `last_loaded_model_id` after custom-alias swap + unload while still returning 404 for unknown models.
    {
      const std::string tmpl_src =
          "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      auto vd = make_test_vocab(tmpl_src);
      vx::serve::Tokenizer tok(vd);
      vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
      auto trie = make_trie(tok);
      ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc;
      sc.max_active = 2;
      sc.park_slots = 0;
      vx::serve::Scheduler sched(sb, sc);
      vx::serve::ApiConfig ac_a;
      ac_a.model_id = "real-public-a";
      vx::serve::Api api_a(sched, tok, &tmpl, trie, ac_a);
      vx::serve::ApiConfig ac_b;
      ac_b.model_id = "custom-swapped-b";
      vx::serve::Api api_b(sched, tok, &tmpl, trie, ac_b);

      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(nullptr, hc);
      svr.set_loading_state(true, "provisional-stem");
      svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        const auto j = json::parse(body);
        const std::string m = j.value("model", "");
        if (m == "custom-swapped-b") {
          publish(&api_b);
          return vx::serve::HttpReply{200, "application/json", R"({"status":"swapped","loaded":true,"model":"custom-swapped-b"})"};
        }
        publish(&api_a);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"swapped","loaded":true,"model":"real-public-a"})"};
      });
      svr.set_unload_handler([&](std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        publish(nullptr);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"unloaded","loaded":false})"};
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(5);

      auto r_ui = cli.Get("/ui");
      check(r_ui && r_ui->status == 200, "codex-r3 WebUI: GET /ui -> 200");
      if (r_ui && r_ui->status == 200) {
        const std::string& html = r_ui->body;
        check(html.find("const cleanComplete = !streamError && !modelMismatch && !aborted && sawDone && Boolean(finishReason)") !=
                  std::string::npos &&
                  html.find("finishReason !== \"content_filter\" && hasFinalOutput;") != std::string::npos,
              "codex-r4 P0-3/P0-4: WebUI Regenerate requires clean terminal completion + final output");
        check(html.find("editingState = { chatId, msgId: resolvedId, index: idx, tailMsgIds: tailIds, sessionId: sid };") != std::string::npos &&
                  html.find("function commitEditStreamResult(") != std::string::npos &&
                  html.find("if (editingState) renderEditBanner();") != std::string::npos &&
                  html.find("const keepMissingExplicit = Boolean(userSelectedModelId && !hasPrevInCat);") != std::string::npos &&
                  html.find("slotIdsSig(activeAttachments) === sentSlotIdsSig") != std::string::npos &&
                  html.find("const canceledEditSessions = new Set();") != std::string::npos &&
                  html.find("id=\"storageBanner\"") != std::string::npos &&
                  html.find("reason: \"storage_full\"") != std::string::npos &&
                  html.find("if (editCommit){\n        if (!cleanComplete){") != std::string::npos &&
                  html.find("const inFlightEditDrafts = new Map();") != std::string::npos &&
                  html.find("const chatDrafts = new Map();") != std::string::npos &&
                  html.find("const recoveredEdits = new Map();") != std::string::npos &&
                  html.find("const unsavedAssistantTurns = new Map();") != std::string::npos &&
                  html.find("function reconcileUnsavedTurns(") != std::string::npos &&
                  html.find("function switchToChat(") != std::string::npos &&
                  html.find("function parkFailedEditDraft(") != std::string::npos,
              "codex-r8 WebUI: atomic edit recovery, per-chat chatDrafts, and conflict-safe unsavedAssistantTurns present");
        check(html.find("rIdx === nextIdx && rIdx === live.messages.length - 1") != std::string::npos,
              "codex-r3 P0-4: WebUI Regenerate refuses retroactive overwrite when follow-up turns exist");
        check(html.find("let loadedModel = targetId;") != std::string::npos &&
                  html.find("return loadedModel;") != std::string::npos,
              "codex-r3 P1-3: WebUI ensureModelLoaded pins loadedModel instead of global serverInfo.model");
        check(html.find("opt.dataset.provisional = \"1\"") != std::string::npos &&
                  html.find("function isProvisionalModelId(") != std::string::npos &&
                  html.find("function getSelectedRealModelId()") != std::string::npos,
              "codex-r3 P1-4: WebUI separates provisional 503 placeholder from real catalog/loaded model ID");
      }

      auto rm_loading = cli.Get("/v1/models");
      check(rm_loading && rm_loading->status == 503,
            "codex-r3 P1-4: single-model GET /v1/models returns 503 while loading=true (never exposes provisional ID)");

      svr.publish_api(&api_a);
      auto ru1 = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru1 && ru1->status == 200, "codex-r3 P1-4: unload after publish -> 200");
      auto rm_unloaded = cli.Get("/v1/models");
      check(rm_unloaded && rm_unloaded->status == 200 && rm_unloaded->body.find("real-public-a") != std::string::npos,
            "codex-r3 P1-4: unloaded GET /v1/models returns real published ID");

      // Router Mode: swap to custom alias `custom-swapped-b`, unload, reload `custom-swapped-b`, reject `unknown-c`!
      svr.set_model_catalog({vx::serve::HttpModelEntry{"real-public-a", {}, false}});
      svr.publish_api(&api_b);
      auto ru2 = cli.Post("/v1/models/unload", "{}", "application/json");
      check(ru2 && ru2->status == 200, "codex-r3 P1-1: router unload after custom-alias publish -> 200");
      auto rl_unk = cli.Post("/v1/models/load", R"({"model":"unknown-c"})", "application/json");
      check(rl_unk && rl_unk->status == 404, "codex-r3 P1-1: router still rejects unknown model with 404");
      auto rl_b = cli.Post("/v1/models/load", R"({"model":"custom-swapped-b"})", "application/json");
      check(rl_b && rl_b->status == 200 && rl_b->body.find("custom-swapped-b") != std::string::npos,
            "codex-r3 P1-1: router allows reloading last published custom alias after unload");

      svr.stop();
      sched.stop();
    }

    fs::remove_all(r3base, ec);
  }

  // 10. Codex Round 4 regression suite (P0-1 DS41 engram/csa/missing-config protection,
  //     P0-2 disappeared external root / repeated `rm models/m` protection,
  //     P1-3 single-model explicit model mismatch 404, P1-5 idempotent `/v1/models/load`).
  {
    const fs::path r4base = fs::temp_directory_path() / "vx_r4_regressions";
    std::error_code ec;
    fs::remove_all(r4base, ec);

    // 10a. R4 P0-1: DS41 with `engram_layer_ids` / `csa_kv_source_layer_ids` + corrupt index, AND missing `config.json` + corrupt index
    {
      const fs::path cache = r4base / "p01_cache";
      const fs::path d_eng = cache / "ds41_eng";
      const fs::path d_nocfg = cache / "ds41_nocfg";
      const fs::path d_csa = cache / "ds41_csa";
      const fs::path other = cache / "other";
      fs::create_directories(d_eng, ec);
      fs::create_directories(d_nocfg, ec);
      fs::create_directories(d_csa, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(d_eng / "config.json"); f << R"({"model_type":"deepseek_v4","engram_layer_ids":[1,2]})"; }
      { std::ofstream f(d_eng / "model.safetensors.index.json"); f << "{corrupt"; }
      { std::ofstream f(d_eng / "model-00001-of-00002.safetensors"); f << "s1"; }
      { std::ofstream f(other / "ds41_eng.gguf"); f << "other-eng"; }

      // Interrupted download: missing config.json + corrupt index
      { std::ofstream f(d_nocfg / "model.safetensors.index.json"); f << "{corrupt"; }
      { std::ofstream f(d_nocfg / "model-00001-of-00002.safetensors"); f << "s1"; }
      { std::ofstream f(other / "ds41_nocfg.gguf"); f << "other-nocfg"; }

      // Valid DS41 identified via `csa_kv_source_layer_ids`
      { std::ofstream f(d_csa / "config.json"); f << R"({"model_type":"deepseek_v4","csa_kv_source_layer_ids":[0,1]})"; }
      { std::ofstream f(d_csa / "model.safetensors.index.json"); f << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})"; }
      { std::ofstream f(d_csa / "model-00001-of-00001.safetensors"); f << "csa-shard"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41_eng", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_eng.gguf"),
            "codex-r4 P0-1: engram_layer_ids + corrupt index refused before alias fallback (other/ds41_eng.gguf preserved)");
      check(!vx::serve::remove_cached_serve_model("ds41_nocfg", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_nocfg.gguf"),
            "codex-r4 P0-1: missing config.json + corrupt index refused before alias fallback (other/ds41_nocfg.gguf preserved)");

      const auto scanned = vx::serve::scan_serve_models_dir(cache);
      bool found_csa = false;
      for (const auto& b : scanned) {
        if (b.model_id == "ds41_csa" && b.is_ds41_dir) found_csa = true;
      }
      check(found_csa, "codex-r4 P0-1: valid DS41 with csa_kv_source_layer_ids discovered cleanly");
    }

    // 10b. R4 P0-2: Disappeared external root (`mirror`) OR repeated `vx rm models/m` MUST NOT delete nested split `models/models/m-00001..00002.gguf`!
    {
      const fs::path models_dir = r4base / "p02" / "models";
      const fs::path sub_split = models_dir / "models";
      const fs::path missing_mirror = r4base / "p02" / "mirror";  // does NOT exist (unmounted!)
      fs::create_directories(sub_split, ec);
      { std::ofstream f(models_dir / "m.gguf"); f << "root-m"; }
      { std::ofstream f(sub_split / "m-00001-of-00002.gguf"); f << "s1"; }
      { std::ofstream f(sub_split / "m-00002-of-00002.gguf"); f << "s2"; }

      std::string rm_id, rm_err;
      // Mirror disappeared: `models/m` MUST refuse and preserve BOTH root `m.gguf` and nested split shards!
      check(!vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, models_dir, {missing_mirror}),
            "codex-r4 P0-2: rm 'models/m' with missing external mirror refuses cleanly");
      check(fs::exists(models_dir / "m.gguf") &&
                fs::exists(sub_split / "m-00001-of-00002.gguf") &&
                fs::exists(sub_split / "m-00002-of-00002.gguf"),
            "codex-r4 P0-2: rm 'models/m' without mirror preserves root m.gguf and both nested split shards");

      // Also without any extra_dirs at all:
      check(!vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, models_dir) &&
                fs::exists(models_dir / "m.gguf") &&
                fs::exists(sub_split / "m-00001-of-00002.gguf") &&
                fs::exists(sub_split / "m-00002-of-00002.gguf"),
            "codex-r4 P0-2: single-root rm 'models/m' refuses and preserves all files");

      // Now mount mirror, delete `models/m` once (succeeds on root `m.gguf`), then repeat `rm models/m` -> MUST refuse & preserve split shards!
      fs::create_directories(missing_mirror, ec);
      { std::ofstream f(missing_mirror / "m.gguf"); f << "mirror-m"; }
      check(vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, models_dir, {missing_mirror}) &&
                !fs::exists(models_dir / "m.gguf"),
            "codex-r4 P0-2: first rm 'models/m' with mirror deletes root m.gguf");
      check(!vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, models_dir, {missing_mirror}) &&
                fs::exists(sub_split / "m-00001-of-00002.gguf") &&
                fs::exists(sub_split / "m-00002-of-00002.gguf"),
            "codex-r4 P0-2: repeated rm 'models/m' refuses and preserves nested split shards");
    }

    // 10c. R4 P1-3 & P1-5: Single-model explicit model mismatch returns 404 (never silently executes on A),
    //      and `/v1/models/load {"model": active_id}` is idempotent without invoking swap_fn!
    {
      const std::string tmpl_src =
          "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      auto vd = make_test_vocab(tmpl_src);
      vx::serve::Tokenizer tok(vd);
      vx::serve::ChatTemplate tmpl(tmpl_src, "", "<|im_end|>");
      auto trie = make_trie(tok);
      ScriptedBackend sb(tok.n_vocab(), tok.data().eos);
      vx::serve::SchedConfig sc;
      sc.max_active = 2;
      sc.park_slots = 0;
      vx::serve::Scheduler sched(sb, sc);
      vx::serve::ApiConfig ac_a;
      ac_a.model_id = "single-active-A";
      vx::serve::Api api_a(sched, tok, &tmpl, trie, ac_a);

      vx::serve::HttpConfig hc;
      hc.host = "127.0.0.1";
      hc.port = 0;
      hc.threads = 4;
      vx::serve::HttpServer svr(api_a, hc);
      std::atomic<int> swap_calls{0};
      svr.set_swap_handler([&](const std::string&, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
        swap_calls.fetch_add(1);
        publish(&api_a);
        return vx::serve::HttpReply{200, "application/json", R"({"status":"swapped","loaded":true,"model":"single-active-A"})"};
      });
      svr.start();
      httplib::Client cli("127.0.0.1", svr.port());
      cli.set_read_timeout(5);

      // P1-3: explicit mismatched model B on single-model active A -> 404 (NEVER 200 on A!)
      auto r_mis_chat = cli.Post("/v1/chat/completions",
                                 R"({"model":"wrong-B","messages":[{"role":"user","content":"hi"}],"max_tokens":4})",
                                 "application/json");
      auto r_mis_oll = cli.Post("/api/chat",
                                R"({"model":"wrong-B","stream":false,"messages":[{"role":"user","content":"hi"}]})",
                                "application/json");
      check(r_mis_chat && r_mis_chat->status == 404 && r_mis_oll && r_mis_oll->status == 404,
            "codex-r4 P1-3: single-model server rejects explicit mismatched model 'wrong-B' with 404");

      // Matching model A (or empty model) still returns 200!
      auto r_ok = cli.Post("/v1/chat/completions",
                           R"({"model":"single-active-A","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0})",
                           "application/json");
      check(r_ok && r_ok->status == 200, "codex-r4 P1-3: matching model 'single-active-A' succeeds 200");

      // P1-5: idempotent POST /v1/models/load {"model":"single-active-A"} returns 200 already_loaded=true with 0 swap_fn calls!
      auto r_idem = cli.Post("/v1/models/load", R"({"model":"single-active-A"})", "application/json");
      check(r_idem && r_idem->status == 200 &&
                r_idem->body.find("\"already_loaded\":true") != std::string::npos &&
                swap_calls.load() == 0,
            "codex-r4 P1-5: POST /v1/models/load for already-active model is idempotent with 0 swap calls");

      // Whereas POST /v1/models/swap or load with overrides still invokes swap_fn!
      auto r_sw = cli.Post("/v1/models/swap", R"({"model":"single-active-A","ctx":4096})", "application/json");
      check(r_sw && r_sw->status == 200 && swap_calls.load() == 1,
            "codex-r4 P1-5: POST /v1/models/swap with overrides still runs swap_fn");

      svr.stop();
      sched.stop();
    }

    fs::remove_all(r4base, ec);
  }

  // 11. Codex Round 5 regression suite (P0-1 DS41 manifest co-located with Qwen config/safetensors/tokenizer,
  //     P0-2a DS41 split safetensors missing index, P0-2b core.vxds + corrupt index + Q4.gguf,
  //     P0-3 unmounted default `./models` root-label protection).
  {
    const fs::path r5base = fs::temp_directory_path() / "vx_r5_regressions";
    std::error_code ec;
    fs::remove_all(r5base, ec);

    // 11a. R5 P0-1: DS41 `core.vxds` + `manifest.json` co-located with Qwen `config.json` / `model.safetensors` / `tokenizer.json`
    //      -> `vx rm ds41` MUST delete ONLY DS41 files and PRESERVE all Qwen files!
    {
      const fs::path cache = r5base / "p01_cache";
      const fs::path dsdir = cache / "ds41";
      fs::create_directories(dsdir, ec);
      { std::ofstream f(dsdir / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(dsdir / "manifest.json"); f << R"({"format":"deepseek_v41","version":1})"; }
      { std::ofstream f(dsdir / "config.json"); f << R"({"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"]})"; }
      { std::ofstream f(dsdir / "model.safetensors"); f << "qwen-weights"; }
      { std::ofstream f(dsdir / "tokenizer.json"); f << R"({"model":"qwen"})"; }

      std::string rm_id, rm_err;
      const bool ok = vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache);
      check(ok && !fs::exists(dsdir / "core.vxds") && !fs::exists(dsdir / "manifest.json"),
            "codex-r5 P0-1: rm 'ds41' removes owned core.vxds and manifest.json");
      check(fs::exists(dsdir / "config.json") && fs::exists(dsdir / "model.safetensors") &&
                fs::exists(dsdir / "tokenizer.json"),
            "codex-r5 P0-1: rm 'ds41' PRESERVES co-located Qwen config.json, model.safetensors, and tokenizer.json");
    }

    // 11b. R5 P0-2:
    //      (a) DS41 config.json + split `model-00001-of-00002.safetensors` missing `model.safetensors.index.json`
    //      (b) `core.vxds` + corrupt `model.safetensors.index.json` + `Q4.gguf` coexisting in same dir
    //      In BOTH cases, `vx rm <dir>` MUST refuse before alias fallback and preserve `other/<dir>.gguf`!
    {
      const fs::path cache = r5base / "p02_cache";
      const fs::path d_noidx = cache / "ds41_noidx";
      const fs::path d_mixed = cache / "ds41_mixed";
      const fs::path other = cache / "other";
      fs::create_directories(d_noidx, ec);
      fs::create_directories(d_mixed, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(d_noidx / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_noidx / "model-00001-of-00002.safetensors"); f << "split-st-1"; }
      { std::ofstream f(other / "ds41_noidx.gguf"); f << "other-noidx"; }

      { std::ofstream f(d_mixed / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_mixed / "model.safetensors.index.json"); f << "{corrupt"; }
      { std::ofstream f(d_mixed / "Q4.gguf"); f << "gguf-in-ds41"; }
      { std::ofstream f(other / "ds41_mixed.gguf"); f << "other-mixed"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41_noidx", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_noidx.gguf"),
            "codex-r5 P0-2a: DS41 split safetensors missing index refused before alias fallback (other/ds41_noidx.gguf preserved)");
      check(!vx::serve::remove_cached_serve_model("ds41_mixed", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_mixed.gguf") && fs::exists(d_mixed / "Q4.gguf"),
            "codex-r5 P0-2b: core.vxds + corrupt index + Q4.gguf refused before alias fallback (other/ds41_mixed.gguf preserved)");
    }

    // 11c. R5 P0-3: Default implicit `./models` absent/unmounted -> `vx rm models/m --cache-dir cache`
    //      MUST NOT delete nested split `cache/models/m-00001..00002.gguf`!
    {
      const fs::path cache = r5base / "p03_cache";
      const fs::path sub_models = cache / "models";
      fs::create_directories(sub_models, ec);
      { std::ofstream f(cache / "m.gguf"); f << "cache-root-m"; }
      { std::ofstream f(sub_models / "m-00001-of-00002.gguf"); f << "split-s1"; }
      { std::ofstream f(sub_models / "m-00002-of-00002.gguf"); f << "split-s2"; }

      std::string rm_id, rm_err;
      // Default extra_dirs = {} (representing `./models` disappeared)
      check(!vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, cache) &&
                fs::exists(cache / "m.gguf") &&
                fs::exists(sub_models / "m-00001-of-00002.gguf") &&
                fs::exists(sub_models / "m-00002-of-00002.gguf"),
            "codex-r5 P0-3: rm 'models/m' with default ./models absent preserves root m.gguf and nested split shards");
      // Explicit listed shard-1 ID STILL deletes the nested split model cleanly!
      check(vx::serve::remove_cached_serve_model("models/m-00001-of-00002", rm_id, rm_err, cache) &&
                !fs::exists(sub_models / "m-00001-of-00002.gguf") &&
                !fs::exists(sub_models / "m-00002-of-00002.gguf") &&
                fs::exists(cache / "m.gguf"),
            "codex-r5 P0-3: explicit listed ID 'models/m-00001-of-00002' still removes split shards cleanly");
    }

    fs::remove_all(r5base, ec);
  }

  // 12. Codex Round 6 regression suite:
  //     - P0-3: Structural JSON parsing for DS41 `config.json` (rejects `qwen3_moe` + `"_name_or_path":"D:/models/ds41"` and `deepseek_v3`)
  //     - P0-4: Corrupt/empty `config.json` alongside DS41 `manifest.json` + valid index registers in `rejected_ds41` before alias fallback
  //     - P0-5: Unconditional root-label prefix protection for single AND split files when `./models` disappears
  //     - P1-2: Valid runnable `core.vxds` stays discoverable in Router even with incomplete raw SafeTensors while `vx rm` refuses deletion safely
  {
    const fs::path r6base = fs::temp_directory_path() / "vx_r6_regressions";
    std::error_code ec;
    fs::remove_all(r6base, ec);

    // 12a. R6 P0-3: Co-located `qwen3_moe` with `_name_or_path: "D:/models/ds41"` AND `deepseek_v3` config.json
    //      MUST NOT be treated as DS41-owned raw SafeTensors!
    {
      const fs::path cache = r6base / "p03_cache";
      const fs::path d_qwen = cache / "ds_qwen_path";
      const fs::path d_v3 = cache / "ds_v3_coloc";
      fs::create_directories(d_qwen, ec);
      fs::create_directories(d_v3, ec);

      { std::ofstream f(d_qwen / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_qwen / "manifest.json"); f << R"({"format":"deepseek_v41","version":1})"; }
      { std::ofstream f(d_qwen / "config.json"); f << R"({"model_type":"qwen3_moe","_name_or_path":"D:/models/ds41"})"; }
      { std::ofstream f(d_qwen / "model.safetensors"); f << "qwen-weights"; }
      { std::ofstream f(d_qwen / "tokenizer.json"); f << R"({"model":"qwen"})"; }

      { std::ofstream f(d_v3 / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_v3 / "manifest.json"); f << R"({"format":"deepseek_v41","version":1})"; }
      { std::ofstream f(d_v3 / "config.json"); f << R"({"model_type":"deepseek_v3","architectures":["DeepseekV3ForCausalLM"]})"; }
      { std::ofstream f(d_v3 / "model.safetensors"); f << "v3-weights"; }
      { std::ofstream f(d_v3 / "tokenizer.json"); f << R"({"model":"v3"})"; }

      std::string rm_id, rm_err;
      check(vx::serve::remove_cached_serve_model("ds_qwen_path", rm_id, rm_err, cache) &&
                !fs::exists(d_qwen / "core.vxds") && !fs::exists(d_qwen / "manifest.json") &&
                fs::exists(d_qwen / "config.json") && fs::exists(d_qwen / "model.safetensors") &&
                fs::exists(d_qwen / "tokenizer.json"),
            "codex-r6 P0-3: qwen3_moe with _name_or_path 'D:/models/ds41' preserved when deleting co-located DS41");
      check(vx::serve::remove_cached_serve_model("ds_v3_coloc", rm_id, rm_err, cache) &&
                !fs::exists(d_v3 / "core.vxds") && !fs::exists(d_v3 / "manifest.json") &&
                fs::exists(d_v3 / "config.json") && fs::exists(d_v3 / "model.safetensors") &&
                fs::exists(d_v3 / "tokenizer.json"),
            "codex-r6 P0-3: deepseek_v3 config/weights/tokenizer preserved when deleting co-located DS41");
    }

    // 12b. R6 P0-4: DS41 `manifest.json` + empty/corrupt `config.json` + valid `model.safetensors.index.json`
    //      MUST register in `rejected_ds41` so `vx rm ds41` refuses instead of deleting `other/ds41.gguf`!
    {
      const fs::path cache = r6base / "p04_cache";
      const fs::path d_empty = cache / "ds41_empty_cfg";
      const fs::path d_trunc = cache / "ds41_trunc_cfg";
      const fs::path other = cache / "other";
      fs::create_directories(d_empty, ec);
      fs::create_directories(d_trunc, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(d_empty / "manifest.json"); f << R"({"format":"deepseek_v41"})"; }
      { std::ofstream f(d_empty / "config.json"); /* intentionally empty */ }
      { std::ofstream f(d_empty / "model.safetensors.index.json"); f << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})"; }
      { std::ofstream f(d_empty / "model-00001-of-00001.safetensors"); f << "st-shard"; }
      { std::ofstream f(other / "ds41_empty_cfg.gguf"); f << "other-empty"; }

      { std::ofstream f(d_trunc / "manifest.json"); f << R"({"format":"deepseek_v41"})"; }
      { std::ofstream f(d_trunc / "config.json"); f << R"({"model_type": "deepseek_v41")"; }
      { std::ofstream f(d_trunc / "model.safetensors.index.json"); f << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})"; }
      { std::ofstream f(d_trunc / "model-00001-of-00001.safetensors"); f << "st-shard"; }
      { std::ofstream f(other / "ds41_trunc_cfg.gguf"); f << "other-trunc"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41_empty_cfg", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_empty_cfg.gguf"),
            "codex-r6 P0-4: DS41 manifest + empty config.json + valid index refused before alias fallback");
      check(!vx::serve::remove_cached_serve_model("ds41_trunc_cfg", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41_trunc_cfg.gguf"),
            "codex-r6 P0-4: DS41 manifest + truncated config.json + valid index refused before alias fallback");
    }

    // 12c. R6 P0-5: Unconditional root-label prefix protection for single-file extension aliases when `./models` disappears!
    {
      const fs::path cache = r6base / "p05_cache";
      const fs::path sub_models = cache / "models";
      fs::create_directories(sub_models, ec);
      { std::ofstream f(cache / "m.gguf"); f << "root-gguf"; }
      { std::ofstream f(cache / "m.fitq"); f << "root-fitq"; }
      { std::ofstream f(sub_models / "m.gguf"); f << "nested-single-gguf"; }

      std::string rm_id, rm_err;
      // External `./models` (which previously exposed `models/m.gguf`) is absent/unmounted (`extra_dirs = {}`):
      check(!vx::serve::remove_cached_serve_model("models/m.gguf", rm_id, rm_err, cache) &&
                fs::exists(sub_models / "m.gguf") && fs::exists(cache / "m.gguf") && fs::exists(cache / "m.fitq"),
            "codex-r6 P0-5: rm 'models/m.gguf' with unmounted ./models refuses single-file extension alias and preserves cache/models/m.gguf");
      // Exact listed ID `models/m` STILL deletes `cache/models/m.gguf` cleanly!
      check(vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, cache) &&
                !fs::exists(sub_models / "m.gguf") && fs::exists(cache / "m.gguf") && fs::exists(cache / "m.fitq"),
            "codex-r6 P0-5: exact listed ID 'models/m' deletes cache/models/m.gguf cleanly");
    }

    // 12d. R6 P1-2: Valid runnable `core.vxds` + tokenizer + DS41 `config.json` + incomplete `model-00001-of-00002.safetensors`
    //      MUST remain discoverable by `scan_serve_models_dirs()` / Router Mode, while `remove_cached_serve_model()` refuses deletion safely!
    {
      const fs::path cache = r6base / "p12_cache";
      const fs::path d_vxds = cache / "ds41_runnable";
      const fs::path other = cache / "other";
      fs::create_directories(d_vxds, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(d_vxds / "core.vxds"); f << "vxds-core-valid"; }
      { std::ofstream f(d_vxds / "tokenizer.json"); f << R"({"version":"1.0"})"; }
      { std::ofstream f(d_vxds / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_vxds / "model-00001-of-00002.safetensors"); f << "interrupted-raw-st"; }
      { std::ofstream f(other / "ds41_runnable.gguf"); f << "other-gguf"; }

      const auto router_models = vx::serve::scan_serve_models_dirs({cache});
      bool found_runnable = false;
      for (const auto& b : router_models) {
        if (b.model_id == "ds41_runnable" && b.is_ds41_dir) found_runnable = true;
      }
      check(found_runnable,
            "codex-r6 P1-2: valid runnable core.vxds remains discoverable in Router catalog despite incomplete raw safetensors");

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41_runnable", rm_id, rm_err, cache) &&
                fs::exists(d_vxds / "core.vxds") &&
                fs::exists(d_vxds / "model-00001-of-00002.safetensors") &&
                fs::exists(other / "ds41_runnable.gguf"),
            "codex-r6 P1-2: rm 'ds41_runnable' refuses deletion while raw safetensors are incomplete and preserves all files");
    }

    fs::remove_all(r6base, ec);
  }

  // 13. Codex Round 7 regression suite:
  //     - P0-3: Corrupt `config.json` + valid `model.safetensors.index.json` (NO `manifest.json`) registers in `rejected_ds41`
  //     - P0-4: Relative `--models-dir .` shares `compute_root_label()` across `list` and `rm` (preserves nested split shards)
  //     - P0-5: Damaged DS41 discovered via additional root `--models-dir cache/org/repo` still refused on deletion
  //     - P1-1: Missing shard referenced in `model.safetensors.index.json` `weight_map` neither servable nor deletable
  //     - P1-2: `vx::ds41::resolve_deepseek_v41_paths()` on mixed dir (`core.vxds` + Qwen/DeepSeek-V3 `config.json` + `model.safetensors`) selects `SourceFormat::Vxds`!
  {
    const fs::path r7base = fs::temp_directory_path() / "vx_r7_regressions";
    std::error_code ec;
    fs::remove_all(r7base, ec);

    // 13a. R7 P0-3: Corrupt/truncated `config.json` + valid index + shard WITHOUT `manifest.json` or `.vxds`
    {
      const fs::path cache = r7base / "p03_nomani_cache";
      const fs::path dsdir = cache / "ds41";
      const fs::path other = cache / "other";
      fs::create_directories(dsdir, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(dsdir / "config.json"); f << R"({"model_type":"deepseek_v41",)"; }
      { std::ofstream f(dsdir / "model.safetensors.index.json"); f << R"({"weight_map":{"w":"model-00001-of-00001.safetensors"}})"; }
      { std::ofstream f(dsdir / "model-00001-of-00001.safetensors"); f << "st-shard"; }
      { std::ofstream f(other / "ds41.gguf"); f << "other-gguf"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41.gguf"),
            "codex-r7 P0-3: corrupt config.json + valid index without manifest.json refused before alias fallback (other/ds41.gguf preserved)");
    }

    // 13b. R7 P0-4: Relative `--models-dir .` from inside `mirror/` shares `compute_root_label()` with `list`!
    {
      const fs::path work = r7base / "p04_rel";
      const fs::path mirror = work / "mirror";
      const fs::path cache = work / "cache";
      const fs::path nested = cache / "mirror";
      fs::create_directories(mirror, ec);
      fs::create_directories(nested, ec);

      { std::ofstream f(mirror / "m.gguf"); f << "ext-m"; }
      { std::ofstream f(cache / "m.gguf"); f << "cache-m"; }
      { std::ofstream f(nested / "m-00001-of-00002.gguf"); f << "split1"; }
      { std::ofstream f(nested / "m-00002-of-00002.gguf"); f << "split2"; }

      const fs::path saved_cwd = fs::current_path(ec);
      fs::current_path(mirror, ec);
      const auto listed = vx::serve::list_cached_serve_models({fs::path(".")}, fs::path("../cache"));
      bool has_mirror_m = false;
      for (const auto& it : listed) {
        if (it.id == "mirror/m") has_mirror_m = true;
      }
      // External mirror/m.gguf disappears, then `vx rm mirror/m --cache-dir ../cache --models-dir .` runs!
      fs::remove(mirror / "m.gguf", ec);
      std::string rm_id, rm_err;
      const bool rm_ok = vx::serve::remove_cached_serve_model("mirror/m", rm_id, rm_err, fs::path("../cache"), {fs::path(".")});
      fs::current_path(saved_cwd, ec);

      check(has_mirror_m && !rm_ok &&
                fs::exists(nested / "m-00001-of-00002.gguf") &&
                fs::exists(nested / "m-00002-of-00002.gguf"),
            "codex-r7 P0-4: relative '--models-dir .' resolves root label 'mirror' and protects nested cache/mirror split shards");
    }

    // 13c. R7 P0-5: Deep damaged DS41 discovered via additional root `--models-dir cache/org/repo` MUST be refused!
    {
      const fs::path cache = r7base / "p05_deep_cache";
      const fs::path extra_root = cache / "org" / "repo";
      const fs::path d_deep = extra_root / "ds41";
      fs::create_directories(d_deep, ec);
      { std::ofstream f(d_deep / "core.vxds"); f << "vxds-core-valid"; }
      { std::ofstream f(d_deep / "tokenizer.json"); f << R"({"version":"1.0"})"; }
      { std::ofstream f(d_deep / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_deep / "model-00001-of-00002.safetensors"); f << "incomplete-st"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache, {extra_root}) &&
                fs::exists(d_deep / "core.vxds") &&
                fs::exists(d_deep / "model-00001-of-00002.safetensors"),
            "codex-r7 P0-5: damaged DS41 discovered via extra root cache/org/repo refused on rm and core.vxds preserved");
    }

    // 13d. R7 P1-1: Valid 2-shard `model.safetensors.index.json` missing shard 2 on disk -> NOT servable AND NOT deletable!
    {
      const fs::path cache = r7base / "p11_missing_shard";
      const fs::path dsdir = cache / "ds_partial";
      const fs::path other = cache / "other";
      fs::create_directories(dsdir, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(dsdir / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(dsdir / "model.safetensors.index.json");
        f << R"({"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}})"; }
      { std::ofstream f(dsdir / "model-00001-of-00002.safetensors"); f << "only-shard-1"; }
      { std::ofstream f(other / "ds_partial.gguf"); f << "other-partial"; }

      const auto scanned = vx::serve::scan_serve_models_dirs({cache});
      bool advertised = false;
      for (const auto& b : scanned) {
        if (b.model_id == "ds_partial") advertised = true;
      }
      std::string rm_id, rm_err;
      check(!advertised &&
                !vx::serve::remove_cached_serve_model("ds_partial", rm_id, rm_err, cache) &&
                fs::exists(dsdir / "model-00001-of-00002.safetensors") &&
                fs::exists(other / "ds_partial.gguf"),
            "codex-r7 P1-1: 2-shard index missing shard 2 is NOT advertised as servable and refused safely on rm");
    }

    // 13e. R7 P1-2: Mixed dir (`core.vxds` + DS41 `manifest.json` + Qwen/DeepSeek-V3 `config.json` + `model.safetensors`)
    //      resolves cleanly to `SourceFormat::Vxds` (`core.vxds`) in `vx::ds41::resolve_deepseek_v41_paths()`!
    {
      const fs::path d_qwen = r7base / "p12_qwen_mix";
      const fs::path d_v3 = r7base / "p12_v3_mix";
      fs::create_directories(d_qwen, ec);
      fs::create_directories(d_v3, ec);

      { std::ofstream f(d_qwen / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_qwen / "manifest.json"); f << R"({"format":"deepseek_v41","version":1})"; }
      { std::ofstream f(d_qwen / "config.json"); f << R"({"model_type":"qwen3_moe","_name_or_path":"D:/models/ds41"})"; }
      { std::ofstream f(d_qwen / "model.safetensors"); f << "qwen-st"; }
      { std::ofstream f(d_qwen / "tokenizer.json"); f << R"({"version":"1.0"})"; }

      { std::ofstream f(d_v3 / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_v3 / "manifest.json"); f << R"({"format":"deepseek_v41","version":1})"; }
      { std::ofstream f(d_v3 / "config.json"); f << R"({"model_type":"deepseek_v3","architectures":["DeepseekV3ForCausalLM"]})"; }
      { std::ofstream f(d_v3 / "model.safetensors"); f << "v3-st"; }
      { std::ofstream f(d_v3 / "tokenizer.json"); f << R"({"version":"1.0"})"; }

      vx::ds41::ResolvedDs41Paths rp_qwen, rp_v3;
      std::string err_q, err_v3;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      check(vx::ds41::resolve_deepseek_v41_paths(d_qwen, &rp_qwen, &err_q, core_only) &&
                rp_qwen.format == vx::ds41::SourceFormat::Vxds &&
                rp_qwen.core_paths.size() == 1 &&
                rp_qwen.core_paths[0].filename() == "core.vxds" &&
                rp_qwen.tokenizer_path.empty(),
            "codex-r7/r8 P1-2/P1-1: mixed dir with Qwen config.json + unverified tokenizer resolves to SourceFormat::Vxds and leaves tokenizer_path empty");
      check(vx::ds41::resolve_deepseek_v41_paths(d_v3, &rp_v3, &err_v3, core_only) &&
                rp_v3.format == vx::ds41::SourceFormat::Vxds &&
                rp_v3.core_paths.size() == 1 &&
                rp_v3.core_paths[0].filename() == "core.vxds" &&
                rp_v3.tokenizer_path.empty(),
            "codex-r7/r8 P1-2/P1-1: mixed dir with DeepSeek-V3 config.json + unverified tokenizer resolves to SourceFormat::Vxds and leaves tokenizer_path empty");
    }

    fs::remove_all(r7base, ec);
  }

  // 14. Codex Round 8 regression suite:
  //     - P0-4: Damaged DS41 in nested `--models-dir cache/org/repo` AND external `--models-dir mirror` block alias fallback
  //     - P0-5: Symlink/junction `./models -> ./weights` retains BOTH `"models"` and `"weights"` root-label protection
  //     - P1-1: Mixed dir with Qwen tokenizer leaves `tokenizer_path` empty (requiring `--tok-dir`), while compatible DS41 tokenizer binds cleanly
  //     - P1-2: Mixed dir (`core.vxds` + compatible DS41 tokenizer + Qwen `config.json` + incomplete Qwen `model.safetensors.index.json`)
  //             stays discoverable in Router catalog AND refuses deletion via `vx rm`
  //     - P1-3: UTF-8 BOM `{"model_type":"deepseek_v41"}` `config.json` resolves cleanly to `SourceFormat::RawSafetensors` & `inspect_ds41_config_json`!
  {
    const fs::path r8base = fs::temp_directory_path() / "vx_r8_regressions";
    std::error_code ec;
    fs::remove_all(r8base, ec);

    // 14a. R8 P0-4: Damaged nested `--models-dir cache/org/repo` (`team/ds41`) AND external `--models-dir mirror` (`ds41`)
    {
      const fs::path cache = r8base / "p04_cache";
      const fs::path extra_nested = cache / "org" / "repo";
      const fs::path dmg_nested = extra_nested / "team" / "ds41";
      const fs::path cache_split = cache / "team";
      const fs::path mirror = r8base / "p04_mirror";
      const fs::path dmg_ext = mirror / "ds41";
      const fs::path cache_other = cache / "other";
      fs::create_directories(dmg_nested, ec);
      fs::create_directories(cache_split, ec);
      fs::create_directories(dmg_ext, ec);
      fs::create_directories(cache_other, ec);

      { std::ofstream f(dmg_nested / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(dmg_nested / "model.safetensors.index.json");
        f << R"({"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}})"; }
      { std::ofstream f(dmg_nested / "model-00001-of-00002.safetensors"); f << "s1"; }
      { std::ofstream f(cache_split / "ds41-00001-of-00002.gguf"); f << "split1"; }
      { std::ofstream f(cache_split / "ds41-00002-of-00002.gguf"); f << "split2"; }

      { std::ofstream f(dmg_ext / "config.json"); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(dmg_ext / "model.safetensors.index.json");
        f << R"({"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}})"; }
      { std::ofstream f(dmg_ext / "model-00001-of-00002.safetensors"); f << "s1"; }
      { std::ofstream f(cache_other / "ds41.gguf"); f << "other-gguf"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("team/ds41", rm_id, rm_err, cache, {extra_nested}) &&
                fs::exists(cache_split / "ds41-00001-of-00002.gguf") &&
                fs::exists(cache_split / "ds41-00002-of-00002.gguf"),
            "codex-r8 P0-4a: damaged nested extra root 'team/ds41' refused before split-GGUF alias fallback");
      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache, {mirror}) &&
                fs::exists(cache_other / "ds41.gguf"),
            "codex-r8 P0-4b: damaged external root 'mirror/ds41' refused before 'other/ds41.gguf' alias fallback");
    }

    // 14b. R8 P0-5: Symlink/junction `./models -> ./weights` retains `"models"` root-label protection!
    {
      const fs::path work = r8base / "p05_link";
      const fs::path weights = work / "weights";
      const fs::path models_link = work / "models";
      const fs::path cache = work / "cache";
      const fs::path nested = cache / "models";
      fs::create_directories(weights, ec);
      fs::create_directories(nested, ec);
      { std::ofstream f(cache / "m.gguf"); f << "cache-m"; }
      { std::ofstream f(nested / "m-00001-of-00002.gguf"); f << "split1"; }
      { std::ofstream f(nested / "m-00002-of-00002.gguf"); f << "split2"; }

      bool link_created = false;
#if defined(_WIN32)
      {
        const std::string cmd = "cmd /c mklink /J \"" + vx::platform::path_to_utf8(models_link) +
                                "\" \"" + vx::platform::path_to_utf8(weights) + "\" >nul 2>&1";
        link_created = (std::system(cmd.c_str()) == 0);
      }
#else
      fs::create_directory_symlink(weights, models_link, ec);
      link_created = !ec;
#endif
      if (link_created) {
        std::string rm_id, rm_err;
        check(!vx::serve::remove_cached_serve_model("models/m", rm_id, rm_err, cache, {models_link}) &&
                  fs::exists(nested / "m-00001-of-00002.gguf") &&
                  fs::exists(nested / "m-00002-of-00002.gguf"),
              "codex-r8 P0-5: symlink/junction models->weights retains 'models' root label and protects nested split shards");
        // Clean up junction safely before fs::remove_all
        fs::remove(models_link, ec);
      }
    }

    // 14c. R8 P1-1 & P1-2: Mixed dir with Qwen tokenizer vs compatible DS41 tokenizer + incomplete Qwen index!
    {
      const fs::path cache = r8base / "p11_p12_cache";
      const fs::path d_qtok = cache / "mix_qwen_tok";
      const fs::path d_dstok = cache / "mix_ds41_tok_inc_idx";
      fs::create_directories(d_qtok, ec);
      fs::create_directories(d_dstok, ec);

      // Mixed dir 1 (P1-1): core.vxds + Qwen config + Qwen tokenizer.json & tokenizer_config.json
      { std::ofstream f(d_qtok / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_qtok / "config.json"); f << R"({"model_type":"qwen3_moe"})"; }
      { std::ofstream f(d_qtok / "tokenizer_config.json");
        f << R"({"tokenizer_class":"Qwen2TokenizerFast","eos_token":"<|im_end|>"})"; }
      { std::ofstream f(d_qtok / "tokenizer.json");
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"<|im_start|>":151644,"<|im_end|>":151645},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp_q;
      std::string err_q;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      check(vx::ds41::resolve_deepseek_v41_paths(d_qtok, &rp_q, &err_q, core_only) &&
                rp_q.format == vx::ds41::SourceFormat::Vxds &&
                rp_q.tokenizer_path.empty() &&
                !vx::ds41::is_ds41_compatible_tokenizer_dir(d_qtok),
            "codex-r8 P1-1: mixed dir with Qwen tokenizer does NOT auto-bind tokenizer_path (requires --tok-dir)");

      // Mixed dir 2 (P1-2): core.vxds + compatible DS41 tokenizer + Qwen config.json + incomplete Qwen model.safetensors.index.json!
      { std::ofstream f(d_dstok / "core.vxds"); f << "vxds-core"; }
      { std::ofstream f(d_dstok / "config.json"); f << R"({"model_type":"qwen3_moe","eos_token_id":151645})"; }
      { std::ofstream f(d_dstok / "model.safetensors.index.json");
        f << R"({"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}})"; }
      { std::ofstream f(d_dstok / "model-00001-of-00002.safetensors"); f << "qwen-s1-only"; }
      { std::ofstream f(d_dstok / "tokenizer.json");
        f << R"({"pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"}},"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_dstok / "tokenizer_config.json");
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }

      vx::ds41::ResolvedDs41Paths rp_ds;
      std::string err_ds;
      check(vx::ds41::resolve_deepseek_v41_paths(d_dstok, &rp_ds, &err_ds, core_only) &&
                rp_ds.format == vx::ds41::SourceFormat::Vxds &&
                rp_ds.tokenizer_path == fs::weakly_canonical(d_dstok, ec),
            "codex-r8 P1-1/P1-2: mixed dir with verified DS41 tokenizer + incomplete Qwen index resolves to Vxds with dir tokenizer");

      const auto cat = vx::serve::scan_serve_models_dirs({cache});
      bool found_dstok = false;
      for (const auto& b : cat) {
        if (b.model_id == "mix_ds41_tok_inc_idx" && b.is_ds41_dir) found_dstok = true;
      }
      std::string rm_id, rm_err;
      check(found_dstok &&
                !vx::serve::remove_cached_serve_model("mix_ds41_tok_inc_idx", rm_id, rm_err, cache) &&
                fs::exists(d_dstok / "core.vxds") &&
                fs::exists(d_dstok / "model-00001-of-00002.safetensors"),
            "codex-r8 P1-2: healthy core.vxds alongside incomplete Qwen index stays discoverable in Router catalog while vx rm refuses safely");
    }

    // 14d. R8 P1-3: UTF-8 BOM `{"model_type":"deepseek_v41"}` `config.json` + `model.safetensors`!
    {
      const fs::path d_bom = r8base / "p13_bom_ds41";
      fs::create_directories(d_bom, ec);
      {
        std::ofstream f(d_bom / "config.json", std::ios::binary);
        f.write("\xEF\xBB\xBF", 3);
        f << R"({"model_type":"deepseek_v41"})";
      }
      { std::ofstream f(d_bom / "model.safetensors", std::ios::binary); f << "raw-st"; }

      const auto ci = vx::ds41::inspect_ds41_config_json(d_bom / "config.json");
      vx::ds41::ResolvedDs41Paths rp_bom;
      std::string err_bom;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      check(ci.file_exists && ci.json_valid && ci.identifies_ds41 &&
                vx::ds41::is_deepseek_v41_model_path(d_bom) &&
                vx::ds41::resolve_deepseek_v41_paths(d_bom, &rp_bom, &err_bom, core_only) &&
                rp_bom.format == vx::ds41::SourceFormat::RawSafetensors &&
                rp_bom.core_paths.size() == 1 &&
                rp_bom.core_paths[0].filename() == "model.safetensors",
            "codex-r8 P1-3: UTF-8 BOM config.json resolves cleanly to SourceFormat::RawSafetensors");
    }

    fs::remove_all(r8base, ec);
  }

  // 15. Codex Round 9 regression suite:
  //     - P0-8: `core.vxds` + incomplete DS41 GGUF `Q4-00001-of-00002.gguf` registers `ds41` in `RejectedDs41Dir`,
  //             blocking alias fallback to `other/ds41.gguf`!
  //     - P0-9: Junctioned `--cache-dir local -> weights` retains `"local"` in protected root labels,
  //             blocking `vx rm local/m --cache-dir local --models-dir mirror` from deleting `local/local/m-00001..00002.gguf`!
  //     - P1-1: Generic `\p{N}{1,3}` pre_tokenizer regex NEVER grants DS41 tokenizer identity (rejected in mixed dir & preserves
  //             non-DS41 `config.json` BOS/EOS IDs in `load_vocab_dir()`), while genuine DeepSeek special tokens WITHOUT `\p{N}{1,3}`
  //             are recognized identically by BOTH `is_ds41_compatible_tokenizer_dir()` and `load_vocab_dir()`!
  //     - P1-2: Schema-first `load_vocab_dir()` loads valid DS41 HF `tokenizer.json` cleanly even when stale `vocab.json`/`merges.txt` coexist!
  {
    const fs::path r9base = fs::temp_directory_path() / "vx_r9_regressions";
    std::error_code ec;
    fs::remove_all(r9base, ec);

    // 15a. R9 P0-8: Incomplete DS41 GGUF alongside `core.vxds` protects `other/ds41.gguf`!
    {
      const fs::path cache = r9base / "p08_cache";
      const fs::path dsdir = cache / "ds41";
      const fs::path other = cache / "other";
      fs::create_directories(dsdir, ec);
      fs::create_directories(other, ec);

      { std::ofstream f(dsdir / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(dsdir / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      // Write a minimal valid GGUF v3 shard 1 of 2 with `general.architecture = "deepseek_v41"` (shard 2 intentionally missing!).
      {
        std::ofstream f(dsdir / "Q4-00001-of-00002.gguf", std::ios::binary | std::ios::trunc);
        auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto put_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
        auto put_str = [&](std::string_view s) {
          put_u64(static_cast<uint64_t>(s.size()));
          f.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        put_u32(0x46554747u);  // "GGUF"
        put_u32(3u);           // version 3
        put_u64(0u);           // n_tensors
        put_u64(3u);           // n_kv: general.architecture, split.no, split.count
        put_str("general.architecture");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        put_str("deepseek_v41");
        put_str("split.no");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(0u);
        put_str("split.count");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(2u);
      }
      { std::ofstream f(other / "ds41.gguf", std::ios::binary); f << "unrelated-other-gguf"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache) &&
                fs::exists(other / "ds41.gguf") &&
                fs::exists(dsdir / "core.vxds") &&
                fs::exists(dsdir / "Q4-00001-of-00002.gguf"),
            "codex-r9 P0-8: core.vxds + incomplete DS41 GGUF registers ds41 in RejectedDs41Dir and protects other/ds41.gguf");
    }

    // 15b. R9 P0-9: Junctioned `--cache-dir local -> weights` protects `local/local/m-00001..00002.gguf`!
    {
      const fs::path work = r9base / "p09_cache_link";
      const fs::path weights = work / "weights";
      const fs::path local_link = work / "local";
      const fs::path nested = weights / "local";
      const fs::path mirror = work / "mirror";
      fs::create_directories(nested, ec);
      fs::create_directories(mirror, ec);
      { std::ofstream f(weights / "m.gguf", std::ios::binary); f << "root-m"; }
      { std::ofstream f(nested / "m-00001-of-00002.gguf", std::ios::binary); f << "nested-s1"; }
      { std::ofstream f(nested / "m-00002-of-00002.gguf", std::ios::binary); f << "nested-s2"; }
      { std::ofstream f(mirror / "m.gguf", std::ios::binary); f << "mirror-m"; }

      bool link_created = false;
#if defined(_WIN32)
      {
        const std::string cmd = "cmd /c mklink /J \"" + vx::platform::path_to_utf8(local_link) +
                                "\" \"" + vx::platform::path_to_utf8(weights) + "\" >nul 2>&1";
        link_created = (std::system(cmd.c_str()) == 0);
      }
#else
      fs::create_directory_symlink(weights, local_link, ec);
      link_created = !ec;
#endif
      if (link_created) {
        std::string rm_id, rm_err;
        check(!vx::serve::remove_cached_serve_model("local/m", rm_id, rm_err, local_link, {mirror}) &&
                  fs::exists(weights / "m.gguf") &&
                  fs::exists(nested / "m-00001-of-00002.gguf") &&
                  fs::exists(nested / "m-00002-of-00002.gguf"),
              "codex-r9 P0-9: junctioned --cache-dir local->weights retains 'local' label and refuses deleting nested split shards");
        fs::remove(local_link, ec);
      }
    }

    // 15c. R9 P1-1: Generic `\p{N}{1,3}` alone is NOT DS41 identity, while genuine DeepSeek special tokens ARE shared with load_vocab_dir!
    {
      const fs::path d_tek = r9base / "p11_tekken_num3";
      const fs::path d_ds_no_regex = r9base / "p11_ds_special_only";
      fs::create_directories(d_tek, ec);
      fs::create_directories(d_ds_no_regex, ec);

      // Non-DS41 BPE tokenizer with `\p{N}{1,3}` and NO DeepSeek special tokens + own config.json (bos=1, eos=2)
      { std::ofstream f(d_tek / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_tek / "config.json", std::ios::binary);
        f << R"({"model_type":"mistral","bos_token_id":1,"eos_token_id":2})"; }
      { std::ofstream f(d_tek / "tokenizer.json", std::ios::binary);
        f << R"({"pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"}},"model":{"type":"BPE","vocab":{"a":0,"<s>":1,"</s>":2,"b":3},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp_tek;
      std::string err_tek;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      const vx::serve::VocabData v_tek = vx::serve::load_vocab_dir(d_tek);
      check(!vx::ds41::is_ds41_compatible_tokenizer_dir(d_tek) &&
                vx::ds41::resolve_deepseek_v41_paths(d_tek, &rp_tek, &err_tek, core_only) &&
                rp_tek.format == vx::ds41::SourceFormat::Vxds &&
                rp_tek.tokenizer_path.empty() &&
                v_tek.pre != "deepseek-v3" &&
                v_tek.bos == 1 && v_tek.eos == 2,
            "codex-r9 P1-1a: generic \\p{N}{1,3} without DeepSeek special tokens is NOT DS41 and preserves non-DS41 config.json BOS/EOS");

      // Genuine DS41 tokenizer WITHOUT `\p{N}{1,3}` in pre_tokenizer, mixed with Qwen config.json (bos=0, eos=1)
      { std::ofstream f(d_ds_no_regex / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_ds_no_regex / "config.json", std::ios::binary);
        f << R"({"model_type":"qwen3_moe","bos_token_id":0,"eos_token_id":1})"; }
      { std::ofstream f(d_ds_no_regex / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_ds_no_regex / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }

      vx::ds41::ResolvedDs41Paths rp_ds;
      std::string err_ds;
      const vx::serve::VocabData v_ds = vx::serve::load_vocab_dir(d_ds_no_regex);
      check(vx::ds41::is_ds41_compatible_tokenizer_dir(d_ds_no_regex) &&
                vx::ds41::resolve_deepseek_v41_paths(d_ds_no_regex, &rp_ds, &err_ds, core_only) &&
                rp_ds.tokenizer_path == fs::weakly_canonical(d_ds_no_regex, ec) &&
                v_ds.pre == "deepseek-v3" &&
                v_ds.bos == 2 && v_ds.eos == 3,
            "codex-r9 P1-1b: DeepSeek special tokens without \\p{N}{1,3} shared by is_ds41_compatible_tokenizer_dir & load_vocab_dir (ignores Qwen config IDs)");
    }

    // 15d. R9 P1-2: Schema-first `load_vocab_dir()` loads valid DS41 HF `tokenizer.json` even when stale `vocab.json` & `merges.txt` coexist!
    {
      const fs::path d_stale = r9base / "p12_hf_with_stale_vocab";
      fs::create_directories(d_stale, ec);
      { std::ofstream f(d_stale / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_stale / "config.json", std::ios::binary); f << R"({"model_type":"qwen3_moe","bos_token_id":0,"eos_token_id":1})"; }
      // Stale exported-format files left behind from another model in the mixed dir:
      { std::ofstream f(d_stale / "vocab.json", std::ios::binary); f << R"({"stale0":0,"stale1":1})"; }
      { std::ofstream f(d_stale / "merges.txt", std::ios::binary); f << "#version: 0.2\n"; }
      // Valid DS41 HuggingFace tokenizer.json (`"model"` is an object, NOT a string!):
      { std::ofstream f(d_stale / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_stale / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }

      vx::ds41::ResolvedDs41Paths rp_st;
      std::string err_st;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      const vx::serve::VocabData v_st = vx::serve::load_vocab_dir(d_stale);
      check(vx::ds41::is_ds41_compatible_tokenizer_dir(d_stale) &&
                vx::ds41::resolve_deepseek_v41_paths(d_stale, &rp_st, &err_st, core_only) &&
                rp_st.format == vx::ds41::SourceFormat::Vxds &&
                rp_st.tokenizer_path == fs::weakly_canonical(d_stale, ec) &&
                v_st.pre == "deepseek-v3" &&
                v_st.tokens.size() == 4 &&
                v_st.bos == 2 && v_st.eos == 3,
            "codex-r9 P1-2: schema-first load_vocab_dir loads DS41 HF tokenizer.json even when stale vocab.json/merges.txt coexist");
    }

    // 15e. WebUI R9 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("buildTouchedCandidate") != std::string::npos &&
                html.find("isUnmodifiedInFlightEdit") != std::string::npos &&
                html.find("makeRecoveryId") != std::string::npos &&
                html.find("activeDraftId") != std::string::npos &&
                html.find("parentUserImages") != std::string::npos &&
                html.find("skipSavePrev") != std::string::npos,
            "codex-r9 WebUI structural markers present");
    }

    fs::remove_all(r9base, ec);
  }

  // 16. Codex Round 10 regression suite:
  //     - P0-1: Complete 2-shard DS41 GGUF alongside `core.vxds` (where `VtqGguf` takes precedence over `Vxds`),
  //             AND incomplete `cfg_identifies_ds41`-only directory -> BOTH protect directory ID `ds41` against
  //             alias-deleting unrelated `other/ds41.gguf`!
  //     - P1-2: Stale DeepSeek `tokenizer_config.json` paired with Llama `<|begin_of_text|>` / `<|eot_id|>`
  //             `tokenizer.json` MUST be rejected by `is_ds41_compatible_tokenizer_dir()` & leave `tokenizer_path`
  //             empty in mixed dir (requiring `--tok-dir`), AND `load_vocab_dir()` must NOT tag it `deepseek-v3`!
  //     - P1-3: Valid DS41 HF `tokenizer.json` alongside stale Qwen `<|im_start|>` `chat_template.jinja` MUST
  //             ignore the incompatible Qwen `chat_template.jinja` and fall back to validated HF / DS41 template!
  {
    const fs::path r10base = fs::temp_directory_path() / "vx_r10_regressions";
    std::error_code ec;
    fs::remove_all(r10base, ec);

    // 16a. R10 P0-1: Complete 2-shard DS41 GGUF + core.vxds AND cfg_identifies_ds41-only dir protect other/ds41.gguf!
    {
      auto write_ds41_shard = [](const fs::path& p, uint16_t split_no, uint16_t split_count) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto put_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
        auto put_str = [&](std::string_view s) {
          put_u64(static_cast<uint64_t>(s.size()));
          f.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        put_u32(0x46554747u);
        put_u32(3u);
        put_u64(0u);
        put_u64(3u);
        put_str("general.architecture");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        put_str("deepseek_v41");
        put_str("split.no");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(split_no);
        put_str("split.count");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U16));
        put_u16(split_count);
      };

      // Case 16a-1: Complete 2-shard DS41 GGUF alongside core.vxds
      const fs::path cache1 = r10base / "p01_complete_gguf";
      const fs::path ds1 = cache1 / "ds41";
      const fs::path oth1 = cache1 / "other";
      fs::create_directories(ds1, ec);
      fs::create_directories(oth1, ec);
      { std::ofstream f(ds1 / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(ds1 / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      write_ds41_shard(ds1 / "Q4-00001-of-00002.gguf", 0u, 2u);
      write_ds41_shard(ds1 / "Q4-00002-of-00002.gguf", 1u, 2u);
      { std::ofstream f(oth1 / "ds41.gguf", std::ios::binary); f << "unrelated-other-gguf"; }

      std::string rm_id, rm_err;
      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache1) &&
                fs::exists(oth1 / "ds41.gguf") &&
                fs::exists(ds1 / "core.vxds") &&
                fs::exists(ds1 / "Q4-00001-of-00002.gguf") &&
                fs::exists(ds1 / "Q4-00002-of-00002.gguf"),
            "codex-r10 P0-1a: complete 2-shard DS41 GGUF + core.vxds protects dir ID 'ds41' and preserves other/ds41.gguf");

      // Case 16a-2: Incomplete `cfg_identifies_ds41`-only directory (config.json only, no weights yet)
      const fs::path cache2 = r10base / "p01_cfg_only";
      const fs::path ds2 = cache2 / "ds41";
      const fs::path oth2 = cache2 / "other";
      fs::create_directories(ds2, ec);
      fs::create_directories(oth2, ec);
      { std::ofstream f(ds2 / "config.json", std::ios::binary); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(oth2 / "ds41.gguf", std::ios::binary); f << "unrelated-other-gguf-2"; }

      check(!vx::serve::remove_cached_serve_model("ds41", rm_id, rm_err, cache2) &&
                fs::exists(oth2 / "ds41.gguf") &&
                fs::exists(ds2 / "config.json"),
            "codex-r10 P0-1b: cfg_identifies_ds41-only incomplete checkpoint protects dir ID 'ds41' and preserves other/ds41.gguf");
    }

    // 16b. R10 P1-2: Stale DeepSeek tokenizer_config.json + Llama tokenizer.json MUST be rejected!
    {
      const fs::path d_llama = r10base / "p12_stale_ds_tcfg_llama_tok";
      fs::create_directories(d_llama, ec);
      { std::ofstream f(d_llama / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_llama / "config.json", std::ios::binary);
        f << R"({"model_type":"llama","bos_token_id":1,"eos_token_id":2})"; }
      // Stale DeepSeek tokenizer_config.json left in dir:
      { std::ofstream f(d_llama / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }
      // Actual HF tokenizer.json is Llama (`<|begin_of_text|>`, `<|eot_id|>`), vocab <= 129280:
      { std::ofstream f(d_llama / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"<|begin_of_text|>":1,"<|eot_id|>":2,"b":3},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp_l;
      std::string err_l;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      const vx::serve::VocabData v_l = vx::serve::load_vocab_dir(d_llama);
      check(!vx::ds41::is_ds41_compatible_tokenizer_dir(d_llama) &&
                vx::ds41::resolve_deepseek_v41_paths(d_llama, &rp_l, &err_l, core_only) &&
                rp_l.format == vx::ds41::SourceFormat::Vxds &&
                rp_l.tokenizer_path.empty() &&
                v_l.pre != "deepseek-v3" &&
                v_l.bos == 1 && v_l.eos == 2,
            "codex-r10 P1-2: stale DeepSeek tokenizer_config.json cannot approve Llama tokenizer.json and preserves Llama config IDs");
    }

    // 16c. R10 P1-3: Valid DS41 HF tokenizer.json + stale Qwen `<|im_start|>` chat_template.jinja ignores Qwen template!
    {
      const fs::path d_tmpl = r10base / "p13_stale_qwen_jinja";
      fs::create_directories(d_tmpl, ec);
      { std::ofstream f(d_tmpl / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_tmpl / "config.json", std::ios::binary); f << R"({"model_type":"qwen3_moe","bos_token_id":0,"eos_token_id":1})"; }
      { std::ofstream f(d_tmpl / "vocab.json", std::ios::binary); f << R"({"stale0":0,"stale1":1})"; }
      { std::ofstream f(d_tmpl / "merges.txt", std::ios::binary); f << "#version: 0.2\n"; }
      { std::ofstream f(d_tmpl / "chat_template.jinja", std::ios::binary);
        f << "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"; }
      { std::ofstream f(d_tmpl / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_tmpl / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>","chat_template":"<｜begin▁of▁sentence｜>{% for m in messages %}{{ m.content }}{% endfor %}"})"; }

      const vx::serve::VocabData v_t = vx::serve::load_vocab_dir(d_tmpl);
      check(v_t.pre == "deepseek-v3" &&
                v_t.chat_template.find("<|im_start|>") == std::string::npos &&
                v_t.chat_template.find("<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") != std::string::npos,
            "codex-r10 P1-3: stale Qwen chat_template.jinja is rejected and DS41 HF tokenizer_config.json template is used");

      // Also verify when tokenizer_config.json has NO chat_template, stale Qwen chat_template.jinja is skipped (empty -> DS41 default)!
      { std::ofstream f(d_tmpl / "tokenizer_config.json", std::ios::binary | std::ios::trunc);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }
      const vx::serve::VocabData v_t2 = vx::serve::load_vocab_dir(d_tmpl);
      check(v_t2.pre == "deepseek-v3" && v_t2.chat_template.empty(),
            "codex-r10 P1-3b: stale Qwen chat_template.jinja skipped cleanly to allow DS41 default chat template fallback");
    }

    // 16d. WebUI R10 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("deleteChatTransaction") != std::string::npos &&
                html.find("buildDeletionOnlyFallback") != std::string::npos &&
                html.find("evacuateForeignEditAndSwitch") != std::string::npos &&
                html.find("makeRecoveryId") != std::string::npos &&
                html.find("activeAttachments") != std::string::npos &&
                html.find("safeInvalidateDraftId") != std::string::npos,
            "codex-r10/r11 WebUI structural markers present");
    }

    fs::remove_all(r10base, ec);
  }

  // 17. Codex Round 11 regression suite:
  //     - P1-3: `core.vxds` + stale DeepSeek `tokenizer_config.json` + Llama `<|begin_of_text|>` / `<|eot_id|>`
  //             `tokenizer.json` with NO `config.json` MUST refuse auto-binding (`tokenizer_path.empty()`)!
  //     - P1-4: Valid DS41 HF `tokenizer.json` + Qwen `config.json` + stale Qwen `<|im_start|>` INSIDE
  //             `tokenizer_config.json.chat_template` MUST still approve the DS41 tokenizer AND ignore the stale Qwen template!
  //     - P1-5: Standard byte-level BPE HF tokenizer WITHOUT single-token `[INST]`/`[/INST]` + `[INST]{{ m.content }}[/INST]`
  //             template MUST preserve `chat_template` cleanly (NOT drop it causing HTTP 500)!
  {
    const fs::path r11base = fs::temp_directory_path() / "vx_r11_regressions";
    std::error_code ec;
    fs::remove_all(r11base, ec);

    // 17a. R11 P1-3: Llama tokenizer alongside core.vxds with NO config.json refused!
    {
      const fs::path d_nocfg = r11base / "p13_no_cfg_llama_tok";
      fs::create_directories(d_nocfg, ec);
      { std::ofstream f(d_nocfg / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_nocfg / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>"})"; }
      { std::ofstream f(d_nocfg / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"<|begin_of_text|>":1,"<|eot_id|>":2,"b":3},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      check(!vx::ds41::is_ds41_compatible_tokenizer_dir(d_nocfg) &&
                vx::ds41::resolve_deepseek_v41_paths(d_nocfg, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::Vxds &&
                rp.tokenizer_path.empty(),
            "codex-r11 P1-3: conflicting Llama tokenizer.json refused even when config.json is absent");
    }

    // 17b. R11 P1-4: Valid DS41 HF tokenizer + stale Qwen `<|im_start|>` inside tokenizer_config.json.chat_template!
    {
      const fs::path d_tcfg_tmpl = r11base / "p14_stale_qwen_in_tcfg_tmpl";
      fs::create_directories(d_tcfg_tmpl, ec);
      { std::ofstream f(d_tcfg_tmpl / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_tcfg_tmpl / "config.json", std::ios::binary);
        f << R"({"model_type":"qwen3_moe","bos_token_id":0,"eos_token_id":1})"; }
      { std::ofstream f(d_tcfg_tmpl / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_tcfg_tmpl / "tokenizer_config.json", std::ios::binary);
        f << R"({"bos_token":"<｜begin▁of▁sentence｜>","eos_token":"<｜end▁of▁sentence｜>","chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"})"; }

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      const vx::ds41::ResolveDs41Options core_only{false, false, false};
      const vx::serve::VocabData v = vx::serve::load_vocab_dir(d_tcfg_tmpl);
      check(vx::ds41::is_ds41_compatible_tokenizer_dir(d_tcfg_tmpl) &&
                vx::ds41::resolve_deepseek_v41_paths(d_tcfg_tmpl, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::Vxds &&
                rp.tokenizer_path == fs::weakly_canonical(d_tcfg_tmpl, ec) &&
                v.pre == "deepseek-v3" &&
                v.bos == 2 && v.eos == 3 &&
                v.chat_template.empty(),
            "codex-r11 P1-4: stale Qwen chat_template inside tokenizer_config.json does NOT reject valid DS41 tokenizer and is skipped");
    }

    // 17c. R11 P1-5: Standard byte-level BPE HF tokenizer WITHOUT single-token `[INST]` preserves `[INST]..[/INST]` template!
    {
      const fs::path d_inst = r11base / "p15_hf_bpe_inst_tmpl";
      fs::create_directories(d_inst, ec);
      { std::ofstream f(d_inst / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1,"[":2,"]":3},"merges":[]}})"; }
      { std::ofstream f(d_inst / "chat_template.jinja", std::ios::binary);
        f << "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"; }

      const vx::serve::VocabData v = vx::serve::load_vocab_dir(d_inst);
      check(v.chat_template == "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}",
            "codex-r11 P1-5: standard BPE HF tokenizer preserves [INST]..[/INST] chat_template without requiring single-token [INST]");
    }

    fs::remove_all(r11base, ec);
  }

  // 18. Codex Round 12 regression suite:
  //     - P1-2: Raw SafeTensors directory AND explicit `model.safetensors` with Llama tokenizer (`<|begin_of_text|>`,
  //             `<|eot_id|>`) MUST refuse auto-binding (`tokenizer_path.empty()`) just like `.vxds`!
  //     - P1-3: `core.vxds` + no `config.json` + HF BPE with actual `[INST]`/`[/INST]` special tokens in vocab
  //             MUST refuse auto-binding (`tokenizer_path.empty()`) consistently with `is_ds41_compatible_tokenizer_dir()`!
  //     - P1-4: Exported VoltaXceed tokenizer with `pre: "deepseek3"` alongside `core.vxds` MUST auto-bind cleanly!
  //     - P1-5: Valid DS41 `config.json` + DS41 HF `tokenizer.json` + stale `tokenizer_config.json` (`tokenizer_class: "Qwen2Tokenizer"`
  //             + `<|im_start|>` template) MUST still recognize `is_deepseek_model` & reject the stale Qwen template!
  {
    const fs::path r12base = fs::temp_directory_path() / "vx_r12_regressions";
    std::error_code ec;
    fs::remove_all(r12base, ec);
    const vx::ds41::ResolveDs41Options core_only{false, false, false};

    // 18a. R12 P1-2: Raw SafeTensors dir & explicit file reject Llama tokenizer!
    {
      const fs::path d_raw = r12base / "p12_raw_st_llama";
      fs::create_directories(d_raw, ec);
      { std::ofstream f(d_raw / "config.json", std::ios::binary); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_raw / "model.safetensors", std::ios::binary); f << "raw-st"; }
      { std::ofstream f(d_raw / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"<|begin_of_text|>":1,"<|eot_id|>":2,"b":3},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp_dir, rp_file;
      std::string err1, err2;
      check(vx::ds41::resolve_deepseek_v41_paths(d_raw, &rp_dir, &err1, core_only) &&
                rp_dir.format == vx::ds41::SourceFormat::RawSafetensors &&
                rp_dir.tokenizer_path.empty(),
            "codex-r12 P1-2a: Raw SafeTensors directory refuses conflicting Llama tokenizer auto-bind");
      check(vx::ds41::resolve_deepseek_v41_paths(d_raw / "model.safetensors", &rp_file, &err2, core_only) &&
                rp_file.format == vx::ds41::SourceFormat::RawSafetensors &&
                rp_file.tokenizer_path.empty(),
            "codex-r12 P1-2b: explicit model.safetensors refuses conflicting Llama tokenizer auto-bind");
    }

    // 18b. R12 P1-3: `core.vxds` + no `config.json` + HF BPE with `[INST]`/`[/INST]` vocab tokens refused!
    {
      const fs::path d_inst = r12base / "p13_mistral_inst_vocab";
      fs::create_directories(d_inst, ec);
      { std::ofstream f(d_inst / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_inst / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"[INST]":1,"[/INST]":2,"b":3},"merges":[]}})"; }

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      check(!vx::ds41::is_ds41_compatible_tokenizer_dir(d_inst) &&
                vx::ds41::resolve_deepseek_v41_paths(d_inst, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::Vxds &&
                rp.tokenizer_path.empty(),
            "codex-r12 P1-3: core.vxds without config.json refuses HF BPE containing [INST]/[/INST] vocab tokens");
    }

    // 18c. R12 P1-4: Exported VoltaXceed tokenizer with `pre: "deepseek3"` auto-binds cleanly!
    {
      const fs::path d_ds3 = r12base / "p14_exported_deepseek3";
      fs::create_directories(d_ds3, ec);
      { std::ofstream f(d_ds3 / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_ds3 / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d_ds3 / "merges.txt", std::ios::binary); f << ""; }
      { std::ofstream f(d_ds3 / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2})"; }

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      check(vx::ds41::is_deepseek_v3_pre_name("deepseek3") &&
                vx::ds41::is_ds41_compatible_tokenizer_dir(d_ds3) &&
                vx::ds41::resolve_deepseek_v41_paths(d_ds3, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::Vxds &&
                rp.tokenizer_path == fs::weakly_canonical(d_ds3, ec),
            "codex-r12 P1-4: exported tokenizer with pre='deepseek3' auto-binds cleanly");
    }

    // 18d. R12 P1-5 & R13 P1-4: DS41 `config.json` + DS41 HF `tokenizer.json` + stale `tokenizer_class: "Qwen2Tokenizer"`
    // & `<|im_start|>` template! Verifies BOTH stale template rejection AND undetermined DS41 BOS/EOS backfill (v.bos == 2, v.eos == 3)!
    {
      const fs::path d_qcls = r12base / "p15_stale_qwen_cls_and_tmpl";
      fs::create_directories(d_qcls, ec);
      { std::ofstream f(d_qcls / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_qcls / "config.json", std::ios::binary); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_qcls / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_qcls / "tokenizer_config.json", std::ios::binary);
        f << R"({"tokenizer_class":"Qwen2Tokenizer","chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"})"; }

      const vx::serve::VocabData v = vx::serve::load_vocab_dir(d_qcls);
      check(vx::ds41::is_ds41_vocab_tokenizer_json(d_qcls) &&
                v.pre == "deepseek-v3" &&
                v.chat_template.empty() &&
                v.bos == 2 &&
                v.eos == 3,
            "codex-r12 P1-5 & r13 P1-4: stale Qwen2Tokenizer rejects Qwen template AND backfills DS41 BOS=2 / EOS=3");
    }

    // 18e. WebUI R12 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("activeDraftDeletedOrigin") != std::string::npos &&
                html.find("evacuateRemoteDeletedChatDrafts") != std::string::npos &&
                html.find("validateEditTargetForChat") != std::string::npos &&
                html.find("memExtra") != std::string::npos,
            "codex-r12 WebUI structural markers present");
    }

    fs::remove_all(r12base, ec);
  }

  // 19. Codex Round 13 regressions:
  //     - P1-2: Incomplete exported `pre: "deepseek3"` dir (missing `merges.txt`) MUST NOT auto-bind `dir` —
  //             VTQ GGUF MUST cleanly fall back to its embedded GGUF vocabulary!
  //     - P1-3: Exported `pre: "deepseek3"` dir with Qwen/Mistral special tokens in `vocab.json` MUST be rejected,
  //             AND clean exported `deepseek3` dir MUST reject stale Qwen `<|im_start|>` `chat_template.jinja`!
  //     - P1-4: Full 256-byte BPE DS41 HF vocab with stale Qwen `tokenizer_config.json` (omitting bos/eos) MUST
  //             backfill `v.bos`/`v.eos` so rendered DS41 fallback prompt starts with the exact BOS token ID!
  {
    const fs::path r13base = fs::temp_directory_path() / "vx_r13_regressions";
    std::error_code ec;
    fs::remove_all(r13base, ec);
    const vx::ds41::ResolveDs41Options core_only{false, false, false};

    // 19a. R13 P1-2: VTQ GGUF + incomplete exported `deepseek3` (missing `merges.txt`) falls back to GGUF vocab!
    {
      const fs::path d_inc = r13base / "p12_incomplete_exported_gguf";
      fs::create_directories(d_inc, ec);
      const fs::path gguf_p = d_inc / "model.gguf";
      {
        std::ofstream f(gguf_p, std::ios::binary | std::ios::trunc);
        auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto put_str = [&](std::string_view s) {
          put_u64(static_cast<uint64_t>(s.size()));
          f.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        put_u32(0x46554747u);
        put_u32(3u);
        put_u64(0u);
        put_u64(1u);
        put_str("general.architecture");
        put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
        put_str("deepseek_v41");
      }
      { std::ofstream f(d_inc / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2})"; }
      { std::ofstream f(d_inc / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      // Intentionally omit `merges.txt`!

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      check(vx::ds41::resolve_deepseek_v41_paths(d_inc, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::VtqGguf &&
                rp.tokenizer_path == rp.core_paths.front(),
            "codex-r13 P1-2: incomplete exported deepseek3 (missing merges.txt) falls back to VTQ GGUF embedded vocab");
    }

    // 19b. R13 P1-3: Exported `deepseek3` vocab.json conflict rejection + stale Qwen chat_template.jinja filter!
    {
      const fs::path d_qwen_v = r13base / "p13_exported_qwen_vocab";
      fs::create_directories(d_qwen_v, ec);
      { std::ofstream f(d_qwen_v / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_qwen_v / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":3})"; }
      { std::ofstream f(d_qwen_v / "vocab.json", std::ios::binary);
        f << R"({"a":0,"<|im_start|>":1,"<|im_end|>":2})"; }
      { std::ofstream f(d_qwen_v / "merges.txt", std::ios::binary); f << ""; }

      vx::ds41::ResolvedDs41Paths rp_q;
      std::string err_q;
      check(!vx::ds41::is_ds41_compatible_tokenizer_dir(d_qwen_v) &&
                vx::ds41::resolve_deepseek_v41_paths(d_qwen_v, &rp_q, &err_q, core_only) &&
                rp_q.tokenizer_path.empty(),
            "codex-r13 P1-3a: exported deepseek3 with Qwen special tokens in vocab.json is rejected");

      const fs::path d_exp_tmpl = r13base / "p13_exported_stale_qwen_tmpl";
      fs::create_directories(d_exp_tmpl, ec);
      { std::ofstream f(d_exp_tmpl / "core.vxds", std::ios::binary); f << "vxds-core"; }
      { std::ofstream f(d_exp_tmpl / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":4})"; }
      { std::ofstream f(d_exp_tmpl / "vocab.json", std::ios::binary);
        f << R"({"a":0,"b":1,"<｜begin▁of▁sentence｜>":2,"<｜end▁of▁sentence｜>":3})"; }
      { std::ofstream f(d_exp_tmpl / "merges.txt", std::ios::binary); f << ""; }
      { std::ofstream f(d_exp_tmpl / "chat_template.jinja", std::ios::binary);
        f << "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"; }

      const vx::serve::VocabData ve = vx::serve::load_vocab_dir(d_exp_tmpl);
      check(ve.pre == "deepseek3" && ve.chat_template.empty() && ve.bos == 2 && ve.eos == 3,
            "codex-r13 P1-3b: exported deepseek3 rejects stale Qwen chat_template.jinja & backfills BOS=2/EOS=3");
    }

    // 19c. R13 P1-4: Full 256-byte BPE DS41 HF vocab with stale Qwen tokenizer_config renders prompt starting with BOS ID!
    {
      const fs::path d_bos = r13base / "p14_full_bpe_bos_render";
      fs::create_directories(d_bos, ec);
      vx::serve::VocabData base_vd = make_test_vocab("");
      nlohmann::json vocab_obj = nlohmann::json::object();
      for (int i = 0; i < 256; ++i) vocab_obj[base_vd.tokens[static_cast<size_t>(i)]] = i;
      const int32_t kBosId = 256;
      const int32_t kEosId = 257;
      nlohmann::json tj = {
          {"version", "1.0"},
          {"model", {{"type", "BPE"}, {"vocab", vocab_obj}, {"merges", nlohmann::json::array()}}},
          {"added_tokens", nlohmann::json::array({
              {{"id", kBosId}, {"content", "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"}, {"special", true}},
              {{"id", kEosId}, {"content", "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"}, {"special", true}},
              {{"id", 258}, {"content", "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"}, {"special", true}},
              {{"id", 259}, {"content", "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"}, {"special", true}},
          })}
      };
      { std::ofstream f(d_bos / "config.json", std::ios::binary); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_bos / "tokenizer.json", std::ios::binary); f << tj.dump(); }
      { std::ofstream f(d_bos / "tokenizer_config.json", std::ios::binary);
        f << R"({"tokenizer_class":"Qwen2Tokenizer","chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"})"; }

      const vx::serve::VocabData loaded = vx::serve::load_vocab_dir(d_bos);
      check(loaded.pre == "deepseek-v3" && loaded.chat_template.empty() &&
                loaded.bos == kBosId && loaded.eos == kEosId,
            "codex-r13 P1-4a: full 256-byte DS41 HF vocab backfills bos=256/eos=257 with stale Qwen tokenizer_config");
      vx::serve::Tokenizer ds_tok(loaded);
      const std::string bos_str = ds_tok.token_bytes(ds_tok.data().bos);
      const std::string eos_str = ds_tok.token_bytes(ds_tok.data().eos);
      vx::serve::ChatTemplate ds_tmpl(
          "{{- bos_token -}}{%- for m in messages -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m['content'] }}{%- endfor -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
          bos_str, eos_str);
      nlohmann::ordered_json msgs = nlohmann::ordered_json::array({nlohmann::ordered_json{{"role", "user"}, {"content", "hi"}}});
      const std::string rendered = ds_tmpl.render(msgs, nullptr, true, nlohmann::ordered_json::object());
      const auto ids = ds_tok.encode(rendered, true);
      check(!ids.empty() && ids[0] == kBosId && ids.size() >= 2 && ids[1] == 258,
            "codex-r13 P1-4b: rendered DS41 fallback prompt begins with exact BOS token ID 256 followed by <｜User｜>");
    }

    // 19d. WebUI R13 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("evacuateAllDeletedChats") != std::string::npos &&
                html.find("parkIndependentDeletedDraft") != std::string::npos &&
                html.find("attachments: sentSlots.slice()") != std::string::npos,
            "codex-r13 WebUI structural markers present");
    }

    fs::remove_all(r13base, ec);
  }

  // 20. Codex Round 14 regressions:
  //     - P1-3: Exported `deepseek3` dir with mismatched `vocab_size` vs `vocab.json`, non-contiguous IDs,
  //             mismatched `token_type.json` length, or truncated `merges.txt` (`!= n_merges`) MUST set
  //             `exported_ok = false` and fall back cleanly to embedded VTQ GGUF vocabulary!
  //     - P1-4: DS41 model with `LlamaTokenizerFast` + `[INST]` in `tokenizer_config.json` AND exported DS41
  //             with `[INST]` in `chat_template.jinja` MUST reject `[INST]` & conflicting-class templates,
  //             while a normal non-DS41 HF BPE model MUST still preserve its `[INST]` template!
  //     - P1-5: Pre-set `config.json` `bos_token_id=256, eos_token_id=257` where DeepSeek BOS/EOS live inside
  //             `model.vocab` (NOT `added_tokens`) MUST still promote `v.bos`/`v.eos` to `kTokControl` so
  //             rendering & encoding the DS41 prompt emits single BOS token ID 256!
  //     - P1-6: Optional `"tokenizer_class": null` (and null optional fields) in normal HF BPE `tokenizer_config.json`
  //             MUST load cleanly without throwing `nlohmann::json::type_error.302`!
  {
    const fs::path r14base = fs::temp_directory_path() / "vx_r14_regressions";
    std::error_code ec;
    fs::remove_all(r14base, ec);
    const vx::ds41::ResolveDs41Options core_only{false, false, false};

    auto write_ds41_gguf = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](std::string_view s) {
        put_u64(static_cast<uint64_t>(s.size()));
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      put_u32(0x46554747u);
      put_u32(3u);
      put_u64(0u);
      put_u64(1u);
      put_str("general.architecture");
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
      put_str("deepseek_v41");
    };

    // 20a. R14 P1-3: Exported tokenizer consistency checks -> fall back cleanly to VTQ GGUF embedded vocab!
    {
      // Case 1: declared vocab_size (4) != vocab.json count (2)
      const fs::path d1 = r14base / "p13_vocab_size_mismatch";
      fs::create_directories(d1, ec);
      write_ds41_gguf(d1 / "model.gguf");
      { std::ofstream f(d1 / "tokenizer.json", std::ios::binary); f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":4,"n_merges":0})"; }
      { std::ofstream f(d1 / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d1 / "token_type.json", std::ios::binary); f << R"([1,1,1,1])"; }
      { std::ofstream f(d1 / "merges.txt", std::ios::binary); f << ""; }
      vx::ds41::ResolvedDs41Paths rp1;
      std::string e1;
      check(vx::ds41::resolve_deepseek_v41_paths(d1, &rp1, &e1, core_only) &&
                rp1.format == vx::ds41::SourceFormat::VtqGguf &&
                rp1.tokenizer_path == rp1.core_paths.front(),
            "codex-r14 P1-3a: exported vocab_size mismatch falls back to VTQ GGUF embedded vocab");

      // Case 2: non-contiguous IDs in vocab.json (0, 2 instead of 0, 1)
      const fs::path d2 = r14base / "p13_noncontiguous_ids";
      fs::create_directories(d2, ec);
      write_ds41_gguf(d2 / "model.gguf");
      { std::ofstream f(d2 / "tokenizer.json", std::ios::binary); f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2,"n_merges":0})"; }
      { std::ofstream f(d2 / "vocab.json", std::ios::binary); f << R"({"a":0,"b":2})"; }
      { std::ofstream f(d2 / "merges.txt", std::ios::binary); f << ""; }
      vx::ds41::ResolvedDs41Paths rp2;
      std::string e2;
      check(vx::ds41::resolve_deepseek_v41_paths(d2, &rp2, &e2, core_only) &&
                rp2.tokenizer_path == rp2.core_paths.front(),
            "codex-r14 P1-3b: non-contiguous exported vocab.json IDs fall back to VTQ GGUF embedded vocab");

      // Case 3: token_type.json length (3) != vocab_size (2)
      const fs::path d3 = r14base / "p13_tokentype_mismatch";
      fs::create_directories(d3, ec);
      write_ds41_gguf(d3 / "model.gguf");
      { std::ofstream f(d3 / "tokenizer.json", std::ios::binary); f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2,"n_merges":0})"; }
      { std::ofstream f(d3 / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d3 / "token_type.json", std::ios::binary); f << R"([1,1,1])"; }
      { std::ofstream f(d3 / "merges.txt", std::ios::binary); f << ""; }
      vx::ds41::ResolvedDs41Paths rp3;
      std::string e3;
      check(vx::ds41::resolve_deepseek_v41_paths(d3, &rp3, &e3, core_only) &&
                rp3.tokenizer_path == rp3.core_paths.front(),
            "codex-r14 P1-3c: mismatched exported token_type.json length falls back to VTQ GGUF embedded vocab");

      // Case 4: truncated merges.txt (1 merge != declared n_merges 3)
      const fs::path d4 = r14base / "p13_merges_truncated";
      fs::create_directories(d4, ec);
      write_ds41_gguf(d4 / "model.gguf");
      { std::ofstream f(d4 / "tokenizer.json", std::ios::binary); f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2,"n_merges":3})"; }
      { std::ofstream f(d4 / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d4 / "merges.txt", std::ios::binary); f << "#version: 0.2\na b\n"; }
      vx::ds41::ResolvedDs41Paths rp4;
      std::string e4;
      check(vx::ds41::resolve_deepseek_v41_paths(d4, &rp4, &e4, core_only) &&
                rp4.tokenizer_path == rp4.core_paths.front(),
            "codex-r14 P1-3d: truncated merges.txt (count != n_merges) falls back to VTQ GGUF embedded vocab");
    }

    // 20b. R14 P1-4: DS41 rejects `[INST]` & conflicting-class templates; normal HF BPE keeps `[INST]`!
    {
      // HF DS41 + LlamaTokenizerFast + [INST] template in tokenizer_config.json -> rejected!
      const fs::path d_ds_inst = r14base / "p14_ds41_llama_inst";
      fs::create_directories(d_ds_inst, ec);
      { std::ofstream f(d_ds_inst / "config.json", std::ios::binary); f << R"({"model_type":"deepseek_v41"})"; }
      { std::ofstream f(d_ds_inst / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      { std::ofstream f(d_ds_inst / "tokenizer_config.json", std::ios::binary);
        f << R"({"tokenizer_class":"LlamaTokenizerFast","chat_template":"{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"})"; }
      const vx::serve::VocabData v_ds = vx::serve::load_vocab_dir(d_ds_inst);
      check(v_ds.pre == "deepseek-v3" && v_ds.chat_template.empty() && v_ds.bos == 2 && v_ds.eos == 3,
            "codex-r14 P1-4a: DS41 rejects LlamaTokenizerFast [INST] chat_template in tokenizer_config.json");

      // Exported DS41 + standalone [INST] chat_template.jinja -> rejected!
      const fs::path d_exp_inst = r14base / "p14_exp_ds41_inst";
      fs::create_directories(d_exp_inst, ec);
      { std::ofstream f(d_exp_inst / "tokenizer.json", std::ios::binary); f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2,"n_merges":0})"; }
      { std::ofstream f(d_exp_inst / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d_exp_inst / "merges.txt", std::ios::binary); f << ""; }
      { std::ofstream f(d_exp_inst / "chat_template.jinja", std::ios::binary); f << "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"; }
      const vx::serve::VocabData v_exp = vx::serve::load_vocab_dir(d_exp_inst);
      check(v_exp.pre == "deepseek3" && v_exp.chat_template.empty(),
            "codex-r14 P1-4b: exported DS41 rejects standalone [INST] chat_template.jinja");

      // Normal non-DS41 HF BPE with [INST] template -> STILL PRESERVED!
      const fs::path d_norm_inst = r14base / "p14_norm_bpe_inst";
      fs::create_directories(d_norm_inst, ec);
      { std::ofstream f(d_norm_inst / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})"; }
      { std::ofstream f(d_norm_inst / "tokenizer_config.json", std::ios::binary);
        f << R"({"tokenizer_class":"LlamaTokenizerFast","chat_template":"{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"})"; }
      const vx::serve::VocabData v_norm = vx::serve::load_vocab_dir(d_norm_inst);
      check(v_norm.chat_template.find("[INST]") != std::string::npos,
            "codex-r14 P1-4c: normal non-DS41 HF BPE preserves [INST] chat_template");
    }

    // 20c. R14 P1-5: Pre-set config.json bos_token_id=256 / eos_token_id=257 when tokens are in model.vocab (NOT added_tokens)
    // MUST still promote v.bos/v.eos to kTokControl so rendering & encoding emits single BOS ID 256!
    {
      const fs::path d_mv = r14base / "p15_bos_in_model_vocab";
      fs::create_directories(d_mv, ec);
      vx::serve::VocabData base_vd = make_test_vocab("");
      nlohmann::json vocab_obj = nlohmann::json::object();
      for (int i = 0; i < 256; ++i) vocab_obj[base_vd.tokens[static_cast<size_t>(i)]] = i;
      const int32_t kBosId = 256;
      const int32_t kEosId = 257;
      // Place BOS & EOS directly in `model.vocab` (NOT `added_tokens`)!
      vocab_obj["<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"] = kBosId;
      vocab_obj["<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"] = kEosId;
      nlohmann::json tj = {
          {"version", "1.0"},
          {"model", {{"type", "BPE"}, {"vocab", vocab_obj}, {"merges", nlohmann::json::array()}}},
          {"added_tokens", nlohmann::json::array({
              {{"id", 258}, {"content", "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"}, {"special", true}},
              {{"id", 259}, {"content", "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"}, {"special", true}},
          })}
      };
      { std::ofstream f(d_mv / "config.json", std::ios::binary);
        f << R"({"model_type":"deepseek_v41","bos_token_id":256,"eos_token_id":257})"; }
      { std::ofstream f(d_mv / "tokenizer.json", std::ios::binary); f << tj.dump(); }
      const vx::serve::VocabData loaded = vx::serve::load_vocab_dir(d_mv);
      check(loaded.bos == kBosId && loaded.eos == kEosId &&
                loaded.types.size() > static_cast<size_t>(kEosId) &&
                loaded.types[static_cast<size_t>(kBosId)] == vx::serve::kTokControl &&
                loaded.types[static_cast<size_t>(kEosId)] == vx::serve::kTokControl,
            "codex-r14 P1-5a: pre-set config.json BOS/EOS in model.vocab promoted to kTokControl");
      vx::serve::Tokenizer ds_tok(loaded);
      vx::serve::ChatTemplate ds_tmpl(
          "{{- bos_token -}}{%- for m in messages -%}<\xEF\xBD\x9C" "User\xEF\xBD\x9C>{{ m['content'] }}{%- endfor -%}<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
          ds_tok.token_bytes(kBosId), ds_tok.token_bytes(kEosId));
      nlohmann::ordered_json msgs = nlohmann::ordered_json::array({nlohmann::ordered_json{{"role", "user"}, {"content", "hi"}}});
      const auto ids = ds_tok.encode(ds_tmpl.render(msgs, nullptr, true, nlohmann::ordered_json::object()), true);
      check(!ids.empty() && ids[0] == kBosId && ids.size() >= 2 && ids[1] == 258,
            "codex-r14 P1-5b: encoded prompt starts with single BOS token ID 256");
    }

    // 20d. R14 P1-6: Optional `"tokenizer_class": null` (and null optional fields) loads cleanly without throwing!
    {
      const fs::path d_null = r14base / "p16_null_tokenizer_class";
      fs::create_directories(d_null, ec);
      { std::ofstream f(d_null / "config.json", std::ios::binary); f << R"({"model_type":null})"; }
      { std::ofstream f(d_null / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","ignore_merges":null,"vocab":{"a":0,"b":1},"merges":[]}})"; }
      { std::ofstream f(d_null / "tokenizer_config.json", std::ios::binary);
        f << R"({"tokenizer_class":null,"add_bos_token":null,"chat_template":null})"; }
      bool threw = false;
      vx::serve::VocabData v_null;
      try {
        v_null = vx::serve::load_vocab_dir(d_null);
      } catch (const std::exception&) {
        threw = true;
      }
      check(!threw && v_null.tokens.size() == 2,
            "codex-r14 P1-6: null tokenizer_class/model_type/add_bos_token/chat_template loads without type_error.302");
    }

    // 20e. WebUI R14 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("applyInvalidatedEditConversion") != std::string::npos &&
                html.find("mismatchKind === \"tail_changed\"") != std::string::npos,
            "codex-r14 WebUI structural markers present");
    }

    fs::remove_all(r14base, ec);
  }

  // 21. Codex Round 15 regressions:
  //     - P1-2: Exported `deepseek3` with `n_merges=1` and truncated merge line `"a"` (not a pair) OR merge token
  //             absent from `vocab.json` MUST set `exported_ok = false` and fall back to embedded VTQ GGUF vocab!
  //     - P1-3: Exported `tokenizer.json` with `"pre": null` OR unrecognized schema next to DS41 VTQ GGUF MUST be
  //             rejected by auto-discovery (falling back to GGUF vocab), AND direct `load_vocab_dir()` MUST reject
  //             `"pre": null` instead of silently defaulting to `"qwen35"`!
  //     - P1-4: DS41+Qwen mixed dir with `{"model_type": null, "architectures": ["Qwen2ForCausalLM"],
  //             "bos_token_id": 0, "eos_token_id": 1}` MUST detect structural family mismatch and preserve DeepSeek
  //             BOS=2 / EOS=3 (NEVER applying Qwen's 0/1)!
  {
    const fs::path r15base = fs::temp_directory_path() / "vx_r15_regressions";
    std::error_code ec;
    fs::remove_all(r15base, ec);
    const vx::ds41::ResolveDs41Options core_only{false, false, false};

    auto write_ds41_gguf = [](const fs::path& p) {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](std::string_view s) {
        put_u64(static_cast<uint64_t>(s.size()));
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      put_u32(0x46554747u);
      put_u32(3u);
      put_u64(0u);
      put_u64(1u);
      put_str("general.architecture");
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
      put_str("deepseek_v41");
    };

    // 21a. R15 P1-2: Truncated merge line `"a"` AND merge referencing missing vocab token fall back to VTQ GGUF!
    {
      const fs::path d_trunc = r15base / "p12_truncated_merge_line";
      fs::create_directories(d_trunc, ec);
      write_ds41_gguf(d_trunc / "model.gguf");
      { std::ofstream f(d_trunc / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":3,"n_merges":1})"; }
      { std::ofstream f(d_trunc / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1,"ab":2})"; }
      { std::ofstream f(d_trunc / "merges.txt", std::ios::binary); f << "a\n"; }  // truncated non-pair!
      vx::ds41::ResolvedDs41Paths rp1;
      std::string e1;
      check(vx::ds41::resolve_deepseek_v41_paths(d_trunc, &rp1, &e1, core_only) &&
                rp1.format == vx::ds41::SourceFormat::VtqGguf &&
                rp1.tokenizer_path == rp1.core_paths.front(),
            "codex-r15 P1-2a: truncated non-pair merge line falls back cleanly to VTQ GGUF embedded vocab");

      const fs::path d_miss = r15base / "p12_merge_missing_token";
      fs::create_directories(d_miss, ec);
      write_ds41_gguf(d_miss / "model.gguf");
      { std::ofstream f(d_miss / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":2,"n_merges":1})"; }
      { std::ofstream f(d_miss / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d_miss / "merges.txt", std::ios::binary); f << "a b\n"; }  // "ab" missing from vocab.json!
      vx::ds41::ResolvedDs41Paths rp2;
      std::string e2;
      check(vx::ds41::resolve_deepseek_v41_paths(d_miss, &rp2, &e2, core_only) &&
                rp2.tokenizer_path == rp2.core_paths.front(),
            "codex-r15 P1-2b: merge referencing missing merged token falls back cleanly to VTQ GGUF embedded vocab");
    }

    // 21b. R15 P1-3: `"pre": null` and unrecognized schema rejected on auto-discovery AND direct load!
    {
      const fs::path d_prenull = r15base / "p13_pre_null_export";
      fs::create_directories(d_prenull, ec);
      write_ds41_gguf(d_prenull / "model.gguf");
      { std::ofstream f(d_prenull / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":null,"vocab_size":2,"n_merges":0})"; }
      { std::ofstream f(d_prenull / "vocab.json", std::ios::binary); f << R"({"a":0,"b":1})"; }
      { std::ofstream f(d_prenull / "merges.txt", std::ios::binary); f << ""; }
      vx::ds41::ResolvedDs41Paths rp_null;
      std::string e_null;
      check(vx::ds41::resolve_deepseek_v41_paths(d_prenull, &rp_null, &e_null, core_only) &&
                rp_null.format == vx::ds41::SourceFormat::VtqGguf &&
                rp_null.tokenizer_path == rp_null.core_paths.front(),
            "codex-r15 P1-3a: exported tokenizer.json with pre=null falls back to VTQ GGUF embedded vocab");
      bool threw_pre_null = false;
      try {
        (void)vx::serve::load_vocab_dir(d_prenull);
      } catch (const std::exception&) {
        threw_pre_null = true;
      }
      check(threw_pre_null,
            "codex-r15 P1-3b: direct load_vocab_dir() rejects exported pre=null instead of coercing to qwen35");

      const fs::path d_unrec = r15base / "p13_unrecognized_schema";
      fs::create_directories(d_unrec, ec);
      write_ds41_gguf(d_unrec / "model.gguf");
      { std::ofstream f(d_unrec / "tokenizer.json", std::ios::binary); f << R"({"unrelated":123})"; }
      vx::ds41::ResolvedDs41Paths rp_unrec;
      std::string e_unrec;
      check(vx::ds41::resolve_deepseek_v41_paths(d_unrec, &rp_unrec, &e_unrec, core_only) &&
                rp_unrec.tokenizer_path == rp_unrec.core_paths.front(),
            "codex-r15 P1-3c: unrecognized tokenizer.json schema falls back to VTQ GGUF embedded vocab");
    }

    // 21c. R15 P1-4: Mixed DS41+Qwen config with `"model_type": null` + `"architectures": ["Qwen2ForCausalLM"]`
    // MUST detect structural family mismatch and keep DeepSeek BOS=2 / EOS=3 (NOT Qwen 0/1)!
    {
      const fs::path d_mix = r15base / "p14_null_mt_qwen_arch";
      fs::create_directories(d_mix, ec);
      { std::ofstream f(d_mix / "config.json", std::ios::binary);
        f << R"({"model_type":null,"architectures":["Qwen2ForCausalLM"],"bos_token_id":0,"eos_token_id":1})"; }
      { std::ofstream f(d_mix / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      const vx::serve::VocabData v_mix = vx::serve::load_vocab_dir(d_mix);
      check(v_mix.pre == "deepseek-v3" && v_mix.bos == 2 && v_mix.eos == 3,
            "codex-r15 P1-4: model_type=null + architectures=[Qwen2ForCausalLM] ignores Qwen BOS/EOS 0/1 and keeps DS41 2/3");
    }

    // 21d. WebUI R15 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("committingStream") != std::string::npos &&
                html.find("editSubmitSeq") != std::string::npos &&
                html.find("reconcileInvalidatedEditDrafts") != std::string::npos,
            "codex-r15 WebUI structural markers present");
    }

    fs::remove_all(r15base, ec);
  }

  // 22. Codex Round 16 regressions:
  //     - P1-1: When CLI falls back from an auto-selected external HF tokenizer with broken `model.merges` to embedded
  //             VTQ GGUF vocab, `GpuHooks::make_ds41_backend` MUST receive CLI's exact validated `preloaded_vocab` so
  //             CLI and GPU backend NEVER use different tokenizers!
  //     - P1-2: Exported DS41 `special_ids` with out-of-range BOS/EOS/PAD (`>= vocab_size`) MUST fail auto-discovery
  //             (falling back to embedded VTQ GGUF vocab) AND fail `load_vocab_dir()` / `Tokenizer` construction!
  //     - P1-3: DS41 exported `tokenizer.json` missing `"pre"` MUST fail when `require_exported_pre=true` (explicit
  //             `--tok-dir` on DS41), never silently defaulting to `"qwen35"`, while valid `"pre":"deepseek3"` loads!
  //     - P2:   Contradictory `config.json` (top-level DS41 + nested `text_config` Qwen) gives precedence to conflict,
  //             preserving verified DeepSeek BOS=2 / EOS=3!
  {
    const fs::path r16base = fs::temp_directory_path() / "vx_r16_regressions";
    std::error_code ec;
    fs::remove_all(r16base, ec);
    const vx::ds41::ResolveDs41Options core_only{false, false, false};

    auto write_ds41_gguf_full = [](const fs::path& p) {
      vx::serve::VocabData base_vd = make_test_vocab("");
      std::vector<std::string> toks(base_vd.tokens.begin(), base_vd.tokens.begin() + 256);
      toks.push_back("<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
      toks.push_back("<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
      std::vector<int32_t> types(256, vx::serve::kTokNormal);
      types.push_back(vx::serve::kTokControl);
      types.push_back(vx::serve::kTokControl);

      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_i32 = [&](int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
      auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
      auto put_str = [&](std::string_view s) {
        put_u64(static_cast<uint64_t>(s.size()));
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      put_u32(0x46554747u);  // "GGUF"
      put_u32(3u);           // version 3
      put_u64(0u);           // n_tensors
      put_u64(8u);           // n_kv
      put_str("general.architecture"); put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING)); put_str("deepseek_v41");
      put_str("tokenizer.ggml.model"); put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING)); put_str("gpt2");
      put_str("tokenizer.ggml.pre");   put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING)); put_str("deepseek-v3");
      put_str("tokenizer.ggml.tokens");
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
      put_u64(static_cast<uint64_t>(toks.size()));
      for (const auto& t : toks) put_str(t);
      put_str("tokenizer.ggml.merges");
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
      put_u64(0u);
      put_str("tokenizer.ggml.token_type");
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::ARRAY));
      put_u32(static_cast<uint32_t>(vx::gguf::ValueType::I32));
      put_u64(static_cast<uint64_t>(types.size()));
      for (int32_t tp : types) put_i32(tp);
      put_str("tokenizer.ggml.bos_token_id"); put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U32)); put_u32(256u);
      put_str("tokenizer.ggml.eos_token_id"); put_u32(static_cast<uint32_t>(vx::gguf::ValueType::U32)); put_u32(257u);
    };

    // 22a. R16 P1-1: VTQ GGUF (258 tokens) + external HF tokenizer.json (260 tokens, broken merges ["a"])
    // CLI falls back to GGUF vocab AND passes exact validated `preloaded_vocab` (size 258, bos=256, eos=257) to GPU hook!
    {
      const fs::path d_p11 = r16base / "p11_preloaded_vocab_sync";
      fs::create_directories(d_p11, ec);
      write_ds41_gguf_full(d_p11 / "model.gguf");
      vx::serve::VocabData base_vd = make_test_vocab("");
      nlohmann::json v256 = nlohmann::json::object();
      for (int i = 0; i < 256; ++i) v256[base_vd.tokens[static_cast<size_t>(i)]] = i;
      v256["extra_tok_258"] = 258;
      v256["extra_tok_259"] = 259;
      nlohmann::json bad_hf = {
          {"version", "1.0"},
          {"model", {{"type", "BPE"}, {"vocab", v256}, {"merges", nlohmann::json::array({"a"})}}},
          {"added_tokens", nlohmann::json::array({
              {{"id", 256}, {"content", "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"}, {"special", true}},
              {{"id", 257}, {"content", "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"}, {"special", true}},
          })}
      };
      { std::ofstream f(d_p11 / "tokenizer.json", std::ios::binary); f << bad_hf.dump(); }
      const fs::path set_file = d_p11 / "set.json";
      { std::ofstream f(set_file, std::ios::binary); f << R"([{"id":"p1","kind":"en","p":"Hello"}])"; }

      struct R16Cap {
        int calls = 0;
        bool got_vocab = false;
        size_t vocab_size = 0;
        int32_t bos = -1;
        int32_t eos = -1;
      };
      static R16Cap* g_r16_cap = nullptr;
      R16Cap cap;
      g_r16_cap = &cap;

      struct R16MockBackend final : vx::serve::Backend {
        vx::serve::BackendInfo bi;
        int pos = 0;
        bool open_flag = false;
        explicit R16MockBackend(std::vector<int32_t> eos) {
          bi.name = "r16-preloaded-vocab-capture";
          bi.n_vocab = 258;
          bi.eos = eos.empty() ? std::vector<int32_t>{257} : std::move(eos);
          bi.max_slots = 1;
          bi.max_context = 4096;
          bi.max_rows = 8;
          bi.prefill_rows = 16;
          bi.mode = "default";
        }
        const vx::serve::BackendInfo& info() const override { return bi; }
        int open() override {
          if (open_flag) return -1;
          open_flag = true;
          pos = 0;
          return 0;
        }
        void close(int) override {
          open_flag = false;
          pos = 0;
        }
        int position(int) const override { return pos; }
        void prefill(std::vector<vx::serve::PrefillItem>& items) override {
          for (auto& it : items) {
            pos += static_cast<int>(it.tokens.size());
            if (it.want_logits) {
              it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
              it.logits[static_cast<size_t>(bi.eos[0])] = 20.f;
            }
          }
        }
        void decode(std::vector<vx::serve::DecodeItem>& items) override {
          for (auto& it : items) {
            pos += 1;
            it.out = {bi.eos[0]};
          }
        }
        vx::serve::BackendStats stats() const override { return {}; }
      };

      vx::serve::GpuHooks hooks;
      hooks.make_ds41_backend = [](const std::string&, const std::vector<int32_t>& eos,
                                   const std::map<std::string, std::string>&,
                                   std::string& notes,
                                   const vx::serve::VocabData* preloaded_vocab) -> std::unique_ptr<vx::serve::Backend> {
        if (g_r16_cap) {
          ++g_r16_cap->calls;
          if (preloaded_vocab != nullptr) {
            g_r16_cap->got_vocab = true;
            g_r16_cap->vocab_size = preloaded_vocab->tokens.size();
            g_r16_cap->bos = preloaded_vocab->bos;
            g_r16_cap->eos = preloaded_vocab->eos;
          }
        }
        notes = "r16-preloaded-vocab-capture";
        return std::make_unique<R16MockBackend>(eos);
      };
      std::vector<std::string> args = {
          "vx", "bench", vx::platform::path_to_utf8(d_p11),
          "--backend", "gpu", "--no-probe", "--lang-guard", "force",
          "--set", vx::platform::path_to_utf8(set_file), "--max-tokens", "2"};
      std::vector<char*> argv;
      argv.reserve(args.size());
      for (auto& s : args) argv.push_back(s.data());
      const int rc = vx::serve::command("bench", static_cast<int>(argv.size()), argv.data(), &hooks);
      g_r16_cap = nullptr;
      check(rc == 0 && cap.calls == 1 && cap.got_vocab &&
                cap.vocab_size == 258 && cap.bos == 256 && cap.eos == 257,
            "codex-r16 P1-1: CLI passes exact GGUF-fallback validated VocabData (258, bos=256, eos=257) to GPU DS41 hook");
    }

    // 22b. R16 P1-2: Out-of-range exported `special_ids` (`bos_token_id=256` on 256-token vocab)
    // falls back cleanly to VTQ GGUF on auto-discovery AND throws on `load_vocab_dir()` / `Tokenizer`!
    {
      const fs::path d_p12 = r16base / "p12_oob_special_ids";
      fs::create_directories(d_p12, ec);
      write_ds41_gguf_full(d_p12 / "model.gguf");
      vx::serve::VocabData base_vd = make_test_vocab("");
      nlohmann::json v256 = nlohmann::json::object();
      for (int i = 0; i < 256; ++i) v256[base_vd.tokens[static_cast<size_t>(i)]] = i;
      { std::ofstream f(d_p12 / "vocab.json", std::ios::binary); f << v256.dump(); }
      { std::ofstream f(d_p12 / "merges.txt", std::ios::binary); f << ""; }
      { std::ofstream f(d_p12 / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":256,"n_merges":0,"special_ids":{"tokenizer.ggml.bos_token_id":256}})"; }

      vx::ds41::ResolvedDs41Paths rp;
      std::string err;
      check(vx::ds41::resolve_deepseek_v41_paths(d_p12, &rp, &err, core_only) &&
                rp.format == vx::ds41::SourceFormat::VtqGguf &&
                rp.tokenizer_path == rp.core_paths.front(),
            "codex-r16 P1-2a: exported special_ids.bos_token_id=256 (outside 256) falls back cleanly to VTQ GGUF");
      bool threw_dir = false;
      try {
        (void)vx::serve::load_vocab_dir(d_p12, true);
      } catch (const std::exception&) {
        threw_dir = true;
      }
      check(threw_dir, "codex-r16 P1-2b: load_vocab_dir() rejects out-of-range exported special_ids");

      // Direct Tokenizer constructor check as defense-in-depth for any VocabData source
      vx::serve::VocabData bad_vd = make_test_vocab("");
      bad_vd.bos = static_cast<int32_t>(bad_vd.tokens.size());
      bool threw_tok = false;
      try {
        vx::serve::Tokenizer t(bad_vd);
        (void)t;
      } catch (const std::exception&) {
        threw_tok = true;
      }
      check(threw_tok, "codex-r16 P1-2c: Tokenizer constructor rejects out-of-range bos_token_id");
    }

    // 22c. R16 P1-3: Exported DS41 `tokenizer.json` missing `"pre"` rejected when `require_exported_pre=true`
    {
      const fs::path d_p13 = r16base / "p13_missing_pre";
      fs::create_directories(d_p13, ec);
      vx::serve::VocabData base_vd = make_test_vocab("");
      nlohmann::json v256 = nlohmann::json::object();
      for (int i = 0; i < 256; ++i) v256[base_vd.tokens[static_cast<size_t>(i)]] = i;
      { std::ofstream f(d_p13 / "vocab.json", std::ios::binary); f << v256.dump(); }
      { std::ofstream f(d_p13 / "merges.txt", std::ios::binary); f << ""; }
      { std::ofstream f(d_p13 / "tokenizer.json", std::ios::binary);
        f << R"({"model":"gpt2","vocab_size":256,"n_merges":0})"; }
      bool threw_missing_pre = false;
      try {
        (void)vx::serve::load_vocab_dir(d_p13, /*require_exported_pre=*/true);
      } catch (const std::exception&) {
        threw_missing_pre = true;
      }
      check(threw_missing_pre,
            "codex-r16 P1-3a: DS41 load_vocab_dir(..., require_exported_pre=true) rejects exported tokenizer.json missing 'pre'");

      // Adding valid `"pre": "deepseek3"` succeeds cleanly
      { std::ofstream f(d_p13 / "tokenizer.json", std::ios::binary | std::ios::trunc);
        f << R"({"model":"gpt2","pre":"deepseek3","vocab_size":256,"n_merges":0})"; }
      const vx::serve::VocabData v_ok = vx::serve::load_vocab_dir(d_p13, /*require_exported_pre=*/true);
      check(v_ok.pre == "deepseek3" && v_ok.tokens.size() == 256,
            "codex-r16 P1-3b: DS41 load_vocab_dir(..., require_exported_pre=true) accepts valid pre='deepseek3'");
    }

    // 22d. R16 P2: Contradictory top-level DS41 + nested `text_config` Qwen gives precedence to conflict!
    {
      const fs::path d_p2 = r16base / "p2_contradictory_text_config";
      fs::create_directories(d_p2, ec);
      { std::ofstream f(d_p2 / "config.json", std::ios::binary);
        f << R"({"model_type":"deepseek_v41","text_config":{"model_type":"qwen2"},"bos_token_id":0,"eos_token_id":1})"; }
      { std::ofstream f(d_p2 / "tokenizer.json", std::ios::binary);
        f << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[{"id":2,"content":"<｜begin▁of▁sentence｜>","special":true},{"id":3,"content":"<｜end▁of▁sentence｜>","special":true}]})"; }
      const vx::serve::VocabData v_p2 = vx::serve::load_vocab_dir(d_p2);
      check(v_p2.pre == "deepseek-v3" && v_p2.bos == 2 && v_p2.eos == 3,
            "codex-r16 P2: contradictory top-level DS41 + nested text_config Qwen treats config as mismatched and keeps DS41 BOS=2/EOS=3");
    }

    // 22e. WebUI R16 structural markers
    {
      const std::string& html = vx::serve::webui_playground_html();
      check(html.find("isStreamOrCommitBusy") != std::string::npos,
            "codex-r16 WebUI structural markers present");
    }

    fs::remove_all(r16base, ec);
  }
}

}  // namespace

int main() {
  test_think_without_prefill_and_budget();
  test_streaming_tool_calls_json_fallback_and_gbnf();
  test_http_endpoints_and_metadata();
  test_dmtp_policy_host();
  test_parse_util_and_env_registry();
  test_grammar_fast_helpers_exact_parity();
  test_wave1_jump_forward_and_anthropic_api();
  test_wave1_async_cpu_overlap();
  test_wave1_model_hotswap();
  test_wave2_hicache_radix_l2_l3();
  test_wave2_lora_http_and_ko_en_penalty();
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
  test_mistral5_cpu_moe_wave2_parity();
  test_mistral5_fused_batch_plan_and_adaptive_relax();
  test_mistral5_ep_aux_nk_planner();
  test_deepseek_v3_tokenizer_and_hf_loader();
  test_ds41_r1_fixes_template_cli_and_replicas();
  test_track_a_serve_dsml_thinking_vision_fixes();
  test_v045_production_serving_complete();
  test_v045_codex_r1_regressions();
  test_pr70_merge_codex_p1_regressions();
  test_v040_usability_suite();
  std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
  return 0;
}
