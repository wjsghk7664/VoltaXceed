#include "core/env_registry.h"
#include "core/parse_util.h"
#include "serve/backend.h"
#include "serve/chat_template.h"
#include "serve/cli.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/dmtp_policy.h"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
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
struct ScriptedBackend final : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu;
  std::vector<int32_t> script;
  std::vector<size_t> pos_by_slot;
  std::vector<size_t> script_idx;
  std::vector<bool> in_use;
  vx::serve::BackendStats st;
  bool throw_fault = false;

  explicit ScriptedBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "scripted-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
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
    for (auto& it : items) {
      ++st.decode_rows;
      pos_by_slot[static_cast<size_t>(it.slot)] += 1;
      size_t& idx = script_idx[static_cast<size_t>(it.slot)];
      const int32_t nxt = idx < script.size() ? script[idx++] : bi.eos[0];
      it.out = {nxt};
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
      check(rr_p == 0.0f && rp_p < 0.0f, "--track-opt s3:+repro=1 disables default relax_r and relax_prose");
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
    check(rr == 0.0f && rp < 0.0f, "multi-segment s5:...|s3:repro=1 disables default relax_r and relax_prose");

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
      check(lrr == 0.0f && lrp < 0.0f, "--mode lossless disables relax_r and relax_prose");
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
      check(orr == 0.0f && orp < 0.0f, "--mode fast --no-relax turns off relax cleanly");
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

}  // namespace

int main() {
  test_think_without_prefill_and_budget();
  test_streaming_tool_calls_json_fallback_and_gbnf();
  test_http_endpoints_and_metadata();
  test_dmtp_policy_host();
  test_parse_util_and_env_registry();
  std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
  return 0;
}
