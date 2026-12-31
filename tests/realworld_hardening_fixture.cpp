// SPDX-License-Identifier: MIT
// Permanent anti-regression fixture for v1.2.1 real-world hardening invariants.
// Compiles and passes cleanly under both -DVX_CUDA=OFF -DVX_WERROR=ON and -DVX_CUDA=ON -DVX_WERROR=ON.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/ggml_types.h"
#include "core/json.h"
#include "kern/registry.h"
#include "kern/type_bitset.h"
#include "offload/cpu_lane.h"
#include "offload/moe_stage.h"
#include "serve/tokenizer.h"

#if defined(CX_ENABLE_DS41)
#ifndef VX_DS41_VISION_GRID_ONLY
#define VX_DS41_VISION_GRID_ONLY 1
#endif
#include "ds41/ds41_engine.h"
#endif

#if defined(CX_ENABLE_DENSE_MODELS)
#include "engine/paged_kv.h"
#include "plan/dense_planner.h"
#include "server/openai_server.h"
#include "tokenizer/tokenizer.h"
#endif

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const char* msg) {
  ++g_checks;
  if (!ok) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_fails;
  }
}

bool is_valid_utf8(std::string_view s) {
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      ++i;
      continue;
    }
    if (c >= 0xC2 && c <= 0xDF) {
      if (i + 1 >= n) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if (b1 < 0x80 || b1 > 0xBF) return false;
      i += 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
      if (i + 2 >= n) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const bool b1_ok = (c == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                       : (c == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                     : (b1 >= 0x80 && b1 <= 0xBF);
      if (!b1_ok || b2 < 0x80 || b2 > 0xBF) return false;
      i += 3;
    } else if (c >= 0xF0 && c <= 0xF4) {
      if (i + 3 >= n) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      const bool b1_ok = (c == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                       : (c == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                     : (b1 >= 0x80 && b1 <= 0xBF);
      if (!b1_ok || b2 < 0x80 || b2 > 0xBF || b3 < 0x80 || b3 > 0xBF) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

std::array<std::string, 256> make_gpt2_byte_tokens() {
  std::array<std::string, 256> toks;
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    const uint32_t cp = printable ? b : (256u + extra++);
    append_utf8_cp(toks[b], cp);
  }
  return toks;
}

// 1) UTF-8 vx::json_escape()
void test_json_escape_utf8() {
  const std::string valid_ascii = "hello \"world\" \\ \n\r\t";
  const std::string esc_ascii = vx::json_escape(valid_ascii);
  check(esc_ascii == "hello \\\"world\\\" \\\\ \\n\\r\\t",
        "json_escape: standard ASCII escapes match RFC 8259");

  const std::string valid_ctrl(1, '\x07');
  check(vx::json_escape(valid_ctrl) == "\\u0007",
        "json_escape: control byte < 0x20 emits \\u00xx");

  // Valid Korean Hangul, CJK, and 4-byte emoji pass through intact
  const std::string valid_ko = "\xEC\x84\x9C\xEC\x9A\xB8 GPU \xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8";  // 서울 GPU 테스트
  const std::string valid_cjk = "\xE6\xBC\xA2\xE5\xAD\x97\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88";     // 漢字テスト
  const std::string valid_emoji = "\xF0\x9F\x9A\x80\xF0\x9F\x94\xA5";                               // 🚀🔥
  check(vx::json_escape(valid_ko) == valid_ko && is_valid_utf8(vx::json_escape(valid_ko)),
        "json_escape: valid Korean UTF-8 passes through intact");
  check(vx::json_escape(valid_cjk) == valid_cjk && is_valid_utf8(vx::json_escape(valid_cjk)),
        "json_escape: valid CJK UTF-8 passes through intact");
  check(vx::json_escape(valid_emoji) == valid_emoji && is_valid_utf8(vx::json_escape(valid_emoji)),
        "json_escape: valid 4-byte emoji UTF-8 passes through intact");

  const std::string kRepl = "\xEF\xBF\xBD";  // U+FFFD

  // Truncated 2-, 3-, and 4-byte sequences
  const std::string trunc2 = "a\xC3";
  const std::string trunc3 = "a\xE2\x82";
  const std::string trunc4 = "a\xF0\x9F\x9A";
  const std::string esc_t2 = vx::json_escape(trunc2);
  const std::string esc_t3 = vx::json_escape(trunc3);
  const std::string esc_t4 = vx::json_escape(trunc4);
  check(is_valid_utf8(esc_t2) && esc_t2 == ("a" + kRepl),
        "json_escape: truncated 2-byte UTF-8 replaced with U+FFFD");
  check(is_valid_utf8(esc_t3) && esc_t3 == ("a" + kRepl + kRepl),
        "json_escape: truncated 3-byte UTF-8 replaced with valid U+FFFD sequence");
  check(is_valid_utf8(esc_t4) && esc_t4 == ("a" + kRepl + kRepl + kRepl),
        "json_escape: truncated 4-byte UTF-8 replaced with valid U+FFFD sequence");

  // Lone continuation bytes 0x80..0xBF
  for (uint32_t b = 0x80; b <= 0xBF; ++b) {
    const std::string lone(1, static_cast<char>(b));
    const std::string esc = vx::json_escape(lone);
    if (!is_valid_utf8(esc) || esc != kRepl) {
      check(false, "json_escape: lone continuation byte 0x80..0xBF must become U+FFFD");
      break;
    }
  }
  check(true, "json_escape: all lone continuation bytes 0x80..0xBF produce valid U+FFFD");

  // Overlong encodings (0xC0 0x80, 0xE0 0x80 0xAF, 0xF0 0x80 0x80 0xAF)
  const std::string overlong2("\xC0\x80", 2);
  const std::string overlong3("\xE0\x80\xAF", 3);
  const std::string overlong4("\xF0\x80\x80\xAF", 4);
  const std::string esc_ol2 = vx::json_escape(overlong2);
  const std::string esc_ol3 = vx::json_escape(overlong3);
  const std::string esc_ol4 = vx::json_escape(overlong4);
  check(is_valid_utf8(esc_ol2) && esc_ol2 == (kRepl + kRepl),
        "json_escape: overlong 0xC0 0x80 replaced with valid U+FFFD");
  check(is_valid_utf8(esc_ol3) && esc_ol3.find(kRepl) != std::string::npos,
        "json_escape: overlong 3-byte sequence replaced with valid U+FFFD");
  check(is_valid_utf8(esc_ol4) && esc_ol4.find(kRepl) != std::string::npos,
        "json_escape: overlong 4-byte sequence replaced with valid U+FFFD");

  // UTF-16 surrogates (0xED 0xA0 0x80 .. 0xED 0xBF 0xBF) & > U+10FFFF
  const std::string surr_hi("\xED\xA0\x80", 3);
  const std::string surr_lo("\xED\xBF\xBF", 3);
  const std::string above_max("\xF4\x90\x80\x80", 4);
  const std::string esc_sh = vx::json_escape(surr_hi);
  const std::string esc_sl = vx::json_escape(surr_lo);
  const std::string esc_am = vx::json_escape(above_max);
  check(is_valid_utf8(esc_sh) && esc_sh == (kRepl + kRepl + kRepl),
        "json_escape: UTF-16 high surrogate 0xED 0xA0 0x80 replaced with U+FFFD");
  check(is_valid_utf8(esc_sl) && esc_sl == (kRepl + kRepl + kRepl),
        "json_escape: UTF-16 low surrogate 0xED 0xBF 0xBF replaced with U+FFFD");
  check(is_valid_utf8(esc_am) && esc_am.find(kRepl) != std::string::npos,
        "json_escape: codepoint > U+10FFFF replaced with valid U+FFFD");

  // Mixed valid Korean + malformed byte + valid emoji
  const std::string mixed = valid_ko + std::string("\xED\xA0\x80", 3) + valid_emoji;
  const std::string esc_mix = vx::json_escape(mixed);
  check(is_valid_utf8(esc_mix) &&
            esc_mix == (valid_ko + kRepl + kRepl + kRepl + valid_emoji),
        "json_escape: mixed valid/invalid UTF-8 preserves valid runs and replaces only bad bytes");
  std::puts("[PASS] 1/8 UTF-8 vx::json_escape() validation & U+FFFD replacement");
}

// 2) Dense TagOutputStreamParser::push_token()
#if defined(CX_ENABLE_DENSE_MODELS)
void test_dense_tag_output_stream_parser() {
  for (int32_t special_type : {static_cast<int32_t>(axd::tok::kTokControl),
                               static_cast<int32_t>(axd::tok::kTokUserDefined)}) {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {
        "<tool_call>",
        "</tool_call>",
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}",
        "Checking.",
    };
    vc.types = {
        special_type,
        special_type,
        static_cast<int32_t>(axd::tok::kTokNormal),
        static_cast<int32_t>(axd::tok::kTokNormal),
    };
    axd::tok::Tokenizer tok(vc);
    const auto ids = axd::server::ThinkSpecialIds::resolve(tok);
    check(ids.tool_call_open == 0 && ids.tool_call_close == 1,
          "TagOutputStreamParser: ThinkSpecialIds resolves special <tool_call> and </tool_call>");

    axd::server::ToolDef weather_tool;
    weather_tool.name = "get_weather";
    weather_tool.description = "Get weather for a city";
    axd::server::TagOutputStreamParser parser(
        /*parse_think_tags=*/true,
        /*initial_in_think=*/false,
        {weather_tool},
        /*tools_enabled=*/true,
        axd::server::ToolChoiceMode::Auto,
        "",
        /*parallel_tool_calls=*/true);
    axd::tok::StreamDecoder dec(tok);

    std::string content;
    std::vector<axd::server::ToolCall> calls;
    axd::server::MuseParsedChunk ch;
    for (int32_t tid : {3, 0, 2, 1}) {
      parser.push_token(tid, ids, dec, ch);
      content += ch.content_delta;
      for (auto& tc : ch.tool_calls) calls.push_back(std::move(tc));
    }
    const std::string rem = dec.flush();
    if (!rem.empty()) {
      parser.push_text(rem, ch);
      content += ch.content_delta;
      for (auto& tc : ch.tool_calls) calls.push_back(std::move(tc));
    }
    parser.finish(ch);
    content += ch.content_delta;
    for (auto& tc : ch.tool_calls) calls.push_back(std::move(tc));

    check(calls.size() == 1 && calls[0].name == "get_weather" &&
              calls[0].arguments.find("Seoul") != std::string::npos,
          "TagOutputStreamParser::push_token parses special-token <tool_call> into tool_calls");
    check(content == "Checking." &&
              content.find("get_weather") == std::string::npos &&
              content.find("Seoul") == std::string::npos &&
              content.find("<tool_call>") == std::string::npos,
          "TagOutputStreamParser::push_token does NOT leak raw tool JSON into content");
  }
  std::puts("[PASS] 2/8 Dense TagOutputStreamParser::push_token() special-token tool isolation");
}
#endif

// 3) Unified serve::Tokenizer pre-tokenizers, duplicate empties, missing merges, and HF gap IDs
void test_unified_serve_tokenizer() {
  const auto byte_toks = make_gpt2_byte_tokens();
  const std::string sample = "hello world 12345 \xEC\x84\x9C\xEC\x9A\xB8!";  // hello world 12345 서울!

  for (const char* pre_name : {"llama-bpe", "qwen3", "deepseek-v3", "gpt-2"}) {
    vx::serve::VocabData v;
    v.model = "gpt2";
    v.pre = pre_name;
    v.tokens.assign(byte_toks.begin(), byte_toks.end());
    v.types.assign(v.tokens.size(), vx::serve::kTokNormal);

    // Add valid merged pieces
    v.tokens.push_back("he");
    v.types.push_back(vx::serve::kTokNormal);
    v.tokens.push_back("ll");
    v.types.push_back(vx::serve::kTokNormal);
    v.tokens.push_back("llo");
    v.types.push_back(vx::serve::kTokNormal);
    v.tokens.push_back("hello");
    v.types.push_back(vx::serve::kTokNormal);

    // Add duplicate empty "" tokens (must NOT throw duplicate token error)
    v.tokens.push_back("");
    v.types.push_back(vx::serve::kTokUnused);
    v.tokens.push_back("");
    v.types.push_back(vx::serve::kTokNormal);

    // Mix valid merges with missing/dangling merge tokens (must NOT throw)
    v.merges = {
        "h e",
        "missing_left missing_right",
        "l l",
        "h missing_right",
        "ll o",
        "a b",  // merged token "ab" absent from vocab
        "he llo",
        "malformed_single_token",
    };

    bool ok_load = false;
    std::string decoded;
    try {
      vx::serve::Tokenizer tok(std::move(v));
      const auto ids = tok.encode(sample, /*parse_special=*/false);
      decoded = tok.decode(ids);
      ok_load = !ids.empty() && (decoded == sample);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "serve::Tokenizer failed for pre='%s': %s\n", pre_name, e.what());
    }
    check(ok_load, "serve::Tokenizer loads gpt2 with pre/duplicate-empty/missing-merges and roundtrips");
  }

  // Golden pre-tokenizer token-ID verification across qwen3 / llama-bpe / deepseek-v3 / gpt-2:
  {
    auto make_num_vocab = [&](const char* pre_name) {
      vx::serve::VocabData v;
      v.model = "gpt2";
      v.pre = pre_name;
      v.tokens.assign(byte_toks.begin(), byte_toks.end());
      v.types.assign(v.tokens.size(), vx::serve::kTokNormal);
      // 256: "12", 257: "123", 258: "1234", 259: "Ġ12" (" 12")
      v.tokens.push_back("12");
      v.types.push_back(vx::serve::kTokNormal);
      v.tokens.push_back("123");
      v.types.push_back(vx::serve::kTokNormal);
      v.tokens.push_back("1234");
      v.types.push_back(vx::serve::kTokNormal);
      v.tokens.push_back(byte_toks[32] + "12");
      v.types.push_back(vx::serve::kTokNormal);
      v.merges = {
          "1 2",
          "12 3",
          "123 4",
          byte_toks[32] + " 12",
      };
      return vx::serve::Tokenizer(std::move(v));
    };

    const auto tok_qwen3 = make_num_vocab("qwen3");
    const auto tok_llama = make_num_vocab("llama-bpe");
    const auto tok_ds3 = make_num_vocab("deepseek-v3");
    const auto tok_gpt2 = make_num_vocab("gpt-2");

    // Single-digit split in Qwen35/Qwen3 -> "12" MUST stay [49, 50]
    check((tok_qwen3.encode("12", false) == std::vector<int32_t>{49, 50}),
          "serve::Tokenizer qwen3 keeps single-digit split for '12' -> [49, 50]");
    // 1..3 digit chunks in Llama-3 and DeepSeek-V3 -> "12" == [256], "1234" == [257, 52]
    check((tok_llama.encode("12", false) == std::vector<int32_t>{256}),
          "serve::Tokenizer llama-bpe merges '12' -> [256]");
    check((tok_llama.encode("1234", false) == std::vector<int32_t>{257, 52}),
          "serve::Tokenizer llama-bpe caps digit chunk at 3 ('1234' -> [257, 52])");
    check((tok_ds3.encode("12", false) == std::vector<int32_t>{256}),
          "serve::Tokenizer deepseek-v3 merges '12' -> [256]");
    check((tok_ds3.encode("1234", false) == std::vector<int32_t>{257, 52}),
          "serve::Tokenizer deepseek-v3 caps digit chunk at 3 ('1234' -> [257, 52])");
    // Unbounded digit run + optional leading space in OpenAI GPT-2 -> "12" == [256], "1234" == [258], " 12" == [259]
    check((tok_gpt2.encode("12", false) == std::vector<int32_t>{256}),
          "serve::Tokenizer gpt-2 merges '12' -> [256]");
    check((tok_gpt2.encode("1234", false) == std::vector<int32_t>{258}),
          "serve::Tokenizer gpt-2 keeps unbounded digit run ('1234' -> [258])");
    check((tok_gpt2.encode(" 12", false) == std::vector<int32_t>{259}),
          "serve::Tokenizer gpt-2 attaches optional leading space to digits (' 12' -> [259])");

    // Unimplemented pre-tokenizers must fail closed instead of silently mis-tokenizing
    for (const char* unimpl : {"deepseek-llm", "superbpe", "exaone"}) {
      bool threw = false;
      try {
        (void)make_num_vocab(unimpl);
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, "serve::Tokenizer fails closed on unimplemented pre-tokenizer");
    }
  }

  // Tiny temp HF tokenizer.json with gap IDs (vocab IDs 0..2, added_tokens ID 5)
  namespace fs = std::filesystem;
  struct TempFileGuard {
    fs::path p;
    ~TempFileGuard() {
      std::error_code ec;
      if (!p.empty()) fs::remove(p, ec);
    }
  };
  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const fs::path base_tmp = fs::temp_directory_path();
  TempFileGuard g1{base_tmp / ("vx_rw_gap_spm_" + std::to_string(stamp) + ".json")};
  TempFileGuard g2{base_tmp / ("vx_rw_gap_bpe_" + std::to_string(stamp) + ".json")};

  {
    std::ofstream ofs(g1.p, std::ios::binary);
    ofs << R"JSON({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "c": 2},
    "merges": []
  },
  "added_tokens": [
    {"id": 5, "content": "<eos>", "special": true}
  ]
})JSON";
    ofs.close();

    bool ok_gap = false;
    try {
      vx::serve::VocabData v = vx::serve::load_vocab_hf_tokenizer_json(g1.p);
      const bool ids_ok = (v.tokens.size() == 6) &&
                          (v.types[3] == vx::serve::kTokUnused) &&
                          (v.types[4] == vx::serve::kTokUnused) &&
                          !v.tokens[3].empty() && !v.tokens[4].empty() &&
                          (v.tokens[3] != v.tokens[4]) &&
                          (v.tokens[5] == "<eos>");
      vx::serve::Tokenizer tok(std::move(v));
      ok_gap = ids_ok && (tok.n_vocab() == 6) && (tok.find("<eos>") == 5);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "HF tokenizer.json gap IDs failed: %s\n", e.what());
    }
    check(ok_gap, "load_vocab_hf_tokenizer_json fills gap IDs (0..2, added 5) without duplicate token '' error");
  }

  // Also test ByteLevel GPT-2 HF tokenizer.json with gap IDs (vocab 0..255, added_tokens ID 258)
  {
    std::ofstream ofs(g2.p, std::ios::binary);
    ofs << "{\"version\":\"1.0\",\"decoder\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (uint32_t i = 0; i < 256; ++i) {
      if (i > 0) ofs << ",";
      ofs << "\"" << vx::json_escape(byte_toks[i]) << "\":" << i;
    }
    ofs << "},\"merges\":[]},\"added_tokens\":[{\"id\":258,\"content\":\"<|endoftext|>\",\"special\":true}]}";
    ofs.close();

    bool ok_bpe_gap = false;
    try {
      vx::serve::VocabData v = vx::serve::load_vocab_hf_tokenizer_json(g2.p);
      const bool meta_ok = (v.model == "gpt2") && (v.tokens.size() == 259) &&
                           (v.types[256] == vx::serve::kTokUnused) &&
                           (v.types[257] == vx::serve::kTokUnused);
      vx::serve::Tokenizer tok(std::move(v));
      const auto ids = tok.encode("abc", false);
      ok_bpe_gap = meta_ok && (tok.n_vocab() == 259) && (tok.decode(ids) == "abc");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "ByteLevel HF tokenizer.json gap IDs failed: %s\n", e.what());
    }
    check(ok_bpe_gap, "load_vocab_hf_tokenizer_json ByteLevel with gap IDs loads & roundtrips cleanly");
  }

  std::puts("[PASS] 3/8 Unified serve::Tokenizer pre-tokenizers, duplicate empties, missing merges & HF gap IDs");
}

// 4) Global --mode default Lossy::DefaultOn Allowlist Gate
void test_default_mode_lossy_allowlist_gate() {
  using namespace vx::kern;

  // StageConfig::shadow_tail must default to false (opt-in only, prevents T=0 wall-clock nondeterminism)
  vx::offload::StageConfig sc{};
  check(sc.shadow_tail == false, "offload::StageConfig{}.shadow_tail must default to false");

  // Explicit audited allowlist of (op, impl) pairs permitted to carry Lossy::DefaultOn.
  // Any new Lossy::DefaultOn entry MUST fail this gate until explicitly audited and added here.
  const std::set<std::pair<std::string, std::string>> kAllowedDefaultOn = {
      {"hc_q8", "s1"},
      {"hc3_expert", "hc3"},
      {"kv", "s1"},
      {"spec_relax", "s2"},
      {"hc_combine_u", "h6u"},
      {"pf_gdn_gch", "s4"},
      {"pf_gemm_hi", "s4_sm75"},
      {"pf_gemm_hi", "s4_sm80"},
      {"pf_gemm_hi", "s4_sm90a"},
      {"pf_gemm_hi", "hopper_fp8_wgmma_sm90a"},
      {"pf_gemm_hi", "hopper_nvfp4_w4a8_wgmma_sm90a"},
      {"pf_gemm_hi", "hopper_mxfp4_w4a8_wgmma_sm90a"},
      {"pf_gemm_hi", "hopper_fa3_mla_wgmma_sm90a"},
      {"pf_gemm_hi", "hopper_fa3_mla_fp8kv_wgmma_sm90a"},
      {"pf_gemm_hi", "bw_mxf4nvf4_sm120"},
      {"pf_gemm_hi", "bw_mxfp8_vtq_sm120"},
      {"pf_gemm_hi", "bw_tcgen05_fp16_sm100"},
      {"pf_gemm_hi", "bw_tcgen05_fp4_sm100"},
      {"flash_prefill", "bw_tcgen05_attn_sm100"},
      {"splitk_epilogue", "bw_tma_reduce_splitk"},
  };

  const Registry& reg = validation_registry();
  bool seen_tail_skip = false;
  bool seen_tail_depth_r6 = false;
  bool seen_q2_live_r7 = false;
  bool seen_moe_cpu_act_q8 = false;
  bool all_default_on_allowed = true;

  for (const Entry& e : reg.entries()) {
    if (e.op == "s3_tail_skip") {
      seen_tail_skip = true;
      check(e.lossy != Lossy::DefaultOn, "s3_tail_skip must NOT be Lossy::DefaultOn");
    } else if (e.op == "s3_tail_depth_r6") {
      seen_tail_depth_r6 = true;
      check(e.lossy != Lossy::DefaultOn, "s3_tail_depth_r6 must NOT be Lossy::DefaultOn");
    } else if (e.op == "s3_q2_live_r7") {
      seen_q2_live_r7 = true;
      check(e.lossy != Lossy::DefaultOn, "s3_q2_live_r7 must NOT be Lossy::DefaultOn");
    } else if (e.op == "moe_cpu_act") {
      if (e.impl == "cpu-act-q8") seen_moe_cpu_act_q8 = true;
      check(e.lossy != Lossy::DefaultOn, "moe_cpu_act must NOT be Lossy::DefaultOn");
    }

    if (e.lossy == Lossy::DefaultOn) {
      const bool in_allowlist = (kAllowedDefaultOn.count({e.op, e.impl}) > 0);
      if (!in_allowlist) {
        std::fprintf(stderr, "[FAIL] Unaudited Lossy::DefaultOn entry: op='%s' impl='%s' feature='%s'\n",
                     e.op.c_str(), e.impl.c_str(), e.feature.c_str());
        all_default_on_allowed = false;
      }
      if (e.op == "kv" && e.impl == "s1") {
        const bool safe_kv = (e.format == kv_format(0u, 0u)) || (e.format == kv_format(1u, 1u));
        if (!safe_kv) {
          std::fprintf(stderr, "[FAIL] Unexpected Lossy::DefaultOn kv format: 0x%x\n", e.format);
          all_default_on_allowed = false;
        }
      }
    }
  }

  check(seen_tail_skip && seen_tail_depth_r6 && seen_q2_live_r7 && seen_moe_cpu_act_q8,
        "validation_registry contains all 4 audited S3 OptIn entries");
  check(all_default_on_allowed,
        "every Lossy::DefaultOn entry in validation_registry belongs to the audited allowlist");

  // Plain Mode::Default on V100 must keep all 4 demoted S3 levers off
  CardKey v100{};
  v100.cc_major = 7;
  v100.cc_minor = 0;
  v100.vram = 32ull << 30;
  Selection sel_def;
  apply_mode_preset(sel_def, parse_mode_preset("default"));
  check(reg.find("s3_tail_skip", kAnyFormat, 1, v100, sel_def) == nullptr &&
            reg.find("s3_tail_depth_r6", kAnyFormat, 1, v100, sel_def) == nullptr &&
            reg.find("s3_q2_live_r7", kAnyFormat, 1, v100, sel_def) == nullptr,
        "plain --mode default disables s3_tail_skip, s3_tail_depth_r6, and s3_q2_live_r7");
  const Entry* act_def = reg.find("moe_cpu_act", kAnyFormat, 1, v100, sel_def);
  check(act_def != nullptr && act_def->impl == "fp32",
        "plain --mode default selects fp32 (not cpu-act-q8) for moe_cpu_act");

  std::puts("[PASS] 4/8 Global --mode default Lossy::DefaultOn allowlist gate");
}

// 5) vx::kern::GgmlTypeBitset (0..127 zero-UB invariant)
void test_ggml_type_bitset_zero_ub() {
  using vx::kern::GgmlTypeBitset;

  GgmlTypeBitset empty = GgmlTypeBitset::none();
  check(!empty.any(), "GgmlTypeBitset::none().any() == false");

  // Out-of-range IDs (-5..-1 and 128..135) must be safe no-ops
  for (int id = -5; id <= 135; ++id) {
    if (id < 0 || id >= 128) {
      empty.set(id);
      check(!empty.test(id) && !empty.any(), "GgmlTypeBitset ignores out-of-range IDs without UB");
      empty.clear(id);
    }
  }

  // Every valid ID 0..127 sets strictly its own bit and no alias in -5..135
  bool iso_ok = true;
  for (int id = 0; id < 128; ++id) {
    GgmlTypeBitset b = GgmlTypeBitset::none();
    b.set(id);
    if (!b.any()) iso_ok = false;
    for (int j = -5; j <= 135; ++j) {
      if (b.test(j) != (j == id)) {
        iso_ok = false;
        break;
      }
    }
    b.clear(id);
    if (b.any()) iso_ok = false;
    if (!iso_ok) break;
  }
  check(iso_ok, "GgmlTypeBitset 0..127 single-bit isolation & clear across -5..135");

  // IQ2..IQ4 (16..23) must NOT alias VXQ (80..87 = 16+64..23+64)
  GgmlTypeBitset iq = GgmlTypeBitset::none();
  for (int id = 16; id <= 23; ++id) iq.set(id);
  GgmlTypeBitset vxq = GgmlTypeBitset::none();
  for (int id = 80; id <= 87; ++id) vxq.set(id);
  check(!(iq & vxq).any(), "GgmlTypeBitset: IQ2..IQ4 (16..23) and VXQ (80..87) are disjoint");
  for (int id = 80; id <= 87; ++id) {
    check(!iq.test(id), "GgmlTypeBitset: IQ bitset does not match VXQ IDs 80..87");
  }

  // 0..5 must NOT alias VTQ (64..69)
  const GgmlTypeBitset low6 = GgmlTypeBitset::from_lo(0x3Full);
  GgmlTypeBitset vtq = GgmlTypeBitset::none();
  for (int id = 64; id <= 69; ++id) vtq.set(id);
  check(!(low6 & vtq).any(), "GgmlTypeBitset: from_lo(0..5) and VTQ (64..69) are disjoint");
  for (int id = 0; id <= 5; ++id) check(low6.test(id), "GgmlTypeBitset::from_lo sets 0..5");
  for (int id = 64; id <= 69; ++id) check(!low6.test(id), "GgmlTypeBitset::from_lo does not set VTQ 64..69");

  // Bitwise |, &, ~, clear, any
  const GgmlTypeBitset combined = iq | vtq;
  check(combined.test(21) && combined.test(66) && !combined.test(85),
        "GgmlTypeBitset operator| preserves both lo and hi halves");
  check((combined & vtq) == vtq && (combined & iq) == iq,
        "GgmlTypeBitset operator& masks lo and hi independently");
  GgmlTypeBitset cleared = combined;
  cleared.clear(66);
  check(!cleared.test(66) && cleared.test(65) && cleared.test(21),
        "GgmlTypeBitset::clear removes only the targeted bit");

  std::puts("[PASS] 5/8 vx::kern::GgmlTypeBitset 0..127 zero-UB & anti-aliasing invariants");
}

// 6) Ds41GpuKvSlab shared-ownership invariant
#if defined(CX_ENABLE_DS41)
void test_ds41_gpu_kv_slab_shared_ownership() {
  using vx::ds41::Ds41GpuKvSlab;
  using vx::ds41::Ds41KvSnapshot;
  using vx::ds41::DsparkKvSnapshot;

  Ds41KvSnapshot snap1;
  snap1.committed_pos = 128;
  snap1.stages.resize(1);
  snap1.has_dspark = true;
  {
    auto stage_slab = std::make_shared<Ds41GpuKvSlab>();
    stage_slab->dev = -1;
    stage_slab->ptr = nullptr;
    stage_slab->cap_bytes = 8192;
    stage_slab->used_bytes = 4096;
    snap1.stages[0].gpu_slabs.push_back(std::move(stage_slab));

    auto dp_slab = std::make_shared<Ds41GpuKvSlab>();
    dp_slab->dev = -1;
    dp_slab->ptr = nullptr;
    dp_slab->cap_bytes = 8192;
    dp_slab->used_bytes = 4096;
    snap1.dspark.gpu_slabs.push_back(std::move(dp_slab));
  }

  check(snap1.stages[0].gpu_slabs[0].use_count() == 1 &&
            snap1.dspark.gpu_slabs[0].use_count() == 1,
        "Ds41GpuKvSlab starts with unique ownership (use_count == 1)");

  // Shallow copy shares ownership (use_count == 2)
  Ds41KvSnapshot snap2 = snap1;
  check(snap1.stages[0].gpu_slabs[0].use_count() == 2 &&
            snap1.dspark.gpu_slabs[0].use_count() == 2,
        "Ds41KvSnapshot shallow copy increments slab use_count to 2");

  // Clearing snap1 while shared MUST detach (reset) snap1's handle without zeroing snap2's slab!
  snap1.clear_preserving_gpu_slabs();
  check(snap1.stages[0].gpu_slabs[0] == nullptr &&
            snap1.dspark.gpu_slabs[0] == nullptr,
        "clear_preserving_gpu_slabs detaches shared slabs (use_count > 1)");
  check(snap2.stages[0].gpu_slabs[0] != nullptr &&
            snap2.stages[0].gpu_slabs[0]->used_bytes == 4096 &&
            snap2.stages[0].gpu_slabs[0].use_count() == 1,
        "surviving Ds41KvSnapshot copy retains intact stage slab (used_bytes == 4096)");
  check(snap2.dspark.gpu_slabs[0] != nullptr &&
            snap2.dspark.gpu_slabs[0]->used_bytes == 4096 &&
            snap2.dspark.gpu_slabs[0].use_count() == 1,
        "surviving DsparkKvSnapshot copy retains intact dspark slab (used_bytes == 4096)");

  // Now snap2 has exclusive ownership (use_count == 1): clear_preserving_gpu_slabs resets used_bytes=0 and keeps slab!
  const Ds41GpuKvSlab* raw_stage = snap2.stages[0].gpu_slabs[0].get();
  const Ds41GpuKvSlab* raw_dp = snap2.dspark.gpu_slabs[0].get();
  snap2.clear_preserving_gpu_slabs();
  check(snap2.stages[0].gpu_slabs[0].get() == raw_stage &&
            snap2.stages[0].gpu_slabs[0]->used_bytes == 0,
        "clear_preserving_gpu_slabs with use_count == 1 zeroes used_bytes while preserving stage slab");
  check(snap2.dspark.gpu_slabs[0].get() == raw_dp &&
            snap2.dspark.gpu_slabs[0]->used_bytes == 0,
        "clear_preserving_gpu_slabs with use_count == 1 zeroes used_bytes while preserving dspark slab");

  // Direct standalone DsparkKvSnapshot check
  DsparkKvSnapshot dp1;
  dp1.gpu_slabs.push_back(std::make_shared<Ds41GpuKvSlab>());
  dp1.gpu_slabs[0]->used_bytes = 4096;
  DsparkKvSnapshot dp2 = dp1;
  check(dp1.gpu_slabs[0].use_count() == 2, "standalone DsparkKvSnapshot copy has use_count == 2");
  dp1.clear_preserving_gpu_slabs();
  check(dp1.gpu_slabs[0] == nullptr && dp2.gpu_slabs[0] != nullptr && dp2.gpu_slabs[0]->used_bytes == 4096,
        "standalone DsparkKvSnapshot detaches on shared clear without corrupting survivor");

  std::puts("[PASS] 6/8 Ds41GpuKvSlab shared-ownership detach vs exclusive-preserve invariants");
}
#endif

// 7) PagedKvManager SWA + truncate_slot + COW + conservative stats invariant
#if defined(CX_ENABLE_DENSE_MODELS)
void test_paged_kv_manager_invariants() {
  using axd::engine::PagedKvManager;
  using axd::engine::PagedKvStats;
  using axd::engine::combine_conservative_paged_kv_stats;

  // (a) + (b) trim_swa_prefix keeps in-window blocks intact, and prepare_slot_for_prompt with swa_window
  //           preserves suffix prefix reuse even when older trimmed prefix blocks have been evicted!
  {
    PagedKvManager mgr;
    mgr.init(/*num_blocks=*/6, /*max_slots=*/4, /*max_blocks_per_slot=*/8);

    std::vector<int32_t> p64(64);
    for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = 100 + i;

    int shared = 0;
    check(mgr.prepare_slot_for_prompt(0, p64, shared, /*allow_prefix_share=*/true, -1, /*swa_window=*/32) &&
              shared == 0,
          "PagedKvManager SWA: initial 64-tok prompt allocates 4 blocks");
    mgr.commit_tokens(0, p64, /*cacheable=*/true);

    // Trim prefix older than max_swa_win=32 (keep_from_pos = 64 - 32 = 32 -> trims blocks 0 & 1)
    mgr.trim_swa_prefix(0, /*keep_from_pos=*/32);
    const auto& bt0 = mgr.slot_block_table(0);
    check(mgr.swa_active_start_pos(0) == 32 &&
              bt0.size() == 4 && bt0[0] == -1 && bt0[1] == -1 && bt0[2] >= 0 && bt0[3] >= 0 &&
              mgr.physical_row(0, 0) == -1 && mgr.physical_row(0, 32) >= 0 && mgr.physical_row(0, 63) >= 0,
          "PagedKvManager::trim_swa_prefix trims pre-window blocks and keeps in-window blocks intact");

    // Force LRU eviction of the 2 unreferenced trimmed prefix blocks (0 & 1) using slot 1 while slot 0 pins blocks 2 & 3!
    // Pool has 6 blocks total: 2 pinned by slot 0, 2 free, 2 cached unreferenced (blocks 0 & 1).
    // Allocating 4 blocks on slot 1 consumes the 2 free blocks AND evicts BOTH old prefix blocks 0 & 1.
    std::vector<int32_t> noise64(64);
    for (int i = 0; i < 64; ++i) noise64[static_cast<size_t>(i)] = 900 + i;
    int sh_noise = 0;
    check(mgr.prepare_slot_for_prompt(1, noise64, sh_noise, false),
          "PagedKvManager SWA: noise allocation evicts trimmed pre-window blocks while in-window blocks stay pinned");
    mgr.release_slot(1);  // unsealed noise blocks return directly to free_list
    mgr.release_slot(0);  // in-window blocks 2 & 3 remain sealed in Radix cache!

    // Now slot 2 arrives with prompt sharing all 64 tokens + 1 new token, with swa_window=32:
    std::vector<int32_t> p65 = p64;
    p65.push_back(777);
    int sh2 = 0;
    check(mgr.prepare_slot_for_prompt(2, p65, sh2, /*allow_prefix_share=*/true, -1, /*swa_window=*/32) &&
              sh2 == 64 && mgr.swa_active_start_pos(2) == 32,
          "PagedKvManager::prepare_slot_for_prompt(swa_window) preserves suffix prefix reuse after prefix eviction");
    const auto& bt2 = mgr.slot_block_table(2);
    check(bt2.size() == 5 && bt2[0] == -1 && bt2[1] == -1 && bt2[2] >= 0 && bt2[3] >= 0 && bt2[4] >= 0,
          "PagedKvManager SWA suffix reuse marks trimmed blocks -1 and attaches cached in-window blocks");
  }

  // (c) truncate_slot unrefs tail blocks and trims st.tokens / st.block_hashes
  {
    PagedKvManager mgr;
    mgr.init(/*num_blocks=*/16, /*max_slots=*/4, /*max_blocks_per_slot=*/8);
    std::vector<int32_t> p48(48);
    for (int i = 0; i < 48; ++i) p48[static_cast<size_t>(i)] = 200 + i;
    int sh = 0;
    check(mgr.prepare_slot_for_prompt(0, p48, sh, true), "PagedKvManager truncate: prepare 48 tokens");
    mgr.commit_tokens(0, p48, true);
    const int32_t tail_bid = mgr.slot_block_table(0)[2];
    check(mgr.slot_block_table(0).size() == 3 && mgr.page_refcount(tail_bid) == 1,
          "PagedKvManager truncate: 3 blocks allocated before truncate");

    mgr.truncate_slot(0, 20);
    check(mgr.slot_block_table(0).size() == 2 && mgr.page_refcount(tail_bid) == 0,
          "PagedKvManager::truncate_slot unrefs tail block and shrinks block table");

    // Writing 12 new tokens into [20..31] after COW-unsealing block 1 should cleanly seal a brand-new block 1!
    std::vector<std::pair<int32_t, int32_t>> cow;
    check(mgr.prepare_write_range(0, 20, 12, cow) && cow.size() == 1,
          "PagedKvManager truncate + prepare_write_range COWs sealed partial block 1");
    std::vector<int32_t> repl12(12);
    for (int i = 0; i < 12; ++i) repl12[static_cast<size_t>(i)] = 500 + i;
    mgr.commit_tokens(0, repl12, true);
    // A new slot requesting the truncated-and-diverged 32-token prefix + 1 token must hit all 32 tokens!
    std::vector<int32_t> check33(p48.begin(), p48.begin() + 20);
    check33.insert(check33.end(), repl12.begin(), repl12.end());
    check33.push_back(999);
    int sh_div = 0;
    check(mgr.prepare_slot_for_prompt(1, check33, sh_div, true) && sh_div == 32,
          "PagedKvManager::truncate_slot trims st.tokens/st.block_hashes so subsequent commit seals exact new prefix");

    mgr.truncate_slot(0, 0);
    check(mgr.slot_block_table(0).empty(), "PagedKvManager::truncate_slot(0) releases all blocks");
  }

  // (d) prepare_write_range emits COW (dst_bid, src_bid) without overwriting shared/sealed blocks
  {
    PagedKvManager mgr;
    mgr.init(/*num_blocks=*/16, /*max_slots=*/4, /*max_blocks_per_slot=*/8);
    std::vector<int32_t> p32(32);
    for (int i = 0; i < 32; ++i) p32[static_cast<size_t>(i)] = 300 + i;
    int sh0 = 0;
    check(mgr.prepare_slot_for_prompt(0, p32, sh0, true), "PagedKvManager COW: slot 0 prepare");
    mgr.commit_tokens(0, p32, true);

    std::vector<int32_t> p33 = p32;
    p33.push_back(42);
    int sh1 = 0;
    check(mgr.prepare_slot_for_prompt(1, p33, sh1, true) && sh1 == 32,
          "PagedKvManager COW: slot 1 zero-copy shares blocks 0 & 1 with slot 0");
    const int32_t shared_b1 = mgr.slot_block_table(0)[1];
    check(mgr.slot_block_table(1)[1] == shared_b1 && mgr.page_refcount(shared_b1) == 2,
          "PagedKvManager COW: shared block 1 has ref_count == 2");

    mgr.truncate_slot(1, 20);
    std::vector<std::pair<int32_t, int32_t>> cow_pairs;
    check(mgr.prepare_write_range(1, /*start_pos=*/20, /*count=*/4, cow_pairs),
          "PagedKvManager::prepare_write_range succeeds on mid-block shared write");
    check(cow_pairs.size() == 1 &&
              cow_pairs[0].second == shared_b1 &&
              cow_pairs[0].first != shared_b1 &&
              mgr.slot_block_table(1)[1] == cow_pairs[0].first &&
              mgr.slot_block_table(0)[1] == shared_b1 &&
              mgr.page_refcount(shared_b1) == 1 &&
              mgr.page_refcount(cow_pairs[0].first) == 1,
          "PagedKvManager::prepare_write_range emits (dst, src) COW pair without touching slot 0's shared block");
  }

  // (e) combine_conservative_paged_kv_stats(glob, swa)
  {
    PagedKvStats glob{};
    glob.blocks_total = 100;
    glob.blocks_active = 20;
    glob.blocks_cached = 30;
    glob.blocks_free = 50;

    PagedKvStats swa{};
    swa.blocks_total = 40;
    swa.blocks_active = 32;
    swa.blocks_cached = 5;
    swa.blocks_free = 3;

    const PagedKvStats comb = combine_conservative_paged_kv_stats(glob, swa);
    check(comb.blocks_free == 3 &&
              (comb.blocks_free + comb.blocks_cached) == 8 &&
              comb.blocks_total == 40,
          "combine_conservative_paged_kv_stats caps blocks_free and available blocks by min(glob, swa)");

    PagedKvStats swa_tight_cached{};
    swa_tight_cached.blocks_total = 80;
    swa_tight_cached.blocks_active = 70;
    swa_tight_cached.blocks_cached = 0;
    swa_tight_cached.blocks_free = 10;
    const PagedKvStats comb2 = combine_conservative_paged_kv_stats(glob, swa_tight_cached);
    check(comb2.blocks_free == 10 && comb2.blocks_cached == 0,
          "combine_conservative_paged_kv_stats caps blocks_free when glob has more free than swa");

    PagedKvStats swa_empty{};
    swa_empty.blocks_total = 0;
    const PagedKvStats comb_no_swa = combine_conservative_paged_kv_stats(glob, swa_empty);
    check(comb_no_swa.blocks_total == 100 && comb_no_swa.blocks_free == 50,
          "combine_conservative_paged_kv_stats returns glob unchanged when swa.blocks_total == 0");
  }

  std::puts("[PASS] 7/8 PagedKvManager SWA trim/reuse + truncate_slot + COW + conservative stats");
}
#endif

// 8) CardMatch::matches() & CpuLaneStats::kMaxTypes
void test_card_match_and_cpu_lane_stats() {
  using vx::kern::CardKey;
  using vx::kern::CardMatch;

  CardMatch turing{};
  turing.cc_major = 7;
  turing.cc_minor = 5;

  CardKey pascal{};
  pascal.cc_major = 6;
  pascal.cc_minor = 1;

  CardKey volta{};
  volta.cc_major = 7;
  volta.cc_minor = 0;

  CardKey t4{};
  t4.cc_major = 7;
  t4.cc_minor = 5;

  CardKey ampere{};
  ampere.cc_major = 8;
  ampere.cc_minor = 6;

  check(!turing.matches(pascal), "CardMatch{7,5} must NOT match Pascal {6,1}");
  check(!turing.matches(volta), "CardMatch{7,5} must NOT match Volta {7,0}");
  check(turing.matches(t4), "CardMatch{7,5} must match Turing {7,5}");
  check(!turing.matches(ampere), "CardMatch{7,5} must NOT match Ampere {8,6}");

  static_assert(vx::offload::CpuLaneStats::kMaxTypes == 128,
                "CpuLaneStats::kMaxTypes must be 128 to keep canonical types >= 64 disjoint");
  constexpr int kVxqT3 = static_cast<int>(vx::GgmlType::VXQ_T3);
  constexpr int kIq3S = static_cast<int>(vx::GgmlType::IQ3_S);
  static_assert(kVxqT3 == 85 && kIq3S == 21, "VXQ_T3 == 85 and IQ3_S == 21 (85 mod 64 == 21)");

  vx::offload::CpuLaneStats st{};
  st.chunk_us[kVxqT3] = 14.25;
  st.chunk_n[kVxqT3] = 9;
  st.chunk_rt_us[kVxqT3] = 4.5;
  st.chunk_us[kIq3S] = 2.75;
  st.chunk_n[kIq3S] = 3;
  st.chunk_rt_us[kIq3S] = 1.25;
  check(st.chunk_us[kVxqT3] == 14.25 && st.chunk_n[kVxqT3] == 9 && st.chunk_rt_us[kVxqT3] == 4.5 &&
            st.chunk_us[kIq3S] == 2.75 && st.chunk_n[kIq3S] == 3 && st.chunk_rt_us[kIq3S] == 1.25,
        "CpuLaneStats::kMaxTypes == 128 keeps VXQ_T3 (85) and IQ3_S (21) strictly disjoint");

  std::puts("[PASS] 8/8 CardMatch::matches() & CpuLaneStats::kMaxTypes == 128 anti-aliasing");
}

#if defined(CX_ENABLE_DENSE_MODELS)
// 9) Dense UTF-8 split streaming/non-streaming logprob + token_id parity & --parallel split alias
void test_dense_utf8_logprob_parity_and_parallel_split() {
  using axd::plan::ParallelPref;
  using axd::plan::parse_parallel_pref;
  check(parse_parallel_pref("split") == ParallelPref::Pipeline,
        "axd::plan::parse_parallel_pref accepts 'split' alias as Pipeline");
  check(parse_parallel_pref("pp") == ParallelPref::Pipeline &&
            parse_parallel_pref("pipeline") == ParallelPref::Pipeline &&
            parse_parallel_pref("tp") == ParallelPref::TensorParallel &&
            parse_parallel_pref("auto") == ParallelPref::Auto,
        "axd::plan::parse_parallel_pref preserves pp/pipeline/tp/auto");
  bool bad_par_threw = false;
  try {
    (void)parse_parallel_pref("bogus_mode");
  } catch (const std::exception&) {
    bad_par_threw = true;
  }
  check(bad_par_threw, "axd::plan::parse_parallel_pref rejects unknown parallel value");

  // Build byte-level Dense tokenizer (all 256 byte tokens) so Korean '가' = [0xEA, 0xB0, 0x80] splits across 3 tokens.
  const auto byte_toks = make_gpt2_byte_tokens();
  axd::tok::VocabConfig vc;
  vc.model = "gpt2";
  vc.tokens.assign(byte_toks.begin(), byte_toks.end());
  vc.types.assign(vc.tokens.size(), axd::tok::kTokNormal);
  axd::tok::Tokenizer tok(vc);

  struct MockLp {
    int32_t token_id = 0;
    float logprob = 0.0f;
  };
  using LpTracker = axd::server::LogprobTrackerT<MockLp>;
  using TrackedLp = axd::server::TrackedLogprobT<MockLp>;

  struct RunOut {
    std::string text;
    std::vector<int32_t> tids;
    std::vector<int32_t> lp_ids;
    std::vector<int> lp_offs;
  };

  auto run_completions_pipeline = [&](const std::vector<int32_t>& gen_toks,
                                      const std::vector<std::string>& stops,
                                      bool stream,
                                      bool truncated) -> RunOut {
    axd::tok::StreamDecoder dec(tok);
    axd::server::StopSequenceFilter sf(stops);
    axd::server::TokenIdTracker tok_tr(true, !stops.empty());
    LpTracker lp_tr(true, !stops.empty());
    RunOut out;
    auto record_sse = [&](std::string_view text_delta,
                          const std::vector<TrackedLp>& dlps,
                          const std::vector<int32_t>& dtids) {
      out.text += text_delta;
      for (int32_t t : dtids) out.tids.push_back(t);
      for (const auto& lp : dlps) {
        out.lp_ids.push_back(lp.info.token_id);
        out.lp_offs.push_back(lp.text_offset);
      }
    };

    for (size_t idx = 0; idx < gen_toks.size(); ++idx) {
      const int32_t tid = gen_toks[idx];
      const MockLp lp{tid, -0.1f * static_cast<float>(idx + 1)};
      const std::string piece = dec.push(tid, /*skip_special=*/true);
      if (piece.empty()) {
        tok_tr.note_pending_piece_token(tid);
        lp_tr.note_pending_piece(&lp);
        if (stream && !tok_tr.has_stops) {
          const auto dtids = tok_tr.drain_confirmed(/*include_unrouted_tail=*/true);
          const auto dlps = lp_tr.drain_unrouted_tail();
          if (!dtids.empty() || !dlps.empty()) record_sse("", dlps, dtids);
        }
        continue;
      }
      tok_tr.note_fed_text_token(tid, piece.size());
      lp_tr.note_fed_text(&lp, piece.size());
      std::string emit_chunk;
      const bool matched = sf.push(piece, emit_chunk);
      if (!emit_chunk.empty()) {
        tok_tr.advance_emitted(emit_chunk.size());
        lp_tr.advance_emitted(emit_chunk.size());
        const auto dtids = tok_tr.drain_confirmed(false);
        const auto dlps = lp_tr.drain_confirmed_content();
        if (stream) record_sse(emit_chunk, dlps, dtids);
        else out.text += emit_chunk;
      }
      if (matched) {
        tok_tr.mark_stopped();
        lp_tr.mark_stopped();
        break;
      }
    }
    const std::string ctail = dec.flush(truncated);
    if (!ctail.empty()) {
      tok_tr.note_flushed_utf8_fed(ctail.size());
      lp_tr.note_flushed_utf8_fed(ctail.size());
      std::string emit_tail;
      const bool matched = sf.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        tok_tr.advance_emitted(emit_tail.size());
        lp_tr.advance_emitted(emit_tail.size());
        const auto dtids = tok_tr.drain_confirmed(false);
        const auto dlps = lp_tr.drain_confirmed_content();
        if (stream) record_sse(emit_tail, dlps, dtids);
        else out.text += emit_tail;
      }
      if (matched) {
        tok_tr.mark_stopped();
        lp_tr.mark_stopped();
      }
    }
    const std::string held_tail = sf.flush();
    if (!held_tail.empty()) {
      tok_tr.advance_emitted(held_tail.size());
      lp_tr.advance_emitted(held_tail.size());
      const auto dtids = tok_tr.drain_confirmed(false);
      const auto dlps = lp_tr.drain_confirmed_content();
      if (stream) record_sse(held_tail, dlps, dtids);
      else out.text += held_tail;
    }
    const auto tail_tids = tok_tr.drain_confirmed(/*include_unrouted_tail=*/true);
    const auto tail_lps = lp_tr.drain_unrouted_tail();
    if (stream) {
      record_sse("", tail_lps, tail_tids);
    } else {
      out.tids = tok_tr.acc_ids;
      for (const auto& lp : lp_tr.acc) {
        out.lp_ids.push_back(lp.info.token_id);
        out.lp_offs.push_back(lp.text_offset);
      }
    }
    return out;
  };

  // Case A: max_tokens=1 stops on first byte (0xEA) of Korean '가', no stops
  {
    const auto s = run_completions_pipeline({0xEA}, {}, true, true);
    const auto ns = run_completions_pipeline({0xEA}, {}, false, true);
    check(s.tids == std::vector<int32_t>{0xEA} && s.lp_ids == std::vector<int32_t>{0xEA} &&
              s.lp_offs == std::vector<int>{0} && s.tids == ns.tids &&
              s.lp_ids == ns.lp_ids && s.lp_offs == ns.lp_offs && s.text == ns.text,
          "UTF-8 lead-byte truncation (no stops): streaming & non-streaming emit matching token IDs and logprobs");
  }
  // Case B: max_tokens=1 stops on first byte (0xEA) of Korean '가', with active stop sequence
  {
    const auto s = run_completions_pipeline({0xEA}, {"END"}, true, true);
    const auto ns = run_completions_pipeline({0xEA}, {"END"}, false, true);
    check(s.tids == std::vector<int32_t>{0xEA} && s.lp_ids == std::vector<int32_t>{0xEA} &&
              s.lp_offs == std::vector<int>{0} && s.tids == ns.tids &&
              s.lp_ids == ns.lp_ids && s.lp_offs == ns.lp_offs && s.text == ns.text,
          "UTF-8 lead-byte truncation (with stops): final SSE tail preserves logprobs matching non-streaming");
  }
  // Case C: full 3-byte UTF-8 '가' + ASCII '!' with and without stops
  for (bool with_stop : {false, true}) {
    const std::vector<std::string> stops = with_stop ? std::vector<std::string>{"END"} : std::vector<std::string>{};
    const std::vector<int32_t> seq = {0xEA, 0xB0, 0x80, '!'};
    const auto s = run_completions_pipeline(seq, stops, true, false);
    const auto ns = run_completions_pipeline(seq, stops, false, false);
    check(s.text == "\xEA\xB0\x80!" && s.text == ns.text &&
              s.tids == seq && s.tids == ns.tids &&
              s.lp_ids == seq && s.lp_ids == ns.lp_ids &&
              s.lp_offs == std::vector<int>{0, 0, 0, 3} && s.lp_offs == ns.lp_offs,
          "Multi-byte UTF-8 + ASCII: streaming & non-streaming token_ids, logprobs, and text_offsets match 1:1");
  }
  std::puts("[PASS] 9/9 Dense UTF-8 streaming logprob parity & --parallel split alias");
}
#endif

}  // namespace

int main() {
  test_json_escape_utf8();
#if defined(CX_ENABLE_DENSE_MODELS)
  test_dense_tag_output_stream_parser();
#endif
  test_unified_serve_tokenizer();
  test_default_mode_lossy_allowlist_gate();
  test_ggml_type_bitset_zero_ub();
#if defined(CX_ENABLE_DS41)
  test_ds41_gpu_kv_slab_shared_ownership();
#endif
#if defined(CX_ENABLE_DENSE_MODELS)
  test_paged_kv_manager_invariants();
#endif
  test_card_match_and_cpu_lane_stats();
#if defined(CX_ENABLE_DENSE_MODELS)
  test_dense_utf8_logprob_parity_and_parallel_split();
#endif

  if (g_fails > 0) {
    std::fprintf(stderr, "vx-realworld-hardening-fixture: %d/%d checks FAILED\n", g_fails, g_checks);
    return 1;
  }
  std::printf("ALL_REALWORLD_HARDENING_PASS: %d/%d checks passed\n", g_checks, g_checks);
  return 0;
}
