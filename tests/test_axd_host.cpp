#include <cstdlib>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "cli/bundle_hub.h"
#include "gguf/gguf_writer.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/kv_mode.h"
#include "core/sha256.h"
#include "engine/paged_kv.h"
#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "fitq/fitq_dense_model.h"
#include "gguf/gguf.h"
#include "kern/cpu_fitq2_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "model/dense_model.h"
#include "model/engram_adapter.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "kern/fitq_sp.cuh"
#include "server/openai_server.h"
#include "server/protocol_adapters.h"
#include "spec/batch_scheduler.h"

namespace axd::server {
bool validate_openai_tool_strict_field(const JsonValue& tool_fn_obj, std::string& err_out);
void resolve_dense_chat_spec_policy(bool is_muse,
                                    const std::vector<ChatMessage>& messages,
                                    const std::vector<ToolDef>& tools,
                                    ToolChoiceMode tool_choice,
                                    std::string_view forced_tool_name,
                                    std::string_view response_schema_json,
                                    bool explicit_thinking,
                                    bool requested_enable_thinking,
                                    std::string_view reasoning_effort,
                                    float temperature,
                                    int default_spec_window,
                                    float default_relax_r,
                                    float default_relax_r_prose,
                                    bool& out_tools_active,
                                    bool& out_forced_tool,
                                    bool& out_enable_thinking,
                                    std::string& out_grammar_schema,
                                    bool& out_constrained_tool_grammar,
                                    int& out_spec_window,
                                    float& out_relax_r,
                                    float& out_relax_r_prose,
                                    bool& out_greedy_needs_full_logits);
std::string format_req_spec_diagnostic(int spec_window,
                                       int max_tokens,
                                       bool has_dflash,
                                       int dflash_max_slots,
                                       bool has_companion,
                                       int max_slots,
                                       bool uses_paged_kv,
                                       bool want_logprobs,
                                       bool has_grammar,
                                       bool constrained_tool_grammar,
                                       bool tools_active);
}  // namespace axd::server
namespace axd::cli {
int plan_dense_delegation(std::string_view cmd,
                          int argc,
                          char** argv,
                          std::vector<std::string>& out_dense_args,
                          std::string& out_candidate_model,
                          std::string& out_error);
bool resolve_dense_serve_cli_for_test(const std::vector<std::string>& raw_args,
                                      bool& out_allow_unauth,
                                      bool& out_no_vision,
                                      bool& out_no_drafter,
                                      bool& out_exact_fp32,
                                      bool& out_kv_q8,
                                      bool& out_kv_fp4,
                                      int& out_port,
                                      std::string& out_error);
bool resolve_dense_serve_cli_paged_and_chunk_for_test(const std::vector<std::string>& raw_args,
                                                      int& out_paged_kv_state,
                                                      int& out_prefill_chunk,
                                                      std::string& out_error);
}  // namespace axd::cli
#if defined(AXD_HAVE_CUDA)
namespace axd::spec {
void softmax_sample_probs_single_slot(const float* logits, int V, float temp,
                                      float top_p, int top_k, float min_p,
                                      std::vector<float>& probs);
}  // namespace axd::spec
#endif
#include "server/webui_html.h"
#include "spec/adaptive_relax.h"
#include "spec/dflash_act_state.h"
#include "spec/dflash_policy.h"
#include "spec/json_grammar.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"
#include "spec/worker_lifecycle.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_image.h"
#if defined(AXD_HAVE_CUDA)
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#endif

namespace {

int g_fails = 0;
#define AXD_EXPECT(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++g_fails;                                                                \
    }                                                                           \
  } while (0)

void test_gemma4_31b_anatomy_and_planner() {
  const auto spec = axd::model::make_preset_spec(
      "gemma4-31b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));

  AXD_EXPECT(spec.n_layer == 60, "Gemma 4 31B has 60 layers");
  AXD_EXPECT(spec.count_sliding_layers() == 50, "Gemma 4 31B has 50 Local SWA layers");
  AXD_EXPECT(spec.count_global_layers() == 10, "Gemma 4 31B has 10 Global layers");
  AXD_EXPECT(spec.count_k_eq_v_layers() == 10, "Gemma 4 31B has 10 Unified K==V layers");
  const double params_b = spec.total_params() / 1e9;
  AXD_EXPECT(params_b > 30.5 && params_b < 30.9, "Gemma 4 31B total params == ~30.70B");

  axd::plan::PlanOptions opts;
  opts.max_context = 16384;
  opts.spec_window_m = 16;

  // Test across 8GB (RTX 3070), 12GB (RTX 3060), and 24GB (RTX 3090) sm_86 cards!
  axd::plan::PlanOptions opts_8k = opts;
  opts_8k.max_context = 8192;
  const auto plan_8g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3070-8g"), opts_8k);
  const auto plan_12g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  const auto plan_24g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3090-24g"), opts);

  AXD_EXPECT(plan_8g.attn_layers_in_vram == 60, "All 60 Attention layers of Gemma 4 31B fit inside 8GB RTX 3070 VRAM at 8K ctx!");
  AXD_EXPECT(plan_12g.attn_layers_in_vram == 60, "All 60 Attention layers fit inside 12GB RTX 3060 VRAM!");
  AXD_EXPECT(plan_12g.kv_cache_vram_bytes < plan_12g.naive_kv_cache_bytes / 8,
             "INT8 SWA Ring shrinks 16K KV cache by >8x vs naive FP16 full-context KV");
  AXD_EXPECT(plan_12g.ffn_vram_ratio > 0.35 && plan_12g.ffn_dma_ratio > 0.03 && plan_12g.ffn_cpu_ratio > 0.10,
             "12GB RTX 3060 engages balanced 3-Way (VRAM + PCIe DMA + Dual-NUMA INT8-AVX2) FFN split");
  AXD_EXPECT(plan_24g.host_pinned_dma_bytes == 0 && plan_24g.host_avx2_ram_bytes == 0,
             "24GB RTX 3090 runs Gemma 4 31B FITQ 100% All-VRAM");

  // Test VRAM-Gated GeGLU Dynamic Sparsity (`cpu_geglu_skip_ratio = 0.60`)
  axd::plan::PlanOptions sparse_opts = opts;
  sparse_opts.cpu_geglu_skip_ratio = 0.60;
  const auto plan_12g_sparse = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), sparse_opts);
  AXD_EXPECT(plan_12g_sparse.vram_cpu_gate_router_bytes > 0, "VRAM GeGLU gate router allocated for CPU FFN slice");
  AXD_EXPECT(plan_12g_sparse.host_avx2_active_bytes < plan_12g_sparse.host_avx2_ram_bytes / 2,
             "60% GeGLU cold-channel skipping cuts active CPU DDR reads by >2x");
  AXD_EXPECT(plan_12g_sparse.est_ar_tok_s > plan_12g.est_ar_tok_s * 1.30,
             "GeGLU dynamic sparsity accelerates M=1 AR decode throughput by >30%");

  // Also test Qwen3-32B SwiGLU Dense expansion preset
  const auto qwen_spec = axd::model::make_preset_spec("qwen3-32b");
  const auto qwen_plan = axd::plan::build_split_plan(qwen_spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  AXD_EXPECT(qwen_spec.act == axd::model::ActKind::SwiGLU, "Qwen3-32B binds as SwiGLU");
  AXD_EXPECT(qwen_plan.total_vram_used_bytes <= qwen_plan.usable_vram_budget, "WDDM budget strictly respected");

  // Test Muse-Glimmer-1.5-30B (27.85B Dense Text + DFlash-2) on a SINGLE 16GB Tesla V100 (sm_70): 100% Full-VRAM!
  const auto muse_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  AXD_EXPECT(muse_spec.n_layer == 52, "Muse-Glimmer-1.5-30B has 52 layers");
  AXD_EXPECT(muse_spec.count_sliding_layers() == 39, "Muse-Glimmer-1.5-30B has 39 SWA W=2048 layers");
  AXD_EXPECT(muse_spec.count_global_layers() == 13, "Muse-Glimmer-1.5-30B has 13 Global NoPE layers");
  axd::plan::PlanOptions v100_opts;
  v100_opts.max_context = 32768;
  v100_opts.spec_window_m = 16;
  v100_opts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // DFlash-2 5L FITQ_T3P5 + Q8_0 CandidateSelector
  const auto v100_plan = axd::plan::build_split_plan(muse_spec, axd::plan::make_preset_card("v100-16g"), v100_opts);
  AXD_EXPECT(v100_plan.attn_layers_in_vram == 52, "All 52 Gated-Attention layers fit in V100 16GB VRAM");
  AXD_EXPECT(v100_plan.host_pinned_dma_bytes == 0 && v100_plan.host_avx2_ram_bytes == 0,
             "Muse-Glimmer-1.5-30B + DFlash-2 + 32K KV runs 100% ALL-VRAM (0 PCIe/CPU offload!) on a single 16GB V100!");
  std::printf(" [PASS] Muse-Glimmer-1.5-30B (Single V100 16GB 100%% Full-VRAM!) & Gemma-4 3-Way Split Planner\n");
}

void test_dual_tokenizer() {
  // 1. SentencePiece ("llama") mode for Gemma 4
  axd::tok::VocabConfig spm;
  spm.model = "llama";
  spm.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
                "\xE2\x96\x81", "H", "e", "l", "o", "\xE2\x96\x81Hello", "He", "llo"};
  spm.scores = {0, 0, 0, 0, 0, 0, -1.0f, -5.0f, -5.0f, -5.0f, -5.0f, -0.5f, -2.0f, -2.0f};
  spm.types = {3, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
  spm.bos_id = 1;
  spm.eos_id = 2;
  spm.add_bos = true;
  spm.add_space_prefix = false;

  axd::tok::Tokenizer tok_spm(spm);
  const auto ids = tok_spm.encode("<start_of_turn>Hello Hello<end_of_turn>");
  AXD_EXPECT(!ids.empty() && ids[0] == 1 && ids[1] == 4 && ids.back() == 5, "Gemma SPM special token & BOS handling");
  const std::string roundtrip = tok_spm.decode(ids, /*skip_special=*/true);
  AXD_EXPECT(roundtrip == "Hello Hello", "Gemma SPM U+2581 space roundtrip");

  // 2. Byte-BPE ("gpt2") mode for Llama / Qwen
  axd::tok::VocabConfig bpe;
  bpe.model = "gpt2";
  bpe.tokens = {"<|endoftext|>", "a", "b", "c", "ab", "abc"};
  bpe.types = {3, 1, 1, 1, 1, 1};
  bpe.merges = {"a b", "ab c"};
  bpe.bos_id = -1;
  bpe.eos_id = 0;
  bpe.add_bos = false;
  axd::tok::Tokenizer tok_bpe(bpe);
  const auto bpe_ids = tok_bpe.encode("abc");
  AXD_EXPECT(bpe_ids.size() == 1 && bpe_ids[0] == 5, "Byte-BPE rank merge order");
  std::printf(" [PASS] Dual-mode Tokenizer (Gemma 4 SentencePiece + Llama/Qwen Byte-BPE)\n");
}

void test_avx2_fitq_pool_invariance() {
  const int H = 256;
  const int N_CPU = 256;
  const int M = 16;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.1f);

  std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(M * H);
  for (float& v : fg) v = nd(rng);
  for (float& v : fu) v = nd(rng);
  for (float& v : fd) v = nd(rng);
  for (float& v : x) v = nd(rng) * 3.0f;

  const uint32_t tp = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  const size_t rb_gu = vx::quant::row_bytes(tp, H);
  const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
  std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
  for (int r = 0; r < N_CPU; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
    vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
  }
  for (int r = 0; r < H; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
  }

  axd::kern::cpu::CpuFfnSlice sl{};
  sl.type = tp;
  sl.n_embd = H;
  sl.n_cpu = N_CPU;
  sl.rb_gu = rb_gu;
  sl.rb_down = rb_dn;
  sl.gate = qg.data();
  sl.up = qu.data();
  sl.down = qd.data();

  for (bool exact_fp32 : {false, true}) {
    axd::kern::cpu::CpuFfnPool pool(4, {}, exact_fp32);
    for (auto act : {axd::model::ActKind::GeGLU, axd::model::ActKind::SwiGLU}) {
      std::vector<float> y_m16(M * H, 0.0f), y_m1(M * H, 0.0f);
      pool.compute_sync(act, sl, x.data(), H, M, y_m16.data(), H);
      for (int m = 0; m < M; ++m) {
        pool.compute_sync(act, sl, x.data() + m * H, H, 1, y_m1.data() + m * H, H);
      }
      float max_diff = 0.0f;
      for (size_t i = 0; i < y_m16.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_m16[i] - y_m1[i]));
      }
      AXD_EXPECT(max_diff == 0.0f, "Multi-thread AVX2 CpuFfnPool M=1 vs M=16 strict bit-identical invariance");
    }
  }
  std::printf(" [PASS] Multi-thread 8-Wide AVX2 CpuFfnPool (vpmaddubsw INT8 & Exact FP32, M=1 vs M=16 diff == 0.0)\n");
}

void test_json_schema_grammar() {
  const char* sparkdash_raw = R"JSON({
    "name": "sparkdash-ko-json-guided-c1",
    "items": [{
      "p": "test",
      "json_schema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "host": { "type": "string" },
            "gpuIndex": { "type": "integer" },
            "utilPct": { "type": "integer" }
          },
          "required": ["host", "gpuIndex", "utilPct"],
          "additionalProperties": false
        }
      }
    }]
  })JSON";

  const std::string schema = axd::spec::extract_json_schema_field(sparkdash_raw);
  AXD_EXPECT(!schema.empty(), "extract_json_schema_field extracts nested json_schema");

  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "```json", "[", "]", "{", "}", "\"", ":", ",", " ",
               "host", "gpuIndex", "utilPct", "extra", "0", "85",
               "<0xEC>", "<0x84>", "<0x9C>", "<0xEC>", "<0x9A>", "<0xB8>", "-01"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              1, 1, 1, 1, 1, 1,
              6, 6, 6, 6, 6, 6, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  axd::spec::JsonSchemaGrammar g(schema, trie, {2});

  // 1) Reject markdown fence ` ```json ` at start; allow `[`!
  auto st0 = g.start_state();
  AXD_EXPECT(!g.is_token_allowed(st0, 4), "Markdown ```json token rejected at root");
  AXD_EXPECT(g.is_token_allowed(st0, 5), "Array '[' token allowed at root");

  // 2) Full Korean UTF-8 JSON (`"서울-01"`) + multi-byte `<0xXX>` token stepping!
  const std::string valid_ko = "[{\"host\": \"\xEC\x84\x9C\xEC\x9A\xB8-01\", \"gpuIndex\": 0, \"utilPct\": 85}]";
  AXD_EXPECT(g.validate_complete_json(valid_ko), "Valid Korean UTF-8 array-of-objects passes schema");

  // Step individual `<0xEC>`, `<0x84>`, `<0x9C>` byte tokens across token boundaries!
  auto st = g.start_state();
  AXD_EXPECT(g.step_bytes(st, "[{\"host\": \""), "Prefix up to Korean string value accepted");
  st = g.advance(st, 19);  // <0xEC> (1st byte of '서')
  AXD_EXPECT(!st.dead && !g.is_token_allowed(st, 9), "Closing quote forbidden mid-UTF8 codepoint");
  st = g.advance(st, 20);  // <0x84> (2nd byte of '서')
  st = g.advance(st, 21);  // <0x9C> (3rd byte of '서')
  AXD_EXPECT(!st.dead && g.is_token_allowed(st, 9), "Closing quote allowed once 3-byte Hangul codepoint completes");

  // 3) Reject missing required keys, extra keys (`additionalProperties: false`), and float for integer!
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0}]"), "Missing required utilPct rejected");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0, \"utilPct\": 85, \"extra\": 1}]"),
             "additionalProperties:false rejects extra key");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0.5, \"utilPct\": 85}]"),
             "Float rejected for integer field");
  std::printf(" [PASS] Byte-Trie JSON Schema Grammar (UTF-8 Hangul byte splits + additionalProperties:false)\n");
}

void test_fitq_sp_roundtrip_and_prose_detector() {
  // 1) Bit-exact FITQ-SP Split-Plane concat pack + row unpack across all 6 FITQ tiers (58..63)
  const int K = 256;
  const int nb = K / 128;
  const int N0 = 5, N1 = 7, N = N0 + N1;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> f0(static_cast<size_t>(N0 * K)), f1(static_cast<size_t>(N1 * K));
  for (float& v : f0) v = nd(rng);
  for (float& v : f1) v = nd(rng);

  for (uint32_t tp : {58u, 59u, 60u, 61u, 62u, 63u}) {
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> q0(static_cast<size_t>(N0) * rb), q1(static_cast<size_t>(N1) * rb);
    for (int r = 0; r < N0; ++r) vx::quant::encode_fitq128_host_test(tp, f0.data() + r * K, K, q0.data() + r * rb);
    for (int r = 0; r < N1; ++r) vx::quant::encode_fitq128_host_test(tp, f1.data() + r * K, K, q1.data() + r * rb);

    std::vector<uint8_t> sp(static_cast<size_t>(N) * rb);
    const std::pair<const uint8_t*, int> segs[2] = {{q0.data(), N0}, {q1.data(), N1}};
    axd::kern::fitq_sp::pack_fitq_concat_sp(tp, segs, rb, sp.data(), nb);

    std::vector<uint8_t> row_out(rb);
    bool exact = true;
    for (int r = 0; r < N; ++r) {
      axd::kern::fitq_sp::unpack_fitq_row_sp(tp, sp.data(), N, nb, r, row_out.data());
      const uint8_t* exp_row = (r < N0) ? (q0.data() + r * rb) : (q1.data() + (r - N0) * rb);
      if (std::memcmp(row_out.data(), exp_row, rb) != 0) exact = false;
    }
    AXD_EXPECT(exact, "FITQ-SP pack_fitq_concat_sp + unpack_fitq_row_sp is 100% bit-exact");
  }

  // 2) VoltaXceed ProseState classifier across English, Korean Hangul, Fenced Code, and JSON braces
  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>",
               "\xE2\x96\x81" "Hash", "\xE2\x96\x81" "tables", "\xE2\x96\x81" "provide", "\xE2\x96\x81" "fast",
               "\xE2\x96\x81" "lookup", ".",
               "\xE2\x96\x81\xED\x95\xB4\xEC\x8B\x9C",
               "\xE2\x96\x81\xED\x85\x8C\xEC\x9D\xB4\xEB\xB8\x94",
               "\xE2\x96\x81\xEC\x84\xA4\xEB\xAA\x85",
               "```", "python", "\n", "{", "}", "\"k\":", "|"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto ptab = axd::spec::ProseTable::from_tokenizer(tok);

  axd::spec::ProseState ps_en(ptab);
  for (int i = 0; i < 20; ++i) ps_en.push(4 + (i % 6));
  AXD_EXPECT(ps_en.prose(), "English natural prose classified as prose() == true");

  axd::spec::ProseState ps_ko(ptab);
  for (int i = 0; i < 20; ++i) ps_ko.push(10 + (i % 3));
  AXD_EXPECT(ps_ko.prose(), "Korean Hangul natural prose classified as prose() == true");

  ps_en.push(13);  // ```
  ps_en.push(14);  // python (completes backtick run -> enters fence)
  AXD_EXPECT(!ps_en.prose(), "Fenced code block immediately switches prose() == false");
  ps_en.push(13);  // ```
  ps_en.push(15);  // \n (completes closing backtick run -> exits fence)
  AXD_EXPECT(ps_en.prose(), "Closing code fence restores prose() == true");

  ps_ko.push(16);  // {
  AXD_EXPECT(!ps_ko.prose(), "Open JSON brace depth > 0 switches prose() == false");
  ps_ko.push(17);  // }
  AXD_EXPECT(ps_ko.prose(), "Closing JSON brace restores prose() == true");

  std::printf(" [PASS] FITQ-SP 6-Tier Concat Roundtrip & VoltaXceed ProseState (EN/KO/Fence/JSON)\n");
}

void test_openai_server_protocol_and_chat() {
  // 1) JSON DOM parse & dump roundtrip (nested JSON Schema + Hangul UTF-8 + integer preservation)
  const char* req_raw = R"JSON({
    "model": "gemma-4-31b-fitq",
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [
      {"role": "system", "content": "You are a helpful GPU systems assistant."},
      {"role": "user", "content": [{"type": "text", "text": "서울 GPU 상태를 요약해줘"}]}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "telemetry",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "gpus": {"type": "integer"}
          },
          "required": ["city", "gpus"],
          "additionalProperties": false
        }
      }
    }
  })JSON";
  const auto dom = axd::server::JsonValue::parse(req_raw);
  AXD_EXPECT(dom.is_object() && dom.find("stream")->as_bool() == true, "JSON DOM parses root fields");
  const auto* rf_schema = dom.find("response_format")->find("json_schema")->find("schema");
  AXD_EXPECT(rf_schema && rf_schema->is_object(), "Nested response_format.json_schema.schema resolved");
  const std::string dumped_schema = rf_schema->dump();
  const auto reparsed = axd::server::JsonValue::parse(dumped_schema);
  AXD_EXPECT(reparsed.find("additionalProperties")->as_bool(true) == false,
             "JsonValue::dump roundtrips nested JSON Schema cleanly");

  // 2) Multi-turn Gemma 4 chat template prefix-exactness invariant (Turn 1 prompt + reply is prefix of Turn 2!)
  auto mk_msg = [](std::string role, std::string content, std::string reasoning = "") {
    axd::server::ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  std::vector<axd::server::ChatMessage> turn1 = {
      mk_msg("user", "Write binary_search"),
  };
  const std::string p1 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn1, false);
  const std::string assistant_reply = "def binary_search(a, x): return 0";
  std::vector<axd::server::ChatMessage> turn2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply),
      mk_msg("user", "Explain complexity"),
  };
  const std::string p2 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn2, false);
  const std::string expected_prefix = p1 + assistant_reply + "<turn|>\n";
  AXD_EXPECT(p2.starts_with(expected_prefix),
             "Gemma 4 Turn-2 prompt preserves Turn-1 prompt + assistant response as an exact byte/token prefix!");

  // 2b) Multi-turn Muse Glimmer 1.5 chat template prefix-exactness invariant (both `to=user` & official `to=self` reasoning)
  const std::string mp1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, false, "none");
  const std::string mp2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn2, false, "none");
  AXD_EXPECT(mp2.starts_with(mp1 + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=user) prompt preserves Turn-1 prompt + assistant response + <|eot|> as exact prefix!");

  const std::string r_thought = "Need standard O(log n) binary search.";
  std::vector<axd::server::ChatMessage> muse_think_t2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply, r_thought),
      mk_msg("user", "Explain complexity"),
  };
  const std::string mt1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "low");
  const std::string mt2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, muse_think_t2, true, "low");
  AXD_EXPECT(mt1.find("Reasoning strength: 8.") != std::string::npos &&
                 mt1.ends_with("<|start|>assistant to=self<|message|>"),
             "Muse Glimmer 1.5 official to=self low reasoning uses strength 8 and to=self header");
  AXD_EXPECT(mt2.starts_with(mt1 + r_thought + "<|eom|><|start|>assistant to=user<|message|>" + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=self) preserves Turn-1 prompt + reasoning + reply as exact KV prefix!");
  const std::string mt_xh = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "xhigh");
  AXD_EXPECT(mt_xh.find("Reasoning strength: 512.") != std::string::npos,
             "Muse Glimmer 1.5 xhigh reasoning maps to strength 512");

  // 2c) Automatic domain router (`should_use_muse_thinking_auto`): prose/Q&A -> to=self, structured/code-only/JSON -> to=user
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Write a detailed step-by-step explanation of how a hash map works.")}, false),
             "EN prose explanation routes to to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xed\x95\xb4\xec\x8b\x9c \xeb\xa7\xb5\xec\x9d\xb4 \xec\x96\xb4\xeb\x96\xbb\xea\xb2\x8c \xeb\x8f\x99\xec\x9e\x91\xed\x95\x98\xeb\x8a\x94\xec\xa7\x80 \xec\x84\xa4\xeb\xaa\x85\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO prose explanation routes to to=self reasoning");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Count from 1 to 200. Output only the numbers.")}, false),
             "EN structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "def binary_search(nums, target): Output only Python source.")}, false),
             "EN code-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "1\xeb\xb6\x80\xed\x84\xb0 200\xea\xb9\x8c\xec\xa7\x80 \xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Emit only a JSON array of GPU metrics.")}, false),
             "Free JSON-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain hash maps.")}, true),
             "Active JSON Schema grammar always forces direct to=user");
  // Narrowed heuristic checks (v0.5.1): normal coding/explanation questions should NOT be misrouted to no-thinking!
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain why def foo(x) fails on empty input.")}, false),
             "Code debugging explanation question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Here is my snippet:\n```python\ndef f(x): return x+1\n```\nWhy does it fail?")}, false),
             "Fenced code question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xec\x84\x9c\xec\x9a\xb8\xeb\xb6\x80\xed\x84\xb0 \xeb\xb6\x80\xec\x82\xb0\xea\xb9\x8c\xec\xa7\x80 KTX\xeb\xa1\x9c \xec\x96\xbc\xeb\xa7\x88\xeb\x82\x98 \xea\xb1\xb8\xeb\xa0\xa4?")}, false),
             "Korean '~부터 ~까지' travel question stays on to=self reasoning");

  // 3) Streaming StopSequenceFilter holdback across partial multi-chunk stop prefixes
  axd::server::StopSequenceFilter sf({"END_TURN", "\n---\n"});
  std::string out, chunk;
  AXD_EXPECT(!sf.push("Hello END", chunk), "Partial stop prefix held back without premature stop");
  out += chunk;
  AXD_EXPECT(out == "Hello ", "Safe prefix before 'END' emitted immediately");
  AXD_EXPECT(!sf.push(" world\n--", chunk), "Non-matching 'END ' released while '\\n--' held back");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Held-back 'END' released once mismatch confirmed");
  AXD_EXPECT(sf.push("-\nignored_trailing", chunk), "Full '\\n---\\n' match triggers immediate stop");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Matched stop sequence and trailing text excluded from output");

  std::printf(" [PASS] OpenAI HTTP/SSE JSON DOM, Gemma 4 Multi-Turn Prefix Template & StopSequenceFilter\n");
}

#if defined(AXD_HAVE_CUDA)

void test_specinfer_multibranch_unbiasedness() {
  // Verify Theorem 3.1 exact target distribution (`KL == 0`) on a 5-node hybrid multi-branch tree:
  //   node 0 (root) -> child 1 (stochastic primary), child 2 (deterministic Rank-2) -> child 4 (det cont), child 3 (det Rank-3)
  const int V = 6;
  axd::engine::TreeWindow tree;
  tree.tokens = {0, 1, 2, 3, 4};
  tree.parent = {-1, 0, 0, 0, 2};
  const int32_t node_stoch[5] = {-1, 0, -1, -1, -1};

  const float logits[5 * V] = {
      // node 0: true P proportional to varied logits
      1.10f, 1.45f, 1.30f, 0.95f, 0.40f, -0.20f,
      // node 1
      0.20f, 0.80f, 1.50f, 0.10f, -0.30f, 0.60f,
      // node 2 (has det child 4)
      -0.10f, 0.50f, 0.30f, 1.10f, 1.40f, 0.00f,
      // node 3
      0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.00f,
      // node 4
      0.00f, 0.10f, 0.20f, 0.30f, 0.40f, 0.50f,
  };
  const float temp = 0.7f;
  // Intentionally miscalibrated Top-3 draft probabilities at step 0 (overestimates tok 1, underestimates tok 2 & 3!):
  const int32_t sparse_ids[3] = {1, 2, 5};
  const float sparse_probs[3] = {0.62f, 0.13f, 0.25f};

  auto exact_softmax = [&](const float* row) {
    std::vector<double> p(V);
    double mx = -1e30, s = 0.0;
    for (int i = 0; i < V; ++i) mx = std::max(mx, static_cast<double>(row[i]) / temp);
    for (int i = 0; i < V; ++i) { p[i] = std::exp(static_cast<double>(row[i]) / temp - mx); s += p[i]; }
    for (int i = 0; i < V; ++i) p[i] /= s;
    return p;
  };
  const auto p0_true = exact_softmax(logits + 0 * V);
  const auto p2_true = exact_softmax(logits + 2 * V);

  std::mt19937_64 rng(20261219ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int trials = 80000;
  std::vector<int> cnt_step1(V, 0);
  std::vector<int> cnt_after_node2(V, 0);
  int node2_visits = 0;
  std::vector<int32_t> acc;

  for (int t = 0; t < trials; ++t) {
    // Draw primary child token `c1 ~ sparse_probs` just like k_dflash2_selector_parallel!
    double r = u01(rng);
    int32_t c1 = sparse_ids[2];
    if (r < sparse_probs[0]) c1 = sparse_ids[0];
    else if (r < sparse_probs[0] + sparse_probs[1]) c1 = sparse_ids[1];
    tree.tokens[1] = c1;
    // Ensure deterministic backup siblings under root are distinct from sampled `c1`:
    tree.tokens[2] = (c1 != 2) ? 2 : 0;
    tree.tokens[3] = (c1 != 3 && tree.tokens[2] != 3) ? 3 : 4;

    int32_t bonus = -1;
    axd::spec::verify_specinfer_tree_sample(
        tree, logits, V, temp, node_stoch, sparse_ids, sparse_probs, 3, nullptr,
        -1, -1, 10, [](int32_t) { return false; }, rng, acc, bonus);

    const int32_t first_out = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
    ++cnt_step1[static_cast<size_t>(first_out)];
    if (acc.size() >= 2 && acc[1] == 2) {
      ++node2_visits;
      const int32_t second_out = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
      ++cnt_after_node2[static_cast<size_t>(second_out)];
    }
  }

  double max_err0 = 0.0, max_err2 = 0.0;
  for (int i = 0; i < V; ++i) {
    max_err0 = std::max(max_err0, std::fabs(static_cast<double>(cnt_step1[i]) / trials - p0_true[i]));
    if (node2_visits > 2000) {
      max_err2 = std::max(max_err2, std::fabs(static_cast<double>(cnt_after_node2[i]) / node2_visits - p2_true[i]));
    }
  }
  AXD_EXPECT(max_err0 < 0.008 && node2_visits > 3000 && max_err2 < 0.015,
             "SpecInfer Multi-Branch Tree Rejection Sampling is strictly lossless (empirical TV -> 0)");
  std::printf(" [PASS] SpecInfer Multi-Branch Tree T=0.7 Unbiasedness (80K trials: max_TV0=%.4f, backup_rescues=%d, max_TV2=%.4f)\n",
              max_err0, node2_visits, max_err2);
}

void test_adaptive_relax_recycling_and_grammar_jump() {
  // 1) AdaptiveRelaxState: warmup -> high-exact bypass -> periodic probe -> drift backoff
  axd::spec::AdaptiveRelaxState ar;
  AXD_EXPECT(ar.effective_relax_r(0.0f, true) == 0.0f, "base_r=0 always returns 0");
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "warmup window 0 returns base_r");
  ar.observe(10, 9, 0, 0.30f);
  ar.observe(10, 9, 0, 0.30f);
  AXD_EXPECT(ar.effective_relax_r(0.30f, true) == 0.0f, "high exact ratio >= 0.76 triggers strict exact bypass");
  for (int w = 0; w < 8; ++w) ar.observe(10, 9, 0, 0.0f);
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "periodic probe re-engages after 8 bypasses");

  axd::spec::AdaptiveRelaxState ar_drift;
  for (int w = 0; w < 8; ++w) {
    ar_drift.observe(8, (w % 2 == 0) ? 2 : 0, (w % 2 == 0) ? 1 : 0, 0.30f);
  }
  const float r_after_drift = ar_drift.effective_relax_r(0.30f, true);
  AXD_EXPECT(r_after_drift == 0.0f || r_after_drift > 0.30f, "post-relax collapse tightens or bypasses");

  // 2) TokenRecyclingCache: rejected-branch carryover + trigram + adjacency
  auto rc = std::make_unique<axd::spec::TokenRecyclingCache>();
  const int32_t nodes[3] = {10, 20, 30};
  const int32_t parents[3] = {-1, 0, 0};
  const int32_t argmaxes[3] = {20, 40, 50};
  const uint8_t acc_f[3] = {1, 1, 0};  // node 2 (tok 30) was rejected, its target argmax 50 is harvested as carryover!
  rc->record_verified_window(nodes, parents, argmaxes, nullptr, acc_f, 3, 5);
  const auto prop_co = rc->propose_continuation(30, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_co.source == axd::spec::TokenRecyclingCache::kCarryover && prop_co.top1 == 50,
             "TokenRecyclingCache harvests rejected-branch carryover transition");
  const auto prop_tri = rc->propose_continuation(20, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_tri.source == axd::spec::TokenRecyclingCache::kTrigram && prop_tri.top1 == 40,
             "TokenRecyclingCache recalls verified trigram transition");

  // 3) verify_relaxed_from_topk20: exact priority + relaxed pass + protected/special token guard
  axd::engine::TreeWindow tw;
  tw.tokens = {0, 2, 3};
  tw.parent = {-1, 0, 1};
  axd::engine::Top20Row rows[3];
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 20; ++k) { rows[r].ids[k] = -1; rows[r].vals[k] = -1e38f; }
  }
  // Node 0: argmax=1 (z=10.0), runner-up=2 (z=9.0 -> exp(-1.0)=0.368 >= 0.30 -> relaxed accept!)
  rows[0].ids[0] = 1; rows[0].vals[0] = 10.0f;
  rows[0].ids[1] = 2; rows[0].vals[1] = 9.0f;
  // Node 1: argmax=7 (EOS/protected! z=10.0), runner-up=3 (z=9.9) -> MUST NOT override protected argmax!
  rows[1].ids[0] = 7; rows[1].vals[0] = 10.0f;
  rows[1].ids[1] = 3; rows[1].vals[1] = 9.9f;
  rows[2].ids[0] = 4; rows[2].vals[0] = 10.0f;

  std::vector<int32_t> acc_nodes;
  int32_t bonus = -1;
  const int rel_n = axd::spec::verify_relaxed_from_topk20(
      tw, rows, 0.30, 8,
      [](int32_t t) { return t == 7; },
      [](int32_t t) { return t == 7; },
      acc_nodes, bonus);
  AXD_EXPECT(rel_n == 1 && acc_nodes.size() == 2 && acc_nodes[1] == 1 && bonus == 7,
             "verify_relaxed_from_topk20 accepts node 1 via R=0.30 and refuses to override protected EOS argmax 7");

  // 4) JsonSchemaGrammar::forced_tokens (Lossless Grammar Jump-Forward)
  axd::tok::VocabConfig v;
  v.model = "gpt2";
  v.tokens = {"<eos>", "{", "}", "\"", ":", "name", "\"name\":", "true", "tr", "ue", "x"};
  v.scores.assign(v.tokens.size(), -1.0f);
  v.types = {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  v.eos_id = 0;
  axd::tok::Tokenizer tok(v);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  const std::string schema = R"({"type":"object","properties":{"name":{"type":"boolean"}},"required":["name"],"additionalProperties":false})";
  axd::spec::JsonSchemaGrammar g(schema, trie, {0});
  auto st = g.start_state();
  st = g.advance(st, 1);  // '{'
  const auto jf = g.forced_tokens(st, 4);
  AXD_EXPECT(!jf.empty() && jf[0] == 6, "forced_tokens jumps mandatory literal '\"name\":' in 1 token");

  // 5) ProseState: Korean markdown prose stays prose()==true while Korean JSON is prose()==false!
  axd::tok::VocabConfig kv;
  kv.model = "spm";
  kv.tokens = {"<eos>", "해시", "맵은", "키를", "값에", "연결하는", "자료구조", "입니다.", "\n\n", "###", ":", "`", "{", "}", "\""};
  kv.scores.assign(kv.tokens.size(), -1.0f);
  kv.types.assign(kv.tokens.size(), 1);
  kv.types[0] = 3;
  axd::tok::Tokenizer ktok(kv);
  auto ptab = axd::spec::ProseTable::from_tokenizer(ktok);
  axd::spec::ProseState ps_ko(ptab);
  // Push 20 tokens of Korean markdown prose including headings, paragraph breaks, and colon:
  for (int i = 0; i < 3; ++i) {
    ps_ko.push(1); ps_ko.push(2); ps_ko.push(3); ps_ko.push(4); ps_ko.push(5); ps_ko.push(6); ps_ko.push(7);
  }
  ps_ko.push(8); ps_ko.push(9); ps_ko.push(10); ps_ko.push(8);
  AXD_EXPECT(ps_ko.prose(), "ProseState recognizes Korean markdown prose with Hangul wcwidth=2 weighting");
  axd::spec::ProseState ps_json(ptab);
  ps_json.push(12); ps_json.push(14); ps_json.push(1); ps_json.push(14); ps_json.push(10);
  AXD_EXPECT(!ps_json.prose(), "ProseState rejects Korean JSON immediately via brace_depth");

  std::printf(" [PASS] AdaptiveRelaxState + TokenRecyclingCache + Top20 verify_relaxed + Grammar Jump-Forward + KO ProseState\n");
}

void test_v083_ddtree_pairwise_and_temp_unbiasedness() {
  std::printf("Test: v0.8.3 Pairwise-Selector DDTree + T>0 Unbiasedness & High-Entropy Gain...\n");

  // 1) Best-First topology, pairwise compat override, stop-token exclusion & invariant check:
  {
    axd::spec::DFlashProposal prop{};
    prop.n_draft = 3;
    axd::spec::DFlashDdTreeCandidates dd{};
    dd.depth = 3;
    dd.top_k = 3;
    dd.has_compat = 1;
    // Depth 0: tok 10 (u=-0.2), tok 11 (u=-0.5), tok 99 (EOS stop, u=5.0 -> MUST be excluded!)
    // Depth 1: tok 20 (u=-0.1), tok 21 (u=-0.3), tok 22 (u=-1.2)
    // Depth 2: tok 30 (u=-0.1), tok 31 (u=-0.2), tok 32 (u=-0.9)
    const int32_t ids[9] = {10, 11, 99, 20, 21, 22, 30, 31, 32};
    const float un[9] = {-0.2f, -0.5f, 5.0f, -0.1f, -0.3f, -1.2f, -0.1f, -0.2f, -0.9f};
    for (int i = 0; i < 9; ++i) {
      dd.cand_ids[i] = ids[i];
      dd.cand_unary[i] = un[i];
    }
    dd.row_mass[0] = 0.95f;
    dd.row_mass[1] = 0.92f;
    dd.row_mass[2] = 0.90f;
    // Compat stride = top_k + 1 = 4. Boost root->tok 11 by +3.0 so tok 11 beats tok 10!
    // Boost (parent=tok 11 [p=1]) -> tok 21 [c=1] at depth 1 by +2.5!
    const int stride = dd.top_k + 1;
    dd.compat[(0 * stride + dd.top_k) * dd.top_k + 1] = 3.0f;  // d=0, parent=root -> child=tok 11
    dd.compat[(1 * stride + 1) * dd.top_k + 1] = 2.5f;         // d=1, parent=tok 11 -> child=tok 21

    axd::spec::DFlashTreeBuildInput tbi;
    tbi.cur_tok = 7;
    tbi.win_budget = 16;
    tbi.greedy = true;
    tbi.ddtree = &dd;
    tbi.dms = 2.0;

    axd::engine::TreeWindow tree;
    std::vector<axd::spec::JsonGrammarState> gstates;
    std::vector<int32_t> stoch;
    int prim_len = 0, er_leaf = -1, er_step = -1;
    axd::spec::build_dflash_verification_tree(
        prop, tbi, [](int32_t t) { return t == 99; },
        [](int) { return 22.0; },
        tree, gstates, stoch, prim_len, er_leaf, er_step);

    AXD_EXPECT(tree.tokens.size() == 16 && tree.tokens[0] == 7 && tree.parent[0] == -1,
               "DDTree fills requested M=16 bucket starting at root");
    AXD_EXPECT(tree.tokens[1] == 11 && tree.parent[1] == 0,
               "DDTree pairwise compat promotes tok 11 over tok 10 at root");
    AXD_EXPECT(tree.tokens[2] == 21 && tree.parent[2] == 1,
               "DDTree pairwise compat promotes tok 21 under parent tok 11 at depth 2");
    bool has_stop = false;
    bool topo_ok = true;
    for (size_t i = 1; i < tree.tokens.size(); ++i) {
      if (tree.tokens[i] == 99) has_stop = true;
      if (tree.parent[i] < 0 || tree.parent[i] >= static_cast<int32_t>(i)) topo_ok = false;
      if (stoch[i] != -1) topo_ok = false;
    }
    AXD_EXPECT(!has_stop && topo_ok, "DDTree excludes stop tokens, keeps topological order & deterministic node_stoch=-1");
  }

  // 2) T=0.7 Multi-Branch M=16 DDTree Lossless Unbiasedness (120,000 Monte-Carlo trials) + E[tau] > linear chain:
  {
    constexpr int V = 6;
    constexpr float temp = 0.7f;
    const float root_logits[V] = {1.1f, 0.9f, 0.7f, 0.4f, 0.1f, -0.5f};
    const float child_logits[V] = {0.8f, 1.0f, 0.6f, 0.3f, 0.0f, -0.4f};
    auto exact_probs = [&](const float* lg) {
      std::array<double, V> p{};
      double mx = -1e30;
      for (int i = 0; i < V; ++i) mx = std::max<double>(mx, lg[i] / temp);
      double sum = 0.0;
      for (int i = 0; i < V; ++i) {
        p[static_cast<size_t>(i)] = std::exp(lg[i] / temp - mx);
        sum += p[static_cast<size_t>(i)];
      }
      for (int i = 0; i < V; ++i) p[static_cast<size_t>(i)] /= sum;
      return p;
    };
    const auto true_p0 = exact_probs(root_logits);
    const auto true_p1 = exact_probs(child_logits);

    axd::spec::DFlashProposal prop{};
    prop.n_draft = 4;
    axd::spec::DFlashDdTreeCandidates dd{};
    dd.depth = 4;
    dd.top_k = 4;
    dd.has_compat = 0;
    for (int d = 0; d < 4; ++d) {
      dd.row_mass[d] = 0.92f;
      for (int k = 0; k < 4; ++k) {
        dd.cand_ids[d * 4 + k] = k;
        dd.cand_unary[d * 4 + k] = 1.0f - 0.25f * static_cast<float>(k);
      }
    }

    axd::spec::DFlashTreeBuildInput tbi;
    tbi.cur_tok = 5;
    tbi.win_budget = 16;
    tbi.greedy = false;
    tbi.temperature = temp;
    tbi.ddtree = &dd;
    tbi.dms = 2.0;

    axd::engine::TreeWindow tree;
    std::vector<axd::spec::JsonGrammarState> gstates;
    std::vector<int32_t> stoch;
    int prim_len = 0, er_leaf = -1, er_step = -1;
    axd::spec::build_dflash_verification_tree(
        prop, tbi, [](int32_t) { return false; },
        [](int) { return 22.0; },
        tree, gstates, stoch, prim_len, er_leaf, er_step);

    const int M = static_cast<int>(tree.tokens.size());
    AXD_EXPECT(M == 16, "DDTree T=0.7 builds full M=16 multi-branch tree");
    int root_children = 0;
    for (int i = 1; i < M; ++i) {
      if (tree.parent[static_cast<size_t>(i)] == 0) ++root_children;
    }
    AXD_EXPECT(root_children >= 3, "DDTree T=0.7 fans out >= 3 children at root on high-entropy logits");

    std::vector<float> all_logits(static_cast<size_t>(M) * V);
    for (int m = 0; m < M; ++m) {
      const float* src = (m == 0) ? root_logits : child_logits;
      std::memcpy(all_logits.data() + static_cast<size_t>(m) * V, src, V * sizeof(float));
    }

    std::mt19937_64 rng(20261223ULL);
    constexpr int kTrials = 120000;
    std::array<int, V> cnt0{};
    std::array<int, V> cnt1_given_tok1{};
    int hit_tok1 = 0;
    int64_t total_tau = 0;
    std::vector<int32_t> acc;
    for (int t = 0; t < kTrials; ++t) {
      int32_t bonus = -1;
      axd::spec::verify_specinfer_tree_sample(
          tree, all_logits.data(), V, temp, stoch.data(),
          nullptr, nullptr, 0, nullptr, er_leaf, er_step, 15,
          [](int32_t) { return false; }, rng, acc, bonus);
      total_tau += static_cast<int64_t>(acc.size());
      const int32_t y0 = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
      if (y0 >= 0 && y0 < V) ++cnt0[static_cast<size_t>(y0)];
      if (y0 == 1 && acc.size() >= 2) {
        ++hit_tok1;
        const int32_t y1 = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
        if (y1 >= 0 && y1 < V) ++cnt1_given_tok1[static_cast<size_t>(y1)];
      }
    }

    double max_err0 = 0.0, max_err1 = 0.0;
    for (int i = 0; i < V; ++i) {
      const double e0 = std::fabs(static_cast<double>(cnt0[static_cast<size_t>(i)]) / kTrials - true_p0[static_cast<size_t>(i)]);
      max_err0 = std::max(max_err0, e0);
      if (hit_tok1 > 0) {
        const double e1 = std::fabs(static_cast<double>(cnt1_given_tok1[static_cast<size_t>(i)]) / hit_tok1 - true_p1[static_cast<size_t>(i)]);
        max_err1 = std::max(max_err1, e1);
      }
    }
    const double mean_tau = static_cast<double>(total_tau) / kTrials;
    AXD_EXPECT(max_err0 < 0.006 && max_err1 < 0.012 && mean_tau > 2.30,
               "DDTree T=0.7 multi-branch tree preserves exact target distribution & beats chain E[tau]");
    std::printf(" [PASS] v0.8.3 DDTree T=0.7 Lossless Unbiasedness (120K trials: max_err0=%.4f max_err1=%.4f E[tau]=%.2f root_br=%d)\n",
                max_err0, max_err1, mean_tau, root_children);
  }

  // 3) DDTree UMiss Rescue via SuffixTreeDrafter when row_mass < 0.97 (100% deterministic & stop-safe)
  {
    axd::spec::SuffixTreeDrafter sfx;
    const std::vector<int32_t> hist = {10, 20, 30, 999, 40, 20};
    sfx.reset(hist);  // `cur_tok = 30` matches 2-gram `(20, 30) -> 999`!

    axd::spec::DFlashProposal prop{};
    prop.n_draft = 4;
    axd::spec::DFlashDdTreeCandidates dd{};
    dd.depth = 4;
    dd.top_k = 4;
    dd.has_compat = 0;
    for (int d = 0; d < 4; ++d) {
      dd.row_mass[d] = 0.70f;  // 30% mass outside top-K -> triggers UMiss rescue!
      for (int k = 0; k < 4; ++k) {
        dd.cand_ids[d * 4 + k] = 100 + d * 10 + k;  // 999 NOT in top-K
        dd.cand_unary[d * 4 + k] = 3.0f - 0.6f * static_cast<float>(k);
      }
    }

    axd::spec::DFlashTreeBuildInput tbi;
    tbi.cur_tok = 30;
    tbi.win_budget = 16;
    tbi.greedy = true;
    tbi.suffix_drafter = &sfx;
    tbi.ddtree = &dd;
    tbi.dms = 2.0;

    axd::engine::TreeWindow tree;
    std::vector<axd::spec::JsonGrammarState> gstates;
    std::vector<int32_t> stoch;
    int prim_len = 0, er_leaf = -1, er_step = -1;
    axd::spec::build_dflash_verification_tree(
        prop, tbi, [](int32_t tk) { return tk == 888; },
        [](int) { return 22.0; },
        tree, gstates, stoch, prim_len, er_leaf, er_step);
    bool rescued_999 = false;
    for (size_t i = 1; i < tree.tokens.size(); ++i) {
      if (tree.parent[i] == 0 && tree.tokens[i] == 999) rescued_999 = true;
    }
    AXD_EXPECT(rescued_999, "DDTree rescues UMiss token 999 at root from SuffixTreeDrafter when row_mass < 0.97");

    // Stop token must NEVER be injected via UMiss rescue
    axd::spec::build_dflash_verification_tree(
        prop, tbi, [](int32_t tk) { return tk == 999; },
        [](int) { return 22.0; },
        tree, gstates, stoch, prim_len, er_leaf, er_step);
    bool leaked_stop = false;
    for (size_t i = 1; i < tree.tokens.size(); ++i) {
      if (tree.tokens[i] == 999) leaked_stop = true;
    }
    AXD_EXPECT(!leaked_stop, "DDTree UMiss rescue excludes stop tokens");
    std::printf(" [PASS] v0.8.3 DDTree UMiss Suffix Rescue + Stop-Token Guard\n");
  }
}
#endif

void test_vision_preprocessing_and_geometry() {
  // 1) smart_resize_muse aspect-preserving grid under token cap
  const auto [rh1, rw1] = axd::vision::smart_resize_muse(480, 640, 28, 4096);
  AXD_EXPECT((rh1 % 28) == 0 && (rw1 % 28) == 0, "smart_resize outputs multiples of patch*merge (28)");
  AXD_EXPECT((rh1 / 28) * (rw1 / 28) <= 4096, "smart_resize respects max_image_tokens");
  AXD_EXPECT(std::abs(static_cast<double>(rh1) / rw1 - 480.0 / 640.0) < 0.06, "smart_resize preserves 4:3 aspect ratio");

  const auto [rh2, rw2] = axd::vision::smart_resize_muse(4000, 4000, 28, 4096);
  AXD_EXPECT(rh2 == 1792 && rw2 == 1792, "smart_resize caps 4000x4000 to 64x64 merged tokens (1792x1792)");

  // 2) base64 decode
  const auto dec = axd::vision::base64_decode("SGVsbG8h");
  AXD_EXPECT(dec.size() == 6 && std::memcmp(dec.data(), "Hello!", 6) == 0, "base64_decode decodes ASCII cleanly");

  // 3) preprocess_muse_image (T, C, P, P) temporal duplication & [-1, 1] normalization
  axd::vision::RgbImage img;
  img.width = 56;
  img.height = 28;
  img.rgb.resize(static_cast<size_t>(img.width * img.height * 3));
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      const size_t i = static_cast<size_t>(y * img.width + x) * 3u;
      img.rgb[i + 0] = 255;  // R -> +1.0
      img.rgb[i + 1] = 0;    // G -> -1.0
      img.rgb[i + 2] = 128;  // B -> ~0.00392
    }
  }
  const auto prep = axd::vision::preprocess_muse_image(img, 14, 2, 2, 4096);
  AXD_EXPECT(prep.grid_h == 2 && prep.grid_w == 4 && prep.num_patches == 8 && prep.num_merged_tokens == 2,
             "preprocess_muse_image computes exact non-square patch/merged grid");
  AXD_EXPECT(prep.patch_dim == 1176 && prep.pixel_values.size() == 8u * 1176u, "patch_dim == 1176");
  // Verify (t=0, c=0) == +1.0, (t=0, c=1) == -1.0, and t=1 duplicates t=0 identically:
  AXD_EXPECT(std::abs(prep.pixel_values[0] - 1.0f) < 1e-4f, "patch (t=0, c=0) R=+1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[196] - (-1.0f)) < 1e-4f, "patch (t=0, c=1) G=-1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[588 + 0] - 1.0f) < 1e-4f && std::abs(prep.pixel_values[588 + 196] - (-1.0f)) < 1e-4f,
             "patch layout is (T, C, P, P) with temporal duplication");

  // 4) Non-square multi-window geometry (grid_h=34, grid_w=66 -> 2x3 = 6 windows)
  const auto geo = axd::vision::build_muse_vision_geometry(34, 66, 32, 14, 2, 96, 10000.0f);
  const int N = 34 * 66;
  AXD_EXPECT(geo.num_patches == N && geo.num_merged_tokens == N / 4, "geometry counts match");
  AXD_EXPECT(geo.cu_window_seqlens.size() == 7 && geo.cu_window_seqlens.back() == N,
             "34x66 grid splits into 2x3=6 windows covering all N patches");
  bool inv_ok = true;
  for (int i = 0; i < N; ++i) {
    if (geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] != i) {
      inv_ok = false;
      break;
    }
  }
  AXD_EXPECT(inv_ok, "reverse_window_index is exact inverse of window_index");
  // Verify 2D Axial RoPE recomposition symmetry: cos[0..47] == cos[48..95] and sin[0..47] == sin[48..95]
  bool rope_ok = true;
  for (int d = 0; d < 48; ++d) {
    if (std::abs(geo.rope_cos[static_cast<size_t>(d)] - geo.rope_cos[static_cast<size_t>(48 + d)]) > 1e-6f ||
        std::abs(geo.rope_sin[static_cast<size_t>(d)] - geo.rope_sin[static_cast<size_t>(48 + d)]) > 1e-6f) {
      rope_ok = false;
      break;
    }
  }
  AXD_EXPECT(rope_ok, "2D axial RoPE halves are identical for rotate_half");

  // 5) Sentinel-safe Muse chat template preserves real image placeholder while escaping user '<|'
  axd::server::ChatMessage vm_msg;
  vm_msg.role = "user";
  vm_msg.content = std::string(axd::server::kImagePlaceholderSentinel) + "What is <|patch|> in this photo?";
  vm_msg.images = {"a.png"};
  std::vector<axd::server::ChatMessage> vm = {vm_msg};
  const std::string fmt = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, vm, false, "none");
  AXD_EXPECT(fmt.find("<|message|><|patch|>What is < |patch|> in this photo?") != std::string::npos,
             "Real image sentinel emits <|patch|> while user-typed <|patch|> is safely escaped");
  std::printf(" [PASS] Vision Image Preprocessing, Lanczos-3, Non-Square Window/RoPE Geometry & Sentinel Safety\n");
}

void test_dflash_shared_act_state() {
  using namespace axd::spec;
  const uint32_t t_fitq = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  const uint32_t t_vtq = static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  const uint32_t t_f16 = static_cast<uint32_t>(vx::GgmlType::F16);

  DFlashSharedActState st;
  // 1) FITQ -> FITQ with WMMA reuses FitqRot128 without redundant quantization
  const auto p1 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p1.run_quant_act && !p1.quant_vtq_r64 && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ WMMA prepares FitqRot128");
  const auto p2 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(!p2.run_quant_act && !p2.run_cast_raw_f16, "Second FITQ WMMA reuses FitqRot128");
  // 2) Switching to VTQ triggers VtqRot64 conversion, and F16 triggers RawF16 cast
  const auto p3 = plan_dflash_shared_act(t_vtq, true, true, true, st);
  AXD_EXPECT(p3.run_quant_act && p3.quant_vtq_r64 && st.f16 == DFlashActF16Kind::VtqRot64,
             "VTQ switches shared buffer to VtqRot64");
  const auto p4 = plan_dflash_shared_act(t_f16, true, true, true, st);
  AXD_EXPECT(p4.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
             "F16 switches shared buffer to RawF16");
  // 3) Returning to FITQ after F16 re-converts rather than reading stale RawF16!
  const auto p5 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p5.run_quant_act && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ after F16 refreshes FitqRot128 cleanly");
  // 4) Ada sm_89 mixed transitions: AdaPair VTQ -> legacy QP M=1 -> NVFP4 -> legacy QP M=1 -> legacy QP M=16 -> AdaPair
  const uint32_t t_nvfp4 = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  DFlashSharedActState st_ada;
  const auto a1 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/true, /*M=*/16);
  AXD_EXPECT(a1.run_quant_act && a1.quant_vtq_r64 && a1.quant_allow_adapair &&
                 st_ada.xq == DFlashActXqKind::VtqAdaPair && st_ada.f16 == DFlashActF16Kind::None,
             "AdaPair VTQ populates VtqAdaPair in d_xq");
  const auto a2 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a2.run_quant_act && a2.quant_vtq_r64 && !a2.quant_allow_adapair &&
                 st_ada.f16 == DFlashActF16Kind::VtqRot64,
             "Legacy QP M=1 after AdaPair prepares VtqRot64");
  const auto a3 = plan_dflash_shared_act(t_nvfp4, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a3.run_cast_raw_f16 && st_ada.f16 == DFlashActF16Kind::RawF16,
             "NVFP4 marks shared FP16 buffer RawF16");
  const auto a4 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a4.run_quant_act && a4.quant_vtq_r64 && st_ada.f16 == DFlashActF16Kind::VtqRot64,
             "Legacy QP M=1 after NVFP4 refreshes VtqRot64 instead of consuming stale RawF16");
  const auto a5 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/16);
  AXD_EXPECT(a5.run_quant_act && !a5.quant_allow_adapair && st_ada.xq == DFlashActXqKind::VtqQp,
             "Legacy QP M=16 refreshes d_xq from VtqAdaPair to VtqQp");
  const auto a6 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/true, /*M=*/16);
  AXD_EXPECT(a6.run_quant_act && a6.quant_allow_adapair && st_ada.xq == DFlashActXqKind::VtqAdaPair,
             "Switching back to AdaPair refreshes d_xq from VtqQp to VtqAdaPair");
  std::printf(" [PASS] DFlash Mixed-Precision Shared Activation State Machine (FITQ/VTQ/AdaPair/NVFP4/F16)\n");
}

void test_v051_planner_wddm_and_ampere() {
  const auto muse_fitq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  const auto muse_vtq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4));

  // 1) WDDM single-deduction check on RTX 3060 12GB and RTX 3090 24GB
  auto hw_3060 = axd::plan::make_preset_card("rtx3060-12g");
  hw_3060.is_wddm = true;
  auto hw_3090 = axd::plan::make_preset_card("rtx3090-24g");
  hw_3090.is_wddm = true;

  axd::plan::PlanOptions po;
  po.max_context = 32768;
  po.spec_window_m = 16;
  po.drafter_vram_bytes = 1459ull * 1024 * 1024;  // 5L SWA fixed DFlash-2 reserve
  const auto sp3090 = axd::plan::build_split_plan(muse_fitq, hw_3090, po);
  AXD_EXPECT(sp3090.usable_vram_budget == hw_3090.vram_free_bytes - po.wddm_margin_bytes,
             "WDDM usable_vram_budget applies a single margin deduction (no double-deduction)");
  AXD_EXPECT(sp3090.ffn_vram_ratio == 1.0 && sp3090.host_pinned_dma_bytes == 0 && sp3090.host_avx2_ram_bytes == 0,
             "RTX 3090 24GB WDDM + Muse-30B FITQ + DFlash-2 + 32K KV stays 100% Full-VRAM");

  // 1b) Explicit --vram-margin-mb MUST be honored on Linux (non-WDDM) instead of silently ignored
  auto hw_linux = axd::plan::make_preset_card("rtx3090-24g");
  hw_linux.is_wddm = false;
  axd::plan::PlanOptions po_linux_def = po;
  po_linux_def.wddm_margin_bytes = 6ull * 1024 * 1024 * 1024;
  po_linux_def.vram_margin_explicit = false;
  const auto sp_linux_def = axd::plan::build_split_plan(muse_fitq, hw_linux, po_linux_def);
  AXD_EXPECT(sp_linux_def.usable_vram_budget == hw_linux.vram_free_bytes - (256ull * 1024 * 1024),
             "Linux default usable_vram_budget keeps 256 MiB safety margin when margin is not explicit");
  axd::plan::PlanOptions po_linux_exp = po_linux_def;
  po_linux_exp.vram_margin_explicit = true;
  const auto sp_linux_exp = axd::plan::build_split_plan(muse_fitq, hw_linux, po_linux_exp);
  AXD_EXPECT(sp_linux_exp.usable_vram_budget == hw_linux.vram_free_bytes - po_linux_exp.wddm_margin_bytes,
             "Linux usable_vram_budget honors explicit --vram-margin-mb override");

  // 2) Vision VRAM reservation directly increases workspace_vram_bytes by exact vision_vram_bytes
  axd::plan::PlanOptions po_vis = po;
  po_vis.drafter_vram_bytes = 0;
  po_vis.spec_window_m = 1;
  const auto sp_base = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  po_vis.vision_vram_bytes = 1200ull * 1024 * 1024;
  const auto sp_vis = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  AXD_EXPECT(sp_vis.workspace_vram_bytes == sp_base.workspace_vram_bytes + po_vis.vision_vram_bytes &&
                 sp_vis.total_vram_used_bytes <= sp_vis.usable_vram_budget,
             "vision_vram_bytes increases workspace_vram_bytes by exact reserve inside WDDM budget");

  // 3) Non-FITQ (VTQ) offloaded model must NEVER allocate CPU AVX2 offload or GeGLU router
  axd::plan::PlanOptions po_spill;
  po_spill.max_context = 32768;
  po_spill.spec_window_m = 16;
  po_spill.drafter_vram_bytes = 1459ull * 1024 * 1024;
  po_spill.cpu_geglu_skip_ratio = 0.60;
  const auto sp_vtq_spill = axd::plan::build_split_plan(muse_vtq, hw_3060, po_spill);
  AXD_EXPECT(sp_vtq_spill.host_avx2_ram_bytes == 0 && sp_vtq_spill.vram_cpu_gate_router_bytes == 0,
             "Non-FITQ spill disables scalar CPU AVX2 offload & GeGLU gate router, routing offload to PCIe DMA only");
  AXD_EXPECT(sp_vtq_spill.host_pinned_dma_bytes > 0, "Non-FITQ spill routes overflow FFN slices to PCIe DMA");

  // 4) Non-multiple-of-128 n_ff is handled cleanly via atomic unsplit placement (never silently mis-slicing)
  auto bad_spec = muse_fitq;
  bad_spec.layers[0].n_ff = 1000;
  const auto pl_odd_nff = axd::plan::build_split_plan(bad_spec, hw_3090, po);
  const auto& lp0 = pl_odd_nff.layers[0];
  const int nz_parts = (lp0.vram_neurons() > 0 ? 1 : 0) + (lp0.dma_neurons() > 0 ? 1 : 0) + (lp0.cpu_neurons() > 0 ? 1 : 0);
  AXD_EXPECT(pl_odd_nff.layers.size() == bad_spec.layers.size() &&
                 lp0.vram_neurons_override >= 0 && nz_parts == 1 &&
                 (lp0.vram_neurons() + lp0.dma_neurons() + lp0.cpu_neurons()) == 1000,
             "build_split_plan handles non-128 n_ff atomically without mis-slicing");

  std::printf(" [PASS] v0.5.1 WDDM Single-Deduction Planner, Vision Reserve, Non-FITQ Spill & Alignment Guard\n");
}

void test_v051_muse_tool_calling_and_multiseq_parser() {
  // 1) Official Muse-Glimmer 1.5 chat template with tools, tool_choice, assistant tool_calls, and role="tool"
  axd::server::ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get current weather for a city";
  weather_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "days": {"type": "integer"},
      "precise": {"type": "boolean"},
      "ratio": {"type": "number"},
      "zip_code": {"type": "string"},
      "tags": {"type": "array", "items": {"type": "string"}},
      "meta": {"type": "object"},
      "note": {"type": "null"}
    },
    "required": ["city"]
  })JSON");

  axd::server::ToolDef time_tool;
  time_tool.name = "get_time";
  time_tool.description = "Get current time in timezone";
  time_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"tz": {"type": "string"}},
    "required": ["tz"]
  })JSON");

  axd::server::ChatMessage u1;
  u1.role = "user";
  u1.content = "What is the weather in Seoul?";

  axd::server::ChatFormatOptions opts;
  opts.enable_thinking = false;
  opts.reasoning_effort = "none";
  opts.tools = {weather_tool, time_tool};
  opts.tool_choice = axd::server::ToolChoiceMode::Auto;

  axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
  const std::string p_auto = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts, &init_ch);
  AXD_EXPECT(p_auto.find("get_weather") != std::string::npos &&
                 p_auto.find("<atem:function_calls>") != std::string::npos,
             "Muse tool prompt injects tool declarations and official <atem:function_calls> format");
  AXD_EXPECT(p_auto.ends_with("<|start|>assistant") && init_ch == axd::server::MuseInitialChannel::Header,
             "Muse tool prompt ends with <|start|>assistant (NEVER to=user) and sets MuseInitialChannel::Header");

  auto opts_named = opts;
  opts_named.tool_choice = axd::server::ToolChoiceMode::Named;
  opts_named.forced_tool_name = "get_weather";
  const std::string p_named = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts_named, &init_ch);
  AXD_EXPECT(p_named.ends_with("<|start|>assistant to=get_weather<|message|>") &&
                 init_ch == axd::server::MuseInitialChannel::Tool,
             "Named tool_choice forces <|start|>assistant to=get_weather<|message|> and MuseInitialChannel::Tool");

  axd::server::ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I should query Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"city":"Seoul","days":3})"}};

  axd::server::ChatMessage t1;
  t1.role = "tool";
  t1.tool_call_id = "call_1";
  t1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_rt = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1, a1, t1}, opts, &init_ch);
  AXD_EXPECT(p_rt.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">") != std::string::npos,
             "Assistant tool_calls serialize to official <|start|>assistant to=<name><|message|><atem:function_calls>\\n<atem:invoke>");
  AXD_EXPECT(p_rt.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 22, \"condition\": \"sunny\"}\n</tool_output><|eot|>") != std::string::npos,
             "role=tool resolves tool name via tool_call_id and formats per official chat_template.jinja");

  // 2) parse_atem_function_calls
  const std::string atem_xml =
      "<atem:function_calls>"
      "<atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">Seoul\n  Line 2</atem:parameter>"
      "<atem:parameter name=\"days\">3</atem:parameter>"
      "<atem:parameter name=\"precise\">true</atem:parameter>"
      "<atem:parameter name=\"ratio\">0.75</atem:parameter>"
      "<atem:parameter name=\"zip_code\">01234</atem:parameter>"
      "<atem:parameter name=\"tags\">[\"korea\", \"capital\"]</atem:parameter>"
      "<atem:parameter name=\"meta\">{\"unit\":\"C\"}</atem:parameter>"
      "<atem:parameter name=\"note\">null</atem:parameter>"
      "</atem:invoke>"
      "</atem:function_calls>";
  const auto parsed_calls = axd::server::parse_atem_function_calls(atem_xml, {weather_tool});
  AXD_EXPECT(parsed_calls.size() == 1 && parsed_calls[0].name == "get_weather", "Parsed 1 ATEM tool call");
  if (!parsed_calls.empty()) {
    const auto args = axd::server::JsonValue::parse(parsed_calls[0].arguments);
    AXD_EXPECT(args.find("city")->as_string() == "Seoul\n  Line 2", "Multiline string preserves internal newlines/whitespace");
    AXD_EXPECT(args.find("days")->is_number() && args.find("days")->as_int64() == 3, "Integer schema parameter coerced to JSON number");
    AXD_EXPECT(args.find("precise")->is_bool() && args.find("precise")->as_bool() == true, "Boolean schema parameter coerced to JSON bool");
    AXD_EXPECT(args.find("ratio")->is_number() && std::fabs(args.find("ratio")->as_double() - 0.75) < 1e-6, "Number schema parameter coerced");
    AXD_EXPECT(args.find("zip_code")->is_string() && args.find("zip_code")->as_string() == "01234", "Leading-zero string preserved as string");
    AXD_EXPECT(args.find("tags")->is_array() && args.find("tags")->arr.size() == 2, "Array schema parameter parsed as JSON array");
    AXD_EXPECT(args.find("meta")->is_object() && args.find("meta")->find("unit")->as_string() == "C", "Object schema parameter parsed as JSON object");
    AXD_EXPECT(args.find("note")->is_null(), "Null schema parameter coerced to JSON null");
  }
  const auto ent_calls = axd::server::parse_atem_function_calls(
      "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"a&amp;b\">A & B <1></atem:parameter></atem:invoke></atem:function_calls>",
      {weather_tool});
  AXD_EXPECT(ent_calls.size() == 1 &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b") != nullptr &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b")->as_string() == "A & B <1>",
             "ATEM XML attribute entity unescaping & raw parameter body preservation work");
  const auto raw_json_calls = axd::server::parse_atem_function_calls(R"({"city":"Busan","days":2})", {weather_tool}, "get_weather");
  AXD_EXPECT(raw_json_calls.size() == 1 && raw_json_calls[0].name == "get_weather" &&
                 axd::server::JsonValue::parse(raw_json_calls[0].arguments).find("city")->as_string() == "Busan",
             "Raw JSON fallback inside to=<tool> produces valid ToolCall");

  // 3) Multi-segment MuseOutputStreamParser
  axd::tok::VocabConfig vc;
  vc.model = "gpt2";
  vc.tokens = {
      "<|end_of_text|>", "<|start|>", "<|eom|>", "<|message|>",
      "assistant", " to=self", " to=user", " to=commentary", " to=get_weather", " to=get_time",
      "Thought1", "Thought2", "FinalAnswer", "PlanNote",
      "<atem:function_calls>", "<atem:invoke name=\"get_weather\">",
      "<atem:parameter name=\"city\">Seoul</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
      "<atem:invoke name=\"get_time\">", "<atem:parameter name=\"tz\">Asia/Seoul</atem:parameter>",
      "Hello ", " done."
  };
  vc.types.assign(vc.tokens.size(), 1);
  vc.types[0] = 3; vc.types[1] = 3; vc.types[2] = 3; vc.types[3] = 3;
  vc.bos_id = -1;
  vc.eos_id = 0;
  vc.add_bos = false;
  axd::tok::Tokenizer tok(vc);
  const int32_t id_start = 1, id_eom = 2, id_msg = 3;

  // Simulate byte fallback at every possible token limit inside a character.
  {
    axd::tok::VocabConfig bytes;
    bytes.model = "llama";
    bytes.tokens = {"<eos>", "A", "<0xC3>", "<0xA9>", "<0xED>", "<0x95>", "<0x9C>",
                    "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "<0xEF>", "<0xBF>", "<0xBD>"};
    bytes.types.assign(bytes.tokens.size(), 6);
    bytes.types[0] = 3;
    bytes.types[1] = 1;
    bytes.scores.assign(bytes.tokens.size(), 0.f);
    bytes.bos_id = -1;
    bytes.eos_id = 0;
    bytes.add_bos = false;
    axd::tok::Tokenizer byte_tok(bytes);
    auto check_cuts = [&](int first, const std::string& utf8) {
      for (size_t cut = 1; cut <= utf8.size(); ++cut) {
        axd::server::MuseOutputStreamParser parser(
            byte_tok, -1, -1, -1, axd::server::MuseInitialChannel::User, "", {}, false);
        axd::server::Gemma4OutputStreamParser gemma(&byte_tok);
        axd::tok::StreamDecoder dec(byte_tok);
        std::string content, gemma_content, text;
        axd::server::MuseParsedChunk chunk;
        auto push = [&](int id) {
          parser.push_token(id, chunk);
          content += chunk.content_delta;
          gemma.push_token(id, chunk);
          gemma_content += chunk.content_delta;
          text += dec.push(id);
        };
        push(1);
        for (size_t i = 0; i < cut; ++i) push(first + static_cast<int>(i));
        parser.finish(chunk, /*truncated=*/true);
        content += chunk.content_delta;
        gemma.finish(chunk, /*truncated=*/true);
        gemma_content += chunk.content_delta;
        text += dec.flush(/*truncated=*/true);
        const std::string expected = cut == utf8.size() ? "A" + utf8 : "A";
        AXD_EXPECT(content == expected, "Muse length limit emits only complete UTF-8");
        AXD_EXPECT(gemma_content == expected, "Gemma length limit emits only complete UTF-8");
        AXD_EXPECT(text == expected, "Dense text length limit emits only complete UTF-8");
      }
    };
    check_cuts(2, "\xC3\xA9");
    check_cuts(4, "\xED\x95\x9C");
    check_cuts(7, "\xF0\x9F\x98\x80");
    check_cuts(11, "\xEF\xBF\xBD");  // A literal replacement character is valid text.
    axd::tok::StreamDecoder normal(byte_tok);
    AXD_EXPECT(normal.push(4).empty() && normal.flush() == "\xEF\xBF\xBD",
               "Normal flush still reports incomplete UTF-8");
    axd::server::StopSequenceFilter filter({"AB"});
    std::string emitted;
    filter.push(normal.push(1), emitted);
    normal.push(7);
    AXD_EXPECT(emitted.empty() && normal.flush(true).empty() && filter.flush() == "A" &&
                   normal.push(1) == "A", "Drop only the UTF-8 fragment, preserving held stop prefixes");
  }

  // Case A: Multi-segment to=self -> to=self -> to=user -> unexpected to=self -> to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Self, "", {weather_tool, time_tool}, false);
    const std::vector<int32_t> seq = {
        10,
        id_eom, id_start, 4, 5, id_msg, 11,
        id_eom, id_start, 4, 6, id_msg, 12,
        id_eom, id_start, 4, 5, id_msg, 10,
        id_eom, id_start, 4, 6, id_msg, 22
    };
    std::string all_r, all_c;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("Thought2") != std::string::npos,
               "Multi-segment parser captures all to=self reasoning segments");
    AXD_EXPECT(all_c.find("Thought1") == std::string::npos && all_c.find("Thought2") == std::string::npos &&
                   all_c.find("to=self") == std::string::npos && all_c.find("FinalAnswer") != std::string::npos &&
                   all_c.find(" done.") != std::string::npos,
               "ZERO reasoning or header tokens leak into content across multi-segment to=self/to=user transitions");
  }

  // Case B: Header -> to=self -> to=commentary -> parallel to=get_weather + to=get_time
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool, time_tool}, true);
    const std::vector<int32_t> seq = {
        5, id_msg, 10,
        id_eom, id_start, 4, 7, id_msg, 13,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 9, id_msg, 14, 19, 20, 17, 18
    };
    std::string all_r, all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("PlanNote") == std::string::npos,
               "Only private to=self routes to reasoning_delta (not user-visible to=commentary)");
    AXD_EXPECT(all_c.find("PlanNote") != std::string::npos && all_c.find("Thought1") == std::string::npos &&
                   all_c.find("<atem:") == std::string::npos,
               "User-visible to=commentary routes to content_delta with ZERO private reasoning or ATEM XML leak");
    AXD_EXPECT(all_tc.size() == 2 && all_tc[0].name == "get_weather" && all_tc[1].name == "get_time",
               "Parallel tool calls across separate <|eom|><|start|> segments parsed into 2 ToolCalls");
  }

  // Case C: Inline <atem:function_calls> inside to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::User, "", {weather_tool}, true);
    const std::vector<int32_t> seq = {21, 14, 15, 16, 17, 18, 22};
    std::string all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather", "Inline <atem:function_calls> inside to=user parsed into ToolCall");
    AXD_EXPECT(all_c.find("<atem:") == std::string::npos && all_c.find("Hello ") != std::string::npos,
               "Inline <atem:function_calls> held back cleanly without leaking XML into content");
  }

  // Case D: tool_choice enforcement (Mode::Discard when disabled, Named forced tool, parallel_tool_calls=false)
  {
    axd::server::MuseOutputStreamParser p_disabled(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool}, false);
    const std::vector<int32_t> seq = {8, id_msg, 14, 15, 16, 17, 18};
    std::string r, c;
    std::vector<axd::server::ToolCall> tcs;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      p_disabled.push_token(id, ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    p_disabled.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(tcs.empty() && c.empty() && r.empty(),
               "tools_enabled=false discards to=<tool> segments (empty tool_calls, content, AND reasoning_content)");

    axd::server::MuseOutputStreamParser parser_named(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "",
        {weather_tool, time_tool}, true, axd::server::ToolChoiceMode::Named, "get_weather", false);
    const std::vector<int32_t> seq2 = {
        9, id_msg, 14, 19, 20, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18
    };
    std::vector<axd::server::ToolCall> tcs2;
    for (int32_t id : seq2) {
      axd::server::MuseParsedChunk ch;
      parser_named.push_token(id, ch);
      tcs2.insert(tcs2.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin2;
    parser_named.finish(fin2);
    tcs2.insert(tcs2.end(), fin2.tool_calls.begin(), fin2.tool_calls.end());
    AXD_EXPECT(tcs2.size() == 1 && tcs2[0].name == "get_weather",
               "Named tool_choice + parallel_tool_calls=false enforces exact tool name and single-call cap");
  }

  // Case E: Truncated ATEM call must NEVER fabricate a completed ToolCall
  {
    const auto trunc1 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seo", {weather_tool});
    AXD_EXPECT(trunc1.empty(), "Truncated <atem:parameter> without closing tag yields 0 ToolCalls");
    const auto trunc2 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter>", {weather_tool});
    AXD_EXPECT(trunc2.empty(), "Truncated <atem:invoke> without </atem:invoke> yields 0 ToolCalls");

    axd::server::MuseOutputStreamParser p_trunc(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Tool, "get_weather", {weather_tool}, true);
    const std::vector<int32_t> seq_t = {14, 15, 16};
    std::vector<axd::server::ToolCall> tcs_t;
    for (int32_t id : seq_t) {
      axd::server::MuseParsedChunk ch;
      p_trunc.push_token(id, ch);
      tcs_t.insert(tcs_t.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin_t;
    p_trunc.finish(fin_t);
    tcs_t.insert(tcs_t.end(), fin_t.tool_calls.begin(), fin_t.tool_calls.end());
    AXD_EXPECT(tcs_t.empty(), "MuseOutputStreamParser::finish() discards truncated BodyTool invocation");
  }

  std::printf(" [PASS] v0.5.1 Muse-Glimmer 1.5 Tool Calling (ATEM XML, Coercion, Parallel, ToolChoice, Truncation) & 0%%-Leak Parser\n");
}

void test_v051_quant_and_ref_regression() {
  // 1) quantize_row_q8_0 uses FP16-rounded scale (tight reconstruction error)
  {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> src(64), dst(64);
    for (float& v : src) v = nd(rng);
    std::vector<uint8_t> q8(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::Q8_0), 64));
    vx::quant::quantize_row_q8_0(src.data(), 64, q8.data());
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_0), q8.data(), 64, dst.data());
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
    AXD_EXPECT(max_err < 0.05f, "quantize_row_q8_0 FP16-scale roundtrip error is tight");
  }

  // 2) VTQ canonical <-> Quadpair Super-Tile pack/unpack bit-exactness (with non-mult-8 tail) + dequant finiteness
  {
    std::mt19937 rng(7070);
    const int K = 256, nb = K / 128, M = 11;
    for (int vt : {vx::quant::vtq::kVTQ_T2, vx::quant::vtq::kVTQ_T2P5, vx::quant::vtq::kVTQ_T3,
                   vx::quant::vtq::kVTQ_T3P5, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T5}) {
      const size_t rb = vx::quant::row_bytes(static_cast<uint32_t>(vt), K);
      std::vector<uint8_t> src(static_cast<size_t>(M) * rb);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
      const int bb = vx::quant::vtq::block_bytes(vt);
      for (int r = 0; r < M; ++r) {
        for (int b = 0; b < nb; ++b) {
          src[r * rb + b * bb + 0] = 0x00u;
          src[r * rb + b * bb + 1] = 0x38u;
        }
      }
      std::vector<uint8_t> qp(src.size()), row_out(rb);
      vx::quant::vtq::pack_vtq_matrix_qp(vt, src.data(), static_cast<int64_t>(rb), qp.data(), M, nb);
      bool exact = true;
      for (int r = 0; r < M; ++r) {
        vx::quant::vtq::unpack_vtq_row_qp(vt, qp.data(), M, nb, r, row_out.data());
        if (std::memcmp(row_out.data(), src.data() + r * rb, rb) != 0) exact = false;
      }
      AXD_EXPECT(exact, "VTQ pack_vtq_matrix_qp + unpack_vtq_row_qp is bit-exact across all 6 tiers + tail");
      std::vector<float> dq(K);
      vx::quant::dequant_row(static_cast<uint32_t>(vt), src.data(), K, dq.data());
      bool all_fin = true;
      for (float v : dq) if (!std::isfinite(v)) all_fin = false;
      AXD_EXPECT(all_fin, "VTQ dequant_row produces 100% finite outputs");
    }
  }

  // 3) FITQ_T2 / FITQ_T3 CPU AVX2 kSafeFastU8 (int16 overflow regression test!)
  {
    const int H = 256, N_CPU = 128;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(H);
    for (float& v : fg) v = nd(rng);
    for (float& v : fu) v = nd(rng);
    for (float& v : fd) v = nd(rng);
    for (int i = 0; i < H; ++i) x[i] = (i & 1) ? 4.0f : -4.0f;

    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::FITQ_T2), static_cast<uint32_t>(vx::GgmlType::FITQ_T3)}) {
      const size_t rb_gu = vx::quant::row_bytes(tp, H);
      const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
      std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
      for (int r = 0; r < N_CPU; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
        vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
      }
      for (int r = 0; r < H; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
      }
      axd::kern::cpu::CpuFfnSlice sl{};
      sl.type = tp;
      sl.n_embd = H;
      sl.n_cpu = N_CPU;
      sl.rb_gu = rb_gu;
      sl.rb_down = rb_dn;
      sl.gate = qg.data();
      sl.up = qu.data();
      sl.down = qd.data();
      std::vector<float> y_fast(H, 0.0f), y_fp32(H, 0.0f);
      axd::kern::cpu::CpuFfnPool pool_fast(2, {}, false);
      axd::kern::cpu::CpuFfnPool pool_fp32(2, {}, true);
      pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fast.data(), H);
      pool_fp32.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fp32.data(), H);
      double sig = 0.0, err = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(y_fast[i]) - y_fp32[i];
        sig += static_cast<double>(y_fp32[i]) * y_fp32[i];
        err += d * d;
      }
      const double rel = std::sqrt(err / std::max(sig, 1e-12));
      AXD_EXPECT(rel < 0.03, "FITQ_T2/T3 AVX2 kSafeFastU8 matches exact FP32 with zero int16 saturation overflow");
    }
  }

  // 4) Synthetic Gemma4 reference model + GoldenCpuReference finite logits
  {
    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
    axd::ref::GoldenCpuReference ref(syn, 32, true);
    std::vector<float> logits(64, 0.0f);
    ref.forward_token(1, logits.data());
    bool all_fin = true;
    for (float v : logits) if (!std::isfinite(v)) all_fin = false;
    AXD_EXPECT(all_fin, "GoldenCpuReference INT8 KV forward_token produces finite logits");
  }

  std::printf(" [PASS] v0.5.1 Q8_0 FP16-Scale, VTQ-QP 6-Tier, FITQ AVX2 kSafeFastU8 & GoldenCpuRef\n");
}

void test_v051_tokenizer_and_json_schema_regression() {
  // 1) Tokenizer regressions
  {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {"<|eos|>", "<|unk|>", "<|unused|>", "<0x00>", "a", "b", "ab", "aa",
                 "\xC4\xA0", "0", "1"};
    vc.types = {axd::tok::kTokControl, axd::tok::kTokUnknown, axd::tok::kTokUnused, axd::tok::kTokNormal,
                1, 1, 1, 1, 1, 1, 1};
    vc.merges = {"a a", "a b"};
    vc.bos_id = -1;
    vc.eos_id = 0;
    vc.add_bos = false;
    axd::tok::Tokenizer tok(vc);
    AXD_EXPECT(tok.find_token_id("<|eos|>") == 0 && tok.find_token_id("missing_tok") == -1,
               "Tokenizer::find_token_id resolves exact token IDs");
    AXD_EXPECT(tok.is_special(0) && tok.is_special(1) && tok.is_special(2) && !tok.is_special(3),
               "kTokControl, kTokUnknown, and kTokUnused are all marked special");
    AXD_EXPECT(tok.token_to_bytes(3) == "<0x00>",
               "GPT-2 normal token '<0x00>' stays literal text instead of decaying to NUL byte");

    const std::string long_a(2000, 'a');
    const auto ids_long = tok.encode(long_a);
    AXD_EXPECT(ids_long.size() == 1000 && ids_long[0] == 7 && ids_long.back() == 7,
               "O(N log N) GPT-2 BPE merges 2000-byte piece cleanly into 1000 pairs");

    axd::tok::VocabConfig v_bad;
    v_bad.model = "llama";
    v_bad.tokens = {"<eos>", "<0xFF>", "A"};
    v_bad.scores = {0.0f, -1.0f, -1.0f};
    v_bad.types = {3, 6, 1};
    v_bad.bos_id = -1;
    v_bad.eos_id = 0;
    v_bad.add_bos = false;
    axd::tok::Tokenizer t_bad(v_bad);
    axd::tok::StreamDecoder sd(t_bad);
    const std::string s1 = sd.push(1);
    const std::string s2 = sd.push(2);
    AXD_EXPECT(s1 == "\xEF\xBF\xBD" && s2 == "A", "StreamDecoder emits U+FFFD for invalid UTF-8 byte without stalling");
  }

  // 2) JSON Schema Grammar v0.5.1 expansions & bug fixes
  static_assert(sizeof(axd::spec::JsonGrammarFrame) == 24, "JsonGrammarFrame packed size == 24");
  axd::tok::VocabConfig gv;
  gv.model = "llama";
  gv.tokens = {"<eos>", "{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "1", "0", "true", "false", "null"};
  gv.scores.assign(gv.tokens.size(), -1.0f);
  gv.types.assign(gv.tokens.size(), 1);
  gv.types[0] = 3;
  gv.bos_id = -1;
  gv.eos_id = 0;
  gv.add_bos = false;
  axd::tok::Tokenizer gtok(gv);
  auto trie = axd::spec::VocabByteTrie::build(gtok);

  {
    axd::spec::JsonSchemaGrammar g_obj(R"({"type":"object","additionalProperties":{"type":"integer"}})", trie, {0});
    const std::string key70(70, 'k');
    const std::string key128(128, 'm');
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key70 + "\": 42}"), "70-byte object key accepted (no 65B dead-end trap)");
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key128 + "\": 7}"), "128-byte object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\": 1}"), "Empty object key \"\" accepted when additionalProperties allowed");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\xEC\x84\x9C\xEC\x9A\xB8\": 9}"), "UTF-8 Hangul object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"a\\\"b\\u0041\": 3}"), "Escaped object key accepted");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"a\\z\": 3}"), "Invalid escape sequence in object key rejected");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"x\": \"not_an_int\"}"), "additionalProperties sub-schema enforces integer type");
  }

  {
    const char* adv_schema = R"JSON({
      "$defs": {
        "node": {
          "type": "object",
          "properties": {
            "kind": {"const": "leaf"},
            "code": {"enum": [1, 10]},
            "tag": {"enum": ["a", "ab"]},
            "label": {"type": ["string", "null"]},
            "payload": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]},
            "next": {"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
          },
          "required": ["kind", "code", "tag", "label", "payload"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/node"
    })JSON";
    axd::spec::JsonSchemaGrammar g_adv(adv_schema, trie, {0});
    AXD_EXPECT(g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{"kind":"leaf","code":10,"tag":"ab","label":"ok","payload":42,"next":null}})"),
               "const, enum ([1,10] & ['a','ab']), nullable type, anyOf/oneOf, and recursive $ref/$defs all validate");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"wrong","code":1,"tag":"a","label":null,"payload":true})"),
               "const rejects mismatched literal");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":2,"tag":"a","label":null,"payload":true})"),
               "enum rejects unlisted value");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":123,"payload":true})"),
               "nullable type:['string','null'] rejects integer");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":42})"),
               "recursive $ref in oneOf rejects invalid scalar (42)");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{}})"),
               "recursive $ref in oneOf rejects empty object missing required fields");

    bool threw_ambig = false;
    try {
      axd::spec::JsonSchemaGrammar g_ambig(
          R"({"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_ambig = true;
    }
    AXD_EXPECT(threw_ambig, "Ambiguous multi-object oneOf throws cleanly at compile time instead of accepting {}");

    bool threw_oneof_num = false;
    try {
      axd::spec::JsonSchemaGrammar g_num(R"({"oneOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_num = true;
    }
    AXD_EXPECT(threw_oneof_num, "oneOf [number, integer] throws cleanly to preserve mutual exclusivity");

    bool threw_oneof_enum = false;
    try {
      axd::spec::JsonSchemaGrammar g_en(R"({"oneOf":[{"enum":["A","B"]},{"enum":["B","C"]}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_enum = true;
    }
    AXD_EXPECT(threw_oneof_enum, "oneOf with overlapping enum value 'B' throws cleanly");

    bool threw_oneof_dup_ref = false;
    try {
      axd::spec::JsonSchemaGrammar g_dr(R"({"$defs":{"s":{"type":"string"}},"oneOf":[{"$ref":"#/$defs/s"},{"$ref":"#/$defs/s"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_dup_ref = true;
    }
    AXD_EXPECT(threw_oneof_dup_ref, "oneOf with duplicate $ref branch throws cleanly");

    bool threw_oneof_anyof = false;
    try {
      axd::spec::JsonSchemaGrammar g_both(
          R"({"oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_oneof_anyof = true;
    }
    AXD_EXPECT(threw_oneof_anyof, "Combining oneOf and anyOf in one schema node throws cleanly at compile time");

    axd::spec::JsonSchemaGrammar g_any_num(R"({"anyOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    AXD_EXPECT(g_any_num.validate_complete_json("1") && g_any_num.validate_complete_json("1.5"),
               "anyOf [number, integer] compiles and accepts both 1 and 1.5");
  }

  // 3) JsonValue::parse ERANGE overflow rejection & unpaired surrogate -> U+FFFD
  {
    bool threw_erange = false;
    try {
      (void)axd::server::JsonValue::parse("1e400");
    } catch (const std::exception&) {
      threw_erange = true;
    }
    AXD_EXPECT(threw_erange, "JsonValue::parse rejects out-of-range float literal (1e400)");
    const auto surr = axd::server::JsonValue::parse(R"("\uD800")");
    AXD_EXPECT(surr.is_string() && surr.as_string() == "\xEF\xBF\xBD",
               "JsonValue::parse converts unpaired UTF-16 surrogate to U+FFFD");
    const auto pair = axd::server::JsonValue::parse(R"("\uD83D\uDE00")");
    AXD_EXPECT(pair.is_string() && pair.as_string() == "\xF0\x9F\x98\x80",
               "JsonValue::parse decodes valid UTF-16 surrogate pair to 4-byte UTF-8");
  }

  std::printf(" [PASS] v0.5.1 Tokenizer (O(N log N) BPE/RFC3629), Advanced JSON Schema ($ref/enum/anyOf/128B key) & JsonValue\n");
}

void test_v051_platform_utf8_and_mapped_file() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path();
  const std::string ko_name = "axd_test_" + std::to_string(vx::platform::now_ns()) + "_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8.bin";
  const fs::path ko_path = tmp_dir / vx::platform::utf8_path(ko_name);
  const std::string rt_utf8 = vx::platform::path_to_utf8(ko_path);
  AXD_EXPECT(rt_utf8.find(ko_name) != std::string::npos, "utf8_path / path_to_utf8 roundtrips Korean UTF-8 cleanly");

  {
    std::ofstream ofs(ko_path, std::ios::binary | std::ios::trunc);
    const char payload[32] = "AmpereXceed-Dense-UTF8-Test!!!!";
    ofs.write(payload, sizeof(payload));
  }
  {
    vx::platform::MappedFile mf(ko_path);
    AXD_EXPECT(mf.size() == 32 && mf.data() != nullptr, "MappedFile opens Korean UTF-8 path cleanly");
    mf.advise_willneed(0, 16);
    mf.advise_willneed(16, 16);
    mf.advise_willneed(100, 16);
  }
  std::error_code ec;
  fs::remove(ko_path, ec);

  const std::string env_val = "v0.5.1_\xEC\x84\x9C\xEC\x9A\xB8";
  AXD_EXPECT(vx::platform::set_env_utf8("AXD_TEST_UTF8_VAR", env_val), "set_env_utf8 succeeds");
  const auto got = vx::platform::env_utf8("AXD_TEST_UTF8_VAR");
  AXD_EXPECT(got.has_value() && *got == env_val, "env_utf8 roundtrips Korean UTF-8 value");

  std::printf(" [PASS] v0.5.1 Platform UTF-8 Paths, MappedFile tiny-file advise_willneed & env_utf8\n");
}

void test_dense_multimodel_rope_and_presets() {
  // 1) Gemma 4 12B preset matches live google/gemma-4-12B-it config (num_global_key_value_heads=1, ctx=262144)
  const auto g12 = axd::model::make_preset_spec("gemma4-12b");
  AXD_EXPECT(g12.ctx_train == 262144, "gemma4-12b preset ctx_train == 262144");
  AXD_EXPECT(g12.layers.size() == 48 && g12.layers[0].n_head_kv == 8 && g12.layers[5].n_head_kv == 1,
             "gemma4-12b preset uses 8 SWA KV heads and 1 Global KV head");

  // 2) Llama-3.3-70B preset populates Llama-3 smoothstep RoPE scaling (factor=8.0, low=1, high=4, orig=8192)
  const auto l70 = axd::model::make_preset_spec("llama3-70b");
  AXD_EXPECT(l70.layers.size() == 80 && std::fabs(l70.layers[0].rope_llama3_factor - 8.0f) < 1e-6f &&
                 l70.layers[0].rope_llama3_orig_ctx == 8192,
             "llama3-70b preset configures Llama-3 smoothstep RoPE scaling");

  // 3) GoldenCpuReference applies Llama-3 smoothstep RoPE scaling (strictly diverges from unscaled factor=1.0)
  auto syn_unscaled = axd::ref::make_synthetic_gemma4_fitq(
      2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
  for (auto& ls : syn_unscaled.spec.layers) {
    ls.rope_base = 500000.0f;
    ls.rope_proportional = false;
    ls.rope_dim = ls.head_dim;
    ls.rope_llama3_factor = 1.0f;
  }
  auto syn_scaled = syn_unscaled;
  for (auto& ls : syn_scaled.spec.layers) {
    ls.rope_llama3_factor = 8.0f;
    ls.rope_llama3_low_freq = 1.0f;
    ls.rope_llama3_high_freq = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
  }
  axd::ref::GoldenCpuReference ref_unscaled(syn_unscaled, 32, false);
  axd::ref::GoldenCpuReference ref_scaled(syn_scaled, 32, false);
  std::vector<float> lg_u(64, 0.0f), lg_s(64, 0.0f);
  for (int32_t tok : {1, 7, 13, 21}) {
    ref_unscaled.forward_token(tok, lg_u.data());
    ref_scaled.forward_token(tok, lg_s.data());
  }
  float max_diff = 0.0f;
  for (int i = 0; i < 64; ++i) {
    AXD_EXPECT(std::isfinite(lg_s[static_cast<size_t>(i)]), "Llama-3 RoPE scaled logits are finite");
    max_diff = std::max(max_diff, std::fabs(lg_u[static_cast<size_t>(i)] - lg_s[static_cast<size_t>(i)]));
  }
  AXD_EXPECT(max_diff > 1e-4f, "Llama-3 smoothstep RoPE scaling alters attention logits vs unscaled RoPE");

  // 4) Qwen3 non-thinking vs thinking chat format & Llama-3 chat format
  axd::server::ChatMessage um;
  um.role = "user";
  um.content = "Hello";
  const std::string q_nothink = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, false);
  const std::string q_think = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, true);
  AXD_EXPECT(q_nothink.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
             "Qwen3 non-thinking template emits empty <think> block");
  AXD_EXPECT(q_think.ends_with("<|im_start|>assistant\n"),
             "Qwen3 thinking template ends with <|im_start|>assistant\\n");
  const std::string l_fmt = axd::server::format_chat_messages(axd::model::Family::Llama, {um}, false);
  AXD_EXPECT(l_fmt.find("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos,
             "Llama-3.3 chat template matches official header/eot_id format");

  std::printf(" [PASS] Multi-Model Dense Presets (Gemma4-12B, Llama-3.3-70B), Llama-3 RoPE Scaling & Qwen3/Llama3 Chat Templates\n");
}

void test_universal_ggml_kquant_dequant() {
  using vx::GgmlType;
  const uint32_t new_types[] = {
      static_cast<uint32_t>(GgmlType::Q4_1),   static_cast<uint32_t>(GgmlType::Q5_0),
      static_cast<uint32_t>(GgmlType::Q5_1),   static_cast<uint32_t>(GgmlType::Q2_K),
      static_cast<uint32_t>(GgmlType::Q3_K),   static_cast<uint32_t>(GgmlType::Q4_K),
      static_cast<uint32_t>(GgmlType::Q5_K),   static_cast<uint32_t>(GgmlType::Q6_K),
      static_cast<uint32_t>(GgmlType::IQ4_NL), static_cast<uint32_t>(GgmlType::IQ4_XS),
  };
  for (uint32_t tp : new_types) {
    AXD_EXPECT(vx::quant::can_dequant_type(tp), "can_dequant_type supports all 10 new GGML formats");
  }

  auto put_f16 = [](uint8_t* p, float v) {
    const uint16_t h = vx::quant::fp32_to_fp16(v);
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
  };

  // 1) Q4_1: d=0.5, m=-1.0, qs[j] = (lo=3, hi=10) -> lo: 3*0.5-1 = 0.5, hi: 10*0.5-1 = 4.0
  {
    uint8_t blk[20] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, -1.0f);
    for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>(3u | (10u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 0.5f) < 1e-5f && std::fabs(y[16] - 4.0f) < 1e-5f, "Q4_1 golden vector exact");
  }

  // 2) Q5_0: d=0.25, qh=0x00010001 (bit 0 and bit 16 set), qs[0] = (lo=5, hi=2) -> lo=(5+16-16)*0.25=1.25, hi=(2+16-16)*0.25=0.5
  {
    uint8_t blk[22] = {};
    put_f16(blk, 0.25f);
    blk[2] = 0x01u; blk[4] = 0x01u;
    blk[6] = static_cast<uint8_t>(5u | (2u << 4));
    blk[7] = static_cast<uint8_t>(4u | (1u << 4));  // high bit 0 -> (4-16)*0.25=-3.0, (1-16)*0.25=-3.75
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_0), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 1.25f) < 1e-5f && std::fabs(y[16] - 0.5f) < 1e-5f &&
                   std::fabs(y[1] - (-3.0f)) < 1e-5f && std::fabs(y[17] - (-3.75f)) < 1e-5f,
               "Q5_0 golden vector exact");
  }

  // 3) Q5_1: d=0.5, m=2.0, qh=0x00010001, qs[0]=(lo=1, hi=3) -> lo=17*0.5+2=10.5, hi=19*0.5+2=11.5
  {
    uint8_t blk[24] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 2.0f);
    blk[4] = 0x01u; blk[6] = 0x01u;
    blk[8] = static_cast<uint8_t>(1u | (3u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 10.5f) < 1e-5f && std::fabs(y[16] - 11.5f) < 1e-5f, "Q5_1 golden vector exact");
  }

  // 4) Q2_K: d=0.5, dmin=0.25, scales[0]=(sc=3, m=2), qs[0]=0b11_10_01_00
  //    e=0: (0.5*3)*0 - (0.25*2) = -0.5; e=32 (j=1, shift=2, scales[2]=(sc=4, m=1)): (0.5*4)*1 - 0.25 = 1.75
  {
    uint8_t blk[84] = {};
    blk[0] = static_cast<uint8_t>(3u | (2u << 4));
    blk[2] = static_cast<uint8_t>(4u | (1u << 4));
    blk[16] = 0xE4u;  // bits: 00, 01, 10, 11
    put_f16(blk + 80, 0.5f);
    put_f16(blk + 82, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q2_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - (-0.5f)) < 1e-5f && std::fabs(y[32] - 1.75f) < 1e-5f, "Q2_K golden vector exact");
  }

  // 5) Q3_K: d=0.25, is=0 -> sc=34 (+2), is=8 -> sc=30 (-2), hm[0]=0x01 (sub=0 bit set -> +0; sub=4 bit 0 -> -4)
  //    qs[0] & 3 = 3 -> e=0: 0.25 * 2 * 3 = 1.5; qs[32] & 3 = 1 -> e=128: 0.25 * (-2) * (1 - 4) = +1.5
  {
    uint8_t blk[110] = {};
    blk[0] = 0x01u;
    blk[32] = 0x03u;
    blk[64] = 0x01u;
    // is=0: low4=2, hi2=2 (34 = 0b10_0010); is=8: low4=14, hi2=1 (30 = 0b01_1110)
    blk[96] = static_cast<uint8_t>(2u | (14u << 4));
    blk[104] = static_cast<uint8_t>(2u | (1u << 4));
    put_f16(blk + 108, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q3_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 1.5f) < 1e-5f && std::fabs(y[128] - 1.5f) < 1e-5f, "Q3_K golden vector exact");
  }

  // 6) Q4_K: d=0.5, dmin=0.25, sc[0]=4, sc[4]=2 (is=0: s=4, m=2), sc[1]=6, sc[5]=1 (is=1: s=6, m=1)
  //    qs[0] = (lo=5, hi=3) -> e=0: 0.5*4*5 - 0.25*2 = 9.5; e=32: 0.5*6*3 - 0.25*1 = 8.75
  {
    uint8_t blk[144] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 4u; blk[8] = 2u;
    blk[5] = 6u; blk[9] = 1u;
    blk[16] = static_cast<uint8_t>(5u | (3u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 9.5f) < 1e-5f && std::fabs(y[32] - 8.75f) < 1e-5f, "Q4_K golden vector exact");
  }

  // 7) Q5_K: d=0.5, dmin=0.25, is=0 (s=2, m=4), qh[0]=0x03 (bits 0 and 1 set), ql[0]=(lo=1, hi=2)
  //    is=1 (s=3, m=0) -> e=0: 0.5*2*(1+16) - 0.25*4 = 16.0; e=32: 0.5*3*(2+16) - 0 = 27.0
  {
    uint8_t blk[176] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 2u; blk[8] = 4u;
    blk[5] = 3u; blk[9] = 0u;
    blk[16] = 0x03u;
    blk[48] = static_cast<uint8_t>(1u | (2u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 16.0f) < 1e-5f && std::fabs(y[32] - 27.0f) < 1e-5f, "Q5_K golden vector exact");
  }

  // 8) Q6_K: d=0.5, sc[0]=3, sc[4]=-2, ql[0]=(lo=4, hi=2), qh[0]=(q1_hi=2 -> 36-32=+4; q3_hi=1 -> 18-32=-14)
  //    e=0: 0.5 * 3 * 4 = 6.0; e=64: 0.5 * (-2) * (-14) = 14.0
  {
    uint8_t blk[210] = {};
    blk[0] = static_cast<uint8_t>(4u | (2u << 4));
    blk[128] = static_cast<uint8_t>(2u | (1u << 4));
    blk[192] = static_cast<uint8_t>(3);
    blk[196] = static_cast<uint8_t>(static_cast<int8_t>(-2));
    put_f16(blk + 208, 0.5f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q6_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 6.0f) < 1e-5f && std::fabs(y[64] - 14.0f) < 1e-5f, "Q6_K golden vector exact");
  }

  // 9) IQ4_NL: d=0.25, qs[0]=(lo=0 -> -127, hi=15 -> +113)
  {
    uint8_t blk[18] = {};
    put_f16(blk, 0.25f);
    blk[2] = static_cast<uint8_t>(0u | (15u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_NL), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - (-127.0f * 0.25f)) < 1e-4f && std::fabs(y[16] - (113.0f * 0.25f)) < 1e-4f,
               "IQ4_NL golden vector exact");
  }

  // 10) IQ4_XS: d=0.125, ib=0 ls=34 (dl=+0.25), qs[0]=(lo=8 -> +1, hi=7 -> -10)
  {
    uint8_t blk[136] = {};
    put_f16(blk, 0.125f);
    blk[2] = 0x02u;  // sh bits 0..1 = 2 -> 32
    blk[4] = 0x02u;  // sl low4 = 2 -> ls = 34
    blk[8] = static_cast<uint8_t>(8u | (7u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_XS), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 0.25f) < 1e-5f && std::fabs(y[16] - (-2.5f)) < 1e-5f, "IQ4_XS golden vector exact");
  }

  std::printf(" [PASS] Universal GGML K-Quant / Legacy / IQ4 Host Dequant Golden Vectors (10 formats)\n");
}

void test_universal_rope_templates_and_think_parser() {
  // 1) RoPE scaling variants: Linear, YaRN, LongRoPE
  {
    axd::model::LayerSpec ls;
    ls.head_dim = 64;
    ls.rope_dim = 64;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::Linear;
    ls.rope_llama3_factor = 4.0f;
    std::vector<float> inv;
    float mscale = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv, mscale);
    AXD_EXPECT(inv.size() == 32 && std::fabs(inv[0] - 0.25f) < 1e-6f && std::fabs(mscale - 1.0f) < 1e-6f,
               "Linear RoPE divides base inv_freq by factor");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
    ls.rope_yarn_beta_fast = 32.0f;
    ls.rope_yarn_beta_slow = 1.0f;
    axd::model::compute_rope_inv_freq(ls, 16384, inv, mscale);
    const float exp_ms = 0.1f * std::log(4.0f) + 1.0f;
    AXD_EXPECT(inv.size() == 32 && std::fabs(mscale - exp_ms) < 1e-5f &&
                   std::fabs(inv[0] - 1.0f) < 1e-5f && inv[31] < 0.0005f,
               "YaRN RoPE preserves high freq, scales low freq, and computes exact mscale");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::LongRoPE;
    ls.rope_llama3_factor = 32.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.rope_short_factor.assign(32, 1.5f);
    ls.rope_long_factor.assign(32, 8.0f);
    std::vector<float> inv_s, inv_l;
    float ms_s = 0.0f, ms_l = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv_s, ms_s);
    axd::model::compute_rope_inv_freq(ls, 16384, inv_l, ms_l);
    AXD_EXPECT(std::fabs(inv_s[0] - (1.0f / 1.5f)) < 1e-5f && std::fabs(inv_l[0] - 0.125f) < 1e-5f && ms_l > 1.1f,
               "LongRoPE applies short_factor/long_factor and attention scaling factor");
  }

  // 2) Jinja chat template auto-detection + rendering for Mistral / Phi3 / DeepSeek / Exaone
  {
    using axd::model::ChatTemplateKind;
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("{% for m in messages %}[INST] {{ m.content }} [/INST]{% endfor %}") ==
                   ChatTemplateKind::MistralInst,
               "detect_chat_template_from_jinja detects Mistral [INST]");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("<|user|>\n{{ m.content }}<|end|>\n<|assistant|>\n") ==
                   ChatTemplateKind::Phi3,
               "detect_chat_template_from_jinja detects Phi-3");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("[|user|]{{ m.content }}[|endofturn|][|assistant|]") ==
                   ChatTemplateKind::Exaone,
               "detect_chat_template_from_jinja detects EXAONE");

    axd::server::ChatMessage sys{"system", "Be brief.", "", "", "", {}, {}};
    axd::server::ChatMessage usr{"user", "Hi", "", "", "", {}, {}};
    axd::server::ChatFormatOptions opts;
    opts.template_hint = ChatTemplateKind::MistralInst;
    const std::string m_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {sys, usr}, opts);
    AXD_EXPECT(m_out == "[INST] Be brief.\n\nHi [/INST]", "MistralInst template formats system+user cleanly");

    opts.template_hint = ChatTemplateKind::Phi3;
    const std::string p_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(p_out == "<|user|>\nHi<|end|>\n<|assistant|>\n", "Phi3 template matches official format");

    opts.template_hint = ChatTemplateKind::Exaone;
    const std::string e_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(e_out == "[|user|]Hi[|endofturn|]\n[|assistant|]", "EXAONE template matches official format");
  }

  // 3) ThinkTagStreamParser: partial tag boundaries, <thought> support, and non-think HTML passthrough
  {
    axd::server::ThinkTagStreamParser tp(false);
    std::string reas, cont, r, c;
    const std::vector<std::string> chunks = {"<thi", "nk>\nstep ", "1</th", "ink>\n\nAnswer: <th>ok</th>"};
    for (const auto& ch : chunks) {
      tp.push(ch, r, c);
      reas += r;
      cont += c;
    }
    tp.finish(r, c);
    reas += r;
    cont += c;
    AXD_EXPECT(reas == "step 1" && cont == "Answer: <th>ok</th>",
               "ThinkTagStreamParser splits <think> across partial token chunks without mangling HTML <th>");

    axd::server::ThinkTagStreamParser tp2(false);
    reas.clear(); cont.clear();
    tp2.push("<thou", r, c); reas += r; cont += c;
    tp2.push("ght>plan</thou", r, c); reas += r; cont += c;
    tp2.push("ght>\nDone", r, c); reas += r; cont += c;
    tp2.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "plan" && cont == "Done", "ThinkTagStreamParser handles <thought>...</thought>");

    // Special-token `<think>` / `</think>` (CONTROL type, as in Qwen3/DeepSeek) must NOT be stripped by skip_special!
    axd::tok::VocabConfig tvc;
    tvc.model = "gpt2";
    tvc.tokens = {"<think>", "</think>", "step", "42"};
    tvc.types = {3, 3, 1, 1};  // 3 = CONTROL (special)
    axd::tok::Tokenizer ttok(tvc);
    const auto tids = axd::server::ThinkSpecialIds::resolve(ttok);
    AXD_EXPECT(tids.think_open == 0 && tids.think_close == 1, "ThinkSpecialIds resolves special <think> / </think>");
    axd::server::ThinkTagStreamParser tp3(false);
    axd::tok::StreamDecoder tdec(ttok);
    reas.clear(); cont.clear();
    for (int32_t id : {0, 2, 1, 3}) {
      tp3.push_token(id, tids, tdec, r, c);
      reas += r; cont += c;
    }
    const std::string rem3 = tdec.flush();
    if (!rem3.empty()) { tp3.push(rem3, r, c); reas += r; cont += c; }
    tp3.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "step" && cont == "42",
               "ThinkTagStreamParser intercepts special/control <think> & </think> tokens");
  }

  // 4) LayerNorm + non-gated GELU + biases + head_dim=80 + non-128 n_ff=200 GoldenCpuReference & Planner
  {
    axd::ref::RawDenseWeights rw;
    auto& sp = rw.spec;
    sp.name = "synthetic-layernorm-d80";
    sp.family = axd::model::Family::GenericDense;
    sp.act = axd::model::ActKind::GELU;
    sp.norm_kind = axd::model::NormKind::LayerNorm;
    sp.n_layer = 1;
    sp.n_embd = 160;
    sp.n_vocab = 64;
    sp.rms_eps = 1e-5f;
    sp.embd_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.head_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.attn_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.ffn_type = static_cast<uint32_t>(vx::GgmlType::F32);

    axd::model::LayerSpec ls;
    ls.layer_idx = 0;
    ls.n_head = 2;
    ls.n_head_kv = 2;
    ls.head_dim = 80;
    ls.rope_dim = 80;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 2.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.n_ff = 200;  // non-128 multiple!
    ls.has_ffn_gate = false;
    ls.has_qkv_bias = true;
    ls.has_o_bias = true;
    ls.has_ffn_bias = true;
    ls.has_norm_bias = true;
    ls.layer_attn_type = sp.attn_type;
    ls.layer_ffn_type = sp.ffn_type;
    sp.layers.push_back(ls);

    std::mt19937 rng(9911);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto fill_f32_bytes = [&](int rows, int cols) {
      axd::ref::RawTensor t;
      t.type = static_cast<uint32_t>(vx::GgmlType::F32);
      t.nrows = rows;
      t.ncols = cols;
      t.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      auto* fp = reinterpret_cast<float*>(t.owned.data());
      for (int i = 0; i < rows * cols; ++i) fp[i] = nd(rng);
      return t;
    };
    auto fill_vec = [&](int n, float bias_val) {
      std::vector<float> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = bias_val + nd(rng) * 0.1f;
      return v;
    };

    rw.token_embd = fill_f32_bytes(sp.n_vocab, sp.n_embd);
    rw.output_norm = fill_vec(sp.n_embd, 1.0f);
    rw.output_norm_bias = fill_vec(sp.n_embd, 0.05f);
    rw.output_head = fill_f32_bytes(sp.n_vocab, sp.n_embd);

    axd::ref::RawLayerWeights lw;
    lw.attn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.attn_norm_bias = fill_vec(sp.n_embd, -0.03f);
    lw.ffn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.ffn_norm_bias = fill_vec(sp.n_embd, 0.04f);
    lw.wq = fill_f32_bytes(ls.q_dim(), sp.n_embd);
    lw.wk = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wv = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wo = fill_f32_bytes(sp.n_embd, ls.q_dim());
    lw.bq = fill_vec(ls.q_dim(), 0.01f);
    lw.bk = fill_vec(ls.kv_dim(), -0.01f);
    lw.bv = fill_vec(ls.kv_dim(), 0.02f);
    lw.bo = fill_vec(sp.n_embd, 0.03f);
    lw.ffn_up = fill_f32_bytes(ls.n_ff, sp.n_embd);
    lw.ffn_down = fill_f32_bytes(sp.n_embd, ls.n_ff);
    lw.b_ffn_up = fill_vec(ls.n_ff, 0.02f);
    lw.b_ffn_down = fill_vec(sp.n_embd, -0.02f);
    rw.layers.push_back(std::move(lw));

    axd::ref::GoldenCpuReference ref(rw, 16, false);
    std::vector<float> logits(static_cast<size_t>(sp.n_vocab), 0.0f);
    ref.forward_token(5, logits.data());
    ref.forward_token(12, logits.data());
    bool all_fin = true;
    float spread = 0.0f;
    for (float v : logits) {
      if (!std::isfinite(v)) all_fin = false;
      spread = std::max(spread, std::fabs(v - logits[0]));
    }
    AXD_EXPECT(all_fin && spread > 1e-4f, "LayerNorm + non-gated GELU + biases + head_dim=80 GoldenCpuReference valid");

    // Planner must cleanly handle non-128 n_ff=200 (atomic VRAM override) and K-quant 256-neuron split alignment!
    sp.bytes_embd = rw.token_embd.owned.size();
    sp.bytes_head = rw.output_head.owned.size();
    sp.bytes_norms = static_cast<uint64_t>(sp.n_embd) * 8u;
    const auto& l0 = rw.layers[0];
    const uint64_t a0 = l0.wq.owned.size() + l0.wk.owned.size() + l0.wv.owned.size() + l0.wo.owned.size();
    const uint64_t f0 = l0.ffn_up.owned.size() + l0.ffn_down.owned.size();
    sp.layer_attn_bytes = {a0};
    sp.layer_ffn_bytes = {f0};
    sp.bytes_attn_total = a0;
    sp.bytes_ffn_total = f0;

    axd::plan::HardwareEnvelope hw;
    hw.vram_total_bytes = 12ull << 30;
    hw.vram_free_bytes = 8ull << 30;
    hw.host_ram_avail_bytes = 32ull << 30;
    hw.pcie_h2d_bw_gbs = 12.0;
    hw.cpu_avx2_bw_gbs = 25.0;
    axd::plan::PlanOptions popts;
    popts.max_context = 256;
    const auto pl_atomic = axd::plan::build_split_plan(sp, hw, popts);
    AXD_EXPECT(pl_atomic.layers.size() == 1 && pl_atomic.layers[0].vram_neurons() == 200 &&
                   pl_atomic.vram_cpu_gate_router_bytes == 0,
               "Planner handles non-128 n_ff=200 cleanly via atomic override");

    axd::model::DenseModelSpec kq_spec = axd::model::make_preset_spec(
        "llama3-70b", static_cast<uint32_t>(vx::GgmlType::Q4_K), static_cast<uint32_t>(vx::GgmlType::Q4_K));
    for (auto& kls : kq_spec.layers) {
      kls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
      kls.ffn_gate_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
      kls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    }
    hw.vram_free_bytes = 3ull << 30;  // Force hybrid split across VRAM / DMA / CPU
    const auto pl_kq = axd::plan::build_split_plan(kq_spec, hw, popts);
    bool aligned256 = true;
    for (const auto& lp : pl_kq.layers) {
      if ((lp.vram_neurons() % 256) != 0 || (lp.dma_neurons() % 256) != 0 || (lp.cpu_neurons() % 256) != 0) {
        aligned256 = false;
      }
    }
    AXD_EXPECT(aligned256, "Planner enforces 256-neuron split alignment for K-quant Q6_K ffn_down");
  }

  std::printf(" [PASS] Universal RoPE (Linear/YaRN/LongRoPE), Multi-Family Templates, ThinkTagStreamParser, LayerNorm & Planner\n");
}

void write_minimal_gguf(const std::filesystem::path& path,
                        const std::vector<std::pair<std::string, float>>& f32_kvs,
                        const std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<float>>>& tensors,
                        const std::string& arch = {},
                        const std::vector<std::pair<std::string, uint32_t>>& u32_kvs = {}) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  AXD_EXPECT(static_cast<bool>(out), "write_minimal_gguf opens temp file");
  auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
  auto wf32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto wstr = [&](std::string_view s) {
    w64(static_cast<uint64_t>(s.size()));
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  out.write("GGUF", 4);
  w32(3u);  // GGUF v3
  w64(static_cast<uint64_t>(tensors.size()));
  w64(static_cast<uint64_t>(f32_kvs.size() + u32_kvs.size() + !arch.empty()));
  if (!arch.empty()) {
    wstr("general.architecture");
    w32(static_cast<uint32_t>(vx::gguf::ValueType::STRING));
    wstr(arch);
  }
  for (const auto& [k, v] : u32_kvs) {
    wstr(k);
    w32(static_cast<uint32_t>(vx::gguf::ValueType::U32));
    w32(v);
  }
  for (const auto& [k, v] : f32_kvs) {
    wstr(k);
    w32(static_cast<uint32_t>(vx::gguf::ValueType::F32));
    wf32(v);
  }
  uint64_t cur_off = 0;
  for (const auto& [name, shape, data] : tensors) {
    wstr(name);
    w32(static_cast<uint32_t>(shape.size()));
    for (uint64_t d : shape) w64(d);
    w32(static_cast<uint32_t>(vx::GgmlType::F32));
    w64(cur_off);
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    cur_off = (cur_off + nbytes + 31ull) & ~31ull;
  }
  const uint64_t pos = static_cast<uint64_t>(out.tellp());
  const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
  for (uint64_t i = 0; i < pad; ++i) out.put('\0');
  for (const auto& [name, shape, data] : tensors) {
    (void)name;
    (void)shape;
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(nbytes));
    const uint64_t tpad = ((nbytes + 31ull) & ~31ull) - nbytes;
    for (uint64_t i = 0; i < tpad; ++i) out.put('\0');
  }
}

void test_muse_gguf_rope() {
  const auto path = std::filesystem::temp_directory_path() /
                    ("axd_muse_" + std::to_string(vx::platform::now_ns()) + ".gguf");
  std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<float>>> tensors;
  tensors.emplace_back("token_embd.weight", std::vector<uint64_t>{32, 32}, std::vector<float>(1024));
  tensors.emplace_back("output_norm.weight", std::vector<uint64_t>{32}, std::vector<float>(32));
  for (int l = 0; l < 4; ++l) {
    const auto prefix = "blk." + std::to_string(l) + ".";
    for (auto name : {"attn_norm", "ffn_norm"})
      tensors.emplace_back(prefix + name + ".weight", std::vector<uint64_t>{32}, std::vector<float>(32));
    for (auto name : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
      tensors.emplace_back(prefix + name + ".weight", std::vector<uint64_t>{32, 32}, std::vector<float>(1024));
  }
  auto load = [&](const std::string& arch, bool override_neox = false) {
    std::vector<std::pair<std::string, uint32_t>> kvs = {
        {arch + ".block_count", 4}, {arch + ".embedding_length", 32}, {arch + ".attention.head_count", 1}};
    if (override_neox) kvs.emplace_back(arch + ".rope.is_neox", 1);
    write_minimal_gguf(path, {{arch + ".rope.freq_base", 500000.f}, {arch + ".rope.freq_base_swa", 12345.f}},
                       tensors, arch, kvs);
    auto mf = vx::gguf::ModelFiles::open(path);
    return axd::model::bind_dense_gguf(mf).spec;
  };
  const auto spec = load("muse-glimmer");
  AXD_EXPECT(!spec.rope_neox, "community Muse uses adjacent RoPE pairs");
  AXD_EXPECT(spec.layers[0].rope_base == 12345.f && spec.layers[0].rope_dim == 32, "Muse SWA frequency");
  AXD_EXPECT(spec.layers[3].rope_dim == 0, "Muse global layers use NoPE despite scalar frequency");
  AXD_EXPECT(load("muse-glimmer", true).rope_neox, "explicit RoPE layout takes precedence");
  AXD_EXPECT(load("muse_glimmer").rope_neox, "native Muse retains split-half RoPE");
  std::filesystem::remove(path);
}

void test_v070_commercial_features() {
  // 1) Dynamic Paged KV + Zero-Copy Radix Prefix Sharing + LRU Eviction + SWA trim
  {
    axd::engine::PagedKvManager pm;
    pm.init(/*num_blocks=*/8, /*max_slots=*/4);
    std::vector<int32_t> p1(40);
    for (int i = 0; i < 40; ++i) p1[static_cast<size_t>(i)] = 100 + i;

    int shared0 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(0, p1, shared0, true) && shared0 == 0,
               "PagedKvManager first slot starts at 0 shared tokens");
    AXD_EXPECT(pm.ensure_capacity(0, 40), "PagedKvManager allocates 3 blocks for 40 tokens");
    pm.commit_tokens(0, p1, true);
    const int32_t blk0 = pm.slot_block_table(0)[0];
    const int32_t blk1 = pm.slot_block_table(0)[1];
    AXD_EXPECT(blk0 >= 0 && blk1 >= 0 && blk0 != blk1, "PagedKvManager assigns distinct physical blocks");

    // Slot 1 shares the exact first 32 tokens (2 full 16-token blocks) ZERO-COPY!
    std::vector<int32_t> p2 = p1;
    p2[35] = 9999;
    int shared1 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(1, p2, shared1, true) && shared1 == 32,
               "PagedKvManager shares 32 prefix tokens (2 blocks) zero-copy");
    AXD_EXPECT(pm.slot_block_table(1)[0] == blk0 && pm.slot_block_table(1)[1] == blk1,
               "PagedKvManager slot 1 maps identical physical blocks for shared prefix");
    const auto st1 = pm.stats();
    AXD_EXPECT(st1.prefix_hit_blocks == 2 && st1.blocks_active == 4,
               "PagedKvManager records prefix_hit_blocks=2 and shares 2 blocks across slots (4 active vs 6 unshared)");

    // Release slots -> blocks remain cached, then allocate on slot 2 with different tokens to trigger LRU eviction
    pm.release_slot(0);
    pm.release_slot(1);
    const auto st_idle = pm.stats();
    AXD_EXPECT(st_idle.blocks_active == 0 && st_idle.blocks_cached == 2,
               "Released sealed blocks stay in LRU Radix cache");

    std::vector<int32_t> p3(128, 777);  // needs 8 blocks -> forces evicting the 2 cached blocks!
    int shared2 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(2, p3, shared2, true) && shared2 == 0,
               "Different prompt misses Radix cache cleanly");
    AXD_EXPECT(pm.ensure_capacity(2, 128), "LRU eviction frees all 8 blocks for new 128-token sequence");
    pm.trim_swa_prefix(2, 48);
    AXD_EXPECT(pm.stats().blocks_active == 5, "trim_swa_prefix frees first 3 SWA blocks (48 tokens)");
    pm.release_slot(2);
  }

  // 2) Runtime LoRA CLI arg parser (Windows drive letter safe!) + GGUF LoRA loader
  {
    const auto a1 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf:0.75");
    AXD_EXPECT(a1.path == "C:\\models\\adapter.gguf" && std::fabs(a1.scale - 0.75f) < 1e-6f,
               "parse_lora_cli_arg parses Windows path with :scale");
    const auto a2 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf");
    AXD_EXPECT(a2.path == "C:\\models\\adapter.gguf" && std::fabs(a2.scale - 1.0f) < 1e-6f,
               "parse_lora_cli_arg preserves Windows drive colon without scale");

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    const int H = syn.spec.n_embd;
    const int Q = syn.spec.layers[0].q_dim();
    const int R = 4;
    std::vector<float> la(static_cast<size_t>(R) * H, 0.25f);
    std::vector<float> lb(static_cast<size_t>(Q) * R, 0.5f);
    const auto tmp_lora = std::filesystem::temp_directory_path() /
                          ("axd_test_lora_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    write_minimal_gguf(tmp_lora, {{"adapter.lora.alpha", 8.0f}},
                       {{"blk.0.attn_q.weight.lora_a", {static_cast<uint64_t>(H), static_cast<uint64_t>(R)}, la},
                        {"blk.0.attn_q.weight.lora_b", {static_cast<uint64_t>(R), static_cast<uint64_t>(Q)}, lb}});
    const auto loaded = axd::model::load_lora_gguf(tmp_lora, syn.spec, 0.5f);
    std::error_code ec;
    std::filesystem::remove(tmp_lora, ec);
    AXD_EXPECT(loaded.pairs.size() == 1 && loaded.pairs[0].layer == 0 &&
                   loaded.pairs[0].target == axd::model::LoraTarget::AttnQ &&
                   loaded.pairs[0].rank == R && loaded.pairs[0].in_dim == H && loaded.pairs[0].out_dim == Q &&
                   std::fabs(loaded.pairs[0].scale - 1.0f) < 1e-5f,  // (alpha=8 / R=4) * user_scale=0.5 == 1.0
               "load_lora_gguf parses alpha, dims, and effective scale cleanly");
  }

  // 3) Split GGUF multi-shard loader (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`)
  {
    const auto stamp = std::to_string(vx::platform::now_ns());
    const auto s1 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00001-of-00002.gguf");
    const auto s2 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00002-of-00002.gguf");
    write_minimal_gguf(s1, {{"general.test_val", 1.5f}}, {{"tensor_a", {8}, {1, 2, 3, 4, 5, 6, 7, 8}}});
    write_minimal_gguf(s2, {}, {{"tensor_b", {4}, {9, 10, 11, 12}}});
    {
      auto mf = vx::gguf::ModelFiles::open(s1);
      AXD_EXPECT(mf.shards().size() == 2, "Split GGUF automatically discovers and opens all shards");
      const auto* ta = mf.tensor("tensor_a");
      const auto* tb = mf.tensor("tensor_b");
      AXD_EXPECT(ta != nullptr && tb != nullptr && ta->shard == 0 && tb->shard == 1,
                 "Split GGUF resolves tensors across shard 0 and shard 1");
      if (tb) {
        const float* fb = reinterpret_cast<const float*>(mf.tensor_data(*tb));
        AXD_EXPECT(std::fabs(fb[0] - 9.0f) < 1e-6f && std::fabs(fb[3] - 12.0f) < 1e-6f,
                   "Split GGUF tensor_data reads shard 1 payload accurately");
      }
    }
    std::error_code ec;
    std::filesystem::remove(s1, ec);
    std::filesystem::remove(s2, ec);
  }

  // 4) Gemma 4 SWA Vision Bidirectional Mask & PLE (`ple_dim`) Golden CPU Reference
  {
    // signature: (t, pq, mp, cta_t_end, vb, tb, is_sliding, sliding_window)
    AXD_EXPECT(axd::model::gemma4_flash_prefill_mask_allows(/*t=*/3, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask allows bidirectional attention within same image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/4, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/2, true, 4),
               "Gemma 4 SWA mask blocks attention to future distinct image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/1, /*pq=*/0, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask keeps causal masking for text tokens");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/0, /*pq=*/5, /*mp=*/2, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/-1, true, 4),
               "Gemma 4 SWA mask enforces sliding window lower bound mp");

    auto syn_base = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    auto syn_ple = syn_base;
    syn_ple.spec.ple_dim = 32;
    const int P = syn_ple.spec.ple_dim;
    const int H = syn_ple.spec.n_embd;
    const int V = syn_ple.spec.n_vocab;
    const int L = syn_ple.spec.n_layer;
    std::mt19937 prng(20260707);
    std::normal_distribution<float> pnd(0.0f, 0.2f);
    auto fill_f32_rt = [&](axd::ref::RawTensor& rt, int rows, int cols) {
      rt.type = static_cast<uint32_t>(vx::GgmlType::F32);
      rt.nrows = rows;
      rt.ncols = cols;
      rt.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      float* p = reinterpret_cast<float*>(rt.owned.data());
      for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = pnd(prng);
    };
    fill_f32_rt(syn_ple.ple_table, V, L * P);
    fill_f32_rt(syn_ple.ple_model_proj, L * P, H);
    syn_ple.ple_proj_norm.assign(static_cast<size_t>(P), 1.0f);
    for (int l = 0; l < L; ++l) {
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_gate, P, H);
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_proj, H, P);
      syn_ple.layers[static_cast<size_t>(l)].ple_post_norm.assign(static_cast<size_t>(H), 1.0f);
    }
    axd::ref::GoldenCpuReference ref_base(syn_base, 32, false);
    axd::ref::GoldenCpuReference ref_ple(syn_ple, 32, false);
    std::vector<float> lb(64, 0.0f), lp(64, 0.0f);
    ref_base.forward_token(5, lb.data());
    ref_ple.forward_token(5, lp.data());
    float max_d = 0.0f;
    bool all_fin = true;
    for (int i = 0; i < 64; ++i) {
      if (!std::isfinite(lp[static_cast<size_t>(i)])) all_fin = false;
      max_d = std::max(max_d, std::fabs(lb[static_cast<size_t>(i)] - lp[static_cast<size_t>(i)]));
    }
    AXD_EXPECT(all_fin && max_d > 1e-3f, "Gemma 4 PLE GoldenCpuReference produces finite distinct logits");
  }

  // 5) Multi-GPU Pipeline Plan & FP4 KV VRAM savings
  {
    const auto spec30 = axd::model::make_preset_spec("muse-glimmer-30b");
    auto hw = axd::plan::make_preset_card("rtx3090-24g");
    axd::plan::PlanOptions po_i8;
    po_i8.max_context = 16384;
    po_i8.kv_fp8_or_q8 = true;
    po_i8.kv_fp4 = false;
    const auto pl_i8 = axd::plan::build_split_plan(spec30, hw, po_i8);

    axd::plan::PlanOptions po_f4 = po_i8;
    po_f4.kv_fp4 = true;
    const auto pl_f4 = axd::plan::build_split_plan(spec30, hw, po_f4);
    AXD_EXPECT(pl_f4.kv_cache_vram_bytes < pl_i8.kv_cache_vram_bytes * 65 / 100,
               "FP4 KV reduces KV cache VRAM by >35% vs INT8 KV");
    AXD_EXPECT(vx::parse_kv_mode("fp4") == vx::KvMode::Fp4 && vx::parse_kv_mode("nvfp4") == vx::KvMode::Fp4,
               "parse_kv_mode recognizes fp4/nvfp4");

    axd::plan::PlanOptions po_mg;
    po_mg.max_context = 4096;
    po_mg.devices = {0, 1};
    po_mg.device_vram_free_bytes = {12ull << 30, 24ull << 30};
    const auto pl_mg = axd::plan::build_split_plan(spec30, hw, po_mg);
    int d0_cnt = 0, d1_cnt = 0;
    for (int d : pl_mg.layer_device) {
      if (d == 0) ++d0_cnt;
      else if (d == 1) ++d1_cnt;
    }
    AXD_EXPECT(static_cast<int>(pl_mg.layer_device.size()) == spec30.n_layer &&
                   d0_cnt > 0 && d1_cnt > d0_cnt && (d0_cnt + d1_cnt == spec30.n_layer),
               "Multi-GPU planner shards layers proportionally across GPUs (12G vs 24G)");
  }

  // 6) Constrained Tool Arguments Schema + Generic Tool Call Parser
  {
    axd::server::ToolDef t1;
    t1.name = "get_weather";
    t1.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false})");
    axd::server::ToolDef t2;
    t2.name = "calc";
    t2.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"],"additionalProperties":false})");

    const std::string s_named = axd::server::build_constrained_tool_schema({t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    const std::string s_req1 = axd::server::build_constrained_tool_schema({t1}, axd::server::ToolChoiceMode::Required);
    AXD_EXPECT(!s_named.empty() && !s_req1.empty(), "build_constrained_tool_schema produces valid schemas");

    axd::tok::VocabConfig tv;
    tv.model = "llama";
    tv.tokens = {"<eos>", "{", "}", "\"", ":", ",", "city", "Seoul", "days", "3", "name", "get_weather", "arguments"};
    tv.scores.assign(tv.tokens.size(), -1.0f);
    tv.types.assign(tv.tokens.size(), 1);
    tv.types[0] = 3;
    tv.bos_id = -1; tv.eos_id = 0; tv.add_bos = false;
    axd::tok::Tokenizer ttok(tv);
    auto ttrie = axd::spec::VocabByteTrie::build(ttok);

    axd::spec::JsonSchemaGrammar g_named(s_named, ttrie, {0});
    AXD_EXPECT(g_named.validate_complete_json(R"({"city":"Seoul","days":3})"), "Constrained Named tool schema accepts valid args");
    AXD_EXPECT(!g_named.validate_complete_json(R"({"city":"Seoul","days":"bad"})"), "Constrained Named tool schema rejects invalid arg type");

    axd::spec::JsonSchemaGrammar g_req(s_req1, ttrie, {0});
    AXD_EXPECT(g_req.validate_complete_json(R"({"name":"get_weather","arguments":{"city":"Seoul"}})"),
               "Constrained Required tool schema accepts valid {name, arguments}");

    const auto p_tag = axd::server::parse_generic_tool_calls(
        "Sure! <tool_call>{\"name\":\"calc\",\"arguments\":{\"expr\":\"2+2\"}}</tool_call>",
        {t1, t2}, axd::server::ToolChoiceMode::Auto);
    AXD_EXPECT(p_tag.size() == 1 && p_tag[0].name == "calc" && p_tag[0].arguments == R"({"expr":"2+2"})",
               "parse_generic_tool_calls parses <tool_call> JSON block");

    const auto p_raw = axd::server::parse_generic_tool_calls(
        R"({"city":"Busan","days":2})", {t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    AXD_EXPECT(p_raw.size() == 1 && p_raw[0].name == "get_weather" && p_raw[0].arguments == R"({"city":"Busan","days":2})",
               "parse_generic_tool_calls wraps forced Named raw JSON arguments");
  }

  std::printf(" [PASS] v0.7.0 Paged+Radix KV, LoRA GGUF, Split GGUF Shards, Gemma 4 PLE/Mask, Multi-GPU Plan, FP4-KV & Constrained Tools\n");
}

void test_v040_usability_suite() {
  namespace fs = std::filesystem;

  // 1) JsonWriter::raw()
  {
    vx::JsonWriter jw;
    jw.begin_object().key("a").value(int64_t{1}).key("raw_obj").raw(R"({"x":[1,2]})").key("n").null().end_object();
    AXD_EXPECT(jw.str() == R"({"a":1,"raw_obj":{"x":[1,2]},"n":null})", "JsonWriter::raw() emits valid raw JSON");
  }

  // 2) bundle_hub: local GGUF split + FITQ discovery, --no-drafter/--no-vision, scan_models_dir, cache list/rm, sha256, config TOML/JSON, flags, Levenshtein
  {
    const fs::path tmp_root = fs::temp_directory_path() / ("axd_v040_hub_" + std::to_string(vx::platform::now_ns()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    auto write_mini_gguf = [](const fs::path& path, const std::vector<std::pair<std::string, std::string>>& kvs) {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      auto wu32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
      auto wu64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
      auto wstr = [&](const std::string& s) {
        wu64(static_cast<uint64_t>(s.size()));
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      out.write("GGUF", 4);
      wu32(3);  // version 3
      wu64(0);  // n_tensors
      wu64(static_cast<uint64_t>(kvs.size()));
      for (const auto& [k, v] : kvs) {
        wstr(k);
        wu32(8);  // GGUF_TYPE_STRING
        wstr(v);
      }
    };
    const fs::path gguf_dir = tmp_root / "my-muse-q4";
    const fs::path fitq_dir = tmp_root / "my-muse-fitq";
    fs::create_directories(gguf_dir, ec);
    fs::create_directories(fitq_dir, ec);
    {
      write_mini_gguf(gguf_dir / "muse-Q4_K_M-00001-of-00002.gguf", {{"general.architecture", "muse_glimmer"}});
      { std::ofstream(gguf_dir / "muse-Q4_K_M-00001-of-00002.gguf", std::ios::binary | std::ios::app) << std::string(900, 'A'); }
      std::ofstream(gguf_dir / "muse-Q4_K_M-00002-of-00002.gguf", std::ios::binary) << std::string(2048, 'B');
      std::ofstream(gguf_dir / "muse-dflash-draft.gguf", std::ios::binary) << std::string(256, 'D');
      write_mini_gguf(gguf_dir / "muse-mmproj-f16.gguf", {{"general.architecture", "muse_glimmer_vision"}});
      std::ofstream(fitq_dir / "muse-30b-FITQ_T3P5.fitq", std::ios::binary) << std::string(4096, 'F');
    }

    const auto b_gguf = axd::cli::discover_local_bundle(gguf_dir, false, false, tmp_root);
    AXD_EXPECT(b_gguf.model_path.filename() == "muse-Q4_K_M-00001-of-00002.gguf", "split GGUF picks shard 1");
    AXD_EXPECT(b_gguf.shard_count == 2 && b_gguf.total_bytes > 2048 && !b_gguf.is_fitq, "split GGUF sums shard sizes");
    AXD_EXPECT(b_gguf.drafter_path.filename() == "muse-dflash-draft.gguf", "auto-discovers sibling drafter");
    AXD_EXPECT(b_gguf.vision_path.filename() == "muse-mmproj-f16.gguf", "auto-discovers supported muse_glimmer_vision mmproj");

    const auto b_no = axd::cli::discover_local_bundle(gguf_dir, /*disable_drafter=*/true, /*disable_vision=*/true, tmp_root);
    AXD_EXPECT(b_no.drafter_path.empty() && b_no.vision_path.empty(), "--no-drafter and --no-vision suppress siblings");

    const auto b_fitq = axd::cli::discover_local_bundle(fitq_dir, false, false, tmp_root);
    AXD_EXPECT(b_fitq.is_fitq && b_fitq.model_path.filename() == "muse-30b-FITQ_T3P5.fitq" && b_fitq.total_bytes == 4096,
               "discover_local_bundle resolves .fitq bundle");

    const auto scanned = axd::cli::scan_models_dir(tmp_root);
    AXD_EXPECT(scanned.size() == 2, "scan_models_dir discovers both GGUF and FITQ bundles without duplicating shards/companions");

    const auto cached = axd::cli::list_cached_bundles(tmp_root);
    AXD_EXPECT(cached.size() == 2, "list_cached_bundles returns both cached bundles");

    std::string rem_id, rem_err;
    AXD_EXPECT(!axd::cli::remove_cached_bundle("muse", rem_id, rem_err, tmp_root),
               "remove_cached_bundle refuses ambiguous/fuzzy substring 'muse'");
    AXD_EXPECT(axd::cli::remove_cached_bundle("muse-30b-FITQ_T3P5", rem_id, rem_err, tmp_root) &&
                   rem_id == "my-muse-fitq/muse-30b-FITQ_T3P5",
               "remove_cached_bundle deletes unique bare match and reports stable subdir-qualified ID");
    AXD_EXPECT(axd::cli::list_cached_bundles(tmp_root).size() == 1, "one bundle remains after remove_cached_bundle");

    // SHA-256 test vector ("abc" -> ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad)
    const fs::path sha_f = tmp_root / "abc.bin";
    { std::ofstream(sha_f, std::ios::binary) << "abc"; }
    AXD_EXPECT(axd::cli::sha256_file_hex(sha_f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "sha256_file_hex matches FIPS 180-4 vector");

    // TOML + JSON config loader
    const fs::path toml_f = tmp_root / "serve.toml";
    const fs::path json_f = tmp_root / "serve.json";
    {
      std::ofstream(toml_f, std::ios::binary)
          << "# comment\n[server]\nport = 9090\ncors_origin = \"https://app.local\"\nctx = \"auto\"\n";
      std::ofstream(json_f, std::ios::binary)
          << R"({"host":"127.0.0.1","port":8181,"no_drafter":true,"tensor_split":"70:30"})";
    }
    std::map<std::string, std::string> kv;
    std::string cerr;
    AXD_EXPECT(axd::cli::load_config_file(toml_f, kv, cerr) && kv["port"] == "9090" &&
                   kv["cors-origin"] == "https://app.local" && kv["ctx"] == "auto",
               "load_config_file parses TOML and normalizes keys");
    AXD_EXPECT(axd::cli::load_config_file(json_f, kv, cerr) && kv["port"] == "8181" &&
                   kv["no-drafter"] == "true" && kv["tensor-split"] == "70:30",
               "load_config_file parses JSON and normalizes keys");

    // HF spec, --ctx auto, --tensor-split (',' and ':' and 'auto'), Levenshtein
    const auto hf1 = axd::cli::parse_hf_spec("hf:org/my-model:Q4_K_M");
    AXD_EXPECT(hf1.valid && hf1.repo == "org/my-model" && hf1.quant_filter == "Q4_K_M", "parse_hf_spec parses hf:org/repo:quant");
    AXD_EXPECT(!axd::cli::parse_hf_spec("C:/models/foo.gguf").valid, "parse_hf_spec rejects Windows drive path");

    int ctx_v = 0;
    bool ctx_auto = false;
    std::string perr;
    AXD_EXPECT(axd::cli::parse_ctx_flag("auto", ctx_v, ctx_auto, perr) && ctx_auto, "parse_ctx_flag accepts auto");
    AXD_EXPECT(axd::cli::parse_ctx_flag("16384", ctx_v, ctx_auto, perr) && !ctx_auto && ctx_v == 16384, "parse_ctx_flag accepts integer");
    AXD_EXPECT(!axd::cli::parse_ctx_flag("-5", ctx_v, ctx_auto, perr), "parse_ctx_flag rejects negative");

    std::vector<double> w;
    bool ts_auto = false;
    AXD_EXPECT(axd::cli::parse_tensor_split_flag("70:30", w, ts_auto, perr) && !ts_auto && w.size() == 2 &&
                   std::fabs(w[0] - 0.7) < 1e-6 && std::fabs(w[1] - 0.3) < 1e-6,
               "parse_tensor_split_flag normalizes colon weights");
    AXD_EXPECT(axd::cli::parse_tensor_split_flag("75,25", w, ts_auto, perr) && !ts_auto && w.size() == 2 &&
                   std::fabs(w[0] - 0.75) < 1e-6,
               "parse_tensor_split_flag normalizes comma weights");
    AXD_EXPECT(axd::cli::parse_tensor_split_flag("auto", w, ts_auto, perr) && ts_auto && w.empty(),
               "parse_tensor_split_flag accepts auto");

    const std::vector<std::string> known_flags = {"--port", "--host", "--models-dir", "--cors-origin"};
    AXD_EXPECT(axd::cli::suggest_closest_flag("--prot", known_flags) == "--port", "Levenshtein suggests --port for --prot");
    AXD_EXPECT(axd::cli::suggest_closest_flag("--models-dri", known_flags) == "--models-dir", "Levenshtein suggests --models-dir");

    {
      using vx::gguf::Value;
      using vx::gguf::ValueType;
      using Metadata = std::vector<std::pair<std::string, Value>>;
      auto arch = [](const char* name) {
        Value v;
        v.type = ValueType::STRING;
        v.s = name;
        return v;
      };
      auto scalar = [](int n) {
        Value v;
        v.type = ValueType::U32;
        v.i = n;
        return v;
      };
      auto layers = [](std::vector<int64_t> ids) {
        Value v;
        v.type = ValueType::ARRAY;
        v.elem = ValueType::I32;
        v.ints = std::move(ids);
        v.count = v.ints.size();
        return v;
      };
      const auto dir = tmp_root / "dflash-layers";
      fs::create_directories(dir);
      vx::gguf::write_gguf_file_or_shards(dir / "muse.gguf",
          {{"general.architecture", arch("muse_glimmer")}, {"muse_glimmer.block_count", scalar(4)},
           {"muse_glimmer.embedding_length", scalar(64)}}, {});
      auto draft = [&](const char* name, Metadata fields) {
        fields.emplace_back("general.architecture", arch("dflash"));
        fields.emplace_back("dflash.embedding_length", scalar(64));
        vx::gguf::write_gguf_file_or_shards(dir / name, fields, {});
      };
      auto selected = [&]() {
        return axd::cli::discover_local_bundle(dir, false, false, tmp_root).drafter_path.filename();
      };
      const char* standard = "dflash.target_layer_ids";
      const char* alias = "dflash.target_layers";
      const char* a = "muse-dflash-a.gguf";
      draft(a, {{standard, layers({0, 3})}});
      AXD_EXPECT(selected() == a, "Canonical DFlash last valid layer");
      draft(a, {{standard, layers({0, 4})}, {alias, layers({0, 3})}});
      AXD_EXPECT(selected().empty(), "Canonical DFlash IDs take precedence");
      draft(a, {{alias, layers({0, 3})}});
      AXD_EXPECT(selected() == a, "DFlash alias accepts the last valid layer");
      draft(a, {{alias, layers({0, 4})}});
      AXD_EXPECT(selected().empty(), "DFlash alias rejects layer equal to block count");
      draft(a, {{standard, layers({})}, {alias, layers({0, 4})}});
      AXD_EXPECT(selected().empty(), "Empty canonical array falls back to alias");
      draft(a, {{alias, layers({-1, 2})}});
      AXD_EXPECT(selected().empty(), "A valid maximum cannot hide a negative DFlash ID");
      draft(a, {{standard, layers({-1, 2})}});
      AXD_EXPECT(selected().empty(), "Range validation applies to canonical IDs too");
      auto wide = layers({0, int64_t{1} << 32});
      wide.elem = ValueType::I64;
      draft(a, {{standard, wide}});
      AXD_EXPECT(selected().empty(), "Layer IDs are checked before narrowing to int");
      draft(a, {{alias, layers({4})}});
      draft("muse-dflash-b.gguf", {{alias, layers({0, 1, 2, 3})}});
      AXD_EXPECT(selected() == "muse-dflash-b.gguf", "Skip incompatible sibling before size tie-break");
      draft(a, {{alias, layers({0, 3})}});
      draft("muse-dflash-b.gguf", {{standard, layers({0, 1, 2, 3})}});
      AXD_EXPECT(selected() == "muse-dflash-b.gguf", "Prefer a compatible canonical drafter over a smaller alias");
    }
    fs::remove_all(tmp_root, ec);
  }

  // 3) recommend_auto_context_length (`--ctx auto`)
  {
    const auto g12 = axd::model::make_preset_spec("gemma4-12b");
    axd::plan::PlanOptions po;
    po.kv_fp8_or_q8 = true;
    const auto rec_12g = axd::plan::recommend_auto_context_length(g12, axd::plan::make_preset_card("rtx3060-12g"), po);
    const auto rec_24g = axd::plan::recommend_auto_context_length(g12, axd::plan::make_preset_card("rtx3090-24g"), po);
    AXD_EXPECT(rec_12g.recommended_context >= 4096 && rec_24g.recommended_context >= rec_12g.recommended_context,
               "recommend_auto_context_length scales cleanly with VRAM");
  }

  // 4) protocol_adapters: Anthropic Messages, OpenAI Responses + ResponseStateStore LRU erase hygiene, Ollama, WebUI branding
  {
    axd::server::ResponseStateStore store(2);
    store.put(axd::server::StoredResponse{"resp_1", "m", 100, R"({"id":"resp_1"})", {{"user", "hi", "", "", "", {}, {}}}});
    store.put(axd::server::StoredResponse{"resp_2", "m", 101, R"({"id":"resp_2"})", {}});
    AXD_EXPECT(store.size() == 2 && store.get("resp_1").has_value(), "ResponseStateStore stores up to capacity");
    AXD_EXPECT(store.erase("resp_1") && !store.get("resp_1").has_value() && store.size() == 1,
               "ResponseStateStore::erase removes cleanly from both map and LRU order");
    store.put(axd::server::StoredResponse{"resp_3", "m", 102, R"({"id":"resp_3"})", {}});
    AXD_EXPECT(store.size() == 2 && store.get("resp_2").has_value() && store.get("resp_3").has_value(),
               "ResponseStateStore does not over-evict after clean erase");
    store.put(axd::server::StoredResponse{"resp_4", "m", 103, R"({"id":"resp_4"})", {}});
    AXD_EXPECT(store.size() == 2 && !store.get("resp_2").has_value() && store.get("resp_4").has_value(),
               "ResponseStateStore LRU evicts oldest entry cleanly");

    // Anthropic Messages parse & response format
    const auto anth_j = axd::server::JsonValue::parse(
        R"({"model":"gemma4","max_tokens":128,"system":"Be brief","messages":[{"role":"user","content":"Hi"}]})");
    axd::server::CanonicalChatRequest creq;
    std::string aerr;
    AXD_EXPECT(axd::server::parse_anthropic_messages_request(anth_j, creq, aerr) && creq.messages.size() == 2 &&
                   creq.messages[0].role == "system" && creq.messages[1].content == "Hi",
               "parse_anthropic_messages_request parses system + user message");
    axd::server::CanonicalChatResult cres;
    cres.content = "Hello!";
    cres.reasoning = "thought";
    cres.prompt_tokens = 1000;
    cres.reused_prefix_tokens = 800;
    cres.completion_tokens = 5;
    const std::string anth_out = axd::server::format_anthropic_messages_response("msg_1", "gemma4", cres);
    AXD_EXPECT(anth_out.find("\"type\":\"message\"") != std::string::npos &&
                   anth_out.find("\"thinking\":\"thought\"") != std::string::npos &&
                   anth_out.find("\"text\":\"Hello!\"") != std::string::npos &&
                   anth_out.find("\"input_tokens\":200") != std::string::npos &&
                   anth_out.find("\"cache_read_input_tokens\":800") != std::string::npos &&
                   anth_out.find("\"output_tokens\":5") != std::string::npos,
               "format_anthropic_messages_response formats thinking + text blocks and subtracts cached input tokens");
    const auto clamped_u = axd::server::split_anthropic_usage(50, 999, -3);
    AXD_EXPECT(clamped_u.input_tokens == 0 && clamped_u.cache_read_input_tokens == 50 &&
                   clamped_u.output_tokens == 0 && clamped_u.cache_creation_input_tokens == 0,
               "split_anthropic_usage clamps out-of-range reused/output counts safely");

    // OpenAI Responses parse with previous_response_id + format
    store.put(axd::server::StoredResponse{"resp_prev", "gemma4", 200, R"({"id":"resp_prev"})",
                                          {{"user", "first", "", "", "", {}, {}}, {"assistant", "reply1", "", "", "", {}, {}}}});
    const auto resp_j = axd::server::JsonValue::parse(
        R"({"model":"gemma4","previous_response_id":"resp_prev","input":"second"})");
    axd::server::CanonicalChatRequest rreq;
    std::string rerr;
    AXD_EXPECT(axd::server::parse_openai_responses_request(resp_j, &store, rreq, rerr) &&
                   rreq.messages.size() == 3 && rreq.messages[0].content == "first" && rreq.messages[2].content == "second",
               "parse_openai_responses_request chains previous_response_id history");
    const std::string resp_out = axd::server::format_openai_responses_object("resp_new", "gemma4", 201, cres);
    AXD_EXPECT(resp_out.find("\"object\":\"response\"") != std::string::npos &&
                   resp_out.find("\"output_text\":\"Hello!\"") != std::string::npos,
               "format_openai_responses_object produces canonical Responses JSON");

    // Ollama chat & tags
    const auto oll_j = axd::server::JsonValue::parse(
        R"({"model":"gemma4","messages":[{"role":"user","content":"ping"}],"stream":false})");
    axd::server::CanonicalChatRequest oreq;
    std::string oerr;
    AXD_EXPECT(axd::server::parse_ollama_chat_request(oll_j, oreq, oerr) && !oreq.stream && oreq.messages.size() == 1,
               "parse_ollama_chat_request parses Ollama payload");
    const std::string tags = axd::server::format_ollama_tags({}, "gemma4", 1024, "Q4_K_M", "gemma4");
    AXD_EXPECT(tags.find("\"models\"") != std::string::npos && tags.find("gemma4") != std::string::npos,
               "format_ollama_tags lists active model");

    // Zero-CDN Bilingual KO/EN WebUI branding + R2/R12 non-destructive edit & storage-full warning
    const std::string& html = axd::server::webui_playground_html();
    AXD_EXPECT(html.find("CUDAXceed WebUI") != std::string::npos && html.find("I18N") != std::string::npos &&
                   html.find("https://cdn") == std::string::npos && html.find("http://cdn") == std::string::npos,
               "Dense WebUI is branded CUDAXceed WebUI, bilingual KO/EN, and zero-CDN");
    AXD_EXPECT(html.find("editingState") != std::string::npos && html.find("editBanner") != std::string::npos &&
                   html.find("clearEditMode") != std::string::npos && html.find("showEditMode") != std::string::npos &&
                   html.find("deletingEdited") != std::string::npos &&
                   html.find("Browser storage is full") != std::string::npos &&
                   html.find("chats.slice(0, 40)") == std::string::npos,
               "Dense WebUI includes R2/R12 non-destructive editingState + #editBanner + storage-full warning");
  }

  // 5) Codex R1-R12 Hardening Regressions (Part A):
  //    - planner extra_fit_check + Pass-3 compact tiers
  //    - ResponsesSseFormatter independent next_tool_call_idx_
  //    - Ollama tool_name / tool_call_id reverse lookup + iso8601_utc_now strftime format
  //    - bundle_hub split expansion, SHA conflict, verifiable identity, atomic commit rollback
  //    - local incomplete split rejection, (stem, total) coexistence, invariant shard-1 stem IDs, strict rm disambiguation
  {
    // 5a. Planner extra_fit_check + Pass-3 compact tiers
    const auto g12 = axd::model::make_preset_spec("gemma4-12b");
    axd::plan::PlanOptions po;
    po.kv_fp8_or_q8 = true;
    const auto rec_p3 = axd::plan::recommend_auto_context_length(
        g12, axd::plan::make_preset_card("rtx3090-24g"), po, [](int cand) { return cand <= 512; });
    AXD_EXPECT(rec_p3.recommended_context == 512,
               "R12: recommend_auto_context_length probes Pass-3 compact tiers under extra_fit_check");

    // 5b. ResponsesSseFormatter independent next_tool_call_idx_ matching format_openai_responses_object
    {
      axd::server::ResponsesSseFormatter fmt("resp_t1", "gemma4", 123456);
      const std::string ev_r = fmt.emit_reasoning_delta("think");
      const std::string ev_t = fmt.emit_text_delta("hello");
      axd::server::ToolCall tc0{"call_a", "lookup", R"({"q":"x"})"};
      axd::server::ToolCall tc1{"call_b", "calc", R"({"n":2})"};
      const std::string ev_f0 = fmt.emit_tool_call(tc0);
      const std::string ev_f1 = fmt.emit_tool_call(tc1);
      axd::server::CanonicalChatResult cres;
      cres.reasoning = "think";
      cres.content = "hello";
      cres.tool_calls = {tc0, tc1};
      const std::string obj = axd::server::format_openai_responses_object("resp_t1", "gemma4", 123456, cres);
      const std::string ev_done = fmt.emit_completed(cres, obj);
      AXD_EXPECT(ev_r.find("response.reasoning_summary_text.delta") != std::string::npos &&
                     ev_t.find("response.output_text.delta") != std::string::npos &&
                     ev_f0.find("\"id\":\"fc_resp_t1_0\"") != std::string::npos &&
                     ev_f1.find("\"id\":\"fc_resp_t1_1\"") != std::string::npos &&
                     obj.find("\"id\":\"fc_resp_t1_0\"") != std::string::npos &&
                     obj.find("\"id\":\"fc_resp_t1_1\"") != std::string::npos &&
                     ev_done.find("event: response.completed") != std::string::npos,
                 "R12: ResponsesSseFormatter uses next_tool_call_idx_ matching format_openai_responses_object");
    }

    // 5c. Ollama tool_name/tool_call_id reverse lookup + iso8601_utc_now strftime format
    {
      const std::string ts = axd::server::iso8601_utc_now();
      AXD_EXPECT(ts.size() == 20 && ts[4] == '-' && ts[10] == 'T' && ts[19] == 'Z',
                 "R12: iso8601_utc_now formats strict UTC ISO-8601 timestamp");
      const auto oll_tool = axd::server::JsonValue::parse(
          R"({"model":"gemma4","stream":false,"messages":[)"
          R"({"role":"user","content":"weather?"},)"
          R"({"role":"assistant","content":"","tool_calls":[{"id":"tc_42","function":{"name":"get_weather","arguments":{"city":"Seoul"}}}]},)"
          R"({"role":"tool","tool_call_id":"tc_42","content":"22C"},)"
          R"({"role":"tool","tool_name":"explicit_tool","call_id":"tc_99","content":"ok"}]})");
      axd::server::CanonicalChatRequest oreq;
      std::string oerr;
      AXD_EXPECT(axd::server::parse_ollama_chat_request(oll_tool, oreq, oerr) && oreq.messages.size() == 4 &&
                     oreq.messages[2].tool_call_id == "tc_42" && oreq.messages[2].name == "get_weather" &&
                     oreq.messages[3].tool_call_id == "tc_99" && oreq.messages[3].name == "explicit_tool",
                 "R12: parse_ollama_chat_request preserves tool_name/tool_call_id and reverse-resolves missing tool name");
    }

    // 5d. bundle_hub pull primitives (split expansion, SHA conflict, identity guard, atomic commit + rollback)
    {
      const std::vector<std::string> repo_files = {
          "m-00001-of-00002.gguf", "m-00002-of-00002.gguf",
          "m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"};
      const auto exp2 = axd::cli::expand_and_validate_split_selection(repo_files, {"m-00001-of-00002.gguf"});
      AXD_EXPECT(exp2.size() == 2 && exp2[0] == "m-00001-of-00002.gguf" && exp2[1] == "m-00002-of-00002.gguf",
                 "R12: expand_and_validate_split_selection isolates exact (stem, shard_total) group");
      bool threw_incomplete = false;
      try {
        (void)axd::cli::expand_and_validate_split_selection({"m-00001-of-00002.gguf"}, {"m-00001-of-00002.gguf"});
      } catch (const std::exception&) {
        threw_incomplete = true;
      }
      AXD_EXPECT(threw_incomplete, "R12: expand_and_validate_split_selection rejects incomplete remote split");

      const std::string sha_a(64, 'a');
      const std::string sha_b(64, 'b');
      AXD_EXPECT(axd::cli::resolve_verified_expected_sha(sha_a, sha_a, true, "m.gguf") == sha_a,
                 "R12: resolve_verified_expected_sha accepts matching SHA256SUMS + LFS OID");
      bool threw_sha_conflict = false;
      try {
        (void)axd::cli::resolve_verified_expected_sha(sha_a, sha_b, true, "m.gguf");
      } catch (const std::exception&) {
        threw_sha_conflict = true;
      }
      AXD_EXPECT(threw_sha_conflict, "R12: resolve_verified_expected_sha rejects conflicting SHA256SUMS vs LFS OID");

      bool threw_no_id = false;
      try {
        axd::cli::require_verifiable_pull_identity("", "", "m.gguf");
      } catch (const std::exception&) {
        threw_no_id = true;
      }
      AXD_EXPECT(threw_no_id, "R12: require_verifiable_pull_identity refuses unverified pull");
      axd::cli::require_verifiable_pull_identity(sha_a, "", "m.gguf");
      axd::cli::require_verifiable_pull_identity("", "rev40|oid|1024", "m.gguf");

      // Atomic commit + sidecar removal + rollback on failure
      const fs::path at_dir = fs::temp_directory_path() / ("axd_r12_atomic_" + std::to_string(vx::platform::now_ns()));
      std::error_code ec;
      fs::remove_all(at_dir, ec);
      fs::create_directories(at_dir, ec);
      const fs::path f1 = at_dir / "s1.gguf";
      const fs::path f2 = at_dir / "s2.gguf";
      const fs::path rev1 = at_dir / "s1.gguf.vx_rev";
      const fs::path t1 = at_dir / "s1.gguf.vx_dl";
      const fs::path t2 = at_dir / "s2.gguf.vx_dl";
      {
        std::ofstream(f1, std::ios::binary) << "OLD1";
        std::ofstream(f2, std::ios::binary) << "OLD2";
        std::ofstream(rev1, std::ios::binary) << "old_rev";
        std::ofstream(t1, std::ios::binary) << "NEW1";
        std::ofstream(t2, std::ios::binary) << "NEW2";
      }
      // Missing staged file fails before mutating any live file
      bool threw_missing = false;
      try {
        axd::cli::commit_staged_files_atomic({{t1, f1}, {at_dir / "missing.vx_dl", f2}}, {rev1});
      } catch (const std::exception&) {
        threw_missing = true;
      }
      auto read_str = [](const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      };
      AXD_EXPECT(threw_missing && read_str(f1) == "OLD1" && read_str(f2) == "OLD2" && fs::exists(rev1, ec),
                 "R12: commit_staged_files_atomic preserves live files + .vx_rev on pre-commit failure");
      // Successful atomic commit replaces both files and removes stale .vx_rev
      axd::cli::commit_staged_files_atomic({{t1, f1}, {t2, f2}}, {rev1});
      AXD_EXPECT(read_str(f1) == "NEW1" && read_str(f2) == "NEW2" && !fs::exists(rev1, ec) &&
                     !fs::exists(at_dir / "s1.gguf.vx_bak", ec),
                 "R12: commit_staged_files_atomic commits swaps + removals atomically and cleans backups");
      fs::remove_all(at_dir, ec);
    }

    // 5e. Local split completeness, (stem, total) coexistence, invariant shard-1 IDs, strict rm disambiguation
    {
      const fs::path rdir = fs::temp_directory_path() / ("axd_r12_rm_" + std::to_string(vx::platform::now_ns()));
      std::error_code ec;
      fs::remove_all(rdir, ec);
      fs::create_directories(rdir / "org__demo", ec);
      fs::create_directories(rdir / "org__multi", ec);
      {
        // Incomplete split (shard 2 missing) must be ignored
        std::ofstream(rdir / "broken-00001-of-00002.gguf", std::ios::binary) << "BAD";
        // Coexisting (m, 2) and (m, 3) split groups
        std::ofstream(rdir / "coex-00001-of-00002.gguf", std::ios::binary) << "A1";
        std::ofstream(rdir / "coex-00002-of-00002.gguf", std::ios::binary) << "A2";
        std::ofstream(rdir / "coex-00001-of-00003.gguf", std::ios::binary) << "B1";
        std::ofstream(rdir / "coex-00002-of-00003.gguf", std::ios::binary) << "B2";
        std::ofstream(rdir / "coex-00003-of-00003.gguf", std::ios::binary) << "B3";
        // Single `m.gguf` colliding with split `m.gguf-00001-of-00002.gguf`
        std::ofstream(rdir / "m.gguf", std::ios::binary) << "SINGLE";
        std::ofstream(rdir / "m.gguf-00001-of-00002.gguf", std::ios::binary) << "SP1";
        std::ofstream(rdir / "m.gguf-00002-of-00002.gguf", std::ios::binary) << "SP2";
        // Repo-slug vs root model conflict (`org__demo/` + `org__demo.gguf`)
        std::ofstream(rdir / "org__demo.gguf", std::ios::binary) << "ROOT_DEMO";
        std::ofstream(rdir / "org__demo" / "inner.gguf", std::ios::binary) << "INNER_DEMO";
        // Multi-model subdir (`org__multi/a.gguf` + `a.gguf.vx_rev` + `b.gguf`)
        std::ofstream(rdir / "org__multi" / "a.gguf", std::ios::binary) << "MA";
        std::ofstream(rdir / "org__multi" / "a.gguf.vx_rev", std::ios::binary) << "revA";
        std::ofstream(rdir / "org__multi" / "b.gguf", std::ios::binary) << "MB";
      }

      const auto scanned = axd::cli::scan_models_dir(rdir);
      auto has_id = [&](std::string_view id) {
        return std::any_of(scanned.begin(), scanned.end(), [&](const auto& b) { return b.model_id == id; });
      };
      AXD_EXPECT(!has_id("broken-00001-of-00002") && !has_id("broken"),
                 "R12: incomplete local split GGUF is rejected by scan_models_dir");
      AXD_EXPECT(has_id("coex-00001-of-00002") && has_id("coex-00001-of-00003"),
                 "R12: coexisting (stem, 2) and (stem, 3) splits get distinct invariant shard-1 stem IDs");

      // Explicit :filter that matches nothing returns empty instead of picking an unrelated model
      const auto no_match = axd::cli::discover_local_bundle(rdir, false, false, rdir, "nonexistent-quant");
      AXD_EXPECT(no_match.model_path.empty(),
                 "R12: discover_local_bundle with unmatched explicit :filter does not silently fall back");

      std::string rem_id, rem_err;
      // Bare `m.gguf` collides with split `m.gguf-00001-of-00002.gguf` display_name -> MUST refuse!
      AXD_EXPECT(!axd::cli::remove_cached_bundle("m.gguf", rem_id, rem_err, rdir) &&
                     rem_err.find("ambiguous") != std::string::npos,
                 "R12: remove_cached_bundle refuses bare m.gguf colliding with split m.gguf-00001-of-00002");
      // Repo-slug vs model-ID conflict -> MUST refuse bare `org__demo` and `org/demo`, accept explicit `hf:org/demo`!
      AXD_EXPECT(!axd::cli::remove_cached_bundle("org__demo", rem_id, rem_err, rdir) &&
                     rem_err.find("hf:org/repo") != std::string::npos,
                 "R12: remove_cached_bundle refuses ambiguous org__demo matching both repo dir and root model");
      AXD_EXPECT(axd::cli::remove_cached_bundle("hf:org/demo", rem_id, rem_err, rdir) &&
                     !fs::exists(rdir / "org__demo", ec) && fs::exists(rdir / "org__demo.gguf", ec),
                 "R12: explicit hf:org/demo deletes repo dir without touching root org__demo.gguf");

      // Trailing-slash and `.` cache dir paths resolve via OS canonical path
      const fs::path trailing_slash = rdir / "";
      const fs::path dot_root = rdir / ".";
      AXD_EXPECT(axd::cli::remove_cached_bundle("coex-00001-of-00002", rem_id, rem_err, trailing_slash) &&
                     !fs::exists(rdir / "coex-00001-of-00002.gguf", ec) &&
                     !fs::exists(rdir / "coex-00002-of-00002.gguf", ec) &&
                     fs::exists(rdir / "coex-00001-of-00003.gguf", ec),
                 "R12: trailing-slash rm removes only target (stem, 2) split shards");
      // Remaining (coex, 3) split keeps invariant ID `coex-00001-of-00003` (never shifts to `coex`)
      const auto after_del = axd::cli::scan_models_dir(rdir);
      AXD_EXPECT(std::any_of(after_del.begin(), after_del.end(),
                             [](const auto& b) { return b.model_id == "coex-00001-of-00003"; }),
                 "R12: deleting coexisting split leaves sibling's invariant shard-1 stem ID unchanged");

      // Multi-model subdir: deleting `a` deletes ONLY `a.gguf` + `a.gguf.vx_rev`, preserving `b.gguf`; deleting `b` prunes empty subdir
      AXD_EXPECT(axd::cli::remove_cached_bundle("a", rem_id, rem_err, dot_root) &&
                     !fs::exists(rdir / "org__multi" / "a.gguf", ec) &&
                     !fs::exists(rdir / "org__multi" / "a.gguf.vx_rev", ec) &&
                     fs::exists(rdir / "org__multi" / "b.gguf", ec),
                 "R12: removing single model in multi-model subdir preserves sibling models and cleans .vx_rev");
      AXD_EXPECT(axd::cli::remove_cached_bundle("org__multi/b", rem_id, rem_err, rdir) &&
                     !fs::exists(rdir / "org__multi", ec),
                 "R12: removing last model in subdir prunes empty directory");

      fs::remove_all(rdir, ec);
    }

    // 6) Codex R1 P0/P1 Hardening Regressions (Part A):
    //    - P0-1: Cache-external symlink/junction deletion guard
    //    - AXD P0-2: Stable directory-qualified IDs + bare rm ambiguity rules
    //    - AXD P0-3: Duplicate split shard index rejection
    //    - P1-2 & P1-3: --ctx auto throw recovery (llama3-70b 12GB, qwen3-32b 32-slot FP16, manual 75:25 split, gemma4-12b paged pool)
    //    - P1-4 & P1-5: FITQ tokenizer.json + HF @revision parsing & offline mismatch refusal
    //    - AXD P1-6: Vision projector auto-discovery strict architecture match (reject clip / gemma4_vision)
    //    - VXD P1-6 + AXD P1-9 + AXD P1-10 + P1-10: parallel_tool_calls:false, response.incomplete SSE, interleaved Text->Tool->Text, WebUI multi-tab + auto-load
    {
      const fs::path p0dir = fs::temp_directory_path() / ("axd_codex_r1_" + std::to_string(vx::platform::now_ns()));
      const fs::path cache_d = p0dir / "cache";
      const fs::path outside_d = p0dir / "outside_secret";
      std::error_code ec;
      fs::remove_all(p0dir, ec);
      fs::create_directories(cache_d, ec);
      fs::create_directories(outside_d, ec);
      { std::ofstream(outside_d / "secret.gguf", std::ios::binary) << "DO_NOT_DELETE"; }

      // P0-1: Symlink / Windows NTFS Junction escape guard
      const fs::path link_repo = cache_d / "ext__repo";
      bool link_created = false;
#if defined(_WIN32)
      {
        const std::string cmd = "cmd /c mklink /J \"" + vx::platform::path_to_utf8(link_repo) + "\" \"" +
                                vx::platform::path_to_utf8(outside_d) + "\" >NUL 2>&1";
        link_created = (std::system(cmd.c_str()) == 0);
      }
#else
      fs::create_directory_symlink(outside_d, link_repo, ec);
      link_created = !ec;
#endif
      if (link_created) {
        std::string rid, rerr;
        AXD_EXPECT(!axd::cli::remove_cached_bundle("hf:ext/repo", rid, rerr, cache_d) &&
                       fs::exists(outside_d / "secret.gguf", ec),
                   "P0-1: remove_cached_bundle(hf:ext/repo) refuses cache-external symlink/junction");
        AXD_EXPECT(!axd::cli::remove_cached_bundle("ext__repo/secret", rid, rerr, cache_d) &&
                       fs::exists(outside_d / "secret.gguf", ec),
                   "P0-1: remove_cached_bundle(ext__repo/secret) refuses deleting file inside external symlink/junction");
        fs::remove(link_repo, ec);
      }

      // AXD P0-2: Stable directory-qualified IDs (b__repo/m never shifts when a__repo/m is added)
      fs::create_directories(cache_d / "b__repo", ec);
      { std::ofstream(cache_d / "b__repo" / "m.gguf", std::ios::binary) << "MB"; }
      const auto scan1 = axd::cli::scan_models_dir(cache_d);
      AXD_EXPECT(scan1.size() == 1 && scan1[0].model_id == "b__repo/m",
                 "AXD P0-2: lone subdir model gets stable directory-qualified ID 'b__repo/m'");
      fs::create_directories(cache_d / "a__repo", ec);
      { std::ofstream(cache_d / "a__repo" / "m.gguf", std::ios::binary) << "MA"; }
      const auto scan2 = axd::cli::scan_models_dir(cache_d);
      AXD_EXPECT(scan2.size() == 2 &&
                     std::any_of(scan2.begin(), scan2.end(), [](const auto& b) { return b.model_id == "a__repo/m"; }) &&
                     std::any_of(scan2.begin(), scan2.end(), [](const auto& b) { return b.model_id == "b__repo/m"; }),
                 "AXD P0-2: adding a__repo/m.gguf never shifts b__repo/m's ID");
      std::string rid, rerr;
      AXD_EXPECT(!axd::cli::remove_cached_bundle("m", rid, rerr, cache_d) &&
                     rerr.find("ambiguous") != std::string::npos,
                 "AXD P0-2: bare rm 'm' refuses when ambiguous across subdirs");
      { std::ofstream(cache_d / "m.gguf", std::ios::binary) << "MROOT"; }
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", rid, rerr, cache_d) && rid == "m" &&
                     !fs::exists(cache_d / "m.gguf", ec) &&
                     fs::exists(cache_d / "a__repo" / "m.gguf", ec) &&
                     fs::exists(cache_d / "b__repo" / "m.gguf", ec),
                 "AXD P0-2: bare rm 'm' deletes ONLY exact root match when root m.gguf exists");
      AXD_EXPECT(axd::cli::remove_cached_bundle("b__repo/m", rid, rerr, cache_d) && rid == "b__repo/m" &&
                     !fs::exists(cache_d / "b__repo" / "m.gguf", ec) &&
                     fs::exists(cache_d / "a__repo" / "m.gguf", ec),
                 "AXD P0-2: qualified rm 'b__repo/m' deletes only b__repo/m");
      AXD_EXPECT(axd::cli::remove_cached_bundle("m", rid, rerr, cache_d) && rid == "a__repo/m" &&
                     !fs::exists(cache_d / "a__repo" / "m.gguf", ec),
                 "AXD P0-2: bare rm 'm' succeeds when strictly unique across cache");

      // AXD P0-3: Duplicate split shard index detection (remote selection + local case-sensitive FS)
      bool threw_dup_split = false;
      try {
        (void)axd::cli::expand_and_validate_split_selection(
            {"m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-00002-of-00002.GGUF"},
            {"m-00001-of-00002.gguf"});
      } catch (const std::exception&) {
        threw_dup_split = true;
      }
      AXD_EXPECT(threw_dup_split, "AXD P0-3: expand_and_validate_split_selection rejects duplicate shard index");
#if !defined(_WIN32)
      {
        const fs::path dup_d = p0dir / "dup_split";
        fs::create_directories(dup_d, ec);
        std::ofstream(dup_d / "d-00001-of-00002.gguf", std::ios::binary) << "1";
        std::ofstream(dup_d / "d-00002-of-00002.gguf", std::ios::binary) << "2a";
        std::ofstream(dup_d / "d-00002-of-00002.GGUF", std::ios::binary) << "2b";
        AXD_EXPECT(axd::cli::scan_models_dir(dup_d).empty(),
                   "AXD P0-3: local scan_models_dir rejects duplicate split shard index");
        AXD_EXPECT(!axd::cli::remove_cached_bundle("d-00001-of-00002", rid, rerr, dup_d),
                   "AXD P0-3: remove_cached_bundle refuses duplicate split shard group");
      }
#endif

      // AXD P1-6: Vision projector auto-discovery rejects unsupported clip & gemma4_vision mmproj
      auto write_mini_gguf2 = [](const fs::path& path, const std::vector<std::pair<std::string, std::string>>& kvs) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        auto wu32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
        auto wu64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
        auto wstr = [&](const std::string& s) {
          wu64(static_cast<uint64_t>(s.size()));
          out.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        out.write("GGUF", 4);
        wu32(3);
        wu64(0);
        wu64(static_cast<uint64_t>(kvs.size()));
        for (const auto& [k, v] : kvs) {
          wstr(k);
          wu32(8);
          wstr(v);
        }
      };
      {
        const fs::path v_clip = p0dir / "v_clip";
        const fs::path v_g4 = p0dir / "v_g4";
        fs::create_directories(v_clip, ec);
        fs::create_directories(v_g4, ec);
        write_mini_gguf2(v_clip / "llama-8b.gguf", {{"general.architecture", "llama"}});
        write_mini_gguf2(v_clip / "mmproj-clip.gguf", {{"general.architecture", "clip"}});
        write_mini_gguf2(v_g4 / "gemma4-12b.gguf", {{"general.architecture", "gemma4"}});
        write_mini_gguf2(v_g4 / "mmproj-gemma4.gguf", {{"general.architecture", "gemma4_vision"}});
        const auto bc = axd::cli::discover_local_bundle(v_clip);
        const auto bg = axd::cli::discover_local_bundle(v_g4);
        AXD_EXPECT(bc.vision_path.empty() && bg.vision_path.empty(),
                   "AXD P1-6: Dense auto-discovery rejects unsupported clip & gemma4_vision mmproj architectures");
      }

      // P1-4 & P1-5: HF @revision parsing + offline revision mismatch guard + FITQ tokenizer.json guard
      {
        const auto hr = axd::cli::parse_hf_spec("hf:org/revtest@v1.0:Q4_K_M");
        const auto hd = axd::cli::parse_hf_spec("hf:org/revtest");
        AXD_EXPECT(hr.valid && hr.explicit_revision && hr.revision == "v1.0" && hr.quant_filter == "Q4_K_M",
                   "P1-5: parse_hf_spec marks explicit @revision cleanly");
        AXD_EXPECT(hd.valid && !hd.explicit_revision && hd.revision == "main",
                   "P1-5: parse_hf_spec leaves default revision non-explicit");

        const fs::path rev_repo = cache_d / "org__revtest";
        fs::create_directories(rev_repo, ec);
        {
          std::ofstream(rev_repo / "m-Q4_K_M.gguf", std::ios::binary) << "MODEL";
          std::ofstream(rev_repo / "m-Q4_K_M.gguf.vx_rev", std::ios::binary)
              << "0123456789abcdef0123456789abcdef01234567|oid|5\nref=v1.0\n";
        }
        axd::cli::PullOptions popts;
        popts.cache_dir = cache_d;
        popts.api_base = "http://127.0.0.1:0";  // Force instant offline path (no Windows TCP SYN retry)
        popts.quiet = true;
        const auto p_ok = axd::cli::pull_hf_model("hf:org/revtest@v1.0", popts);
        const auto p_sha = axd::cli::pull_hf_model("hf:org/revtest@0123456789abcdef0123456789abcdef01234567", popts);
        const auto p_bad = axd::cli::pull_hf_model("hf:org/revtest@v2.0", popts);
        AXD_EXPECT(p_ok.ok && p_sha.ok && !p_bad.ok,
                   "P1-5: offline fallback honors explicit @revision/@sha and rejects mismatched revision");

        const fs::path fitq_repo = cache_d / "org__fitqtest";
        fs::create_directories(fitq_repo, ec);
        { std::ofstream(fitq_repo / "m-FITQ_T3P5.fitq", std::ios::binary) << "FITQDATA"; }
        const auto f_miss = axd::cli::pull_hf_model("hf:org/fitqtest", popts);
        AXD_EXPECT(!f_miss.ok, "P1-4: FITQ offline fallback refuses bundle missing tokenizer.json");
        { std::ofstream(fitq_repo / "tokenizer.json", std::ios::binary) << "{}"; }
        const auto f_ok = axd::cli::pull_hf_model("hf:org/fitqtest", popts);
        AXD_EXPECT(f_ok.ok && f_ok.bundle.is_fitq, "P1-4: FITQ offline fallback succeeds when tokenizer.json is present");
      }

      // P1-2 & P1-3: Planner --ctx auto throw recovery, compact tiers, manual 75:25 split, and paged KV pool coupling
      {
        // llama3-70b on RTX 3060 12GB (drafter=0) -> catches >10.61 GiB throw and succeeds with >=4096 (16384)
        const auto l70 = axd::model::make_preset_spec("llama3-70b");
        const auto rtx3060 = axd::plan::make_preset_card("rtx3060-12g");
        axd::plan::PlanOptions po70;
        po70.kv_fp8_or_q8 = true;
        po70.drafter_vram_bytes = 0;
        const auto rec70 = axd::plan::recommend_auto_context_length(l70, rtx3060, po70);
        po70.max_context = rec70.recommended_context;
        const auto sp70 = axd::plan::build_split_plan(l70, rtx3060, po70);
        AXD_EXPECT(rec70.recommended_context >= 4096 && sp70.attn_layers_in_vram == l70.n_layer &&
                       sp70.total_vram_used_bytes <= sp70.usable_vram_budget,
                   "P1-2: llama3-70b on RTX 3060 12GB --ctx auto recovers from oversized-tier throw and fits VRAM");

        // qwen3-32b on RTX 3090 24GB, 32 slots, FP16 KV -> picks compact Full-VRAM ctx=512 (even with null extra_fit_check!)
        const auto q32 = axd::model::make_preset_spec("qwen3-32b");
        const auto rtx3090 = axd::plan::make_preset_card("rtx3090-24g");
        axd::plan::PlanOptions po32;
        po32.max_slots = 32;
        po32.kv_fp8_or_q8 = false;
        po32.kv_fp4 = false;
        const auto rec32 = axd::plan::recommend_auto_context_length(q32, rtx3090, po32);
        po32.max_context = rec32.recommended_context;
        const auto sp32 = axd::plan::build_split_plan(q32, rtx3090, po32);
        AXD_EXPECT(rec32.recommended_context == 512 && sp32.ffn_vram_ratio >= 0.999 &&
                       sp32.total_vram_used_bytes <= sp32.usable_vram_budget,
                   "P1-2: qwen3-32b 32-slot FP16 on RTX 3090 24GB --ctx auto selects compact Full-VRAM ctx=512");

        // qwen3-32b on RTX 3060 12GB, 32 slots, FP16 KV -> picks compact hybrid ctx=512 (no Full-VRAM tier exists)
        const auto rec32_12g = axd::plan::recommend_auto_context_length(q32, rtx3060, po32);
        po32.max_context = rec32_12g.recommended_context;
        const auto sp32_12g = axd::plan::build_split_plan(q32, rtx3060, po32);
        AXD_EXPECT(rec32_12g.recommended_context == 512 && sp32_12g.attn_layers_in_vram == q32.n_layer &&
                       sp32_12g.total_vram_used_bytes <= sp32_12g.usable_vram_budget,
                   "P1-2: qwen3-32b 32-slot FP16 on RTX 3060 12GB --ctx auto selects compact hybrid ctx=512");

        // Manual 75:25 --tensor-split on 2x 12GB -> GPU 0 never exceeds per-GPU usable VRAM!
        axd::plan::PlanOptions po_split;
        po_split.kv_fp8_or_q8 = true;
        po_split.drafter_vram_bytes = 0;
        po_split.devices = {0, 1};
        po_split.gpu_share = {0.75, 0.25};
        po_split.device_vram_free_bytes = {rtx3060.vram_free_bytes, rtx3060.vram_free_bytes};
        const auto rec_sp = axd::plan::recommend_auto_context_length(l70, rtx3060, po_split);
        po_split.max_context = rec_sp.recommended_context;
        const auto sp_man = axd::plan::build_split_plan(l70, rtx3060, po_split);
        bool all_gpus_ok = (sp_man.per_device_budgets.size() == 2);
        for (const auto& b : sp_man.per_device_budgets) {
          if (b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes > b.usable_vram_bytes) all_gpus_ok = false;
        }
        AXD_EXPECT(all_gpus_ok && sp_man.attn_layers_in_vram == l70.n_layer,
                   "P1-2: manual 75:25 split on 2x12GB respects per-GPU usable VRAM on both GPUs");

        // Impossible VRAM envelope throws cleanly instead of silently returning broken fallback
        axd::plan::HardwareEnvelope tiny_hw = rtx3060;
        tiny_hw.vram_total_bytes = 1024ull * 1024 * 1024;
        tiny_hw.vram_free_bytes = 1024ull * 1024 * 1024;
        bool threw_impossible = false;
        try {
          (void)axd::plan::recommend_auto_context_length(l70, tiny_hw, po70);
        } catch (const std::exception&) {
          threw_impossible = true;
        }
        AXD_EXPECT(threw_impossible, "P1-2: --ctx auto throws cleanly when no context down to 128 fits");

        // P1-3: Unified Dense server --ctx auto + paged_kv_pool_tokens coupling (gemma4-12b, RTX 3060 12GB, 5 slots)
        const auto g12 = axd::model::make_preset_spec("gemma4-12b");
        axd::plan::PlanOptions po_g12;
        po_g12.kv_fp8_or_q8 = true;
        po_g12.max_slots = 6;
        po_g12.drafter_vram_bytes = 0;
        const auto res_pool = axd::plan::resolve_auto_context_and_paged_pool(
            g12, rtx3060, po_g12, /*user_slots=*/5, /*ctx_is_auto=*/true, /*explicit_ctx=*/4096,
            /*has_explicit_pool=*/false, /*explicit_pool=*/0);
        po_g12.max_context = res_pool.context;
        po_g12.paged_kv_pool_tokens = res_pool.paged_kv_pool_tokens;
        const auto sp_g12 = axd::plan::build_split_plan(g12, rtx3060, po_g12);
        AXD_EXPECT(sp_g12.total_vram_used_bytes <= sp_g12.usable_vram_budget &&
                       sp_g12.attn_layers_in_vram == g12.n_layer && res_pool.paged_kv_pool_tokens >= res_pool.context,
                   "P1-3: resolve_auto_context_and_paged_pool picks a (ctx, paged_pool) pair that fits usable VRAM");

        // R2 P1-2: gemma4-12b on A100 80GB, 5 slots -> ctx=131072 MUST have pool >= 131072 with zero std::clamp UB!
        const auto a100 = axd::plan::make_preset_card("a100-80g");
        AXD_EXPECT(axd::plan::compute_auto_paged_kv_pool_tokens(5, 131072) == 131072 &&
                       axd::plan::compute_auto_paged_kv_pool_tokens(5, 8192) == 40960 &&
                       axd::plan::compute_auto_paged_kv_pool_tokens(5, 16384) == 65536,
                   "R2 P1-2: compute_auto_paged_kv_pool_tokens handles ctx=131072 without lo>hi clamp UB");
        axd::plan::PlanOptions po_a100;
        po_a100.kv_fp8_or_q8 = true;
        po_a100.max_slots = 6;
        po_a100.drafter_vram_bytes = 0;
        const auto res_a100 = axd::plan::resolve_auto_context_and_paged_pool(
            g12, a100, po_a100, /*user_slots=*/5, /*ctx_is_auto=*/true, /*explicit_ctx=*/4096,
            /*has_explicit_pool=*/false, /*explicit_pool=*/0);
        po_a100.max_context = res_a100.context;
        po_a100.paged_kv_pool_tokens = res_a100.paged_kv_pool_tokens;
        const auto sp_a100 = axd::plan::build_split_plan(g12, a100, po_a100);
        AXD_EXPECT(res_a100.context == 131072 && res_a100.paged_kv_pool_tokens == 131072 &&
                       sp_a100.total_vram_used_bytes <= sp_a100.usable_vram_budget &&
                       sp_a100.attn_layers_in_vram == g12.n_layer &&
                       sp_a100.pinned_head_vram_bytes >= g12.bytes_head + g12.bytes_norms,
                   "R2 P1-2: gemma4-12b on A100 80GB 5-slot --ctx auto selects ctx=131072 with pool=131072 parity");
      }

      // R2 P1-3: Online /revision/main resolves SHA B -> /tree/SHA_B fails -> offline fallback MUST reject cached SHA A!
      // Also verifies mismatched companion (drafter) revision is rejected!
      {
        const std::string sha_a = "0123456789abcdef0123456789abcdef01234567";
        const std::string sha_b = "fedcba9876543210fedcba9876543210fedcba98";
        const fs::path r2_cache = p0dir / "r2_p13_cache";
        const fs::path r2_repo = r2_cache / "org__shatest";
        fs::create_directories(r2_repo, ec);
        {
          std::ofstream(r2_repo / "main-Q4_K_M.gguf", std::ios::binary) << "GGUF_MAIN";
          std::ofstream(r2_repo / "main-Q4_K_M.gguf.vx_rev", std::ios::binary) << sha_a << "|deadbeef\nref=main\n";
          std::ofstream(r2_repo / "main-dflash-Q8_0.gguf", std::ios::binary) << "GGUF_DRAFT";
          std::ofstream(r2_repo / "main-dflash-Q8_0.gguf.vx_rev", std::ios::binary) << sha_a << "|cafebabe\nref=main\n";
        }
#if defined(_WIN32)
        WSADATA wsa_data{};
        (void)WSAStartup(MAKEWORD(2, 2), &wsa_data);
        using SockT = SOCKET;
        const SockT kInvalid = INVALID_SOCKET;
        auto close_sock = [](SockT s) { closesocket(s); };
#else
        using SockT = int;
        const SockT kInvalid = -1;
        auto close_sock = [](SockT s) { ::close(s); };
#endif
        SockT srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv != kInvalid) {
          sockaddr_in addr{};
          addr.sin_family = AF_INET;
          addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
          addr.sin_port = 0;
          int bind_ok = ::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
          socklen_t alen = sizeof(addr);
          int sn_ok = (bind_ok == 0) ? ::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) : -1;
          int lis_ok = (sn_ok == 0) ? ::listen(srv, 16) : -1;
          if (lis_ok == 0) {
            const uint16_t port = ntohs(addr.sin_port);
            std::atomic<bool> stop_mock{false};
            std::mutex sha_mu;
            std::string served_sha = sha_b;
            std::thread mock_th([&]() {
              while (!stop_mock.load(std::memory_order_acquire)) {
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(srv, &rfds);
                timeval tv{0, 50000};
                const int sel = ::select(static_cast<int>(srv) + 1, &rfds, nullptr, nullptr, &tv);
                if (sel <= 0) continue;
                SockT cs = ::accept(srv, nullptr, nullptr);
                if (cs == kInvalid) continue;
                char rbuf[2048]{};
                const int n = static_cast<int>(::recv(cs, rbuf, sizeof(rbuf) - 1, 0));
                std::string req_str(rbuf, n > 0 ? static_cast<size_t>(n) : 0u);
                std::string resp;
                if (req_str.find("/revision/main") != std::string::npos) {
                  std::string cur_sha;
                  { std::lock_guard<std::mutex> lk(sha_mu); cur_sha = served_sha; }
                  const std::string body = "{\"sha\":\"" + cur_sha + "\"}";
                  resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                } else {
                  const std::string body = "tree unavailable";
                  resp = "HTTP/1.1 404 Not Found\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                }
                (void)::send(cs, resp.data(), static_cast<int>(resp.size()), 0);
                close_sock(cs);
              }
            });

            axd::cli::PullOptions popts_r2;
            popts_r2.cache_dir = r2_cache;
            popts_r2.api_base = "http://127.0.0.1:" + std::to_string(port);
            popts_r2.quiet = true;

            // Case 1: /revision/main -> SHA_B, /tree/SHA_B -> 500 -> MUST reject cached SHA_A even though ref=main!
            const auto p_stale = axd::cli::pull_hf_model("hf:org/shatest@main", popts_r2);
            AXD_EXPECT(!p_stale.ok,
                       "R2 P1-3: offline fallback rejects cached SHA_A when /revision/main already resolved SHA_B");

            // Case 2: /revision/main -> SHA_A, /tree/SHA_A -> 500 -> succeeds when BOTH main and drafter match SHA_A!
            { std::lock_guard<std::mutex> lk(sha_mu); served_sha = sha_a; }
            const auto p_match = axd::cli::pull_hf_model("hf:org/shatest@main", popts_r2);
            AXD_EXPECT(p_match.ok && !p_match.bundle.drafter_path.empty(),
                       "R2 P1-3: offline fallback succeeds when main + companion drafter both match resolved SHA_A");

            // Case 3: companion drafter has mismatched SHA -> MUST reject!
            { std::ofstream(r2_repo / "main-dflash-Q8_0.gguf.vx_rev", std::ios::binary | std::ios::trunc) << sha_b << "|cafebabe\nref=main\n"; }
            const auto p_bad_comp = axd::cli::pull_hf_model("hf:org/shatest@main", popts_r2);
            AXD_EXPECT(!p_bad_comp.ok,
                       "R2 P1-3: offline fallback rejects bundle when auto-selected companion drafter has mismatched SHA");

            // Case 4 (R3 P1-7): Even when /revision/main fails completely offline (`require_exact_sha=false`),
            // mixed-commit bundle (main SHA_A + drafter SHA_B, both ref=main) MUST STILL BE REJECTED!
            axd::cli::PullOptions popts_offline = popts_r2;
            popts_offline.api_base = "http://127.0.0.1:0";
            const auto p_mixed_offline = axd::cli::pull_hf_model("hf:org/shatest@main", popts_offline);
            AXD_EXPECT(!p_mixed_offline.ok,
                       "R3 P1-7: offline fallback rejects mixed-commit bundle (SHA_A main + SHA_B drafter) even when /revision/main fails");

            // Case 5 (R3 P1-7): Online verified SHA cache hit when commit moves SHA_A -> SHA_B (same file blob SHA-256)
            // MUST refresh `.vx_rev` line 1 to SHA_B instead of leaving stale SHA_A!
            const fs::path r3_cache = p0dir / "r3_p17_refresh";
            const fs::path r3_repo = r3_cache / "org__refresh";
            fs::create_directories(r3_repo, ec);
            const std::string blob_content = "GGUF_REFRESH_TEST_PAYLOAD";
            const fs::path main_f = r3_repo / "m-Q4_K_M.gguf";
            { std::ofstream(main_f, std::ios::binary) << blob_content; }
            // SHA-256 of "GGUF_REFRESH_TEST_PAYLOAD" computed via sha256_hex
            // Write stale SHA_A with matching ref=main first!
            const auto blob_sha = vx::core::sha256_hex(blob_content.data(), blob_content.size());
            { std::ofstream(r3_repo / "m-Q4_K_M.gguf.vx_rev", std::ios::binary) << sha_a << "|" << blob_sha << "\nref=main\n"; }

            stop_mock.store(true, std::memory_order_release);
            mock_th.join();
            close_sock(srv);
            srv = kInvalid;

            // Mini mock for Case 5 returning /revision/main -> SHA_B and /tree/SHA_B -> [m-Q4_K_M.gguf with blob_sha]
            SockT srv2 = ::socket(AF_INET, SOCK_STREAM, 0);
            if (srv2 != kInvalid) {
              sockaddr_in a2{};
              a2.sin_family = AF_INET;
              a2.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
              a2.sin_port = 0;
              socklen_t a2len = sizeof(a2);
              if (::bind(srv2, reinterpret_cast<sockaddr*>(&a2), sizeof(a2)) == 0 &&
                  ::getsockname(srv2, reinterpret_cast<sockaddr*>(&a2), &a2len) == 0 &&
                  ::listen(srv2, 16) == 0) {
                const uint16_t port2 = ntohs(a2.sin_port);
                std::atomic<bool> stop2{false};
                std::thread th2([&]() {
                  while (!stop2.load(std::memory_order_acquire)) {
                    fd_set rfds;
                    FD_ZERO(&rfds);
                    FD_SET(srv2, &rfds);
                    timeval tv{0, 50000};
                    if (::select(static_cast<int>(srv2) + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                    SockT cs = ::accept(srv2, nullptr, nullptr);
                    if (cs == kInvalid) continue;
                    char rb[2048]{};
                    const int rn = static_cast<int>(::recv(cs, rb, sizeof(rb) - 1, 0));
                    std::string rs(rb, rn > 0 ? static_cast<size_t>(rn) : 0u);
                    std::string body;
                    if (rs.find("/revision/main") != std::string::npos) {
                      body = "{\"sha\":\"" + sha_b + "\"}";
                    } else if (rs.find("/tree/" + sha_b) != std::string::npos) {
                      body = "[{\"type\":\"file\",\"path\":\"m-Q4_K_M.gguf\",\"size\":" +
                             std::to_string(blob_content.size()) +
                             ",\"lfs\":{\"oid\":\"" + blob_sha + "\",\"size\":" +
                             std::to_string(blob_content.size()) + "}}]";
                    } else {
                      body = "[]";
                    }
                    const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                             std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                    (void)::send(cs, resp.data(), static_cast<int>(resp.size()), 0);
                    close_sock(cs);
                  }
                });
                axd::cli::PullOptions popts_r3;
                popts_r3.cache_dir = r3_cache;
                popts_r3.api_base = "http://127.0.0.1:" + std::to_string(port2);
                popts_r3.quiet = true;
                const auto p_ref = axd::cli::pull_hf_model("hf:org/refresh@main", popts_r3);
                stop2.store(true, std::memory_order_release);
                th2.join();
                std::string rev_line1;
                { std::ifstream rf(r3_repo / "m-Q4_K_M.gguf.vx_rev"); std::getline(rf, rev_line1); }
                AXD_EXPECT(p_ref.ok && rev_line1.find(sha_b + "|" + blob_sha) == 0,
                           "R3 P1-7: verified SHA cache hit refreshes .vx_rev commit SHA from SHA_A to SHA_B atomically");

                // Case 6 (R4 P1-5): FITQ main cache-hit + tokenizer.json download failure MUST NOT
                // mutate model.fitq.vx_rev from SHA_A to SHA_B — existing offline SHA_A cache stays usable!
                const fs::path r4_p15_cache = p0dir / "r4_p15_fitq";
                const fs::path r4_p15_repo = r4_p15_cache / "org__fitqatom";
                fs::create_directories(r4_p15_repo, ec);
                const std::string fitq_blob = "FITQ_ATOMIC_WEIGHTS_BLOB";
                const std::string tok_a_blob = "{\"version\":\"1.0\",\"rev\":\"A\"}";
                const std::string tok_b_blob = "{\"version\":\"1.0\",\"rev\":\"B_NEW\"}";
                const std::string fitq_sha = vx::core::sha256_hex(fitq_blob.data(), fitq_blob.size());
                const std::string tok_a_sha = vx::core::sha256_hex(tok_a_blob.data(), tok_a_blob.size());
                const std::string tok_b_sha = vx::core::sha256_hex(tok_b_blob.data(), tok_b_blob.size());
                { std::ofstream(r4_p15_repo / "model.fitq", std::ios::binary) << fitq_blob; }
                { std::ofstream(r4_p15_repo / "model.fitq.vx_rev", std::ios::binary) << sha_a << "|" << fitq_sha << "\nref=main\n"; }
                { std::ofstream(r4_p15_repo / "tokenizer.json", std::ios::binary) << tok_a_blob; }
                { std::ofstream(r4_p15_repo / "tokenizer.json.vx_rev", std::ios::binary) << sha_a << "|" << tok_a_sha << "\nref=main\n"; }

                SockT srv3 = ::socket(AF_INET, SOCK_STREAM, 0);
                if (srv3 != kInvalid) {
                  sockaddr_in a3{};
                  a3.sin_family = AF_INET;
                  a3.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                  a3.sin_port = 0;
                  socklen_t a3len = sizeof(a3);
                  if (::bind(srv3, reinterpret_cast<sockaddr*>(&a3), sizeof(a3)) == 0 &&
                      ::getsockname(srv3, reinterpret_cast<sockaddr*>(&a3), &a3len) == 0 &&
                      ::listen(srv3, 16) == 0) {
                    const uint16_t port3 = ntohs(a3.sin_port);
                    std::atomic<bool> stop3{false};
                    std::thread th3([&]() {
                      while (!stop3.load(std::memory_order_acquire)) {
                        fd_set rfds;
                        FD_ZERO(&rfds);
                        FD_SET(srv3, &rfds);
                        timeval tv{0, 50000};
                        if (::select(static_cast<int>(srv3) + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                        SockT cs = ::accept(srv3, nullptr, nullptr);
                        if (cs == kInvalid) continue;
                        char rb[2048]{};
                        const int rn = static_cast<int>(::recv(cs, rb, sizeof(rb) - 1, 0));
                        std::string rs(rb, rn > 0 ? static_cast<size_t>(rn) : 0u);
                        std::string resp;
                        if (rs.find("/revision/main") != std::string::npos) {
                          const std::string body = "{\"sha\":\"" + sha_b + "\"}";
                          resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                        } else if (rs.find("/tree/" + sha_b) != std::string::npos) {
                          const std::string body =
                              "[{\"type\":\"file\",\"path\":\"model.fitq\",\"size\":" + std::to_string(fitq_blob.size()) +
                              ",\"lfs\":{\"oid\":\"" + fitq_sha + "\",\"size\":" + std::to_string(fitq_blob.size()) + "}},"
                              "{\"type\":\"file\",\"path\":\"tokenizer.json\",\"size\":" + std::to_string(tok_b_blob.size()) +
                              ",\"lfs\":{\"oid\":\"" + tok_b_sha + "\",\"size\":" + std::to_string(tok_b_blob.size()) + "}}]";
                          resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                        } else {
                          resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
                        }
                        (void)::send(cs, resp.data(), static_cast<int>(resp.size()), 0);
                        close_sock(cs);
                      }
                    });
                    axd::cli::PullOptions popts_p15;
                    popts_p15.cache_dir = r4_p15_cache;
                    popts_p15.api_base = "http://127.0.0.1:" + std::to_string(port3);
                    popts_p15.quiet = true;
                    const auto p_fail = axd::cli::pull_hf_model("hf:org/fitqatom@main", popts_p15);
                    stop3.store(true, std::memory_order_release);
                    th3.join();
                    std::string m_rev1, t_rev1;
                    { std::ifstream rf(r4_p15_repo / "model.fitq.vx_rev"); std::getline(rf, m_rev1); }
                    { std::ifstream rf(r4_p15_repo / "tokenizer.json.vx_rev"); std::getline(rf, t_rev1); }
                    axd::cli::PullOptions popts_p15_off = popts_p15;
                    popts_p15_off.api_base = "http://127.0.0.1:0";
                    const auto p_off = axd::cli::pull_hf_model("hf:org/fitqatom@main", popts_p15_off);
                    AXD_EXPECT(!p_fail.ok &&
                                   m_rev1.find(sha_a + "|" + fitq_sha) == 0 &&
                                   t_rev1.find(sha_a + "|" + tok_a_sha) == 0 &&
                                   !fs::exists(r4_p15_repo / "model.fitq.vx_rev.vx_dl", ec) &&
                                   p_off.ok,
                               "R4 P1-5: failed tokenizer download preserves SHA_A model.fitq.vx_rev atomically so offline cache stays usable");
                  }
                  close_sock(srv3);
                }

                // Case 7 (R4 P1-6): File replaced while Pull C waits on RepoPullLock MUST force
                // re-validation & download inside lock instead of stamping SHA_C onto Rev B bytes!
                const fs::path r4_p16_cache = p0dir / "r4_p16_lockrace";
                const fs::path r4_p16_repo = r4_p16_cache / "org__lockrace";
                fs::create_directories(r4_p16_repo, ec);
                const std::string sha_c = "cccccccccccccccccccccccccccccccccccccccc";
                const std::string blob_c = "GGUF_REV_C_BYTES_ORIGINAL";
                const std::string blob_b = "GGUF_REV_B_DIFFERENT_BYTES_REPLACED";
                const std::string sha_c_blob = vx::core::sha256_hex(blob_c.data(), blob_c.size());
                const std::string sha_b_blob = vx::core::sha256_hex(blob_b.data(), blob_b.size());
                { std::ofstream(r4_p16_repo / "m-Q4_K_M.gguf", std::ios::binary) << blob_c; }
                { std::ofstream(r4_p16_repo / "m-Q4_K_M.gguf.vx_rev", std::ios::binary) << sha_a << "|" << sha_c_blob << "\nref=main\n"; }

                SockT srv4 = ::socket(AF_INET, SOCK_STREAM, 0);
                if (srv4 != kInvalid) {
                  sockaddr_in a4{};
                  a4.sin_family = AF_INET;
                  a4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                  a4.sin_port = 0;
                  socklen_t a4len = sizeof(a4);
                  if (::bind(srv4, reinterpret_cast<sockaddr*>(&a4), sizeof(a4)) == 0 &&
                      ::getsockname(srv4, reinterpret_cast<sockaddr*>(&a4), &a4len) == 0 &&
                      ::listen(srv4, 16) == 0) {
                    const uint16_t port4 = ntohs(a4.sin_port);
                    std::atomic<bool> stop4{false};
                    std::atomic<bool> tree_served{false};
                    std::atomic<int> resolve_hits{0};
                    std::thread th4([&]() {
                      while (!stop4.load(std::memory_order_acquire)) {
                        fd_set rfds;
                        FD_ZERO(&rfds);
                        FD_SET(srv4, &rfds);
                        timeval tv{0, 50000};
                        if (::select(static_cast<int>(srv4) + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                        SockT cs = ::accept(srv4, nullptr, nullptr);
                        if (cs == kInvalid) continue;
                        char rb[2048]{};
                        const int rn = static_cast<int>(::recv(cs, rb, sizeof(rb) - 1, 0));
                        std::string rs(rb, rn > 0 ? static_cast<size_t>(rn) : 0u);
                        std::string body;
                        std::string ctype = "application/json";
                        if (rs.find("/revision/main") != std::string::npos) {
                          body = "{\"sha\":\"" + sha_c + "\"}";
                        } else if (rs.find("/tree/" + sha_c) != std::string::npos) {
                          body = "[{\"type\":\"file\",\"path\":\"m-Q4_K_M.gguf\",\"size\":" + std::to_string(blob_c.size()) +
                                 ",\"lfs\":{\"oid\":\"" + sha_c_blob + "\",\"size\":" + std::to_string(blob_c.size()) + "}}]";
                          tree_served.store(true, std::memory_order_release);
                        } else if (rs.find("/resolve/" + sha_c + "/m-Q4_K_M.gguf") != std::string::npos) {
                          resolve_hits.fetch_add(1, std::memory_order_acq_rel);
                          body = blob_c;
                          ctype = "application/octet-stream";
                        } else {
                          body = "[]";
                        }
                        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: " + ctype + "\r\nContent-Length: " +
                                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                        (void)::send(cs, resp.data(), static_cast<int>(resp.size()), 0);
                        close_sock(cs);
                      }
                    });

                    // Hold real OS-level `.vx_pull.lock` while Pull C runs pre-lock check and blocks on lock!
                    const fs::path lk_path = r4_p16_repo / ".vx_pull.lock";
#if defined(_WIN32)
                    HANDLE lk_h = CreateFileW(lk_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                                              FILE_ATTRIBUTE_NORMAL, nullptr);
                    OVERLAPPED lk_ov{};
                    const bool lk_ok = (lk_h != INVALID_HANDLE_VALUE) &&
                                       (LockFileEx(lk_h, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &lk_ov) != 0);
#else
                    int lk_fd = ::open(lk_path.c_str(), O_CREAT | O_RDWR, 0644);
                    const bool lk_ok = (lk_fd >= 0) && (::flock(lk_fd, LOCK_EX) == 0);
#endif
                    AXD_EXPECT(lk_ok, "R4 P1-6: test acquired OS RepoPullLock");
                    axd::cli::PullOptions popts_p16;
                    popts_p16.cache_dir = r4_p16_cache;
                    popts_p16.api_base = "http://127.0.0.1:" + std::to_string(port4);
                    popts_p16.quiet = true;
                    axd::cli::PullResult p_c{};
                    std::thread pull_c_th([&]() {
                      p_c = axd::cli::pull_hf_model("hf:org/lockrace@main", popts_p16);
                    });
                    for (int w = 0; w < 200 && !tree_served.load(std::memory_order_acquire); ++w) {
                      std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    // Give Pull C time to finish pre-lock SHA check on blob_c and block waiting on RepoPullLock
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    // Simulate Pull B replacing the live file with Rev B bytes before releasing lock!
                    { std::ofstream(r4_p16_repo / "m-Q4_K_M.gguf", std::ios::binary | std::ios::trunc) << blob_b; }
                    { std::ofstream(r4_p16_repo / "m-Q4_K_M.gguf.vx_rev", std::ios::binary | std::ios::trunc)
                          << sha_b << "|" << sha_b_blob << "\nref=main\n"; }
#if defined(_WIN32)
                    if (lk_h != INVALID_HANDLE_VALUE) {
                      (void)UnlockFileEx(lk_h, 0, MAXDWORD, MAXDWORD, &lk_ov);
                      CloseHandle(lk_h);
                    }
#else
                    if (lk_fd >= 0) {
                      (void)::flock(lk_fd, LOCK_UN);
                      ::close(lk_fd);
                    }
#endif
                    pull_c_th.join();
                    stop4.store(true, std::memory_order_release);
                    th4.join();

                    std::string final_bytes, final_rev1;
                    {
                      std::ifstream bf(r4_p16_repo / "m-Q4_K_M.gguf", std::ios::binary);
                      final_bytes.assign(std::istreambuf_iterator<char>(bf), std::istreambuf_iterator<char>());
                    }
                    { std::ifstream rf(r4_p16_repo / "m-Q4_K_M.gguf.vx_rev"); std::getline(rf, final_rev1); }
                    AXD_EXPECT(p_c.ok &&
                                   resolve_hits.load(std::memory_order_acquire) >= 1 &&
                                   final_bytes == blob_c &&
                                   final_rev1.find(sha_c + "|" + sha_c_blob) == 0,
                               "R4 P1-6: concurrent lock-holder replacement forces in-lock re-validation & download instead of stamping SHA_C onto Rev B bytes");
                  }
                  close_sock(srv4);
                }
              }
              close_sock(srv2);
            }
          }
          if (srv != kInvalid) close_sock(srv);
        }
      }

      // VXD P1-6 + AXD P1-9 + AXD P1-10 + R2 P1-6 + R2 P0-2/P1-1 WebUI
      {
        const auto anth_no_par = axd::server::JsonValue::parse(
            R"({"model":"m","max_tokens":64,"tool_choice":{"type":"auto","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"hi"}]})");
        axd::server::CanonicalChatRequest creq_a;
        std::string aerr;
        AXD_EXPECT(axd::server::parse_anthropic_messages_request(anth_no_par, creq_a, aerr) && !creq_a.parallel_tool_calls,
                   "VXD P1-6: Anthropic disable_parallel_tool_use=true sets parallel_tool_calls=false");

        const auto resp_no_par = axd::server::JsonValue::parse(
            R"({"model":"m","parallel_tool_calls":false,"input":"hi"})");
        axd::server::CanonicalChatRequest creq_r;
        std::string rerr;
        AXD_EXPECT(axd::server::parse_openai_responses_request(resp_no_par, nullptr, creq_r, rerr) && !creq_r.parallel_tool_calls,
                   "VXD P1-6: OpenAI Responses parallel_tool_calls=false propagates cleanly");

        // AXD P1-9 + R2 P1-6: Truncated Responses SSE emits event: response.incomplete (even with non-empty tool_calls!)
        {
          axd::server::ResponsesSseFormatter fmt_inc("resp_inc1", "m", 100);
          (void)fmt_inc.emit_text_delta("partial");
          axd::server::CanonicalChatResult cr_inc;
          cr_inc.content = "partial";
          cr_inc.finish_reason = "length";
          cr_inc.hit_max_tokens = true;
          const std::string ev_inc = fmt_inc.emit_completed(cr_inc);
          AXD_EXPECT(ev_inc.find("event: response.incomplete\n") != std::string::npos &&
                         ev_inc.find("\"type\":\"response.incomplete\"") != std::string::npos &&
                         ev_inc.find("\"status\":\"incomplete\"") != std::string::npos &&
                         ev_inc.find("\"reason\":\"max_output_tokens\"") != std::string::npos,
                     "AXD P1-9: ResponsesSseFormatter emits response.incomplete + incomplete_details on truncation");

          // Hitting max_output_tokens AFTER emitting a tool call (`finish_reason == "tool_calls"` + `hit_max_tokens == true`)
          axd::server::ResponsesSseFormatter fmt_tc_inc("resp_tc_inc", "m", 101);
          (void)fmt_tc_inc.emit_tool_call(axd::server::ToolCall{"call_t1", "lookup", R"({"q":"x"})"});
          (void)fmt_tc_inc.emit_text_delta("cut");
          axd::server::CanonicalChatResult cr_tc_inc;
          cr_tc_inc.content = "cut";
          cr_tc_inc.tool_calls = {axd::server::ToolCall{"call_t1", "lookup", R"({"q":"x"})"}};
          cr_tc_inc.finish_reason = "tool_calls";
          cr_tc_inc.hit_max_tokens = true;
          const std::string ev_tc_inc = fmt_tc_inc.emit_completed(cr_tc_inc);
          AXD_EXPECT(ev_tc_inc.find("event: response.incomplete\n") != std::string::npos &&
                         ev_tc_inc.find("\"status\":\"incomplete\"") != std::string::npos &&
                         ev_tc_inc.find("\"reason\":\"max_output_tokens\"") != std::string::npos,
                     "R2 P1-6: hit_max_tokens=true after tool call still emits response.incomplete");
        }

        // R2 P1-6: End-to-end streaming MuseOutputStreamParser -> dispatch_muse_chunk_inline -> ResponsesSseFormatter
        // Verifies live token streaming emits Text A (index 0) -> Tool (index 1) -> Text B (index 2) inline!
        {
          axd::tok::VocabConfig vc;
          vc.model = "gpt2";
          vc.tokens = {
              "<|start|>", "<|eom|>", "<|message|>",
              "Hello ",
              "<atem:function_calls><atem:invoke name=\"get_weather\">",
              "<atem:parameter name=\"city\">Seoul</atem:parameter>",
              "</atem:invoke></atem:function_calls>",
              "AfterTool"
          };
          vc.types = {3, 3, 3, 1, 1, 1, 1, 1};
          axd::tok::Tokenizer mtok(vc);
          axd::server::ToolDef wtool;
          wtool.name = "get_weather";
          axd::server::MuseOutputStreamParser mp(
              mtok, 0, 1, 2, axd::server::MuseInitialChannel::User, "", {wtool}, true,
              axd::server::ToolChoiceMode::Auto, "", /*parallel_tool_calls=*/true);
          axd::server::StopSequenceFilter sf({});
          axd::server::CanonicalChatResult cres;
          axd::server::ResponsesSseFormatter fmt_live("resp_live_il", "m", 205);
          std::string sse_wire;
          auto emit_p = [&](std::string_view c_d, std::string_view r_d) -> bool {
            if (!r_d.empty()) { cres.reasoning.append(r_d); sse_wire += fmt_live.emit_reasoning_delta(r_d); }
            if (!c_d.empty()) { cres.content.append(c_d); sse_wire += fmt_live.emit_text_delta(c_d); }
            return true;
          };
          auto emit_t = [&](const axd::server::ToolCall& tc) -> bool {
            sse_wire += fmt_live.emit_tool_call(tc);
            return true;
          };
          for (int32_t tid : {3, 4, 5, 6, 7}) {
            axd::server::MuseParsedChunk ch;
            mp.push_token(tid, ch);
            (void)axd::server::dispatch_muse_chunk_inline(ch, sf, true, cres, emit_p, emit_t, false);
          }
          axd::server::MuseParsedChunk tail;
          mp.finish(tail);
          (void)axd::server::dispatch_muse_chunk_inline(tail, sf, true, cres, emit_p, emit_t, true);
          const std::string held = sf.flush();
          if (!held.empty()) (void)emit_p(held, "");
          sse_wire += fmt_live.close_open_items_for_completion(cres);
          const std::string fin_json = fmt_live.build_final_response_json(cres);
          sse_wire += fmt_live.emit_completed(cres, fin_json);

          const auto fj = axd::server::JsonValue::parse(fin_json);
          const auto* out_arr = fj.find("output");
          const size_t pos_a = sse_wire.find("\"delta\":\"Hello \"");
          const size_t pos_tc = sse_wire.find("\"type\":\"function_call\"");
          const size_t pos_b = sse_wire.find("\"delta\":\"AfterTool\"");
          AXD_EXPECT(pos_a != std::string::npos && pos_tc != std::string::npos && pos_b != std::string::npos &&
                         pos_a < pos_tc && pos_tc < pos_b &&
                         out_arr && out_arr->is_array() && out_arr->arr.size() == 3 &&
                         out_arr->arr[0].find("type")->as_string() == "message" &&
                         out_arr->arr[0].find("id")->as_string() == "msg_resp_live_il" &&
                         out_arr->arr[1].find("type")->as_string() == "function_call" &&
                         out_arr->arr[2].find("type")->as_string() == "message" &&
                         out_arr->arr[2].find("id")->as_string() == "msg_resp_live_il_1" &&
                         sse_wire.find("\"text\":\"Hello AfterTool\"") == std::string::npos,
                     "R2 P1-6: live MuseOutputStreamParser->dispatch_muse_chunk_inline->ResponsesSseFormatter emits Text A -> Tool -> Text B inline");

          // R3 P1-6 (Real derivation): parallel_tool_calls=false with ample max_output_tokens=2048 MUST derive
          // hit_max_tokens=false and emit event: response.completed (NEVER response.incomplete / max_output_tokens)!
          {
            axd::server::MuseOutputStreamParser mp_single(
                mtok, 0, 1, 2, axd::server::MuseInitialChannel::User, "", {wtool}, true,
                axd::server::ToolChoiceMode::Auto, "", /*parallel_tool_calls=*/false);
            axd::server::StopSequenceFilter sf_s({});
            axd::server::CanonicalChatResult cres_s;
            axd::server::ResponsesSseFormatter fmt_s("resp_single_tc", "m", 206);
            std::string sse_s;
            bool stopped_single = false;
            bool stopped_cb = false;
            int n_gen = 0;
            auto ep_s = [&](std::string_view c_d, std::string_view r_d) -> bool {
              if (!r_d.empty()) { cres_s.reasoning.append(r_d); sse_s += fmt_s.emit_reasoning_delta(r_d); }
              if (!c_d.empty()) { cres_s.content.append(c_d); sse_s += fmt_s.emit_text_delta(c_d); }
              return true;
            };
            auto et_s = [&](const axd::server::ToolCall& tc) -> bool {
              sse_s += fmt_s.emit_tool_call(tc);
              return true;
            };
            for (int32_t tid : {3, 4, 5, 6, 7}) {
              ++n_gen;
              axd::server::MuseParsedChunk ch;
              mp_single.push_token(tid, ch);
              if (!axd::server::dispatch_muse_chunk_inline(ch, sf_s, false, cres_s, ep_s, et_s, false, &stopped_single)) {
                stopped_cb = true;
                break;
              }
            }
            axd::server::finalize_canonical_stop_reason(
                cres_s, n_gen, /*max_new_tokens=*/2048, /*hit_stop_token=*/false, sf_s.hit_stop(),
                stopped_single, stopped_cb);
            sse_s += fmt_s.emit_completed(cres_s);
            AXD_EXPECT(stopped_single && stopped_cb && !cres_s.hit_max_tokens &&
                           cres_s.finish_reason == "tool_calls" &&
                           sse_s.find("event: response.completed\n") != std::string::npos &&
                           sse_s.find("event: response.incomplete\n") == std::string::npos,
                       "R3 P1-6: normal single tool call under parallel_tool_calls=false emits response.completed (NOT max_output_tokens)");

            // Contrast: hitting max_new_tokens=5 after tool call (no clean stop) MUST derive hit_max_tokens=true -> response.incomplete!
            axd::server::CanonicalChatResult cres_lim;
            cres_lim.tool_calls = {axd::server::ToolCall{"c1", "get_weather", R"({"city":"Seoul"})"}};
            axd::server::finalize_canonical_stop_reason(
                cres_lim, /*generated_tokens=*/5, /*max_new_tokens=*/5, /*hit_stop_token=*/false,
                /*hit_stop_sequence=*/false, /*stopped_on_single_tool=*/false, /*stopped_by_callback=*/false);
            axd::server::ResponsesSseFormatter fmt_lim("resp_lim_tc", "m", 207);
            (void)fmt_lim.emit_tool_call(cres_lim.tool_calls[0]);
            const std::string sse_lim = fmt_lim.emit_completed(cres_lim);
            AXD_EXPECT(cres_lim.hit_max_tokens && cres_lim.finish_reason == "tool_calls" &&
                           sse_lim.find("event: response.incomplete\n") != std::string::npos &&
                           sse_lim.find("\"reason\":\"max_output_tokens\"") != std::string::npos,
                       "R3 P1-6: genuine token-limit exhaustion after tool call derives hit_max_tokens=true -> response.incomplete");
          }
        }

        // R3 P0-3: Secondary exception inside fatal worker cleanup MUST NOT escape to std::terminate(),
        // MUST still complete handles, and stop()/concurrent join MUST reclaim worker thread cleanly!
        {
          std::mutex join_mu;
          std::atomic<bool> stop_flag{false};
          std::atomic<bool> handle_completed{false};
          std::string handle_err;
          std::thread worker([&]() {
            std::string fatal_msg;
            try {
              throw std::runtime_error("primary CUDA illegal memory access");
            } catch (const std::exception& e) {
              fatal_msg = e.what();
            }
            if (!fatal_msg.empty()) {
              stop_flag.store(true, std::memory_order_release);
              // Secondary exception thrown during GPU slot/DFlash stream sync cleanup!
              axd::spec::isolate_cleanup_step([&]() {
                throw std::runtime_error("secondary CUDA sync_stream failure during fatal cleanup");
              });
              axd::spec::isolate_cleanup_step([&]() {
                handle_err = fatal_msg;
                handle_completed.store(true, std::memory_order_release);
              });
            }
          });
          while (!stop_flag.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          // Concurrent stop/reclaim even though stop_flag is already true (previously skipped join -> std::terminate!)
          std::thread j1([&]() { axd::spec::reclaim_worker_thread_once(join_mu, worker); });
          std::thread j2([&]() { axd::spec::reclaim_worker_thread_once(join_mu, worker); });
          j1.join();
          j2.join();
          AXD_EXPECT(!worker.joinable() && handle_completed.load() &&
                         handle_err.find("primary CUDA") != std::string::npos,
                     "R3 P0-3: secondary cleanup exception isolated, handle completed, and worker reclaimed without std::terminate()");
        }

        // P1-10 + R3 P0-1/P0-2/P1-5 + BX P1-2/P0-5: Dense WebUI includes Web Lock serialization, tombstones, safe max_tokens, non-destructive Regen
        const std::string& html = axd::server::webui_playground_html();
        AXD_EXPECT(html.find("loadedModels") != std::string::npos &&
                       html.find("needsLoad") != std::string::npos &&
                       html.find("cx_chat_migrated_v2") != std::string::npos &&
                       html.find("withStorageLock") != std::string::npos &&
                       html.find("navigator.locks") != std::string::npos &&
                       html.find("deletedMsgIds") != std::string::npos &&
                       html.find("parentUserMsgId") != std::string::npos &&
                       html.find("sameChatContent") != std::string::npos &&
                       html.find("Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0") != std::string::npos &&
                       html.find("parsedMaxTok >= 1") != std::string::npos &&
                       html.find("replaceMsgId") != std::string::npos &&
                       html.find("sawDone && sawFinishReason") != std::string::npos &&
                       html.find("hasFinalOutput") != std::string::npos &&
                       html.find("buildEffectiveChat") != std::string::npos &&
                       html.find("sendingPending") != std::string::npos &&
                       html.find("activeSendToken") != std::string::npos &&
                       html.find("baseDiskRev") != std::string::npos &&
                       html.find("chatDrafts") != std::string::npos &&
                       html.find("storageWarnBanner") != std::string::npos &&
                       html.find("recoveredDraftBanner") != std::string::npos &&
                       html.find("recoveredDrafts") != std::string::npos &&
                       html.find("_saveFailed") != std::string::npos &&
                       html.find("draftEpoch") != std::string::npos &&
                       html.find("showEditConflictBanner") != std::string::npos &&
                       html.find("edit_conflict") != std::string::npos &&
                       html.find("pinnedChatId") != std::string::npos &&
                       html.find("cm.text.length > ex.text.length") == std::string::npos &&
                       html.find("chosenModel !== \"default\"") == std::string::npos &&
                       html.find("zh: {") != std::string::npos &&
                       html.find("detectDefaultLang") != std::string::npos &&
                       html.find("indexedDB") == std::string::npos,
                   "R3/R4/R5 + BX + Wave3 WebUI: Dense WebUI includes EN/KO/ZH-CN i18n, Web Lock serialization, tombstones, final-output Regen guard, _dirty merge, send guard, draftEpoch, foreign-edit block, quota fallback, and zero IDB CRDT bloat");
      }

      fs::remove_all(p0dir, ec);
    }
  }

  std::printf(" [PASS] v0.4.0 Dense Usability Suite + Codex R1-R12 Hardening\n");
}

void test_engram_adapter_vxeg_and_tree_gather() {
  namespace fs = std::filesystem;
  axd::model::DenseModelSpec spec;
  spec.n_layer = 12;
  spec.n_embd = 16;

  axd::model::EngramAdapter src;
  src.hidden_size = 16;
  src.table_size = 97;
  src.per_hash_dim = 4;
  src.num_hashes = 4;
  src.alpha = 0.25f;
  src.ngram_orders = {2, 3};
  src.prev_ngram_orders = {3};
  src.inject_layers = {3, 7};
  src.num_groups = 3;
  src.num_tables = 12;
  src.concat_dim = 48;
  src.occ_row_bytes = (src.table_size + 7) / 8;
  src.max_history_need = 3;
  src.occ_bits.assign(static_cast<size_t>(src.num_tables) * static_cast<size_t>(src.occ_row_bytes), 0u);
  src.tables_fp16.assign(static_cast<size_t>(src.num_tables) * static_cast<size_t>(src.table_size) *
                             static_cast<size_t>(src.per_hash_dim),
                         0u);

  const uint16_t kF16Vals[4] = {0x3C00u, 0x3800u, 0xBC00u, 0x4000u};
  for (size_t i = 0; i < src.tables_fp16.size(); ++i) {
    src.tables_fp16[i] = kF16Vals[(i * 7u + 3u) & 3u];
  }

  for (int l : src.inject_layers) {
    axd::model::EngramLayerWeights lw;
    lw.layer = l;
    lw.w_proj_fp16.assign(static_cast<size_t>(src.hidden_size) * static_cast<size_t>(src.concat_dim),
                          (l == 3) ? uint16_t{0x3800u} : uint16_t{0x3C00u});
    lw.w_m_f32.assign(static_cast<size_t>(src.concat_dim), 0.1f * static_cast<float>(l));
    lw.w_u_f32.assign(static_cast<size_t>(src.hidden_size), -0.05f * static_cast<float>(l));
    src.layers.push_back(std::move(lw));
  }

  // 1) Bit-exact hash_ngram parity against Python compute_engram_hashes_np
  const int32_t rev2[2] = {42, 17};
  const int32_t expected_h0 = static_cast<int32_t>((42LL * 1000003LL + 17LL * 1000100LL + 20000LL) % 97LL);
  const int32_t expected_h3 = static_cast<int32_t>((42LL * 1000003LL + 17LL * 1000100LL + 20000LL + 3LL * 97LL) % 97LL);
  AXD_EXPECT(src.hash_ngram(rev2, 2, 0, false) == expected_h0, "Engram hash_ngram matches Python int64 formula (h=0)");
  AXD_EXPECT(src.hash_ngram(rev2, 2, 3, false) == expected_h3, "Engram hash_ngram matches Python int64 formula (h=3)");

  const int32_t rev3[3] = {99, 42, 17};
  const int32_t expected_prev =
      static_cast<int32_t>((99LL * 1000003LL + 42LL * 1000100LL + 17LL * 1000197LL + 1000000LL + 30000LL + 194LL) % 97LL);
  AXD_EXPECT(src.hash_ngram(rev3, 3, 2, true) == expected_prev, "Engram prev hash_ngram matches Python int64 formula");

  // 2) Zero-occupancy OOD transparency
  {
    const std::vector<int32_t> hist = {10, 17};
    const int32_t toks[2] = {42, 99};
    std::vector<float> c(2u * static_cast<size_t>(src.concat_dim), 7.5f);
    uint8_t act[2] = {1u, 1u};
    const int n_act = src.gather_linear(hist, toks, 2, c.data(), act);
    AXD_EXPECT(n_act == 0 && act[0] == 0u && act[1] == 0u, "Engram empty occupancy yields 0 active tokens");
    bool all_zero = true;
    for (float v : c) if (v != 0.0f) all_zero = false;
    AXD_EXPECT(all_zero, "Engram inactive tokens zero output buffer");
  }

  auto mark_bucket = [&](int table_idx, int32_t bucket) {
    src.occ_bits[static_cast<size_t>(table_idx) * static_cast<size_t>(src.occ_row_bytes) +
                 static_cast<size_t>(bucket >> 3)] |= static_cast<uint8_t>(1u << (bucket & 7));
  };
  auto mark_group = [&](int g, const int32_t* rev, int n, bool is_prev) {
    for (int h = 0; h < src.num_hashes; ++h) {
      mark_bucket(g * src.num_hashes + h, src.hash_ngram(rev, n, h, is_prev));
    }
  };

  // 3) Joint occupancy AND check: 3 of 4 hashes must stay inactive; 4 of 4 activates
  for (int h = 0; h < 3; ++h) mark_bucket(h, src.hash_ngram(rev2, 2, h, false));
  {
    const std::vector<int32_t> hist = {10, 17};
    const int32_t tok = 42;
    std::vector<float> c(static_cast<size_t>(src.concat_dim), 0.0f);
    uint8_t act = 1u;
    AXD_EXPECT(src.gather_linear(hist, &tok, 1, c.data(), &act) == 0 && act == 0u,
               "Engram joint occupancy requires ALL k=4 hash buckets occupied");
  }
  mark_bucket(3, src.hash_ngram(rev2, 2, 3, false));
  mark_group(2, rev3, 3, true);

  // 4) VXEG0001 binary write + load roundtrip
  const fs::path tmp_vxeg = fs::temp_directory_path() / "vxd_test_engram_roundtrip.vxeg";
  axd::model::write_engram_vxeg(tmp_vxeg, src);
  auto loaded = axd::model::load_engram_vxeg(tmp_vxeg, spec);
  std::error_code ec;
  fs::remove(tmp_vxeg, ec);

  AXD_EXPECT(loaded != nullptr, "load_engram_vxeg succeeds");
  AXD_EXPECT(loaded->hidden_size == src.hidden_size && loaded->table_size == src.table_size &&
                 loaded->per_hash_dim == src.per_hash_dim && loaded->concat_dim == src.concat_dim &&
                 std::fabs(loaded->alpha - src.alpha) < 1e-6f,
             "VXEG0001 header fields roundtrip cleanly");
  AXD_EXPECT(loaded->occ_bits == src.occ_bits && loaded->tables_fp16 == src.tables_fp16,
             "VXEG0001 occupancy bitsets and FP16 tables roundtrip bit-for-bit");
  AXD_EXPECT(loaded->find_layer(3) != nullptr && loaded->find_layer(7) != nullptr && loaded->find_layer(5) == nullptr,
             "EngramAdapter::find_layer returns exact injected layers");
  AXD_EXPECT(loaded->find_layer(3)->w_proj_fp16 == src.layers[0].w_proj_fp16 &&
                 loaded->find_layer(7)->w_u_f32 == src.layers[1].w_u_f32,
             "VXEG0001 per-layer weights roundtrip bit-for-bit");
  AXD_EXPECT(loaded->occupancy_fill_rate() > 0.0 && loaded->occupancy_fill_rate() < 0.05,
             "EngramAdapter occupancy_fill_rate reports sane fraction");
  AXD_EXPECT(loaded->estimate_vram_bytes(512) > 0, "EngramAdapter::estimate_vram_bytes positive");

  // 5) Speculative tree gather_tree vs gather_linear bit-exactness
  const std::vector<int32_t> hist = {5, 17, 42};
  const int32_t tree_toks[5] = {99, 123, 17, 42, 77};
  const int32_t tree_par[5] = {-1, 0, 0, 2, 1};
  std::vector<float> tree_c(5u * static_cast<size_t>(loaded->concat_dim), 0.0f);
  uint8_t tree_act[5] = {};
  const int tree_n_act = loaded->gather_tree(hist, tree_toks, tree_par, 5, tree_c.data(), tree_act);
  AXD_EXPECT(tree_n_act == 3 && tree_act[0] == 0u && tree_act[1] == 1u && tree_act[2] == 1u &&
                 tree_act[3] == 1u && tree_act[4] == 0u,
             "Engram gather_tree activates exact branching suffix + prev n-gram nodes");

  const std::vector<std::vector<int32_t>> paths = {
      {5, 17, 42, 99},
      {5, 17, 42, 99, 123},
      {5, 17, 42, 99, 17},
      {5, 17, 42, 99, 17, 42},
      {5, 17, 42, 99, 123, 77},
  };
  for (int m = 0; m < 5; ++m) {
    const auto& p = paths[static_cast<size_t>(m)];
    std::vector<int32_t> h_sub(p.begin(), p.end() - 1);
    const int32_t last_t = p.back();
    std::vector<float> ref_c(static_cast<size_t>(loaded->concat_dim), 0.0f);
    uint8_t ref_act = 0u;
    (void)loaded->gather_linear(h_sub, &last_t, 1, ref_c.data(), &ref_act);
    AXD_EXPECT(ref_act == tree_act[m], "gather_tree active flag matches gather_linear");
    bool row_eq = true;
    for (int k = 0; k < loaded->concat_dim; ++k) {
      if (ref_c[static_cast<size_t>(k)] != tree_c[static_cast<size_t>(m) * static_cast<size_t>(loaded->concat_dim) +
                                                  static_cast<size_t>(k)]) {
        row_eq = false;
        break;
      }
    }
    AXD_EXPECT(row_eq, "gather_tree FP32 gathered row matches gather_linear bit-for-bit");
  }

  // 6) Verify hash_mode == 1 (Independent SplitMix64 k=4 Bloom-Fixed) head independence & roundtrip
  {
    axd::model::EngramAdapter indep = src;
    indep.hash_mode = 1u;
    const int32_t b0 = indep.hash_ngram(rev2, 2, 0, false);
    const int32_t b1 = indep.hash_ngram(rev2, 2, 1, false);
    const int32_t b2 = indep.hash_ngram(rev2, 2, 2, false);
    const int32_t b3 = indep.hash_ngram(rev2, 2, 3, false);
    AXD_EXPECT(b0 >= 0 && b0 < indep.table_size && b1 >= 0 && b1 < indep.table_size &&
                   b2 >= 0 && b2 < indep.table_size && b3 >= 0 && b3 < indep.table_size,
               "hash_mode=1 SplitMix64 produces valid bucket indices");
    AXD_EXPECT(!((b1 == (b0 + 97) % indep.table_size) && (b2 == (b0 + 194) % indep.table_size)),
               "hash_mode=1 heads are independent (not Eq.2 constant shifts)");
    axd::model::write_engram_vxeg(tmp_vxeg, indep);
    auto indep_loaded = axd::model::load_engram_vxeg(tmp_vxeg, spec);
    fs::remove(tmp_vxeg, ec);
    AXD_EXPECT(indep_loaded->hash_mode == 1u && indep_loaded->hash_ngram(rev2, 2, 2, false) == b2,
               "VXEG0001 preserves hash_mode=1 across write/load");
  }

  // 7) Verify hidden_size mismatch rejection
  bool caught_mismatch = false;
  try {
    axd::model::DenseModelSpec bad_spec = spec;
    bad_spec.n_embd = 32;
    axd::model::write_engram_vxeg(tmp_vxeg, src);
    (void)axd::model::load_engram_vxeg(tmp_vxeg, bad_spec);
  } catch (const std::exception&) {
    caught_mismatch = true;
  }
  fs::remove(tmp_vxeg, ec);
  AXD_EXPECT(caught_mismatch, "load_engram_vxeg rejects hidden_size != model n_embd");

  std::printf(" [PASS] Post-Hoc Engram Adapter (VXEG0001 roundtrip, int64 hash parity, joint occupancy & DFlash tree gather)\n");
}

void test_issue9_tools_spec_policy_and_diagnostics() {
  axd::server::ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get weather for a city";
  weather_tool.parameters = axd::server::JsonValue::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false})");

  axd::server::ToolDef time_tool;
  time_tool.name = "get_time";
  time_tool.description = "Get current time";
  time_tool.parameters = axd::server::JsonValue::parse(
      R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"],"additionalProperties":false})");

  axd::server::ChatMessage user_msg;
  user_msg.role = "user";
  user_msg.content = "What is 1+1? Answer in one sentence.";
  const std::vector<axd::server::ChatMessage> msgs = {user_msg};
  const std::vector<axd::server::ToolDef> tools = {weather_tool, time_tool};

  // 1) Issue #9 core repro: Muse + tools[] + tool_choice="auto" (thinking + user phases)
  //    MUST keep grammar_schema empty, full spec_window=16, relax_r intact, and greedy full-logits OFF!
  {
    bool tools_active = false, forced_tool = false, enable_thinking = false;
    bool constrained_tool_grammar = false, greedy_needs_full_logits = true;
    std::string grammar_schema;
    int spec_window = 0;
    float relax_r = -1.0f, relax_r_prose = -1.0f;
    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/true, msgs, tools, axd::server::ToolChoiceMode::Auto, "", "",
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "auto",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.30f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(tools_active && !forced_tool && enable_thinking,
               "Issue #9: Muse tools[] + tool_choice=auto keeps tools_active and thinking enabled");
    AXD_EXPECT(grammar_schema.empty() && !constrained_tool_grammar && !greedy_needs_full_logits,
               "Issue #9: Muse tools[] + tool_choice=auto compiles NO upfront blocking tool grammar and needs NO greedy full-vocab logits D2H");
    AXD_EXPECT(spec_window == 16 && std::fabs(relax_r - 0.30f) < 1e-6f && std::fabs(relax_r_prose - 0.10f) < 1e-6f,
               "Issue #9: Muse tools[] + tool_choice=auto preserves full DFlash-2 spec_window=16 and relax_r at T=0");
  }

  // 2) Non-Muse + tools[] + tool_choice="auto" at T=0.7 -> no upfront grammar, full spec_window, relax_r=0 (stochastic)
  {
    bool tools_active = false, forced_tool = false, enable_thinking = false;
    bool constrained_tool_grammar = false, greedy_needs_full_logits = true;
    std::string grammar_schema;
    int spec_window = 0;
    float relax_r = -1.0f, relax_r_prose = -1.0f;
    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/false, msgs, tools, axd::server::ToolChoiceMode::Auto, "", "",
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "",
        /*temperature=*/0.7f, /*default_spec_window=*/16, /*default_relax_r=*/0.30f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(tools_active && !forced_tool && grammar_schema.empty() && !constrained_tool_grammar &&
                   spec_window == 16 && relax_r == 0.0f && relax_r_prose == 0.0f,
               "Issue #9: Non-Muse tools[] + tool_choice=auto at T=0.7 keeps full spec_window=16 and relax_r=0");
  }

  // 3) tool_choice="none" -> tools_active=false, full spec_window & relax_r preserved; response_format still honored
  {
    bool tools_active = true, forced_tool = true, enable_thinking = true;
    bool constrained_tool_grammar = true, greedy_needs_full_logits = true;
    std::string grammar_schema;
    int spec_window = 0;
    float relax_r = -1.0f, relax_r_prose = -1.0f;
    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/true, msgs, tools, axd::server::ToolChoiceMode::None, "", "",
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "auto",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.25f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(!tools_active && !forced_tool && grammar_schema.empty() && !constrained_tool_grammar &&
                   spec_window == 16 && std::fabs(relax_r - 0.25f) < 1e-6f && !greedy_needs_full_logits,
               "Issue #9: tool_choice=none disables tools and keeps full DFlash-2 spec_window=16 + relax_r");

    const std::string rf_schema = R"({"type":"object","properties":{"ans":{"type":"integer"}},"required":["ans"]})";
    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/true, msgs, tools, axd::server::ToolChoiceMode::None, "", rf_schema,
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "auto",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.25f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(!tools_active && !enable_thinking && grammar_schema == rf_schema && !constrained_tool_grammar &&
                   spec_window == 16 && relax_r == 0.0f && relax_r_prose == 0.0f && greedy_needs_full_logits,
               "Issue #9: tool_choice=none + response_format compiles schema with relax_r=0 and grammar-guided spec_window=16");
  }

  // 4) Forced tool_choice:
  //    (a) Muse + Named + reasoning_effort="none" (canonical path!) -> enable_thinking=false, constrained grammar compiled,
  //        relax_r=0, spec_window=16 (grammar-guided DFlash-2!).
  //    (b) Muse + Named + reasoning_effort="auto" -> enable_thinking=true, unconstrained thinking with full DFlash-2!
  //    (c) Non-Muse + Required -> enable_thinking=false, constrained union schema compiled, relax_r=0, spec_window=16.
  {
    bool tools_active = false, forced_tool = false, enable_thinking = true;
    bool constrained_tool_grammar = false, greedy_needs_full_logits = false;
    std::string grammar_schema;
    int spec_window = 0;
    float relax_r = -1.0f, relax_r_prose = -1.0f;
    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/true, msgs, tools, axd::server::ToolChoiceMode::Named, "get_weather", "",
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "none",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.30f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(tools_active && forced_tool && !enable_thinking && constrained_tool_grammar &&
                   !grammar_schema.empty() && spec_window == 16 && relax_r == 0.0f &&
                   relax_r_prose == 0.0f && greedy_needs_full_logits,
               "Issue #9: Muse Named + reasoning_effort=none compiles constrained tool grammar with relax_r=0 & spec_window=16");

    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/true, msgs, tools, axd::server::ToolChoiceMode::Named, "get_weather", "",
        /*explicit_thinking=*/false, /*requested_enable_thinking=*/false, "auto",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.30f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(tools_active && forced_tool && enable_thinking && !constrained_tool_grammar &&
                   grammar_schema.empty() && spec_window == 16 && std::fabs(relax_r - 0.30f) < 1e-6f &&
                   !greedy_needs_full_logits,
               "Issue #9: Muse Named + thinking keeps thinking phase unconstrained with full DFlash-2");

    axd::server::resolve_dense_chat_spec_policy(
        /*is_muse=*/false, msgs, tools, axd::server::ToolChoiceMode::Required, "", "",
        /*explicit_thinking=*/true, /*requested_enable_thinking=*/true, "",
        /*temperature=*/0.0f, /*default_spec_window=*/16, /*default_relax_r=*/0.30f, /*default_relax_r_prose=*/0.10f,
        tools_active, forced_tool, enable_thinking, grammar_schema, constrained_tool_grammar,
        spec_window, relax_r, relax_r_prose, greedy_needs_full_logits);
    AXD_EXPECT(tools_active && forced_tool && !enable_thinking && constrained_tool_grammar &&
                   !grammar_schema.empty() && spec_window == 16 && relax_r == 0.0f && greedy_needs_full_logits,
               "Issue #9: Non-Muse Required compiles union tool grammar with relax_r=0 & grammar-guided spec_window=16");
  }

  // 5) Tool `strict` field validation (accepts bool/null/absent; rejects non-boolean)
  {
    std::string serr;
    const auto fn_strict_true = axd::server::JsonValue::parse(R"({"name":"get_weather","strict":true})");
    const auto fn_strict_false = axd::server::JsonValue::parse(R"({"name":"get_weather","strict":false})");
    const auto fn_strict_null = axd::server::JsonValue::parse(R"({"name":"get_weather","strict":null})");
    const auto fn_strict_absent = axd::server::JsonValue::parse(R"({"name":"get_weather"})");
    const auto fn_strict_bad = axd::server::JsonValue::parse(R"({"name":"get_weather","strict":"yes"})");
    AXD_EXPECT(axd::server::validate_openai_tool_strict_field(fn_strict_true, serr) &&
                   axd::server::validate_openai_tool_strict_field(fn_strict_false, serr) &&
                   axd::server::validate_openai_tool_strict_field(fn_strict_null, serr) &&
                   axd::server::validate_openai_tool_strict_field(fn_strict_absent, serr),
               "Issue #9: validate_openai_tool_strict_field accepts bool, null, and absent");
    AXD_EXPECT(!axd::server::validate_openai_tool_strict_field(fn_strict_bad, serr) && !serr.empty(),
               "Issue #9: validate_openai_tool_strict_field rejects non-boolean strict value");
  }

  // 6) Multi-token speculative batch transition (BodySelf -> BodyTool -> second BodyTool) + BodyTool schema enforcement
  {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {
        "<|eot|>", "<|start|>", "<|eom|>", "<|message|>",
        "assistant", " to=self", " to=get_weather", " to=get_time",
        "Checking weather...",
        "<atem:function_calls>", "<atem:invoke name=\"get_weather\">",
        "<atem:parameter name=\"city\">Seoul</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
        "<atem:invoke name=\"get_time\">", "<atem:parameter name=\"tz\">UTC</atem:parameter>",
        "{", "\"city\"", ":", "\"Seoul\"", ",", "\"days\"", "3", "}", "\"bad\""
    };
    vc.types.assign(vc.tokens.size(), 1);
    vc.types[0] = 3; vc.types[1] = 3; vc.types[2] = 3; vc.types[3] = 3;
    vc.bos_id = -1;
    vc.eos_id = 0;
    vc.add_bos = false;
    axd::tok::Tokenizer tok(vc);

    // Simulate one multi-token DFlash-2 accepted round crossing Header -> BodySelf -> BodyTool #1 -> BodyTool #2
    // under parallel_tool_calls=false: callback MUST halt immediately at tool #1 completion!
    axd::server::MuseOutputStreamParser parser(
        tok, /*start=*/1, /*eom=*/2, /*msg=*/3, axd::server::MuseInitialChannel::Header, "",
        tools, /*tools_enabled=*/true, axd::server::ToolChoiceMode::Auto, "", /*parallel_tool_calls=*/false);
    const std::vector<int32_t> spec_round = {
        5, 3, 8,                       // to=self<|message|>Checking weather...
        2, 1, 4, 6, 3,                 // <|eom|><|start|>assistant to=get_weather<|message|>
        9, 10, 11, 12, 13, 2,          // <atem:function_calls>...get_weather...</atem:function_calls><|eom|>
        1, 4, 7, 3, 9, 14, 15, 12, 13  // trailing speculative lookahead for get_time (MUST NOT emit!)
    };
    std::string reasoning, content;
    std::vector<axd::server::ToolCall> emitted_tcs;
    size_t halted_idx = spec_round.size();
    for (size_t k = 0; k < spec_round.size(); ++k) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(spec_round[k], ch);
      reasoning += ch.reasoning_delta;
      content += ch.content_delta;
      emitted_tcs.insert(emitted_tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
      if (!emitted_tcs.empty()) {
        halted_idx = k;
        break;  // mirrors OpenAIServer on_token returning false under parallel_tool_calls=false
      }
    }
    AXD_EXPECT(halted_idx == 13 && emitted_tcs.size() == 1 && emitted_tcs[0].name == "get_weather" &&
                   reasoning == "Checking weather..." && content.empty(),
               "Issue #9: Multi-token speculative round transitioning BodySelf->BodyTool emits exact tool #1 and halts before speculative tool #2");

    // Forced Named JSON BodyTool grammar enforcement: first JSON argument token and every subsequent token
    // MUST obey the compiled tool parameters schema (invalid type token rejected, valid chain accepted).
    const std::string forced_schema =
        axd::server::build_constrained_tool_schema(tools, axd::server::ToolChoiceMode::Named, "get_weather");
    auto trie = axd::spec::VocabByteTrie::build(tok);
    axd::spec::JsonSchemaGrammar tool_gram(forced_schema, trie, {0});
    auto gs = tool_gram.start_state();
    AXD_EXPECT(!tool_gram.is_token_allowed(gs, 9) && tool_gram.is_token_allowed(gs, 16),
               "Issue #9: Active BodyTool JsonSchemaGrammar rejects non-JSON `<atem:function_calls>` and requires `{` at token 0");
    // Advance valid prefix: {"city":"Seoul","days":
    for (int32_t tid : {16, 17, 18, 19, 20, 21, 18}) {
      AXD_EXPECT(tool_gram.is_token_allowed(gs, tid), "Issue #9: Active BodyTool grammar allows valid schema prefix token");
      gs = tool_gram.advance(gs, tid);
    }
    AXD_EXPECT(!tool_gram.is_token_allowed(gs, 24) && tool_gram.is_token_allowed(gs, 22),
               "Issue #9: Active BodyTool grammar rejects string `\"bad\"` for integer `days` and allows `3`");
    gs = tool_gram.advance(gs, 22);
    gs = tool_gram.advance(gs, 23);
    AXD_EXPECT(tool_gram.can_end(gs) && tool_gram.is_token_allowed(gs, 0),
               "Issue #9: Active BodyTool grammar completes cleanly on `}` and allows `<|eot|>`");
  }

  // 7) [REQ #...] diagnostic spec tag formatting matrix
  {
    using axd::server::format_req_spec_diagnostic;
    // Normal DFlash without tools/grammar -> empty suffix (zero noise for existing parsers)
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 2, false, 2, true, false, false, false, false).empty(),
               "Issue #9 diag: normal DFlash request produces empty spec suffix");
    // Issue #9 repro: DFlash + max_slots=2 + tools_active + tool_choice=auto -> spec=on(tools)
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 2, false, 2, true, false, false, false, true) == " | spec=on(tools)",
               "Issue #9 diag: DFlash + tools_active logs spec=on(tools)");
    // DFlash + constrained tool grammar / response_format grammar / logprobs
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 2, false, 2, true, false, true, true, true) == " | spec=on(tool_grammar)",
               "Issue #9 diag: DFlash + forced tool grammar logs spec=on(tool_grammar)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 2, false, 2, true, false, true, false, false) == " | spec=on(grammar)",
               "Issue #9 diag: DFlash + response_format grammar logs spec=on(grammar)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 2, false, 2, true, true, false, false, false) == " | spec=on(logprobs)",
               "Issue #9 diag: DFlash + logprobs logs spec=on(logprobs)");
    // Skip reasons
    AXD_EXPECT(format_req_spec_diagnostic(1, 64, true, 2, false, 2, true, false, false, false, true) == " | spec=off(window=1)",
               "Issue #9 diag: window=1 logs spec=off(window=1)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 1, true, 2, false, 2, true, false, false, false, true) == " | spec=off(max_tokens=1)",
               "Issue #9 diag: max_tokens=1 logs spec=off(max_tokens=1)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, true, 1, false, 2, true, false, false, false, true) == " | spec=off(dflash_slots<max_slots)",
               "Issue #9 diag: dflash_slots<max_slots logs spec=off(dflash_slots<max_slots)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, true, 1, false, true, false, false, false) == " | spec=off(logprobs)",
               "Issue #9 diag: companion-only + logprobs logs spec=off(logprobs)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, true, 1, true, false, false, false, false) == " | spec=off(paged_kv_no_dflash)",
               "Issue #9 diag: companion-only + paged_kv logs spec=off(paged_kv_no_dflash)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, true, 2, false, false, false, false, false) == " | spec=off(batched_no_dflash)",
               "Issue #9 diag: companion-only + max_slots>1 logs spec=off(batched_no_dflash)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, false, 1, false, true, false, false, false) == " | spec=off(logprobs)",
               "Issue #9 diag: suffix-only + logprobs logs spec=off(logprobs)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, false, 2, true, false, false, false, false) == " | spec=off(no_drafter)",
               "Issue #9 diag: no drafter in batched mode logs spec=off(no_drafter)");
    AXD_EXPECT(format_req_spec_diagnostic(16, 64, false, 0, false, 1, false, false, false, false, true) == " | spec=on(suffix,tools)",
               "Issue #9 diag: solo suffix + tools_active logs spec=on(suffix,tools)");
  }

  std::printf(" [PASS] Issue #9 Tool-Calling DFlash-2 Policy, Multi-Token BodyTool Transition & Spec Diagnostics\n");
}

void test_v101_codex_r1_fixes() {
  // 1. P1 #2: Dense DFlash paged-KV step advance clamping prevents false 503 kv_pool_exhausted near pool limit.
  {
    // Codex R1 exact repro: 4096 paged KV tokens (256 blocks of 16), cur_len=4000 (250 blocks used, 6 free),
    // max_tokens=8, window_size=16, df_block_cap=16, max_spec_window=32, eff_C=1 => max_b_per_slot=256.
    const int blocks_avail = 6;
    axd::spec::PagedDecodeSlotBudget sb_linear{4000, 4096, 8, 16, /*c1_ddtree_eligible=*/false};
    const int adv_linear = axd::spec::compute_paged_decode_step_advance(
        /*run_dflash=*/true, sb_linear, /*df_block_cap=*/16, /*max_spec_window=*/32, /*max_b_per_slot=*/256);
    const int blks_linear = axd::spec::compute_paged_decode_new_blocks(sb_linear.cur_len, adv_linear, 16);
    AXD_EXPECT(adv_linear == 8 && blks_linear == 1 && blks_linear <= blocks_avail,
               "R1 P1 #2: single-slot DFlash linear advance clamped to rem_gen=8 (1 block <= 6 avail, never 16 blocks)");

    axd::spec::PagedDecodeSlotBudget sb_ddtree{4000, 4096, 8, 16, /*c1_ddtree_eligible=*/true};
    const int adv_ddtree = axd::spec::compute_paged_decode_step_advance(
        /*run_dflash=*/true, sb_ddtree, /*df_block_cap=*/16, /*max_spec_window=*/32, /*max_b_per_slot=*/256);
    const int blks_ddtree = axd::spec::compute_paged_decode_new_blocks(sb_ddtree.cur_len, adv_ddtree, 16);
    AXD_EXPECT(adv_ddtree == 9 && blks_ddtree == 1 && blks_ddtree <= blocks_avail,
               "R1 P1 #2: single-slot C=1 DDTree advance clamped to rem_gen+1=9 (1 block <= 6 avail)");

    // Context-limit clamp near max_ctx: cur_len=4090, max_ctx=4096 => rem_ctx=5 => 0 new blocks inside block 256.
    axd::spec::PagedDecodeSlotBudget sb_ctx{4090, 4096, 64, 16, /*c1_ddtree_eligible=*/false};
    const int adv_ctx = axd::spec::compute_paged_decode_step_advance(true, sb_ctx, 16, 32, 256);
    const int blks_ctx = axd::spec::compute_paged_decode_new_blocks(sb_ctx.cur_len, adv_ctx, 16);
    AXD_EXPECT(adv_ctx == 5 && blks_ctx == 0,
               "R1 P1 #2: step advance clamped by rem_ctx near max_ctx");

    // Drafter block_size cap & non-DFlash decode=1.
    axd::spec::PagedDecodeSlotBudget sb_df{1000, 4096, 128, 32, /*c1_ddtree_eligible=*/false};
    AXD_EXPECT(axd::spec::compute_paged_decode_step_advance(true, sb_df, 8, 32, 256) == 8,
               "R1 P1 #2: linear DFlash clamped by df_block_cap");
    AXD_EXPECT(axd::spec::compute_paged_decode_step_advance(false, sb_df, 16, 32, 256) == 1,
               "R1 P1 #2: non-DFlash decode advances by 1 token");
  }

  // 2. P1 #4: BoundedStreamQueue decouples GPU token producer from stalled HTTP SSE consumer.
  {
    // 2a. Normal FIFO delivery + clean close.
    axd::server::BoundedStreamQueue q(128);
    AXD_EXPECT(q.push("hdr\r\n") && q.push("data: a\n\n") && q.push("data: b\n\n"),
               "R1 P1 #4: BoundedStreamQueue accepts chunks within byte cap");
    q.close();
    std::string out;
    AXD_EXPECT(q.pop_wait_for(50, out) == axd::server::BoundedStreamQueue::PopStatus::Chunk && out == "hdr\r\n" &&
                   q.pop_wait_for(50, out) == axd::server::BoundedStreamQueue::PopStatus::Chunk && out == "data: a\n\n" &&
                   q.pop_wait_for(50, out) == axd::server::BoundedStreamQueue::PopStatus::Chunk && out == "data: b\n\n" &&
                   q.pop_wait_for(50, out) == axd::server::BoundedStreamQueue::PopStatus::Closed &&
                   q.queued_bytes() == 0 && !q.is_cancelled() && !q.overflowed(),
               "R1 P1 #4: BoundedStreamQueue preserves FIFO order and reports Closed cleanly");

    // 2b. Stalled consumer overflow: producer NEVER blocks, cancels ONLY this queue immediately.
    axd::server::BoundedStreamQueue q_ovf(64);
    AXD_EXPECT(q_ovf.push(std::string(32, 'x')) && q_ovf.push(std::string(32, 'y')),
               "R1 P1 #4: queue fills up to exact byte cap");
    const bool over_ok = q_ovf.push(std::string(1, 'z'));
    AXD_EXPECT(!over_ok && q_ovf.overflowed() && q_ovf.is_cancelled(),
               "R1 P1 #4: stalled-consumer overflow fails fast (non-blocking) and marks cancelled + overflowed");
    AXD_EXPECT(q_ovf.pop_wait_for(10, out) == axd::server::BoundedStreamQueue::PopStatus::Cancelled,
               "R1 P1 #4: consumer observes Cancelled after overflow");

    // 2c. Consumer disconnect / SIGINT cancel wakes & stops producer immediately.
    axd::server::BoundedStreamQueue q_can(1024);
    std::atomic<bool> prod_stopped{false};
    std::thread prod([&]() {
      for (int i = 0; i < 100000; ++i) {
        if (!q_can.push("tok")) {
          prod_stopped.store(true, std::memory_order_release);
          return;
        }
        std::this_thread::yield();
      }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    q_can.cancel();
    prod.join();
    AXD_EXPECT(prod_stopped.load() && q_can.is_cancelled() && q_can.queued_bytes() == 0,
               "R1 P1 #4: consumer cancel stops producer immediately and frees queued bytes");
  }

  // 3. P1 #5: Gemma 4 assistant prefill (`continue_final == true`) initializes parser in Content, NOT Thought!
  {
    using namespace axd::server;
    std::vector<ChatMessage> prefill_msgs;
    prefill_msgs.push_back(ChatMessage{"user", "What is 2+2?", {}, "", "", {}, {}});
    prefill_msgs.push_back(ChatMessage{"assistant", "The answer is ", {}, "", "", {}, {}});

    ChatFormatOptions opts;
    opts.enable_thinking = true;
    MuseInitialChannel muse_ch = MuseInitialChannel::User;
    bool gemma4_in_thought = true;
    const std::string prompt_no_tools = format_chat_messages(
        axd::model::Family::Gemma4, prefill_msgs, opts, &muse_ch, &gemma4_in_thought);
    AXD_EXPECT(!gemma4_in_thought &&
                   prompt_no_tools.find("<channel|>The answer is ") != std::string::npos &&
                   prompt_no_tools.rfind("<turn|>") < prompt_no_tools.find("The answer is "),
               "R1 P1 #5: Gemma 4 assistant prefill sets out_gemma4_in_thought=false and ends inside content channel");

    Gemma4OutputStreamParser parser_prefill(
        nullptr, {}, /*parse_channels=*/true, /*initial_in_thought=*/gemma4_in_thought);
    MuseParsedChunk ch1, ch_tail;
    parser_prefill.push_text("4", ch1);
    parser_prefill.finish(ch_tail);
    const std::string got_content = ch1.content_delta + ch_tail.content_delta;
    const std::string got_reason = ch1.reasoning_delta + ch_tail.reasoning_delta;
    AXD_EXPECT(got_content == "4" && got_reason.empty(),
               "R1 P1 #5: Gemma 4 assistant prefill routes continuation '4' into content, NOT reasoning_content");

    // Also verify Gemma 4 with tools active + assistant prefill!
    ChatFormatOptions tool_opts = opts;
    ToolDef td;
    td.name = "calc";
    td.description = "Calculator";
    tool_opts.tools.push_back(td);
    bool gemma4_in_thought_tools = true;
    (void)format_chat_messages(
        axd::model::Family::Gemma4, prefill_msgs, tool_opts, &muse_ch, &gemma4_in_thought_tools);
    AXD_EXPECT(!gemma4_in_thought_tools,
               "R1 P1 #5: Gemma 4 + tools assistant prefill also sets out_gemma4_in_thought=false");

    // Contrast: normal turn ending with user message and enable_thinking=true MUST start in Thought.
    std::vector<ChatMessage> normal_msgs;
    normal_msgs.push_back(ChatMessage{"user", "What is 2+2?", {}, "", "", {}, {}});
    bool gemma4_in_thought_norm = false;
    (void)format_chat_messages(
        axd::model::Family::Gemma4, normal_msgs, opts, &muse_ch, &gemma4_in_thought_norm);
    AXD_EXPECT(gemma4_in_thought_norm,
               "R1 P1 #5: Gemma 4 normal turn with enable_thinking=true sets out_gemma4_in_thought=true");
    Gemma4OutputStreamParser parser_norm(
        nullptr, {}, /*parse_channels=*/true, /*initial_in_thought=*/gemma4_in_thought_norm);
    MuseParsedChunk nc1, nc2;
    parser_norm.push_text("2+2=4<channel|>4", nc1);
    parser_norm.finish(nc2);
    AXD_EXPECT((nc1.reasoning_delta + nc2.reasoning_delta) == "2+2=4" &&
                   (nc1.content_delta + nc2.content_delta) == "4",
               "R1 P1 #5: Gemma 4 normal turn routes thought into reasoning_content and answer into content");
  }

  // 4. R2 P1 #3: discover_local_bundle resolves bare CWD filenames for complete split GGUFs
  //    (and still rejects incomplete split groups).
  {
    namespace fs = std::filesystem;
    const fs::path orig_cwd = fs::current_path();
    const fs::path tmp_dir = fs::temp_directory_path() / "vx_r2_cwd_split_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    struct CwdCleanupGuard {
      fs::path orig;
      fs::path dir;
      ~CwdCleanupGuard() {
        std::error_code gec;
        fs::current_path(orig, gec);
        fs::remove_all(dir, gec);
      }
    } guard{orig_cwd, tmp_dir};

    auto touch_file = [&](const fs::path& p) {
      std::ofstream ofs(p, std::ios::binary);
      ofs << "GGUF_TEST";
    };
    touch_file(tmp_dir / "Model-00001-of-00002.gguf");
    touch_file(tmp_dir / "Model-00002-of-00002.gguf");
    touch_file(tmp_dir / "Broken-00001-of-00002.gguf");
    touch_file(tmp_dir / "Single.gguf");

    fs::current_path(tmp_dir, ec);
    AXD_EXPECT(!ec, "R2 P1 #3: switched CWD to temp split test directory");
    const auto b_s1 = axd::cli::discover_local_bundle(fs::path("Model-00001-of-00002.gguf"));
    AXD_EXPECT(!b_s1.model_path.empty() && b_s1.shard_count == 2 && b_s1.shard_paths.size() == 2,
               "R2 P1 #3: bare CWD filename resolves complete 2-shard split GGUF from shard 1");
    const auto b_s2 = axd::cli::discover_local_bundle(fs::path("Model-00002-of-00002.gguf"));
    AXD_EXPECT(!b_s2.model_path.empty() && b_s2.shard_count == 2 && b_s2.shard_paths.size() == 2,
               "R2 P1 #3: bare CWD filename resolves complete 2-shard split GGUF from shard 2");
    const auto b_inc = axd::cli::discover_local_bundle(fs::path("Broken-00001-of-00002.gguf"));
    AXD_EXPECT(b_inc.model_path.empty(),
               "R2 P1 #3: bare CWD incomplete split GGUF still fails closed");
    const auto b_one = axd::cli::discover_local_bundle(fs::path("Single.gguf"));
    AXD_EXPECT(!b_one.model_path.empty() && b_one.shard_count == 1,
               "R2 P1 #3: bare CWD single GGUF resolves cleanly");
  }

  std::printf(" [PASS] v1.0.1 Codex R1/R2 Fixes (DFlash Paged-KV Clamp, BoundedStreamQueue, Gemma 4 Prefill, CWD Split GGUF)\n");
}

void test_v101_codex_r3_lane2_fixes() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / ("vx_r3_lane2_" + std::to_string(vx::platform::now_ns()));
  std::error_code ec;
  fs::create_directories(tmp_dir, ec);
  struct TmpDirGuard {
    fs::path dir;
    ~TmpDirGuard() {
      std::error_code gec;
      fs::remove_all(dir, gec);
    }
  } guard{tmp_dir};

  auto write_cfg = [&](const std::string& name, const std::string& json_body) -> std::string {
    const fs::path p = tmp_dir / name;
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << json_body;
    return vx::platform::path_to_utf8(p);
  };

  auto run_plan = [](std::string_view cmd,
                     std::vector<std::string> args,
                     std::vector<std::string>& dense_args,
                     std::string& cand_model,
                     std::string& err) -> int {
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& s : args) argv.push_back(s.data());
    argv.push_back(nullptr);
    return axd::cli::plan_dense_delegation(
        cmd, static_cast<int>(args.size()), argv.data(), dense_args, cand_model, err);
  };

  // 1. P1-1: Explicit `=false` CLI flags override `--config` `true` in BOTH delegation and axd_main.
  {
    const std::string cfg_bools = write_cfg(
        "bools.json",
        R"({"allow-unauthenticated": true, "no-vision": true, "no-drafter": true, "port": 8090})");

    bool allow_unauth = false, no_vision = false, no_drafter = false;
    bool exact_fp32 = false, kv_q8 = false, kv_fp4 = false;
    int port = 0;
    std::string err;

    // Without CLI overrides, config `true` values apply.
    const bool ok_cfg = axd::cli::resolve_dense_serve_cli_for_test(
        {"vx", "serve", "m.gguf", "--config", cfg_bools},
        allow_unauth, no_vision, no_drafter, exact_fp32, kv_q8, kv_fp4, port, err);
    AXD_EXPECT(ok_cfg && allow_unauth && no_vision && no_drafter && port == 8090,
               "R3 P1-1: --config truthy booleans apply when CLI does not override");

    // Direct axd CLI with `=false` / `=0` / `=off` overrides config `true` (both before and after --config).
    const bool ok_ov1 = axd::cli::resolve_dense_serve_cli_for_test(
        {"vx", "serve", "m.gguf", "--config", cfg_bools,
         "--allow-unauthenticated=false", "--no-vision=0", "--no-drafter=off"},
        allow_unauth, no_vision, no_drafter, exact_fp32, kv_q8, kv_fp4, port, err);
    AXD_EXPECT(ok_ov1 && !allow_unauth && !no_vision && !no_drafter && port == 8090,
               "R3 P1-1: explicit =false/=0/=off after --config overrides config true");

    const bool ok_ov2 = axd::cli::resolve_dense_serve_cli_for_test(
        {"vx", "serve", "--allow-unauthenticated=false", "--no-vision=false", "--no-drafter=false",
         "--config", cfg_bools, "m.gguf"},
        allow_unauth, no_vision, no_drafter, exact_fp32, kv_q8, kv_fp4, port, err);
    AXD_EXPECT(ok_ov2 && !allow_unauth && !no_vision && !no_drafter,
               "R3 P1-1: explicit =false before --config overrides config true");

    // End-to-end through `vx serve` Dense delegation -> `axd_main` parser.
    std::vector<std::string> dense_args;
    std::string cand_model;
    const int rc = run_plan(
        "serve",
        {"vx", "serve", "m.gguf", "--config", cfg_bools,
         "--allow-unauthenticated=false", "--no-vision=false", "--no-drafter=false"},
        dense_args, cand_model, err);
    AXD_EXPECT(rc == 1 && cand_model == "m.gguf",
               "R3 P1-1: Dense delegation succeeds for --config + =false overrides");
    const bool ok_del = axd::cli::resolve_dense_serve_cli_for_test(
        dense_args, allow_unauth, no_vision, no_drafter, exact_fp32, kv_q8, kv_fp4, port, err);
    AXD_EXPECT(ok_del && !allow_unauth && !no_vision && !no_drafter,
               "R3 P1-1: delegated Dense argv preserves explicit =false over --config true");
  }

  // 2. P1-2: Config-aware Dense delegation keeps `port=0` / `port-file` / Unified-only config on Unified.
  {
    const std::string cfg_ephem = write_cfg("ephem.json", R"({"port": 0, "port-file": "server.port"})");
    const std::string cfg_p0 = write_cfg("port0.json", R"({"port": 0})");
    const std::string cfg_pf = write_cfg("portfile.json", R"({"port-file": "server.port"})");
    const std::string cfg_uni = write_cfg("uni_only.json", R"({"temperature": 0.6})");

    std::vector<std::string> dense_args;
    std::string cand_model, err;
    AXD_EXPECT(run_plan("serve", {"vx", "serve", "dense.gguf", "--kv", "i8", "--config", cfg_ephem},
                        dense_args, cand_model, err) == 0,
               "R3 P1-2: --config with port=0 and port-file stays on Unified path");
    AXD_EXPECT(run_plan("serve", {"vx", "serve", "dense.gguf", "--config", cfg_p0},
                        dense_args, cand_model, err) == 0,
               "R3 P1-2: --config with port=0 (no CLI --port) stays on Unified path");
    AXD_EXPECT(run_plan("serve", {"vx", "serve", "dense.gguf", "--port", "8081", "--config", cfg_p0},
                        dense_args, cand_model, err) == 1,
               "R3 P1-2: CLI --port 8081 overrides config port=0 and delegates cleanly");
    AXD_EXPECT(run_plan("serve", {"vx", "serve", "dense.gguf", "--port", "8081", "--config", cfg_pf},
                        dense_args, cand_model, err) == 0,
               "R3 P1-2: --config with port-file stays on Unified path even when --port is non-zero");
    AXD_EXPECT(run_plan("serve", {"vx", "serve", "dense.gguf", "--config", cfg_uni},
                        dense_args, cand_model, err) == 0,
               "R3 P1-2: --config with Unified-only serve option stays on Unified path");
  }

  // 3. P1-3: Order-independent `--mode exact` & `--kv` resolution (BOTH delegation & axd_main).
  {
    std::vector<std::string> d_a, d_b;
    std::string m_a, m_b, e_a, e_b;

    // Incompatible explicit KV (`q4`, `i8`, `--kv-q8`) rejected identically regardless of argument order.
    const int rc_q4_a = run_plan("serve", {"vx", "serve", "m.gguf", "--kv", "q4", "--mode", "exact"}, d_a, m_a, e_a);
    const int rc_q4_b = run_plan("serve", {"vx", "serve", "m.gguf", "--mode", "exact", "--kv", "q4"}, d_b, m_b, e_b);
    AXD_EXPECT(rc_q4_a == -1 && rc_q4_b == -1 && e_a == e_b && !e_a.empty(),
               "R3 P1-3: --kv q4 --mode exact and --mode exact --kv q4 reject identically");

    const int rc_i8_a = run_plan("serve", {"vx", "serve", "m.gguf", "--kv-q8", "--mode", "exact"}, d_a, m_a, e_a);
    const int rc_i8_b = run_plan("serve", {"vx", "serve", "m.gguf", "--mode", "exact", "--kv-q8"}, d_b, m_b, e_b);
    AXD_EXPECT(rc_i8_a == -1 && rc_i8_b == -1 && e_a == e_b,
               "R3 P1-3: --kv-q8 --mode exact and --mode exact --kv-q8 reject identically");

    // Compatible combinations (`--mode exact`, `--mode exact --kv f16`, `--kv f16 --mode exact`, `--kv auto`)
    // ALL resolve identically to exact_fp32=true and FP16 KV (kv_q8=false, kv_fp4=false).
    const std::vector<std::vector<std::string>> exact_orders = {
        {"vx", "serve", "m.gguf", "--mode", "exact"},
        {"vx", "serve", "m.gguf", "--mode", "exact", "--kv", "f16"},
        {"vx", "serve", "m.gguf", "--kv", "f16", "--mode", "exact"},
        {"vx", "serve", "m.gguf", "--mode", "exact", "--kv", "auto"},
        {"vx", "serve", "m.gguf", "--kv", "auto", "--mode", "exact"},
    };
    for (const auto& cmd_args : exact_orders) {
      std::vector<std::string> d_out;
      std::string cm, derr;
      const int rc = run_plan("serve", cmd_args, d_out, cm, derr);
      bool au = false, nv = false, nd = false, ef = false, q8 = true, fp4 = true;
      int p = 0;
      std::string perr;
      const bool ok = (rc == 1) && axd::cli::resolve_dense_serve_cli_for_test(d_out, au, nv, nd, ef, q8, fp4, p, perr);
      AXD_EXPECT(ok && ef && !q8 && !fp4,
                 "R3 P1-3: compatible --mode exact + --kv resolves to exact_fp32=true, FP16 KV in any order");
    }

    // Direct `axd_main` also rejects `--mode exact` + `--kv q4` identically in either order.
    bool au = false, nv = false, nd = false, ef = false, q8 = false, fp4 = false;
    int p = 0;
    std::string err1, err2;
    const bool direct1 = axd::cli::resolve_dense_serve_cli_for_test(
        {"vx", "serve", "m.gguf", "--kv", "q4", "--mode", "exact"}, au, nv, nd, ef, q8, fp4, p, err1);
    const bool direct2 = axd::cli::resolve_dense_serve_cli_for_test(
        {"vx", "serve", "m.gguf", "--mode", "exact", "--kv", "q4"}, au, nv, nd, ef, q8, fp4, p, err2);
    AXD_EXPECT(!direct1 && !direct2 && err1 == err2 && !err1.empty(),
               "R3 P1-3: direct axd_main rejects --mode exact + --kv q4 identically in either order");

    // Codex R1 P1-5 & P1-6: config `"paged-kv": false` disables auto paged KV, and `--prefill-chunk` defaults to 0 / honors 2048.
    const auto cfg_paged_false = std::filesystem::temp_directory_path() / "axd_r1_paged_false_cfg.json";
    {
      std::ofstream ofs(cfg_paged_false);
      ofs << "{\n  \"model\": \"m.gguf\",\n  \"max-slots\": 4,\n  \"paged-kv\": false,\n  \"prefill-chunk\": 2048\n}\n";
    }
    int pk_state = -99, pf_chunk = -1;
    std::string perr;
    const bool ok_pf_cfg = axd::cli::resolve_dense_serve_cli_paged_and_chunk_for_test(
        {"vx", "serve", "--config", cfg_paged_false.string()}, pk_state, pf_chunk, perr);
    std::error_code rm_ec;
    std::filesystem::remove(cfg_paged_false, rm_ec);
    AXD_EXPECT(ok_pf_cfg && pk_state == 0 && pf_chunk == 2048,
               "Codex R1 P1-5/6: config paged-kv=false disables auto paged KV and prefill-chunk=2048 is honored");

    int pk_def = -99, pf_def = -1;
    const bool ok_pf_def = axd::cli::resolve_dense_serve_cli_paged_and_chunk_for_test(
        {"vx", "serve", "m.gguf", "--max-slots", "4"}, pk_def, pf_def, perr);
    AXD_EXPECT(ok_pf_def && pk_def == -1 && pf_def == 0,
               "Codex R1 P1-5/6: unspecified paged-kv is unset (-1) and prefill-chunk defaults to 0 (auto)");

    // Codex R1 P1-3 & P1-4: GGUF TP=2 SWA layers use per-slot ring buffers (not global paged pool) AND
    // explicit `--kv-fp4` fails closed on GGUF TP=2.
    {
      const auto g12 = axd::model::make_preset_spec("gemma4-12b");
      const auto rtx3090 = axd::plan::make_preset_card("rtx3090-24g");
      axd::plan::PlanOptions po_tp;
      po_tp.max_context = 196608;
      po_tp.max_slots = 2;
      po_tp.paged_kv_pool_tokens = 196608;
      po_tp.kv_fp8_or_q8 = false;
      po_tp.kv_fp4 = false;
      po_tp.tp_world = 2;
      po_tp.parallel_pref = axd::plan::ParallelPref::TensorParallel;
      po_tp.devices = {0, 1};
      po_tp.device_vram_free_bytes = {rtx3090.vram_free_bytes, rtx3090.vram_free_bytes};
      const auto sp_tp = axd::plan::build_split_plan(g12, rtx3090, po_tp);
      AXD_EXPECT(sp_tp.tp_world == 2 && sp_tp.paged_kv_swa_blocks == 0 && sp_tp.paged_kv_global_blocks > 0 &&
                     sp_tp.kv_cache_vram_bytes < (12ull << 30),
                 "Codex R1 P1-3: GGUF TP=2 Gemma4-12B SWA KV uses ring buffers (~0.48 GiB), not global paged pool (30 GiB)");

      po_tp.kv_fp4 = true;
      bool fp4_rejected = false;
      try {
        (void)axd::plan::build_split_plan(g12, rtx3090, po_tp);
      } catch (const std::exception&) {
        fp4_rejected = true;
      }
      AXD_EXPECT(fp4_rejected, "Codex R1 P1-4: build_split_plan rejects explicit --kv-fp4 on GGUF TP=2 fail-closed");

      bool auto_ctx_fp4_rejected = false;
      try {
        (void)axd::plan::recommend_auto_context_length(g12, rtx3090, po_tp);
      } catch (const std::exception&) {
        auto_ctx_fp4_rejected = true;
      }
      AXD_EXPECT(auto_ctx_fp4_rejected,
                 "Codex R1 P1-4: recommend_auto_context_length rejects explicit --kv-fp4 on GGUF TP=2 fail-closed");
    }
  }

  // 4. P1-4: Single-slot sampler `min_p = 1.0f` parity with batch sampler.
#if defined(AXD_HAVE_CUDA)
  {
    const float logits_distinct[3] = {2.0f, 1.0f, 0.0f};
    std::vector<float> probs;
    axd::spec::softmax_sample_probs_single_slot(
        logits_distinct, 3, /*temp=*/1.0f, /*top_p=*/1.0f, /*top_k=*/2, /*min_p=*/1.0f, probs);
    AXD_EXPECT(probs.size() == 3 && std::fabs(probs[0] - 1.0f) < 1e-6f &&
                   probs[1] == 0.0f && probs[2] == 0.0f,
               "R3 P1-4: single-slot min_p=1.0f filters strictly lower-probability tokens deterministically");

    const float logits_tied[3] = {2.0f, 2.0f, 0.0f};
    axd::spec::softmax_sample_probs_single_slot(
        logits_tied, 3, /*temp=*/1.0f, /*top_p=*/1.0f, /*top_k=*/2, /*min_p=*/1.0f, probs);
    AXD_EXPECT(probs.size() == 3 && std::fabs(probs[0] - 0.5f) < 1e-6f &&
                   std::fabs(probs[1] - 0.5f) < 1e-6f && probs[2] == 0.0f,
               "R3 P1-4: single-slot min_p=1.0f preserves exact ties at max_p");

    axd::spec::softmax_sample_probs_single_slot(
        logits_distinct, 3, /*temp=*/1.0f, /*top_p=*/0.0f, /*top_k=*/2, /*min_p=*/0.0f, probs);
    AXD_EXPECT(probs.size() == 3 && std::fabs(probs[0] - 1.0f) < 1e-6f &&
                   probs[1] == 0.0f && probs[2] == 0.0f,
               "R3 P1-4: single-slot top_p=0.0f resolves deterministically to argmax");
  }
#endif

  std::printf(" [PASS] v1.0.1 Codex R3 Lane 2 Fixes (=false over --config, Config-Aware Delegation, Order-Independent --mode exact, min_p=1.0 Parity)\n");
}

void test_v101_codex_r3_lane1_fixes() {
  namespace fs = std::filesystem;
  const fs::path tmp_cache = fs::temp_directory_path() / "vx_r3_lane1_cache_test";
  std::error_code ec;
  fs::remove_all(tmp_cache, ec);
  fs::create_directories(tmp_cache / "org__repo" / "Q8_0", ec);
  struct CleanupGuard {
    fs::path dir;
    ~CleanupGuard() {
      std::error_code gec;
      fs::remove_all(dir, gec);
    }
  } guard{tmp_cache};

  auto touch_file = [](const fs::path& p) {
    std::ofstream ofs(p, std::ios::binary);
    ofs << "GGUF_TEST";
  };

  // 1. P0-1: Quant subfolder included in immutable canonical cache ID; adding Q4_K_M never shifts Q8_0!
  touch_file(tmp_cache / "org__repo" / "Q8_0" / "M-00001-of-00002.gguf");
  touch_file(tmp_cache / "org__repo" / "Q8_0" / "M-00002-of-00002.gguf");
  const auto list1 = axd::cli::list_cached_bundles(tmp_cache);
  AXD_EXPECT(list1.size() == 1 && list1[0].id == "org__repo/Q8_0/M-00001-of-00002",
             "R3 P0-1: canonical cache ID includes relative quant subfolder Q8_0/");

  fs::create_directories(tmp_cache / "org__repo" / "Q4_K_M", ec);
  touch_file(tmp_cache / "org__repo" / "Q4_K_M" / "M-00001-of-00002.gguf");
  touch_file(tmp_cache / "org__repo" / "Q4_K_M" / "M-00002-of-00002.gguf");
  const auto list2 = axd::cli::list_cached_bundles(tmp_cache);
  bool has_q8 = false, has_q4 = false;
  for (const auto& c : list2) {
    if (c.id == "org__repo/Q8_0/M-00001-of-00002") has_q8 = true;
    if (c.id == "org__repo/Q4_K_M/M-00001-of-00002") has_q4 = true;
  }
  AXD_EXPECT(list2.size() == 2 && has_q8 && has_q4,
             "R3 P0-1: adding Q4_K_M/ preserves Q8_0 canonical ID with zero -2 collision shift");

  // Ambiguous short ID `org__repo/M-00001-of-00002` MUST fail closed and delete NOTHING.
  std::string removed_id, rm_err;
  const bool amb_ok = axd::cli::remove_cached_bundle("org__repo/M-00001-of-00002", removed_id, rm_err, tmp_cache);
  AXD_EXPECT(!amb_ok && !rm_err.empty() &&
                 fs::exists(tmp_cache / "org__repo" / "Q4_K_M" / "M-00001-of-00002.gguf") &&
                 fs::exists(tmp_cache / "org__repo" / "Q8_0" / "M-00001-of-00002.gguf"),
             "R3 P0-1: ambiguous short ID rm fails closed and preserves all shards");

  // 2. P1-5: Subdir split-GGUF filter resolves cleanly under repo directory.
  const auto b_q4 = axd::cli::discover_local_bundle(
      tmp_cache / "org__repo", false, false, tmp_cache, "Q4_K_M/M-00001-of-00002.gguf");
  AXD_EXPECT(!b_q4.model_path.empty() && b_q4.shard_count == 2 && b_q4.shard_paths.size() == 2 &&
                 b_q4.model_path.parent_path().filename() == "Q4_K_M",
             "R3 P1-5: discover_local_bundle resolves subdir split-GGUF filter Q4_K_M/M-00001-of-00002.gguf");

  // Exact full-ID rm removes ONLY Q8_0 shards and leaves Q4_K_M intact.
  removed_id.clear();
  rm_err.clear();
  const bool exact_ok = axd::cli::remove_cached_bundle("org__repo/Q8_0/M-00001-of-00002", removed_id, rm_err, tmp_cache);
  AXD_EXPECT(exact_ok && removed_id == "org__repo/Q8_0/M-00001-of-00002" &&
                 !fs::exists(tmp_cache / "org__repo" / "Q8_0") &&
                 fs::exists(tmp_cache / "org__repo" / "Q4_K_M" / "M-00001-of-00002.gguf") &&
                 fs::exists(tmp_cache / "org__repo" / "Q4_K_M" / "M-00002-of-00002.gguf"),
             "R3 P0-1: exact full-ID rm deletes only Q8_0, prunes empty Q8_0 dir, and preserves Q4_K_M");

  std::printf(" [PASS] v1.0.1 Codex R3 Lane 1 Fixes (Immutable Relative Cache IDs, Ambiguous rm Guard, Subdir Split-GGUF)\n");
}

void test_fitq2_dense_avx2_and_discovery() {
  using namespace vx::fitq2;
  using namespace vx::dense_fitq2_cpu;

  // 1) All 15 FITQ 2.0 codes (`fq0p5..fq6`): AVX2 vs Scalar vs FP64 reference (M=1 Decode & M=16 Prefill,
  //    input_major tiles, FP32 s_row, Block-128 A8, rot_in=128, rot_out=128, sign_in + out_signs).
  {
    constexpr int N = 128;
    constexpr int K = 256;
    constexpr int M = 16;
    constexpr int rot_in = 128;
    constexpr int rot_out = 128;
    constexpr int a8_blk = 128;
    const int nb = K / a8_blk;

    std::mt19937 rng(20261227u);
    std::normal_distribution<float> nd(0.0f, 0.45f);
    std::vector<float> x(static_cast<size_t>(M) * K);
    for (float& v : x) v = nd(rng);

    std::vector<uint32_t> sign_in(static_cast<size_t>(K / 32));
    std::vector<uint32_t> out_signs(static_cast<size_t>(N / 32));
    for (uint32_t& w : sign_in) w = rng();
    for (uint32_t& w : out_signs) w = rng();

    std::vector<float> s_row(N);
    for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = 0.05f + 0.01f * static_cast<float>(r % 13);

    // Verify rot_a8_cpu AVX2 vs Scalar vs normative FP64+FP32 reference.
    std::vector<int8_t> x_i8_avx(static_cast<size_t>(M) * K), x_i8_sca(static_cast<size_t>(M) * K);
    std::vector<float> sc_avx(static_cast<size_t>(M) * nb), sc_sca(static_cast<size_t>(M) * nb);
    std::vector<int32_t> sum_avx(static_cast<size_t>(M) * nb), sum_sca(static_cast<size_t>(M) * nb);
    std::vector<float> wsum_avx(M), wsum_sca(M);
    rot_a8_cpu(x.data(), sign_in.data(), M, K, rot_in, a8_blk,
               x_i8_avx.data(), sc_avx.data(), sum_avx.data(), wsum_avx.data(), CpuIsa::Avx2);
    rot_a8_cpu(x.data(), sign_in.data(), M, K, rot_in, a8_blk,
               x_i8_sca.data(), sc_sca.data(), sum_sca.data(), wsum_sca.data(), CpuIsa::Scalar);

    float max_sc_diff = 0.0f;
    int max_i8_diff = 0;
    for (size_t i = 0; i < sc_avx.size(); ++i) {
      max_sc_diff = std::max(max_sc_diff, std::fabs(sc_avx[i] - sc_sca[i]));
    }
    for (size_t i = 0; i < x_i8_avx.size(); ++i) {
      max_i8_diff = std::max(max_i8_diff, std::abs(static_cast<int>(x_i8_avx[i]) - static_cast<int>(x_i8_sca[i])));
    }
    AXD_EXPECT(max_sc_diff < 1e-6f && max_i8_diff <= 1,
               "FITQ 2.0 rot_a8_cpu AVX2 matches Scalar tightly");

    // Precompute FP64 quantized activations `a_f64[m, k] = x_i8_sca[m, k] * sc_sca[m, k / a8_blk]`.
    std::vector<double> x_q_f64(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        x_q_f64[static_cast<size_t>(m) * K + k] =
            static_cast<double>(x_i8_sca[static_cast<size_t>(m) * K + k]) *
            static_cast<double>(sc_sca[static_cast<size_t>(m) * nb + (k / a8_blk)]);
      }
    }

    for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
      const Fitq2CodeSpec& cs = kFitq2CodeSpecs[ci];
      const int kt_cnt = K / 16;
      const int nt_cnt = N / 16;
      const float unit = default_unit_f32(cs);
      std::vector<uint32_t> streams(static_cast<size_t>(kt_cnt) * nt_cnt * cs.W);
      for (uint32_t& w : streams) w = rng();
      // Zero any coarse/fine pad bits if present (none for full 256-value tiles, guaranteed valid).

      // Decode input_major tiles to exact FP64 rotated weights W_tilde[N, K]
      std::vector<double> w_tilde(static_cast<size_t>(N) * K, 0.0);
      uint8_t q_tile[256];
      for (int kt = 0; kt < kt_cnt; ++kt) {
        for (int nt = 0; nt < nt_cnt; ++nt) {
          const uint32_t* tw = streams.data() + (static_cast<size_t>(kt) * nt_cnt + nt) * cs.W;
          decode_ring(tw, 256, cs, q_tile);
          for (int r = 0; r < 16; ++r) {
            const int gr = nt * 16 + r;
            const double sr = static_cast<double>(s_row[static_cast<size_t>(gr)]);
            for (int c = 0; c < 16; ++c) {
              const int gc = kt * 16 + c;
              const double wv = (static_cast<double>(q_tile[r * 16 + c]) - static_cast<double>(cs.centre)) *
                                static_cast<double>(unit) * sr;
              w_tilde[static_cast<size_t>(gr) * K + gc] = wv;
            }
          }
        }
      }

      // Golden FP64 matmul + FP64 unrotate_out
      std::vector<float> y_rot_ref(static_cast<size_t>(M) * N, 0.0f);
      for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += w_tilde[static_cast<size_t>(r) * K + k] * x_q_f64[static_cast<size_t>(m) * K + k];
          }
          y_rot_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
        }
      }
      std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
      unrotate_activations_fp64_to_fp32(y_rot_ref.data(), M, N, out_signs.data(), rot_out, y_ref.data());

      std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
      std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
      std::vector<float> y_sca_m16(static_cast<size_t>(M) * N, 0.0f);
      packed_linear_a8_cpu(static_cast<uint8_t>(cs.code), streams.data(), s_row.data(), out_signs.data(),
                           unit, rot_out, a8_blk, x_i8_sca.data(), sc_sca.data(), sum_sca.data(),
                           wsum_sca.data(), M, N, K, false, y_avx_m16.data(), CpuIsa::Avx2, 2);
      packed_linear_a8_cpu(static_cast<uint8_t>(cs.code), streams.data(), s_row.data(), out_signs.data(),
                           unit, rot_out, a8_blk, x_i8_sca.data(), sc_sca.data(), sum_sca.data(),
                           wsum_sca.data(), M, N, K, false, y_sca_m16.data(), CpuIsa::Scalar, 1);
      for (int m = 0; m < M; ++m) {
        packed_linear_a8_cpu(static_cast<uint8_t>(cs.code), streams.data(), s_row.data(), out_signs.data(),
                             unit, rot_out, a8_blk,
                             x_i8_sca.data() + static_cast<size_t>(m) * K,
                             sc_sca.data() + static_cast<size_t>(m) * nb,
                             sum_sca.data() + static_cast<size_t>(m) * nb,
                             wsum_sca.data() + m,
                             1, N, K, false, y_avx_m1.data() + static_cast<size_t>(m) * N, CpuIsa::Avx2, 1);
      }

      float max_avx_ref = 0.0f, max_avx_sca = 0.0f, max_m1_m16 = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_avx_ref = std::max(max_avx_ref, std::fabs(y_avx_m16[i] - y_ref[i]));
        max_avx_sca = std::max(max_avx_sca, std::fabs(y_avx_m16[i] - y_sca_m16[i]));
        max_m1_m16 = std::max(max_m1_m16, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      }
      AXD_EXPECT(max_avx_ref < 5e-4f && max_avx_sca < 1e-5f && max_m1_m16 == 0.0f,
                 "FITQ 2.0 packed_linear_a8_cpu matches FP64 reference, Scalar, and M=1 vs M=16 invariance");
    }

    // 2) plain8 linear (AVX2 vs Scalar vs FP64 reference, Block-128 A8, rot_out=128)
    {
      std::vector<uint8_t> u8_w(static_cast<size_t>(N) * K);
      for (uint8_t& b : u8_w) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<float> y_rot_ref(static_cast<size_t>(M) * N, 0.0f);
      for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
          double acc = 0.0;
          const double sr = static_cast<double>(s_row[static_cast<size_t>(r)]);
          for (int k = 0; k < K; ++k) {
            const int8_t qs = static_cast<int8_t>(u8_w[static_cast<size_t>(r) * K + k] ^ 0x80u);
            acc += (static_cast<double>(qs) * sr) * x_q_f64[static_cast<size_t>(m) * K + k];
          }
          y_rot_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
        }
      }
      std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
      unrotate_activations_fp64_to_fp32(y_rot_ref.data(), M, N, out_signs.data(), rot_out, y_ref.data());

      std::vector<float> y_avx(static_cast<size_t>(M) * N, 0.0f), y_sca(static_cast<size_t>(M) * N, 0.0f);
      plain8_linear_a8_cpu(u8_w.data(), s_row.data(), out_signs.data(), rot_out, a8_blk,
                           x_i8_sca.data(), sc_sca.data(), M, N, K, false, y_avx.data(), CpuIsa::Avx2, 2);
      plain8_linear_a8_cpu(u8_w.data(), s_row.data(), out_signs.data(), rot_out, a8_blk,
                           x_i8_sca.data(), sc_sca.data(), M, N, K, false, y_sca.data(), CpuIsa::Scalar, 1);
      float d_ref = 0.0f, d_sca = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        d_ref = std::max(d_ref, std::fabs(y_avx[i] - y_ref[i]));
        d_sca = std::max(d_sca, std::fabs(y_avx[i] - y_sca[i]));
      }
      AXD_EXPECT(d_ref < 5e-4f && d_sca < 1e-5f, "FITQ 2.0 plain8_linear_a8_cpu matches FP64 reference and Scalar");
    }

    // 3) packedrow (with tail ring d=320) & int8row lookup decoders
    {
      constexpr int d = 320;  // 256 full + 64 tail ring!
      constexpr int V_rows = 4;
      const uint16_t f16_half = 0x3800u;  // 0.5 in IEEE-754 FP16
      std::vector<uint16_t> scales(V_rows, f16_half);

      // int8row
      std::vector<uint8_t> u8_emb(static_cast<size_t>(V_rows) * d);
      for (uint8_t& b : u8_emb) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<float> got_i8(d);
      decode_int8row_row_cpu(u8_emb.data(), scales.data(), 2, d, got_i8.data(), 2.0f);
      float max_i8_err = 0.0f;
      for (int c = 0; c < d; ++c) {
        const float exp_v = (static_cast<float>(u8_emb[2u * d + c]) - 128.0f) * 0.5f * 2.0f;
        max_i8_err = std::max(max_i8_err, std::fabs(got_i8[static_cast<size_t>(c)] - exp_v));
      }
      AXD_EXPECT(max_i8_err < 1e-6f, "FITQ 2.0 decode_int8row_row_cpu matches exact reference");

      // packedrow (fq4 and fq6 with tail ring 64)
      for (Fitq2Code c : {Fitq2Code::FQ4, Fitq2Code::FQ6}) {
        const auto cs = fitq2_code_spec_value(c);
        const int rw = row_words(d, cs);
        const float unit = default_unit_f32(cs);
        std::vector<uint32_t> pr_streams(static_cast<size_t>(V_rows) * rw);
        for (uint32_t& w : pr_streams) w = rng();
        std::vector<float> got_pr(d);
        decode_packedrow_row_cpu(static_cast<uint8_t>(c), pr_streams.data(), scales.data(), unit, 1, d, got_pr.data(), 1.5f);
        uint8_t q_full[256], q_tail[64];
        const uint32_t* row_p = pr_streams.data() + rw;
        decode_ring(row_p, 256, cs, q_full);
        decode_ring(row_p + cs.W, 64, cs, q_tail);
        float max_pr_err = 0.0f;
        for (int j = 0; j < 256; ++j) {
          const float exp_v = ((static_cast<float>(q_full[j]) - cs.centre) * unit) * 0.5f * 1.5f;
          max_pr_err = std::max(max_pr_err, std::fabs(got_pr[static_cast<size_t>(j)] - exp_v));
        }
        for (int j = 0; j < 64; ++j) {
          const float exp_v = ((static_cast<float>(q_tail[j]) - cs.centre) * unit) * 0.5f * 1.5f;
          max_pr_err = std::max(max_pr_err, std::fabs(got_pr[static_cast<size_t>(256 + j)] - exp_v));
        }
        AXD_EXPECT(max_pr_err < 1e-5f, "FITQ 2.0 decode_packedrow_row_cpu (full + tail ring) matches exact reference");
      }
    }

    // 4) Fitq2DenseFfnCpuPool multi-threaded async FFN offload parity (SwiGLU + GeGLU, M=1 & M=8)
    {
      constexpr int H = 128;
      constexpr int N_cpu = 128;
      constexpr int R_m = 8;
      const auto cs = fitq2_code_spec_value(Fitq2Code::FQ4);
      const float unit = default_unit_f32(cs);
      const size_t n_tiles_gu = static_cast<size_t>(H / 16) * (N_cpu / 16);
      const size_t n_tiles_dn = static_cast<size_t>(N_cpu / 16) * (H / 16);
      std::vector<uint32_t> w_g(n_tiles_gu * cs.W), w_u(n_tiles_gu * cs.W), w_d(n_tiles_dn * cs.W);
      for (uint32_t& w : w_g) w = rng();
      for (uint32_t& w : w_u) w = rng();
      for (uint32_t& w : w_d) w = rng();
      std::vector<float> sr_g(N_cpu, 0.08f), sr_u(N_cpu, 0.07f), sr_d(H, 0.06f);
      std::vector<uint32_t> dn_sin(N_cpu / 32, 0xA55A1234u), dn_sout(H / 32, 0x3C99F00Fu);

      std::vector<float> x_in(static_cast<size_t>(R_m) * H);
      for (float& v : x_in) v = nd(rng);
      std::vector<int8_t> xi8(static_cast<size_t>(R_m) * H);
      std::vector<float> xsc(R_m), xws(R_m);
      std::vector<int32_t> xsu(R_m);
      rot_a8_cpu(x_in.data(), nullptr, R_m, H, 128, 128, xi8.data(), xsc.data(), xsu.data(), xws.data(), CpuIsa::Avx2);

      Fitq2DenseFfnCpuPool pool(2, CpuIsa::Avx2);
      Fitq2DenseFfnCpuPool pool_auto(0, CpuIsa::Avx2);  // Auto-resolve hardware threads (never clamp 0 -> 1 on multi-core)
      for (bool is_geglu : {false, true}) {
        std::vector<float> y_pool(static_cast<size_t>(R_m) * H, 0.0f);
        DenseFfnJob2 job{};
        job.gate_streams = w_g.data(); job.gate_s_row = sr_g.data(); job.gate_unit = unit;
        job.gate_code = static_cast<uint8_t>(cs.code); job.gate_rot_out = 1;
        job.up_streams = w_u.data(); job.up_s_row = sr_u.data(); job.up_unit = unit;
        job.up_code = static_cast<uint8_t>(cs.code); job.up_rot_out = 1;
        job.dn_streams = w_d.data(); job.dn_s_row = sr_d.data(); job.dn_out_signs = dn_sout.data();
        job.dn_sign_in = dn_sin.data(); job.dn_unit = unit; job.dn_code = static_cast<uint8_t>(cs.code);
        job.dn_rot_in = 128; job.dn_rot_out = 128;
        job.x_i8 = xi8.data(); job.x_scale = xsc.data(); job.x_sum = xsu.data(); job.x_wsum = xws.data();
        job.R = R_m; job.n_embd = H; job.n_cpu = N_cpu; job.a8_block_size = 128;
        job.is_geglu = is_geglu; job.has_gate = true; job.apply_dn_rot_out = true;
        job.y_out = y_pool.data();
        pool.submit(job);
        const double ms = pool.wait();

        std::vector<float> y_auto(static_cast<size_t>(R_m) * H, 0.0f);
        DenseFfnJob2 job_auto = job;
        job_auto.y_out = y_auto.data();
        pool_auto.submit(job_auto);
        const double ms_auto = pool_auto.wait();

        // Single-threaded reference pipeline
        std::vector<float> g_ref(static_cast<size_t>(R_m) * N_cpu), u_ref(static_cast<size_t>(R_m) * N_cpu);
        packed_linear_a8_cpu(job.gate_code, w_g.data(), sr_g.data(), nullptr, unit, 1, 128,
                             xi8.data(), xsc.data(), xsu.data(), xws.data(), R_m, N_cpu, H, false, g_ref.data(), CpuIsa::Scalar, 1);
        packed_linear_a8_cpu(job.up_code, w_u.data(), sr_u.data(), nullptr, unit, 1, 128,
                             xi8.data(), xsc.data(), xsu.data(), xws.data(), R_m, N_cpu, H, false, u_ref.data(), CpuIsa::Scalar, 1);
        std::vector<float> act(static_cast<size_t>(R_m) * N_cpu);
        for (size_t i = 0; i < act.size(); ++i) {
          const float g = g_ref[i];
          if (is_geglu) {
            constexpr float kC = 0.79788456080286535588f;
            act[i] = 0.5f * g * (1.0f + std::tanh(kC * (g + 0.044715f * g * g * g))) * u_ref[i];
          } else {
            act[i] = (g / (1.0f + std::exp(-g))) * u_ref[i];
          }
        }
        std::vector<int8_t> ai8(static_cast<size_t>(R_m) * N_cpu);
        std::vector<float> asc(R_m), aws(R_m);
        std::vector<int32_t> asu(R_m);
        rot_a8_cpu(act.data(), dn_sin.data(), R_m, N_cpu, 128, 128, ai8.data(), asc.data(), asu.data(), aws.data(), CpuIsa::Scalar);
        std::vector<float> y_ref(static_cast<size_t>(R_m) * H, 0.0f);
        packed_linear_a8_cpu(job.dn_code, w_d.data(), sr_d.data(), dn_sout.data(), unit, 128, 128,
                             ai8.data(), asc.data(), asu.data(), aws.data(), R_m, H, N_cpu, false, y_ref.data(), CpuIsa::Scalar, 1);

        float max_ffn_diff = 0.0f;
        float max_auto_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
          max_ffn_diff = std::max(max_ffn_diff, std::fabs(y_pool[i] - y_ref[i]));
          max_auto_diff = std::max(max_auto_diff, std::fabs(y_auto[i] - y_pool[i]));
        }
        AXD_EXPECT(ms >= 0.0 && ms_auto >= 0.0 && max_ffn_diff < 5e-4f && max_auto_diff < 1e-6f,
                   "FITQ 2.0 Fitq2DenseFfnCpuPool async SwiGLU/GeGLU (explicit & auto threads) matches scalar reference");
      }
    }

    // 5) `input_major` row-slice & col-slice helpers (`axd::fitq::copy_packed_row_slice` / `copy_packed_col_slice`)
    {
      const auto cs = fitq2_code_spec_value(Fitq2Code::FQ4);
      axd::fitq::Fitq1MatrixView mv{};
      mv.is_fitq2 = true;
      mv.input_major = true;
      mv.kind = vx::fitq::StorageKind::Packed;
      mv.code = static_cast<uint8_t>(cs.code);
      mv.nrows = 64;  // 4 row tiles
      mv.ncols = 48;  // 3 col tiles
      mv.tile_words = cs.W;
      std::vector<uint32_t> full_streams(static_cast<size_t>(3 * 4) * cs.W);
      for (int kt = 0; kt < 3; ++kt) {
        for (int nt = 0; nt < 4; ++nt) {
          for (int w = 0; w < cs.W; ++w) {
            full_streams[(static_cast<size_t>(kt) * 4 + nt) * cs.W + w] =
                static_cast<uint32_t>((kt << 16) | (nt << 8) | w);
          }
        }
      }
      std::vector<float> full_srow(64);
      for (int r = 0; r < 64; ++r) full_srow[static_cast<size_t>(r)] = 1.0f + 0.1f * static_cast<float>(r);
      mv.streams = full_streams.data();
      mv.s_row_f32 = full_srow.data();

      std::vector<uint32_t> rslice(static_cast<size_t>(3 * 2) * cs.W, 0u);
      std::vector<float> sr_slice(32, 0.0f);
      axd::fitq::copy_packed_row_slice(mv, 16, 32, rslice.data(), nullptr, nullptr, sr_slice.data());
      bool r_ok = true;
      for (int kt = 0; kt < 3; ++kt) {
        for (int nt = 0; nt < 2; ++nt) {
          for (int w = 0; w < cs.W; ++w) {
            const uint32_t expect = static_cast<uint32_t>((kt << 16) | ((nt + 1) << 8) | w);
            if (rslice[(static_cast<size_t>(kt) * 2 + nt) * cs.W + w] != expect) r_ok = false;
          }
        }
      }
      for (int r = 0; r < 32; ++r) {
        if (sr_slice[static_cast<size_t>(r)] != full_srow[static_cast<size_t>(16 + r)]) r_ok = false;
      }
      std::vector<uint32_t> cslice(static_cast<size_t>(2 * 4) * cs.W, 0u);
      axd::fitq::copy_packed_col_slice(mv, 16, 32, cslice.data(), nullptr);
      bool c_ok = true;
      for (int kt = 0; kt < 2; ++kt) {
        for (int nt = 0; nt < 4; ++nt) {
          for (int w = 0; w < cs.W; ++w) {
            const uint32_t expect = static_cast<uint32_t>(((kt + 1) << 16) | (nt << 8) | w);
            if (cslice[(static_cast<size_t>(kt) * 4 + nt) * cs.W + w] != expect) c_ok = false;
          }
        }
      }
      AXD_EXPECT(r_ok && c_ok, "FITQ 2.0 input_major copy_packed_row_slice & copy_packed_col_slice are bit-exact");
    }
  }

  std::printf(" [PASS] FITQ 2.0 Dense CPU AVX2 (all 15 fq0p5..fq6 + plain8 + packedrow/int8row + Block-128 A8 + FfnCpuPool + input_major slice)\n");
}

}  // namespace

#if defined(AXD_HAVE_CUDA)
static void test_ddtree_draft_depths() {
  using namespace axd::spec;

  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 1) == 1, "DDTree depth cap: window 1");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 2) == 1, "DDTree depth cap: window 2");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 3) == 2, "DDTree depth cap: window 3");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 8) == 7, "DDTree depth cap: window 8");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 15) == 14, "DDTree depth cap: window 15");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 16) == 0, "DDTree depth cap: window 16");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 17) == 0, "DDTree depth cap: window 17");
  AXD_EXPECT(dflash2::ddtree_draft_depths(16, 32) == 0, "DDTree depth cap: window 32");
  AXD_EXPECT(dflash2::ddtree_draft_depths(8, 4) == 3, "DDTree depth cap: block 8, window 4");
  AXD_EXPECT(dflash2::ddtree_draft_depths(8, 8) == 0, "DDTree depth cap: block 8, window 8");
  AXD_EXPECT(dflash2::volta_q4k_mmq(false), "Volta Q4_K MMQ enabled for FP16 KV");
  const char* mmq_env = std::getenv("AXD_VOLTA_Q4K_MMQ_INT8");
  AXD_EXPECT(dflash2::volta_q4k_mmq(true) == (mmq_env && std::string_view(mmq_env) == "1"),
             "Volta Q4_K MMQ requires an explicit INT8 opt-in");
  AXD_EXPECT(!dflash2::volta_q4k_prompt_tc(0), "Volta Q4_K prompt rows: zero is false");
  AXD_EXPECT(dflash2::volta_q4k_prompt_tc(1), "Volta Q4_K prompt rows: one is true");
  AXD_EXPECT(dflash2::volta_q4k_prompt_tc(128), "Volta Q4_K prompt rows: 128 is true");
  AXD_EXPECT(!dflash2::volta_q4k_prompt_tc(129), "Volta Q4_K prompt rows: 129 is false");
  AXD_EXPECT(!dflash2::volta_q4k_prompt_tc(4096), "Volta Q4_K prompt rows: 4096 is false");
  AXD_EXPECT(dflash2::auto_slot_window(1, 1) == 1, "INT8 Q4_K auto rows: target only");
  AXD_EXPECT(dflash2::auto_slot_window(1, 2) == 1, "INT8 Q4_K auto rows: target-only batch");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 0) == 8, "Volta Q4_K auto rows: active 0");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 1) == 8, "Volta Q4_K auto rows: active 1");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 2) == 4, "Volta Q4_K auto rows: active 2");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 3) == 2, "Volta Q4_K auto rows: active 3");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 4) == 2, "Volta Q4_K auto rows: active 4");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 5) == 1, "Volta Q4_K auto rows: active 5");
  AXD_EXPECT(dflash2::auto_slot_window(dflash2::kVoltaQ4kAutoRows, 16) == 1, "Volta Q4_K auto rows: active 16");

  auto full = std::make_unique<DFlashDdTreeCandidates>();
  auto cut = std::make_unique<DFlashDdTreeCandidates>();
  std::mt19937 rng(20261226);
  std::uniform_int_distribution<int> random_id(0, 4095);
  std::normal_distribution<float> unary_noise(0.0f, 2.0f);
  std::normal_distribution<float> compat_noise(0.0f, 1.0f);
  std::uniform_real_distribution<float> mass_dist(0.5f, 1.0f);
  const float nan = std::numeric_limits<float>::quiet_NaN();

  int deep_count = 0;
  int branched_count = 0;
  const int windows[] = {2, 3, 4, 6, 8, 12, 15, 16, 24, 32};

  for (int round = 0; round < 200; ++round) {
    full->depth = 15;
    full->top_k = 16;
    full->has_compat = 1;
    const float first_bonus = round % 4 < 2 ? 14.0f : (round % 4 == 2 ? 3.0f : 0.0f);  // deep chains .. wide trees
    for (int d = 0; d < full->depth; ++d) {
      full->row_mass[d] = mass_dist(rng);
      for (int c = 0; c < full->top_k; ++c) {
        const int index = d * full->top_k + c;
        full->cand_ids[index] = c * 4096 + random_id(rng);
        float unary = unary_noise(rng);
        if (c == 0) unary += first_bonus;
        full->cand_unary[index] = unary;
      }
      for (int p = 0; p <= full->top_k; ++p) {
        for (int c = 0; c < full->top_k; ++c) {
          full->compat[((d * (full->top_k + 1) + p) * full->top_k) + c] = compat_noise(rng);
        }
      }
    }

    for (int w : windows) {
      *cut = *full;
      const int n = dflash2::ddtree_draft_depths(16, w);
      if (n != 0) {
        cut->depth = n;
        for (int d = n; d < full->depth; ++d) {
          for (int c = 0; c < full->top_k; ++c) {
            cut->cand_ids[d * full->top_k + c] = -1;
            cut->cand_unary[d * full->top_k + c] = nan;
          }
          cut->row_mass[d] = nan;
          for (int p = 0; p <= full->top_k; ++p) {
            for (int c = 0; c < full->top_k; ++c) {
              cut->compat[((d * (full->top_k + 1) + p) * full->top_k) + c] = nan;
            }
          }
        }
      }

      DFlashProposal df_prop;
      df_prop.n_draft = 15;
      DFlashTreeBuildInput input;
      input.win_budget = w;
      input.greedy = round % 2 == 0;
      input.temperature = input.greedy ? 0.0f : 0.8f;
      input.cur_tok = 7;
      input.sel_top_k = 16;
      input.ddtree = full.get();

      axd::engine::TreeWindow full_tree;
      std::vector<JsonGrammarState> full_states;
      std::vector<int32_t> full_stoch;
      int full_primary = 0;
      int full_leaf = -1;
      int full_step = -1;
      build_dflash_verification_tree(
          df_prop, input, [](int32_t) { return false; }, [](int rows) { return 10.0 + rows; },
          full_tree, full_states, full_stoch, full_primary, full_leaf, full_step);

      input.ddtree = cut.get();
      df_prop.n_draft = n == 0 ? 15 : n;
      axd::engine::TreeWindow cut_tree;
      std::vector<JsonGrammarState> cut_states;
      std::vector<int32_t> cut_stoch;
      int cut_primary = 0;
      int cut_leaf = -1;
      int cut_step = -1;
      build_dflash_verification_tree(
          df_prop, input, [](int32_t) { return false; }, [](int rows) { return 10.0 + rows; },
          cut_tree, cut_states, cut_stoch, cut_primary, cut_leaf, cut_step);

      AXD_EXPECT(full_tree.tokens == cut_tree.tokens && full_tree.parent == cut_tree.parent &&
                     full_stoch == cut_stoch && full_primary == cut_primary,
                 "DDTree depth cap leaves the verification tree unchanged");
      AXD_EXPECT(cut_tree.tokens.size() <= static_cast<size_t>(w),
                 "DDTree verification tree respects the window budget");

      if (w >= 8 && cut_primary == w - 1) ++deep_count;
      for (size_t i = 1; i < cut_tree.parent.size(); ++i) {
        if (cut_tree.parent[i] != static_cast<int32_t>(i - 1)) {
          ++branched_count;
          break;
        }
      }

      input.win_budget = std::max(2, w - 3);
      input.ddtree = full.get();
      df_prop.n_draft = 15;
      axd::engine::TreeWindow remaining_full_tree;
      std::vector<JsonGrammarState> remaining_full_states;
      std::vector<int32_t> remaining_full_stoch;
      int remaining_full_primary = 0;
      int remaining_full_leaf = -1;
      int remaining_full_step = -1;
      build_dflash_verification_tree(
          df_prop, input, [](int32_t) { return false; }, [](int rows) { return 10.0 + rows; },
          remaining_full_tree, remaining_full_states, remaining_full_stoch,
          remaining_full_primary, remaining_full_leaf, remaining_full_step);

      input.ddtree = cut.get();
      df_prop.n_draft = n == 0 ? 15 : n;
      axd::engine::TreeWindow remaining_cut_tree;
      std::vector<JsonGrammarState> remaining_cut_states;
      std::vector<int32_t> remaining_cut_stoch;
      int remaining_cut_primary = 0;
      int remaining_cut_leaf = -1;
      int remaining_cut_step = -1;
      build_dflash_verification_tree(
          df_prop, input, [](int32_t) { return false; }, [](int rows) { return 10.0 + rows; },
          remaining_cut_tree, remaining_cut_states, remaining_cut_stoch,
          remaining_cut_primary, remaining_cut_leaf, remaining_cut_step);

      AXD_EXPECT(remaining_full_tree.tokens == remaining_cut_tree.tokens &&
                     remaining_full_tree.parent == remaining_cut_tree.parent &&
                     remaining_full_stoch == remaining_cut_stoch &&
                     remaining_full_primary == remaining_cut_primary,
                 "DDTree depth cap leaves the remaining-token tree unchanged");
    }
  }

  AXD_EXPECT(deep_count > 0, "DDTree test sees chains of the full window depth");
  AXD_EXPECT(branched_count > 0, "DDTree test sees branched trees");
  std::printf(" [PASS] DDTree draft depth cap (tree unchanged for windows 2..32)\n");
}
#endif

void test_xq_v22_cpu_avx2_and_dflash_state() {
  using namespace axd::kern::cpu;
  const int N = 32;   // multiple of 16 for TXQ
  const int K = 256;  // multiple of 128
  const int M = 16;

  std::mt19937 rng(4242u);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (float& v : x) v = nd(rng);

  auto fill_xq_blocks = [](uint32_t tp, int nrows, int ncols, std::vector<uint8_t>& buf, uint32_t seed) {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    buf.resize(static_cast<size_t>(nrows) * rb);
    const int nb_loc = ncols / 128;
    const size_t bb = rb / static_cast<size_t>(nb_loc);
    uint32_t s = seed;
    for (int r = 0; r < nrows; ++r) {
      for (int b = 0; b < nb_loc; ++b) {
        uint8_t* blk = buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
        // Valid positive FP16 scale in ~[0.0156, 0.0468]
        const uint16_t sc16 = static_cast<uint16_t>(0x2400u + (((r * 13 + b * 7 + static_cast<int>(seed)) & 7) << 8));
        blk[0] = static_cast<uint8_t>(sc16 & 0xFFu);
        blk[1] = static_cast<uint8_t>((sc16 >> 8) & 0xFFu);
        for (size_t i = 2; i < bb; ++i) {
          s = s * 1664525u + 1013904223u;
          blk[i] = static_cast<uint8_t>((s >> 24) & 0xFFu);
        }
      }
    }
  };

  const uint32_t xq_types[] = {
      static_cast<uint32_t>(vx::GgmlType::VXQ_T4F),
      static_cast<uint32_t>(vx::GgmlType::VXQ_T6),
      static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
      static_cast<uint32_t>(vx::GgmlType::ATXQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::ATXQ_T6),
      static_cast<uint32_t>(vx::GgmlType::TXQ_T3),
      static_cast<uint32_t>(vx::GgmlType::TXQ_T2),
  };

  for (uint32_t tp : xq_types) {
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    std::vector<float> row_scales;
    if (vx::ggml_is_txq(tp)) {
      row_scales.resize(static_cast<size_t>(N));
      for (int r = 0; r < N; ++r) row_scales[static_cast<size_t>(r)] = 0.02f + 0.001f * static_cast<float>(r % 7);
      // Fill deterministic non-zero TXQ tile bytes
      for (size_t i = 0; i < w_q.size(); ++i) w_q[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    } else {
      fill_xq_blocks(tp, N, K, w_q, 1001u + tp);
    }

    // Golden reference matmul
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> w_row(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      if (vx::ggml_is_txq(tp)) {
        vx::quant::dequant_txq_row(tp, w_q.data(), row_scales[static_cast<size_t>(r)], K, r, w_row.data());
      } else {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, w_row.data());
      }
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(w_row[static_cast<size_t>(k)]) * x[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    const float* rs_ptr = row_scales.empty() ? nullptr : row_scales.data();
    std::vector<float> y_ex(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(N), 0.0f);
    dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x.data(), K, M, y_ex.data(), N, false, /*exact_fp32=*/true, 1.0f, rs_ptr);
    dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false, 1.0f, rs_ptr);
    dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x.data(), K, 1, y_i8_m1.data(), N, false, /*exact_fp32=*/false, 1.0f, rs_ptr);

    auto rel_l2 = [](const float* a, const float* b, size_t n) {
      double e = 0.0, s = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        e += d * d; s += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      return std::sqrt(e / std::max(s, 1e-30));
    };
    double max_m1_m16 = 0.0;
    for (int r = 0; r < N; ++r) {
      max_m1_m16 = std::max(max_m1_m16, std::fabs(static_cast<double>(y_i8_m1[r]) - static_cast<double>(y_i8_m16[r])));
    }
    const double e_ex = rel_l2(y_ex.data(), y_ref.data(), y_ref.size());
    const double e_i8 = rel_l2(y_i8_m16.data(), y_ref.data(), y_ref.size());
    AXD_EXPECT(e_ex < 1e-5, "CPU AVX2 XQ v2.2 exact_fp32 matches golden reference");
    AXD_EXPECT(e_i8 < 1.5e-2, "CPU AVX2 XQ v2.2 vpmaddubsw matches golden reference");
    AXD_EXPECT(max_m1_m16 == 0.0, "CPU AVX2 XQ v2.2 M=1 vs M=16 is bit-exact invariant");

    // Pre-unpacked CpuFfnPool test (128x256 FFN -> 256)
    const int FFN_D = 128;
    const int FFN_H = 128;
    const size_t rb_gu = vx::quant::row_bytes(tp, FFN_D);
    const size_t rb_dn = vx::quant::row_bytes(tp, FFN_H);
    std::vector<uint8_t> wg(static_cast<size_t>(FFN_H) * rb_gu), wu(static_cast<size_t>(FFN_H) * rb_gu), wd(static_cast<size_t>(FFN_D) * rb_dn);
    std::vector<float> g_rs, u_rs, d_rs;
    if (vx::ggml_is_txq(tp)) {
      g_rs.assign(FFN_H, 0.025f); u_rs.assign(FFN_H, 0.03f); d_rs.assign(FFN_D, 0.02f);
      for (size_t i = 0; i < wg.size(); ++i) { wg[i] = static_cast<uint8_t>((i * 37u + 5u) & 0xFFu); wu[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu); }
      for (size_t i = 0; i < wd.size(); ++i) wd[i] = static_cast<uint8_t>((i * 61u + 3u) & 0xFFu);
    } else {
      fill_xq_blocks(tp, FFN_H, FFN_D, wg, 2001u + tp);
      fill_xq_blocks(tp, FFN_H, FFN_D, wu, 3001u + tp);
      fill_xq_blocks(tp, FFN_D, FFN_H, wd, 4001u + tp);
    }
    std::vector<int8_t> g_s8(FFN_H * FFN_D), u_s8(FFN_H * FFN_D), d_s8(FFN_D * FFN_H);
    std::vector<float> g_d(FFN_H * (FFN_D / 128)), u_d(FFN_H * (FFN_D / 128)), d_d(FFN_D * (FFN_H / 128));
    unpack_fitq_rows_to_i8(tp, wg.data(), rb_gu, FFN_H, FFN_D, g_s8.data(), g_d.data(), g_rs.empty() ? nullptr : g_rs.data());
    unpack_fitq_rows_to_i8(tp, wu.data(), rb_gu, FFN_H, FFN_D, u_s8.data(), u_d.data(), u_rs.empty() ? nullptr : u_rs.data());
    unpack_fitq_rows_to_i8(tp, wd.data(), rb_dn, FFN_D, FFN_H, d_s8.data(), d_d.data(), d_rs.empty() ? nullptr : d_rs.data());

    CpuNumaStripe st{};
    st.numa_node = -1;
    st.p1_r0 = 0; st.p1_r1 = FFN_H; st.p2_r0 = 0; st.p2_r1 = FFN_D;
    st.gate = wg.data(); st.up = wu.data(); st.down = wd.data();
    st.gate_s8 = g_s8.data(); st.gate_d = g_d.data();
    st.up_s8 = u_s8.data(); st.up_d = u_d.data();
    st.down_s8 = d_s8.data(); st.down_d = d_d.data();

    CpuFfnSlice sl{};
    sl.type = tp; sl.gate_type = tp; sl.up_type = tp; sl.down_type = tp;
    sl.has_gate = true; sl.n_embd = FFN_D; sl.n_cpu = FFN_H;
    sl.rb_gu = rb_gu; sl.rb_gate = rb_gu; sl.rb_up = rb_gu; sl.rb_down = rb_dn;
    sl.gate = wg.data(); sl.up = wu.data(); sl.down = wd.data();
    sl.stripes = &st; sl.num_stripes = 1;
    sl.gate_row_scales = g_rs.empty() ? nullptr : g_rs.data();
    sl.up_row_scales = u_rs.empty() ? nullptr : u_rs.data();
    sl.down_row_scales = d_rs.empty() ? nullptr : d_rs.data();

    const int FM = 8;
    std::vector<float> fx(static_cast<size_t>(FM) * FFN_D);
    for (float& v : fx) v = nd(rng);
    std::vector<float> y_pool_ex(static_cast<size_t>(FM) * FFN_D, 0.0f);
    std::vector<float> y_pool_fast(static_cast<size_t>(FM) * FFN_D, 0.0f);
    std::vector<float> y_pool_m1(static_cast<size_t>(FFN_D), 0.0f);
    CpuFfnPool pool_ex(2, {}, /*exact_fp32=*/true);
    pool_ex.compute_sync(axd::model::ActKind::SwiGLU, sl, fx.data(), FFN_D, FM, y_pool_ex.data(), FFN_D);
    CpuFfnPool pool_fast(2, {}, /*exact_fp32=*/false);
    pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, fx.data(), FFN_D, FM, y_pool_fast.data(), FFN_D);
    pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, fx.data(), FFN_D, 1, y_pool_m1.data(), FFN_D);
    const double e_pool = rel_l2(y_pool_fast.data(), y_pool_ex.data(), y_pool_ex.size());
    double max_pm1 = 0.0;
    for (int i = 0; i < FFN_D; ++i) max_pm1 = std::max(max_pm1, std::fabs(static_cast<double>(y_pool_m1[i]) - static_cast<double>(y_pool_fast[i])));
    AXD_EXPECT(e_pool < 2.5e-2, "CpuFfnPool pre-unpacked XQ v2.2 AVX2 matches exact FP32 FFN");
    AXD_EXPECT(max_pm1 == 0.0, "CpuFfnPool XQ v2.2 M=1 vs M=8 is bit-exact invariant");
  }

  // Verify DFlash shared activation state machine populates d_xq for XQ v2.2 on Volta WMMA
  {
    using namespace axd::spec;
    DFlashSharedActState dst{};
    const auto p_atxq = plan_dflash_shared_act(static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
                                               /*use_wmma_fp16=*/true, /*fitq_uses_wmma=*/true,
                                               /*has_d_xq=*/true, dst, false, 16, /*need_xq_on_wmma=*/true);
    AXD_EXPECT(p_atxq.run_quant_act && !p_atxq.quant_vtq_r64 &&
                   dst.f16 == DFlashActF16Kind::FitqRot128 && dst.xq == DFlashActXqKind::Fitq,
               "DFlash shared act state populates BOTH FitqRot128 and Fitq d_xq for XQ v2.2 on Volta WMMA");
  }

  // Verify dense_planner allows CPU AVX2 offload for overflowing XQ v2.2 models
  {
    const auto muse_atxq = axd::model::make_preset_spec(
        "muse-glimmer-30b",
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F),
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T3P5),
        static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F));
    auto hw_3060 = axd::plan::make_preset_card("rtx3060-12g");
    axd::plan::PlanOptions po;
    po.max_context = 4096;
    const auto sp_atxq = axd::plan::build_split_plan(muse_atxq, hw_3060, po);
    AXD_EXPECT(sp_atxq.host_avx2_ram_bytes > 0, "dense_planner routes XQ v2.2 overflow to Dual-NUMA CPU AVX2 + PCIe DMA");
  }
  std::printf(" [PASS] XQ v2.2 CPU AVX2 (VXQ/ATXQ/TXQ bit-exact M=1..16), CpuFfnPool, Planner & DFlash State\n");
}

static void test_xq_kv2_planner_and_cli_validation() {
  auto hw_a100 = axd::plan::make_preset_card("a100-80g");

  // 1. gemma4-12b has head_dim 256/512 -> both build_split_plan and recommend_auto_context_length MUST accept XQ-KV!
  //    While unsupported head_dim (e.g. 64) MUST still be rejected.
  {
    const auto gemma4 = axd::model::make_preset_spec("gemma4-12b");
    axd::plan::PlanOptions po;
    po.max_context = 4096;
    po.kv_fp8_or_q8 = false;
    po.kv_xq_bits = 0;
    const auto sp_g4_f16 = axd::plan::build_split_plan(gemma4, hw_a100, po);
    po.kv_xq_bits = 3;
    const auto sp_g4_xq3 = axd::plan::build_split_plan(gemma4, hw_a100, po);
    AXD_EXPECT(sp_g4_xq3.kv_cache_vram_bytes < sp_g4_f16.kv_cache_vram_bytes / 3,
               "dense_planner accepts XQ-KV on head_dim 256/512 model (gemma4-12b) with >3x KV savings");
    const auto auto_ctx = axd::plan::recommend_auto_context_length(gemma4, hw_a100, po);
    AXD_EXPECT(auto_ctx.recommended_context >= 4096,
               "recommend_auto_context_length accepts XQ-KV on head_dim 256/512 model");

    auto bad_hd = gemma4;
    bad_hd.layers[0].head_dim = 64;
    bool rejected_hd64 = false;
    try { (void)axd::plan::build_split_plan(bad_hd, hw_a100, po); }
    catch (const std::exception&) { rejected_hd64 = true; }
    AXD_EXPECT(rejected_hd64, "dense_planner rejects XQ-KV on unsupported head_dim=64");
  }

  // 2. FITQ container model MUST be rejected; valid single/TP=2/PP=2 GGUF MUST succeed!
  {
    auto qwen_gguf = axd::model::make_preset_spec("qwen3-32b");
    axd::plan::PlanOptions po_ok;
    po_ok.max_context = 4096;
    po_ok.kv_fp8_or_q8 = false;
    po_ok.kv_xq_bits = 0;
    const auto sp_f16 = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_ok);
    po_ok.kv_xq_bits = 4;
    const auto sp_xq4 = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_ok);
    po_ok.kv_xq_bits = 3;
    const auto sp_xq3 = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_ok);
    po_ok.kv_xq_bits = 2;
    const auto sp_xq2 = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_ok);
    AXD_EXPECT(sp_xq2.kv_cache_vram_bytes < sp_xq3.kv_cache_vram_bytes &&
                   sp_xq3.kv_cache_vram_bytes < sp_xq4.kv_cache_vram_bytes &&
                   sp_xq4.kv_cache_vram_bytes < sp_f16.kv_cache_vram_bytes,
               "XQ-KV2 < XQ-KV3 < XQ-KV4 < FP16 KV VRAM sizing on head_dim=128 GGUF");

    // TP=2 accepted on head_dim=128 GGUF (both fixed --ctx and --ctx auto with sharded LM head!)
    axd::plan::PlanOptions po_tp = po_ok;
    po_tp.kv_xq_bits = 3;
    po_tp.devices = {0, 1};
    po_tp.tp_world = 2;
    po_tp.tp_keep_full_head_on_rank0 = false;
    po_tp.parallel_pref = axd::plan::ParallelPref::TensorParallel;
    const auto sp_tp = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_tp);
    AXD_EXPECT(sp_tp.tp_world == 2 && sp_tp.kv_cache_vram_bytes < sp_f16.kv_cache_vram_bytes / 4,
               "dense_planner allows XQ-KV on TP=2 head_dim=128 GGUF with sharded KV sizing");
    const auto rec_tp_auto = axd::plan::recommend_auto_context_length(qwen_gguf, hw_a100, po_tp);
    AXD_EXPECT(rec_tp_auto.recommended_context >= 4096,
               "recommend_auto_context_length succeeds on TP=2 XQ-KV3 with sharded LM head");

    // PP=2 accepted on head_dim=128 GGUF
    axd::plan::PlanOptions po_pp = po_ok;
    po_pp.kv_xq_bits = 3;
    po_pp.devices = {0, 1};
    po_pp.parallel_pref = axd::plan::ParallelPref::Pipeline;
    const auto sp_pp = axd::plan::build_split_plan(qwen_gguf, hw_a100, po_pp);
    AXD_EXPECT(sp_pp.tp_world == 1, "dense_planner allows XQ-KV on PP=2 head_dim=128 GGUF");

    // FITQ container rejected
    auto qwen_fitq = qwen_gguf;
    qwen_fitq.is_fitq1_container = true;
    bool rejected_fitq = false;
    try { (void)axd::plan::build_split_plan(qwen_fitq, hw_a100, po_ok); }
    catch (const std::exception&) { rejected_fitq = true; }
    AXD_EXPECT(rejected_fitq, "dense_planner rejects XQ-KV on FITQ container model");

    // Invalid bit-width rejected
    axd::plan::PlanOptions po_bad = po_ok;
    po_bad.kv_xq_bits = 5;
    bool rejected_bad = false;
    try { (void)axd::plan::build_split_plan(qwen_gguf, hw_a100, po_bad); }
    catch (const std::exception&) { rejected_bad = true; }
    AXD_EXPECT(rejected_bad, "dense_planner rejects invalid kv_xq_bits=5");
  }

  // 3. CLI delegation accepts --kv-xq3 both before and after model path for serve/chat
  {
    const char* argv_before[] = {"vx", "serve", "--kv-xq3", "demo.gguf", "--port", "8080"};
    const char* argv_after[] = {"vx", "serve", "demo.gguf", "--kv-xq3", "--port", "8080"};
    std::vector<std::string> da1, da2;
    std::string m1, m2, e1, e2;
    const int rc1 = axd::cli::plan_dense_delegation("serve", 6, const_cast<char**>(argv_before), da1, m1, e1);
    const int rc2 = axd::cli::plan_dense_delegation("serve", 6, const_cast<char**>(argv_after), da2, m2, e2);
    AXD_EXPECT(rc1 > 0 && rc2 > 0 && m1 == "demo.gguf" && m2 == "demo.gguf",
               "plan_dense_delegation preserves model path regardless of --kv-xq3 flag order");
  }

  std::printf(" [PASS] XQ-KV v2 Planner Validation (head_dim/FITQ/TP/PP/auto-ctx) & CLI Flag Order\n");
}

void test_paged_kv_admission_control() {
  std::printf("Test: v1.1.2 Paged KV Admission Control Policy...\n");
  // 1) Idle GPU always admits head request so a huge prompt can never starve/deadlock
  AXD_EXPECT(axd::spec::paged_kv_admission_allows(/*active_slots=*/0, /*avail_blocks=*/100,
                                                  /*active_pending=*/0, /*cand_prompt=*/2000, /*cand_dec=*/192),
             "Idle scheduler always admits head job regardless of pool size");

  // 2) Large H100 pool (460K tokens = 28,750 blocks):
  //    Long-context rewrite_essay (12K in = 750 blks, 3K out = 188 blks):
  //    With 24 active slots using 18,000 pinned blocks (avail = 10,750) and 24*188 = 4,512 decode reserve,
  //    admitting slot 25 needs 4,512 + 750 + 188 = 5,450 <= 10,750 (ALLOW),
  //    while once 30 slots are active (avail = 6,250, pending = 30*188 = 5,640),
  //    admitting slot 31 needs 5,640 + 750 + 188 = 6,578 > 6,250 (BACKPRESSURE -> stays queued, 0 503s!)
  const int r_large = axd::spec::paged_kv_decode_reserve_blocks(3000, 28750, 16);
  AXD_EXPECT(r_large == 188, "Large pool reserves exact ceil(3000/16)=188 decode blocks");
  AXD_EXPECT(axd::spec::paged_kv_decode_reserve_blocks(16384, 28750, 16) == 192,
             "Large pool caps per-slot decode reserve at 192 blocks (3,072 tok)");
  AXD_EXPECT(axd::spec::paged_kv_admission_allows(24, 10750, 24 * 188, 750, 188),
             "H100 460K pool admits 25th 12K+3K slot cleanly");
  AXD_EXPECT(!axd::spec::paged_kv_admission_allows(30, 6250, 30 * 188, 750, 188),
             "H100 460K pool queues 31st 12K+3K slot instead of triggering 503 KV preemption");

  // 3) Short-context burst (write_essay: 100 in = 7 blks, 3K out = 188 blks):
  //    Even with 127 active slots, 127*188 + 7 + 188 = 24,071 <= 27,861 -> all 128 slots admit!
  AXD_EXPECT(axd::spec::paged_kv_admission_allows(127, 27861, 127 * 188, 7, 188),
             "H100 460K pool admits all 128 short-prompt write_essay slots without throttling");

  // 4) Small-VRAM pool (< 4096 blocks, e.g., 16GB V100 with 2,048 blocks) caps decode reserve at 32 blocks (512 tok)
  AXD_EXPECT(axd::spec::paged_kv_decode_reserve_blocks(4096, 2048, 16) == 32,
             "Small-VRAM pool caps decode reserve at 32 blocks (512 tok)");

  // 5) Eager preallocation (`prepare_slot_for_prompt`) vs lazy TP allocation:
  //    512-block pool; Slot A (5,632 in = 352 blks, 128 out = 8 blks) preallocates all 352 prompt blocks
  //    so `avail = 160`, `unallocated_pf(A) = 0`, `active_pending = 8`.
  //    Slot B (2,048 in = 128 blks, 1 out = 1 blk) needs `8 + 128 + 1 = 137 <= 160` -> ADMIT cleanly!
  const int a_unalloc_eager = axd::spec::paged_kv_unallocated_blocks(5632, /*allocated_blocks=*/352, 16);
  const int a_dec_res = axd::spec::paged_kv_decode_reserve_blocks(128, 512, 16);
  AXD_EXPECT(a_unalloc_eager == 0 && a_dec_res == 8,
             "Eager-preallocated prompt reports 0 unallocated prompt blocks (no double-counting)");
  AXD_EXPECT(axd::spec::paged_kv_admission_allows(/*active_slots=*/1, /*avail_blocks=*/160,
                                                  a_unalloc_eager + a_dec_res, 128, 1),
             "512-block pool admits 2048-tok B alongside eager-preallocated 5632-tok A");
  //    Preallocated Slot B prefill chunk (0 -> 512 tok = 32 blks) needs 0 additional blocks (no false 503!):
  AXD_EXPECT(axd::spec::paged_kv_unallocated_blocks(512, /*allocated_blocks=*/128, 16) == 0,
             "Preallocated prompt chunk needs 0 additional KV blocks");
  //    Lazy TP2 backend (Slot A has only 32 blocks allocated of 352 prompt blocks -> 320 unallocated):
  const int a_unalloc_lazy = axd::spec::paged_kv_unallocated_blocks(5632, /*allocated_blocks=*/32, 16);
  AXD_EXPECT(a_unalloc_lazy == 320, "Lazy backend counts exact remaining unallocated prompt blocks");
  AXD_EXPECT(!axd::spec::paged_kv_admission_allows(/*active_slots=*/1, /*avail_blocks=*/480,
                                                   a_unalloc_lazy + a_dec_res, 200, 1),
             "Lazy backend holds back candidate whose prompt would exceed pool after A finishes allocating");
  std::printf(" [PASS] v1.1.2 Paged KV Admission Control Policy\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("Running AmpereXceed-Dense Host Unit Tests...\n");
  try {
    test_gemma4_31b_anatomy_and_planner();
    test_dual_tokenizer();
    test_avx2_fitq_pool_invariance();
    test_json_schema_grammar();
    test_fitq_sp_roundtrip_and_prose_detector();
    test_vision_preprocessing_and_geometry();
    test_dflash_shared_act_state();
    test_openai_server_protocol_and_chat();
    test_v051_planner_wddm_and_ampere();
    test_v051_muse_tool_calling_and_multiseq_parser();
    test_v051_quant_and_ref_regression();
    test_v051_tokenizer_and_json_schema_regression();
    test_v051_platform_utf8_and_mapped_file();
    test_dense_multimodel_rope_and_presets();
    test_universal_ggml_kquant_dequant();
    test_universal_rope_templates_and_think_parser();
    test_muse_gguf_rope();
    test_v070_commercial_features();
    test_v040_usability_suite();
    test_engram_adapter_vxeg_and_tree_gather();
    test_issue9_tools_spec_policy_and_diagnostics();
    test_v101_codex_r1_fixes();
    test_v101_codex_r3_lane2_fixes();
    test_v101_codex_r3_lane1_fixes();
    test_xq_v22_cpu_avx2_and_dflash_state();
    test_xq_kv2_planner_and_cli_validation();
    test_fitq2_dense_avx2_and_discovery();
    test_paged_kv_admission_control();
#if defined(AXD_HAVE_CUDA)
    test_specinfer_multibranch_unbiasedness();
    test_adaptive_relax_recycling_and_grammar_jump();
    test_v083_ddtree_pairwise_and_temp_unbiasedness();
    test_ddtree_draft_depths();
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[EXCEPTION] %s\n", e.what());
    ++g_fails;
  }
  if (g_fails == 0) {
    std::printf("ALL HOST TESTS PASSED (0 failures).\n");
    return 0;
  }
  std::fprintf(stderr, "%d host test failure(s).\n", g_fails);
  return 1;
}
