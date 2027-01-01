// SPDX-License-Identifier: MIT
// Unit & Parity Test Fixture for Hy4.1-flash (`hy_v4_flash`):
//   1. Bit-exact Hy4EngramHostRuntime hash (pad overhang, dead mask, rolling XOR, multi-slot rollback) + Q8_0 dequant
//   2. PreKind::HyV4 3-stage Isolated pre-tokenizer + special token handling
//   3. ThinkFenceTracker `<think:opensource>` / `</think:opensource>` & `<tool_call:opensource>` dialect
//   4. All-5-architecture ExecutionTier::NativeSpecialized (sm_70, sm_75, sm_80/86, sm_89, sm_120)
//   5. Hy4CpuMoe clamped SwiGLU (10.0) AVX2 parity vs scalar reference
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "arch/execution_tier.h"
#include "core/ggml_types.h"
#include "hy4/hy4_config.h"
#include "hy4/hy4_cpu_moe.h"
#include "hy4/hy4_engram.h"
#include "quant/dequant.h"
#include "serve/think_tracker.h"
#include "serve/tokenizer.h"

namespace {

int g_fails = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[hy4-fixture] FAIL: %s\n", msg);
    ++g_fails;
  }
}

void test_execution_tiers() {
  using vx::arch::ExecutionTier;
  using vx::arch::ModelFamily;
  const int ccs[] = {70, 75, 80, 86, 89, 90, 100, 120, 121};
  for (int cc : ccs) {
    const auto st = vx::arch::query_model_support(ModelFamily::HyV4Flash, cc / 10, cc % 10);
    expect(st.tier != ExecutionTier::Unsupported, "HyV4Flash must be supported on sm_70..sm_121");
    const bool expect_native =
        (cc == 75) ||
        (cc == 70 && vx::arch::is_pack_compiled("volta")) ||
        ((cc == 80 || cc == 86) && vx::arch::is_pack_compiled("ampere")) ||
        (cc == 89 && vx::arch::is_pack_compiled("ada")) ||
        (cc == 90 && vx::arch::is_pack_compiled("hopper")) ||
        ((cc == 100 || cc == 120 || cc == 121) && vx::arch::is_pack_compiled("blackwell"));
    if (expect_native) {
      expect(st.tier == ExecutionTier::NativeSpecialized,
             "HyV4Flash must be NativeSpecialized when corresponding arch pack is compiled");
    }
  }
  std::printf("[hy4-fixture] execution_tiers (sm_70..sm_121): PASS\n");
}

void test_engram_hash_and_dequant() {
  using namespace vx::hy4;
  // Build deterministic synthetic Engram table (256 rows x 102 B Q8_0)
  const uint64_t n_rows = 256;
  std::vector<int32_t> tok_map(32);
  for (int i = 0; i < 32; ++i) tok_map[i] = 100 + i * 7;
  const int32_t pad_id = 2;
  const int32_t img_id = 20;
  const int64_t pad_c = tok_map[pad_id];  // 114

  std::array<std::array<uint64_t, 3>, 4> mults{};
  std::array<std::array<uint64_t, 16>, 4> primes{};
  std::array<std::array<uint64_t, 16>, 4> offs{};
  for (int e = 0; e < 4; ++e) {
    mults[e] = {static_cast<uint64_t>(131 + e * 17), static_cast<uint64_t>(257 + e * 31),
                static_cast<uint64_t>(521 + e * 43)};
    for (int c = 0; c < 16; ++c) {
      primes[e][c] = static_cast<uint64_t>(11 + c * 2);
      offs[e][c] = static_cast<uint64_t>(e * 50 + (c % 5));
    }
  }

  std::vector<uint8_t> q8_tbl(n_rows * 102, 0);
  for (uint64_t r = 0; r < n_rows; ++r) {
    for (int b = 0; b < 3; ++b) {
      uint8_t* bp = q8_tbl.data() + r * 102 + b * 34;
      const uint16_t d16 = vx::quant::fp32_to_fp16(0.01f * static_cast<float>((r % 13) + b + 1));
      std::memcpy(bp, &d16, 2);
      for (int k = 0; k < 32; ++k) {
        bp[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(((static_cast<int>(r) * 7 + b * 11 + k * 3) % 201) - 100));
      }
    }
  }

  Hy4EngramHostRuntime rt;
  expect(rt.init_synthetic(tok_map, pad_id, img_id, mults, primes, offs, q8_tbl, n_rows, 4),
         "init_synthetic failed");

  // Sequence: [5, 8, 12, pad_id(2), img_id(20), 9]
  const int32_t seq[6] = {5, 8, 12, pad_id, img_id, 9};
  const uint8_t embd_flags[6] = {0, 0, 0, 0, 0, 1};  // last token is image embedding!
  std::vector<int64_t> ids(4 * 6 * 16, -1);
  std::vector<float> valid(6, -1.0f);
  rt.compute_hashes_slot(0, seq, 6, 0, embd_flags, ids.data(), valid.data(), false);

  // Check valid mask: pos 0,1,2 are VALID (pad overhang is padded, NOT dead!); pos 3(pad), 4(img), 5(embd) are DEAD!
  expect(valid[0] == 1.0f && valid[1] == 1.0f && valid[2] == 1.0f, "pos 0..2 must be valid despite short history");
  expect(valid[3] == 0.0f && valid[4] == 0.0f && valid[5] == 0.0f, "pad/image/embd tokens must be marked dead");

  // Verify exact rolling XOR formula at pos 0, 1, 2 across all 4 Engram layers & 16 heads!
  auto ref_cid = [&](int pos) -> uint64_t {
    if (pos < 0) return static_cast<uint64_t>(pad_c);
    if (embd_flags[pos] || seq[pos] == pad_id || seq[pos] == img_id) return static_cast<uint64_t>(pad_c);
    return static_cast<uint64_t>(tok_map[seq[pos]]);
  };
  for (int e = 0; e < 4; ++e) {
    for (int i = 0; i < 3; ++i) {
      const uint64_t t0 = ref_cid(i);
      const uint64_t t1 = ref_cid(i - 1);
      const uint64_t t2 = ref_cid(i - 2);
      const uint64_t r1 = (t0 * mults[e][0]) ^ (t1 * mults[e][1]);
      const uint64_t r2 = r1 ^ (t2 * mults[e][2]);
      for (int h = 0; h < 8; ++h) {
        const int64_t exp2 = static_cast<int64_t>((r1 % primes[e][h]) + offs[e][h]);
        const int64_t exp3 = static_cast<int64_t>((r2 % primes[e][8 + h]) + offs[e][8 + h]);
        expect(ids[(e * 6 + i) * 16 + h] == exp2, "engram 2-gram hash mismatch");
        expect(ids[(e * 6 + i) * 16 + 8 + h] == exp3, "engram 3-gram hash mismatch");
      }
    }
  }

  // Test multi-slot rollback: rollback slot 0 to pos=2 and feed token 15 -> must match fresh sequence [5, 8, 15]!
  rt.rollback_slot_to(0, 2);
  const int32_t tok15 = 15;
  std::vector<int64_t> ids_rb(4 * 1 * 16);
  std::vector<float> val_rb(1);
  rt.compute_hashes_slot(0, &tok15, 1, 2, nullptr, ids_rb.data(), val_rb.data(), false);
  const int32_t fresh_seq[3] = {5, 8, 15};
  std::vector<int64_t> ids_fr(4 * 3 * 16);
  std::vector<float> val_fr(3);
  rt.compute_hashes_slot(1, fresh_seq, 3, 0, nullptr, ids_fr.data(), val_fr.data(), false);
  for (int e = 0; e < 4; ++e) {
    for (int c = 0; c < 16; ++c) {
      expect(ids_rb[e * 16 + c] == ids_fr[(e * 3 + 2) * 16 + c], "rollback hash must match fresh slot");
    }
  }

  // Test AVX2+F16C Q8_0 row dequant (96 elems = 102 B) vs scalar reference
  std::vector<float> got_row(96), ref_row(96);
  for (uint64_t r = 0; r < 16; ++r) {
    const uint8_t* src = q8_tbl.data() + r * 102;
    Hy4EngramHostRuntime::dequant_q8_0_row_96(src, got_row.data());
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_0), src, ref_row.data(), 96);
    for (int i = 0; i < 96; ++i) {
      expect(std::fabs(got_row[i] - ref_row[i]) < 1e-6f, "engram Q8_0 row dequant mismatch");
    }
  }
  std::printf("[hy4-fixture] engram_hash_rollback_dequant: PASS\n");
}

void test_hy4_tokenizer_and_think_tracker() {
  using namespace vx::serve;
  VocabData vd;
  vd.model = "gpt2";
  vd.pre = "hy_v4";
  // Populate all 256 GPT-2 byte-alphabet tokens (required by Tokenizer::Tokenizer for model="gpt2").
  auto append_utf8 = [](std::string& s, uint32_t cp) {
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  };
  uint32_t extra = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    const uint32_t cp = direct ? b : extra++;
    std::string tok_s;
    append_utf8(tok_s, cp);
    vd.tokens.push_back(std::move(tok_s));
    vd.types.push_back(kTokNormal);
  }
  const int32_t id_start = static_cast<int32_t>(vd.tokens.size());
  vd.tokens.push_back("<｜hy_start:opensource｜>");
  vd.types.push_back(kTokControl);
  vd.tokens.push_back("<｜hy_middle:opensource｜>");
  vd.types.push_back(kTokControl);
  const int32_t id_end = static_cast<int32_t>(vd.tokens.size());
  vd.tokens.push_back("<｜hy_end:opensource｜>");
  vd.types.push_back(kTokControl);
  const int32_t id_think_open = static_cast<int32_t>(vd.tokens.size());
  vd.tokens.push_back("<think:opensource>");
  vd.types.push_back(kTokUserDefined);
  const int32_t id_think_close = static_cast<int32_t>(vd.tokens.size());
  vd.tokens.push_back("</think:opensource>");
  vd.types.push_back(kTokUserDefined);
  Tokenizer tok(std::move(vd));

  // Verify PreKind::HyV4 3-stage Isolated digit splitting (3-digit chunks: "1234567890" -> "123", "456", "789", "0")
  // and CJK/punctuation splitting
  const auto pieces = tok.pre_split("Hello, world! 1234567890");
  bool saw_123 = false, saw_456 = false, saw_789 = false, saw_0 = false;
  for (const auto& p : pieces) {
    if (p == "123") saw_123 = true;
    if (p == "456") saw_456 = true;
    if (p == "789") saw_789 = true;
    if (p == "0") saw_0 = true;
  }
  expect(saw_123 && saw_456 && saw_789 && saw_0, "HyV4 pre_split must chunk digits in 3s");

  // Verify special token parsing
  const auto ids = tok.encode("<｜hy_start:opensource｜><think:opensource></think:opensource><｜hy_end:opensource｜>", true);
  expect(ids.size() == 4 && ids[0] == id_start && ids[1] == id_think_open && ids[2] == id_think_close && ids[3] == id_end,
         "HyV4 special token IDs mismatch");

  // Verify ThinkFenceTracker Hy4 dialect (`<think:opensource>` / `</think:opensource>` & `<tool_call:opensource>`)
  ThinkFenceTracker tr;
  tr.reset(/*start_in_think=*/true, /*enable_tool_tracking=*/true, /*is_mistral=*/false, /*is_hy4=*/true);
  const auto step = tr.feed_reasoning_token("step 1</think:opensource>final answer");
  expect(step.closed && step.flushed_tokens == 1, "Hy4 ThinkFenceTracker must detect </think:opensource>");
  tr.feed_content("<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>");
  expect(tr.in_tool_block() && tr.tool_kind == ThinkFenceTracker::ToolBlockKind::Hy4Xml,
         "Hy4 ThinkFenceTracker must enter Hy4Xml tool block on <tool_call:opensource>");
  tr.feed_content("<arg_value:opensource>Seoul</arg_value:opensource></tool_call:opensource>");
  expect(!tr.in_tool_block(), "Hy4 ThinkFenceTracker must exit Hy4Xml tool block on </tool_call:opensource>");
  std::printf("[hy4-fixture] tokenizer_hy_v4_and_think_tracker: PASS\n");
}

void test_cpu_moe_clamped_swiglu() {
  using namespace vx::hy4;
  const int M = 2, dim = 128, inter = 128;
  const int nb = dim / 32;
  const size_t mat_b = static_cast<size_t>(inter) * nb * 34;
  std::vector<uint8_t> wg(mat_b), wu(mat_b), wd(mat_b);
  auto fill_q8 = [&](std::vector<uint8_t>& buf, int seed) {
    for (int r = 0; r < inter; ++r) {
      for (int b = 0; b < nb; ++b) {
        uint8_t* bp = buf.data() + (r * nb + b) * 34;
        const uint16_t d16 = vx::quant::fp32_to_fp16(0.25f);  // large scale to trigger clamp at 10.0!
        std::memcpy(bp, &d16, 2);
        for (int k = 0; k < 32; ++k) {
          bp[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(((r * 13 + b * 7 + k * 5 + seed) % 101) - 50));
        }
      }
    }
  };
  fill_q8(wg, 1);
  fill_q8(wu, 2);
  fill_q8(wd, 3);

  std::vector<float> x(M * dim);
  for (int i = 0; i < M * dim; ++i) x[i] = 0.5f * std::sin(static_cast<float>(i + 1) * 0.37f);

  const int32_t toks[2] = {0, 1};
  const float wts[2] = {1.5f, 2.5f};
  Hy4CpuExpertJob job{};
  job.w_gate = wg.data();
  job.w_up = wu.data();
  job.w_down = wd.data();
  job.gate_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  job.up_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  job.down_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  job.toks = toks;
  job.wts = wts;
  job.n_tok = 2;

  std::vector<float> got(M * dim, 0.0f), ref(M * dim, 0.0f);
  run_hy4_cold_experts_cpu(x.data(), nullptr, M, &job, 1, dim, inter, Hy4Constants::kSwigluLimit, got.data(), false, 2);
  for (int m = 0; m < M; ++m) {
    run_hy4_single_expert_ref_f32(x.data() + m * dim, wts[m],
                                  wg.data(), job.gate_type, wu.data(), job.up_type, wd.data(), job.down_type,
                                  dim, inter, Hy4Constants::kSwigluLimit, ref.data() + m * dim);
  }
  double dot = 0.0, na = 0.0, nb2 = 0.0;
  for (int i = 0; i < M * dim; ++i) {
    dot += double(got[i]) * ref[i];
    na += double(got[i]) * got[i];
    nb2 += double(ref[i]) * ref[i];
  }
  const double cos = (na > 0.0 && nb2 > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb2))) : 0.0;
  expect(cos >= 0.99999, "hy4_cpu_moe clamped SwiGLU parity cos < 0.99999");
  std::printf("[hy4-fixture] cpu_moe_clamped_swiglu (cos=%.7f): PASS\n", cos);
}

}  // namespace

int main() {
  try {
    test_execution_tiers();
    test_engram_hash_and_dequant();
    using vx::hy4::prefill_chunk_option;
    expect(prefill_chunk_option({}, 1024) == 1024, "prefill default");
    expect(prefill_chunk_option({}, 0) == 0, "serve auto");
    expect(prefill_chunk_option({{"chunk", "32"}}, 1024) == 32, "honor --chunk in prefill");
    expect(prefill_chunk_option({{"chunk", "32"}, {"prefill-chunk", "64"}}, 1024) == 64,
           "prefill-chunk has precedence");
    expect(prefill_chunk_option({{"chunk", "0"}}, 1024) == 0, "chunk requests auto");
    expect(prefill_chunk_option({{"prefill-chunk", "0"}, {"chunk", "32"}}, 1024) == 0,
           "explicit auto takes precedence over chunk");
    test_hy4_tokenizer_and_think_tracker();
    test_cpu_moe_clamped_swiglu();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[hy4-fixture] EXCEPTION: %s\n", e.what());
    return 2;
  }
  std::printf("[hy4-fixture] Summary: %d failure(s)\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
