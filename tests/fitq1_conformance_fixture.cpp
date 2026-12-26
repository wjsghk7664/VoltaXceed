// Conformance & unit test fixture for Morrowmake FITQ 1.0 (.fitq) container reader,
// reference codec (all 7 codes + FORMAT.md §6.8 vectors), §11.1 refusals, and Tekken v15 tokenizer.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "mistral5/mistral5_engine.h"
#include "mistral5/mistral5_fitq1_cpu.h"
#include "platform/platform.h"
#include "serve/chat_template.h"
#include "serve/tokenizer.h"

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fails;
  }
}

std::vector<uint32_t> xorshift32_words(int count) {
  uint32_t x = 0x12345678u;
  std::vector<uint32_t> out(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    out[static_cast<size_t>(i)] = x;
  }
  return out;
}

uint32_t f32_bits(float f) {
  uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  return b;
}

float bits_to_f32(uint32_t b) {
  float f = 0.0f;
  std::memcpy(&f, &b, 4);
  return f;
}

void test_section_6_8_vectors() {
  using namespace vx::fitq;
  const uint16_t srow = 0x3555u;
  const float sr = f16_bits_to_f32(srow);

  struct FullVec {
    const char* name;
    CodeType code;
    int W;
    uint32_t unit_bits;
    uint32_t exp_sum;
    uint32_t exp_check;
    uint32_t exp_w[8];
  };
  const FullVec full_vecs[] = {
      {"t2", CodeType::T2, 16, 0x3C99E99Bu, 32953u, 0x0043D88Eu,
       {0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu, 0xBF240FD8u, 0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u}},
      {"t2p5", CodeType::T2P5, 20, 0x3CA84241u, 31815u, 0x003F11F1u,
       {0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u, 0xBE7ED16Fu, 0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u}},
      {"t3", CodeType::T3, 24, 0x3CAB35F1u, 33981u, 0x0040FF36u,
       {0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du, 0xBC8664F3u, 0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u}},
      {"t3p5", CodeType::T3P5, 28, 0x3E14F4B8u, 5395u, 0x000A6906u,
       {0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u, 0xBEC68F36u, 0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u}},
      {"t4", CodeType::T4, 32, 0x3DF62ACFu, 7444u, 0x000E8E63u,
       {0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u, 0xBF002E49u, 0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u}},
      {"t5", CodeType::T5, 40, 0x3D073D59u, 29464u, 0x00395CEAu,
       {0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u, 0xBECDA073u, 0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu}},
      {"t6", CodeType::T6, 48, 0x3D16A4F8u, 29236u, 0x0038D490u,
       {0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu, 0xBE86EB59u, 0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu}},
  };

  for (const auto& fv : full_vecs) {
    const auto words = xorshift32_words(fv.W);
    check(check_ring_pad_bits(words.data(), 1, 256, fv.code), fv.name);
    uint8_t q[256] = {};
    decode_rings(words.data(), 1, 256, fv.code, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 256; ++p) {
      sum += q[p];
      chk += static_cast<uint32_t>(p + 1) * q[p];
    }
    check(sum == fv.exp_sum, fv.name);
    check(chk == fv.exp_check, fv.name);
    const auto* cs = code_spec(fv.code);
    const float unit = bits_to_f32(fv.unit_bits);
    for (int i = 0; i < 8; ++i) {
      const float w = ((static_cast<float>(q[i]) - cs->centre) * unit) * sr;
      check(f32_bits(w) == fv.exp_w[i], fv.name);
    }

    // All-zero invariant (§6.2/6.3)
    std::vector<uint32_t> zwords(static_cast<size_t>(fv.W), 0u);
    uint8_t qz[256] = {};
    decode_rings(zwords.data(), 1, 256, fv.code, qz);
    for (int i = 0; i < 256; ++i) check(qz[i] == 0u, "all-zero invariant");
  }

  // Short-ring vectors with monolithic & split-trellis pad bits (FORMAT.md §6.8)
  {
    const uint32_t w_t2p5_160[13] = {
        0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u, 0x5F1414E1u, 0x6C831E85u, 0xE5249CACu,
        0xA095D974u, 0x6CD1C189u, 0xC8F9B4D9u, 0x323F96E8u, 0xDCBC25B9u, 0x596E0000u};
    check(check_ring_pad_bits(w_t2p5_160, 1, 160, CodeType::T2P5), "t2p5 ring 160 pad ok");
    uint8_t q[160] = {};
    decode_rings(w_t2p5_160, 1, 160, CodeType::T2P5, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 160; ++p) { sum += q[p]; chk += static_cast<uint32_t>(p + 1) * q[p]; }
    check(sum == 20388u && chk == 0x00199276u, "t2p5 ring 160");

    uint32_t bad_pad[13];
    std::memcpy(bad_pad, w_t2p5_160, sizeof(bad_pad));
    bad_pad[12] |= 1u;
    check(!check_ring_pad_bits(bad_pad, 1, 160, CodeType::T2P5), "t2p5 ring 160 bad pad refused");
  }
  {
    const uint32_t w_t2p5_32[3] = {0x87985AA5u, 0x155B24A3u, 0x48200000u};
    check(check_ring_pad_bits(w_t2p5_32, 1, 32, CodeType::T2P5), "t2p5 ring 32 pad ok");
    uint8_t q[32] = {};
    decode_rings(w_t2p5_32, 1, 32, CodeType::T2P5, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 32; ++p) { sum += q[p]; chk += static_cast<uint32_t>(p + 1) * q[p]; }
    check(sum == 3584u && chk == 0x0000DE96u, "t2p5 ring 32");
  }
  {
    const uint32_t w_t3p5_160[18] = {
        0x87985AA5u, 0x155B24A3u, 0x4820F4C4u, 0x81B3AC98u, 0x703A0788u, 0x29A8E24Du, 0x89CA4F1Du, 0xC5180000u,
        0xD37862A7u, 0x3AB14B11u, 0x69BF3DF8u, 0x4E0F25F8u, 0xFCBE64A0u, 0x3565EA15u, 0x8CC6CEC6u, 0xF6DAAD69u,
        0xCD8C4692u, 0xEE9AA39Du};
    check(check_ring_pad_bits(w_t3p5_160, 1, 160, CodeType::T3P5), "t3p5 ring 160 pad ok");
    uint8_t q[160] = {};
    decode_rings(w_t3p5_160, 1, 160, CodeType::T3P5, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 160; ++p) { sum += q[p]; chk += static_cast<uint32_t>(p + 1) * q[p]; }
    check(sum == 3394u && chk == 0x00042672u, "t3p5 ring 160");

    uint32_t bad_pad[18];
    std::memcpy(bad_pad, w_t3p5_160, sizeof(bad_pad));
    bad_pad[7] |= 1u;
    check(!check_ring_pad_bits(bad_pad, 1, 160, CodeType::T3P5), "t3p5 ring 160 bad coarse pad refused");
  }
  {
    const uint32_t w_t3p5_32[4] = {0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u};
    check(check_ring_pad_bits(w_t3p5_32, 1, 32, CodeType::T3P5), "t3p5 ring 32 pad ok");
    uint8_t q[32] = {};
    decode_rings(w_t3p5_32, 1, 32, CodeType::T3P5, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 32; ++p) { sum += q[p]; chk += static_cast<uint32_t>(p + 1) * q[p]; }
    check(sum == 633u && chk == 0x00002C29u, "t3p5 ring 32");
  }
  {
    const auto w = xorshift32_words(30);
    uint8_t q[160] = {};
    decode_rings(w.data(), 1, 160, CodeType::T6, q);
    uint32_t sum = 0, chk = 0;
    for (int p = 0; p < 160; ++p) { sum += q[p]; chk += static_cast<uint32_t>(p + 1) * q[p]; }
    check(sum == 18658u && chk == 0x0016F249u, "t6 ring 160");

    uint8_t q32[32] = {};
    decode_rings(w.data(), 1, 32, CodeType::T6, q32);
    sum = 0; chk = 0;
    for (int p = 0; p < 32; ++p) { sum += q32[p]; chk += static_cast<uint32_t>(p + 1) * q32[p]; }
    check(sum == 3540u && chk == 0x0000E2CDu, "t6 ring 32");
  }
}

void test_unrotate_identity() {
  using namespace vx::fitq;
  const int N = 32, K = 64, rot_in = 32, rot_out = 16;
  const uint32_t sig_in[2] = {0xA55A1234u, 0xCAFEBABEu};
  const uint32_t sig_out[1] = {0x96321847u};

  std::vector<float> w_rot(static_cast<size_t>(N) * K);
  for (int i = 0; i < N * K; ++i) w_rot[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f);
  std::vector<float> x(K);
  for (int i = 0; i < K; ++i) x[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.27f);

  // Path 1: W = unrotate(W~), then y1 = W * x
  std::vector<float> w_orig(static_cast<size_t>(N) * K);
  unrotate_matrix_f32(w_rot.data(), N, K, sig_in, rot_in, sig_out, rot_out, w_orig.data());
  std::vector<double> y1(N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < K; ++c) y1[r] += static_cast<double>(w_orig[r * K + c]) * x[c];

  // Path 2: y2 = R_out^-1(W~ * R_in(x))
  std::vector<double> xr(K);
  for (int c = 0; c < K; ++c) xr[c] = x[c] * (((sig_in[c >> 5] >> (c & 31)) & 1u) ? -1.0 : 1.0);
  fwht_rows_f64(xr.data(), 1, K, rot_in);
  std::vector<double> yt(N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < K; ++c) yt[r] += static_cast<double>(w_rot[r * K + c]) * xr[c];
  fwht_rows_f64(yt.data(), 1, N, rot_out);
  double max_err = 0.0;
  for (int r = 0; r < N; ++r) {
    const double y2 = yt[r] * (((sig_out[r >> 5] >> (r & 31)) & 1u) ? -1.0 : 1.0);
    max_err = std::max(max_err, std::fabs(y1[r] - y2));
  }
  check(max_err < 1e-5, "unrotate_matrix_f32 W*x == R_out^-1(W~ * R_in(x))");
}

void write_synthetic_fitq(const std::filesystem::path& path,
                          bool bad_dup_key = false,
                          bool bad_sig = false,
                          bool bad_align = false,
                          bool bad_gap = false,
                          bool add_unknown = false,
                          const std::string& source_files_json = "{}",
                          const std::string& meta_model_json = "{\"model_type\":\"test\"}",
                          const std::string& activation_route = "a8") {
  // Sorted tensor order (§3.3):
  //   If add_unknown: "future.x" [0..16), "in.s" [64..68), "w.weight" [128..192)
  //   Else:           "in.s" [0..4),      "w.weight" [64..128)
  const uint64_t off_s = add_unknown ? 64 : 0;
  const uint64_t off_w_ok = add_unknown ? 128 : 64;
  const uint64_t off_w = bad_align ? (off_w_ok + 4) : off_w_ok;
  std::vector<uint8_t> payload(static_cast<size_t>(off_w + 64), 0u);

  const uint32_t sbits = 0x0000A55Au;  // 16 bits used, upper 16 bits zero!
  std::memcpy(payload.data() + off_s, &sbits, 4);
  if (bad_gap) payload[static_cast<size_t>(off_s + 5)] = 0xFFu;
  for (int i = 0; i < 16; ++i) {
    const float v = static_cast<float>(i + 1) * 0.25f;
    std::memcpy(payload.data() + off_w + i * 4, &v, 4);
  }

  const std::string h_u = add_unknown ? vx::core::sha256_hex(payload.data(), 16) : std::string();
  const std::string h_s = vx::core::sha256_hex(payload.data() + off_s, 4);
  const std::string h_w = vx::core::sha256_hex(payload.data() + off_w, 64);

  std::string tensors = "{";
  if (add_unknown) {
    tensors += "\"future.x\":{\"kind\":\"future_v9\",\"layer\":0,\"parts\":{\"blob\":[0,16]},\"role\":\"other\",\"shape\":[4]},";
  }
  tensors += "\"in.s\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{\"bits\":[" +
             std::to_string(off_s) + ",4]},\"role\":\"signs\",\"shape\":[16]},";
  tensors += "\"w.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"parts\":{\"data\":[" +
             std::to_string(off_w) + ",64]},\"role\":\"norm\",\"shape\":[16]}";
  if (bad_dup_key) {
    tensors += ",\"w.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":0,\"parts\":{\"data\":[" +
               std::to_string(off_w) + ",64]},\"role\":\"norm\",\"shape\":[16]}";
  }
  tensors += "}";

  std::string tsha = "{";
  if (add_unknown) tsha += "\"future.x\":\"" + h_u + "\",";
  tsha += "\"in.s\":\"" + h_s + "\",\"w.weight\":\"" + h_w + "\"}";

  const std::string wsha_in = "{\"tensor_sha256\":" + tsha + ",\"tensors\":" + tensors + "}";
  const std::string wsha = vx::core::sha256_hex(wsha_in.data(), wsha_in.size());

  const std::string zeros64(64, '0');
  auto build_hdr = [&](const std::string& sig_val) {
    return "{\"format\":\"FITQ\",\"meta\":{\"activation_route\":\"" + activation_route + "\",\"model\":" + meta_model_json + ","
           "\"names\":{\"embedding\":\"tok_embeddings.weight\",\"experts\":\"experts\","
           "\"head\":\"output.weight\",\"layers\":\"layers.\"},"
           "\"signature\":\"" + sig_val + "\",\"snapshot\":\"1.0\",\"source_files\":" + source_files_json + ","
           "\"tensor_sha256\":" + tsha + ",\"weights_sha256\":\"" + wsha +
           "\"},\"tensors\":" + tensors + ",\"version\":1}";
  };
  const std::string hdr_zero = build_hdr(zeros64);
  std::string sig = vx::core::sha256_hex(hdr_zero.data(), hdr_zero.size());
  if (bad_sig) sig[0] = (sig[0] == '0') ? '1' : '0';

  std::string hdr = build_hdr(sig);
  const size_t pad = (64 - ((16 + hdr.size()) % 64)) % 64;
  hdr.append(pad, ' ');

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write("FITQ", 4);
  const uint32_t ver = 1;
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&ver), 4);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void test_container_and_refusals() {
  using namespace vx::fitq;
  const auto tmp = std::filesystem::temp_directory_path() / "vx_fitq1_test_dir";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);

  // 1. Valid container + unknown record skipping
  {
    const auto p = tmp / "valid.fitq";
    write_synthetic_fitq(p, false, false, false, false, true);
    OpenOptions opt;
    opt.verify_payload_hashes = true;
    opt.verify_values = true;
    auto ff = FitqFile::open(p, opt);
    check(ff.skipped_records().count("future.x") == 1, "unknown record recorded in skipped");
    check(ff.find("w.weight") != nullptr, "valid tensor found");
    std::vector<float> vals;
    decode_exact_f32(ff, ff.require("w.weight"), vals);
    check(vals.size() == 16 && std::fabs(vals[3] - 1.0f) < 1e-6f, "decode_exact_f32 values");
    bool threw_unknown = false;
    try { (void)ff.require("future.x"); } catch (const std::exception&) { threw_unknown = true; }
    check(threw_unknown, "require(unknown) throws per §11.1");
    check(ff.validate_all(true).empty(), "validate_all(true) passes");

    // P1-01 regression: ModelFiles::tensor_data() must throw cleanly on FITQ containers instead of dereferencing null.
    const auto mf = vx::gguf::ModelFiles::open(p);
    const auto* ti = mf.tensor("w.weight");
    check(mf.is_fitq() && ti != nullptr, "ModelFiles::open exposes FITQ tensor metadata");
    bool threw_td = false;
    try { (void)mf.tensor_data(*ti); } catch (const std::exception&) { threw_td = true; }
    check(threw_td, "ModelFiles::tensor_data refuses FITQ multi-part container");

    // FORMAT.md §4.2 / §9.2 / §11.1: accept activation_route == "a16" and unknown future meta values
    const auto p_a16 = tmp / "valid_a16.fitq";
    write_synthetic_fitq(p_a16, false, false, false, false, false, "{}", "{\"model_type\":\"test\"}", "a16");
    auto ff_a16 = FitqFile::open(p_a16, opt);
    check(ff_a16.activation_route() == "a16", "FitqFile::open accepts meta.activation_route == 'a16'");

    const auto p_fut = tmp / "valid_future_route.fitq";
    write_synthetic_fitq(p_fut, false, false, false, false, false, "{}", "{\"model_type\":\"test\"}", "future_v2");
    auto ff_fut = FitqFile::open(p_fut, opt);
    check(ff_fut.activation_route() == "future_v2", "FitqFile::open tolerates unknown meta.activation_route (§4.2)");
  }

  // 2. Refusal tests (§11.1)
  auto expect_throw = [&](const char* label, const std::filesystem::path& p) {
    bool threw = false;
    try { (void)FitqFile::open(p); } catch (const std::exception&) { threw = true; }
    check(threw, label);
  };
  write_synthetic_fitq(tmp / "dup.fitq", true, false, false, false, false);
  expect_throw("duplicate JSON key refused", tmp / "dup.fitq");

  write_synthetic_fitq(tmp / "badsig.fitq", false, true, false, false, false);
  expect_throw("bad meta.signature refused", tmp / "badsig.fitq");

  write_synthetic_fitq(tmp / "badalign.fitq", false, false, true, false, false);
  expect_throw("misaligned part offset refused", tmp / "badalign.fitq");

  write_synthetic_fitq(tmp / "badgap.fitq", false, false, false, true, false);
  expect_throw("non-zero gap byte refused", tmp / "badgap.fitq");

  std::filesystem::remove_all(tmp, ec);

  // 3. Optional validation against official Morrowmake test vector files when VX_FITQ1_VECTORS_DIR is set
  if (const auto vdir_opt = vx::platform::env_utf8("VX_FITQ1_VECTORS_DIR"); vdir_opt && !vdir_opt->empty()) {
    const auto vdir = vx::platform::utf8_path(*vdir_opt);
    for (const char* name : {"drafter.fitq", "ends.fitq", "rows.fitq"}) {
      const auto path = vdir / name;
      if (std::filesystem::is_regular_file(path, ec)) {
        OpenOptions opt;
        opt.verify_payload_hashes = true;
        opt.verify_values = true;
        auto ff = FitqFile::open(path, opt);
        check(ff.validate_all(true).empty(), name);
      }
    }
  }
}

std::string base64_encode(const uint8_t* data, size_t n) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < n) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < n) ? data[i + 2] : 0u;
    const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back((i + 1 < n) ? kTab[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < n) ? kTab[v & 63] : '=');
  }
  return out;
}

void test_tekken_tokenizer() {
  const auto tmp = std::filesystem::temp_directory_path() / "vx_tekken_test.json";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out << R"({
      "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1257, "version": "v15"},
      "special_tokens": [
        {"rank": 0, "token_str": "<unk>", "is_control": true},
        {"rank": 1, "token_str": "<s>", "is_control": true},
        {"rank": 2, "token_str": "</s>", "is_control": true},
        {"rank": 3, "token_str": "[INST]", "is_control": true},
        {"rank": 4, "token_str": "[/INST]", "is_control": true},
        {"rank": 11, "token_str": "<pad>", "is_control": true},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
        {"rank": 34, "token_str": "[THINK]", "is_control": false},
        {"rank": 35, "token_str": "[/THINK]", "is_control": false},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
      ],
      "vocab": [)";
    for (int b = 0; b < 256; ++b) {
      const uint8_t byte = static_cast<uint8_t>(b);
      if (b > 0) out << ",";
      out << "{\"rank\":" << b << ",\"token_bytes\":\"" << base64_encode(&byte, 1) << "\",\"token_str\":null}";
    }
    out << R"(,{"rank":256,"token_bytes":"SGk=","token_str":"Hi"}
      ]
    })";
  }
  vx::serve::Tokenizer tok(vx::serve::load_vocab_tekken_json(tmp));
  check(tok.data().bos == 1 && tok.data().eos == 2, "tekken BOS/EOS ids");
  const auto ids = tok.encode("[THINK]Hi![/THINK]", false);
  // 34=[THINK], 1256="Hi" (1000+256), 1033='!' (1000+33), 35=[/THINK]
  check(ids.size() == 4 && ids[0] == 34 && ids[1] == 1256 && ids[2] == 1033 && ids[3] == 35,
        "tekken encode [THINK]Hi![/THINK]");
  const std::string dec = tok.decode(ids);
  check(dec == "[THINK]Hi![/THINK]", "tekken decode round-trip");
  check(!tok.data().chat_template.empty(), "tekken default Mistral v15 chat_template populated");
  {
    vx::serve::ChatTemplate ct(tok.data().chat_template, "<s>", "</s>");
    nlohmann::ordered_json msgs = nlohmann::ordered_json::array({
        {{"role", "system"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "Hi!"}},
    });
    const std::string r1 = ct.render(msgs, nullptr, true, nlohmann::ordered_json::object());
    check(r1 == "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Hi![/INST]", "tekken v15 default chat render");
    const std::string r2 = ct.render(msgs, nullptr, true, nlohmann::ordered_json{{"enable_thinking", false}});
    check(r2 == "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Hi![/INST][THINK][/THINK]",
          "tekken v15 enable_thinking=false render");
    const std::string r3 = ct.render(msgs, nullptr, true, nlohmann::ordered_json{{"reasoning_effort", "low"}});
    check(r3 == "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi![/INST]",
          "tekken v15 reasoning_effort render (official Mistral v15 section order)");
  }

  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  // P1-07 regression: Tekken active vocab clamping (default_vocab_size < n_special + raw vocab entries)
  {
    const auto clamp_dir = std::filesystem::temp_directory_path() / "vx_tekken_clamp_test";
    std::filesystem::remove_all(clamp_dir, ec);
    std::filesystem::create_directories(clamp_dir, ec);
    auto write_tk = [&](const std::filesystem::path& fp, int def_vocab) {
      std::ofstream out(fp, std::ios::binary | std::ios::trunc);
      out << "{\"config\":{\"default_num_special_tokens\":1000,\"default_vocab_size\":" << def_vocab
          << ",\"version\":\"v15\"},\"special_tokens\":["
          << "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},"
          << "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}],"
          << "\"vocab\":[";
      for (int b = 0; b < 256; ++b) {
        const uint8_t byte = static_cast<uint8_t>(b);
        if (b > 0) out << ",";
        out << "{\"rank\":" << b << ",\"token_bytes\":\"" << base64_encode(&byte, 1) << "\",\"token_str\":null}";
      }
      out << ",{\"rank\":256,\"token_bytes\":\"SGk=\",\"token_str\":\"Hi\"}]}";
    };
    const auto tk_clamp = clamp_dir / "tekken.json";
    write_tk(tk_clamp, 1256);
    vx::serve::Tokenizer ctok(vx::serve::load_vocab_tekken_json(tk_clamp, clamp_dir));
    check(ctok.data().tokens.size() == 1256, "tekken default_vocab_size=1256 clamps inactive rank 256");
    const auto cids = ctok.encode("Hi", false);
    // 'H' = 72 -> 1072, 'i' = 105 -> 1105 (both < 1256, never inactive id 1256)
    check(cids.size() == 2 && cids[0] == 1072 && cids[1] == 1105, "tekken clamped encode stays inside active vocab");

    // P1-07 + P1-08 regression: FITQ companion integrity (chat_template.jinja, tokenizer_config.json, vocab.json)
    // and active vocab <= config.json vocab_size check.
    auto sf_entry = [](const std::string& name, const std::string& content) {
      return "\"" + name + "\":{\"bytes\":" + std::to_string(content.size()) +
             ",\"sha256\":\"" + vx::core::sha256_hex(content.data(), content.size()) + "\"}";
    };
    auto write_str = [](const std::filesystem::path& fp, const std::string& s) {
      std::ofstream out(fp, std::ios::binary | std::ios::trunc);
      out.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    auto read_str = [](const std::filesystem::path& fp) {
      std::ifstream in(fp, std::ios::binary);
      return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    // Case A: Tekken + chat_template.jinja + config.json verified & tampered refusal
    const std::string tk_s = read_str(tk_clamp);
    const std::string cfg_ok = "{\"model_type\":\"nemochonk\",\"vocab_size\":1256}";
    const std::string ct_ok = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}";
    write_str(clamp_dir / "config.json", cfg_ok);
    write_str(clamp_dir / "chat_template.jinja", ct_ok);
    const std::string sf_a = "{" + sf_entry("chat_template.jinja", ct_ok) + "," +
                             sf_entry("config.json", cfg_ok) + "," +
                             sf_entry("tekken.json", tk_s) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_a);
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      const auto vd = vx::serve::load_vocab_gguf(mf);
      check(vd.tokens.size() == 1256 && vd.chat_template == ct_ok, "FITQ tekken + chat_template.jinja verified load");
    }
    write_str(clamp_dir / "chat_template.jinja", ct_ok + " TAMPERED");
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "tampered chat_template.jinja refused by FITQ source_files integrity check");
    }

    // Case B: Tekken + tokenizer_config.json tampered refusal (must not be swallowed by catch)
    std::filesystem::remove(clamp_dir / "chat_template.jinja", ec);
    const std::string tc_ok = "{\"chat_template\":\"{{ bos_token }}\"}";
    write_str(clamp_dir / "tokenizer_config.json", tc_ok);
    const std::string sf_b = "{" + sf_entry("config.json", cfg_ok) + "," +
                             sf_entry("tekken.json", tk_s) + "," +
                             sf_entry("tokenizer_config.json", tc_ok) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_b);
    write_str(clamp_dir / "tokenizer_config.json", "{\"chat_template\":\"TAMPERED\"}");
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "tampered tokenizer_config.json refused by FITQ source_files integrity check");
    }

    // Case C: Tekken vocab_default exceeding model effective_vocab refused across all config paths
    std::filesystem::remove(clamp_dir / "tokenizer_config.json", ec);
    write_tk(tk_clamp, 1257);
    const std::string tk_big = read_str(tk_clamp);
    const std::string sf_c = "{" + sf_entry("config.json", cfg_ok) + "," +
                             sf_entry("tekken.json", tk_big) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_c);
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "FITQ tekken vocab > model vocab_size refused (top-level config.json)");
    }

    // Case C1: text_config present in config.json while vocab_size is only at top-level
    const std::string cfg_tc_top = "{\"model_type\":\"nemochonk\",\"text_config\":{\"hidden_size\":3072},\"vocab_size\":1256}";
    write_str(clamp_dir / "config.json", cfg_tc_top);
    const std::string sf_c1 = "{" + sf_entry("config.json", cfg_tc_top) + "," +
                              sf_entry("tekken.json", tk_big) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_c1);
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      check(mf.fitq()->effective_vocab() == 1256, "effective_vocab reads top-level vocab_size when text_config lacks it");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "FITQ tekken vocab > top-level vocab_size refused with text_config present");
    }

    // Case C2: no external config.json; vocab_size comes from meta.model.config
    std::filesystem::remove(clamp_dir / "config.json", ec);
    const std::string sf_c2 = "{" + sf_entry("tekken.json", tk_big) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_c2,
                         "{\"config\":{\"vocab_size\":1256},\"model_type\":\"nemochonk\"}");
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      check(mf.fitq()->effective_vocab() == 1256, "effective_vocab reads meta.model.config when config.json absent");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "FITQ tekken vocab > meta.model.config vocab_size refused");
    }
    write_str(clamp_dir / "config.json", cfg_ok);

    // Case D: vocab.json fallback integrity check
    std::filesystem::remove(tk_clamp, ec);
    const std::string vj_ok = "{\"a\":0,\"b\":1}";
    const std::string mg_ok = "#version: 0.2\n";
    write_str(clamp_dir / "vocab.json", vj_ok);
    write_str(clamp_dir / "merges.txt", mg_ok);
    const std::string sf_d = "{" + sf_entry("config.json", cfg_ok) + "," +
                             sf_entry("merges.txt", mg_ok) + "," +
                             sf_entry("vocab.json", vj_ok) + "}";
    write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_d);
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      const auto vd = vx::serve::load_vocab_gguf(mf);
      check(vd.tokens.size() == 2, "FITQ vocab.json fallback verified load");
    }
    write_str(clamp_dir / "vocab.json", "{\"a\":1,\"b\":0}");
    {
      const auto mf = vx::gguf::ModelFiles::open(clamp_dir / "model.fitq");
      bool threw = false;
      try { (void)vx::serve::load_vocab_gguf(mf); } catch (const std::exception&) { threw = true; }
      check(threw, "tampered vocab.json fallback refused by FITQ source_files integrity check");
    }

    // Case E (P1-08): verify_used_source_path covers explicit, split-shard, and symlink companion MTP files
    {
      const std::string s1_ok = "MTP_SHARD_1_BYTES";
      const std::string s2_ok = "MTP_SHARD_2_BYTES";
      const std::string sym_ok = "MTP_SYMLINK_BYTES";
      write_str(clamp_dir / "mtp-00001-of-00002.gguf", s1_ok);
      write_str(clamp_dir / "mtp-00002-of-00002.gguf", s2_ok);
      write_str(clamp_dir / "weights.gguf", sym_ok);
      std::error_code sym_ec;
      std::filesystem::create_symlink(clamp_dir / "weights.gguf", clamp_dir / "mtp.gguf", sym_ec);
      const std::string sf_e = "{" + sf_entry("mtp-00001-of-00002.gguf", s1_ok) + "," +
                               sf_entry("mtp-00002-of-00002.gguf", s2_ok) + "," +
                               sf_entry("mtp.gguf", sym_ok) + "}";
      write_synthetic_fitq(clamp_dir / "model.fitq", false, false, false, false, false, sf_e);
      const auto ff_e = vx::fitq::FitqFile::open(clamp_dir / "model.fitq");
      check(ff_e.verify_used_source_path(clamp_dir / "mtp-00001-of-00002.gguf"), "verify_used_source_path shard 1 ok");
      check(ff_e.verify_used_source_path(clamp_dir / "mtp-00002-of-00002.gguf"), "verify_used_source_path shard 2 ok");
      write_str(clamp_dir / "mtp-00002-of-00002.gguf", "TAMPERED_SHARD_2");
      bool threw_s2 = false;
      try { (void)ff_e.verify_used_source_path(clamp_dir / "mtp-00002-of-00002.gguf"); } catch (const std::exception&) { threw_s2 = true; }
      check(threw_s2, "tampered split MTP shard 2 refused by verify_used_source_path");
      if (!sym_ec) {
        check(ff_e.verify_used_source_path(clamp_dir / "mtp.gguf"), "verify_used_source_path symlink mtp.gguf ok");
        write_str(clamp_dir / "weights.gguf", "TAMPERED_SYMLINK_TARGET");
        bool threw_sym = false;
        try { (void)ff_e.verify_used_source_path(clamp_dir / "mtp.gguf"); } catch (const std::exception&) { threw_sym = true; }
        check(threw_sym, "tampered symlink mtp.gguf -> weights.gguf refused by verify_used_source_path");
      }
    }
    std::filesystem::remove_all(clamp_dir, ec);
  }

  // Regression check: decode_token_bytes() undoes GPT-2 byte-level alphabet so Hangul UTF-8 is detected accurately
  {
    // Encode raw UTF-8 bytes of "가" (EA B0 80) and "서울" (EC 84 9C EC 9A B8) into GPT-2 byte alphabet
    auto to_gpt2 = [](std::string_view raw) {
      std::array<uint32_t, 256> alpha{};
      uint32_t n = 0;
      for (uint32_t b = 0; b < 256; ++b) {
        const bool pr = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        alpha[b] = pr ? b : 256 + n++;
      }
      std::string out;
      for (unsigned char b : raw) {
        const uint32_t cp = alpha[b];
        if (cp < 0x80u) {
          out.push_back(static_cast<char>(cp));
        } else {
          out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
          out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
      }
      return out;
    };
    const std::string ga_raw = "\xEA\xB0\x80";
    const std::string seoul_raw = "\xEC\x84\x9C\xEC\x9A\xB8";
    const std::string ga_enc = to_gpt2(ga_raw);
    const std::string seoul_enc = to_gpt2(seoul_raw);
    check(ga_enc != ga_raw, "GPT-2 byte alphabet transforms Hangul bytes");
    check(vx::serve::decode_token_bytes(ga_enc, vx::serve::kTokNormal) == ga_raw,
          "decode_token_bytes recovers raw UTF-8 for Hangul U+AC00");
    check(vx::serve::decode_token_bytes(seoul_enc, vx::serve::kTokNormal) == seoul_raw,
          "decode_token_bytes recovers raw UTF-8 for multi-syllable Hangul");
    check(vx::serve::decode_token_bytes("</s>", vx::serve::kTokControl) == "</s>",
          "decode_token_bytes preserves control tokens verbatim");
  }

  // Regression check: DraftDynRing snapshot/restore preserves FIFO cursor after wraparound
  {
    constexpr int kCap = 2048;
    std::vector<uint8_t> in_base(80000u, 0u);
    for (size_t i = 0; i < 65536u; ++i) in_base[i] = 1u;
    vx::mistral5::DraftDynRing live;
    std::vector<int32_t> init_toks(static_cast<size_t>(kCap + 1));
    for (int i = 0; i < kCap + 1; ++i) init_toks[static_cast<size_t>(i)] = 70000 + i;
    const bool wrapped = live.record(init_toks.data(), init_toks.size(), 0, 80000, in_base, kCap);
    check(wrapped && live.cursor == 1 && static_cast<int>(live.ids.size()) == kCap && live.ids[0] == 70000 + kCap,
          "DraftDynRing wraps FIFO slot 0 and advances cursor to 1");
    // Snapshot & restore must preserve both ids and cursor so subsequent inserts evict slot 1 identically
    const vx::mistral5::DraftDynRing snap = live;
    vx::mistral5::DraftDynRing restored = snap;
    const int32_t next_tok = 70000 + kCap + 1;
    check(live.record(&next_tok, 1, 0, 80000, in_base, kCap), "live ring wraps at slot 1");
    check(restored.record(&next_tok, 1, 0, 80000, in_base, kCap), "restored ring wraps at slot 1");
    check(live.cursor == 2 && restored.cursor == 2, "restored ring cursor matches live cursor");
    check(live.ids == restored.ids && restored.ids[0] == 70000 + kCap && restored.ids[1] == next_tok,
          "restored DraftDynRing matches continuous execution FIFO eviction order");
  }

  // Optional real tekken.json round-trip test when VX_FITQ1_TEKKEN_PATH is set
  if (const auto tk_opt = vx::platform::env_utf8("VX_FITQ1_TEKKEN_PATH"); tk_opt && !tk_opt->empty()) {
    const auto real_tk = vx::platform::utf8_path(*tk_opt);
    if (std::filesystem::is_regular_file(real_tk, ec)) {
      vx::serve::Tokenizer rtok(vx::serve::load_vocab_tekken_json(real_tk));
      const std::string sample = "안녕하세요! Binary search in C++: 12345";
      const auto rids = rtok.encode(sample, false);
      const std::string rdec = rtok.decode(rids);
      check(rdec == sample, "real tekken.json Korean+English round-trip");
    }
  }
}

void test_fitq1_cpu_avx2_parity() {
  using namespace vx::fitq;
  using namespace vx::mistral5::fitq1_cpu;

  const CpuIsa hw_isa = select_cpu_isa();
  const int M = 256;
  const int K = 256;
  const int rot_out = 128;
  uint32_t rng = 0xCAFEBABEu;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  auto rand_f = [&]() -> float {
    return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
  };

  std::vector<uint16_t> s_row(static_cast<size_t>(M));
  for (int i = 0; i < M; ++i) {
    // FP16 values around 0.5..1.5 (exact half bit patterns in 0x3800..0x3E00)
    s_row[static_cast<size_t>(i)] = static_cast<uint16_t>(0x3800u + (next_u32() & 0x05FFu));
  }
  std::vector<uint32_t> out_signs(static_cast<size_t>(M / 32));
  for (auto& w : out_signs) w = next_u32();

  // 1. Single-matrix parity across ALL 7 FITQ 1.0 codes at R = 1, 4, 17 (Scalar vs Reference AND AVX2 vs Scalar)
  const CodeType all_codes[7] = {
      CodeType::T2, CodeType::T2P5, CodeType::T3, CodeType::T3P5, CodeType::T4, CodeType::T5, CodeType::T6};
  for (CodeType ct : all_codes) {
    const auto* spec = code_spec(ct);
    const int n_tiles = (M / 16) * (K / 16);
    std::vector<uint32_t> streams(static_cast<size_t>(n_tiles) * static_cast<size_t>(spec->W));
    for (auto& w : streams) w = next_u32();
    const float unit = 0.125f;
    const int32_t c256 = spec->c256;

    // Reference decoded rotated matrix W~ [M, K]
    std::vector<uint8_t> q_tiles(static_cast<size_t>(n_tiles) * 256u);
    decode_rings(streams.data(), static_cast<size_t>(n_tiles), 256, ct, q_tiles.data());
    std::vector<float> w_ref(static_cast<size_t>(M) * static_cast<size_t>(K), 0.0f);
    for (int tr = 0; tr < M / 16; ++tr) {
      for (int tc = 0; tc < K / 16; ++tc) {
        const uint8_t* qt = q_tiles.data() + static_cast<size_t>(tr * (K / 16) + tc) * 256u;
        for (int lr = 0; lr < 16; ++lr) {
          const int row = tr * 16 + lr;
          const float sr = f16_bits_to_f32(s_row[static_cast<size_t>(row)]);
          for (int lc = 0; lc < 16; ++lc) {
            w_ref[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(tc * 16 + lc)] =
                (static_cast<float>(qt[lr * 16 + lc]) - spec->centre) * unit * sr;
          }
        }
      }
    }

    for (int R : {1, 4, 17}) {
      std::vector<int8_t> x_i8(static_cast<size_t>(R) * static_cast<size_t>(K));
      std::vector<float> x_scale(static_cast<size_t>(R));
      std::vector<int32_t> x_sum(static_cast<size_t>(R), 0);
      for (int r = 0; r < R; ++r) {
        x_scale[static_cast<size_t>(r)] = 0.02f + 0.01f * static_cast<float>(r & 3);
        int32_t s = 0;
        for (int k = 0; k < K; ++k) {
          const int q = static_cast<int>(next_u32() % 255u) - 127;
          x_i8[static_cast<size_t>(r * K + k)] = static_cast<int8_t>(q);
          s += q;
        }
        x_sum[static_cast<size_t>(r)] = s;
      }

      std::vector<double> yd(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0);
      for (int r = 0; r < R; ++r) {
        const double xs = static_cast<double>(x_scale[static_cast<size_t>(r)]);
        for (int m = 0; m < M; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(w_ref[static_cast<size_t>(m * K + k)]) *
                   static_cast<double>(x_i8[static_cast<size_t>(r * K + k)]) * xs;
          }
          yd[static_cast<size_t>(r * M + m)] = acc;
        }
      }
      fwht_rows_f64(yd.data(), R, M, rot_out);
      std::vector<float> y_ref(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0f);
      for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
          const double sg = ((out_signs[static_cast<size_t>(m >> 5)] >> (m & 31)) & 1u) ? -1.0 : 1.0;
          y_ref[static_cast<size_t>(r * M + m)] = static_cast<float>(yd[static_cast<size_t>(r * M + m)] * sg);
        }
      }

      std::vector<float> y_sc(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0f);
      packed_linear_a8_cpu(static_cast<uint8_t>(ct), streams.data(), s_row.data(), out_signs.data(),
                           unit, c256, rot_out, x_i8.data(), x_scale.data(), x_sum.data(),
                           R, M, K, y_sc.data(), CpuIsa::Scalar);

      double max_sc_ref = 0.0;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_sc_ref = std::max(max_sc_ref, std::fabs(static_cast<double>(y_sc[i]) - static_cast<double>(y_ref[i])));
      }
      check(max_sc_ref < 1e-3, "FITQ 1.0 CPU scalar packed_linear matches reference decoded matmul");

      const auto cpu_isa_f = vx::platform::isa_flags();
      if (hw_isa != CpuIsa::Scalar) {
        std::vector<float> y_avx(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0f);
        packed_linear_a8_cpu(static_cast<uint8_t>(ct), streams.data(), s_row.data(), out_signs.data(),
                             unit, c256, rot_out, x_i8.data(), x_scale.data(), x_sum.data(),
                             R, M, K, y_avx.data(), CpuIsa::Avx2);
        double max_avx_sc = 0.0;
        for (size_t i = 0; i < y_sc.size(); ++i) {
          max_avx_sc = std::max(max_avx_sc, std::fabs(static_cast<double>(y_avx[i]) - static_cast<double>(y_sc[i])));
        }
        check(max_avx_sc < 1e-4, "FITQ 1.0 CPU AVX2 packed_linear matches scalar across all 7 codes");
      }
      if (cpu_isa_f.avx2 && cpu_isa_f.fma && cpu_isa_f.f16c && cpu_isa_f.avxvnni) {
        std::vector<float> y_avxv(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0f);
        packed_linear_a8_cpu(static_cast<uint8_t>(ct), streams.data(), s_row.data(), out_signs.data(),
                             unit, c256, rot_out, x_i8.data(), x_scale.data(), x_sum.data(),
                             R, M, K, y_avxv.data(), CpuIsa::AvxVnni);
        double max_avxv_sc = 0.0;
        for (size_t i = 0; i < y_sc.size(); ++i) {
          max_avxv_sc = std::max(max_avxv_sc, std::fabs(static_cast<double>(y_avxv[i]) - static_cast<double>(y_sc[i])));
        }
        check(max_avxv_sc < 1e-4, "FITQ 1.0 CPU Intel AVX-VNNI packed_linear matches scalar across all 7 codes");
      }
      if (hw_isa == CpuIsa::Avx512Vnni) {
        std::vector<float> y_vnni(static_cast<size_t>(R) * static_cast<size_t>(M), 0.0f);
        packed_linear_a8_cpu(static_cast<uint8_t>(ct), streams.data(), s_row.data(), out_signs.data(),
                             unit, c256, rot_out, x_i8.data(), x_scale.data(), x_sum.data(),
                             R, M, K, y_vnni.data(), CpuIsa::Avx512Vnni);
        double max_vnni_sc = 0.0;
        for (size_t i = 0; i < y_sc.size(); ++i) {
          max_vnni_sc = std::max(max_vnni_sc, std::fabs(static_cast<double>(y_vnni[i]) - static_cast<double>(y_sc[i])));
        }
        check(max_vnni_sc < 1e-4, "FITQ 1.0 CPU AVX-512 VNNI packed_linear matches scalar across all 7 codes");
      }
      check(std::string(cpu_isa_name(CpuIsa::AvxVnni)) == "avxvnni", "cpu_isa_name(AvxVnni)");
      check(std::string(cpu_isa_name(CpuIsa::Avx512Vnni)) == "avx512vnni", "cpu_isa_name(Avx512Vnni)");
    }
  }

  // 2. End-to-end Fitq1CpuPool MoE test: sharded decode (R=1, 4), whole-expert prefill (R=17), and lock-striped (R=80)
  const int D_lat = 256;
  const int exp_ff = 1024;  // divisible by up_rot_out=128 and dn_rot_in=512 -> tests 2x Up shards & 2x Dn shards!
  const int dn_rot_in = 512;
  const int n_exp = 10;
  struct OwnedExp {
    std::vector<uint32_t> up_st, dn_st, up_so, dn_so, dn_si;
    std::vector<uint16_t> up_sr, dn_sr;
  };
  std::vector<OwnedExp> owned(static_cast<size_t>(n_exp));
  std::vector<HostExpertDesc> descs(static_cast<size_t>(n_exp));
  const CodeType up_codes[5] = {CodeType::T3P5, CodeType::T4, CodeType::T2, CodeType::T5, CodeType::T6};
  const CodeType dn_codes[5] = {CodeType::T4, CodeType::T3P5, CodeType::T3, CodeType::T2P5, CodeType::T4};
  for (int e = 0; e < n_exp; ++e) {
    auto& oe = owned[static_cast<size_t>(e)];
    const CodeType uc = up_codes[e % 5];
    const CodeType dc = dn_codes[e % 5];
    const auto* us = code_spec(uc);
    const auto* ds = code_spec(dc);
    oe.up_st.resize(static_cast<size_t>((exp_ff / 16) * (D_lat / 16) * us->W));
    oe.dn_st.resize(static_cast<size_t>((D_lat / 16) * (exp_ff / 16) * ds->W));
    for (auto& w : oe.up_st) w = next_u32();
    for (auto& w : oe.dn_st) w = next_u32();
    oe.up_sr.resize(static_cast<size_t>(exp_ff));
    oe.dn_sr.resize(static_cast<size_t>(D_lat));
    for (auto& h : oe.up_sr) h = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu));
    for (auto& h : oe.dn_sr) h = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu));
    oe.up_so.resize(static_cast<size_t>(exp_ff / 32));
    oe.dn_so.resize(static_cast<size_t>(D_lat / 32));
    oe.dn_si.resize(static_cast<size_t>(exp_ff / 32));
    for (auto& w : oe.up_so) w = next_u32();
    for (auto& w : oe.dn_so) w = next_u32();
    for (auto& w : oe.dn_si) w = next_u32();

    HostExpertDesc d{};
    d.up_streams = oe.up_st.data();
    d.up_s_row = oe.up_sr.data();
    d.up_out_signs = oe.up_so.data();
    d.up_unit = 0.05f;
    d.up_c256 = us->c256;
    d.up_code = static_cast<uint8_t>(uc);
    d.up_rot_out = 128;

    d.dn_streams = oe.dn_st.data();
    d.dn_s_row = oe.dn_sr.data();
    d.dn_out_signs = oe.dn_so.data();
    d.dn_sign_in = oe.dn_si.data();
    d.dn_unit = 0.05f;
    d.dn_c256 = ds->c256;
    d.dn_code = static_cast<uint8_t>(dc);
    d.dn_rot_in = static_cast<uint16_t>(dn_rot_in);
    d.dn_rot_out = 128;
    descs[static_cast<size_t>(e)] = d;
  }

  for (int tc_idx = 0; tc_idx < 4; ++tc_idx) {
    const int R = (tc_idx == 0) ? 1 : (tc_idx == 1 ? 4 : (tc_idx == 2 ? 17 : 80));
    const int ne = (tc_idx <= 1) ? 4 : n_exp;
    std::vector<int8_t> z_i8(static_cast<size_t>(R * D_lat));
    std::vector<float> z_scale(static_cast<size_t>(R));
    std::vector<int32_t> z_sum(static_cast<size_t>(R), 0);
    for (int r = 0; r < R; ++r) {
      z_scale[static_cast<size_t>(r)] = 0.015f + 0.005f * std::fabs(rand_f());
      int32_t s = 0;
      for (int c = 0; c < D_lat; ++c) {
        const int q = static_cast<int>(next_u32() % 255u) - 127;
        z_i8[static_cast<size_t>(r * D_lat + c)] = static_cast<int8_t>(q);
        s += q;
      }
      z_sum[static_cast<size_t>(r)] = s;
    }

    std::vector<int32_t> starts{0};
    std::vector<int32_t> crow;
    std::vector<float> cw;
    for (int e = 0; e < ne; ++e) {
      for (int r = 0; r < R; ++r) {
        if (((r + e) % 3) == 0 || R == 1) {
          crow.push_back(r);
          cw.push_back(0.25f + 0.5f * std::fabs(rand_f()));
        }
      }
      starts.push_back(static_cast<int32_t>(crow.size()));
    }

    std::vector<float> z_ref(static_cast<size_t>(R * D_lat), 0.0f);
    std::vector<float> z_1t(static_cast<size_t>(R * D_lat), 0.0f);
    std::vector<float> z_mt(static_cast<size_t>(R * D_lat), 0.0f);
    BatchJob job{};
    job.experts = descs.data();
    job.n_experts = ne;
    job.starts = starts.data();
    job.cell_row = crow.data();
    job.cell_w = cw.data();
    job.n_cells = static_cast<int>(crow.size());
    job.z_i8 = z_i8.data();
    job.z_scale = z_scale.data();
    job.z_sum = z_sum.data();
    job.R = R;
    job.D_lat = D_lat;
    job.exp_ff = exp_ff;
    job.clamp_c = 16.0f;

    job.z_out = z_ref.data();
    run_batch_sync(job, CpuIsa::Scalar, 1);

    job.z_out = z_1t.data();
    run_batch_sync(job, hw_isa, 1);

    job.z_out = z_mt.data();
    run_batch_sync(job, hw_isa, 4);

    double max_diff_sc = 0.0;
    double max_diff_mt = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < z_ref.size(); ++i) {
      max_diff_sc = std::max(max_diff_sc, std::fabs(static_cast<double>(z_mt[i]) - static_cast<double>(z_ref[i])));
      max_diff_mt = std::max(max_diff_mt, std::fabs(static_cast<double>(z_mt[i]) - static_cast<double>(z_1t[i])));
      max_abs = std::max(max_abs, std::fabs(static_cast<double>(z_ref[i])));
    }
    const double rel_sc = max_diff_sc / std::max(1.0, max_abs);
    const double rel_mt = max_diff_mt / std::max(1.0, max_abs);

    // Also verify lock-free per-cell `cell_out` mode is bit-exact between 4-thread AVX2 and 1-thread scalar!
    std::vector<float> c_sc(static_cast<size_t>(job.n_cells) * static_cast<size_t>(D_lat), 0.0f);
    std::vector<float> c_mt(static_cast<size_t>(job.n_cells) * static_cast<size_t>(D_lat), 0.0f);
    job.z_out = nullptr;
    job.cell_out = c_sc.data();
    run_batch_sync(job, CpuIsa::Scalar, 1);
    job.cell_out = c_mt.data();
    run_batch_sync(job, hw_isa, 4);
    size_t cell_bit_diffs = 0;
    for (size_t i = 0; i < c_sc.size(); ++i) {
      uint32_t ba = 0, bb = 0;
      std::memcpy(&ba, &c_sc[i], 4);
      std::memcpy(&bb, &c_mt[i], 4);
      if (ba != bb) ++cell_bit_diffs;
    }

    std::printf("  pool R=%2d ne=%2d (%s): rel_vs_1t=%.3e rel_vs_scalar=%.3e cell_bit_diffs=%zu\n",
                R, ne, cpu_isa_name(hw_isa), rel_mt, rel_sc, cell_bit_diffs);
    check(rel_mt < 1e-5, "Fitq1CpuPool 4-thread sharded/lock-striped matches 1-thread same-ISA");
    check(rel_sc < 1e-5, "Fitq1CpuPool multi-threaded AVX2 matches 1-thread scalar (IEEE-754 Pade [7/6])");
    check(cell_bit_diffs == 0, "Fitq1CpuPool cell_out 4-thread AVX2 is bit-exact with 1-thread scalar");

    // P1-3 regression: 0%-residency non-ascending split ({3,1} + {2,0}) reduced via cell_out in ascending le order
    // must match pure sequential ascending-le FP32 accumulation with 0 bit diffs (unlike subtotal addition).
    if (R <= 4 && ne == 4) {
      std::vector<float> seq_z(static_cast<size_t>(R * D_lat), 0.0f);
      for (int c = 0; c < job.n_cells; ++c) {
        const int rw = crow[static_cast<size_t>(c)];
        for (int d = 0; d < D_lat; ++d) {
          seq_z[static_cast<size_t>(rw * D_lat + d)] += c_sc[static_cast<size_t>(c * D_lat + d)];
        }
      }
      const int part_a[2] = {3, 1};
      const int part_b[2] = {2, 0};
      std::vector<float> comb_cells(static_cast<size_t>(job.n_cells) * static_cast<size_t>(D_lat), 0.0f);
      std::vector<int32_t> comb_crow;
      std::vector<int32_t> le_base(static_cast<size_t>(ne), -1);
      int comb_off = 0;
      auto run_part = [&](const int* les, int n_les, CpuIsa run_isa, int nt) {
        std::vector<HostExpertDesc> p_ex;
        std::vector<int32_t> p_st{0}, p_cr;
        std::vector<float> p_cw;
        const int part_off = comb_off;
        for (int i = 0; i < n_les; ++i) {
          const int e = les[i];
          p_ex.push_back(descs[static_cast<size_t>(e)]);
          le_base[static_cast<size_t>(e)] = comb_off;
          for (int c = starts[static_cast<size_t>(e)]; c < starts[static_cast<size_t>(e + 1)]; ++c) {
            p_cr.push_back(crow[static_cast<size_t>(c)]);
            p_cw.push_back(cw[static_cast<size_t>(c)]);
            comb_crow.push_back(crow[static_cast<size_t>(c)]);
            ++comb_off;
          }
          p_st.push_back(static_cast<int32_t>(p_cr.size()));
        }
        BatchJob pj = job;
        pj.experts = p_ex.data();
        pj.n_experts = static_cast<int>(p_ex.size());
        pj.starts = p_st.data();
        pj.cell_row = p_cr.data();
        pj.cell_w = p_cw.data();
        pj.n_cells = static_cast<int>(p_cr.size());
        pj.z_out = nullptr;
        pj.cell_out = comb_cells.data() + static_cast<size_t>(part_off) * static_cast<size_t>(D_lat);
        run_batch_sync(pj, run_isa, nt);
      };
      run_part(part_a, 2, CpuIsa::Scalar, 1);
      run_part(part_b, 2, hw_isa, 4);

      std::vector<float> ord_z(static_cast<size_t>(R * D_lat), 0.0f);
      for (int e = 0; e < ne; ++e) {
        const int base = le_base[static_cast<size_t>(e)];
        const int cnt = starts[static_cast<size_t>(e + 1)] - starts[static_cast<size_t>(e)];
        for (int k = 0; k < cnt; ++k) {
          const int ci = base + k;
          const int rw = comb_crow[static_cast<size_t>(ci)];
          for (int d = 0; d < D_lat; ++d) {
            ord_z[static_cast<size_t>(rw * D_lat + d)] += comb_cells[static_cast<size_t>(ci * D_lat + d)];
          }
        }
      }
      size_t split_ord_bdiff = 0;
      for (size_t i = 0; i < seq_z.size(); ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &seq_z[i], 4);
        std::memcpy(&bb, &ord_z[i], 4);
        if (ba != bb) ++split_ord_bdiff;
      }
      check(split_ord_bdiff == 0, "0%-residency non-ascending split ordered cell_out reduction is bit-exact");
    }
  }

  // 3. Pruned non-power-of-2 exp_ff (1152 = 9 * 128, Flash-422B balanced block sharding parity)
  {
    const int D_p = 384;      // 3 * 128 (non-power-of-2 latent dim)
    const int F_p = 1152;     // 9 * 128 (prime-multiple pruned expert width)
    const int ne_p = 3;
    std::vector<OwnedExp> owned_p(static_cast<size_t>(ne_p));
    std::vector<HostExpertDesc> descs_p(static_cast<size_t>(ne_p));
    const CodeType uc_p[3] = {CodeType::T5, CodeType::T2P5, CodeType::T3};
    const CodeType dc_p[3] = {CodeType::T3, CodeType::T5, CodeType::T4};
    for (int e = 0; e < ne_p; ++e) {
      auto& oe = owned_p[static_cast<size_t>(e)];
      const auto* us = code_spec(uc_p[e]);
      const auto* ds = code_spec(dc_p[e]);
      oe.up_st.resize(static_cast<size_t>((F_p / 16) * (D_p / 16) * us->W));
      oe.dn_st.resize(static_cast<size_t>((D_p / 16) * (F_p / 16) * ds->W));
      for (auto& w : oe.up_st) w = next_u32();
      for (auto& w : oe.dn_st) w = next_u32();
      oe.up_sr.resize(static_cast<size_t>(F_p));
      oe.dn_sr.resize(static_cast<size_t>(D_p));
      for (auto& h : oe.up_sr) h = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu));
      for (auto& h : oe.dn_sr) h = static_cast<uint16_t>(0x3400u + (next_u32() & 0x03FFu));
      oe.up_so.resize(static_cast<size_t>(F_p / 32));
      oe.dn_so.resize(static_cast<size_t>(D_p / 32));
      oe.dn_si.resize(static_cast<size_t>(F_p / 32));
      for (auto& w : oe.up_so) w = next_u32();
      for (auto& w : oe.dn_so) w = next_u32();
      for (auto& w : oe.dn_si) w = next_u32();
      descs_p[static_cast<size_t>(e)] = {
          oe.up_st.data(), oe.up_sr.data(), oe.up_so.data(), 0.05f, us->c256, static_cast<uint8_t>(uc_p[e]), 128,
          oe.dn_st.data(), oe.dn_sr.data(), oe.dn_so.data(), oe.dn_si.data(), 0.05f, ds->c256,
          static_cast<uint8_t>(dc_p[e]), 128, 128};
    }
    const int R_p = 2;
    std::vector<int8_t> zi8(static_cast<size_t>(R_p * D_p));
    std::vector<float> zsc(static_cast<size_t>(R_p), 0.02f);
    std::vector<int32_t> zsu(static_cast<size_t>(R_p), 0);
    for (int r = 0; r < R_p; ++r) {
      int32_t s = 0;
      for (int c = 0; c < D_p; ++c) {
        const int q = static_cast<int>(next_u32() % 255u) - 127;
        zi8[static_cast<size_t>(r * D_p + c)] = static_cast<int8_t>(q);
        s += q;
      }
      zsu[static_cast<size_t>(r)] = s;
    }
    const std::vector<int32_t> st_p = {0, 2, 4, 6};
    const std::vector<int32_t> cr_p = {0, 1, 0, 1, 0, 1};
    const std::vector<float> cw_p = {0.5f, 0.3f, 0.4f, 0.6f, 0.2f, 0.7f};
    std::vector<float> c_sc(static_cast<size_t>(6 * D_p), 0.0f);
    std::vector<float> c_mt(static_cast<size_t>(6 * D_p), 0.0f);
    BatchJob jp{};
    jp.experts = descs_p.data();
    jp.n_experts = ne_p;
    jp.starts = st_p.data();
    jp.cell_row = cr_p.data();
    jp.cell_w = cw_p.data();
    jp.n_cells = 6;
    jp.z_i8 = zi8.data();
    jp.z_scale = zsc.data();
    jp.z_sum = zsu.data();
    jp.R = R_p;
    jp.D_lat = D_p;
    jp.exp_ff = F_p;
    jp.clamp_c = 16.0f;
    jp.cell_out = c_sc.data();
    run_batch_sync(jp, CpuIsa::Scalar, 1);
    jp.cell_out = c_mt.data();
    run_batch_sync(jp, hw_isa, 4);
    size_t bdiff_p = 0;
    for (size_t i = 0; i < c_sc.size(); ++i) {
      uint32_t ba = 0, bb = 0;
      std::memcpy(&ba, &c_sc[i], 4);
      std::memcpy(&bb, &c_mt[i], 4);
      if (ba != bb) ++bdiff_p;
    }
    check(bdiff_p == 0, "Pruned exp_ff=1152 (9*128) balanced block sharding is bit-exact with scalar");
  }
}

}  // namespace

int main() {
  try {
    std::printf("[1/5] section 6.8 vectors...\n"); std::fflush(stdout);
    test_section_6_8_vectors();
    std::printf("[2/5] unrotate identity...\n"); std::fflush(stdout);
    test_unrotate_identity();
    std::printf("[3/5] container & refusals...\n"); std::fflush(stdout);
    test_container_and_refusals();
    std::printf("[4/5] tekken tokenizer...\n"); std::fflush(stdout);
    test_tekken_tokenizer();
    std::printf("[5/5] fitq1 CPU AVX2 vs scalar & pool parity...\n"); std::fflush(stdout);
    test_fitq1_cpu_avx2_parity();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
    return 1;
  }
  if (g_fails == 0) {
    std::printf("fitq1_conformance_fixture: ALL PASS\n");
    return 0;
  }
  std::fprintf(stderr, "fitq1_conformance_fixture: %d FAILURE(S)\n", g_fails);
  return 1;
}
