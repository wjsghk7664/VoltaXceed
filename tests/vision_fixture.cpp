// Comprehensive host + optional CUDA unit tests for Qwen4 Vision Encoding, 3D Interleaved M-RoPE,
// OpenAI/Ollama multimodal APIs, prefix-cache image isolation, logprobs/top_logprobs, and completions echo.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "gguf/gguf.h"
#include "platform/platform.h"
#include "serve/backend.h"
#include "serve/chat_template.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sched.h"
#include "serve/tokenizer.h"
#include "vision/image.h"
#include "vision/vision_cuda.h"
#include "vision/vision_model.h"
#include "vision/vision_types.h"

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

// Build a minimal valid uncompressed 24-bit BMP image in memory (decodable by stb_image).
std::vector<uint8_t> make_bmp_rgb(int w, int h, uint8_t r, uint8_t g, uint8_t b, bool gradient = false) {
  const int row_bytes = ((w * 3 + 3) / 4) * 4;
  const uint32_t img_bytes = static_cast<uint32_t>(row_bytes * h);
  const uint32_t file_size = 54u + img_bytes;
  std::vector<uint8_t> out(file_size, 0);
  out[0] = 'B';
  out[1] = 'M';
  auto put32 = [&](size_t off, uint32_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  auto put16 = [&](size_t off, uint16_t v) {
    out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  };
  put32(2, file_size);
  put32(10, 54u);
  put32(14, 40u);
  put32(18, static_cast<uint32_t>(w));
  put32(22, static_cast<uint32_t>(h));
  put16(26, 1u);
  put16(28, 24u);
  put32(34, img_bytes);
  for (int y = 0; y < h; ++y) {
    // BMP rows are bottom-up
    const size_t roff = 54u + static_cast<size_t>(h - 1 - y) * static_cast<size_t>(row_bytes);
    for (int x = 0; x < w; ++x) {
      out[roff + static_cast<size_t>(x) * 3u + 0] = gradient ? static_cast<uint8_t>((b + x * 5) & 255) : b;
      out[roff + static_cast<size_t>(x) * 3u + 1] = gradient ? static_cast<uint8_t>((g + y * 5) & 255) : g;
      out[roff + static_cast<size_t>(x) * 3u + 2] = gradient ? static_cast<uint8_t>((r + x + y) & 255) : r;
    }
  }
  return out;
}

std::string base64_encode(const std::vector<uint8_t>& raw) {
  static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((raw.size() + 2) / 3) * 4);
  for (size_t i = 0; i < raw.size(); i += 3) {
    const uint32_t v = (uint32_t(raw[i]) << 16) |
                       (i + 1 < raw.size() ? uint32_t(raw[i + 1]) << 8 : 0u) |
                       (i + 2 < raw.size() ? uint32_t(raw[i + 2]) : 0u);
    out.push_back(kB64[(v >> 18) & 63]);
    out.push_back(kB64[(v >> 12) & 63]);
    out.push_back(i + 1 < raw.size() ? kB64[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < raw.size() ? kB64[v & 63] : '=');
  }
  return out;
}

// Write a tiny valid GGUF v3 synthetic Qwen4 mmproj (2L ViT, H=32, 4 heads, d_head=8, FF=64, patch=4, merge=2, out=48).
void write_tiny_mmproj_gguf(const std::filesystem::path& path) {
  std::vector<uint8_t> hdr;
  auto push_u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  };
  auto push_u64 = [&](uint64_t v) {
    for (int i = 0; i < 8; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  };
  auto push_f32 = [&](float f) {
    uint32_t v = 0;
    std::memcpy(&v, &f, 4);
    push_u32(v);
  };
  auto push_str = [&](std::string_view s) {
    push_u64(s.size());
    hdr.insert(hdr.end(), s.begin(), s.end());
  };
  auto kv_str = [&](std::string_view k, std::string_view v) { push_str(k); push_u32(8); push_str(v); };
  auto kv_u32 = [&](std::string_view k, uint32_t v) { push_str(k); push_u32(4); push_u32(v); };
  auto kv_f32 = [&](std::string_view k, float v) { push_str(k); push_u32(6); push_f32(v); };
  auto kv_bool = [&](std::string_view k, bool v) { push_str(k); push_u32(7); hdr.push_back(v ? 1 : 0); };
  auto kv_f32_arr = [&](std::string_view k, const std::vector<float>& vals) {
    push_str(k); push_u32(9); push_u32(6); push_u64(vals.size());
    for (float f : vals) push_f32(f);
  };

  const int n_layer = 2, H = 32, NH = 4, FF = 64, P = 4, M = 2, S = 4, OD = 48;
  const int pdim = 3 * P * P;
  const int mdim = H * M * M;

  struct TSpec {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> data;
  };
  std::vector<TSpec> specs;
  auto make_w = [](size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i] = 0.05f * std::sin(seed + static_cast<float>(i) * 0.137f);
    }
    return v;
  };
  auto make_ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
  auto make_zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };

  specs.push_back({"v.patch_embd.weight", {static_cast<uint64_t>(P), static_cast<uint64_t>(P), 3, static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * pdim), 1.0f)});
  specs.push_back({"v.patch_embd.weight.1", {static_cast<uint64_t>(P), static_cast<uint64_t>(P), 3, static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * pdim), 2.0f)});
  specs.push_back({"v.patch_embd.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
  specs.push_back({"v.position_embd.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(S * S)}, make_w(static_cast<size_t>(S * S * H), 3.0f)});
  for (int l = 0; l < n_layer; ++l) {
    const std::string pfx = "v.blk." + std::to_string(l) + ".";
    const float sf = static_cast<float>(l + 1) * 10.0f;
    specs.push_back({pfx + "ln1.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
    specs.push_back({pfx + "ln1.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
    specs.push_back({pfx + "attn_qkv.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(3 * H)}, make_w(static_cast<size_t>(3 * H * H), sf + 1.f)});
    specs.push_back({pfx + "attn_qkv.bias", {static_cast<uint64_t>(3 * H)}, make_zeros(static_cast<size_t>(3 * H))});
    specs.push_back({pfx + "attn_out.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * H), sf + 2.f)});
    specs.push_back({pfx + "attn_out.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
    specs.push_back({pfx + "ln2.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
    specs.push_back({pfx + "ln2.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
    specs.push_back({pfx + "ffn_up.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(FF)}, make_w(static_cast<size_t>(FF * H), sf + 3.f)});
    specs.push_back({pfx + "ffn_up.bias", {static_cast<uint64_t>(FF)}, make_zeros(static_cast<size_t>(FF))});
    specs.push_back({pfx + "ffn_down.weight", {static_cast<uint64_t>(FF), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * FF), sf + 4.f)});
    specs.push_back({pfx + "ffn_down.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
  }
  specs.push_back({"v.post_ln.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
  specs.push_back({"v.post_ln.bias", {static_cast<uint64_t>(H)}, make_zeros(static_cast<size_t>(H))});
  specs.push_back({"mm.0.weight", {static_cast<uint64_t>(mdim), static_cast<uint64_t>(mdim)}, make_w(static_cast<size_t>(mdim * mdim), 50.f)});
  specs.push_back({"mm.0.bias", {static_cast<uint64_t>(mdim)}, make_zeros(static_cast<size_t>(mdim))});
  specs.push_back({"mm.2.weight", {static_cast<uint64_t>(mdim), static_cast<uint64_t>(OD)}, make_w(static_cast<size_t>(OD * mdim), 60.f)});
  specs.push_back({"mm.2.bias", {static_cast<uint64_t>(OD)}, make_zeros(static_cast<size_t>(OD))});

  // Magic + v3 + n_tensors + n_kv
  hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
  push_u32(3);
  push_u64(specs.size());
  push_u64(15);

  kv_str("general.architecture", "clip");
  kv_str("general.type", "mmproj");
  kv_str("clip.projector_type", "qwen3vl_merger");
  kv_bool("clip.has_vision_encoder", true);
  kv_bool("clip.use_gelu", true);
  kv_u32("clip.vision.block_count", static_cast<uint32_t>(n_layer));
  kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(H));
  kv_u32("clip.vision.attention.head_count", static_cast<uint32_t>(NH));
  kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(FF));
  kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(OD));
  kv_u32("clip.vision.patch_size", static_cast<uint32_t>(P));
  kv_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(M));
  kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
  kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
  kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

  // Tensor directory (all F32, 32-byte aligned)
  uint64_t cur_off = 0;
  std::vector<uint64_t> offsets;
  for (const auto& t : specs) {
    offsets.push_back(cur_off);
    push_str(t.name);
    push_u32(static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) push_u64(d);
    push_u32(0);  // GGML_TYPE_F32
    push_u64(cur_off);
    const uint64_t nb = t.data.size() * sizeof(float);
    cur_off += ((nb + 31ull) / 32ull) * 32ull;
  }

  while ((hdr.size() % 32u) != 0) hdr.push_back(0);
  const size_t data_start = hdr.size();
  hdr.resize(data_start + static_cast<size_t>(cur_off), 0);
  for (size_t i = 0; i < specs.size(); ++i) {
    std::memcpy(hdr.data() + data_start + static_cast<size_t>(offsets[i]),
                specs[i].data.data(), specs[i].data.size() * sizeof(float));
  }

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  check(static_cast<bool>(f), "open synthetic mmproj gguf");
  f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  f.close();
}

vx::serve::VocabData make_vision_vocab() {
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
  (void)add_sp("<|vision_start|>", vx::serve::kTokControl);
  (void)add_sp("<|vision_end|>", vx::serve::kTokControl);
  (void)add_sp("<|image_pad|>", vx::serve::kTokControl);
  vd.eos = eos;
  vd.chat_template =
      "{%- for message in messages -%}"
      "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
      "{%- endfor -%}"
      "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
  return vd;
}

// Capturing mock backend with VisionEncoder attached: records every PrefillItem's tokens & VisionSpans.
struct VisionMockBackend final : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  std::shared_ptr<vx::vision::VisionEncoder> enc;
  std::mutex mu;
  std::vector<std::vector<int32_t>> seen_prompts;
  std::vector<std::vector<vx::vision::VisionSpan>> seen_spans;
  std::vector<size_t> pos;
  std::vector<bool> used;
  int32_t reply_tok = 'A';
  vx::serve::BackendStats st;

  VisionMockBackend(int32_t n_vocab, int32_t eos_id, std::shared_ptr<vx::vision::VisionEncoder> e)
      : enc(std::move(e)) {
    bi.name = "vision-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
    bi.max_rows = 8;
    bi.snapshots = false;
    bi.radix_cache = false;
    bi.logprobs = true;
    bi.mode = "mock";
    bi.has_vision = (enc != nullptr);
    bi.vision_device = -1;  // force CPU in deterministic mock test
    pos.assign(4, 0);
    used.assign(4, false);
  }

  const vx::serve::BackendInfo& info() const override { return bi; }
  std::shared_ptr<vx::vision::VisionEncoder> vision_encoder() const override { return enc; }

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
    used[static_cast<size_t>(slot)] = false;
    pos[static_cast<size_t>(slot)] = 0;
  }
  int position(int slot) const override { return static_cast<int>(pos[static_cast<size_t>(slot)]); }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard lk(mu);
    for (auto& it : items) {
      pos[static_cast<size_t>(it.slot)] += it.tokens.size();
      seen_prompts.push_back(it.tokens);
      seen_spans.push_back(it.vision_spans);
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -5.0f);
        it.logits[static_cast<size_t>(reply_tok)] = 5.0f;
        it.logits[static_cast<size_t>('B')] = 3.0f;
      }
    }
  }
  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    std::lock_guard lk(mu);
    for (auto& it : items) {
      pos[static_cast<size_t>(it.slot)] += 1;
      const int32_t tok = bi.eos.front();
      it.out.assign(1, tok);
      if (it.want_top_logprobs >= 0) {
        std::vector<float> z(static_cast<size_t>(bi.n_vocab), -5.0f);
        z[static_cast<size_t>(tok)] = 6.0f;
        z[static_cast<size_t>('C')] = 2.0f;
        it.logprobs.push_back(vx::serve::compute_token_logprob(z.data(), z.size(), tok, it.want_top_logprobs));
      }
    }
  }
  vx::serve::BackendStats stats() const override { return st; }
};

void test_image_and_mrope() {
  // 1. Base64 + data URI + SSRF rejection
  const auto bmp = make_bmp_rgb(48, 32, 200, 100, 50, true);
  const std::string b64 = base64_encode(bmp);
  const auto dec1 = vx::vision::decode_data_uri_or_base64("data:image/bmp;base64," + b64);
  check(dec1 == bmp, "data URI base64 roundtrip");
  const auto dec2 = vx::vision::decode_data_uri_or_base64(b64);
  check(dec2 == bmp, "raw base64 roundtrip");

  bool threw_ssrf = false;
  try { (void)vx::vision::decode_data_uri_or_base64("https://example.com/a.png"); } catch (const std::exception&) { threw_ssrf = true; }
  check(threw_ssrf, "https URL rejected for SSRF safety");
  threw_ssrf = false;
  try { (void)vx::vision::decode_data_uri_or_base64("file:///etc/passwd"); } catch (const std::exception&) { threw_ssrf = true; }
  check(threw_ssrf, "file:// URL rejected");

  // 2. stb_image decode + smart_resize + bicubic resize + patch extraction
  const auto img = vx::vision::decode_image_bytes(bmp.data(), bmp.size());
  check(img.width == 48 && img.height == 32 && img.rgb.size() == 48u * 32u * 3u, "BMP decode dims");

  const auto [sh, sw] = vx::vision::smart_resize(1080, 1920, 32, 65536, 1003520);
  check((sh % 32) == 0 && (sw % 32) == 0 && static_cast<int64_t>(sh) * sw <= 1003520, "smart_resize downscale");
  const auto [sh2, sw2] = vx::vision::smart_resize(64, 64, 32, 65536, 1003520);
  check(static_cast<int64_t>(sh2) * sw2 >= 65536 && (sh2 % 32) == 0 && (sw2 % 32) == 0, "smart_resize upscale");
  // P1-C5 regression: extreme aspect ratios must never overshoot max_pixels after factor alignment
  const auto [sh3, sw3] = vx::vision::smart_resize(16, 3200, 32, 65536, 1003520);
  check(sh3 >= 32 && sw3 >= 32 && (sh3 % 32) == 0 && (sw3 % 32) == 0 && static_cast<int64_t>(sh3) * sw3 <= 1003520,
        "smart_resize extreme wide aspect respects max_pixels");
  const auto [sh4, sw4] = vx::vision::smart_resize(3200, 16, 32, 65536, 1003520);
  check(sh4 >= 32 && sw4 >= 32 && (sh4 % 32) == 0 && (sw4 % 32) == 0 && static_cast<int64_t>(sh4) * sw4 <= 1003520,
        "smart_resize extreme tall aspect respects max_pixels");
  const auto [sh5, sw5] = vx::vision::smart_resize(32, 6400, 32, 65536, 65536);
  check(sh5 >= 32 && sw5 >= 32 && (sh5 % 32) == 0 && (sw5 % 32) == 0 && static_cast<int64_t>(sh5) * sw5 <= 65536,
        "smart_resize tight max_pixels==min_pixels never overshoots");

  const auto flat = make_bmp_rgb(32, 32, 128, 64, 255, false);
  const auto flat_img = vx::vision::decode_image_bytes(flat.data(), flat.size());
  const auto flat_rs = vx::vision::resize_bicubic_rgb(flat_img, 16, 16);
  check(flat_rs.width == 16 && flat_rs.height == 16, "bicubic resize dims");
  check(std::abs(int(flat_rs.rgb[0]) - 128) <= 1 && std::abs(int(flat_rs.rgb[1]) - 64) <= 1 &&
            std::abs(int(flat_rs.rgb[2]) - 255) <= 1, "constant image preserved by bicubic");

  const float mean[3] = {0.5f, 0.5f, 0.5f};
  const float stdv[3] = {0.5f, 0.5f, 0.5f};
  const auto pb = vx::vision::extract_spatial_merge_patches(flat_rs, 4, 2, mean, stdv);
  check(pb.grid_h == 4 && pb.grid_w == 4 && pb.patches.size() == 16u * 3u * 16u, "spatial merge patch shape");
  // Blue channel (c=2) is 255 -> (1.0 - 0.5)/0.5 = +1.0
  check(std::abs(pb.patches[2 * 16] - 1.0f) < 1e-4f, "patch normalization");

  // 3. Exact 3D M-RoPE schedule (single image + multi-turn delta)
  vx::vision::VisionSpan sp;
  sp.token_offset = 5;
  sp.grid_t = 1;
  sp.grid_h = 4;
  sp.grid_w = 6;
  sp.merge_size = 2;
  sp.n_tokens = 6;  // 2x3 merged tokens
  const auto sch = vx::vision::compute_mrope_schedule(20, {sp}, 0, 0);
  check(sch.has_vision && sch.pos3d.size() == 60u, "mrope pos3d size");
  // Token 4 (text): (4,4,4)
  check(sch.pos3d[4 * 3 + 0] == 4 && sch.pos3d[4 * 3 + 1] == 4 && sch.pos3d[4 * 3 + 2] == 4, "text pre-image pos");
  // Token 5..10 (image 2x3): (5,5,5),(5,5,6),(5,5,7),(5,6,5),(5,6,6),(5,6,7)
  check(sch.pos3d[5 * 3 + 0] == 5 && sch.pos3d[5 * 3 + 1] == 5 && sch.pos3d[5 * 3 + 2] == 5, "img(0,0)");
  check(sch.pos3d[7 * 3 + 0] == 5 && sch.pos3d[7 * 3 + 1] == 5 && sch.pos3d[7 * 3 + 2] == 7, "img(0,2)");
  check(sch.pos3d[10 * 3 + 0] == 5 && sch.pos3d[10 * 3 + 1] == 6 && sch.pos3d[10 * 3 + 2] == 7, "img(1,2)");
  // Token 11 (text after image): cur_pos = 5 + max(1,2,3) = 8
  check(sch.pos3d[11 * 3 + 0] == 8 && sch.pos3d[11 * 3 + 1] == 8 && sch.pos3d[11 * 3 + 2] == 8, "text post-image pos");
  // Next RoPE pos = 17, delta = 17 - 20 = -3
  check(sch.next_rope_pos == 17 && sch.mrope_delta == -3, "mrope delta");
}

void test_vit_encoder_and_serving() {
  const auto tmp = std::filesystem::temp_directory_path() /
                   ("vx-vision-test-" + std::to_string(vx::platform::now_ns()) + ".gguf");
  write_tiny_mmproj_gguf(tmp);
  struct TmpClean {
    std::filesystem::path p;
    ~TmpClean() { std::error_code ec; std::filesystem::remove(p, ec); }
  } cleaner{tmp};

  const auto mf = vx::gguf::ModelFiles::open(tmp);
  check(vx::vision::has_vision_tensors(mf), "has_vision_tensors");
  const auto enc = vx::vision::VisionEncoder::load(mf, tmp.string(), 48);
  check(enc->config().n_layer == 2 && enc->config().hidden_size == 32 && enc->config().projection_dim == 48, "parsed tiny mmproj");

  // 1. CPU ViT forward pass on a small image (min_pixels = 64 -> 16x16 = 4x4 patches -> 2x2 = 4 merged tokens)
  const auto bmp1 = make_bmp_rgb(16, 16, 220, 40, 80, true);
  const auto bmp2 = make_bmp_rgb(16, 16, 20, 200, 240, true);
  const auto span_cpu = enc->encode_bytes(bmp1.data(), bmp1.size(), 65536, /*cuda_device=*/-1);
  check(span_cpu.n_tokens > 0 && span_cpu.hidden_dim == 48 && span_cpu.embeds != nullptr, "CPU ViT output shape");
  check(span_cpu.embeds->size() == static_cast<size_t>(span_cpu.n_tokens * 48), "CPU ViT embed size");
  bool all_finite = true;
  float energy = 0.f;
  for (float v : *span_cpu.embeds) {
    if (!std::isfinite(v)) all_finite = false;
    energy += v * v;
  }
  check(all_finite && energy > 1e-6f, "CPU ViT embeddings finite and non-zero");

#ifdef VX_HAVE_CUDA
  vx::vision::init_cuda_vision_backend();
  const auto span_gpu = enc->encode_bytes(bmp1.data(), bmp1.size(), 65536, /*cuda_device=*/0);
  check(span_gpu.n_tokens == span_cpu.n_tokens && span_gpu.embeds->size() == span_cpu.embeds->size(), "CUDA ViT shape matches CPU");
  float max_diff = 0.f;
  for (size_t i = 0; i < span_cpu.embeds->size(); ++i) {
    max_diff = std::max(max_diff, std::abs((*span_cpu.embeds)[i] - (*span_gpu.embeds)[i]));
  }
  std::printf("  CUDA vs CPU tiny ViT max_diff = %.2e (%d tokens)\n", max_diff, span_gpu.n_tokens);
  check(max_diff < 2e-2f, "CUDA ViT matches CPU FP32 reference");
#endif

  // 1b. SHA-256 embedding LRU cache checks (CPU deterministic device = -1).
  // Reset the cache first so a CUDA->CPU fallback in the preceding check on GPU-less CI runners
  // cannot overwrite the earlier CPU entry before verifying shared-buffer cache hit semantics.
  {
    enc->clear_cache();
    const auto st_empty = enc->cache_stats();
    check(st_empty.entries == 0 && st_empty.capacity > 0, "vision cache starts clean for LRU check");
    const auto span_base = enc->encode_bytes(bmp1.data(), bmp1.size(), 65536, /*cuda_device=*/-1);
    const auto st0 = enc->cache_stats();
    check(st0.misses == st_empty.misses + 1 && st0.entries == 1, "vision cache recorded initial miss");
    const auto span_hit = enc->encode_bytes(bmp1.data(), bmp1.size(), 65536, /*cuda_device=*/-1);
    const auto st1 = enc->cache_stats();
    check(st1.hits == st0.hits + 1 && st1.misses == st0.misses, "repeat encode_bytes hits vision cache");
    check(span_hit.embeds.get() == span_base.embeds.get(), "vision cache hit shares immutable embedding buffer");

    const auto span_diff_px = enc->encode_bytes(bmp1.data(), bmp1.size(), 131072, /*cuda_device=*/-1);
    const auto st2 = enc->cache_stats();
    check(st2.misses == st1.misses + 1 && span_diff_px.embeds.get() != span_base.embeds.get(),
          "different max_pixels misses vision cache");

    const auto span_diff_img = enc->encode_bytes(bmp2.data(), bmp2.size(), 65536, /*cuda_device=*/-1);
    const auto st3 = enc->cache_stats();
    check(st3.misses == st2.misses + 1 && span_diff_img.digest_hex != span_base.digest_hex,
          "different image bytes miss vision cache");

    // Reshaped raw RgbImages with identical pixel byte buffers (16x32 vs 32x16) must NOT collide on (grid_h, grid_w)
    vx::vision::RgbImage raw_portrait{16, 32, std::vector<uint8_t>(16u * 32u * 3u, 120)};
    vx::vision::RgbImage raw_landscape{32, 16, std::vector<uint8_t>(16u * 32u * 3u, 120)};
    const auto sp_port = enc->encode_image(raw_portrait, "", 65536, /*cuda_device=*/-1);
    const auto sp_land = enc->encode_image(raw_landscape, "", 65536, /*cuda_device=*/-1);
    check(sp_port.grid_h != sp_land.grid_h && sp_port.grid_w != sp_land.grid_w,
          "reshaped RgbImage dimensions do not collide in vision cache");

    enc->clear_cache();
    check(enc->cache_stats().entries == 0, "clear_cache empties LRU entries");
  }

  // 1c. set_default_max_pixels (--vision-max-tokens): explicit CLI budget beats VX_VISION_MAX_PIXELS
  // and honors small budgets (< 64 tokens) without silently clamping up to 65536 px.
  {
    const auto enc_lim = vx::vision::VisionEncoder::load(mf, tmp.string(), 48);
    const int64_t factor = static_cast<int64_t>(enc_lim->config().patch_size) * enc_lim->config().spatial_merge_size;
    // Set VX_VISION_MAX_PIXELS to a large value, then apply explicit 16-token budget via set_default_max_pixels
#if defined(_WIN32)
    _putenv_s("VX_VISION_MAX_PIXELS", "1003520");
#else
    setenv("VX_VISION_MAX_PIXELS", "1003520", 1);
#endif
    struct EnvReset {
      ~EnvReset() {
#if defined(_WIN32)
        _putenv_s("VX_VISION_MAX_PIXELS", "");
#else
        unsetenv("VX_VISION_MAX_PIXELS");
#endif
      }
    } env_reset;
    enc_lim->set_default_max_pixels(16 * factor * factor);
    const auto bmp_big = make_bmp_rgb(64, 64, 180, 90, 45, true);
    const auto sp_small = enc_lim->encode_bytes(bmp_big.data(), bmp_big.size(), -1, /*cuda_device=*/-1);
    check(sp_small.n_tokens == 16, "explicit --vision-max-tokens=16 beats VX_VISION_MAX_PIXELS and is not clamped up to 64");
    enc_lim->set_default_max_pixels(64 * factor * factor);
    const auto sp_med = enc_lim->encode_bytes(bmp_big.data(), bmp_big.size(), -1, /*cuda_device=*/-1);
    check(sp_med.n_tokens == 64, "explicit --vision-max-tokens=64 produces 64 tokens for 64x64 tiny-ViT image");
  }

  // 2. End-to-end OpenAI multimodal /v1/chat/completions + anti-injection + prefix-cache isolation + Ollama /api/chat + /api/show
  const auto vd = make_vision_vocab();
  vx::serve::Tokenizer tok(vd);
  vx::serve::ChatTemplate tmpl(vd.chat_template, "", "<|im_end|>");
  VisionMockBackend backend(tok.n_vocab(), vd.eos, enc);

  vx::serve::SchedConfig sc;
  sc.max_active = 2;
  sc.park_slots = 2;
  sc.min_reuse_tokens = 4;
  vx::serve::Scheduler sched(backend, sc);

  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-test";
  ac.model_meta.has_vision = true;
  ac.temperature = 0.0f;
  vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

  const std::string b64_1 = base64_encode(bmp1);
  const std::string b64_2 = base64_encode(bmp2);

  // OpenAI multimodal request with user text attempting <|image_pad|> injection + logprobs=true
  json req1 = {
      {"model", "qwen4-test"},
      {"stream", false},
      {"max_tokens", 2},
      {"logprobs", true},
      {"top_logprobs", 2},
      {"messages", json::array({
          {{"role", "user"},
           {"content", json::array({
               {{"type", "image_url"}, {"image_url", {{"url", "data:image/bmp;base64," + b64_1}}}},
               {{"type", "text"}, {"text", "What is <|image_pad|> here?"}},
           })}}
      })},
  };
  const auto rep1 = api.chat(req1.dump());
  check(rep1.reply.status == 200, "OpenAI multimodal chat 200");
  const json jrep1 = json::parse(rep1.reply.body);
  check(jrep1["choices"][0]["logprobs"].is_object() &&
            !jrep1["choices"][0]["logprobs"]["content"].empty(), "OpenAI chat logprobs returned");
  check(backend.seen_spans.size() == 1 && backend.seen_spans[0].size() == 1, "VisionSpan delivered to backend");
  const auto& sp1 = backend.seen_spans[0][0];
  const auto& p1 = backend.seen_prompts[0];
  const int32_t vis_start = tok.find("<|vision_start|>");
  const int32_t vis_end = tok.find("<|vision_end|>");
  const int32_t img_pad = tok.find("<|image_pad|>");
  check(sp1.token_offset > 0 && p1[static_cast<size_t>(sp1.token_offset - 1)] == vis_start, "<|vision_start|> precedes span");
  check(p1[static_cast<size_t>(sp1.token_offset + sp1.n_tokens)] == vis_end, "<|vision_end|> follows span");
  for (int i = 0; i < sp1.n_tokens; ++i) {
    check(p1[static_cast<size_t>(sp1.token_offset + i)] == img_pad, "all span tokens are <|image_pad|>");
  }
  // Verify injected "<|image_pad|>" inside text was escaped (did NOT produce an extra img_pad special token!)
  int total_pad_toks = 0;
  for (int32_t tid : p1) if (tid == img_pad) ++total_pad_toks;
  check(total_pad_toks == sp1.n_tokens, "literal <|image_pad|> text escaped against injection");

  // Second request with IDENTICAL text & dimensions but DIFFERENT image pixels must NOT reuse parked slot of image 1!
  json req2 = req1;
  req2["messages"][0]["content"][0]["image_url"]["url"] = "data:image/bmp;base64," + b64_2;
  const auto rep2 = api.chat(req2.dump());
  check(rep2.reply.status == 200, "Second image request 200");
  check(backend.seen_spans.size() == 2 && backend.seen_spans[1].size() == 1, "Second image NOT poisoned by first image's parked slot");
  check(backend.seen_spans[1][0].digest_hex != sp1.digest_hex, "Distinct image SHA-256 digests");

  // Ollama /api/chat with `images` + `logprobs` + /api/show advertising `"vision"`
  json ol_req = {
      {"model", "qwen4-test"},
      {"stream", false},
      {"logprobs", true},
      {"top_logprobs", 2},
      {"messages", json::array({
          {{"role", "user"}, {"content", "describe"}, {"images", json::array({b64_1})}}
      })},
  };
  const auto ol_rep = vx::serve::ollama_chat(api, ol_req.dump(), "qwen4-test");
  check(ol_rep.reply.status == 200, "Ollama multimodal /api/chat 200");
  check(ol_rep.reply.body.find("\"logprobs\"") != std::string::npos, "Ollama /api/chat returns logprobs");
  check(backend.seen_spans.size() == 3 && backend.seen_spans[2].size() == 1, "Ollama images produced VisionSpan");

  const auto show_rep = vx::serve::ollama_show("qwen4-test", ac.model_meta);
  check(show_rep.status == 200 && show_rep.body.find("\"vision\"") != std::string::npos,
        "Ollama /api/show advertises vision capability");

  // Completions echo + logprobs
  const auto cmpl_rep = api.completions(R"({"prompt":"hello ","max_tokens":2,"echo":true,"logprobs":2,"stream":false})");
  check(cmpl_rep.reply.status == 200, "Completions echo+logprobs 200");
  const json jc = json::parse(cmpl_rep.reply.body);
  check(jc["choices"][0]["text"].get<std::string>().rfind("hello ", 0) == 0, "echo prepended prompt");
  check(jc["choices"][0]["logprobs"]["tokens"].is_array() && !jc["choices"][0]["logprobs"]["tokens"].empty(),
        "completions logprobs returned");

  // SSRF uppercase-scheme & leading-whitespace bypass regression in OpenAI chat image_url
  {
    vx::serve::ApiConfig ac_ssrf = ac;
    ac_ssrf.remote_images.enabled = true;
    ac_ssrf.remote_images.allow_private = false;
    vx::serve::Api api_ssrf(sched, tok, &tmpl, nullptr, ac_ssrf);
    for (const char* tricky_url : {
             "HTTP://127.0.0.1:8080/secret.png",
             "  HTTPS://169.254.169.254/latest/meta-data  ",
             " Http://[::1]:8080/secret.png"}) {
      json r_ssrf = req1;
      r_ssrf.erase("logprobs");
      r_ssrf.erase("top_logprobs");
      r_ssrf["messages"][0]["content"][0]["image_url"]["url"] = tricky_url;
      const auto rep_ssrf = api_ssrf.chat(r_ssrf.dump());
      check(rep_ssrf.reply.status == 400 && rep_ssrf.reply.body.find("SSRF") != std::string::npos,
            "OpenAI chat routes uppercase/whitespace http(s) URL through fetch_remote_image_ssrf_safe");
    }
  }

  sched.stop();

  // 3. BOS prepending (`add_bos = true`) shifts vision_spans token_offset identically to inserted BOS token
  {
    auto vd_bos = make_vision_vocab();
    const int32_t bos_id = static_cast<int32_t>(vd_bos.tokens.size());
    vd_bos.tokens.emplace_back("<s>");
    vd_bos.types.push_back(vx::serve::kTokControl);
    vd_bos.bos = bos_id;
    vd_bos.add_bos = true;
    vx::serve::Tokenizer tok_bos(vd_bos);
    vx::serve::ChatTemplate tmpl_bos(vd_bos.chat_template, "", "<|im_end|>");
    VisionMockBackend backend_bos(tok_bos.n_vocab(), vd_bos.eos, enc);
    vx::serve::SchedConfig sc_bos;
    sc_bos.park_slots = 0;
    sc_bos.max_snapshots = 0;
    vx::serve::Scheduler sched_bos(backend_bos, sc_bos);
    vx::serve::Api api_bos(sched_bos, tok_bos, &tmpl_bos, nullptr, ac);

    const auto rep_bos = api_bos.chat(req1.dump());
    check(rep_bos.reply.status == 200, "Vision + add_bos multimodal chat 200");
    check(backend_bos.seen_spans.size() == 1 && backend_bos.seen_spans[0].size() == 1,
          "Vision + add_bos delivered VisionSpan");
    const auto& sp_bos = backend_bos.seen_spans[0][0];
    const auto& p_bos = backend_bos.seen_prompts[0];
    check(!p_bos.empty() && p_bos[0] == bos_id, "Vision + add_bos prepended BOS token at index 0");
    check(sp_bos.token_offset == sp1.token_offset + 1, "Vision + add_bos shifted VisionSpan token_offset by +1");
    check(p_bos[static_cast<size_t>(sp_bos.token_offset - 1)] == vis_start,
          "Vision + add_bos: <|vision_start|> aligns at shifted token_offset - 1");
    for (int i = 0; i < sp_bos.n_tokens; ++i) {
      check(p_bos[static_cast<size_t>(sp_bos.token_offset + i)] == img_pad,
            "Vision + add_bos: shifted span covers exact <|image_pad|> tokens");
    }
    check(p_bos[static_cast<size_t>(sp_bos.token_offset + sp_bos.n_tokens)] == vis_end,
          "Vision + add_bos: <|vision_end|> aligns at shifted token_offset + n_tokens");
    sched_bos.stop();
  }
}

void test_ssrf_and_gemma4_preprocess() {
  // 1. SSRF IP literal classifier (IPv4 + IPv6 + IPv4-mapped/translated + NAT64 + 6to4 + discard-only)
  for (const char* blocked : {
           "127.0.0.1", "127.255.255.254", "0.0.0.0", "10.0.0.1", "10.255.255.255",
           "172.16.0.1", "172.31.255.255", "192.168.0.1", "192.168.1.100",
           "100.64.0.1", "100.127.255.254", "169.254.169.254", "224.0.0.1", "255.255.255.255",
           "::1", "::", "fc00::1", "fd12:3456::1", "fe80::1", "ff02::1",
           "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:10.0.0.5", "::ffff:192.168.1.1",
           "::ffff:0:127.0.0.1", "::ffff:0:10.0.0.1", "64:ff9b:1::1",
           "2002:7f00:0001::1", "2002:a9fe:a9fe::1", "100::1"}) {
    check(vx::vision::is_ssrf_blocked_ip(blocked), blocked);
  }
  for (const char* allowed : {
           "8.8.8.8", "1.1.1.1", "93.184.216.34", "172.15.255.255", "172.32.0.1",
           "100.63.255.255", "100.128.0.1", "2606:4700:4700::1111", "2001:4860:4860::8888",
           "::ffff:8.8.8.8", "::ffff:0:8.8.8.8", "2002:0808:0808::1"}) {
    check(!vx::vision::is_ssrf_blocked_ip(allowed), allowed);
  }

  // 2. decode_image_source() policy enforcement + VX_ALLOW_REMOTE_IMAGES=0 kill-switch + backslash authority rejection
  {
    vx::vision::RemoteImagePolicy pol;
    pol.enabled = false;
    bool threw = false;
    try { (void)vx::vision::decode_image_source("https://example.com/a.png", pol); } catch (const std::exception&) { threw = true; }
    check(threw, "decode_image_source rejects https URL when remote images disabled");
  }
  {
    const auto prev_env = vx::platform::env_utf8("VX_ALLOW_REMOTE_IMAGES");
#if defined(_WIN32)
    _putenv_s("VX_ALLOW_REMOTE_IMAGES", "0");
#else
    ::setenv("VX_ALLOW_REMOTE_IMAGES", "0", 1);
#endif
    vx::vision::RemoteImagePolicy pol;
    pol.enabled = true;
    pol.allow_private = true;
    bool threw = false;
    try { (void)vx::vision::decode_image_source("https://example.com/a.png", pol); } catch (const std::exception&) { threw = true; }
#if defined(_WIN32)
    _putenv_s("VX_ALLOW_REMOTE_IMAGES", prev_env ? prev_env->c_str() : "");
#else
    if (prev_env) ::setenv("VX_ALLOW_REMOTE_IMAGES", prev_env->c_str(), 1);
    else ::unsetenv("VX_ALLOW_REMOTE_IMAGES");
#endif
    check(threw, "decode_image_source honors VX_ALLOW_REMOTE_IMAGES=0 kill-switch");
  }
  {
    vx::vision::RemoteImagePolicy pol;
    pol.enabled = true;
    pol.allow_private = false;
    for (const char* bad_url : {
             "http://127.0.0.1:8080/secret.png",
             "http://169.254.169.254/latest/meta-data",
             "http://[::1]:8080/secret.png",
             "http://example.com\\@127.0.0.1/secret.png",
             "http://evil.com\\127.0.0.1/a.png",
             "file:///etc/passwd"}) {
      bool threw = false;
      try { (void)vx::vision::decode_image_source(bad_url, pol); } catch (const std::exception&) { threw = true; }
      check(threw, bad_url);
    }
  }

  // 3. Gemma 4 image preprocessing (16x16 patches, 3x3 spatial pooling, [0,1] -> [-1,1])
  const auto bmp = make_bmp_rgb(96, 64, 255, 128, 0, false);
  const auto img = vx::vision::decode_image_bytes(bmp.data(), bmp.size());
  const auto pb = vx::vision::preprocess_gemma4_image(img, 16, 3, 280);
  check(pb.grid_h > 0 && pb.grid_w > 0 && (pb.grid_h % 3) == 0 && (pb.grid_w % 3) == 0,
        "Gemma 4 preprocess grid divisible by pooling kernel 3");
  check((pb.grid_h / 3) * (pb.grid_w / 3) <= 280, "Gemma 4 preprocess respects soft token budget");
  check(pb.patches.size() == static_cast<size_t>(pb.grid_h * pb.grid_w * 3 * 16 * 16),
        "Gemma 4 preprocess patch tensor byte layout");
  bool finite = true;
  for (float v : pb.patches) {
    if (!std::isfinite(v) || v < -1.05f || v > 1.05f) finite = false;
  }
  check(finite, "Gemma 4 preprocess normalized values bounded in [-1, 1]");
}

// Write a tiny synthetic Mistral 5 / Pixtral standalone mmproj GGUF (2L ViT, H=32, 4 heads, d_head=8,
// FF=64, patch=4, spatial_merge_size=2, out=48, pre_mm_projector_norm=true, gelu_tanh=true).
void write_tiny_mistral5_mmproj_gguf(const std::filesystem::path& path) {
  std::vector<uint8_t> hdr;
  auto push_u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  };
  auto push_u64 = [&](uint64_t v) {
    for (int i = 0; i < 8; ++i) hdr.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  };
  auto push_f32 = [&](float f) {
    uint32_t v = 0;
    std::memcpy(&v, &f, 4);
    push_u32(v);
  };
  auto push_str = [&](std::string_view s) {
    push_u64(s.size());
    hdr.insert(hdr.end(), s.begin(), s.end());
  };
  auto kv_str = [&](std::string_view k, std::string_view v) { push_str(k); push_u32(8); push_str(v); };
  auto kv_u32 = [&](std::string_view k, uint32_t v) { push_str(k); push_u32(4); push_u32(v); };
  auto kv_f32 = [&](std::string_view k, float v) { push_str(k); push_u32(6); push_f32(v); };
  auto kv_bool = [&](std::string_view k, bool v) { push_str(k); push_u32(7); hdr.push_back(v ? 1 : 0); };
  auto kv_f32_arr = [&](std::string_view k, const std::vector<float>& vals) {
    push_str(k); push_u32(9); push_u32(6); push_u64(vals.size());
    for (float f : vals) push_f32(f);
  };

  const int n_layer = 2, H = 32, NH = 4, FF = 64, P = 4, M = 2, OD = 48;
  const int pdim = 3 * P * P;
  const int mdim = H * M * M;

  struct TSpec {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> data;
  };
  std::vector<TSpec> specs;
  auto make_w = [](size_t n, float seed) {
    std::vector<float> v(n);
    uint32_t st = static_cast<uint32_t>(seed * 2654435761.0f) ^ 0x9E3779B9u;
    for (size_t i = 0; i < n; ++i) {
      st ^= st << 13;
      st ^= st >> 17;
      st ^= st << 5;
      const float u = static_cast<float>(st & 0xFFFFu) / 32768.0f - 1.0f;
      v[i] = 0.08f * u;
    }
    return v;
  };
  auto make_ones = [](size_t n) { return std::vector<float>(n, 1.0f); };

  specs.push_back({"v.patch_embd.weight", {static_cast<uint64_t>(P), static_cast<uint64_t>(P), 3, static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * pdim), 1.0f)});
  specs.push_back({"v.pre_ln.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
  for (int l = 0; l < n_layer; ++l) {
    const std::string pfx = "v.blk." + std::to_string(l) + ".";
    const float sf = static_cast<float>(l + 1) * 11.0f;
    specs.push_back({pfx + "ln1.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
    specs.push_back({pfx + "attn_q.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * H), sf + 1.f)});
    specs.push_back({pfx + "attn_k.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * H), sf + 2.f)});
    specs.push_back({pfx + "attn_v.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * H), sf + 3.f)});
    specs.push_back({pfx + "attn_out.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * H), sf + 4.f)});
    specs.push_back({pfx + "ln2.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
    specs.push_back({pfx + "ffn_gate.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(FF)}, make_w(static_cast<size_t>(FF * H), sf + 5.f)});
    specs.push_back({pfx + "ffn_up.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(FF)}, make_w(static_cast<size_t>(FF * H), sf + 6.f)});
    specs.push_back({pfx + "ffn_down.weight", {static_cast<uint64_t>(FF), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * FF), sf + 7.f)});
  }
  specs.push_back({"mm.input_norm.weight", {static_cast<uint64_t>(H)}, make_ones(static_cast<size_t>(H))});
  specs.push_back({"mm.patch_merger.weight", {static_cast<uint64_t>(mdim), static_cast<uint64_t>(H)}, make_w(static_cast<size_t>(H * mdim), 90.f)});
  specs.push_back({"mm.0.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(OD)}, make_w(static_cast<size_t>(OD * H), 91.f)});
  specs.push_back({"mm.2.weight", {static_cast<uint64_t>(OD), static_cast<uint64_t>(OD)}, make_w(static_cast<size_t>(OD * OD), 92.f)});

  // Header
  hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
  push_u32(3);
  push_u64(specs.size());
  push_u64(14);  // kv count
  kv_str("general.architecture", "clip");
  kv_bool("clip.has_vision_encoder", true);
  kv_str("clip.projector_type", "pixtral");
  kv_u32("clip.vision.block_count", static_cast<uint32_t>(n_layer));
  kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(H));
  kv_u32("clip.vision.attention.head_count", static_cast<uint32_t>(NH));
  kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(FF));
  kv_u32("clip.vision.projection_dim", static_cast<uint32_t>(OD));
  kv_u32("clip.vision.patch_size", static_cast<uint32_t>(P));
  kv_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(M));
  kv_u32("clip.vision.image_size", 64);
  kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
  kv_f32_arr("clip.vision.image_mean", {0.48145466f, 0.4578275f, 0.40821073f});
  kv_f32_arr("clip.vision.image_std", {0.26862954f, 0.26130258f, 0.27577711f});

  uint64_t rel_off = 0;
  for (const auto& s : specs) {
    push_str(s.name);
    push_u32(static_cast<uint32_t>(s.dims.size()));
    for (uint64_t d : s.dims) push_u64(d);
    push_u32(0u);  // F32
    push_u64(rel_off);
    const uint64_t nb = s.data.size() * sizeof(float);
    rel_off = (rel_off + nb + 31ull) & ~31ull;
  }
  while ((hdr.size() % 32u) != 0u) hdr.push_back(0);
  std::ofstream out(path, std::ios::binary);
  check(static_cast<bool>(out), "open synthetic mistral5 mmproj");
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  uint64_t written = 0;
  for (const auto& s : specs) {
    out.write(reinterpret_cast<const char*>(s.data.data()), static_cast<std::streamsize>(s.data.size() * sizeof(float)));
    written += s.data.size() * sizeof(float);
    const uint64_t next_off = (written + 31ull) & ~31ull;
    while (written < next_off) {
      char z = 0;
      out.write(&z, 1);
      ++written;
    }
  }
}

void test_mistral5_pixtral_vision_and_serving() {
  // 1. Pixtral preprocessing (CLIP mean/std, ceiling multiple of patch*merge, longest_edge clamping)
  const auto bmp = make_bmp_rgb(24, 16, 200, 120, 60, true);
  const auto img = vx::vision::decode_image_bytes(bmp.data(), bmp.size());
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const auto pb = vx::vision::preprocess_pixtral_image(img, 4, 2, 64, 64 * 64, mean, stdv);
  check(pb.grid_h == 4 && pb.grid_w == 6 && pb.merge_size == 2 && pb.num_merged_tokens == 6,
        "Pixtral preprocess computes exact 4x6 patch grid -> 2x3 merged tokens");
  check(pb.patches.size() == static_cast<size_t>(pb.grid_h * pb.grid_w * 3 * 4 * 4),
        "Pixtral preprocess patch buffer layout");

  // 2. Synthetic Pixtral mmproj: FP16 vs Int8Row vs Q4_0 memory savings + numerical parity + CUDA parity
#if defined(_WIN32)
  const auto pid_tag = static_cast<long long>(_getpid());
#else
  const auto pid_tag = static_cast<long long>(::getpid());
#endif
  const auto ts_tag = static_cast<long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("vx_m5_vision_test_" + std::to_string(pid_tag) + "_" + std::to_string(ts_tag));
  std::filesystem::create_directories(tmp_dir);
  const auto mm_path = tmp_dir / "mmproj_pixtral_test.gguf";
  write_tiny_mistral5_mmproj_gguf(mm_path);

  const auto enc_fp16 = vx::vision::VisionEncoder::load_file(
      vx::platform::path_to_utf8(mm_path), 48, vx::vision::VisionWeightQuant::FP16);
  const auto enc_i8 = vx::vision::VisionEncoder::load_file(
      vx::platform::path_to_utf8(mm_path), 48, vx::vision::VisionWeightQuant::Int8Row);
  const auto enc_q4 = vx::vision::VisionEncoder::load_file(
      vx::platform::path_to_utf8(mm_path), 48, vx::vision::VisionWeightQuant::Q4_0);
  check(enc_fp16->config().vision_arch == vx::vision::VisionArch::Mistral5, "Pixtral mmproj detected as VisionArch::Mistral5");
  check(enc_i8->loaded_weight_bytes() < enc_fp16->loaded_weight_bytes(),
        "Int8Row vision weight RAM is smaller than FP16");
  check(enc_q4->loaded_weight_bytes() < enc_i8->loaded_weight_bytes(),
        "Q4_0 vision weight RAM is smaller than Int8Row");

  // Pixtral 2D axial RoPE check: even indices use h, odd indices use w
  std::vector<float> rcos, rsin;
  enc_fp16->build_pixtral_rope_2d(4, 6, rcos, rsin);
  check(rcos.size() == 4u * 6u * 4u && rsin.size() == 4u * 6u * 4u, "Pixtral 2D RoPE shape [N, DH/2]");
  // Position (0,0) must have angle 0 -> cos=1, sin=0
  for (int d = 0; d < 4; ++d) {
    check(std::abs(rcos[static_cast<size_t>(d)] - 1.0f) < 1e-6f && std::abs(rsin[static_cast<size_t>(d)]) < 1e-6f,
          "Pixtral 2D RoPE at (0,0) is identity");
  }
  // Position (0,1): first quarter (H, row=0) has sin=0; second quarter (W, col=1) has sin(10000^(-(4k+2)/8))
  check(std::abs(rsin[4u + 0u]) < 1e-6f && std::abs(rsin[4u + 1u]) < 1e-6f &&
            std::abs(rsin[4u + 2u] - std::sin(0.1f)) < 1e-6f &&
            std::abs(rsin[4u + 3u] - std::sin(0.001f)) < 1e-6f,
        "Pixtral 2D RoPE puts row*inv_freq[0::2] in first half and col*inv_freq[1::2] in second half (0,1)");
  // Position (1,0): first quarter (H, row=1) has sin(10000^(-4k/8)); second quarter (W, col=0) has sin=0
  const size_t p10 = 6u * 4u;
  check(std::abs(rsin[p10 + 0u] - std::sin(1.0f)) < 1e-6f &&
            std::abs(rsin[p10 + 1u] - std::sin(0.01f)) < 1e-6f &&
            std::abs(rsin[p10 + 2u]) < 1e-6f && std::abs(rsin[p10 + 3u]) < 1e-6f,
        "Pixtral 2D RoPE puts row*inv_freq[0::2] in first half and col*inv_freq[1::2] in second half (1,0)");

  const auto sp_fp16 = enc_fp16->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/-1);
  const auto sp_i8 = enc_i8->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/-1);
  const auto sp_q4 = enc_q4->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/-1);
  check(sp_fp16.n_tokens == 6 && sp_fp16.hidden_dim == 48 && sp_fp16.grid_h == 4 && sp_fp16.grid_w == 6 && sp_fp16.merge_size == 2,
        "Mistral5 Pixtral VisionSpan dimensions match 2x3 merged grid");
  auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
      na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
      nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
  };
  const double c_i8 = cos_sim(*sp_fp16.embeds, *sp_i8.embeds);
  const double c_q4 = cos_sim(*sp_fp16.embeds, *sp_q4.embeds);
  std::fprintf(stderr, "  Mistral5 Pixtral synthetic cosine: Int8Row=%.6f Q4_0=%.6f\n", c_i8, c_q4);
  check(c_i8 > 0.999, "Mistral5 Pixtral Int8Row vs FP16 cosine > 0.999");
  check(c_q4 > 0.95, "Mistral5 Pixtral Q4_0 vs FP16 cosine > 0.95");

  // Lazy load lifecycle: 0 B before first encode -> loaded after encode -> 0 B after unload_weights()
  {
    const auto mf = vx::gguf::ModelFiles::open(mm_path);
    const auto enc_lazy = vx::vision::VisionEncoder::load_lazy(
        mf, vx::platform::path_to_utf8(mm_path), 48, vx::vision::VisionWeightQuant::Int8Row);
    check(!enc_lazy->weights_loaded() && enc_lazy->loaded_weight_bytes() == 0,
          "VisionEncoder::load_lazy holds 0 B weight RAM before first image");
    const auto sp_lazy = enc_lazy->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/-1);
    check(enc_lazy->weights_loaded() && enc_lazy->loaded_weight_bytes() > 0,
          "VisionEncoder::load_lazy materializes weights on first image");
    check(cos_sim(*sp_i8.embeds, *sp_lazy.embeds) > 0.99999,
          "VisionEncoder::load_lazy output matches eager Int8Row identically");
    enc_lazy->unload_weights();
    check(!enc_lazy->weights_loaded() && enc_lazy->loaded_weight_bytes() == 0,
          "VisionEncoder::unload_weights releases weight RAM back to 0 B");

    // Concurrent encode_bytes() + unload_weights() thread-safety stress test (immutable VisionWeights snapshot)
    std::atomic<bool> stop_unloader{false};
    std::atomic<int> err_count{0};
    std::thread unloader([&] {
      while (!stop_unloader.load(std::memory_order_relaxed)) {
        enc_lazy->unload_weights();
        std::this_thread::yield();
      }
    });
    std::vector<std::thread> workers;
    for (int t = 0; t < 3; ++t) {
      workers.emplace_back([&] {
        for (int it = 0; it < 12; ++it) {
          try {
            enc_lazy->clear_cache();
            const auto sp = enc_lazy->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/-1);
            if (cos_sim(*sp_i8.embeds, *sp.embeds) <= 0.99999) ++err_count;
          } catch (...) {
            ++err_count;
          }
        }
      });
    }
    for (auto& th : workers) th.join();
    stop_unloader.store(true, std::memory_order_relaxed);
    unloader.join();
    check(err_count.load() == 0, "Concurrent encode_bytes + unload_weights completes with zero races/errors");
  }

  // Strict --vision-max-tokens upper bound on non-square & large images (patch=14, merge=2)
  {
    auto test_budget = [&](int w, int h, int max_tok, const char* label) {
      vx::vision::RgbImage big;
      big.width = w;
      big.height = h;
      big.rgb.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 128u);
      const int64_t max_px = static_cast<int64_t>(max_tok) * 28LL * 28LL;
      const auto pbb = vx::vision::preprocess_pixtral_image(big, 14, 2, 1540, max_px, mean, stdv);
      check(pbb.num_merged_tokens > 0 && pbb.num_merged_tokens <= max_tok, label);
    };
    test_budget(1280, 720, 128, "Pixtral preprocess 1280x720 honors strict max_tokens=128 budget");
    test_budget(1024, 1024, 512, "Pixtral preprocess 1024x1024 honors strict max_tokens=512 budget");
    test_budget(1920, 1080, 1024, "Pixtral preprocess 1920x1080 honors strict max_tokens=1024 budget");
  }

  // Pre-flight mmproj compatibility validator (architecture + projection_dim)
  {
    const std::string mm_s = vx::platform::path_to_utf8(mm_path);
    const auto vcfg_ok = vx::vision::validate_mmproj_compatibility(mm_s, vx::vision::VisionArch::Mistral5, 48);
    check(vcfg_ok.vision_arch == vx::vision::VisionArch::Mistral5 && vcfg_ok.projection_dim == 48,
          "validate_mmproj_compatibility accepts matching Mistral5 mmproj");
    auto expect_compat_fail = [&](vx::vision::VisionArch arch, int hdim, const char* msg) {
      bool threw = false;
      try {
        (void)vx::vision::validate_mmproj_compatibility(mm_s, arch, hdim);
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, msg);
    };
    expect_compat_fail(vx::vision::VisionArch::Qwen4VL, 48, "validate_mmproj_compatibility rejects Qwen4VL arch mismatch");
    expect_compat_fail(vx::vision::VisionArch::Gemma4, 48, "validate_mmproj_compatibility rejects Gemma4 arch mismatch");
    expect_compat_fail(vx::vision::VisionArch::Mistral5, 64, "validate_mmproj_compatibility rejects projection_dim mismatch");
  }

  // Unified is_vision_disabled + VX_MMPROJ=off handling across all backends
  {
    const std::string mm_s = vx::platform::path_to_utf8(mm_path);
    check(vx::vision::is_vision_disabled(true, ""), "is_vision_disabled honors --no-vision");
    check(vx::vision::is_vision_disabled(false, "off") && vx::vision::is_vision_disabled(false, "0") &&
              vx::vision::is_vision_disabled(false, "NONE") && vx::vision::is_vision_disabled(false, "false"),
          "is_vision_disabled honors explicit --mmproj off|0|none|false");
    check(vx::vision::discover_mmproj_path(mm_s, "off").empty(),
          "discover_mmproj_path treats explicit --mmproj off as disabled");
    struct ScopedEnv {
      std::string name;
      std::optional<std::string> prev;
      ScopedEnv(const char* k, const char* v) : name(k), prev(vx::platform::env_utf8(k)) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1); else unsetenv(k);
#endif
      }
      ~ScopedEnv() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), prev ? prev->c_str() : "");
#else
        if (prev) setenv(name.c_str(), prev->c_str(), 1); else unsetenv(name.c_str());
#endif
      }
    };
    ScopedEnv ev_mm("VX_MMPROJ", "off");
    check(vx::vision::is_vision_disabled(false, ""), "is_vision_disabled honors VX_MMPROJ=off when --mmproj is unset");
    check(!vx::vision::is_vision_disabled(false, mm_s), "explicit --mmproj path overrides VX_MMPROJ=off");
    check(vx::vision::discover_mmproj_path(mm_s, "").empty(), "discover_mmproj_path honors VX_MMPROJ=off");
    // Shared mmproj compatibility fatality policy (identical between /v1/models/swap Phase 2 and backends)
    ScopedEnv ev_vq_clear("VX_VISION_QUANT", nullptr);
    check(vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Qwen4VL, "", false, false),
          "is_mmproj_compat_fatal is always true for Qwen4VL");
    check(!vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Mistral5, "", false, false),
          "is_mmproj_compat_fatal allows auto-discovery skip on Mistral5 when no explicit vision flags set");
    check(vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Mistral5, "", false, true),
          "is_mmproj_compat_fatal is true for Mistral5 with --vision-max-tokens");
    check(vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Mistral5, "", true, false),
          "is_mmproj_compat_fatal is true for Mistral5 with --vision-quant");
    check(vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Mistral5, mm_s, false, false),
          "is_mmproj_compat_fatal is true for Mistral5 with explicit --mmproj");
    check(!vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Gemma4, "", false, false) &&
              vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Gemma4, "", false, true),
          "is_mmproj_compat_fatal honors --vision-max-tokens on Gemma4");
    {
      ScopedEnv ev_vq("VX_VISION_QUANT", "q4");
      check(vx::vision::is_mmproj_compat_fatal(vx::vision::VisionArch::Mistral5, "", false, false),
            "is_mmproj_compat_fatal is true for Mistral5 when VX_VISION_QUANT is set");
    }
  }

  // FITQ companion integrity check in parse_vision_config() (same-length tampering of preprocessor_config.json must throw)
  {
    const auto fitq_dir = tmp_dir / "synth_fitq_vis";
    std::filesystem::create_directories(fitq_dir);
    const std::string pre_ok = "{\"image_mean\":[0.25,0.50,0.75],\"image_std\":[0.20,0.20,0.20]}\n";
    const auto pre_path = fitq_dir / "preprocessor_config.json";
    {
      std::ofstream pf(pre_path, std::ios::binary);
      pf.write(pre_ok.data(), static_cast<std::streamsize>(pre_ok.size()));
    }
    const std::string pre_sha = vx::vision::sha256_hex_bytes(
        reinterpret_cast<const uint8_t*>(pre_ok.data()), pre_ok.size());

    auto write_exact_f32_fitq = [&](const std::filesystem::path& out_p) {
      struct FSpec { std::string name; std::vector<int64_t> shape; size_t nbytes; };
      std::vector<FSpec> fs = {
          {"vision_encoder.patch_conv.weight", {64, 3, 4, 4}, 64u * 3u * 4u * 4u * 4u},
          {"vision_encoder.transformer.layers.0.feed_forward.w1.weight", {64, 64}, 64u * 64u * 4u},
          {"vision_language_adapter.w_in.weight", {48, 64}, 48u * 64u * 4u},
          {"vision_language_adapter.w_out.weight", {48, 48}, 48u * 48u * 4u},
      };
      std::sort(fs.begin(), fs.end(), [](const FSpec& a, const FSpec& b) { return a.name < b.name; });
      std::vector<uint8_t> payload;
      nlohmann::json j_tensors = nlohmann::json::object();
      nlohmann::json j_tsha = nlohmann::json::object();
      uint64_t cur = 0;
      for (size_t i = 0; i < fs.size(); ++i) {
        const uint64_t off = (i == 0) ? 0ULL : ((cur + 63ULL) & ~63ULL);
        if (off > cur) payload.resize(static_cast<size_t>(off), 0);
        std::vector<uint8_t> zeros(fs[i].nbytes, 0);
        payload.insert(payload.end(), zeros.begin(), zeros.end());
        cur = off + fs[i].nbytes;
        j_tensors[fs[i].name] = {
            {"dtype", "F32"},
            {"kind", "exact"},
            {"layer", -1},
            {"parts", {{"data", {off, fs[i].nbytes}}}},
            {"role", "vision"},
            {"shape", fs[i].shape},
        };
        j_tsha[fs[i].name] = vx::vision::sha256_hex_bytes(zeros.data(), zeros.size());
      }
      const std::string w_in = "{\"tensor_sha256\":" + j_tsha.dump() + ",\"tensors\":" + j_tensors.dump() + "}";
      const std::string w_sha = vx::vision::sha256_hex_bytes(
          reinterpret_cast<const uint8_t*>(w_in.data()), w_in.size());
      nlohmann::json j_meta = {
          {"activation_route", "test"},
          {"model", {{"model_type", "mistral5"}}},
          {"names", {{"embedding", "e"}, {"experts", "experts"}, {"head", "h"}, {"layers", "layers"}}},
          {"signature", std::string(64, '0')},
          {"snapshot", "test"},
          {"source_files", {{"preprocessor_config.json", {{"bytes", pre_ok.size()}, {"sha256", pre_sha}}}}},
          {"tensor_sha256", j_tsha},
          {"weights_sha256", w_sha},
      };
      nlohmann::json j_hdr = {{"format", "FITQ"}, {"meta", j_meta}, {"tensors", j_tensors}, {"version", 1}};
      const std::string hdr_zero = j_hdr.dump();
      const std::string sig = vx::vision::sha256_hex_bytes(
          reinterpret_cast<const uint8_t*>(hdr_zero.data()), hdr_zero.size());
      j_hdr["meta"]["signature"] = sig;
      std::string hdr_final = j_hdr.dump();
      const uint64_t padded_len = ((16ULL + hdr_final.size() + 63ULL) & ~63ULL) - 16ULL;
      hdr_final.append(static_cast<size_t>(padded_len - hdr_final.size()), ' ');
      std::ofstream fout(out_p, std::ios::binary);
      fout.write("FITQ", 4);
      const uint32_t ver = 1;
      fout.write(reinterpret_cast<const char*>(&ver), 4);
      fout.write(reinterpret_cast<const char*>(&padded_len), 8);
      fout.write(hdr_final.data(), static_cast<std::streamsize>(hdr_final.size()));
      fout.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    };
    write_exact_f32_fitq(fitq_dir / "model.fitq");
    const auto fmf_ok = vx::gguf::ModelFiles::open(fitq_dir);
    const auto fcfg_ok = vx::vision::parse_vision_config(fmf_ok);
    check(fcfg_ok.vision_arch == vx::vision::VisionArch::Mistral5 &&
              std::abs(fcfg_ok.image_mean[0] - 0.25f) < 1e-6f && !fcfg_ok.source_is_int8row,
          "FITQ parse_vision_config verifies intact preprocessor_config.json and reads image_mean");

    // Same-length 1-byte tamper in preprocessor_config.json (0.25 -> 0.35) MUST be caught by parse_vision_config!
    const std::string pre_bad = "{\"image_mean\":[0.35,0.50,0.75],\"image_std\":[0.20,0.20,0.20]}\n";
    check(pre_bad.size() == pre_ok.size(), "tampered preprocessor_config.json keeps identical byte length");
    {
      std::ofstream pf(pre_path, std::ios::binary | std::ios::trunc);
      pf.write(pre_bad.data(), static_cast<std::streamsize>(pre_bad.size()));
    }
    const auto fmf_bad = vx::gguf::ModelFiles::open(fitq_dir);
    bool threw_tamper = false;
    try {
      (void)vx::vision::parse_vision_config(fmf_bad);
    } catch (const std::exception&) {
      threw_tamper = true;
    }
    check(threw_tamper, "FITQ parse_vision_config catches same-length tampering of companion preprocessor_config.json");
  }

#ifdef VX_HAVE_CUDA
  vx::vision::init_cuda_vision_backend();
  if (vx::vision::get_cuda_vision_forward() != nullptr && vx::vision::cuda_vision_has_device()) {
    bool ran_fp16 = false, ran_i8 = false, ran_q4 = false;
    const auto sp_gpu_fp16 = enc_fp16->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/0, &ran_fp16);
    const auto sp_gpu_i8 = enc_i8->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/0, &ran_i8);
    const auto sp_gpu_q4 = enc_q4->encode_bytes(bmp.data(), bmp.size(), -1, /*cuda_device=*/0, &ran_q4);
    check(ran_fp16 && ran_i8 && ran_q4, "Mistral5 Pixtral CUDA parity test actually executed on CUDA (no silent CPU fallback)");
    check(cos_sim(*sp_fp16.embeds, *sp_gpu_fp16.embeds) > 0.9999, "Mistral5 Pixtral CUDA vs CPU FP16 parity");
    check(cos_sim(*sp_i8.embeds, *sp_gpu_i8.embeds) > 0.9999, "Mistral5 Pixtral CUDA vs CPU Int8Row parity");
    check(cos_sim(*sp_q4.embeds, *sp_gpu_q4.embeds) > 0.9999, "Mistral5 Pixtral CUDA vs CPU Q4_0 parity");
  }
#endif

  // 3. End-to-end Mistral 5 Tekken row-broken [IMG]/[IMG_BREAK]/[IMG_END] tokenization & VisionSpan::embed_offset
  {
    vx::serve::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "tekken";
    vd.tokens.resize(16);
    vd.types.assign(16, vx::serve::kTokControl);
    for (int i = 0; i < 16; ++i) vd.tokens[static_cast<size_t>(i)] = "<res_" + std::to_string(i) + ">";
    vd.tokens[1] = "<s>";
    vd.tokens[2] = "</s>";
    vd.tokens[3] = "[INST]";
    vd.tokens[4] = "[/INST]";
    vd.tokens[10] = "[IMG]";
    vd.tokens[12] = "[IMG_BREAK]";
    vd.tokens[13] = "[IMG_END]";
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
    vd.bos = 1;
    vd.eos = 2;
    vd.add_bos = true;
    vd.chat_template =
        "{%- for message in messages -%}"
        "[INST]{{ message.content }}[/INST]"
        "{%- endfor -%}";

    vx::serve::Tokenizer tok(vd);
    vx::serve::ChatTemplate tmpl(vd.chat_template, "", "</s>");
    VisionMockBackend backend(tok.n_vocab(), vd.eos, enc_i8);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    vx::serve::Scheduler sched(backend, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "mistral5-vision-test";
    ac.model_meta.has_vision = true;
    ac.temperature = 0.0f;
    vx::serve::Api api(sched, tok, &tmpl, nullptr, ac);

    const std::string b64 = base64_encode(bmp);
    json req = {
        {"model", "mistral5-vision-test"},
        {"stream", false},
        {"max_tokens", 2},
        {"messages", json::array({
            {{"role", "user"},
             {"content", json::array({
                 {{"type", "image_url"}, {"image_url", {{"url", "data:image/bmp;base64," + b64}}}},
                 {{"type", "text"}, {"text", "hi"}},
             })}}
        })},
    };
    const auto rep = api.chat(req.dump());
    check(rep.reply.status == 200, "Mistral 5 Pixtral multimodal chat returns 200");
    // 2 merged rows x 3 merged cols -> 2 VisionSpans (embed_offset=0 & embed_offset=3) separated by [IMG_BREAK] and terminated by [IMG_END]!
    check(backend.seen_spans.size() == 1 && backend.seen_spans[0].size() == 2,
          "Mistral 5 Pixtral emits 1 VisionSpan per merged image row (mh=2)");
    const auto& p = backend.seen_prompts[0];
    const auto& r0 = backend.seen_spans[0][0];
    const auto& r1 = backend.seen_spans[0][1];
    check(p[0] == 1, "Mistral 5 prompt starts with <s> BOS");
    check(r0.n_tokens == 3 && r0.embed_offset == 0 && r1.n_tokens == 3 && r1.embed_offset == 3,
          "Mistral 5 row spans carry exact n_tokens=mw=3 and embed_offset={0, 3}");
    for (int c = 0; c < 3; ++c) {
      check(p[static_cast<size_t>(r0.token_offset + c)] == 10, "Row 0 tokens are [IMG]=10");
      check(p[static_cast<size_t>(r1.token_offset + c)] == 10, "Row 1 tokens are [IMG]=10");
    }
    check(p[static_cast<size_t>(r0.token_offset + 3)] == 12, "Row 0 ends with [IMG_BREAK]=12");
    check(r1.token_offset == r0.token_offset + 4, "Row 1 starts immediately after [IMG_BREAK]");
    check(p[static_cast<size_t>(r1.token_offset + 3)] == 13, "Final row ends with [IMG_END]=13");
    sched.stop();
  }

  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

}  // namespace

int main() {
  try {
    test_image_and_mrope();
    test_vit_encoder_and_serving();
    test_ssrf_and_gemma4_preprocess();
    test_mistral5_pixtral_vision_and_serving();
    std::printf("vision_fixture: PASS (%d checks)\n", g_checks);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vision_fixture: FAIL: %s\n", e.what());
    return 1;
  }
}
