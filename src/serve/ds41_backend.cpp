#include "serve/ds41_backend.h"

#include "core/error.h"
#include "ds41/ds41_fitq2_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>

#define STB_IMAGE_STATIC
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4505 4701 4702)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#endif
#include "stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "core/parse_util.h"
#include "ds41/ds41_config.h"
#include "ds41/ds41_engine.h"
#include "ds41/ds41_gpu_sampler.cuh"
#include "ds41/ds41_plan.h"
#include "ds41/ds41_remote_aux.h"
#include "ds41/vxds_format.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/adaptive_relax.h"
#include "spec/lang_guard.h"
#include "spec/offload_spec_policy.h"
#include "spec/philox.h"
#include "spec/prose.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::serve {
namespace {

namespace fs = std::filesystem;
using Opt = std::map<std::string, std::string>;

std::string get_opt(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}

bool has_opt(const Opt& o, const std::string& k) {
  return o.find(k) != o.end();
}

std::string trim_ws(std::string s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  return s;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

void mix_fnv1a64(uint64_t& h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
}

void mix_bytes_fnv1a64(uint64_t& h, const void* data, size_t len) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < len; ++i) {
    mix_fnv1a64(h, p[i]);
  }
}

void mix_file_identity_fnv1a64(uint64_t& h, const fs::path& p) {
  if (p.empty()) {
    mix_fnv1a64(h, 0ULL);
    return;
  }
  const std::string name_u8 = platform::path_to_utf8(p.filename());
  mix_bytes_fnv1a64(h, name_u8.data(), name_u8.size());
  mix_fnv1a64(h, 0xFFULL);
  std::error_code ec;
  const uint64_t fsz = fs::is_regular_file(p, ec) ? static_cast<uint64_t>(fs::file_size(p, ec)) : 0ULL;
  mix_fnv1a64(h, fsz);
  if (fsz == 0ULL) return;
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return;
  constexpr size_t kSampleBytes = 65536u;
  std::vector<char> buf(kSampleBytes);
  const size_t head_n = static_cast<size_t>(std::min<uint64_t>(fsz, kSampleBytes));
  ifs.read(buf.data(), static_cast<std::streamsize>(head_n));
  const std::streamsize got_head = ifs.gcount();
  if (got_head > 0) mix_bytes_fnv1a64(h, buf.data(), static_cast<size_t>(got_head));
  if (fsz > kSampleBytes) {
    const uint64_t tail_off = fsz - static_cast<uint64_t>(std::min<uint64_t>(fsz, kSampleBytes));
    ifs.seekg(static_cast<std::streamoff>(tail_off), std::ios::beg);
    ifs.read(buf.data(), static_cast<std::streamsize>(kSampleBytes));
    const std::streamsize got_tail = ifs.gcount();
    if (got_tail > 0) mix_bytes_fnv1a64(h, buf.data(), static_cast<size_t>(got_tail));
  }
}

uint16_t ds41_host_f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

bool ds41_is_sticky_cuda_fault(cudaError_t ce) {
  switch (ce) {
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorECCUncorrectable:
    case cudaErrorDevicesUnavailable:
    case cudaErrorUnknown:
      return true;
    default:
      return false;
  }
}

// Aspect-preserving bilinear resize + center gray (127,127,127) pad matching PIL.ImageOps.pad,
// followed by [-1, 1] normalization and [n_vit_h * n_vit_w, 3, 14, 14] FP16 patch packing.
void pack_ds41_image_patches_f16(const uint8_t* rgb, int orig_w, int orig_h,
                                 const ds41::VisionGridPlan& plan,
                                 std::vector<uint16_t>& out_patches_f16) {
  const int best_w = plan.best_w;
  const int best_h = plan.best_h;
  const double scale = std::min(static_cast<double>(best_w) / static_cast<double>(orig_w),
                                static_cast<double>(best_h) / static_cast<double>(orig_h));
  const int new_w = std::clamp(static_cast<int>(std::llround(static_cast<double>(orig_w) * scale)), 1, best_w);
  const int new_h = std::clamp(static_cast<int>(std::llround(static_cast<double>(orig_h) * scale)), 1, best_h);
  const int pad_x = (best_w - new_w) / 2;
  const int pad_y = (best_h - new_h) / 2;

  std::vector<uint8_t> canvas(static_cast<size_t>(best_h) * static_cast<size_t>(best_w) * 3ULL, 127u);
  const double sx_step = static_cast<double>(orig_w) / static_cast<double>(new_w);
  const double sy_step = static_cast<double>(orig_h) / static_cast<double>(new_h);
  for (int dy = 0; dy < new_h; ++dy) {
    const double sy = (static_cast<double>(dy) + 0.5) * sy_step - 0.5;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, orig_h - 1);
    const int y1 = std::min(y0 + 1, orig_h - 1);
    const double fy = std::clamp(sy - static_cast<double>(y0), 0.0, 1.0);
    const uint8_t* row0 = rgb + static_cast<size_t>(y0) * static_cast<size_t>(orig_w) * 3ULL;
    const uint8_t* row1 = rgb + static_cast<size_t>(y1) * static_cast<size_t>(orig_w) * 3ULL;
    uint8_t* dst_row = canvas.data() + (static_cast<size_t>(pad_y + dy) * static_cast<size_t>(best_w) +
                                        static_cast<size_t>(pad_x)) * 3ULL;
    for (int dx = 0; dx < new_w; ++dx) {
      const double sx = (static_cast<double>(dx) + 0.5) * sx_step - 0.5;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, orig_w - 1);
      const int x1 = std::min(x0 + 1, orig_w - 1);
      const double fx = std::clamp(sx - static_cast<double>(x0), 0.0, 1.0);
      const double w00 = (1.0 - fx) * (1.0 - fy);
      const double w10 = fx * (1.0 - fy);
      const double w01 = (1.0 - fx) * fy;
      const double w11 = fx * fy;
      const uint8_t* p00 = row0 + static_cast<size_t>(x0) * 3ULL;
      const uint8_t* p10 = row0 + static_cast<size_t>(x1) * 3ULL;
      const uint8_t* p01 = row1 + static_cast<size_t>(x0) * 3ULL;
      const uint8_t* p11 = row1 + static_cast<size_t>(x1) * 3ULL;
      uint8_t* dst_px = dst_row + static_cast<size_t>(dx) * 3ULL;
      for (int c = 0; c < 3; ++c) {
        const double val = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
        dst_px[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::llround(val)), 0, 255));
      }
    }
  }

  constexpr int P = ds41::Config::kVisionPatchSize;  // 14
  constexpr size_t kPatchPlane = static_cast<size_t>(P) * P;  // 196
  constexpr size_t kPatchElems = 3ULL * kPatchPlane;          // 588
  const int n_vit_h = plan.n_vit_h;
  const int n_vit_w = plan.n_vit_w;
  out_patches_f16.resize(static_cast<size_t>(n_vit_h) * static_cast<size_t>(n_vit_w) * kPatchElems);
  for (int ph = 0; ph < n_vit_h; ++ph) {
    for (int pw = 0; pw < n_vit_w; ++pw) {
      uint16_t* dst = out_patches_f16.data() +
                      static_cast<size_t>(ph * n_vit_w + pw) * kPatchElems;
      for (int dy = 0; dy < P; ++dy) {
        const int y = ph * P + dy;
        const uint8_t* row = canvas.data() + static_cast<size_t>(y) * static_cast<size_t>(best_w) * 3ULL;
        for (int dx = 0; dx < P; ++dx) {
          const int x = pw * P + dx;
          const uint8_t* px = row + static_cast<size_t>(x) * 3ULL;
          for (int c = 0; c < 3; ++c) {
            const float v = (static_cast<float>(px[c]) / 255.0f - 0.5f) / 0.5f;
            dst[static_cast<size_t>(c) * kPatchPlane + static_cast<size_t>(dy) * P + static_cast<size_t>(dx)] =
                ds41_host_f32_to_f16(v);
          }
        }
      }
    }
  }
}

bool is_drafter_disabled_str(std::string_view raw) {
  const std::string lo = to_lower_ascii(std::string(cli::trim_ascii(raw)));
  return lo.empty() || lo == "none" || lo == "off" || lo == "0";
}

std::optional<bool> parse_env_bool_opt(const char* name) {
  return ds41::parse_env_bool(name);
}

int parse_env_smart_nv3_pct() {
  const char* raw = std::getenv("VXDS_SMART_VRAM_NV3");
  if (!raw || !*raw) return 0;
  const int v = std::atoi(raw);
  if (v <= 0) return 0;
  return (v > 100) ? 100 : v;
}

struct Ds41ResolvedPolicy {
  bool strict_mode = false;
  bool fast_mode = false;
  bool eff_exact_lm_head = false;
  bool eff_exact_markov_head = false;
  int smart_vram_nv3_pct = 0;
  std::string mode_name;
};

Ds41ResolvedPolicy resolve_and_apply_ds41_policy(const Opt& eff_opt,
                                                 const kern::Selection& sel,
                                                 ds41::PipelineConfig& pcfg) {
  Ds41ResolvedPolicy pol;
  pol.strict_mode = (sel.mode != kern::Mode::Default) || sel.require_batch_invariance;
  pol.fast_mode = !pol.strict_mode && sel.fast_preset;
  if (sel.mode == kern::Mode::Exact) {
    pol.mode_name = sel.lossless_preset ? "lossless" : "exact";
  } else if (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance) {
    pol.mode_name = "reproducible";
  } else if (sel.fast_preset) {
    pol.mode_name = "fast";
  } else {
    pol.mode_name = "default";
  }

  pcfg.strict_lossless = pol.strict_mode;

  const std::optional<bool> env_exact_head = parse_env_bool_opt("VX_DS41_EXACT_HEAD");
  const std::optional<bool> env_fp8_lm_head = parse_env_bool_opt("VXDS_FP8_LM_HEAD");
  const std::optional<bool> env_fp8_markov_head = parse_env_bool_opt("VXDS_FP8_MARKOV_HEAD");
  pol.smart_vram_nv3_pct = parse_env_smart_nv3_pct();

  if (pol.strict_mode) {
    if (env_exact_head.has_value() && !*env_exact_head) {
      fail("deepseek_v41: VX_DS41_EXACT_HEAD=0 conflicts with {} mode (strict lossless FP16 head required)", pol.mode_name);
    }
    if (env_fp8_lm_head.has_value() && *env_fp8_lm_head) {
      fail("deepseek_v41: VXDS_FP8_LM_HEAD=1 is lossy and cannot be used in {} mode", pol.mode_name);
    }
    if (env_fp8_markov_head.has_value() && *env_fp8_markov_head) {
      fail("deepseek_v41: VXDS_FP8_MARKOV_HEAD=1 is lossy and cannot be used in {} mode", pol.mode_name);
    }
    if (!pcfg.aux_peer.empty()) {
      if (const auto env_raux_fp32 = parse_env_bool_opt("VXDS_REMOTE_AUX_FP32"); env_raux_fp32.has_value() && !*env_raux_fp32) {
        fail("deepseek_v41: VXDS_REMOTE_AUX_FP32=0 is lossy and cannot be used in {} mode", pol.mode_name);
      }
    }
    if (pol.smart_vram_nv3_pct > 0) {
      fail("deepseek_v41: VXDS_SMART_VRAM_NV3={} is lossy and cannot be used in {} mode",
           pol.smart_vram_nv3_pct, pol.mode_name);
    }
    pol.eff_exact_lm_head = true;
    pol.eff_exact_markov_head = true;
    pcfg.exact_head = true;
  } else {
    bool use_fp8_lm = true;
    bool use_fp8_markov = true;
    if (env_exact_head.has_value()) {
      use_fp8_lm = !*env_exact_head;
      use_fp8_markov = !*env_exact_head;
    }
    if (env_fp8_lm_head.has_value()) {
      use_fp8_lm = *env_fp8_lm_head;
    }
    if (env_fp8_markov_head.has_value()) {
      use_fp8_markov = *env_fp8_markov_head;
    }
    pol.eff_exact_lm_head = !use_fp8_lm;
    pol.eff_exact_markov_head = pol.eff_exact_lm_head || !use_fp8_markov;
    pcfg.exact_head = pol.eff_exact_lm_head;
  }

  // 1) Exact lossless CED-min prefill (default ON in all modes; --ced-min 0 / VXDS_CED_MIN=0 disables)
  if (has_opt(eff_opt, "ced-min")) {
    pcfg.ced_min = (get_opt(eff_opt, "ced-min", "1") != "0");
  } else if (const auto ec = parse_env_bool_opt("VXDS_CED_MIN"); ec.has_value()) {
    pcfg.ced_min = *ec;
  } else {
    pcfg.ced_min = true;
  }

  // 2) Prefill B-9 far-context top-k pruning (lossless: 0; fast: 2 @ 4096; individually overridable)
  const char* ef_ds = std::getenv("VXDS_PF_FAR_TOPK");
  const char* ef_vx = std::getenv("VX_PF_FAR_TOPK");
  if (pol.strict_mode) {
    if (ef_ds && *ef_ds && std::atoi(ef_ds) > 0) {
      fail("deepseek_v41: VXDS_PF_FAR_TOPK={} is lossy and cannot be used in {} mode", ef_ds, pol.mode_name);
    }
    if (ef_vx && *ef_vx && std::atoi(ef_vx) > 0) {
      fail("deepseek_v41: VX_PF_FAR_TOPK={} is lossy and cannot be used in {} mode", ef_vx, pol.mode_name);
    }
  }
  if (sel.pf_far_topk >= 0) {
    pcfg.pf_far_topk = sel.pf_far_topk;
  } else if (ef_ds && *ef_ds) {
    pcfg.pf_far_topk = std::atoi(ef_ds);
  } else if (ef_vx && *ef_vx) {
    pcfg.pf_far_topk = std::atoi(ef_vx);
  } else {
    pcfg.pf_far_topk = (pol.fast_mode && !sel.has_disable("pf_far")) ? 2 : 0;
  }
  if (pcfg.pf_far_topk < 0 || pcfg.pf_far_topk >= ds41::Config::kNumExpertsPerTok) {
    fail("deepseek_v41: --pf-far-topk {} outside [0, {})", pcfg.pf_far_topk, ds41::Config::kNumExpertsPerTok);
  }
  if (pol.strict_mode && pcfg.pf_far_topk > 0) {
    fail("deepseek_v41: far-context prefill top-k pruning (pf_far_topk={}) cannot be used in {} mode",
         pcfg.pf_far_topk, pol.mode_name);
  }
  if (sel.pf_far_near >= 0) {
    pcfg.pf_far_near = sel.pf_far_near;
  } else if (const char* en = std::getenv("VXDS_PF_FAR_NEAR"); en && *en) {
    pcfg.pf_far_near = std::max(0, std::atoi(en));
  } else if (const char* en2 = std::getenv("VX_PF_FAR_KEEP"); en2 && *en2) {
    pcfg.pf_far_near = std::max(0, std::atoi(en2));
  } else {
    pcfg.pf_far_near = 4096;
  }

  // 3) Dynamic routing gate threshold route_tau (lossless: 0; individually overridable via --route-tau / VXDS_ROUTE_TAU / VX_ROUTE_TAU)
  if (const char* et = std::getenv("VXDS_ROUTE_TAU"); et && *et) {
    const double tv = cli::parse_strict_double(et, "VXDS_ROUTE_TAU");
    if (!std::isfinite(tv) || tv < 0.0 || tv >= 1.0) fail("VXDS_ROUTE_TAU={}: expected in [0, 1)", et);
    if (pol.strict_mode && tv > 0.0) {
      fail("deepseek_v41: VXDS_ROUTE_TAU={} is lossy and cannot be used in {} mode", et, pol.mode_name);
    }
    if (sel.route_tau > 0.0f || has_opt(eff_opt, "route-tau")) {
      pcfg.route_tau = sel.route_tau;
    } else {
      pcfg.route_tau = static_cast<float>(tv);
    }
  } else if (sel.route_tau > 0.0f || has_opt(eff_opt, "route-tau")) {
    pcfg.route_tau = sel.route_tau;
  } else {
    pcfg.route_tau = 0.0f;
  }
  if (pol.strict_mode && pcfg.route_tau > 0.0f) {
    fail("deepseek_v41: --route-tau {} cannot be used in {} mode", pcfg.route_tau, pol.mode_name);
  }

  // 4) Wave-8F cold tail-skip + renorm + W2 Q8 decode (lossless: all OFF; fast: all ON; individually overridable)
  const char* ets = std::getenv("VXDS_TAIL_SKIP");
  if (pol.strict_mode && ets && *ets && std::atoi(ets) > 0) {
    fail("deepseek_v41: VXDS_TAIL_SKIP={} is lossy and cannot be used in {} mode", ets, pol.mode_name);
  }
  if (has_opt(eff_opt, "tail-skip")) {
    pcfg.tail_skip = cli::parse_strict_int(get_opt(eff_opt, "tail-skip", "0"), "--tail-skip");
  } else if (ets && *ets) {
    pcfg.tail_skip = std::atoi(ets);
  } else {
    pcfg.tail_skip = pol.fast_mode ? 1 : 0;
  }
  if (pcfg.tail_skip < 0 || pcfg.tail_skip >= ds41::Config::kNumExpertsPerTok) {
    fail("deepseek_v41: --tail-skip {} outside [0, {})", pcfg.tail_skip, ds41::Config::kNumExpertsPerTok);
  }
  if (pol.strict_mode && pcfg.tail_skip > 0) {
    fail("deepseek_v41: --tail-skip {} cannot be used in {} mode", pcfg.tail_skip, pol.mode_name);
  }

  if (has_opt(eff_opt, "tail-skip-renorm")) {
    pcfg.tail_skip_renorm = (get_opt(eff_opt, "tail-skip-renorm", "1") != "0");
  } else if (const auto etr = parse_env_bool_opt("VXDS_TAIL_SKIP_RENORM"); etr.has_value()) {
    pcfg.tail_skip_renorm = *etr;
  } else {
    pcfg.tail_skip_renorm = true;
  }

  const std::optional<bool> env_w2_q8 = parse_env_bool_opt("VXDS_W2_Q8");
  if (pol.strict_mode && env_w2_q8.has_value() && *env_w2_q8) {
    fail("deepseek_v41: VXDS_W2_Q8=1 is lossy and cannot be used in {} mode", pol.mode_name);
  }
  if (has_opt(eff_opt, "w2-q8")) {
    pcfg.w2_q8 = (get_opt(eff_opt, "w2-q8", "0") != "0");
  } else if (env_w2_q8.has_value()) {
    pcfg.w2_q8 = *env_w2_q8;
  } else {
    pcfg.w2_q8 = pol.fast_mode;
  }
  if (pol.strict_mode && pcfg.w2_q8) {
    fail("deepseek_v41: --w2-q8 1 cannot be used in {} mode", pol.mode_name);
  }

  return pol;
}

std::string strip_layers_suffix(std::string tok) {
  tok = trim_ws(std::move(tok));
  const size_t c1 = tok.find(':');
  if (c1 != std::string::npos && tok.find(':', c1 + 1) == std::string::npos && tok.find('.', c1 + 1) == std::string::npos) {
    tok.erase(c1);
  }
  return tok;
}

int resolve_one_gpu_token(const std::string& raw, const std::vector<probe::GpuInfo>& inv) {
  const std::string tok = strip_layers_suffix(raw);
  if (tok.empty()) return -1;
  bool all_digits = true;
  for (char c : tok) {
    if (c < '0' || c > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    return cli::parse_strict_int(tok, "--stages/--device");
  }
  std::string tl = tok;
  for (char& c : tl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (const auto& g : inv) {
    std::string ul = g.uuid;
    for (char& c : ul) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (!ul.empty() && (ul == tl || (tl.size() >= 6 && ul.rfind(tl, 0) == 0))) return g.index;
    std::string bl = g.pci_bus_id;
    for (char& c : bl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (!bl.empty() && (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos))) return g.index;
  }
  fail("deepseek_v41: unknown GPU specifier '{}'", raw);
}

std::vector<int> select_ds41_gpus(const Opt& o) {
  int n_dev = 0;
  const cudaError_t ce = cudaGetDeviceCount(&n_dev);
  if (ce != cudaSuccess || n_dev <= 0) {
    fail("deepseek_v41: no CUDA devices available ({})", cudaGetErrorString(ce));
  }

  std::string spec = trim_ws(get_opt(o, "stages", ""));
  if (spec.empty() && has_opt(o, "device")) {
    spec = trim_ws(get_opt(o, "device", ""));
  }

  if (!spec.empty() && spec != "auto") {
    std::vector<std::string> parts;
    size_t p = 0;
    while (p < spec.size()) {
      size_t q = spec.find_first_of(",;", p);
      if (q == std::string::npos) q = spec.size();
      std::string sub = trim_ws(spec.substr(p, q - p));
      if (!sub.empty()) parts.push_back(std::move(sub));
      p = q + 1;
    }
    bool need_inv = false;
    for (const auto& pt : parts) {
      const std::string b = strip_layers_suffix(pt);
      if (b.empty() || !std::all_of(b.begin(), b.end(), [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        need_inv = true;
        break;
      }
    }
    probe::Result pr;
    if (need_inv) {
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
    }
    std::vector<int> out;
    for (const auto& pt : parts) {
      const int id = resolve_one_gpu_token(pt, pr.gpus);
      if (id < 0 || id >= n_dev) fail("deepseek_v41: GPU index {} out of range [0, {})", id, n_dev);
      if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    }
    if (out.empty()) fail("deepseek_v41: empty --stages specification '{}'", spec);
    return out;
  }

  // Automatic GPU discovery: prefer Volta+ GPUs with >= 6 GiB free VRAM so cards occupied by unrelated services are skipped.
  constexpr size_t kMinFreeAutoBytes = 6ULL << 30;
  std::vector<int> healthy;
  int best_dev = -1;
  size_t best_free = 0;
  for (int d = 0; d < n_dev; ++d) {
    cudaDeviceProp prop {};
    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.major < 7) continue;
    if (cudaSetDevice(d) != cudaSuccess) continue;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    if (free_b > best_free) {
      best_free = free_b;
      best_dev = d;
    }
    if (free_b >= kMinFreeAutoBytes) healthy.push_back(d);
  }
  if (!healthy.empty()) return healthy;
  if (best_dev >= 0) return {best_dev};
  fail("deepseek_v41: no Volta (sm_70+) CUDA device with free VRAM detected");
}

fs::path discover_default_popularity_asset() {
  return ds41::find_bundled_asset({}, "VXDS_POPULARITY", "deepseek_v41_popularity_L0_39.bin");
}

// 0-ms lossless online longest-suffix speculative extender when DSpark emits a linear chain or is disabled.
struct OnlineSuffixExtender {
  std::vector<int32_t> hist;
  int prompt_len = 0;

  void reset(const std::vector<int32_t>& prompt) {
    hist = prompt;
    prompt_len = static_cast<int>(prompt.size());
  }

  void push_accepted(int32_t tok) {
    hist.push_back(tok);
  }

  template <typename StopFn>
  void extend_linear_tree(ds41::SpecTree& tree, int max_total_nodes, StopFn&& is_stop) const {
    if (tree.is_tree || tree.M >= max_total_nodes) return;
    const int room = max_total_nodes - tree.M;
    if (room <= 0) return;

    constexpr int kMaxWin = 4096;
    const int h_tot = static_cast<int>(hist.size());
    const int chain_extra = std::max(0, tree.M - 1);  // tree.tok[0] is already at hist.back()
    const int h_keep = std::min(h_tot, std::max(0, kMaxWin - chain_extra));
    if (h_keep + chain_extra < 4) return;
    const int h_off = h_tot - h_keep;
    const int L = h_keep + chain_extra;

    thread_local std::vector<int32_t> buf;
    buf.resize(static_cast<size_t>(L));
    std::copy(hist.begin() + h_off, hist.end(), buf.begin());
    for (int j = 0; j < chain_extra; ++j) {
      buf[static_cast<size_t>(h_keep + j)] = tree.tok[1 + j];
    }

    const int end = L - 1;
    const int32_t t0 = buf[static_cast<size_t>(end)];
    const int32_t t1 = buf[static_cast<size_t>(end - 1)];
    int best_m = 2;
    int best_p = -1;
    for (int p = end - 1; p >= 2; --p) {
      if (buf[static_cast<size_t>(p)] != t0 || buf[static_cast<size_t>(p - 1)] != t1) continue;
      int m = 2;
      const int lim = std::min(32, p + 1);
      while (m < lim && buf[static_cast<size_t>(p - m)] == buf[static_cast<size_t>(end - m)]) ++m;
      if (m > best_m) {
        best_m = m;
        best_p = p;
      }
    }
    const int abs_match = h_off + best_p;
    // Require strict 4+ token match (eliminates 3-token false matches on incrementing counts like "1 2 3 ..."
    // that bloated M=6->12 with 0 extra accepted tokens and doubled step time!).
    const bool ok = (best_p >= 0) && ((best_m >= 5) || (best_m >= 4 && abs_match >= prompt_len && chain_extra >= 2));
    if (!ok) return;

    const int period = end - best_p;
    // Cap speculative window at M=8 (exact 1 Volta mma.m8n8k4 tile: NP=1 8-CTA/SM Q8P + single-tile VTQ MoE + NT=8 CPU!).
    // Crossing M=8 -> M=9..12 hits a 2x Volta tile cliff (32ms -> 67..90ms) with diminishing accept gain.
    const int eff_cap = std::min(max_total_nodes, 8);
    const int take = std::min(std::max(0, eff_cap - tree.M), (best_m >= 5) ? 4 : 2);
    if (take <= 0) return;
    int32_t linear_ids[ds41::Config::kMaxSpecWindow] = {};
    for (int i = 0; i < tree.M; ++i) linear_ids[i] = tree.tok[i];
    int cur_m = tree.M;
    for (int j = 0; j < take && cur_m < max_total_nodes; ++j) {
      const int idx = (best_p + 1 + j <= end) ? (best_p + 1 + j) : (best_p + 1 + (j % period));
      const int32_t tk = buf[static_cast<size_t>(idx)];
      if (tk < 0 || tk >= ds41::Config::kVocabSize) break;
      linear_ids[cur_m++] = tk;
      if (is_stop(tk)) break;
    }
    tree.init_linear(linear_ids, cur_m);
  }
};

class Ds41Backend final : public Backend {
 public:
  Ds41Backend(const std::string& model_path,
              const std::vector<int32_t>& eos_tokens,
              const Opt& opt,
              std::string& notes) {
    Opt eff_opt = opt;
    if (has_opt(eff_opt, "kv")) {
      const std::string kv_raw = get_opt(eff_opt, "kv");
      if (!kv_mode_is_auto(kv_raw)) {
        const std::optional<KvMode> parsed = parse_kv_mode(kv_raw);
        if (!parsed.has_value()) {
          fail("--kv '{}': expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_raw);
        }
        if (!kv_option_allowed_for_ds41(kv_raw)) {
          fail("deepseek_v41: unsupported --kv '{}' (DeepSeek-V4.1 uses native CSA2 FP16/FP4 KV; omit --kv or pass --kv auto|f16)", kv_raw);
        }
      }
    }
    if (has_opt(eff_opt, "lora") && !trim_ws(get_opt(eff_opt, "lora")).empty()) {
      fail("deepseek_v41: --lora is not yet supported for DeepSeek-V4.1");
    }
    if (has_opt(eff_opt, "slots") || has_opt(eff_opt, "max-slots") || has_opt(eff_opt, "requests")) {
      int req_slots = -1;
      auto merge_slot_opt = [&](const char* key, const char* flag_name) {
        if (!has_opt(eff_opt, key)) return;
        const int v = cli::parse_strict_int(get_opt(eff_opt, key), flag_name);
        if (req_slots >= 0 && v != req_slots) {
          fail("deepseek_v41: conflicting slot flags ({} vs {}={})", req_slots, flag_name, v);
        }
        req_slots = v;
      };
      merge_slot_opt("slots", "--slots");
      merge_slot_opt("max-slots", "--max-slots");
      merge_slot_opt("requests", "--requests");
      std::string serr;
      if (!ds41::ds41_validate_slots(req_slots, &serr)) {
        fail("{}", serr);
      }
      max_slots_ = req_slots;
    } else if (has_opt(eff_opt, "max-active")) {
      const int ma = cli::parse_strict_int(get_opt(eff_opt, "max-active"), "--max-active");
      if (ma < 0) fail("deepseek_v41: --max-active {}: expected >= 0", ma);
      max_slots_ = (ma > 0) ? std::clamp(ma, 1, ds41::kDs41MaxSlots) : 8;
    } else {
      // Match gpu_backend's 8-slot serving default (`vx chat` explicitly passes slots=1);
      // ds41_select_resident_kv_slots() automatically caps GPU-resident KV slots on tight VRAM.
      max_slots_ = 8;
    }
    if (!has_opt(eff_opt, "mode")) {
      if (const char* em = std::getenv("VX_MODE"); em && *em) {
        eff_opt["mode"] = em;
      } else if (const char* edm = std::getenv("VXDS_MODE"); edm && *edm) {
        eff_opt["mode"] = edm;
      }
    }
    sel_ = build_serve_selection(eff_opt);
    const bool strict_mode = (sel_.mode != kern::Mode::Default) || sel_.require_batch_invariance;
    strict_lossless_ = strict_mode || (get_opt(eff_opt, "no-relax", "0") != "0") || sel_.has_disable("relax");
    adaptive_relax_on_ = !strict_lossless_ && spec::env_adaptive_relax_enabled();

    const auto env_dr = platform::env_utf8("VX_DRAFTER");
    const bool drafter_disabled =
        (get_opt(eff_opt, "no-drafter", "0") != "0") ||
        (has_opt(eff_opt, "drafter") && is_drafter_disabled_str(get_opt(eff_opt, "drafter"))) ||
        (!has_opt(eff_opt, "drafter") && env_dr && is_drafter_disabled_str(*env_dr));
    std::string explicit_drafter;
    if (!drafter_disabled && has_opt(eff_opt, "drafter")) {
      const std::string dr = trim_ws(get_opt(eff_opt, "drafter"));
      const std::string dr_lo = to_lower_ascii(dr);
      if (dr_lo != "@embedded" && dr_lo != "auto") {
        explicit_drafter = dr;
      }
    }
    // Only load VisionEngine (~1.2 GB on GPU 0, ~85 hot routed experts) when explicitly requested via
    // --vision / VX_DS41_VISION=1 / VXDS_VISION=1, unless disabled via --no-vision / mmproj=off / VX_MMPROJ=off.
    bool want_vision = false;
    std::string mm_opt = get_opt(eff_opt, "mmproj", "");
    if (mm_opt.empty()) {
      if (const auto env_mm = platform::env_utf8("VX_MMPROJ"); env_mm && !env_mm->empty()) mm_opt = *env_mm;
    }
    const std::string mm_lo = to_lower_ascii(mm_opt);
    const bool vis_force_off =
        has_opt(eff_opt, "no-vision") || mm_lo == "0" || mm_lo == "off" || mm_lo == "none" || mm_lo == "false";
    if (vis_force_off) {
      want_vision = false;
    } else if (has_opt(eff_opt, "vision")) {
      want_vision = (get_opt(eff_opt, "vision", "0") != "0");
    } else if (const auto b = ds41::parse_env_bool("VX_DS41_VISION"); b.has_value()) {
      want_vision = *b;
    } else if (const auto b = ds41::parse_env_bool("VXDS_VISION"); b.has_value()) {
      want_vision = *b;
    }

    const ds41::ResolveDs41Options ropts{
        /*discover_dspark=*/!drafter_disabled && explicit_drafter.empty(),
        /*discover_engram=*/true,
        /*discover_vision=*/want_vision};
    ds41::ResolvedDs41Paths rp;
    std::string rerr;
    if (!ds41::resolve_deepseek_v41_paths(platform::utf8_path(model_path), &rp, &rerr, ropts)) {
      fail("deepseek_v41: {}", rerr.empty() ? ("failed to resolve checkpoint paths for '" + model_path + "'") : rerr);
    }
    if (rp.core_paths.empty()) {
      fail("deepseek_v41: no core model shards found for '{}'", model_path);
    }
    if (drafter_disabled) {
      rp.dspark_path.clear();
    } else if (!explicit_drafter.empty()) {
      rp.dspark_path = platform::utf8_path(explicit_drafter);
    }
    if (has_opt(eff_opt, "popularity")) {
      rp.popularity_path = platform::utf8_path(get_opt(eff_opt, "popularity"));
    } else if (rp.popularity_path.empty()) {
      rp.popularity_path = discover_default_popularity_asset();
    }

    const std::string raw_ctx = has_opt(eff_opt, "ctx")
                                    ? get_opt(eff_opt, "ctx")
                                    : (has_opt(eff_opt, "max-context") ? get_opt(eff_opt, "max-context") : std::string());
    const std::string raw_ctx_lo = to_lower_ascii(raw_ctx);
    const bool has_numeric_ctx = !raw_ctx.empty() && raw_ctx_lo != "auto";
    const bool ctx_is_auto = !has_numeric_ctx && (raw_ctx.empty() || raw_ctx_lo == "auto" || get_opt(eff_opt, "ctx-auto", "0") == "1");
    const int req_ctx = ctx_is_auto ? 8192 : cli::parse_strict_int(raw_ctx, "--ctx");
    if (req_ctx < 64 || req_ctx > ds41::Config::kMaxPosEmbed) {
      fail("deepseek_v41: --ctx {} outside [64, {}]", req_ctx, ds41::Config::kMaxPosEmbed);
    }
    const int req_chunk = has_opt(eff_opt, "chunk-max")
                              ? std::clamp(cli::parse_strict_int(get_opt(eff_opt, "chunk-max"), "--chunk-max"), 64, 4096)
                              : (has_opt(eff_opt, "chunk")
                                     ? std::clamp(cli::parse_strict_int(get_opt(eff_opt, "chunk"), "--chunk"), 64, 4096)
                                     : 512);

    ds41::PipelineConfig pcfg;
    pcfg.l_begin = 0;
    pcfg.l_end = ds41::Config::kNumLayers;
    pcfg.max_ctx = req_ctx;
    pcfg.max_chunk = std::min(req_chunk, req_ctx);
    pcfg.max_slots = max_slots_;
    pcfg.gpu_ids = select_ds41_gpus(eff_opt);
    pcfg.vxds_path = rp.core_paths.front();
    if (rp.core_paths.size() > 1) {
      pcfg.extra_vxds_paths.assign(rp.core_paths.begin() + 1, rp.core_paths.end());
    }
    pcfg.engram_meta_bin_path = rp.engram_meta_bin_path;
    pcfg.engram_path = rp.engram_path;
    if (want_vision) {
      pcfg.vision_path = rp.vision_path;
    } else {
      pcfg.vision_path.clear();
    }
    pcfg.dspark_path = rp.dspark_path;
    if (!rp.dspark_path.empty()) {
      pcfg.embed_for_dspark_path = rp.core_paths.front();
    } else {
      pcfg.embed_for_dspark_path.clear();
    }
    pcfg.popularity_path = rp.popularity_path;
    if (has_opt(eff_opt, "aux-peer")) {
      pcfg.aux_peer = trim_ws(get_opt(eff_opt, "aux-peer"));
    } else if (const char* eap = std::getenv("VXDS_AUX_PEER"); eap && *eap) {
      pcfg.aux_peer = trim_ws(eap);
    }
    if (has_opt(eff_opt, "pp-peer")) {
      pcfg.pp_peer = trim_ws(get_opt(eff_opt, "pp-peer"));
    } else if (const char* epp = std::getenv("VXDS_PP_PEER"); epp && *epp) {
      pcfg.pp_peer = trim_ws(epp);
    }
    pcfg.pin_host_ram = true;
    if (const char* ep = std::getenv("VXDS_PIN_HOST_RAM"); ep && *ep) {
      pcfg.pin_host_ram = (std::atoi(ep) != 0);
    }

    const Ds41ResolvedPolicy pol = resolve_and_apply_ds41_policy(eff_opt, sel_, pcfg);

    std::string ierr;
    if (!pipeline_.init(pcfg, &ierr)) {
      fail("deepseek_v41 pipeline init failed: {}", ierr.empty() ? "unknown initialization error" : ierr);
    }

    resident_kv_slots_ = std::clamp(pipeline_.resident_kv_slots(), 1, ds41::Config::kMaxSpecWindow);
    seen_kv_global_reset_epoch_ = pipeline_.kv_global_reset_epoch();
    for (int h = 0; h < ds41::Config::kMaxSpecWindow; ++h) hw_slot_owner_[h] = -1;
    dspark_owner_slot_ = -1;
    lru_clock_ = 0;
    max_ctx_ = pipeline_.max_ctx();
    max_chunk_ = pipeline_.max_chunk();
    if (const char* eb = std::getenv("VXDS_DSPARK_BLOCK")) {
      dspark_b_ = std::clamp(std::atoi(eb), 1, ds41::Config::kMaxDsparkBlock);
    }
    if (const char* eab = std::getenv("VXDS_DSPARK_ADAPT_B")) {
      dspark_adapt_b_ = std::clamp(std::atoi(eab), 0, ds41::Config::kMaxDsparkBlock);
    } else {
      const int dev0 = pcfg.gpu_ids.empty() ? 0 : pcfg.gpu_ids[0];
      cudaDeviceProp p0 {};
      if (cudaGetDeviceProperties(&p0, dev0) == cudaSuccess &&
          p0.major == 9 && p0.minor == 0) {
        // Hopper sm_90 (132 SMs, WGMMA/TC): no Volta M=8->M=9 HMMA.884 2x tile cliff; allow B_adapt=9 (M=10).
        dspark_adapt_b_ = 9;
      }
    }
    if (const char* emd = std::getenv("VXDS_DSPARK_MIN_DRAFT")) {
      dspark_min_draft_ = std::clamp(std::atoi(emd), 0, ds41::Config::kMaxDsparkBlock);
      dspark_legacy_prune_explicit_ = true;
    }
    if (const char* emc = std::getenv("VXDS_DSPARK_MIN_CONF")) {
      dspark_min_conf_ = std::clamp(static_cast<float>(std::atof(emc)), 0.0f, 1.0f);
      dspark_legacy_prune_explicit_ = true;
    }
    if (drafter_disabled) {
      suffix_draft_on_ = false;
    } else if (const char* es = std::getenv("VXDS_SUFFIX_DRAFT")) {
      suffix_draft_on_ = (std::atoi(es) != 0);
    }
    if (const char* egj = std::getenv("VX_GRAMMAR_JUMP"); egj && *egj) {
      grammar_jump_on_ = (std::atoi(egj) != 0);
    }
    if (has_opt(eff_opt, "dsampler")) {
      gpu_sampler_enabled_ = (get_opt(eff_opt, "dsampler", "1") != "0");
    } else if (const char* egs = std::getenv("VXDS_GPU_SAMPLER"); egs && *egs) {
      gpu_sampler_enabled_ = (std::atoi(egs) != 0);
    }
    if (const char* edg = std::getenv("VXDS_DSPARK_GREEDY_DRAFT"); edg && *edg) {
      dspark_greedy_draft_ = (std::atoi(edg) != 0);
    }
    if (const char* etp = std::getenv("VXDS_TREE_PRUNE"); etp && *etp) {
      tree_prune_on_ = (std::atoi(etp) != 0);
    }

    // Language guard (--lang-guard off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin,
    // --lang-profile ko-en|en|latin|ko, optional --ban-mask <file>) and Korean-conversation soft English penalty
    // (--ko-en-penalty off|on|<0..10>|force[:<val>], VX_KO_EN_PENALTY).
    {
      std::string lg_str = has_opt(eff_opt, "lang-guard") ? get_opt(eff_opt, "lang-guard") : "";
      if (lg_str.empty()) {
        if (const char* e = std::getenv("VX_LANG_GUARD"); e && *e) lg_str = e;
      }
      std::string lp_str = has_opt(eff_opt, "lang-profile") ? get_opt(eff_opt, "lang-profile") : "";
      if (lp_str.empty()) {
        if (const char* e = std::getenv("VX_LANG_PROFILE"); e && *e) lp_str = e;
      }
      spec::LangGuardProfile lg_profile = spec::LangGuardProfile::KoEn;
      spec::parse_lang_guard_spec(lg_str, lp_str, lg_mode_, lg_profile);

      std::string ko_en_str = has_opt(eff_opt, "ko-en-penalty") ? get_opt(eff_opt, "ko-en-penalty") : "";
      if (ko_en_str.empty()) {
        if (const char* e = std::getenv("VX_KO_EN_PENALTY"); e && *e) ko_en_str = e;
      }
      ko_en_cfg_ = spec::parse_ko_en_penalty_opt(ko_en_str, /*auto_default_on=*/false);

      auto try_load_ds41_vocab = [&](VocabData& out_vd) -> bool {
        auto try_dir = [&](const fs::path& d) -> bool {
          try {
            out_vd = load_vocab_dir(d);
            return true;
          } catch (const std::exception&) {
            return false;
          }
        };
        auto try_gguf = [&](const fs::path& g) -> bool {
          try {
            gguf::ModelFiles tmp_mf = gguf::ModelFiles::open(g);
            out_vd = load_vocab_gguf(tmp_mf);
            return true;
          } catch (const std::exception&) {
            return false;
          }
        };
        std::error_code ec;
        if (has_opt(eff_opt, "tok-dir")) {
          return try_dir(platform::utf8_path(get_opt(eff_opt, "tok-dir")));
        }
        if (!rp.tokenizer_path.empty() && fs::is_directory(rp.tokenizer_path, ec) &&
            (fs::is_regular_file(rp.tokenizer_path / "tokenizer.json", ec) ||
             fs::is_regular_file(rp.tokenizer_path / "vocab.json", ec))) {
          if (try_dir(rp.tokenizer_path)) return true;
        }
        if (!rp.tokenizer_path.empty() && fs::is_regular_file(rp.tokenizer_path, ec) &&
            rp.tokenizer_path.filename() == "tokenizer.json") {
          if (try_dir(rp.tokenizer_path.parent_path())) return true;
        }
        if (rp.format == ds41::SourceFormat::VtqGguf && !rp.core_paths.empty()) {
          if (try_gguf(rp.core_paths.front())) return true;
        }
        if (!rp.tokenizer_path.empty() && fs::is_regular_file(rp.tokenizer_path, ec)) {
          if (try_gguf(rp.tokenizer_path)) return true;
        }
        const fs::path mp = platform::utf8_path(model_path);
        const fs::path tok_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        if (fs::is_regular_file(tok_dir / "tokenizer.json", ec) || fs::is_regular_file(tok_dir / "vocab.json", ec)) {
          if (try_dir(tok_dir)) return true;
        }
        return false;
      };

      std::string bm_path = has_opt(eff_opt, "ban-mask") ? get_opt(eff_opt, "ban-mask") : "";
      if (bm_path.empty()) {
        if (const char* e = std::getenv("VX_BAN_MASK"); e && *e) bm_path = e;
      }

      auto resize_mask_vocab = [](spec::LangGuardMask& m, int32_t target_v) {
        if (m.vocab == target_v) return;
        const size_t words = static_cast<size_t>((target_v + 31) / 32);
        m.vocab = target_v;
        if (!m.ban_bits.empty()) m.ban_bits.resize(words, 0u);
        if (!m.trigger_ban_bits.empty()) m.trigger_ban_bits.resize(words, 0u);
        if (!m.control_bits.empty()) m.control_bits.resize(words, 0u);
        if (!m.role_bits.empty()) m.role_bits.resize(words, 0u);
        if (!m.hangul_bits.empty()) m.hangul_bits.resize(words, 0u);
        if (!m.en_soft_bits.empty()) m.en_soft_bits.resize(words, 0u);
      };

      auto resolve_image_token_id = [&](const VocabData& vd) {
        static constexpr std::string_view kImgPlaceholder = "<\xEF\xBD\x9C" "deepseek_image" "\xEF\xBD\x9C>";
        for (size_t idx = 0; idx < vd.tokens.size(); ++idx) {
          if (vd.tokens[idx] == kImgPlaceholder) {
            image_token_id_ = static_cast<int32_t>(idx);
            return;
          }
        }
      };

      if (lg_mode_ != spec::LangGuardMode::Off) {
        if (!bm_path.empty()) {
          lg_mask_ = spec::load_lang_guard_mask_file(platform::utf8_path(bm_path), ds41::Config::kVocabSize);
          VocabData vd;
          if (try_load_ds41_vocab(vd)) {
            resolve_image_token_id(vd);
            prose_tab_ = spec::ProseTable::from_vocab(vd.tokens, &vd.types);
            spec::LangGuardMask aux = spec::build_lang_guard_mask_from_tokens(vd.tokens, vd.types, -1, lg_profile);
            resize_mask_vocab(aux, ds41::Config::kVocabSize);
            lg_mask_.en_soft_bits = std::move(aux.en_soft_bits);
            lg_mask_.n_en_soft = aux.n_en_soft;
            lg_mask_.control_bits = std::move(aux.control_bits);
            lg_mask_.role_bits = std::move(aux.role_bits);
            lg_mask_.hangul_bits = std::move(aux.hangul_bits);
            lg_mask_.n_hangul = aux.n_hangul;
            lg_mask_.tok_utf8_pool = std::move(aux.tok_utf8_pool);
            lg_mask_.tok_utf8_off = std::move(aux.tok_utf8_off);
          }
        } else {
          VocabData vd;
          if (!try_load_ds41_vocab(vd)) {
            fail("deepseek_v41: --lang-guard requires tokenizer.json or GGUF vocab (pass --tok-dir DIR or --ban-mask FILE)");
          }
          resolve_image_token_id(vd);
          prose_tab_ = spec::ProseTable::from_vocab(vd.tokens, &vd.types);
          lg_mask_ = spec::build_lang_guard_mask_from_tokens(vd.tokens, vd.types, -1, lg_profile);
          resize_mask_vocab(lg_mask_, ds41::Config::kVocabSize);
        }
        std::fprintf(stderr, "[vx serve ds41] lang-guard=%s profile=%s active (%d/%d banned tokens, source=%s)\n",
                     spec::lang_guard_mode_name(lg_mode_), spec::lang_guard_profile_name(lg_profile),
                     lg_mask_.n_banned, lg_mask_.vocab,
                     bm_path.empty() ? "tokenizer" : bm_path.c_str());
      } else {
        VocabData vd;
        if (try_load_ds41_vocab(vd)) {
          resolve_image_token_id(vd);
          prose_tab_ = spec::ProseTable::from_vocab(vd.tokens, &vd.types);
          lg_mask_ = spec::build_lang_guard_mask_from_tokens(vd.tokens, vd.types, -1, spec::LangGuardProfile::KoEn);
          resize_mask_vocab(lg_mask_, ds41::Config::kVocabSize);
        } else {
          ko_en_cfg_ = spec::KoEnPenaltyConfig{};
        }
      }
      if (ko_en_cfg_.enabled && lg_mask_.has_en_soft()) {
        std::fprintf(stderr, "[vx serve ds41] ko-en-penalty=%s%.2f (%d/%d soft EN tokens)\n",
                     ko_en_cfg_.force ? "force:" : "", ko_en_cfg_.penalty, lg_mask_.n_en_soft, lg_mask_.vocab);
      }
      // Precompute inverted allow-bitmasks (bit=1 allowed) once for zero-overhead GPU sampler uploads.
      const size_t n_lg_words = static_cast<size_t>((ds41::Config::kVocabSize + 31) / 32);
      if (!lg_mask_.ban_bits.empty()) {
        lg_allow_hard_bits_.assign(n_lg_words, 0xffffffffu);
        const size_t lim = std::min(n_lg_words, lg_mask_.ban_bits.size());
        for (size_t w = 0; w < lim; ++w) lg_allow_hard_bits_[w] = ~lg_mask_.ban_bits[w];
      }
      if (!lg_mask_.en_soft_bits.empty()) {
        lg_allow_soft_bits_.assign(n_lg_words, 0xffffffffu);
        const size_t lim = std::min(n_lg_words, lg_mask_.en_soft_bits.size());
        for (size_t w = 0; w < lim; ++w) lg_allow_soft_bits_[w] = ~lg_mask_.en_soft_bits[w];
      }
    }

    const char* fmt_tag = ds41::VxdsShard::source_format_name(pipeline_.source_format());
    int sm_cc_tag = 70;
    {
      const int d0 = pcfg.gpu_ids.empty() ? 0 : pcfg.gpu_ids[0];
      cudaDeviceProp dp{};
      if (cudaGetDeviceProperties(&dp, d0) == cudaSuccess && dp.major > 0) {
        sm_cc_tag = dp.major * 10 + dp.minor;
      }
    }
    info_.name = std::format("gpu ds41 sm_{} ({}, {})", sm_cc_tag, fmt_tag, ds41::VxdsShard::dtype_name(pipeline_.expert_dtype()));
    info_.n_vocab = ds41::Config::kVocabSize;
    for (int32_t e : eos_tokens) {
      if (e >= 0 && e < info_.n_vocab && std::find(info_.eos.begin(), info_.eos.end(), e) == info_.eos.end()) {
        info_.eos.push_back(e);
      }
    }
    if (std::find(info_.eos.begin(), info_.eos.end(), ds41::Config::kEosTokenId) == info_.eos.end()) {
      info_.eos.push_back(ds41::Config::kEosTokenId);
    }
    info_.max_slots = max_slots_;
    info_.max_context = max_ctx_;
    info_.max_rows = ds41::Config::kMaxSpecWindow;
    info_.prefill_rows = max_chunk_;
    info_.device_sampler = gpu_sampler_enabled_;
    info_.snapshots = true;
    info_.radix_cache = true;
    info_.snapshot_bytes = 6ULL << 20;
    info_.kv_bytes_per_token = 3200ULL;
    info_.kv_mode = KvMode::F16;
    info_.drafter = pipeline_.has_dspark();
    info_.drafter_path = pipeline_.has_dspark() ? rp.dspark_path.string() : std::string{};
    info_.auto_draft_nodes = pipeline_.has_dspark() ? 7 : ((!drafter_disabled && suffix_draft_on_) ? 5 : 0);
    info_.auto_draft_conf = 0.05f;
    info_.tp_ep = (pcfg.gpu_ids.size() >= 2);
    // B-9 far-context prefill pruning (`pf_far_topk > 0`) changes earlier-token routing based on total prompt length
    // (`prompt_end_pos - pf_far_near`). Require exact full-prompt reuse only so neither partial prefixes nor parked
    // post-decode slots leak KV computed under a different prompt length.
    info_.exact_prompt_reuse_only = (pcfg.pf_far_topk > 0);
    info_.logprobs = false;
    info_.has_vision = (pipeline_.vision() != nullptr && pipeline_.vision()->is_loaded());
    if (info_.has_vision) {
      info_.image_token_id = image_token_id_;
      info_.image_placeholder = "<\xEF\xBD\x9C" "deepseek_image" "\xEF\xBD\x9C>";
    }
    const bool actual_exact_lm_head = pipeline_.actual_exact_head();
    const bool actual_exact_markov_head = actual_exact_lm_head || pol.eff_exact_markov_head;
    info_.mode = pol.mode_name;
    if (!actual_exact_lm_head) info_.lossy.push_back("fp8-lm-head");
    if (pipeline_.has_dspark() && !actual_exact_markov_head) info_.lossy.push_back("fp8-markov-head");
    if (!pcfg.strict_lossless && !pcfg.aux_peer.empty() && !ds41::remote_aux_force_fp32_env()) {
      info_.lossy.push_back("remote-aux-fp16");
    }
    if (pol.smart_vram_nv3_pct > 0) info_.lossy.push_back(std::format("smart-vram-nv3={}%", pol.smart_vram_nv3_pct));
    if (pcfg.pf_far_topk > 0) info_.lossy.push_back(std::format("pf-far-topk={}@{}", pcfg.pf_far_topk, pcfg.pf_far_near));
    if (pcfg.route_tau > 0.0f) info_.lossy.push_back(std::format("route-tau={:.2f}", pcfg.route_tau));
    if (pcfg.tail_skip > 0) info_.lossy.push_back(std::format("tail-skip={}{}", pcfg.tail_skip, pcfg.tail_skip_renorm ? "+renorm" : ""));
    if (pcfg.w2_q8) info_.lossy.push_back("w2-q8");
    {
      float eff_rr = 0.0f, eff_rp = 0.0f;
      resolve_serve_relax_defaults(eff_opt, sel_, eff_rr, eff_rp);
      if (eff_rr > 0.0f || eff_rp > 0.0f) info_.lossy.push_back("relax");
    }

    const std::string topo = pipeline_.topology_summary();
    const std::string pol_line = std::format(
        "ds41 policy: mode={} strict_lossless={} exact_head={} exact_markov={} smart_nv3={} ced_min={} pf_far={}@{} route_tau={:.2f} tail_skip={}(renorm={}) w2_q8={} adaptive_relax={} gpu_sampler={} grammar_jump={}",
        info_.mode, pcfg.strict_lossless ? 1 : 0, actual_exact_lm_head ? 1 : 0,
        pipeline_.has_dspark() ? (actual_exact_markov_head ? 1 : 0) : -1, pol.smart_vram_nv3_pct,
        pcfg.ced_min ? 1 : 0, pcfg.pf_far_topk, pcfg.pf_far_near,
        pcfg.route_tau, pcfg.tail_skip, pcfg.tail_skip_renorm ? 1 : 0, pcfg.w2_q8 ? 1 : 0,
        adaptive_relax_on_ ? 1 : 0, gpu_sampler_enabled_ ? 1 : 0, grammar_jump_on_ ? 1 : 0);
    info_.expert_residency = pipeline_.vram_residency_ratio();
    info_.offloading = true;

    route_tau_ = pcfg.route_tau;
    pf_far_topk_ = pcfg.pf_far_topk;
    pf_far_near_ = pcfg.pf_far_near;
    tail_skip_ = pcfg.tail_skip;
    tail_skip_renorm_ = pcfg.tail_skip_renorm;
    w2_q8_ = pcfg.w2_q8;
    ced_min_ = pcfg.ced_min;
    smart_vram_nv3_pct_ = pol.smart_vram_nv3_pct;
    {
      uint64_t mh = 14695981039346656037ULL;
      for (const auto& cp : rp.core_paths) mix_file_identity_fnv1a64(mh, cp);
      model_identity_hash_ = mh;
      uint64_t eh = 14695981039346656037ULL;
      if (pipeline_.has_engram()) {
        mix_file_identity_fnv1a64(eh, rp.engram_path);
        mix_file_identity_fnv1a64(eh, rp.engram_meta_bin_path);
      }
      engram_identity_hash_ = eh;
      uint64_t dh = 14695981039346656037ULL;
      if (pipeline_.has_dspark()) {
        mix_file_identity_fnv1a64(dh, rp.dspark_path);
      }
      dspark_identity_hash_ = dh;
    }

    // Pack #DS5: Closed-loop offload-aware speculative tree/chain pruner (default ON unless
    // VXDS_OFFLOAD_SPEC=0 or legacy VXDS_DSPARK_MIN_DRAFT/VXDS_DSPARK_MIN_CONF was explicitly pinned).
    {
      bool os_en = !dspark_legacy_prune_explicit_;
      if (const auto eos = parse_env_bool_opt("VXDS_OFFLOAD_SPEC"); eos.has_value()) {
        os_en = *eos;
      }
      offload_spec_cfg_.num_experts = ds41::Config::kNumRoutedExperts;
      offload_spec_cfg_.experts_per_tok = ds41::Config::kNumExpertsPerTok;
      offload_spec_cfg_.vram_residency = info_.expert_residency;
      offload_spec_cfg_.fixed_cost_frac = 0.22;
      offload_spec_cfg_.cold_slope_scale = 0.56;
      offload_spec_cfg_.draft_base_rel = 0.14;
      offload_spec_cfg_.draft_step_rel = 0.015;
      offload_spec_cfg_.probe_interval = 6;
      offload_spec_cfg_.enabled = os_en;
    }

    slots_.resize(static_cast<size_t>(max_slots_));
    for (auto& sl : slots_) {
      sl.cur_dspark_b = dspark_b_;
      sl.prose_state = spec::ProseState(prose_tab_);
      sl.offload_spec.configure(offload_spec_cfg_);
    }

    const bool os_active = !slots_.empty() && slots_[0].offload_spec.is_offload_active();
    notes = topo + (topo.empty() || topo.back() == '\n' ? "" : "\n") + pol_line +
            std::format(" offload_spec={} resident_kv_slots={}", os_active ? 1 : 0, resident_kv_slots_);
  }

  const BackendInfo& info() const override { return info_; }

  bool prepare_multimodal_prompt(std::vector<int32_t>& prompt,
                                 const std::vector<VisionAttachment>& images,
                                 std::vector<VisionEmbedSpan>& out_spans,
                                 std::string& err,
                                 int* out_http_status = nullptr) const override {
    auto fail_mm = [&](int status, std::string msg) -> bool {
      if (out_http_status) *out_http_status = status;
      err = std::move(msg);
      return false;
    };
    out_spans.clear();
    if (images.empty()) return true;
    ds41::VisionEngine* vis = pipeline_.vision();
    if (!info_.has_vision || !vis || !vis->is_loaded()) {
      return fail_mm(400, "DeepSeek-V4.1 vision encoder is not loaded (start server with --vision)");
    }
    const int32_t img_tid = info_.image_token_id;
    size_t placeholder_count = 0;
    for (int32_t tk : prompt) {
      if (tk == img_tid) ++placeholder_count;
    }
    if (placeholder_count != images.size()) {
      return fail_mm(400, std::format("multimodal image placeholder mismatch: prompt has {} placeholder(s), attached {} image(s)",
                                      placeholder_count, images.size()));
    }

    constexpr size_t kDim = static_cast<size_t>(ds41::Config::kDim);
    const auto& emb_start = vis->image_start_emb();
    const auto& emb_end = vis->image_end_emb();
    const auto& emb_nl = vis->image_newline_emb();
    if (emb_start.size() != kDim || emb_end.size() != kDim || emb_nl.size() != kDim) {
      return fail_mm(500, std::format(
          "VisionEngine: missing or invalid image delimiter embeddings (start={}, end={}, newline={}, expected={})",
          emb_start.size(), emb_end.size(), emb_nl.size(), kDim));
    }

    struct EncodedImage {
      size_t span_len = 0;
      std::vector<uint16_t> embeds_f16;
    };
    std::vector<EncodedImage> encoded;
    encoded.reserve(images.size());

    auto copy_delim = [](uint16_t* dst, const std::vector<uint16_t>& src) {
      std::memcpy(dst, src.data(), kDim * sizeof(uint16_t));
    };

    try {
      for (size_t idx = 0; idx < images.size(); ++idx) {
        const auto& img = images[idx];
        if (img.bytes.empty() || img.bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
          return fail_mm(400, std::format("image[{}]: empty or oversized payload ({} bytes)", idx, img.bytes.size()));
        }
        int w = 0, h = 0, comp = 0;
        if (!stbi_info_from_memory(img.bytes.data(), static_cast<int>(img.bytes.size()), &w, &h, &comp)) {
          return fail_mm(400, std::format("image[{}]: unsupported or corrupted image header ({})",
                                          idx, stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
        }
        if (w <= 0 || h <= 0 || w > 16384 || h > 16384 ||
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > 67108864ULL) {
          return fail_mm(400, std::format("image[{}]: dimensions {}x{} exceed safety limits (max 16384x16384, 64MP)", idx, w, h));
        }

        int dec_w = 0, dec_h = 0, dec_c = 0;
        using StbiPtr = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;
        StbiPtr rgb(stbi_load_from_memory(img.bytes.data(), static_cast<int>(img.bytes.size()),
                                          &dec_w, &dec_h, &dec_c, 3),
                    &stbi_image_free);
        if (!rgb || dec_w <= 0 || dec_h <= 0) {
          return fail_mm(400, std::format("image[{}]: failed to decode RGB pixels ({})",
                                          idx, stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
        }

        const ds41::VisionGridPlan plan = ds41::plan_image_grid(
            dec_w, dec_h, ds41::Config::kVisionPatchSize, ds41::Config::kVisionDownsample,
            ds41::Config::kVisionMaxTokens, ds41::Config::kVisionMinPixels);
        std::vector<uint16_t> patches_f16;
        pack_ds41_image_patches_f16(rgb.get(), dec_w, dec_h, plan, patches_f16);
        rgb.reset();

        std::vector<uint16_t> aligner_embeds_f16;
        std::string vis_err;
        bool vis_oom = false;
        {
          std::lock_guard<std::mutex> vlk(vision_mu_);
          if (!vis->encode_image(patches_f16.data(), plan.n_vit_h, plan.n_vit_w,
                                 &aligner_embeds_f16, &vis_err, &vis_oom)) {
            const bool is_client_grid = (vis_err.find("invalid patch grid") != std::string::npos);
            const int st = (vis_oom || !is_client_grid) ? 503 : 400;
            return fail_mm(st, std::format("image[{}]: vision encode failed: {}", idx, vis_err.empty() ? "unknown error" : vis_err));
          }
        }
        const size_t expected_aligner =
            static_cast<size_t>(plan.n_llm_h) * static_cast<size_t>(plan.n_llm_w) * kDim;
        if (aligner_embeds_f16.size() != expected_aligner) {
          return fail_mm(500, std::format("image[{}]: vision aligner output size mismatch ({} != {})",
                                          idx, aligner_embeds_f16.size(), expected_aligner));
        }

        const size_t span_len = static_cast<size_t>(plan.num_image_tokens);
        EncodedImage enc;
        enc.span_len = span_len;
        enc.embeds_f16.resize(span_len * kDim, 0u);
        size_t row_out = 0;
        copy_delim(enc.embeds_f16.data() + row_out * kDim, emb_start);
        ++row_out;
        for (int r = 0; r < plan.n_llm_h; ++r) {
          const size_t row_elems = static_cast<size_t>(plan.n_llm_w) * kDim;
          std::memcpy(enc.embeds_f16.data() + row_out * kDim,
                      aligner_embeds_f16.data() + static_cast<size_t>(r) * row_elems,
                      row_elems * sizeof(uint16_t));
          row_out += static_cast<size_t>(plan.n_llm_w);
          copy_delim(enc.embeds_f16.data() + row_out * kDim, emb_nl);
          ++row_out;
        }
        copy_delim(enc.embeds_f16.data() + row_out * kDim, emb_end);
        encoded.push_back(std::move(enc));
      }

      size_t expanded_len = prompt.size();
      for (const auto& enc : encoded) expanded_len += (enc.span_len - 1);
      if (expanded_len > static_cast<size_t>(max_ctx_)) {
        return fail_mm(400, std::format("multimodal prompt ({} tokens after image expansion) exceeds --ctx ({})",
                                        expanded_len, max_ctx_));
      }

      std::vector<int32_t> expanded;
      expanded.reserve(expanded_len);
      out_spans.reserve(encoded.size());
      size_t img_i = 0;
      for (int32_t tk : prompt) {
        if (tk == img_tid && img_i < encoded.size()) {
          VisionEmbedSpan sp;
          sp.start = expanded.size();
          sp.len = encoded[img_i].span_len;
          sp.embeds_f16 = std::move(encoded[img_i].embeds_f16);
          expanded.insert(expanded.end(), sp.len, img_tid);
          out_spans.push_back(std::move(sp));
          ++img_i;
        } else {
          expanded.push_back(tk);
        }
      }
      prompt = std::move(expanded);
      return true;
    } catch (const std::bad_alloc&) {
      out_spans.clear();
      return fail_mm(503, "multimodal image encoding ran out of host memory");
    }
  }

  int open() override {
    std::lock_guard lk(mu_);
    int free_slot = -1;
    for (int i = 0; i < max_slots_; ++i) {
      if (!slots_[static_cast<size_t>(i)].open) {
        free_slot = i;
        break;
      }
    }
    if (free_slot < 0) return -1;
    auto& sl = slots_[static_cast<size_t>(free_slot)];
    unbind_hw_slot_locked(free_slot, /*reset_hw=*/true);
    sl.open = true;
    sl.pos = 0;
    sl.hw_slot = -1;
    sl.dspark_kv_stale = false;
    sl.last_used_seq = 0;
    sl.cur_dspark_b = dspark_b_;
    sl.acc_ema = 4.5;
    sl.acc_steps = 0;
    sl.has_pending_tree = false;
    sl.need_initial_draft = false;
    sl.lg_code = spec::encode_lang_guard_slot(lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty(), 0.0f);
    sl.adaptive_relax.reset();
    sl.offload_spec.reset_request();
    sl.prose_state = spec::ProseState(prose_tab_);
    sl.first_decode_tok = true;
    sl.suffix.reset({});
    sl.saved_kv = ds41::Ds41KvSnapshot{};
    sl.has_saved_kv = false;
    sl.kv_invalidated = false;
    return free_slot;
  }

  void close(int slot) override {
    std::lock_guard lk(mu_);
    if (!valid_open_slot(slot)) return;
    auto& sl = slots_[static_cast<size_t>(slot)];
    unbind_hw_slot_locked(slot, /*reset_hw=*/true);
    sl.open = false;
    sl.pos = 0;
    sl.hw_slot = -1;
    sl.dspark_kv_stale = false;
    sl.last_used_seq = 0;
    sl.has_pending_tree = false;
    sl.need_initial_draft = false;
    sl.lg_code = 0;
    sl.adaptive_relax.reset();
    sl.offload_spec.reset_request();
    sl.prose_state = spec::ProseState(prose_tab_);
    sl.first_decode_tok = true;
    sl.suffix.reset({});
    sl.saved_kv = ds41::Ds41KvSnapshot{};
    sl.has_saved_kv = false;
    sl.kv_invalidated = false;
  }

  bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                    bool has_grammar, std::vector<float>& logits,
                                    bool has_tools = false,
                                    float ko_en_penalty_override = -1.f,
                                    bool ko_en_penalty_force = false) override {
    std::lock_guard lk(mu_);
    if (!valid_open_slot(slot)) return false;
    auto& sl = slots_[static_cast<size_t>(slot)];
    bool hard_on = false;
    if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
      hard_on = true;
    } else if (lg_mode_ == spec::LangGuardMode::Auto && !lg_mask_.empty() && !has_grammar) {
      hard_on = spec::should_enable_lang_guard(lg_mode_, lg_mask_, prompt);
    }
    float soft_pen = 0.0f;
    if (!has_grammar && !has_tools && lg_mask_.has_en_soft()) {
      const bool req_disabled = (ko_en_penalty_override == 0.0f);
      const float eff_pen = (ko_en_penalty_override > 0.0f) ? ko_en_penalty_override
                                                            : (ko_en_cfg_.enabled ? ko_en_cfg_.penalty : 0.0f);
      if (!req_disabled && eff_pen > 0.0f) {
        if (ko_en_cfg_.force || ko_en_penalty_force ||
            spec::should_enable_ko_en_soft_penalty(lg_mask_, prompt, has_grammar, has_tools)) {
          soft_pen = eff_pen;
        }
      }
    }
    sl.lg_code = spec::encode_lang_guard_slot(hard_on, soft_pen);
    // Scheduler::sample_first() invokes apply_first_token_lang_guard() once before the first decode step
    // of EVERY request (including parked-slot hits where sl.pos > 0); reset per-request adaptive state here.
    sl.cur_dspark_b = dspark_b_;
    sl.adaptive_relax.reset();
    sl.offload_spec.reset_request();
    sl.prose_state = spec::ProseState(prose_tab_);
    sl.first_decode_tok = true;
    if (sl.lg_code != 0 && !logits.empty()) {
      spec::apply_lang_guard_logits(logits, lg_mask_, sl.lg_code);
    }
    return lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty();
  }

  int position(int slot) const override {
    std::lock_guard lk(mu_);
    return valid_open_slot(slot) ? slots_[static_cast<size_t>(slot)].pos : 0;
  }

  SnapshotId snapshot(int slot) override {
    const auto t0 = std::chrono::steady_clock::now();
    SnapshotId id = -1;
    {
      std::lock_guard lk(mu_);
      if (!valid_open_slot(slot)) return -1;
      StoredSnap ss;
      if (!capture_slot_snapshot_locked(slot, &ss, /*require_complete_for_reuse=*/true)) return -1;
      id = next_snap_id_++;
      snapshots_.emplace(id, std::move(ss));
    }
    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard slk(stat_mu_);
    st_.snapshots += 1;
    st_.snapshot_ms += dt_ms;
    return id;
  }

  bool restore(SnapshotId id, int slot) override {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    {
      std::lock_guard lk(mu_);
      auto it = snapshots_.find(id);
      if (it == snapshots_.end() || !valid_open_slot(slot)) return false;
      ok = restore_slot_snapshot_locked(slot, it->second);
    }
    if (ok) {
      const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard slk(stat_mu_);
      st_.restores += 1;
      st_.restore_ms += dt_ms;
    }
    return ok;
  }

  void drop(SnapshotId id) override {
    std::lock_guard lk(mu_);
    snapshots_.erase(id);
  }

  int snapshot_position(SnapshotId id) const override {
    std::lock_guard lk(mu_);
    const auto it = snapshots_.find(id);
    return (it == snapshots_.end()) ? -1 : it->second.pos;
  }

  PrefixId save_prefix(int slot) override {
    const auto t0 = std::chrono::steady_clock::now();
    PrefixId id = -1;
    {
      std::lock_guard lk(mu_);
      if (!valid_open_slot(slot)) return -1;
      StoredSnap ss;
      if (!capture_slot_snapshot_locked(slot, &ss, /*require_complete_for_reuse=*/true)) return -1;
      id = next_prefix_id_++;
      prefixes_.emplace(id, std::move(ss));
    }
    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard slk(stat_mu_);
    st_.snapshots += 1;
    st_.snapshot_ms += dt_ms;
    return id;
  }

  bool restore_prefix(PrefixId id, int slot) override {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    {
      std::lock_guard lk(mu_);
      auto it = prefixes_.find(id);
      if (it == prefixes_.end() || !valid_open_slot(slot)) return false;
      ok = restore_slot_snapshot_locked(slot, it->second);
    }
    if (ok) {
      const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard slk(stat_mu_);
      st_.restores += 1;
      st_.restore_ms += dt_ms;
    }
    return ok;
  }

  void drop_prefix(PrefixId id) override {
    std::lock_guard lk(mu_);
    prefixes_.erase(id);
  }

  int prefix_position(PrefixId id) const override {
    std::lock_guard lk(mu_);
    const auto it = prefixes_.find(id);
    return (it == prefixes_.end()) ? -1 : it->second.pos;
  }

  uint64_t prefix_host_bytes(PrefixId id = -1) const override {
    std::lock_guard lk(mu_);
    if (id >= 0) {
      const auto it = prefixes_.find(id);
      return (it == prefixes_.end()) ? 0ULL : it->second.bytes;
    }
    uint64_t tot = 0;
    for (const auto& kv : prefixes_) tot += kv.second.bytes;
    return tot;
  }

  uint64_t prefix_compat_hash() const override {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { mix_fnv1a64(h, v); };
    for (unsigned char c : info_.name) mix(c);
    mix(0xFFULL);
    for (unsigned char c : info_.mode) mix(c);
    mix(0xFFULL);
    mix(model_identity_hash_);
    mix(static_cast<uint64_t>(max_ctx_));
    mix(static_cast<uint64_t>(strict_lossless_ ? 1 : 0));
    mix(static_cast<uint64_t>(pipeline_.actual_exact_head() ? 1 : 0));
    mix(static_cast<uint64_t>(pipeline_.expert_dtype()));
    mix(static_cast<uint64_t>(pipeline_.source_format()));
    mix(static_cast<uint64_t>(info_.exact_prompt_reuse_only ? 1 : 0));
    const float norm_tau = (route_tau_ == 0.0f) ? 0.0f : route_tau_;
    mix(static_cast<uint64_t>(std::bit_cast<uint32_t>(norm_tau)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pf_far_topk_)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pf_far_near_)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(tail_skip_)));
    mix(static_cast<uint64_t>(tail_skip_renorm_ ? 1 : 0));
    mix(static_cast<uint64_t>(w2_q8_ ? 1 : 0));
    mix(static_cast<uint64_t>(ced_min_ ? 1 : 0));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(smart_vram_nv3_pct_)));
    mix(static_cast<uint64_t>(pipeline_.has_engram() ? 1 : 0));
    mix(engram_identity_hash_);
    mix(static_cast<uint64_t>(pipeline_.has_dspark() ? 1 : 0));
    mix(dspark_identity_hash_);
    return h ? h : 1ULL;
  }

  void prefill(std::vector<PrefillItem>& items) override {
    if (items.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_toks = 0;
    {
      std::lock_guard lk(mu_);
      for (auto& it : items) {
        if (!valid_open_slot(it.slot)) {
          fail_request(it.slot, "deepseek_v41: invalid slot {} in prefill", it.slot);
        }
        auto& sl = slots_[static_cast<size_t>(it.slot)];
        if (sl.kv_invalidated) {
          throw RequestError(it.slot, "deepseek_v41: slot KV state was invalidated by a prior error; close/reopen or restore a valid snapshot", 500);
        }
        const int n = static_cast<int>(it.tokens.size());
        if (n <= 0) continue;
        if (sl.pos + n > max_ctx_) {
          fail_request(it.slot, "deepseek_v41: prompt exceeds --ctx ({} + {} > {})", sl.pos, n, max_ctx_);
        }
        for (int i = 0; i < n; ++i) {
          if (it.tokens[static_cast<size_t>(i)] < 0 || it.tokens[static_cast<size_t>(i)] >= ds41::Config::kVocabSize) {
            fail_request(it.slot, "deepseek_v41: token id {} out of range [0, {})",
                         it.tokens[static_cast<size_t>(i)], ds41::Config::kVocabSize);
          }
        }
        const int hw = ensure_slot_resident_locked(it.slot);
        const bool was_pos_zero = (sl.pos == 0);
        if (was_pos_zero) {
          (void)pipeline_.reset_kv_slot(hw);
          sl.has_saved_kv = false;
          sl.saved_kv = ds41::Ds41KvSnapshot{};
          sl.suffix.reset(it.tokens);
          sl.adaptive_relax.reset();
          sl.prose_state = spec::ProseState(prose_tab_);
          sl.first_decode_tok = true;
          if (hw == 0) {
            dspark_owner_slot_ = it.slot;
            sl.dspark_kv_stale = false;
          } else {
            sl.dspark_kv_stale = true;
          }
        } else {
          for (int32_t tk : it.tokens) sl.suffix.push_accepted(tk);
        }

        ds41::SamplingParams samp {};
        samp.temperature = 0.0f;
        samp.top_p = 1.0f;
        samp.relax_r = 0.0f;
        samp.dspark_block = dspark_b_;

        const int chunk_end_pos = sl.pos + n;
        int prompt_end_pos = chunk_end_pos;
        if (it.prompt_tokens > 0) {
          const int total_end = static_cast<int>(
              std::min<size_t>(it.prompt_tokens, static_cast<size_t>(std::numeric_limits<int>::max())));
          prompt_end_pos = std::max(chunk_end_pos, total_end);
        }
        int done = 0;
        const bool has_vision = (it.ds41_vision_spans != nullptr && !it.ds41_vision_spans->empty());
        std::vector<uint8_t> chunk_img_mask;
        std::vector<uint16_t> chunk_vis_override;
        while (done < n) {
          const int chunk = std::min(max_chunk_, n - done);
          const bool is_last_chunk = (done + chunk == n);
          const uint8_t* img_mask_ptr = nullptr;
          const uint16_t* vis_ovr_ptr = nullptr;
          if (has_vision) {
            const size_t chunk_abs_beg = it.chunk_start_pos + static_cast<size_t>(done);
            const size_t chunk_abs_end = chunk_abs_beg + static_cast<size_t>(chunk);
            bool overlaps = false;
            for (const auto& sp : *it.ds41_vision_spans) {
              if (sp.len > 0 && sp.start < chunk_abs_end && (sp.start + sp.len) > chunk_abs_beg) {
                overlaps = true;
                break;
              }
            }
            if (overlaps) {
              constexpr size_t kDim = static_cast<size_t>(ds41::Config::kDim);
              chunk_img_mask.assign(static_cast<size_t>(chunk), 0u);
              chunk_vis_override.assign(static_cast<size_t>(chunk) * kDim, 0u);
              for (const auto& sp : *it.ds41_vision_spans) {
                if (sp.len == 0 || sp.start >= chunk_abs_end || (sp.start + sp.len) <= chunk_abs_beg) continue;
                const size_t ov_beg = std::max(chunk_abs_beg, sp.start);
                const size_t ov_end = std::min(chunk_abs_end, sp.start + sp.len);
                const size_t src_row = ov_beg - sp.start;
                const size_t dst_row = ov_beg - chunk_abs_beg;
                const size_t n_rows = ov_end - ov_beg;
                for (size_t r = 0; r < n_rows; ++r) {
                  chunk_img_mask[dst_row + r] = 1u;
                }
                const size_t avail_rows = sp.embeds_f16.size() / kDim;
                if (src_row < avail_rows) {
                  const size_t copy_rows = std::min(n_rows, avail_rows - src_row);
                  std::memcpy(chunk_vis_override.data() + dst_row * kDim,
                              sp.embeds_f16.data() + src_row * kDim,
                              copy_rows * kDim * sizeof(uint16_t));
                }
              }
              img_mask_ptr = chunk_img_mask.data();
              vis_ovr_ptr = chunk_vis_override.data();
            }
          }
          int32_t n_acc = 0;
          int32_t acc[ds41::Config::kMaxSpecWindow] = {};
          float dconf[ds41::Config::kMaxSpecWindow] = {};
          std::string ferr;
          if (!pipeline_.forward_single_node(
                  it.tokens.data() + done, chunk, sl.pos,
                  img_mask_ptr, vis_ovr_ptr,
                  /*is_prefill=*/true, /*run_dspark=*/false, samp,
                  /*in_tree=*/nullptr, &n_acc, acc, /*out_next_tree=*/nullptr, dconf,
                  &ferr, /*out_prof=*/nullptr,
                  (is_last_chunk && it.want_logits) ? &it.logits : nullptr,
                  /*host_verify_cb=*/nullptr, prompt_end_pos,
                  /*gpu_verify_cb=*/nullptr, /*hw_slot=*/hw)) {
            throw_forward_error(it.slot, "prefill", ferr);
          }
          sl.pos += chunk;
          done += chunk;
        }
        sl.has_pending_tree = false;
        if (hw == 0 && (was_pos_zero || (!sl.dspark_kv_stale && dspark_owner_slot_ == it.slot))) {
          dspark_owner_slot_ = it.slot;
          sl.dspark_kv_stale = false;
          sl.need_initial_draft = pipeline_.has_dspark();
        } else {
          sl.dspark_kv_stale = true;
          sl.need_initial_draft = false;
        }
        sl.acc_ema = 4.5;
        sl.acc_steps = 0;
        total_toks += static_cast<uint64_t>(n);
      }
    }
    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard slk(stat_mu_);
    st_.prefill_tokens += total_toks;
    st_.prefill_ms += dt_ms;
  }

  void decode(std::vector<DecodeItem>& items) override {
    if (items.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_rows = 0;
    {
      std::lock_guard lk(mu_);
      std::vector<size_t> valid_indices;
      valid_indices.reserve(items.size());
      for (size_t idx = 0; idx < items.size(); ++idx) {
        auto& it = items[idx];
        it.error_status = 0;
        it.error_msg.clear();
        it.out.clear();
        it.drafted = 0;
        it.relaxed = 0;
        it.flags = 0;

        if (!valid_open_slot(it.slot)) {
          it.error_status = 400;
          it.error_msg = "deepseek_v41: invalid slot in decode";
          continue;
        }
        auto& sl = slots_[static_cast<size_t>(it.slot)];
        if (sl.kv_invalidated) {
          it.error_status = 500;
          it.error_msg = "deepseek_v41: slot KV state was invalidated by a prior error; close/reopen or restore a valid snapshot";
          continue;
        }
        if (sl.pos + 1 > max_ctx_) {
          it.error_status = 400;
          it.error_msg = "deepseek_v41: context full";
          continue;
        }
        if (!it.cfg || !it.st) {
          it.error_status = 500;
          it.error_msg = "deepseek_v41: missing SamplerConfig or SamplerState";
          continue;
        }
        if (it.root < 0 || it.root >= ds41::Config::kVocabSize) {
          it.error_status = 400;
          it.error_msg = std::format("deepseek_v41: token id {} out of range [0, {})", it.root, ds41::Config::kVocabSize);
          continue;
        }
        valid_indices.push_back(idx);
      }

      auto decode_single_item = [&](DecodeItem& it) {
        auto& sl = slots_[static_cast<size_t>(it.slot)];
        try {
          const int hw = ensure_slot_resident_locked(it.slot);
          const bool dspark_ok =
              pipeline_.has_dspark() && (hw == 0) && !sl.dspark_kv_stale && (dspark_owner_slot_ == it.slot);
          if (!dspark_ok) {
            sl.has_pending_tree = false;
            sl.need_initial_draft = false;
          }

          const spec::SamplerConfig& cfg = *it.cfg;
          if (sl.first_decode_tok) {
            if (sl.prose_state.tab) sl.prose_state.push(it.root);
            sl.first_decode_tok = false;
          }
          int32_t eff_lg_code = sl.lg_code;
          if (cfg.grammar != nullptr) {
            const bool keep_hard = spec::decode_lang_guard_hard(eff_lg_code) &&
                                   (lg_mode_ == spec::LangGuardMode::Force) && !lg_mask_.empty();
            eff_lg_code = spec::encode_lang_guard_slot(keep_hard, 0.0f);
          }
          const bool fast_gpu_verify = (eff_lg_code == 0) && can_use_fast_gpu_verify(cfg);

          // Resolve effective relaxed acceptance threshold without double-fighting Scheduler's own
          // AdaptiveRelaxState/ProseState:
          //   - When called from Scheduler (it.relax_r >= 0.0f), respect it.relax_r and it.policy.prose_now directly.
          //   - Only fall back to local adaptive_relax/prose_state for direct non-scheduler callers (it.relax_r < 0.0f).
          // Strict invariant: NEVER active under --mode exact/lossless/reproducible, --no-relax, relax_r == 0.0,
          // temperature > 0, or active grammar.
          const bool relax_allowed = !strict_lossless_ && cfg.greedy() && (cfg.grammar == nullptr);
          const bool from_scheduler = (it.relax_r >= 0.0f);
          const bool adapt_allowed = !from_scheduler && relax_allowed && adaptive_relax_on_;
          const bool is_prose = from_scheduler ? it.policy.prose_now
                                               : (it.policy.prose_now || (sl.prose_state.tab != nullptr && sl.prose_state.prose()));
          float eff_relax_r = 0.0f;
          if (relax_allowed) {
            if (!from_scheduler) {
              const float cfg_base =
                  cfg.relaxed() ? ((is_prose && cfg.relax_r_prose >= 0.0f) ? cfg.relax_r_prose : cfg.relax_r) : 0.0f;
              eff_relax_r = (adapt_allowed && cfg_base > 0.0f) ? sl.adaptive_relax.effective_relax_r(cfg_base, true)
                                                               : std::max(0.0f, cfg_base);
            } else {
              eff_relax_r = it.relax_r;
            }
          }

          ds41::SamplingParams samp {};
          // Target verify under !fast_gpu_verify always uses cfg.temperature directly (inside gpu_cb / host_cb)
          // under exact Rule-3 Deterministic verification, so greedy DSpark drafting (T_draft=0) stays 100% lossless,
          // maximizes E[tau], and keeps DSpark on its 100% GPU-resident Top-2 P2P merge path instead of 7x host D2H!
          samp.temperature = (!fast_gpu_verify && dspark_greedy_draft_) ? 0.0f : cfg.temperature;
          samp.top_p = cfg.top_p;
          samp.seed = it.seed;
          samp.relax_r = eff_relax_r;
          samp.dspark_block = sl.cur_dspark_b;

          const int rem_ctx = max_ctx_ - sl.pos;
          const int rem_gen = (it.max_tokens_rem > 0) ? it.max_tokens_rem : ds41::Config::kMaxSpecWindow;
          const int max_win = std::clamp(
              std::min({1 + std::max<int>(0, it.policy.max_nodes), rem_ctx, rem_gen, ds41::Config::kMaxSpecWindow}),
              1, ds41::Config::kMaxSpecWindow);

          if (dspark_ok && sl.need_initial_draft) {
            sl.need_initial_draft = false;
            if (max_win > 1 && sl.pos > 0) {
              bool draft_kv_mutated = false;
              std::string derr;
              if (pipeline_.draft_initial_tree(it.root, sl.pos - 1, samp, &sl.pending_tree, sl.draft_conf,
                                               &draft_kv_mutated, &derr)) {
                sl.has_pending_tree = true;
              } else if (draft_kv_mutated) {
                throw_forward_error(it.slot, "draft_initial_tree_flush",
                                    derr.empty() ? "pending prefill flush failed during initial draft" : derr);
              }
            }
          }

          sl.suffix.push_accepted(it.root);

          auto is_stop_or_eos = [&](int32_t tk) -> bool {
            if (!it.ignore_eos && is_eos_token(tk)) return true;
            return it.stop_tokens != nullptr &&
                   std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tk) != it.stop_tokens->end();
          };

          ds41::SpecTree active_tree;
          float cur_draft_conf[ds41::Config::kMaxSpecWindow] = {};
          int cur_dspark_drafts = 0;
          float cum_p = 1.0f;
          double pred_drafts_this_win = 0.0;
          if (sl.has_pending_tree && max_win > 1 && sl.pending_tree.M > 1 && sl.pending_tree.tok[0] == it.root) {
            active_tree = sl.pending_tree;
            for (int i = 0; i < std::max(0, active_tree.M - 1); ++i) cur_draft_conf[i] = sl.draft_conf[i];
            if (sl.offload_spec.is_offload_active()) {
              // Pack #DS5: Unified optimal offload-aware pruning for BOTH TreeSpark trees AND linear DSpark chains!
              // Uses exact per-node joint log_prob[u] from GPU TreeSpark (or logistic confidence head for linear)
              // against online-calibrated coupon-collector verify latency T_hat(M) to maximize lossless E[tau]/T(M).
              float node_lp[ds41::Config::kMaxSpecWindow] = {};
              node_lp[0] = 0.0f;
              if (active_tree.has_log_prob) {
                for (int i = 1; i < active_tree.M; ++i) node_lp[i] = active_tree.log_prob[i];
              } else {
                float acc_lp = 0.0f;
                for (int i = 1; i < active_tree.M; ++i) {
                  const float pr = std::clamp(1.0f / (1.0f + std::exp(-sl.draft_conf[i - 1])), 1e-6f, 0.9999f);
                  acc_lp += std::log(pr);
                  node_lp[i] = acc_lp;
                }
              }
              const spec::TreePruneResult pr = sl.offload_spec.prune_tree(
                  active_tree.M, active_tree.parent, node_lp, max_win,
                  cfg.greedy(), static_cast<double>(samp.relax_r),
                  /*allow_zero_draft=*/true, /*include_draft_base=*/false);

              ds41::SpecTree pruned_tree;
              pruned_tree.M = pr.keep_m;
              pruned_tree.has_log_prob = true;
              for (int i = 0; i < pr.keep_m; ++i) {
                const int old_u = static_cast<int>(pr.old_idx[static_cast<size_t>(i)]);
                pruned_tree.tok[i] = active_tree.tok[old_u];
                pruned_tree.parent[i] = pr.parent[static_cast<size_t>(i)];
                pruned_tree.log_prob[i] = node_lp[old_u];
              }
              pruned_tree.finalize_masks();
              if (!pruned_tree.is_tree && pruned_tree.M > 1) {
                // Trim linear tail immediately after the first EOS/stop token.
                for (int i = 1; i < pruned_tree.M; ++i) {
                  if (is_stop_or_eos(pruned_tree.tok[i])) {
                    pruned_tree.M = i + 1;
                    pruned_tree.finalize_masks();
                    break;
                  }
                }
                cum_p = std::exp(std::clamp(pruned_tree.log_prob[pruned_tree.M - 1], -30.0f, 0.0f));
              }
              active_tree = pruned_tree;
              pred_drafts_this_win = std::max(0.0, pr.pred_etau - 1.0);
            } else if (!active_tree.is_tree) {
              // Wave-8F confidence-calibrated pruning: drop low-confidence tail drafts to save CPU cold MoE!
              int keep_m = 1;
              const int max_d = std::min(active_tree.M - 1, max_win - 1);
              for (int i = 0; i < max_d; ++i) {
                const float p_raw = 1.0f / (1.0f + std::exp(-sl.draft_conf[i]));
                const float p = std::min(1.0f, p_raw + (1.0f - p_raw) * samp.relax_r);
                cum_p *= p;
                if (i >= dspark_min_draft_ && dspark_min_conf_ > 0.0f && cum_p < dspark_min_conf_) break;
                ++keep_m;
                if (is_stop_or_eos(active_tree.tok[keep_m - 1])) break;
              }
              active_tree.M = keep_m;
            } else {
              // Extreme Squeeze Pillar 3: Lossless confidence + EMA E[tau] TreeSpark branch pruning for Prose
              // (`VXDS_TREE_PRUNE=0` opt-out; trims low-confidence branches to M=4..6 when EMA E[tau] < 3.8!).
              ds41::Ds41TreePruneConfig tpc{};
              tpc.enabled = tree_prune_on_;
              tpc.max_win = max_win;
              tpc.min_keep_m = std::max(1, std::min(4, max_win));
              tpc.low_ema_cap_m = std::min(6, max_win);
              tpc.ema_threshold = 3.8;
              tpc.min_cum_conf = (dspark_min_conf_ > 0.0f) ? dspark_min_conf_ : 0.12f;
              tpc.relax_r = samp.relax_r;
              ds41::ds41_prune_treespark_by_confidence(
                  active_tree.tok, active_tree.parent, cur_draft_conf, active_tree.M, active_tree.is_tree,
                  sl.acc_ema, sl.acc_steps, tpc, is_stop_or_eos);
              if (active_tree.is_tree) {
                active_tree.finalize_masks();
              } else {
                active_tree.init_linear(active_tree.tok, active_tree.M);
              }
            }
            cur_dspark_drafts = std::max(0, active_tree.M - 1);
          } else {
            active_tree.init_linear(&it.root, 1);
          }

          // Wave-8F + Pack #DS5 confidence-gated & offload-capped suffix extension
          const int eff_sfx_win = sl.offload_spec.is_offload_active()
                                      ? std::min(max_win, 1 + sl.offload_spec.optimal_forced_draft_cap(max_win - 1, 0.88))
                                      : max_win;
          if (!active_tree.is_tree && suffix_draft_on_ && eff_sfx_win > active_tree.M &&
              (active_tree.M == 1 || cum_p >= 0.45f)) {
            sl.suffix.extend_linear_tree(active_tree, eff_sfx_win, is_stop_or_eos);
          }

          // Wave-4B + Extreme Squeeze Pillar 3 + Pack #DS5 (`VX_GRAMMAR_JUMP=1`, default ON when grammar active):
          // validate linear OR TreeSpark draft branches against the grammar DFA and extend deterministic
          // forced literal spans (capped by offload-aware optimal length on low-VRAM GPUs).
          const int eff_gram_win = sl.offload_spec.is_offload_active()
                                       ? std::min(max_win, 1 + sl.offload_spec.optimal_forced_draft_cap(max_win - 1, 0.99))
                                       : max_win;
          if (cfg.grammar != nullptr && grammar_jump_on_ && eff_gram_win > 1) {
            extend_and_filter_grammar_tree(active_tree, cfg, *it.st, eff_lg_code, eff_gram_win, cur_dspark_drafts,
                                           it.stop_tokens);
          }

          const bool want_next_draft = dspark_ok && (it.policy.max_nodes > 0) && (rem_gen > 1);
          int32_t n_acc = 0;
          int32_t acc[ds41::Config::kMaxSpecWindow] = {};
          int host_relaxed = 0;
          ds41::SpecTree next_tree;
          std::string ferr;

          ds41::Ds41StagePipeline::HostVerifyCallback host_cb;
          const ds41::Ds41StagePipeline::HostVerifyCallback* host_cb_ptr = nullptr;
          ds41::Ds41StagePipeline::GpuVerifyCallback gpu_cb;
          const ds41::Ds41StagePipeline::GpuVerifyCallback* gpu_cb_ptr = nullptr;
          const bool use_gpu_sampler = !fast_gpu_verify && !pipeline_.is_remote_pp() &&
                                       gpu_sampler_enabled_ && can_use_gpu_sampler(cfg);

          if (!fast_gpu_verify) {
            host_cb = [&](const float* eval_logits, int n_eval, const ds41::SpecTree* in_tr, const int32_t* lin_ids,
                          int32_t out_acc[ds41::Config::kMaxSpecWindow],
                          int8_t out_nodes[ds41::Config::kMaxSpecWindow]) -> int {
              spec::DraftTree dt;
              dt.root_pos = sl.pos;
              dt.nodes.resize(static_cast<size_t>(n_eval));
              for (int u = 0; u < n_eval; ++u) {
                auto& nd = dt.nodes[static_cast<size_t>(u)];
                nd.token = (in_tr && in_tr->is_tree) ? in_tr->tok[u] : lin_ids[u];
                nd.parent = (u == 0) ? -1 : ((in_tr && in_tr->is_tree) ? static_cast<int32_t>(in_tr->parent[u]) : (u - 1));
                nd.depth = (u == 0) ? 0 : (dt.nodes[static_cast<size_t>(nd.parent)].depth + 1);
                nd.id = u;
                nd.kind = spec::ProposalMode::Deterministic;
                nd.expanded = true;
                if (u > 0) {
                  auto& pnd = dt.nodes[static_cast<size_t>(nd.parent)];
                  pnd.children.push_back(u);
                  pnd.order.push_back(u);
                }
              }

              spec::SamplerConfig eff_cfg = cfg;
              if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
                eff_cfg.strict_grammar_on_premasked = true;
              }

              std::vector<std::optional<spec::SamplerState>> node_st(static_cast<size_t>(n_eval));
              auto get_st = [&](auto&& self, int u) -> const spec::SamplerState& {
                auto& slot_st = node_st[static_cast<size_t>(u)];
                if (!slot_st.has_value()) {
                  const auto& nd = dt.nodes[static_cast<size_t>(u)];
                  const spec::SamplerState& base_st = (u == 0) ? *it.st : self(self, nd.parent);
                  slot_st.emplace(spec::advance(base_st, eff_cfg, nd.token));
                }
                return *slot_st;
              };

              spec::AcceptResult ar;
              if (eff_cfg.greedy() && samp.relax_r > 0.0f) {
                const auto ds41_protected = [](int32_t tk) {
                  return tk <= ds41::Config::kPadTokenId || tk >= 128000;
                };
                ar = spec::verify_relaxed(
                    dt,
                    [&](int32_t u) -> std::vector<float> {
                      const float* row = eval_logits + static_cast<size_t>(u) * ds41::Config::kVocabSize;
                      std::vector<float> z(row, row + ds41::Config::kVocabSize);
                      if (eff_lg_code != 0) spec::apply_lang_guard_logits(z, lg_mask_, eff_lg_code);
                      spec::apply_mask_and_penalties(z, eff_cfg, get_st(get_st, u));
                      return z;
                    },
                    static_cast<double>(samp.relax_r), std::nullopt, ds41_protected);
                host_relaxed = ar.rejections;
              } else {
                spec::Dist cur_dist;
                int cur_dist_node = -1;
                spec::PhiloxDecider dec(it.seed);
                ar = spec::verify_tree(
                    dt,
                    [&](int32_t u) -> const spec::Dist& {
                      if (cur_dist_node != u) {
                        const float* row = eval_logits + static_cast<size_t>(u) * ds41::Config::kVocabSize;
                        cur_dist = fast_make_dist(row, ds41::Config::kVocabSize, eff_cfg, get_st(get_st, u), eff_lg_code);
                        cur_dist_node = u;
                      }
                      return cur_dist;
                    },
                    dec);
              }

              const int na = std::clamp(static_cast<int>(ar.tokens.size()), 1, ds41::Config::kMaxSpecWindow);
              out_nodes[0] = 0;
              for (int j = 0; j + 1 < na && j < static_cast<int>(ar.path.size()); ++j) {
                out_nodes[j + 1] = static_cast<int8_t>(ar.path[static_cast<size_t>(j)]);
              }
              for (int j = 0; j < na; ++j) {
                out_acc[j] = ar.tokens[static_cast<size_t>(j)];
              }
              *it.st = get_st(get_st, static_cast<int>(out_nodes[na - 1])).committed();
              return na;
            };
            host_cb_ptr = &host_cb;

            if (use_gpu_sampler) {
              gpu_cb = [&](bool is_tp4, const int devs[4], const cudaStream_t streams[4],
                           const float* const d_logits[4], int v_loc, int n_eval,
                           const ds41::SpecTree* in_tr, const int32_t* lin_ids,
                           int32_t out_acc[ds41::Config::kMaxSpecWindow],
                           int8_t out_nodes[ds41::Config::kMaxSpecWindow],
                           bool* out_need_host_fallback) -> int {
                if (out_need_host_fallback) *out_need_host_fallback = false;
                if (n_eval <= 0 || n_eval > ds41::Config::kMaxSpecWindow) {
                  if (out_need_host_fallback) *out_need_host_fallback = true;
                  return 0;
                }

                constexpr int32_t V = ds41::Config::kVocabSize;
                constexpr size_t kMaskWords = static_cast<size_t>((V + 31) / 32);

                if (cfg.grammar != nullptr) {
                  const int32_t gvs = cfg.grammar->vocab_size();
                  if (gvs > 0 && gvs != V) {
                    if (out_need_host_fallback) *out_need_host_fallback = true;
                    return 0;
                  }
                }

                ds41::kern::GpuVerifyParams vp {};
                vp.base.temperature = cfg.temperature;
                vp.base.top_p = cfg.top_p;
                vp.base.top_k = cfg.top_k;
                vp.base.min_p = cfg.min_p;
                vp.base.repeat_penalty = cfg.repeat_penalty;
                vp.base.freq_penalty = cfg.frequency_penalty;
                vp.base.pres_penalty = cfg.presence_penalty;
                vp.base.base_seed = it.seed;
                vp.base.start_pos = sl.pos;
                vp.base.is_tree = (in_tr != nullptr && in_tr->is_tree);
                vp.base.relax_r = (cfg.greedy() && samp.relax_r > 0.0f) ? samp.relax_r : 0.0f;
                vp.special_lo = ds41::Config::kPadTokenId;
                vp.special_hi = 128000;
                static const bool mtp3_ru = [] {
                  const char* s = std::getenv("VX_MTP3_RUNNER_UP");
                  return s && *s && std::atoi(s) != 0;
                }();
                vp.mtp3_runner_up = mtp3_ru;

                // Language guard masks (bit=1 allowed): support hard ban, soft EN penalty, or both simultaneously.
                const bool hard_lg = (eff_lg_code != 0) && spec::decode_lang_guard_hard(eff_lg_code) &&
                                     !lg_allow_hard_bits_.empty();
                const float soft_pen = (eff_lg_code != 0 && !lg_allow_soft_bits_.empty())
                                           ? spec::decode_lang_guard_en_soft(eff_lg_code)
                                           : 0.0f;
                const bool soft_lg = (soft_pen > 0.0f);
                if (hard_lg) {
                  vp.base.h_lang_mask = lg_allow_hard_bits_.data();
                  vp.base.lang_hard = true;
                  vp.base.lang_bias = 0.0f;
                  if (soft_lg) {
                    vp.h_lang_soft_mask = lg_allow_soft_bits_.data();
                    vp.lang_soft_bias = -soft_pen;
                  }
                } else if (soft_lg) {
                  vp.base.h_lang_mask = lg_allow_soft_bits_.data();
                  vp.base.lang_hard = false;
                  vp.base.lang_bias = -soft_pen;
                }

                spec::SamplerConfig eff_cfg = cfg;
                if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
                  eff_cfg.strict_grammar_on_premasked = true;
                }

                int8_t parent[ds41::Config::kMaxSpecWindow] = {};
                for (int u = 0; u < n_eval; ++u) {
                  vp.node_tok[u] = (in_tr && in_tr->is_tree) ? in_tr->tok[u] : lin_ids[u];
                  parent[u] = (u == 0) ? static_cast<int8_t>(-1)
                                       : ((in_tr && in_tr->is_tree) ? in_tr->parent[u] : static_cast<int8_t>(u - 1));
                  if (u == 0) {
                    vp.node_depth[0] = 0;
                  } else {
                    const int p = static_cast<int>(parent[u]);
                    if (p < 0 || p >= u) {
                      if (out_need_host_fallback) *out_need_host_fallback = true;
                      return 0;
                    }
                    vp.node_depth[u] = static_cast<int8_t>(vp.node_depth[p] + 1);
                  }
                  vp.base.tree_depth[u] = vp.node_depth[u];
                  vp.node_n_child[u] = 0;
                  if (u > 0) {
                    const int p = static_cast<int>(parent[u]);
                    const int cidx = static_cast<int>(vp.node_n_child[p]);
                    if (cidx < ds41::Config::kMaxSpecWindow) {
                      vp.node_child[p][cidx] = static_cast<int8_t>(u);
                      vp.node_n_child[p] = static_cast<int8_t>(cidx + 1);
                    }
                  }
                }

                const bool has_pen = (cfg.penalty_last_n != 0) &&
                                     (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f ||
                                      cfg.frequency_penalty != 0.0f);
                vp.use_per_row_penalties = has_pen;

                if (cfg.grammar != nullptr &&
                    gpu_gram_bits_.size() < static_cast<size_t>(n_eval) * kMaskWords) {
                  gpu_gram_bits_.resize(static_cast<size_t>(n_eval) * kMaskWords, 0u);
                }

                std::vector<std::optional<spec::SamplerState>> node_st(static_cast<size_t>(n_eval));
                for (int u = 0; u < n_eval; ++u) {
                  if (u == 0) {
                    vp.row_valid[0] = 1u;
                    node_st[0].emplace(spec::advance(*it.st, eff_cfg, vp.node_tok[0]));
                  } else {
                    const int p = static_cast<int>(parent[u]);
                    if (vp.row_valid[p] == 0u) {
                      vp.row_valid[u] = 0u;
                      continue;
                    }
                    // Guard against advancing the grammar DFA on an unreachable illegal draft token.
                    if (cfg.grammar != nullptr &&
                        (vp.node_tok[u] < 0 || vp.node_tok[u] >= V ||
                         !cfg.grammar->is_allowed(node_st[static_cast<size_t>(p)]->grammar_state, vp.node_tok[u]))) {
                      vp.row_valid[u] = 0u;
                      continue;
                    }
                    vp.row_valid[u] = 1u;
                    node_st[static_cast<size_t>(u)].emplace(
                        spec::advance(*node_st[static_cast<size_t>(p)], eff_cfg, vp.node_tok[u]));
                  }

                  const spec::SamplerState& st_u = *node_st[static_cast<size_t>(u)];
                  if (cfg.grammar != nullptr) {
                    uint32_t* dst = gpu_gram_bits_.data() + static_cast<size_t>(u) * kMaskWords;
                    const int32_t m_sz = cfg.grammar->allowed_bits32(st_u.grammar_state, V, dst, kMaskWords);
                    if (m_sz != V) {
                      if (out_need_host_fallback) *out_need_host_fallback = true;
                      return 0;
                    }
                    vp.base.h_grammar_masks[u] = dst;
                  }

                  if (has_pen) {
                    const size_t L = st_u.size();
                    const size_t W = (cfg.penalty_last_n < 0)
                                         ? L
                                         : std::min<size_t>(L, static_cast<size_t>(cfg.penalty_last_n));
                    int n_uniq = 0;
                    for (size_t i = L - W; i < L; ++i) {
                      const int32_t tk = st_u.at(i);
                      if (tk < 0 || tk >= V) continue;
                      int found = -1;
                      for (int k = 0; k < n_uniq; ++k) {
                        if (vp.row_recent_ids[u][k] == tk) {
                          found = k;
                          break;
                        }
                      }
                      if (found >= 0) {
                        if (vp.row_recent_counts[u][found] < 65535u) ++vp.row_recent_counts[u][found];
                      } else {
                        if (n_uniq >= 256) {
                          if (out_need_host_fallback) *out_need_host_fallback = true;
                          return 0;
                        }
                        vp.row_recent_ids[u][n_uniq] = tk;
                        vp.row_recent_counts[u][n_uniq] = 1u;
                        ++n_uniq;
                      }
                    }
                    vp.row_n_recent[u] = n_uniq;
                  }
                }

                bool need_fb = false;
                int relaxed_out = 0;
                int fb_node = -1;
                int na = is_tp4
                             ? gpu_sampler_.verify_tp4(devs, streams, d_logits, n_eval, v_loc, V, vp,
                                                       out_acc, out_nodes, &relaxed_out, &need_fb, &fb_node)
                             : gpu_sampler_.verify_single(devs[0], streams[0], d_logits[0], n_eval, V, vp,
                                                          out_acc, out_nodes, &relaxed_out, &need_fb, &fb_node);
                if (need_fb) {
                  // Extreme Squeeze Pillar 3: Per-row (517 KB) lazy D2H completion from `fb_node` onward
                  // instead of full-tree 8.27 MB D2H, preserving already-verified GPU prefix [0..na-1]!
                  if (fb_node < 0 || fb_node >= n_eval || na < 0 || na >= n_eval) {
                    if (out_need_host_fallback) *out_need_host_fallback = true;
                    return 0;
                  }
                  if (h_fb_row_pin_ == nullptr) {
                    cudaSetDevice(devs[0]);
                    if (cudaMallocHost(&h_fb_row_pin_, static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
                      (void)cudaGetLastError();
                      h_fb_row_pin_ = nullptr;
                    }
                  }
                  float* row_dst = h_fb_row_pin_;
                  if (row_dst == nullptr) {
                    h_fb_row_vec_.resize(static_cast<size_t>(V));
                    row_dst = h_fb_row_vec_.data();
                  }
                  auto d2h_single_row = [&](int row_idx) -> bool {
                    if (is_tp4) {
                      for (int r = 0; r < 4; ++r) {
                        if (cudaSetDevice(devs[r]) != cudaSuccess ||
                            cudaMemcpyAsync(row_dst + static_cast<size_t>(r) * static_cast<size_t>(v_loc),
                                            d_logits[r] + static_cast<size_t>(row_idx) * static_cast<size_t>(v_loc),
                                            static_cast<size_t>(v_loc) * sizeof(float),
                                            cudaMemcpyDeviceToHost, streams[r]) != cudaSuccess) {
                          (void)cudaGetLastError();
                          return false;
                        }
                      }
                      for (int r = 0; r < 4; ++r) {
                        if (cudaSetDevice(devs[r]) != cudaSuccess ||
                            cudaStreamSynchronize(streams[r]) != cudaSuccess ||
                            cudaGetLastError() != cudaSuccess) {
                          (void)cudaGetLastError();
                          return false;
                        }
                      }
                      return true;
                    }
                    if (cudaSetDevice(devs[0]) != cudaSuccess ||
                        cudaMemcpyAsync(row_dst, d_logits[0] + static_cast<size_t>(row_idx) * static_cast<size_t>(V),
                                        static_cast<size_t>(V) * sizeof(float),
                                        cudaMemcpyDeviceToHost, streams[0]) != cudaSuccess ||
                        cudaStreamSynchronize(streams[0]) != cudaSuccess ||
                        cudaGetLastError() != cudaSuccess) {
                      (void)cudaGetLastError();
                      return false;
                    }
                    return true;
                  };

                  spec::PhiloxDecider dec(it.seed);
                  int cur_v = fb_node;
                  int cur_na = na;
                  bool row_fb_ok = true;
                  while (cur_v >= 0 && cur_v < n_eval && cur_na < ds41::Config::kMaxSpecWindow) {
                    if (!node_st[static_cast<size_t>(cur_v)].has_value() || !d2h_single_row(cur_v)) {
                      row_fb_ok = false;
                      break;
                    }
                    out_nodes[cur_na] = static_cast<int8_t>(cur_v);
                    const int n_ch = static_cast<int>(vp.node_n_child[cur_v]);
                    if (eff_cfg.greedy() && samp.relax_r > 0.0f) {
                      host_z_buf_.assign(row_dst, row_dst + V);
                      if (eff_lg_code != 0) spec::apply_lang_guard_logits(host_z_buf_, lg_mask_, eff_lg_code);
                      spec::apply_mask_and_penalties(host_z_buf_, eff_cfg, *node_st[static_cast<size_t>(cur_v)]);
                      int32_t am = -1;
                      for (int32_t i = 0; i < V; ++i) {
                        const float zi = host_z_buf_[static_cast<size_t>(i)];
                        if (std::isfinite(zi) && (am < 0 || zi > host_z_buf_[static_cast<size_t>(am)])) am = i;
                      }
                      if (am < 0) {
                        row_fb_ok = false;
                        break;
                      }
                      const float zmax = host_z_buf_[static_cast<size_t>(am)];
                      const auto ds41_prot = [&](int32_t tk) {
                        return tk <= vp.special_lo || tk >= vp.special_hi;
                      };
                      int accepted_c = -1;
                      for (int j = 0; j < n_ch && j < ds41::Config::kMaxSpecWindow; ++j) {
                        const int c = static_cast<int>(vp.node_child[cur_v][j]);
                        if (c > 0 && c < n_eval && vp.node_tok[c] == am) {
                          accepted_c = c;
                          break;
                        }
                      }
                      if (accepted_c < 0 && !ds41_prot(am)) {
                        const double R = static_cast<double>(samp.relax_r);
                        const double r_min = vp.mtp3_runner_up ? (0.65 * R) : R;
                        for (int j = 0; j < n_ch && j < ds41::Config::kMaxSpecWindow; ++j) {
                          const int c = static_cast<int>(vp.node_child[cur_v][j]);
                          if (c <= 0 || c >= n_eval) continue;
                          const int32_t tk = vp.node_tok[c];
                          if (tk < 0 || tk >= V || ds41_prot(tk)) continue;
                          const float zt = host_z_buf_[static_cast<size_t>(tk)];
                          if (!std::isfinite(zt) || !std::isfinite(zmax)) continue;
                          const double rel = std::exp(static_cast<double>(zt) - static_cast<double>(zmax));
                          if (!(rel >= r_min)) continue;
                          int above = 0;
                          for (int32_t i = 0; i < V && above < 20; ++i) {
                            const float zi = host_z_buf_[static_cast<size_t>(i)];
                            above += (zi > zt || (zi == zt && i < tk)) ? 1 : 0;
                          }
                          if ((rel >= R && above < 20) || (vp.mtp3_runner_up && above == 1 && rel >= r_min)) {
                            accepted_c = c;
                            ++relaxed_out;
                            break;
                          }
                        }
                      }
                      if (accepted_c >= 0) {
                        out_acc[cur_na++] = vp.node_tok[accepted_c];
                        cur_v = accepted_c;
                        continue;
                      }
                      out_acc[cur_na++] = am;
                      break;
                    } else {
                      spec::Dist p = fast_make_dist(row_dst, V, eff_cfg, *node_st[static_cast<size_t>(cur_v)],
                                                    eff_lg_code);
                      if (p.empty()) {
                        row_fb_ok = false;
                        break;
                      }
                      const int32_t pos = sl.pos + static_cast<int32_t>(vp.node_depth[cur_v]) + 1;
                      int accepted_c = -1;
                      int tries = 0;
                      for (int j = 0; j < n_ch && j < ds41::Config::kMaxSpecWindow; ++j) {
                        const int c = static_cast<int>(vp.node_child[cur_v][j]);
                        if (c <= 0 || c >= n_eval) continue;
                        const int32_t tk = vp.node_tok[c];
                        const double a = p.prob(tk);
                        const bool ok = (a >= 1.0) ? true : ((a <= 0.0) ? false : dec.coin(a, pos, cur_v, j));
                        if (ok) {
                          accepted_c = c;
                          break;
                        }
                        ++tries;
                        p = spec::remove_token(p, tk);
                        if (p.empty()) {
                          row_fb_ok = false;
                          break;
                        }
                      }
                      if (!row_fb_ok) break;
                      if (accepted_c >= 0) {
                        out_acc[cur_na++] = vp.node_tok[accepted_c];
                        cur_v = accepted_c;
                        continue;
                      }
                      const int32_t ix = dec.pick(p, pos, cur_v, tries, spec::Draw::Residual);
                      out_acc[cur_na++] = p.tok[static_cast<size_t>(ix)];
                      break;
                    }
                  }
                  if (!row_fb_ok || cur_na <= 0) {
                    if (out_need_host_fallback) *out_need_host_fallback = true;
                    return 0;
                  }
                  na = cur_na;
                } else if (na <= 0) {
                  if (out_need_host_fallback) *out_need_host_fallback = true;
                  return 0;
                }
                host_relaxed = relaxed_out;
                const int last_node = std::clamp(static_cast<int>(out_nodes[na - 1]), 0, n_eval - 1);
                if (!node_st[static_cast<size_t>(last_node)].has_value()) {
                  if (out_need_host_fallback) *out_need_host_fallback = true;
                  return 0;
                }
                *it.st = node_st[static_cast<size_t>(last_node)]->committed();
                return na;
              };
              gpu_cb_ptr = &gpu_cb;
            }
          }

          const bool is_tree_win = active_tree.is_tree && active_tree.M > 1;
          static const bool step_prof = (std::getenv("VXDS_STEP_PROFILE") != nullptr &&
                                         std::atoi(std::getenv("VXDS_STEP_PROFILE")) != 0);
          ds41::SingleNodeStepProfile sprof {};
          const bool need_sprof = step_prof || sl.offload_spec.is_offload_active();
          if (!pipeline_.forward_single_node(
                  active_tree.tok, active_tree.M, sl.pos,
                  /*image_mask=*/nullptr, /*vision_override_f16=*/nullptr,
                  /*is_prefill=*/false, want_next_draft, samp,
                  is_tree_win ? &active_tree : nullptr,
                  &n_acc, acc, want_next_draft ? &next_tree : nullptr, sl.draft_conf,
                  &ferr, need_sprof ? &sprof : nullptr, /*out_last_logits=*/nullptr,
                  host_cb_ptr, /*prompt_total_end_pos=*/-1, gpu_cb_ptr, /*hw_slot=*/hw)) {
            throw_forward_error(it.slot, "decode", ferr);
          }
          if (sl.offload_spec.is_offload_active()) {
            const double ver_ms = static_cast<double>(sprof.pre_ms + sprof.tpep_ms + sprof.post_ms + sprof.head_ms);
            sl.offload_spec.observe_step_timing(active_tree.M, ver_ms, static_cast<double>(sprof.dspark_ms),
                                                want_next_draft ? sl.cur_dspark_b : 0);
          }
          if (step_prof) {
            const float tot_ms = sprof.pre_ms + sprof.tpep_ms + sprof.post_ms + sprof.head_ms + sprof.dspark_ms;
            std::fprintf(stderr,
                         "[step-prof] pos=%4d M=%2d acc=%2d | pre=%5.2fms tpep=%5.2fms post=%4.2fms head=%4.2fms dspark=%4.2fms | tot=%5.2fms (%.1f tok/s)\n",
                         sl.pos, active_tree.M, n_acc, sprof.pre_ms, sprof.tpep_ms, sprof.post_ms,
                         sprof.head_ms, sprof.dspark_ms, tot_ms, tot_ms > 0.0f ? (1000.0f * n_acc / tot_ms) : 0.0f);
          }

          total_rows += static_cast<uint64_t>(active_tree.M);
          sl.pos += n_acc;
          sl.acc_ema = (sl.acc_steps == 0ULL) ? static_cast<double>(n_acc)
                                              : (0.75 * sl.acc_ema + 0.25 * static_cast<double>(n_acc));
          ++sl.acc_steps;

          // Wave-8F + Pack #DS5 adaptive DSpark block size: boost B=5->7 on full-accept streaks,
          // shrink to B=4 on low-confidence offloaded stretches to trim DSpark Markov passes cleanly.
          if (dspark_adapt_b_ > dspark_b_) {
            const int max_path = active_tree.is_tree ? (active_tree.max_depth() + 1) : active_tree.M;
            if (n_acc >= max_path && n_acc >= 4) {
              sl.cur_dspark_b = dspark_adapt_b_;
            } else if (sl.offload_spec.is_offload_active() && active_tree.M <= 2 && n_acc <= 2) {
              sl.cur_dspark_b = std::min(dspark_b_, 4);
            } else if (n_acc < 4) {
              sl.cur_dspark_b = dspark_b_;
            }
          }

          if (fast_gpu_verify) {
            spec::SamplerState st_cur = spec::advance(*it.st, cfg, it.root);
            for (int j = 0; j + 1 < n_acc; ++j) {
              st_cur = spec::advance(st_cur, cfg, acc[j]);
            }
            *it.st = st_cur.committed();
          }

          for (int j = 0; j + 1 < n_acc; ++j) {
            sl.suffix.push_accepted(acc[j]);
          }
          if (sl.prose_state.tab) {
            for (int j = 0; j < n_acc; ++j) {
              sl.prose_state.push(acc[j]);
            }
          }

          const int win_drafted = std::max(0, active_tree.M - 1);
          const int win_accepted = std::clamp(n_acc - 1, 0, win_drafted);
          int win_relaxed = 0;
          if (eff_relax_r > 0.0f && win_accepted > 0) {
            if (!fast_gpu_verify) {
              win_relaxed = std::clamp(host_relaxed, 0, win_accepted);
            } else {
              // Fast GPU verify returns accepted token IDs without per-token exact/relaxed flags;
              // use DSpark's calibrated logistic confidence head (logit < 0 <=> P(exact) < 0.5)
              // to estimate relaxed rescues for AdaptiveRelaxState without extra D2H transfers.
              const int n_chk = std::min(win_accepted, cur_dspark_drafts);
              for (int j = 0; j < n_chk; ++j) {
                if (cur_draft_conf[j] < 0.0f) ++win_relaxed;
              }
            }
          }
          if (sl.offload_spec.is_offload_active() && cur_dspark_drafts > 0) {
            sl.offload_spec.observe_acceptance(cur_dspark_drafts, std::min(win_accepted, cur_dspark_drafts),
                                               pred_drafts_this_win, cfg.greedy());
          }
          if (adapt_allowed && win_drafted > 0 && (cfg.relaxed() || it.relax_r > 0.0f)) {
            sl.adaptive_relax.observe(win_drafted, win_accepted, win_relaxed, eff_relax_r);
          }

          it.drafted = win_drafted;
          it.relaxed = win_relaxed;
          it.relax_r = eff_relax_r;
          it.out.assign(acc, acc + n_acc);
          if (want_next_draft && next_tree.M > 1) {
            sl.pending_tree = next_tree;
            sl.has_pending_tree = true;
          } else {
            sl.has_pending_tree = false;
            if (!want_next_draft && hw == 0 && !sl.dspark_kv_stale && dspark_owner_slot_ == it.slot) {
              // Single-slot step ran without updating DSpark KV -> mark DSpark stale for future steps on this slot.
              sl.dspark_kv_stale = true;
              dspark_owner_slot_ = -1;
            }
          }
        } catch (const ResourceExhaustedError& re) {
          it.error_status = re.http_status > 0 ? re.http_status : 503;
          it.error_msg = re.what();
          it.out.clear();
        } catch (const RequestError& re) {
          it.error_status = re.http_status > 0 ? re.http_status : 400;
          it.error_msg = re.what();
          it.out.clear();
        }
      };

      const int max_batch = std::min(resident_kv_slots_, ds41::Config::kMaxSpecWindow);
      const bool use_batched = (valid_indices.size() >= 2) && (max_batch >= 2) && !pipeline_.is_remote_pp();

      if (!use_batched) {
        for (size_t idx : valid_indices) {
          decode_single_item(items[idx]);
        }
      } else {
        size_t cursor = 0;
        while (cursor < valid_indices.size()) {
          std::vector<size_t> chunk_indices;
          std::vector<int> pinned_slots;
          chunk_indices.reserve(static_cast<size_t>(max_batch));
          pinned_slots.reserve(static_cast<size_t>(max_batch));
          while (cursor < valid_indices.size() && static_cast<int>(chunk_indices.size()) < max_batch) {
            const int s = items[valid_indices[cursor]].slot;
            if (std::find(pinned_slots.begin(), pinned_slots.end(), s) != pinned_slots.end()) {
              break;  // Duplicate logical slot executes in the next chunk to keep hw_slots distinct.
            }
            chunk_indices.push_back(valid_indices[cursor]);
            pinned_slots.push_back(s);
            ++cursor;
          }
          if (chunk_indices.size() == 1) {
            decode_single_item(items[chunk_indices[0]]);
            continue;
          }

          // Pin all logical slots in this sub-batch and materialize each into a distinct resident hw_slot.
          std::vector<size_t> active_indices;
          active_indices.reserve(chunk_indices.size());
          for (size_t idx : chunk_indices) {
            auto& it = items[idx];
            try {
              (void)ensure_slot_resident_locked(it.slot, &pinned_slots);
              active_indices.push_back(idx);
            } catch (const ResourceExhaustedError& re) {
              it.error_status = re.http_status > 0 ? re.http_status : 503;
              it.error_msg = re.what();
              it.out.clear();
            } catch (const RequestError& re) {
              it.error_status = re.http_status > 0 ? re.http_status : 400;
              it.error_msg = re.what();
              it.out.clear();
            }
          }
          if (active_indices.empty()) continue;
          if (active_indices.size() == 1) {
            decode_single_item(items[active_indices[0]]);
            continue;
          }

          const int B = static_cast<int>(active_indices.size());
          int32_t hw_slots[ds41::Config::kMaxSpecWindow] = {};
          int32_t roots[ds41::Config::kMaxSpecWindow] = {};
          int32_t positions[ds41::Config::kMaxSpecWindow] = {};
          int32_t eff_lg_codes[ds41::Config::kMaxSpecWindow] = {};
          bool all_fast_argmax = true;

          for (int b = 0; b < B; ++b) {
            auto& it = items[active_indices[static_cast<size_t>(b)]];
            auto& sl = slots_[static_cast<size_t>(it.slot)];
            const spec::SamplerConfig& cfg = *it.cfg;

            // Batched M=B decode executes 1 target step per slot without DSpark; discard any pending tree.
            sl.has_pending_tree = false;
            sl.need_initial_draft = false;

            if (sl.first_decode_tok) {
              if (sl.prose_state.tab) sl.prose_state.push(it.root);
              sl.first_decode_tok = false;
            }

            int32_t eff_lg_code = sl.lg_code;
            if (cfg.grammar != nullptr) {
              const bool keep_hard = spec::decode_lang_guard_hard(eff_lg_code) &&
                                     (lg_mode_ == spec::LangGuardMode::Force) && !lg_mask_.empty();
              eff_lg_code = spec::encode_lang_guard_slot(keep_hard, 0.0f);
            }
            eff_lg_codes[b] = eff_lg_code;

            if (!(eff_lg_code == 0 && can_use_fast_gpu_verify(cfg))) {
              all_fast_argmax = false;
            }

            hw_slots[b] = sl.hw_slot;
            roots[b] = it.root;
            positions[b] = sl.pos;
          }

          int32_t argmax_out[ds41::Config::kMaxSpecWindow] = {};
          std::vector<std::vector<float>> batch_logits;
          std::string ferr;
          const bool ok = all_fast_argmax
                              ? pipeline_.forward_decode_batch(hw_slots, roots, positions, B,
                                                               /*want_logits=*/false, argmax_out, nullptr, &ferr)
                              : pipeline_.forward_decode_batch(hw_slots, roots, positions, B,
                                                               /*want_logits=*/true, nullptr, &batch_logits, &ferr);
          if (!ok) {
            const cudaError_t ce = cudaPeekAtLastError();
            if (ds41_is_sticky_cuda_fault(ce)) {
              fail_device(-1, "deepseek_v41 decode_batch fatal CUDA fault ({}): {}", cudaGetErrorString(ce), ferr);
            }
            (void)cudaGetLastError();
            const bool is_oom = (ce == cudaErrorMemoryAllocation) ||
                                (ferr.find("out of memory") != std::string::npos) ||
                                (ferr.find("cudaMalloc") != std::string::npos);
            const int err_status = is_oom ? 503 : 500;
            const std::string err_msg = std::format("deepseek_v41 decode_batch failed: {}", ferr);
            // If a collective partial-launch abort triggered a full GPU KV reset, invalidate all affected resident slots.
            sync_global_kv_reset_epoch_locked();
            // Cleanly invalidate ONLY the B participating slots; non-participating resident slots stay intact!
            for (int b = 0; b < B; ++b) {
              auto& it = items[active_indices[static_cast<size_t>(b)]];
              auto& sl = slots_[static_cast<size_t>(it.slot)];
              invalidate_slot_kv_locked(it.slot);
              unbind_hw_slot_locked(it.slot, /*reset_hw=*/true);
              sl.pos = 0;
              it.error_status = err_status;
              it.error_msg = err_msg;
              it.out.clear();
            }
            continue;
          }

          for (int b = 0; b < B; ++b) {
            auto& it = items[active_indices[static_cast<size_t>(b)]];
            auto& sl = slots_[static_cast<size_t>(it.slot)];
            const spec::SamplerConfig& cfg = *it.cfg;

            // GPU KV + Engram already committed `it.root` at `positions[b]` on `hw_slots[b]`.
            sl.pos += 1;
            sl.dspark_kv_stale = true;
            if (dspark_owner_slot_ == it.slot) dspark_owner_slot_ = -1;
            sl.suffix.push_accepted(it.root);
            total_rows += 1;

            try {
              spec::SamplerConfig eff_cfg = cfg;
              if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
                eff_cfg.strict_grammar_on_premasked = true;
              }
              spec::SamplerState st_after_root = spec::advance(*it.st, eff_cfg, it.root);
              int32_t next_tok = 0;
              if (all_fast_argmax) {
                next_tok = argmax_out[b];
              } else {
                if (static_cast<size_t>(b) >= batch_logits.size() ||
                    static_cast<int32_t>(batch_logits[static_cast<size_t>(b)].size()) < ds41::Config::kVocabSize) {
                  throw RequestError(it.slot, "deepseek_v41 decode_batch: missing output logits row", 500);
                }
                const spec::Dist p = fast_make_dist(batch_logits[static_cast<size_t>(b)].data(),
                                                    ds41::Config::kVocabSize, eff_cfg, st_after_root, eff_lg_codes[b]);
                if (p.empty()) {
                  throw RequestError(it.slot, "deepseek_v41 decode_batch: sampler distribution empty", 400);
                }
                spec::PhiloxDecider dec(it.seed);
                const int32_t ix = dec.pick(p, sl.pos, /*node=*/0, /*tries=*/0, spec::Draw::Residual);
                next_tok = p.tok[static_cast<size_t>(ix)];
              }

              *it.st = st_after_root.committed();
              if (sl.prose_state.tab) sl.prose_state.push(next_tok);
              it.drafted = 0;
              it.relaxed = 0;
              it.relax_r = 0.0f;
              it.out.push_back(next_tok);
            } catch (const ResourceExhaustedError& re) {
              it.error_status = re.http_status > 0 ? re.http_status : 503;
              it.error_msg = re.what();
              it.out.clear();
            } catch (const RequestError& re) {
              it.error_status = re.http_status > 0 ? re.http_status : 400;
              it.error_msg = re.what();
              it.out.clear();
            }
          }
        }
      }
    }

    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto cstats = pipeline_.aggregate_cache_stats();
    std::lock_guard slk(stat_mu_);
    st_.windows += 1;
    st_.decode_rows += total_rows;
    st_.decode_ms += dt_ms;
    st_.misses = cstats.ram_h2d_misses + cstats.ram_cpu_misses;
    st_.miss_bytes = cstats.h2d_bytes;
  }

  BackendStats stats() const override {
    std::lock_guard slk(stat_mu_);
    BackendStats out = st_;
    const auto cstats = pipeline_.aggregate_cache_stats();
    out.misses = cstats.ram_h2d_misses + cstats.ram_cpu_misses;
    out.miss_bytes = cstats.h2d_bytes;
    return out;
  }

  ~Ds41Backend() override {
    if (h_fb_row_pin_ != nullptr) {
      cudaFreeHost(h_fb_row_pin_);
      h_fb_row_pin_ = nullptr;
    }
    const auto cs = pipeline_.aggregate_cache_stats();
    if (cs.lookups > 0) {
      const double denom = static_cast<double>(cs.lookups);
      const double vram_pct = 100.0 * static_cast<double>(cs.vram_hits) / denom;
      const double cpu_pct = 100.0 * static_cast<double>(cs.ram_cpu_misses) / denom;
      const double h2d_gib = static_cast<double>(cs.h2d_bytes) / (1024.0 * 1024.0 * 1024.0);
      std::fprintf(stderr,
                   "ds41 cache stats: lookups=%llu vram_hits=%llu (%.1f%%) cpu_cold=%llu (%.1f%%) gpu_cold=%llu h2d=%.2f GiB\n",
                   static_cast<unsigned long long>(cs.lookups),
                   static_cast<unsigned long long>(cs.vram_hits), vram_pct,
                   static_cast<unsigned long long>(cs.ram_cpu_misses), cpu_pct,
                   static_cast<unsigned long long>(cs.ram_h2d_misses), h2d_gib);
    }
    if (const char* dp = std::getenv("VXDS_DUMP_POPULARITY"); dp && *dp) {
      std::string derr;
      if (pipeline_.dump_popularity(platform::utf8_path(dp), &derr)) {
        std::fprintf(stderr, "ds41: saved calibrated popularity to %s\n", dp);
      } else {
        std::fprintf(stderr, "ds41: failed to save popularity to %s: %s\n", dp, derr.c_str());
      }
    }
  }

 private:
  struct TopCand {
    float del;
    int32_t tok;
    double ev;
  };

  static bool has_shaping_penalties(const spec::SamplerConfig& c) {
    if (c.dry_multiplier > 0.0f || !c.logit_bias.empty()) return true;
    return (c.penalty_last_n != 0) &&
           (c.repeat_penalty != 1.0f || c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f);
  }

  static bool can_use_fast_gpu_verify(const spec::SamplerConfig& c) {
    if (!c.greedy() || c.grammar != nullptr) return false;
    if (c.top_nsigma > 0.0f || c.xtc_probability > 0.0f) return false;
    return !has_shaping_penalties(c);
  }

  static bool can_use_gpu_sampler(const spec::SamplerConfig& c) {
    if (!std::isfinite(c.temperature)) return false;
    if (!c.greedy()) {
      if (!std::isfinite(c.top_p) || c.top_p < 0.0f || c.top_p > 1.0f) return false;
      if (!std::isfinite(c.min_p) || c.min_p < 0.0f || c.min_p > 1.0f) return false;
      if (c.top_k > 128) return false;
    }
    if (!std::isfinite(c.top_nsigma) || c.top_nsigma > 0.0f) return false;
    if (!std::isfinite(c.xtc_probability) || c.xtc_probability > 0.0f) return false;
    if (c.dry_multiplier > 0.0f || !c.logit_bias.empty()) return false;
    const bool has_pen = (c.penalty_last_n != 0) &&
                         (c.repeat_penalty != 1.0f || c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f);
    if (has_pen) {
      if (!std::isfinite(c.repeat_penalty) || !std::isfinite(c.presence_penalty) ||
          !std::isfinite(c.frequency_penalty)) {
        return false;
      }
      if (c.penalty_last_n > 256) return false;
    }
    return true;
  }

  struct SlotState {
    bool open = false;
    int pos = 0;
    int hw_slot = -1;
    bool dspark_kv_stale = false;
    uint64_t last_used_seq = 0;
    int32_t lg_code = 0;
    int cur_dspark_b = ds41::Config::kDsparkBlockSize;
    double acc_ema = 4.5;
    uint64_t acc_steps = 0;
    bool first_decode_tok = true;
    bool need_initial_draft = false;
    bool has_pending_tree = false;
    ds41::SpecTree pending_tree{};
    float draft_conf[ds41::Config::kMaxSpecWindow] = {};
    spec::ProseState prose_state;
    spec::AdaptiveRelaxState adaptive_relax;
    spec::OffloadSpecPolicy offload_spec;
    OnlineSuffixExtender suffix;
    ds41::Ds41KvSnapshot saved_kv;
    bool has_saved_kv = false;
    bool kv_invalidated = false;
  };

  struct StoredSnap {
    ds41::Ds41KvSnapshot kv;
    int pos = 0;
    std::vector<int32_t> suffix_hist;
    int suffix_prompt_len = 0;
    uint64_t bytes = 0;
    bool dspark_valid = false;
  };

  enum class SlotAcquireStatus : uint8_t {
    AlreadyResident = 0,
    AcquiredUnbound,
    NoFreeSlot,
    EvictFailedUnmutated,
    EvictFailedMutated,
  };

  bool valid_open_slot(int slot) const {
    return slot >= 0 && slot < max_slots_ && slots_[static_cast<size_t>(slot)].open;
  }

  void invalidate_slot_kv_locked(int slot) {
    if (slot < 0 || slot >= max_slots_) return;
    auto& sl = slots_[static_cast<size_t>(slot)];
    sl.kv_invalidated = true;
    sl.has_pending_tree = false;
    sl.need_initial_draft = false;
    sl.dspark_kv_stale = true;
    sl.has_saved_kv = false;
    sl.saved_kv = ds41::Ds41KvSnapshot{};
    if (dspark_owner_slot_ == slot) dspark_owner_slot_ = -1;
  }

  void sync_global_kv_reset_epoch_locked() {
    const uint64_t cur_epoch = pipeline_.kv_global_reset_epoch();
    if (cur_epoch == seen_kv_global_reset_epoch_) return;
    seen_kv_global_reset_epoch_ = cur_epoch;
    dspark_owner_slot_ = -1;
    for (int h = 0; h < resident_kv_slots_; ++h) {
      const int owner = hw_slot_owner_[h];
      hw_slot_owner_[h] = -1;
      if (owner >= 0 && owner < max_slots_) {
        invalidate_slot_kv_locked(owner);
        slots_[static_cast<size_t>(owner)].hw_slot = -1;
        slots_[static_cast<size_t>(owner)].pos = 0;
      }
    }
  }

  void unbind_hw_slot_locked(int slot, bool reset_hw) {
    if (slot < 0 || slot >= max_slots_) return;
    auto& sl = slots_[static_cast<size_t>(slot)];
    const int hw = sl.hw_slot;
    sl.hw_slot = -1;
    if (dspark_owner_slot_ == slot) dspark_owner_slot_ = -1;
    if (hw >= 0 && hw < resident_kv_slots_ && hw_slot_owner_[hw] == slot) {
      hw_slot_owner_[hw] = -1;
      if (reset_hw) {
        (void)pipeline_.reset_kv_slot(hw);
        sync_global_kv_reset_epoch_locked();
      }
    }
  }

  void handle_snapshot_kv_failure_locked(int failed_slot, ds41::Ds41SnapshotKvStatus snap_st) {
    const cudaError_t ce = cudaPeekAtLastError();
    const bool sticky = ds41_is_sticky_cuda_fault(ce);
    sync_global_kv_reset_epoch_locked();
    if (snap_st == ds41::Ds41SnapshotKvStatus::FailedKvMutated) {
      invalidate_slot_kv_locked(failed_slot);
      if (!sticky) {
        (void)cudaGetLastError();
        unbind_hw_slot_locked(failed_slot, /*reset_hw=*/true);
      } else {
        unbind_hw_slot_locked(failed_slot, /*reset_hw=*/false);
      }
    } else if (!sticky) {
      (void)cudaGetLastError();
    }
  }

  [[noreturn]] void throw_switch_error_preserving_other_slots(int req_slot, const char* op, const std::string& ferr,
                                                              int dirty_hw_slot) {
    const cudaError_t ce = cudaPeekAtLastError();
    if (ds41_is_sticky_cuda_fault(ce)) {
      fail_device(-1, "deepseek_v41 {} fatal CUDA fault ({}): {}", op, cudaGetErrorString(ce), ferr);
    }
    (void)cudaGetLastError();
    sync_global_kv_reset_epoch_locked();
    if (dirty_hw_slot >= 0 && dirty_hw_slot < resident_kv_slots_ && hw_slot_owner_[dirty_hw_slot] < 0) {
      (void)pipeline_.reset_kv_slot(dirty_hw_slot);
      sync_global_kv_reset_epoch_locked();
      if (dirty_hw_slot == 0) dspark_owner_slot_ = -1;
    }
    const bool is_oom = (ce == cudaErrorMemoryAllocation) ||
                        (ferr.find("out of memory") != std::string::npos) ||
                        (ferr.find("cudaMalloc") != std::string::npos);
    if (is_oom) {
      fail_resource(req_slot, "deepseek_v41 {} out of memory: {}", op, ferr);
    }
    throw RequestError(req_slot, std::format("deepseek_v41 {} failed: {}", op, ferr), 500);
  }

  int find_target_hw_slot_locked(int logical_slot, const std::vector<int>* pinned_logical_slots) const {
    if (logical_slot >= 0 && logical_slot < resident_kv_slots_ && hw_slot_owner_[logical_slot] < 0) {
      return logical_slot;
    }
    for (int h = 0; h < resident_kv_slots_; ++h) {
      if (hw_slot_owner_[h] < 0) return h;
    }
    auto is_pinned = [&](int owner) -> bool {
      if (owner == logical_slot) return true;
      if (!pinned_logical_slots) return false;
      return std::find(pinned_logical_slots->begin(), pinned_logical_slots->end(), owner) !=
             pinned_logical_slots->end();
    };
    int victim_hw = -1;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
    for (int h = 0; h < resident_kv_slots_; ++h) {
      const int owner = hw_slot_owner_[h];
      if (owner < 0 || owner >= max_slots_) return h;
      if (is_pinned(owner)) continue;
      const auto& v = slots_[static_cast<size_t>(owner)];
      if (!v.open || v.pos == 0 || v.kv_invalidated) return h;
      if (victim_hw < 0 || v.last_used_seq < oldest_seq) {
        oldest_seq = v.last_used_seq;
        victim_hw = h;
      }
    }
    return victim_hw;
  }

  SlotAcquireStatus acquire_hw_slot_locked(int logical_slot, const std::vector<int>* pinned_logical_slots,
                                           bool prefer_gpu_evict, int* out_hw, std::string* out_err) {
    auto& cur = slots_[static_cast<size_t>(logical_slot)];
    if (cur.hw_slot >= 0 && cur.hw_slot < resident_kv_slots_ && hw_slot_owner_[cur.hw_slot] == logical_slot) {
      cur.last_used_seq = ++lru_clock_;
      *out_hw = cur.hw_slot;
      return SlotAcquireStatus::AlreadyResident;
    }
    const int target_hw = find_target_hw_slot_locked(logical_slot, pinned_logical_slots);
    if (target_hw < 0) {
      *out_hw = -1;
      if (out_err) *out_err = "no unpinned resident KV slot available";
      return SlotAcquireStatus::NoFreeSlot;
    }
    const int victim_slot = hw_slot_owner_[target_hw];
    if (victim_slot >= 0 && victim_slot < max_slots_) {
      auto& victim = slots_[static_cast<size_t>(victim_slot)];
      const bool victim_needs_save = victim.open && victim.pos > 0 && !victim.kv_invalidated;
      if (victim_needs_save) {
        const auto snap_st =
            pipeline_.snapshot_kv_slot(target_hw, &victim.saved_kv, victim.pos, out_err, prefer_gpu_evict);
        if (snap_st != ds41::Ds41SnapshotKvStatus::Ok) {
          sync_global_kv_reset_epoch_locked();
          if (snap_st == ds41::Ds41SnapshotKvStatus::FailedUnmutated) {
            *out_hw = -1;
            return SlotAcquireStatus::EvictFailedUnmutated;
          }
          invalidate_slot_kv_locked(victim_slot);
          victim.hw_slot = -1;
          hw_slot_owner_[target_hw] = -1;
          if (dspark_owner_slot_ == victim_slot) dspark_owner_slot_ = -1;
          *out_hw = target_hw;
          return SlotAcquireStatus::EvictFailedMutated;
        }
        victim.has_saved_kv = true;
      }
      victim.hw_slot = -1;
      hw_slot_owner_[target_hw] = -1;
      if (dspark_owner_slot_ == victim_slot) dspark_owner_slot_ = -1;
    }
    *out_hw = target_hw;
    return SlotAcquireStatus::AcquiredUnbound;
  }

  int ensure_slot_resident_locked(int logical_slot, const std::vector<int>* pinned_logical_slots = nullptr) {
    sync_global_kv_reset_epoch_locked();
    auto& cur = slots_[static_cast<size_t>(logical_slot)];
    if (cur.kv_invalidated) {
      throw RequestError(
          logical_slot,
          "deepseek_v41: slot KV state was invalidated by a prior error; close/reopen or restore a valid snapshot", 500);
    }
    if (cur.hw_slot >= 0 && cur.hw_slot < resident_kv_slots_ && hw_slot_owner_[cur.hw_slot] == logical_slot) {
      cur.last_used_seq = ++lru_clock_;
      return cur.hw_slot;
    }
    if (cur.pos > 0 && !cur.has_saved_kv) {
      throw RequestError(logical_slot, "deepseek_v41: inactive slot has positive position without saved KV state", 500);
    }

    int target_hw = -1;
    std::string op_err;
    const SlotAcquireStatus acq =
        acquire_hw_slot_locked(logical_slot, pinned_logical_slots, /*prefer_gpu_evict=*/true, &target_hw, &op_err);
    if (acq == SlotAcquireStatus::AlreadyResident) return target_hw;
    if (acq == SlotAcquireStatus::NoFreeSlot) {
      fail_resource(logical_slot, "deepseek_v41 slot_switch: {}", op_err);
    }
    if (acq == SlotAcquireStatus::EvictFailedUnmutated) {
      // Victim's GPU KV was untouched; fail ONLY requesting slot without wiping victim!
      throw_switch_error_preserving_other_slots(logical_slot, "slot_switch_snapshot", op_err, /*dirty_hw_slot=*/-1);
    }
    if (acq == SlotAcquireStatus::EvictFailedMutated) {
      // Victim was invalidated and target_hw is unbound; reset dirty target_hw and fail requesting slot.
      throw_switch_error_preserving_other_slots(logical_slot, "slot_switch_snapshot", op_err, target_hw);
    }

    if (cur.has_saved_kv) {
      const bool snap_has_dspark = cur.saved_kv.has_dspark;
      const bool was_dspark_stale = cur.dspark_kv_stale;
      if (!pipeline_.restore_kv_slot(target_hw, cur.saved_kv, &op_err)) {
        if (target_hw == 0) dspark_owner_slot_ = -1;
        throw_forward_error(logical_slot, "slot_switch_restore", op_err, target_hw);
      }
      cur.has_saved_kv = false;
      cur.saved_kv.clear_preserving_gpu_slabs();
      cur.hw_slot = target_hw;
      hw_slot_owner_[target_hw] = logical_slot;
      cur.last_used_seq = ++lru_clock_;
      if (target_hw == 0 && snap_has_dspark && !was_dspark_stale) {
        dspark_owner_slot_ = logical_slot;
        cur.dspark_kv_stale = false;
      } else {
        if (target_hw == 0) dspark_owner_slot_ = -1;
        cur.dspark_kv_stale = true;
        cur.has_pending_tree = false;
        cur.need_initial_draft = false;
      }
    } else {
      (void)pipeline_.reset_kv_slot(target_hw);
      cur.hw_slot = target_hw;
      hw_slot_owner_[target_hw] = logical_slot;
      cur.last_used_seq = ++lru_clock_;
      if (target_hw == 0) {
        dspark_owner_slot_ = logical_slot;
        cur.dspark_kv_stale = false;
      } else {
        cur.dspark_kv_stale = true;
        cur.has_pending_tree = false;
        cur.need_initial_draft = false;
      }
    }
    return target_hw;
  }

  bool capture_slot_snapshot_locked(int slot, StoredSnap* out, bool require_complete_for_reuse) {
    sync_global_kv_reset_epoch_locked();
    auto& sl = slots_[static_cast<size_t>(slot)];
    if (sl.kv_invalidated) return false;
    out->pos = sl.pos;
    out->suffix_hist = sl.suffix.hist;
    out->suffix_prompt_len = sl.suffix.prompt_len;
    out->dspark_valid = false;
    if (sl.hw_slot >= 0 && sl.hw_slot < resident_kv_slots_ && hw_slot_owner_[sl.hw_slot] == slot) {
      if (require_complete_for_reuse && pipeline_.would_be_ced_incomplete(sl.pos, sl.hw_slot)) {
        return false;
      }
      std::string serr;
      const ds41::Ds41SnapshotKvStatus snap_st = pipeline_.snapshot_kv_slot(sl.hw_slot, &out->kv, sl.pos, &serr);
      if (snap_st != ds41::Ds41SnapshotKvStatus::Ok) {
        handle_snapshot_kv_failure_locked(slot, snap_st);
        return false;
      }
      if (require_complete_for_reuse && !out->kv.is_complete_for_reuse()) {
        out->kv = ds41::Ds41KvSnapshot{};
        return false;
      }
      out->dspark_valid = (sl.hw_slot == 0 && !sl.dspark_kv_stale && dspark_owner_slot_ == slot && out->kv.has_dspark);
    } else if (sl.has_saved_kv) {
      if (require_complete_for_reuse && !sl.saved_kv.is_complete_for_reuse()) {
        return false;
      }
      out->kv = sl.saved_kv;
      out->dspark_valid = (!sl.dspark_kv_stale && out->kv.has_dspark);
    } else {
      // Fresh empty slot at pos == 0: acquire a resident hw_slot, zero it, and capture empty KV state.
      if (sl.pos != 0) return false;
      int target_hw = -1;
      std::string serr;
      const SlotAcquireStatus acq =
          acquire_hw_slot_locked(slot, nullptr, /*prefer_gpu_evict=*/false, &target_hw, &serr);
      if (acq != SlotAcquireStatus::AlreadyResident && acq != SlotAcquireStatus::AcquiredUnbound) {
        const cudaError_t ce = cudaPeekAtLastError();
        if (!ds41_is_sticky_cuda_fault(ce)) {
          (void)cudaGetLastError();
          if (acq == SlotAcquireStatus::EvictFailedMutated && target_hw >= 0 && target_hw < resident_kv_slots_) {
            (void)pipeline_.reset_kv_slot(target_hw);
            if (target_hw == 0) dspark_owner_slot_ = -1;
          }
        }
        return false;
      }
      (void)pipeline_.reset_kv_slot(target_hw);
      sl.hw_slot = target_hw;
      hw_slot_owner_[target_hw] = slot;
      sl.last_used_seq = ++lru_clock_;
      if (target_hw == 0) {
        dspark_owner_slot_ = slot;
        sl.dspark_kv_stale = false;
      } else {
        sl.dspark_kv_stale = true;
      }
      const ds41::Ds41SnapshotKvStatus snap_st = pipeline_.snapshot_kv_slot(target_hw, &out->kv, 0, &serr);
      if (snap_st != ds41::Ds41SnapshotKvStatus::Ok) {
        handle_snapshot_kv_failure_locked(slot, snap_st);
        return false;
      }
      out->dspark_valid = (target_hw == 0 && !sl.dspark_kv_stale && dspark_owner_slot_ == slot && out->kv.has_dspark);
    }
    out->bytes = static_cast<uint64_t>(out->kv.host_bytes() + out->suffix_hist.size() * sizeof(int32_t));
    return true;
  }

  bool restore_slot_snapshot_locked(int slot, const StoredSnap& ss) {
    sync_global_kv_reset_epoch_locked();
    if (!ss.kv.is_complete_for_reuse()) return false;
    auto& sl = slots_[static_cast<size_t>(slot)];
    int target_hw = -1;
    std::string op_err;
    const SlotAcquireStatus acq =
        acquire_hw_slot_locked(slot, nullptr, /*prefer_gpu_evict=*/false, &target_hw, &op_err);
    if (acq != SlotAcquireStatus::AlreadyResident && acq != SlotAcquireStatus::AcquiredUnbound) {
      const cudaError_t ce = cudaPeekAtLastError();
      if (!ds41_is_sticky_cuda_fault(ce)) {
        (void)cudaGetLastError();
        if (acq == SlotAcquireStatus::EvictFailedMutated && target_hw >= 0 && target_hw < resident_kv_slots_) {
          (void)pipeline_.reset_kv_slot(target_hw);
          if (target_hw == 0) dspark_owner_slot_ = -1;
        }
      }
      return false;
    }
    if (!pipeline_.restore_kv_slot(target_hw, ss.kv, &op_err)) {
      if (acq == SlotAcquireStatus::AlreadyResident) {
        invalidate_slot_kv_locked(slot);
        unbind_hw_slot_locked(slot, /*reset_hw=*/false);
      }
      if (target_hw == 0) dspark_owner_slot_ = -1;
      const cudaError_t ce = cudaPeekAtLastError();
      if (!ds41_is_sticky_cuda_fault(ce)) {
        (void)cudaGetLastError();
        (void)pipeline_.reset_kv_slot(target_hw);
      }
      return false;
    }
    sl.hw_slot = target_hw;
    hw_slot_owner_[target_hw] = slot;
    sl.last_used_seq = ++lru_clock_;
    sl.pos = ss.pos;
    sl.suffix.hist = ss.suffix_hist;
    sl.suffix.prompt_len = ss.suffix_prompt_len;
    sl.has_pending_tree = false;
    const bool dspark_restored = (target_hw == 0 && ss.dspark_valid && ss.kv.has_dspark && pipeline_.has_dspark());
    if (dspark_restored) {
      dspark_owner_slot_ = slot;
      sl.dspark_kv_stale = false;
      sl.need_initial_draft = (ss.pos > 0);
    } else if (target_hw == 0 && ss.pos == 0) {
      dspark_owner_slot_ = slot;
      sl.dspark_kv_stale = false;
      sl.need_initial_draft = false;
    } else {
      if (target_hw == 0) dspark_owner_slot_ = -1;
      sl.dspark_kv_stale = true;
      sl.need_initial_draft = false;
    }
    sl.cur_dspark_b = dspark_b_;
    sl.adaptive_relax.reset();
    sl.offload_spec.reset_request();
    sl.prose_state = spec::ProseState(prose_tab_);
    sl.first_decode_tok = true;
    sl.has_saved_kv = false;
    sl.saved_kv = ds41::Ds41KvSnapshot{};
    sl.kv_invalidated = false;
    return true;
  }

  [[noreturn]] void throw_forward_error(int slot, const char* op, const std::string& ferr, int extra_dirty_hw = -1) {
    const cudaError_t ce = cudaPeekAtLastError();
    if (ds41_is_sticky_cuda_fault(ce)) {
      fail_device(-1, "deepseek_v41 {} fatal CUDA fault ({}): {}", op, cudaGetErrorString(ce), ferr);
    }
    // Recoverable / non-sticky error: clear transient CUDA state and invalidate+reset ONLY this slot's KV
    // so Scheduler fails ONLY this request without clobbering other resident slots (unless a global collective
    // recovery bumped kv_global_reset_epoch_, in which case all affected resident slots are invalidated too).
    (void)cudaGetLastError();
    sync_global_kv_reset_epoch_locked();
    int hw_to_reset = extra_dirty_hw;
    if (slot >= 0 && slot < max_slots_) {
      auto& sl = slots_[static_cast<size_t>(slot)];
      if (sl.hw_slot >= 0) hw_to_reset = sl.hw_slot;
      invalidate_slot_kv_locked(slot);
      unbind_hw_slot_locked(slot, /*reset_hw=*/false);
      sl.pos = 0;
    }
    if (hw_to_reset >= 0 && hw_to_reset < resident_kv_slots_ && hw_slot_owner_[hw_to_reset] < 0) {
      (void)pipeline_.reset_kv_slot(hw_to_reset);
      sync_global_kv_reset_epoch_locked();
      if (hw_to_reset == 0) dspark_owner_slot_ = -1;
    }
    const bool is_oom = (ce == cudaErrorMemoryAllocation) ||
                        (ferr.find("out of memory") != std::string::npos) ||
                        (ferr.find("cudaMalloc") != std::string::npos);
    if (is_oom) {
      fail_resource(slot, "deepseek_v41 {} out of memory: {}", op, ferr);
    }
    throw RequestError(slot, std::format("deepseek_v41 {} failed: {}", op, ferr), 500);
  }

  bool is_eos_token(int32_t tk) const {
    if (tk == ds41::Config::kEosTokenId) return true;
    return std::find(info_.eos.begin(), info_.eos.end(), tk) != info_.eos.end();
  }

  // VX_GRAMMAR_JUMP=1 + Pillar 3 TreeSpark Grammar Filtering: validate linear OR TreeSpark draft
  // tokens against the grammar DFA and extend forced deterministic spans (JSON keys / punctuation)
  // along the primary branch up to M <= min(max_win, 8) cleanly and losslessly.
  void extend_and_filter_grammar_tree(ds41::SpecTree& tree, const spec::SamplerConfig& cfg,
                                      const spec::SamplerState& base_st, int32_t eff_lg_code,
                                      int max_win, int& cur_dspark_drafts,
                                      const std::vector<int32_t>* stop_tokens) const {
    if (!cfg.grammar || max_win <= 1 || tree.M < 1) return;
    auto is_stop = [&](int32_t tk) -> bool {
      if (is_eos_token(tk)) return true;
      return stop_tokens != nullptr &&
             std::find(stop_tokens->begin(), stop_tokens->end(), tk) != stop_tokens->end();
    };
    const spec::Grammar& gram = *cfg.grammar;
    const int32_t g_vs = gram.vocab_size();
    const int32_t gv = (g_vs > 0) ? std::min<int32_t>(ds41::Config::kVocabSize, g_vs) : ds41::Config::kVocabSize;
    if (gv <= 0) return;

    const bool hard_lg = (eff_lg_code != 0) && spec::decode_lang_guard_hard(eff_lg_code) && !lg_mask_.empty();
    const int eff_cap = std::min(max_win, 8);  // Stay within 1 Volta mma.m8n8k4 tile (M <= 8) for forced extensions

    if (tree.is_tree) {
      uint64_t root_gs = 0;
      try {
        root_gs = gram.advance(base_st.grammar_state, tree.tok[0]);
      } catch (const std::exception&) {
        return;
      }

      const int tree_cap = std::min(max_win, ds41::Config::kMaxSpecWindow);
      int32_t out_tok[ds41::Config::kMaxSpecWindow] = {};
      int8_t out_parent[ds41::Config::kMaxSpecWindow] = {};
      uint64_t out_gs[ds41::Config::kMaxSpecWindow] = {};
      bool out_is_stop[ds41::Config::kMaxSpecWindow] = {};
      int8_t first_child[ds41::Config::kMaxSpecWindow];
      int8_t remap[ds41::Config::kMaxSpecWindow];
      for (int i = 0; i < ds41::Config::kMaxSpecWindow; ++i) {
        first_child[i] = -1;
        remap[i] = -1;
      }

      out_tok[0] = tree.tok[0];
      out_parent[0] = -1;
      out_gs[0] = root_gs;
      out_is_stop[0] = is_stop(tree.tok[0]);
      remap[0] = 0;
      int out_m = 1;

      for (int u = 1; u < tree.M && out_m < tree_cap; ++u) {
        const int old_p = static_cast<int>(tree.parent[u]);
        if (old_p < 0 || old_p >= u || remap[old_p] < 0) continue;
        const int new_p = static_cast<int>(remap[old_p]);
        if (out_is_stop[new_p]) continue;
        const int32_t cand = tree.tok[u];
        if (cand < 0 || cand >= gv || (hard_lg && lg_mask_.is_banned(cand)) ||
            !gram.is_allowed(out_gs[new_p], cand)) {
          continue;
        }
        uint64_t next_gs = 0;
        try {
          next_gs = gram.advance(out_gs[new_p], cand);
        } catch (const std::exception&) {
          continue;
        }
        const int nid = out_m++;
        remap[u] = static_cast<int8_t>(nid);
        out_tok[nid] = cand;
        out_parent[nid] = static_cast<int8_t>(new_p);
        out_gs[nid] = next_gs;
        out_is_stop[nid] = is_stop(cand);
        if (first_child[new_p] < 0) first_child[new_p] = static_cast<int8_t>(nid);
      }

      // Walk the surviving primary branch (lowest-index, highest-confidence child at each depth) to its leaf,
      // then extend mandatory forced literal spans (JSON keys/punctuation) up to `eff_cap = min(max_win, 8)`.
      int cur = 0;
      while (first_child[cur] >= 0 && !out_is_stop[cur]) {
        cur = static_cast<int>(first_child[cur]);
      }
      uint64_t cur_gs = out_gs[cur];
      while (out_m < eff_cap && !out_is_stop[cur]) {
        const auto jf = gram.forced_tokens(cur_gs, eff_cap - out_m);
        if (!jf.empty()) {
          int added = 0;
          bool stop = false;
          for (int32_t ft : jf) {
            if (out_m >= eff_cap) { stop = true; break; }
            if (ft < 0 || ft >= gv || (hard_lg && lg_mask_.is_banned(ft)) ||
                !gram.is_allowed(cur_gs, ft)) {
              stop = true;
              break;
            }
            uint64_t ngs = 0;
            try {
              ngs = gram.advance(cur_gs, ft);
            } catch (const std::exception&) {
              stop = true;
              break;
            }
            const int nid = out_m++;
            out_tok[nid] = ft;
            out_parent[nid] = static_cast<int8_t>(cur);
            out_gs[nid] = ngs;
            out_is_stop[nid] = is_stop(ft);
            cur = nid;
            cur_gs = ngs;
            ++added;
            if (out_is_stop[nid]) { stop = true; break; }
          }
          if (stop || added == 0) break;
          continue;
        }
        const int32_t single = gram.unique_allowed_token(cur_gs);
        if (single >= 0 && single < gv && !(hard_lg && lg_mask_.is_banned(single))) {
          uint64_t ngs = 0;
          try {
            ngs = gram.advance(cur_gs, single);
          } catch (const std::exception&) {
            break;
          }
          const int nid = out_m++;
          out_tok[nid] = single;
          out_parent[nid] = static_cast<int8_t>(cur);
          out_gs[nid] = ngs;
          out_is_stop[nid] = is_stop(single);
          cur = nid;
          cur_gs = ngs;
          if (out_is_stop[nid]) break;
          continue;
        }
        break;
      }

      bool still_tree = false;
      for (int i = 1; i < out_m; ++i) {
        if (out_parent[i] != static_cast<int8_t>(i - 1)) {
          still_tree = true;
          break;
        }
      }
      if (!still_tree) {
        tree.init_linear(out_tok, out_m);
      } else {
        tree.M = out_m;
        tree.is_tree = true;
        for (int i = 0; i < out_m; ++i) {
          tree.tok[i] = out_tok[i];
          tree.parent[i] = out_parent[i];
        }
        tree.finalize_masks();
      }
      cur_dspark_drafts = std::min(cur_dspark_drafts, std::max(0, out_m - 1));
      return;
    }

    uint64_t gs = 0;
    try {
      gs = gram.advance(base_st.grammar_state, tree.tok[0]);
    } catch (const std::exception&) {
      return;
    }

    int32_t g_ids[ds41::Config::kMaxSpecWindow] = {};
    g_ids[0] = tree.tok[0];
    int g_len = 1;
    bool dspark_chain_valid = true;

    while (g_len < eff_cap) {
      if (dspark_chain_valid && g_len < tree.M) {
        const int32_t cand = tree.tok[g_len];
        if (cand >= 0 && cand < gv && !(hard_lg && lg_mask_.is_banned(cand)) &&
            gram.is_allowed(gs, cand)) {
          g_ids[g_len++] = cand;
          if (is_stop(cand)) break;
          try {
            gs = gram.advance(gs, cand);
          } catch (const std::exception&) {
            break;
          }
          continue;
        }
        dspark_chain_valid = false;
      }

      // O(1) DFA Jump-Forward for mandatory literal spans (JSON keys, punctuation, boilerplate).
      const auto jf = gram.forced_tokens(gs, eff_cap - g_len);
      if (!jf.empty()) {
        int added = 0;
        bool stop = false;
        for (int32_t ft : jf) {
          if (g_len >= eff_cap) { stop = true; break; }
          if (ft < 0 || ft >= gv || (hard_lg && lg_mask_.is_banned(ft)) ||
              !gram.is_allowed(gs, ft)) {
            stop = true;
            break;
          }
          g_ids[g_len++] = ft;
          ++added;
          if (is_stop(ft)) { stop = true; break; }
          try {
            gs = gram.advance(gs, ft);
          } catch (const std::exception&) {
            stop = true;
            break;
          }
        }
        if (stop || added == 0) break;
        continue;
      }

      // Single-allowed-token probe (populates grammar mask cache reused immediately by GPU verify).
      const int32_t single = gram.unique_allowed_token(gs);
      if (single >= 0 && single < gv && !(hard_lg && lg_mask_.is_banned(single))) {
        g_ids[g_len++] = single;
        if (is_stop(single)) break;
        try {
          gs = gram.advance(gs, single);
        } catch (const std::exception&) {
          break;
        }
        continue;
      }
      break;
    }

    tree.init_linear(g_ids, g_len);
    cur_dspark_drafts = std::min(cur_dspark_drafts, std::max(0, g_len - 1));
  }

  // Zero-copy greedy argmax over raw host logits with optional grammar 32-bit bitset and/or lang-guard mask.
  spec::Dist fast_greedy_argmax_unshaped(const float* row, int32_t V, const spec::SamplerConfig& cfg,
                                         const spec::SamplerState& st, int32_t eff_lg_code) {
    const bool hard_lg = (eff_lg_code != 0) && spec::decode_lang_guard_hard(eff_lg_code) && !lg_mask_.empty();
    const float soft_pen =
        (eff_lg_code != 0 && lg_mask_.has_en_soft()) ? spec::decode_lang_guard_en_soft(eff_lg_code) : 0.0f;
    const bool has_soft = (soft_pen > 0.0f);

    auto scan_unmasked_with_lg = [&]() -> int32_t {
      int32_t best = -1;
      float best_v = -std::numeric_limits<float>::infinity();
      const size_t n_words = static_cast<size_t>((V + 31) / 32);
      for (size_t w = 0; w < n_words; ++w) {
        const uint32_t ban_w = (hard_lg && w < lg_mask_.ban_bits.size()) ? lg_mask_.ban_bits[w] : 0u;
        if (ban_w == 0xffffffffu) continue;
        const uint32_t soft_w = (has_soft && w < lg_mask_.en_soft_bits.size()) ? lg_mask_.en_soft_bits[w] : 0u;
        const int32_t base = static_cast<int32_t>(w << 5);
        const int32_t lim = std::min<int32_t>(V - base, 32);
        if (ban_w == 0u && soft_w == 0u) {
          for (int32_t b = 0; b < lim; ++b) {
            const float zt = row[base + b];
            if (std::isfinite(zt) && (best < 0 || zt > best_v)) {
              best = base + b;
              best_v = zt;
            }
          }
        } else {
          uint32_t allow = ~ban_w;
          while (allow != 0u) {
            const unsigned bit = static_cast<unsigned>(std::countr_zero(allow));
            allow &= (allow - 1u);
            if (static_cast<int32_t>(bit) >= lim) break;
            const int32_t t = base + static_cast<int32_t>(bit);
            float zt = row[t];
            if (!std::isfinite(zt)) continue;
            if ((soft_w >> bit) & 1u) zt -= soft_pen;
            if (best < 0 || zt > best_v) {
              best = t;
              best_v = zt;
            }
          }
        }
      }
      return best;
    };

    if (cfg.grammar != nullptr) {
      // O(1) forced-token shortcut when the grammar allows exactly 1 token (common on JSON keys/punctuation).
      if (cfg.grammar->vocab_size() == V) {
        const int32_t single = cfg.grammar->unique_allowed_token(st.grammar_state);
        if (single >= 0 && single < V && std::isfinite(row[single]) && !(hard_lg && lg_mask_.is_banned(single))) {
          return spec::point_mass(single);
        }
      }

      const size_t n_words = static_cast<size_t>((V + 31) / 32);
      if (host_gram_bits_.size() < n_words) host_gram_bits_.resize(n_words, 0u);
      const int32_t m_sz = cfg.grammar->allowed_bits32(st.grammar_state, V, host_gram_bits_.data(), n_words);
      bool padded_tail_masked = (m_sz > 0 && m_sz < V);
      if (padded_tail_masked) {
        for (int32_t t = m_sz; t < V; ++t) {
          if (std::isfinite(row[t]) && !(hard_lg && lg_mask_.is_banned(t))) {
            padded_tail_masked = false;
            break;
          }
        }
      }
      if (m_sz != V && !padded_tail_masked) {
        fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", m_sz, V);
      }

      const int32_t eff_lim = std::min(m_sz, V);
      const size_t w_lim = static_cast<size_t>((eff_lim + 31) / 32);
      int32_t best = -1;
      float best_v = -std::numeric_limits<float>::infinity();
      for (size_t w = 0; w < w_lim; ++w) {
        uint32_t mask = host_gram_bits_[w];
        if (hard_lg && w < lg_mask_.ban_bits.size()) mask &= ~lg_mask_.ban_bits[w];
        if (mask == 0u) continue;
        const uint32_t soft_w = (has_soft && w < lg_mask_.en_soft_bits.size()) ? lg_mask_.en_soft_bits[w] : 0u;
        const int32_t base = static_cast<int32_t>(w << 5);
        while (mask != 0u) {
          const unsigned bit = static_cast<unsigned>(std::countr_zero(mask));
          mask &= (mask - 1u);
          const int32_t t = base + static_cast<int32_t>(bit);
          if (t >= eff_lim) break;
          float zt = row[t];
          if (!std::isfinite(zt)) continue;
          if ((soft_w >> bit) & 1u) zt -= soft_pen;
          if (best < 0 || zt > best_v) {
            best = t;
            best_v = zt;
          }
        }
      }
      if (best >= 0) return spec::point_mass(best);

      static const bool strict_grammar = [] {
        const char* s = std::getenv("VX_STRICT_GRAMMAR_MASK");
        return !s || !*s || std::atoi(s) != 0;
      }();
      if (strict_grammar || cfg.strict_grammar_on_premasked) {
        fail_request(-1, "sampler: every token is masked");
      }
      const int32_t fb = scan_unmasked_with_lg();
      if (fb < 0) fail_request(-1, "sampler: every token is masked");
      std::fprintf(stderr,
                   "vx: warning: grammar mask rejected all finite tokens at history len %zu; falling back to unmasked logits for this step\n",
                   st.size());
      return spec::point_mass(fb);
    }

    const int32_t best = scan_unmasked_with_lg();
    if (best < 0) fail_request(-1, "sampler: every token is masked");
    return spec::point_mass(best);
  }

  // O(V) top-p / min-p / top-k softmax over persistent scratch buffers (eliminates O(V log V) full-vocab sort
  // over 129,280 logits while remaining bit-exact with spec::truncate_softmax).
  spec::Dist fast_truncate_softmax(const std::vector<float>& z, const spec::SamplerConfig& cfg) {
    const int32_t n = static_cast<int32_t>(z.size());
    if (!std::isfinite(cfg.temperature)) {
      fail_request(-1, "sampler: temperature {} must be finite", cfg.temperature);
    }
    if (cfg.greedy()) {
      int32_t best = -1;
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (std::isfinite(zt) && (best < 0 || zt > z[static_cast<size_t>(best)])) best = t;
      }
      if (best < 0) fail_request(-1, "sampler: every token is masked");
      return spec::point_mass(best);
    }
    if (!std::isfinite(cfg.top_p) || cfg.top_p < 0.f || cfg.top_p > 1.f) {
      fail_request(-1, "sampler: top_p {} out of range [0, 1]", cfg.top_p);
    }
    if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.f || cfg.min_p > 1.f) {
      fail_request(-1, "sampler: min_p {} out of range [0, 1]", cfg.min_p);
    }
    if (!std::isfinite(cfg.top_nsigma) || cfg.top_nsigma < 0.f) {
      fail_request(-1, "sampler: top_nsigma {} must be finite and >= 0", cfg.top_nsigma);
    }
    if (!std::isfinite(cfg.xtc_probability) || cfg.xtc_probability < 0.f || cfg.xtc_probability > 1.f) {
      fail_request(-1, "sampler: xtc_probability {} out of range [0, 1]", cfg.xtc_probability);
    }
    if (cfg.xtc_probability > 0.f &&
        (!std::isfinite(cfg.xtc_threshold) || cfg.xtc_threshold <= 0.f || cfg.xtc_threshold > 0.5f)) {
      fail_request(-1, "sampler: xtc_threshold {} out of range (0, 0.5]", cfg.xtc_threshold);
    }

    // Fast O(V) min-p-only path (no top_p, no top_k, no top_nsigma, no xtc): single pass, zero sort, zero O(V) scratch.
    if (cfg.top_nsigma <= 0.f && cfg.xtc_probability <= 0.f && cfg.top_k <= 0 && cfg.top_p >= 1.f && cfg.min_p > 0.f) {
      const float inv_t = 1.f / cfg.temperature;
      float mx = -std::numeric_limits<float>::infinity();
      size_t n_fin = 0u;
      if (std::isfinite(inv_t)) {
        for (int32_t t = 0; t < n; ++t) {
          const float zt = z[static_cast<size_t>(t)];
          if (std::isfinite(zt)) {
            ++n_fin;
            const float v = zt * inv_t;
            if (v > mx) mx = v;
          }
        }
      } else {
        for (int32_t t = 0; t < n; ++t)
          if (std::isfinite(z[static_cast<size_t>(t)])) ++n_fin;
      }
      if (n_fin == 0u) fail_request(-1, "sampler: every token is masked");
      const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
      float raw_mx = -std::numeric_limits<float>::infinity();
      if (scaled_inf) {
        for (int32_t t = 0; t < n; ++t) {
          const float zt = z[static_cast<size_t>(t)];
          if (std::isfinite(zt) && zt > raw_mx) raw_mx = zt;
        }
      }
      const double min_thr = static_cast<double>(cfg.min_p);  // emax == exp(0) == 1.0
      const float del_cut = static_cast<float>(std::log(min_thr)) - 1e-4f;
      spec::Dist d;
      double ks = 0.0;
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (!std::isfinite(zt)) continue;
        float del;
        if (scaled_inf) {
          const float diff = zt - raw_mx;
          del = (diff == 0.f) ? 0.f : diff * inv_t;
          if (std::isnan(del)) del = -std::numeric_limits<float>::infinity();
        } else {
          del = zt * inv_t - mx;
          if (std::isnan(del)) del = -std::numeric_limits<float>::infinity();
        }
        if (del == 0.f) del = 0.f;
        if (del < del_cut) continue;
        const double ev = (del < -745.2f) ? 0.0 : std::exp(static_cast<double>(del));
        if (ev >= min_thr) {
          d.tok.push_back(t);
          d.p.push_back(ev);
          ks += ev;
        }
      }
      if (ks > 0.0) {
        for (double& pv : d.p) pv /= ks;
        return d;
      }
      return spec::truncate_softmax(z, cfg);
    }

    // Fast O(V) top-p nucleus path (top_k == 0, top_p < 1): single scan with a K=256 min-heap.
    // Replaces O(V log V) sort over 129,280 logits with sorting <= 256 elements (~4000x faster sorting,
    // 0 per-step O(V) heap allocations), falling back to exact spec::truncate_softmax only if nucleus > 256 tokens.
    if (cfg.top_nsigma <= 0.f && cfg.xtc_probability <= 0.f && cfg.top_k <= 0 && cfg.top_p < 1.f) {
      const float inv_t = 1.f / cfg.temperature;
      float mx = -std::numeric_limits<float>::infinity();
      size_t n_fin = 0u;
      if (std::isfinite(inv_t)) {
        for (int32_t t = 0; t < n; ++t) {
          const float zt = z[static_cast<size_t>(t)];
          if (std::isfinite(zt)) {
            ++n_fin;
            const float v = zt * inv_t;
            if (v > mx) mx = v;
          }
        }
      } else {
        for (int32_t t = 0; t < n; ++t)
          if (std::isfinite(z[static_cast<size_t>(t)])) ++n_fin;
      }
      if (n_fin == 0u) fail_request(-1, "sampler: every token is masked");
      const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
      float raw_mx = -std::numeric_limits<float>::infinity();
      if (scaled_inf) {
        for (int32_t t = 0; t < n; ++t) {
          const float zt = z[static_cast<size_t>(t)];
          if (std::isfinite(zt) && zt > raw_mx) raw_mx = zt;
        }
      }
      auto calc_del = [&](float zt) -> float {
        float del;
        if (scaled_inf) {
          const float diff = zt - raw_mx;
          del = (diff == 0.f) ? 0.f : diff * inv_t;
          if (std::isnan(del)) del = -std::numeric_limits<float>::infinity();
        } else {
          del = zt * inv_t - mx;
          if (std::isnan(del)) del = -std::numeric_limits<float>::infinity();
        }
        return del == 0.f ? 0.f : del;
      };
      auto is_worse = [](const TopCand& a, const TopCand& b) {
        return a.del < b.del || (a.del == b.del && a.tok > b.tok);
      };

      constexpr size_t kProbeK = 256u;
      const size_t K = std::min(kProbeK, n_fin);
      host_top_heap_.clear();
      if (host_top_heap_.capacity() < K) host_top_heap_.reserve(K);
      auto sift_down = [&](size_t i) {
        const size_t sz = host_top_heap_.size();
        while (true) {
          const size_t l = 2u * i + 1u;
          if (l >= sz) break;
          size_t w = l;
          if (l + 1u < sz && is_worse(host_top_heap_[l + 1u], host_top_heap_[l])) w = l + 1u;
          if (!is_worse(host_top_heap_[w], host_top_heap_[i])) break;
          std::swap(host_top_heap_[i], host_top_heap_[w]);
          i = w;
        }
      };

      double s = 0.0;
      bool heap_built = false;
      for (int32_t t = 0; t < n; ++t) {
        const float zt = z[static_cast<size_t>(t)];
        if (!std::isfinite(zt)) continue;
        const float del = calc_del(zt);
        // exp(-55) * 129280 < 2e-19 << 0.5 * ULP(1.0), so skipping exp for del < -55 is 0-ULP exact on s >= 1.0.
        const double ev = (del < -55.0f) ? 0.0 : std::exp(static_cast<double>(del));
        s += ev;
        if (!heap_built) {
          host_top_heap_.push_back({del, t, ev});
          if (host_top_heap_.size() == K) {
            for (size_t i = K / 2u; i-- > 0;) sift_down(i);
            heap_built = true;
          }
        } else if (del > host_top_heap_[0].del || (del == host_top_heap_[0].del && t < host_top_heap_[0].tok)) {
          host_top_heap_[0] = {del, t, ev};
          sift_down(0);
        }
      }

      // Rank-sort <= 256 candidates (descending del, ties: ascending tok) and check exact nucleus prefix.
      std::sort(host_top_heap_.begin(), host_top_heap_.end(), [](const TopCand& a, const TopCand& b) {
        return a.del > b.del || (a.del == b.del && a.tok < b.tok);
      });
      const double thr = static_cast<double>(cfg.top_p) * s;
      double cum = 0.0;
      size_t keep_n = 0u;
      bool reached = false;
      for (size_t j = 0; j < host_top_heap_.size(); ++j) {
        cum += host_top_heap_[j].ev;
        keep_n = j + 1u;
        if (cum >= thr) {
          reached = true;
          break;
        }
      }
      if (reached || K == n_fin) {
        const int32_t best_tok = host_top_heap_[0].tok;
        host_top_heap_.resize(keep_n);
        if (cfg.min_p > 0.f) {
          const double min_thr = static_cast<double>(cfg.min_p) * host_top_heap_[0].ev;
          std::erase_if(host_top_heap_, [&](const TopCand& c) { return c.ev < min_thr; });
        }
        std::sort(host_top_heap_.begin(), host_top_heap_.end(),
                  [](const TopCand& a, const TopCand& b) { return a.tok < b.tok; });
        double ks = 0.0;
        for (const auto& c : host_top_heap_) ks += c.ev;
        if (!(ks > 0.0)) return spec::point_mass(best_tok);
        spec::Dist d;
        d.tok.reserve(host_top_heap_.size());
        d.p.reserve(host_top_heap_.size());
        for (const auto& c : host_top_heap_) {
          d.tok.push_back(c.tok);
          d.p.push_back(c.ev / ks);
        }
        return d;
      }
    }

    // Delegates top_k > 0 (v0.4.1 O(V) min-heap fast path), pure temperature, top_nsigma, xtc, and ultra-flat top_p.
    return spec::truncate_softmax(z, cfg);
  }

  spec::Dist fast_make_dist(const float* row, int32_t V, const spec::SamplerConfig& cfg,
                            const spec::SamplerState& st, int32_t eff_lg_code) {
    if (cfg.greedy() && !has_shaping_penalties(cfg)) {
      return fast_greedy_argmax_unshaped(row, V, cfg, st, eff_lg_code);
    }
    host_z_buf_.assign(row, row + V);
    if (eff_lg_code != 0) spec::apply_lang_guard_logits(host_z_buf_, lg_mask_, eff_lg_code);
    spec::apply_mask_and_penalties(host_z_buf_, cfg, st);
    return fast_truncate_softmax(host_z_buf_, cfg);
  }

  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  mutable std::mutex vision_mu_;
  kern::Selection sel_;
  int32_t image_token_id_ = ds41::Config::kImageTokenId;
  bool strict_lossless_ = false;
  bool adaptive_relax_on_ = false;
  uint64_t model_identity_hash_ = 0;
  uint64_t engram_identity_hash_ = 0;
  uint64_t dspark_identity_hash_ = 0;
  float route_tau_ = 0.0f;
  int pf_far_topk_ = 0;
  int pf_far_near_ = 4096;
  int tail_skip_ = 0;
  bool tail_skip_renorm_ = true;
  bool w2_q8_ = false;
  bool ced_min_ = true;
  int smart_vram_nv3_pct_ = 0;
  ds41::Ds41StagePipeline pipeline_;
  ds41::kern::GpuSamplerWorkspace gpu_sampler_;
  BackendInfo info_;
  BackendStats st_;
  int max_slots_ = 1;
  int max_ctx_ = 8192;
  int max_chunk_ = 512;
  int dspark_b_ = ds41::Config::kDsparkBlockSize;
  int dspark_adapt_b_ = 7;  // M = 1 + 7 = 8: exact 1 Volta mma.m8n8k4 tile (avoids M=9 2x tile cliff!)
  int dspark_min_draft_ = 3;
  float dspark_min_conf_ = 0.10f;
  bool dspark_legacy_prune_explicit_ = false;
  spec::OffloadSpecConfig offload_spec_cfg_{};
  bool suffix_draft_on_ = true;
  bool grammar_jump_on_ = true;
  bool gpu_sampler_enabled_ = true;
  bool dspark_greedy_draft_ = true;
  bool tree_prune_on_ = true;
  float* h_fb_row_pin_ = nullptr;
  std::vector<float> h_fb_row_vec_;
  spec::LangGuardMode lg_mode_ = spec::LangGuardMode::Off;
  spec::KoEnPenaltyConfig ko_en_cfg_;
  spec::LangGuardMask lg_mask_;
  std::vector<uint32_t> lg_allow_hard_bits_;
  std::vector<uint32_t> lg_allow_soft_bits_;
  std::shared_ptr<const spec::ProseTable> prose_tab_;
  std::vector<SlotState> slots_;
  int resident_kv_slots_ = 1;
  int hw_slot_owner_[ds41::Config::kMaxSpecWindow] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dspark_owner_slot_ = -1;
  uint64_t lru_clock_ = 0;
  uint64_t seen_kv_global_reset_epoch_ = 0;
  std::unordered_map<SnapshotId, StoredSnap> snapshots_;
  SnapshotId next_snap_id_ = 1;
  std::unordered_map<PrefixId, StoredSnap> prefixes_;
  PrefixId next_prefix_id_ = 1;
  std::vector<float> host_z_buf_;
  std::vector<uint32_t> host_gram_bits_;
  std::vector<uint32_t> gpu_gram_bits_;
  std::vector<TopCand> host_top_heap_;
};

}  // namespace

std::unique_ptr<Backend> make_ds41_backend(
    const std::string& model_path,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes) {
  ds41::ResolvedDs41Paths rp{};
  std::string rerr;
  if (ds41::resolve_deepseek_v41_paths(platform::utf8_path(model_path), &rp, &rerr) &&
      rp.format == ds41::SourceFormat::Fitq2) {
    return ds41::make_ds41_fitq2_backend(rp, eos_tokens, opt, notes);
  }
  return std::make_unique<Ds41Backend>(model_path, eos_tokens, opt, notes);
}

}  // namespace vx::serve
