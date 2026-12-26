#include "vision/vision_model.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace vx::vision {

namespace {

std::atomic<CudaVisionForwardFn> g_cuda_vision_fn{nullptr};

// IEEE-754 float32 -> float16 (round-to-nearest-even) for compact host weight storage.
inline uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);  // qNaN
    return static_cast<uint16_t>(sign | 0x7C00u);                 // Inf
  }
  const int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - new_exp);
    if ((mant & 0x1000u) != 0 && ((mant & 0x2FFFu) != 0 || (mant & 0x2000u) != 0)) mant += 0x2000u;
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  const uint32_t round_bit = 0x1000u;
  if ((mant & round_bit) != 0 && ((mant & 0x0FFFu) != 0 || (mant & 0x2000u) != 0)) {
    mant += 0x2000u;
    if (mant & 0x800000u) {
      mant = 0;
      if (new_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13));
}

std::vector<float> load_tensor_f32(const gguf::ModelFiles& mf, std::string_view name, uint64_t expected_elems) {
  const auto* ti = mf.tensor(name);
  if (!ti) fail("vision: missing required tensor '{}'", name);
  if (expected_elems > 0 && ti->n_elems != expected_elems) {
    fail("vision: tensor '{}' has {} elements, expected {}", name, ti->n_elems, expected_elems);
  }
  const uint8_t* raw = mf.tensor_data(*ti);
  std::vector<float> out(static_cast<size_t>(ti->n_elems));
  if (ti->type == static_cast<uint32_t>(GgmlType::F32)) {
    std::memcpy(out.data(), raw, out.size() * sizeof(float));
  } else if (quant::dequant_supported(ti->type)) {
    quant::dequant_row(ti->type, raw, out.data(), static_cast<int64_t>(ti->n_elems));
  } else {
    fail("vision: unsupported GGUF dtype {} on tensor '{}'", ti->type, name);
  }
  return out;
}

std::vector<uint16_t> load_tensor_f16(const gguf::ModelFiles& mf, std::string_view name, uint64_t expected_elems) {
  const auto* ti = mf.tensor(name);
  if (!ti) fail("vision: missing required tensor '{}'", name);
  if (expected_elems > 0 && ti->n_elems != expected_elems) {
    fail("vision: tensor '{}' has {} elements, expected {}", name, ti->n_elems, expected_elems);
  }
  const uint8_t* raw = mf.tensor_data(*ti);
  std::vector<uint16_t> out(static_cast<size_t>(ti->n_elems));
  if (ti->type == static_cast<uint32_t>(GgmlType::F16)) {
    std::memcpy(out.data(), raw, out.size() * sizeof(uint16_t));
    return out;
  }
  std::vector<float> tmp = load_tensor_f32(mf, name, expected_elems);
  for (size_t i = 0; i < tmp.size(); ++i) out[i] = f32_to_f16(tmp[i]);
  return out;
}

int kv_int(const gguf::ModelFiles& mf, std::string_view key, int def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  if (v->is_int()) return static_cast<int>(v->as_int());
  return static_cast<int>(v->as_float());
}

float kv_float(const gguf::ModelFiles& mf, std::string_view key, float def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  return static_cast<float>(v->as_float());
}

bool kv_bool(const gguf::ModelFiles& mf, std::string_view key, bool def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  return v->as_int() != 0;
}

inline float gelu_pytorch_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_erf(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

void quantize_f32_to_int8row(const float* src, int M, int K,
                             std::vector<uint8_t>& out_q, std::vector<float>& out_s) {
  out_q.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
  out_s.resize(static_cast<size_t>(M));
  for (int r = 0; r < M; ++r) {
    const float* row = src + static_cast<size_t>(r) * static_cast<size_t>(K);
    float amax = 0.0f;
    for (int c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
    const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_s[static_cast<size_t>(r)] = s;
    uint8_t* dst = out_q.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
    for (int c = 0; c < K; ++c) {
      const int q = std::clamp(static_cast<int>(std::lrintf(row[c] * inv_s)) + 128, 0, 255);
      dst[c] = static_cast<uint8_t>(q);
    }
  }
}

void quantize_f32_to_q4_0(const float* src, int M, int K, std::vector<uint8_t>& out_q4) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  if ((total & 31u) != 0) fail("vision: Q4_0 requires element count divisible by 32 (got {}x{})", M, K);
  const size_t n_blks = total / 32u;
  out_q4.resize(n_blks * 18u);
  for (size_t b = 0; b < n_blks; ++b) {
    const float* x = src + b * 32u;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 7.0f;
    const uint16_t d_bits = f32_to_f16(d);
    const float d_eff = quant::f16_to_f32(d_bits);
    const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    uint8_t* dst = out_q4.data() + b * 18u;
    dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
    dst[1] = static_cast<uint8_t>(d_bits >> 8);
    for (int i = 0; i < 16; ++i) {
      const int q0 = std::clamp(static_cast<int>(std::lrintf(x[i] * inv_d)) + 8, 0, 15);
      const int q1 = std::clamp(static_cast<int>(std::lrintf(x[16 + i] * inv_d)) + 8, 0, 15);
      dst[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void dequant_matrix_to_f32(VisionWeightQuant wq,
                           const uint16_t* w_f16, const uint8_t* w_q, const float* w_s,
                           int M, int K, std::vector<float>& out) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  out.resize(total);
  if (wq == VisionWeightQuant::FP16) {
    for (size_t i = 0; i < total; ++i) out[i] = quant::f16_to_f32(w_f16[i]);
    return;
  }
  if (wq == VisionWeightQuant::Int8Row) {
    for (int r = 0; r < M; ++r) {
      const float s = w_s[r];
      const uint8_t* q = w_q + static_cast<size_t>(r) * static_cast<size_t>(K);
      float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
      for (int c = 0; c < K; ++c) dst[c] = s * (static_cast<float>(q[c]) - 128.0f);
    }
    return;
  }
  if (wq == VisionWeightQuant::Q4_0) {
    const size_t n_blks = total / 32u;
    for (size_t b = 0; b < n_blks; ++b) {
      const uint8_t* p = w_q + b * 18u;
      const uint16_t d_bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
      const float d = quant::f16_to_f32(d_bits);
      float* dst = out.data() + b * 32u;
      for (int i = 0; i < 16; ++i) {
        const uint8_t byte = p[2 + i];
        dst[i] = (static_cast<float>(byte & 0x0Fu) - 8.0f) * d;
        dst[16 + i] = (static_cast<float>(byte >> 4) - 8.0f) * d;
      }
    }
    return;
  }
  fail("vision: unsupported weight_quant");
}

void parallel_for_rows(int n_rows, const std::function<void(int, int)>& fn) {
  if (n_rows <= 0) return;
  const unsigned hw = std::thread::hardware_concurrency();
  const int nt = std::clamp(static_cast<int>(hw > 0 ? hw : 4u), 1, std::min(16, n_rows));
  if (nt <= 1 || n_rows < 8) {
    fn(0, n_rows);
    return;
  }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt - 1));
  const int step = (n_rows + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int r0 = t * step;
    const int r1 = std::min(n_rows, r0 + step);
    if (r0 < r1) ths.emplace_back([&, r0, r1] { fn(r0, r1); });
  }
  fn(0, std::min(n_rows, step));
  for (auto& th : ths) th.join();
}

void cpu_linear_quant(const float* x, VisionWeightQuant wq,
                      const uint16_t* w_f16, const uint8_t* w_q, const float* w_s,
                      const float* bias, int N, int K, int M, float* y) {
  std::vector<float> wf;
  dequant_matrix_to_f32(wq, w_f16, w_q, w_s, M, K, wf);
  parallel_for_rows(N, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(K);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(M);
      for (int m = 0; m < M; ++m) {
        const float* wm = wf.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        int k = 0;
        for (; k + 3 < K; k += 4) {
          acc0 += xr[k + 0] * wm[k + 0];
          acc1 += xr[k + 1] * wm[k + 1];
          acc2 += xr[k + 2] * wm[k + 2];
          acc3 += xr[k + 3] * wm[k + 3];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; k < K; ++k) sum += xr[k] * wm[k];
        yr[m] = sum + (bias ? bias[m] : 0.f);
      }
    }
  });
}

void cpu_linear_f16w(const float* x, const uint16_t* w_f16, const float* bias,
                     int N, int K, int M, float* y) {
  cpu_linear_quant(x, VisionWeightQuant::FP16, w_f16, nullptr, nullptr, bias, N, K, M, y);
}

void cpu_layernorm(const float* x, const float* w, const float* b,
                   int N, int H, float eps, float* y) {
  parallel_for_rows(N, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(H);
      double mean = 0.0;
      for (int i = 0; i < H; ++i) mean += static_cast<double>(xr[i]);
      mean /= static_cast<double>(H);
      double var = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(xr[i]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(H);
      const float inv = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
      const float mf = static_cast<float>(mean);
      for (int i = 0; i < H; ++i) {
        yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
      }
    }
  });
}

int64_t resolve_max_pixels(int64_t override_val, int64_t default_val, int64_t min_pixels, bool explicit_default) {
  const int64_t lo = std::clamp<int64_t>(min_pixels, 256, 65536);
  int64_t mp = override_val > 0 ? override_val : default_val;
  if (override_val <= 0 && !explicit_default) {
    if (const auto env = platform::env_utf8("VX_VISION_MAX_PIXELS"); env && !env->empty()) {
      const long long v = std::atoll(env->c_str());
      if (v >= 65536 && v <= 16777216) mp = static_cast<int64_t>(v);
    }
  }
  return std::clamp<int64_t>(mp, lo, 16777216);
}

void cpu_rmsnorm(const float* x, const float* w_opt, int N, int H, float eps, float* y) {
  parallel_for_rows(N, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(H);
      double sq = 0.0;
      for (int i = 0; i < H; ++i) sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
      const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps)));
      for (int i = 0; i < H; ++i) yr[i] = xr[i] * inv * (w_opt ? w_opt[i] : 1.0f);
    }
  });
}

bool is_gemma4_vision_gguf(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) return false;
  if (const auto* a = mf.kv("general.architecture"); a && a->as_string() == "gemma4_vision") return true;
  if (const auto* pt = mf.kv("clip.projector_type"); pt && pt->as_string().find("gemma4") != std::string::npos) return true;
  if (mf.tensor("v.patch_embd.weight") &&
      (mf.tensor("mm.projection.weight") || mf.tensor("mm.input_projection.weight")) &&
      !mf.tensor("mm.0.weight")) {
    return true;
  }
  return false;
}

bool is_mistral5_vision_fitq(const gguf::ModelFiles& mf) {
  if (!mf.is_fitq() || !mf.fitq()) return false;
  const auto& ff = *mf.fitq();
  return ff.find("vision_encoder.patch_conv.weight") != nullptr &&
         ff.find("vision_language_adapter.w_in.weight") != nullptr &&
         ff.find("vision_language_adapter.w_out.weight") != nullptr;
}

bool is_mistral5_vision_gguf(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) return false;
  if (const auto* pt = mf.kv("clip.projector_type")) {
    const std::string s = pt->as_string();
    if (s.find("pixtral") != std::string::npos || s.find("mistral3") != std::string::npos ||
        s.find("nemochonk") != std::string::npos) {
      return mf.tensor("v.patch_embd.weight") != nullptr;
    }
  }
  return mf.tensor("v.patch_embd.weight") != nullptr && mf.tensor("mm.patch_merger.weight") != nullptr;
}

std::vector<float> load_fitq_record_f32(const fitq::FitqFile& ff, const std::string& name, uint64_t expected_elems) {
  const auto* rec = ff.find(name);
  if (!rec) fail("vision(fitq): missing required tensor '{}'", name);
  std::vector<float> out;
  if (rec->kind == fitq::StorageKind::Exact) {
    fitq::decode_exact_f32(ff, *rec, out);
  } else if (rec->kind == fitq::StorageKind::Int8Row) {
    if (rec->shape.size() != 2) fail("vision(fitq): int8row '{}' must be 2D", name);
    const int64_t rows = rec->shape[0];
    const int64_t cols = rec->shape[1];
    out.resize(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
      fitq::decode_int8row_row_f32(ff, *rec, r, out.data() + static_cast<size_t>(r * cols));
    }
  } else {
    fail("vision(fitq): unsupported storage kind '{}' on tensor '{}'", fitq::storage_kind_name(rec->kind), name);
  }
  if (expected_elems > 0 && out.size() != expected_elems) {
    fail("vision(fitq): tensor '{}' has {} elements, expected {}", name, out.size(), expected_elems);
  }
  return out;
}

void load_fitq_linear_quant(const fitq::FitqFile& ff, const std::string& name, int M, int K,
                            VisionWeightQuant wq,
                            std::vector<uint16_t>& dst_f16,
                            std::vector<uint8_t>& dst_q,
                            std::vector<float>& dst_s) {
  const auto* rec = ff.find(name);
  if (!rec) fail("vision(fitq): missing required linear tensor '{}'", name);
  if (rec->shape.size() != 2 || rec->shape[0] != M || rec->shape[1] != K) {
    fail("vision(fitq): linear '{}' shape mismatch (expected [{}x{}])", name, M, K);
  }
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (wq == VisionWeightQuant::Int8Row && rec->kind == fitq::StorageKind::Int8Row) {
    // Zero-dequant direct copy from FITQ 1.0 int8row (offset-128 u8 + fp16 per-row scale -> fp32 per-row scale).
    const size_t q_off = dst_q.size();
    const size_t s_off = dst_s.size();
    dst_q.resize(q_off + total);
    dst_s.resize(s_off + static_cast<size_t>(M));
    std::memcpy(dst_q.data() + q_off, ff.part_data(rec->u8), total);
    const uint8_t* sp = ff.part_data(rec->scale);
    for (int r = 0; r < M; ++r) {
      const uint16_t bits = static_cast<uint16_t>(sp[2 * r]) | (static_cast<uint16_t>(sp[2 * r + 1]) << 8);
      dst_s[s_off + static_cast<size_t>(r)] = fitq::f16_bits_to_f32(bits);
    }
    return;
  }
  const std::vector<float> f32 = load_fitq_record_f32(ff, name, total);
  if (wq == VisionWeightQuant::FP16) {
    const size_t off = dst_f16.size();
    dst_f16.resize(off + total);
    for (size_t i = 0; i < total; ++i) dst_f16[off + i] = f32_to_f16(f32[i]);
  } else if (wq == VisionWeightQuant::Int8Row) {
    std::vector<uint8_t> tmp_q;
    std::vector<float> tmp_s;
    quantize_f32_to_int8row(f32.data(), M, K, tmp_q, tmp_s);
    dst_q.insert(dst_q.end(), tmp_q.begin(), tmp_q.end());
    dst_s.insert(dst_s.end(), tmp_s.begin(), tmp_s.end());
  } else if (wq == VisionWeightQuant::Q4_0) {
    std::vector<uint8_t> tmp_q4;
    quantize_f32_to_q4_0(f32.data(), M, K, tmp_q4);
    dst_q.insert(dst_q.end(), tmp_q4.begin(), tmp_q4.end());
  }
}

void load_gguf_linear_quant(const gguf::ModelFiles& mf, std::initializer_list<std::string> names, int M, int K,
                            VisionWeightQuant wq,
                            std::vector<uint16_t>& dst_f16,
                            std::vector<uint8_t>& dst_q,
                            std::vector<float>& dst_s) {
  const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(K);
  std::string found;
  for (const auto& n : names) {
    if (mf.tensor(n)) { found = n; break; }
  }
  if (found.empty()) fail("vision(gguf): missing required linear tensor '{}'", *names.begin());
  if (wq == VisionWeightQuant::FP16) {
    auto tmp = load_tensor_f16(mf, found, total);
    dst_f16.insert(dst_f16.end(), tmp.begin(), tmp.end());
    return;
  }
  const auto f32 = load_tensor_f32(mf, found, total);
  if (wq == VisionWeightQuant::Int8Row) {
    std::vector<uint8_t> tmp_q;
    std::vector<float> tmp_s;
    quantize_f32_to_int8row(f32.data(), M, K, tmp_q, tmp_s);
    dst_q.insert(dst_q.end(), tmp_q.begin(), tmp_q.end());
    dst_s.insert(dst_s.end(), tmp_s.begin(), tmp_s.end());
  } else if (wq == VisionWeightQuant::Q4_0) {
    std::vector<uint8_t> tmp_q4;
    quantize_f32_to_q4_0(f32.data(), M, K, tmp_q4);
    dst_q.insert(dst_q.end(), tmp_q4.begin(), tmp_q4.end());
  }
}

std::vector<uint16_t> load_any_f16(const gguf::ModelFiles& mf,
                                   std::initializer_list<std::string> names,
                                   uint64_t expected_elems) {
  for (const auto& n : names) {
    if (mf.tensor(n)) return load_tensor_f16(mf, n, expected_elems);
  }
  fail("vision: missing required weight tensor '{}'", *names.begin());
}

std::vector<float> load_any_f32(const gguf::ModelFiles& mf,
                                std::initializer_list<std::string> names,
                                uint64_t expected_elems) {
  for (const auto& n : names) {
    if (mf.tensor(n)) return load_tensor_f32(mf, n, expected_elems);
  }
  fail("vision: missing required tensor '{}'", *names.begin());
}

bool is_vision_disable_token(std::string_view raw) {
  std::string lo;
  lo.reserve(raw.size());
  for (char c : raw) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  return lo == "0" || lo == "off" || lo == "none" || lo == "false";
}

}  // namespace

void register_cuda_vision_forward(CudaVisionForwardFn fn) {
  g_cuda_vision_fn.store(fn, std::memory_order_release);
}

CudaVisionForwardFn get_cuda_vision_forward() {
  return g_cuda_vision_fn.load(std::memory_order_acquire);
}

MropeSchedule compute_mrope_schedule(int32_t seq_len,
                                     const std::vector<VisionSpan>& spans,
                                     int32_t start_kv_pos,
                                     int32_t start_rope_pos) {
  MropeSchedule out;
  if (seq_len < 0) fail("vision: negative seq_len {}", seq_len);
  out.pos3d.resize(static_cast<size_t>(seq_len) * 3u);
  out.has_vision = !spans.empty();

  // Sort span indices by token_offset and validate bounds & non-overlap.
  std::vector<size_t> order(spans.size());
  for (size_t i = 0; i < spans.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return spans[a].token_offset < spans[b].token_offset;
  });

  int32_t cur_tok = 0;
  int32_t cur_pos = start_rope_pos;

  for (size_t idx : order) {
    const auto& sp = spans[idx];
    if (sp.token_offset < cur_tok || sp.n_tokens < 0 || sp.token_offset + sp.n_tokens > seq_len) {
      fail("vision: invalid or overlapping vision span offset={} n_tokens={} seq_len={}",
           sp.token_offset, sp.n_tokens, seq_len);
    }
    // Text prefix before this visual span
    while (cur_tok < sp.token_offset) {
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = cur_pos;
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = cur_pos;
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = cur_pos;
      ++cur_tok;
      ++cur_pos;
    }
    const int32_t ms = std::max(1, sp.merge_size);
    const int32_t lt = std::max(1, sp.grid_t);
    const int32_t lh = sp.grid_h / ms;
    const int32_t lw = sp.grid_w / ms;
    if (lh <= 0 || lw <= 0 || lt * lh * lw != sp.n_tokens) {
      fail("vision: span grid {}x{}x{} / merge {} does not match n_tokens {}",
           sp.grid_t, sp.grid_h, sp.grid_w, ms, sp.n_tokens);
    }
    int32_t max_coord = cur_pos;
    for (int32_t t = 0; t < lt; ++t) {
      for (int32_t h = 0; h < lh; ++h) {
        for (int32_t w = 0; w < lw; ++w) {
          const int32_t pt = cur_pos + t;
          const int32_t ph = cur_pos + h;
          const int32_t pw = cur_pos + w;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = pt;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = ph;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = pw;
          max_coord = std::max({max_coord, pt, ph, pw});
          ++cur_tok;
        }
      }
    }
    cur_pos = max_coord + 1;
  }

  // Remaining text tokens after the last visual span
  while (cur_tok < seq_len) {
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = cur_pos;
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = cur_pos;
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = cur_pos;
    ++cur_tok;
    ++cur_pos;
  }

  out.next_rope_pos = cur_pos;
  out.mrope_delta = cur_pos - (start_kv_pos + seq_len);
  return out;
}

std::string build_vision_cache_key(const std::vector<VisionSpan>& spans) {
  if (spans.empty()) return {};
  std::string key;
  for (const auto& sp : spans) {
    if (sp.embed_offset != 0) {
      key += std::format("{}:{}+{}:{}:{}:{}:{};",
                         sp.token_offset, sp.n_tokens, sp.embed_offset, sp.grid_t, sp.grid_h, sp.grid_w,
                         sp.digest_hex.empty() ? "nodigest" : sp.digest_hex);
    } else {
      key += std::format("{}:{}:{}:{}:{}:{};",
                         sp.token_offset, sp.n_tokens, sp.grid_t, sp.grid_h, sp.grid_w,
                         sp.digest_hex.empty() ? "nodigest" : sp.digest_hex);
    }
  }
  return key;
}

VisionWeightQuant parse_vision_quant(std::string_view s, VisionWeightQuant dflt) {
  std::string lo;
  lo.reserve(s.size());
  for (char c : s) {
    if (!std::isspace(static_cast<unsigned char>(c))) lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (lo.empty() || lo == "auto") return dflt;
  if (lo == "fp16" || lo == "f16" || lo == "half") return VisionWeightQuant::FP16;
  if (lo == "int8" || lo == "i8" || lo == "int8row") return VisionWeightQuant::Int8Row;
  if (lo == "q4" || lo == "q4_0" || lo == "int4" || lo == "i4") return VisionWeightQuant::Q4_0;
  fail("vision: invalid --vision-quant '{}' (expected fp16|int8|q4)", s);
}

const char* vision_weight_quant_name(VisionWeightQuant q) {
  switch (q) {
    case VisionWeightQuant::FP16: return "fp16";
    case VisionWeightQuant::Int8Row: return "int8row";
    case VisionWeightQuant::Q4_0: return "q4_0";
  }
  return "fp16";
}

const char* vision_arch_name(VisionArch a) {
  switch (a) {
    case VisionArch::Qwen4VL: return "qwen4vl";
    case VisionArch::Gemma4: return "gemma4";
    case VisionArch::Mistral5: return "mistral5";
  }
  return "unknown";
}

bool is_vision_disabled(bool no_vision_flag, std::string_view explicit_mmproj) {
  if (no_vision_flag) return true;
  if (!explicit_mmproj.empty()) return is_vision_disable_token(explicit_mmproj);
  if (const auto env = platform::env_utf8("VX_MMPROJ"); env && !env->empty()) {
    return is_vision_disable_token(*env);
  }
  return false;
}

bool is_mmproj_compat_fatal(VisionArch arch,
                            std::string_view explicit_mmproj,
                            bool has_vision_quant_opt,
                            bool has_vision_max_tokens_opt) {
  if (arch == VisionArch::Qwen4VL) return true;
  const auto env_mm = platform::env_utf8("VX_MMPROJ");
  const bool explicit_mm_req =
      (!explicit_mmproj.empty() && !is_vision_disable_token(explicit_mmproj)) ||
      (explicit_mmproj.empty() && env_mm && !env_mm->empty() && !is_vision_disable_token(*env_mm));
  if (explicit_mm_req) return true;
  if (arch == VisionArch::Mistral5) {
    const auto env_vq = platform::env_utf8("VX_VISION_QUANT");
    const bool has_env_vq = env_vq && !env_vq->empty();
    return has_vision_quant_opt || has_vision_max_tokens_opt || has_env_vq;
  }
  if (arch == VisionArch::Gemma4) {
    return has_vision_max_tokens_opt;
  }
  return false;
}

VisionConfig validate_mmproj_compatibility(const std::string& mmproj_path,
                                           VisionArch expected_arch,
                                           int expected_llm_hidden) {
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(mmproj_path));
  const VisionConfig vcfg = parse_vision_config(mf);
  if (vcfg.vision_arch != expected_arch) {
    fail("vision: mmproj '{}' has architecture '{}', expected '{}'",
         mmproj_path, vision_arch_name(vcfg.vision_arch), vision_arch_name(expected_arch));
  }
  if (expected_llm_hidden > 0 && vcfg.projection_dim != expected_llm_hidden) {
    fail("vision: mmproj '{}' projection_dim={} does not match text model hidden_size={}",
         mmproj_path, vcfg.projection_dim, expected_llm_hidden);
  }
  return vcfg;
}

bool has_vision_tensors(const gguf::ModelFiles& mf) {
  if (is_mistral5_vision_fitq(mf) || is_mistral5_vision_gguf(mf)) return true;
  if (mf.tensor("v.patch_embd.weight") != nullptr &&
      mf.tensor("mm.0.weight") != nullptr &&
      mf.tensor("mm.2.weight") != nullptr) {
    return true;
  }
  return is_gemma4_vision_gguf(mf) && mf.tensor("v.patch_embd.weight") != nullptr &&
         (mf.tensor("mm.projection.weight") != nullptr || mf.tensor("mm.input_projection.weight") != nullptr);
}

VisionConfig parse_vision_config(const gguf::ModelFiles& mf) {
  if (!has_vision_tensors(mf)) {
    fail("vision: file does not contain supported vision encoder tensors (Qwen4VL, Gemma4 SigLIP, or Mistral5/Pixtral)");
  }
  VisionConfig cfg;
  if (is_mistral5_vision_fitq(mf)) {
    using json = nlohmann::json;
    const auto& ff = *mf.fitq();
    cfg.vision_arch = VisionArch::Mistral5;
    cfg.projector_type = "nemochonk_pixtral";
    cfg.image_mean[0] = 0.48145466f; cfg.image_mean[1] = 0.4578275f; cfg.image_mean[2] = 0.40821073f;
    cfg.image_std[0] = 0.26862954f;  cfg.image_std[1] = 0.26130258f; cfg.image_std[2] = 0.27577711f;
    cfg.image_token_id = 10;
    cfg.image_start_token_id = -1;
    cfg.image_break_token_id = 12;
    cfg.image_end_token_id = 13;
    cfg.ln_eps = 1e-5f;
    cfg.rope_theta = 10000.0f;
    cfg.default_image_size = 1540;
    cfg.default_max_pixels = 1003520;  // sensible default cap (~1000 tokens); adjustable via --vision-max-tokens
    cfg.has_temporal_patch = false;
    cfg.has_post_ln = false;
    cfg.add_pre_mm_projector_layer_norm = (ff.find("pre_mm_projector_norm.weight") != nullptr);
    cfg.projector_gelu_tanh = true;

    // Parse companion config.json / params.json / preprocessor_config.json after verifying FITQ meta.source_files integrity.
    auto try_json = [&](std::string_view filename) -> json {
      ff.verify_used_source_file(filename);
      const std::filesystem::path p = ff.folder() / platform::utf8_path(std::string(filename));
      std::error_code ec;
      if (!std::filesystem::is_regular_file(p, ec)) return json::object();
      std::ifstream in(p, std::ios::binary);
      if (!in) fail("vision(fitq): cannot open companion '{}'", filename);
      try {
        return json::parse(in);
      } catch (const std::exception& e) {
        fail("vision(fitq): malformed JSON in companion '{}': {}", filename, e.what());
      }
    };
    const json cfg_j = try_json("config.json");
    const json par_j = try_json("params.json");
    const json pre_j = try_json("preprocessor_config.json");
    json vc = json::object();
    if (cfg_j.contains("vision_config") && cfg_j["vision_config"].is_object()) vc = cfg_j["vision_config"];
    else if (par_j.contains("vision_encoder") && par_j["vision_encoder"].is_object()) vc = par_j["vision_encoder"];

    auto ji = [&](const json& a, const json& b, const char* k, int dflt) -> int {
      if (a.contains(k) && a[k].is_number_integer()) return a[k].get<int>();
      if (b.contains(k) && b[k].is_number_integer()) return b[k].get<int>();
      return dflt;
    };
    auto jf = [&](const json& a, const json& b, const char* k, float dflt) -> float {
      if (a.contains(k) && a[k].is_number()) return a[k].get<float>();
      if (b.contains(k) && b[k].is_number()) return b[k].get<float>();
      return dflt;
    };
    auto jb = [&](const json& a, const json& b, const char* k, bool dflt) -> bool {
      if (a.contains(k) && a[k].is_boolean()) return a[k].get<bool>();
      if (b.contains(k) && b[k].is_boolean()) return b[k].get<bool>();
      return dflt;
    };
    const json ve = (par_j.contains("vision_encoder") && par_j["vision_encoder"].is_object()) ? par_j["vision_encoder"] : json::object();
    cfg.n_layer = ji(vc, ve, "num_hidden_layers", 0);
    cfg.hidden_size = ji(vc, ve, "hidden_size", 0);
    cfg.intermediate_size = ji(vc, ve, "intermediate_size", 0);
    cfg.n_head = ji(vc, ve, "num_attention_heads", 16);
    cfg.d_head = ji(vc, ve, "head_dim", 0);
    cfg.patch_size = ji(vc, ve, "patch_size", 14);
    cfg.spatial_merge_size = ji(cfg_j, ve, "spatial_merge_size", 2);
    cfg.default_image_size = ji(vc, ve, "image_size", 1540);
    cfg.ln_eps = jf(vc, ve, "rms_norm_eps", 1e-5f);
    cfg.rope_theta = jf(vc, ve, "rope_theta", 10000.0f);
    cfg.image_token_id = ji(cfg_j, ve, "image_token_id", 10);
    cfg.image_break_token_id = ji(cfg_j, ve, "image_break_token_id", 12);
    cfg.image_end_token_id = ji(cfg_j, ve, "image_end_token_id", 13);
    cfg.add_pre_mm_projector_layer_norm = jb(cfg_j, ve, "add_pre_mm_projector_layer_norm", cfg.add_pre_mm_projector_layer_norm);
    cfg.projector_gelu_tanh = jb(ve, cfg_j, "projector_gelu_tanh_approximate", true);
    if (pre_j.contains("image_mean") && pre_j["image_mean"].is_array() && pre_j["image_mean"].size() >= 3) {
      for (int c = 0; c < 3; ++c) cfg.image_mean[c] = pre_j["image_mean"][static_cast<size_t>(c)].get<float>();
    }
    if (pre_j.contains("image_std") && pre_j["image_std"].is_array() && pre_j["image_std"].size() >= 3) {
      for (int c = 0; c < 3; ++c) cfg.image_std[c] = pre_j["image_std"][static_cast<size_t>(c)].get<float>();
    }

    // Authoritative inference/verification from actual FITQ tensor shapes.
    const auto* pc = ff.find("vision_encoder.patch_conv.weight");
    if (!pc || pc->shape.size() != 4 || pc->shape[1] != 3 || pc->shape[2] != pc->shape[3]) {
      fail("vision(fitq): invalid vision_encoder.patch_conv.weight shape");
    }
    cfg.hidden_size = static_cast<int>(pc->shape[0]);
    cfg.patch_size = static_cast<int>(pc->shape[2]);
    const auto* win = ff.find("vision_language_adapter.w_in.weight");
    const auto* wout = ff.find("vision_language_adapter.w_out.weight");
    if (!win || !wout || win->shape.size() != 2 || wout->shape.size() != 2 ||
        win->shape[1] != cfg.hidden_size || wout->shape[0] != win->shape[0] || wout->shape[1] != win->shape[0]) {
      fail("vision(fitq): invalid vision_language_adapter.w_in/w_out shapes");
    }
    cfg.projection_dim = static_cast<int>(wout->shape[0]);
    if (const auto* pm = ff.find("patch_merger.merging_layer.weight")) {
      if (pm->shape.size() == 2 && pm->shape[0] == cfg.hidden_size && (pm->shape[1] % cfg.hidden_size) == 0) {
        const int s2 = static_cast<int>(pm->shape[1] / cfg.hidden_size);
        const int s = static_cast<int>(std::llround(std::sqrt(static_cast<double>(s2))));
        if (s > 0 && s * s == s2) cfg.spatial_merge_size = s;
      }
    } else {
      cfg.spatial_merge_size = 1;
    }
    int max_l = -1;
    uint64_t total_b = 0;
    int n_vis_t = 0;
    int n_vis_linear = 0;
    int n_vis_linear_int8 = 0;
    for (const auto& rec : ff.records()) {
      if (rec.role == "vision") {
        total_b += rec.total_part_bytes;
        ++n_vis_t;
        if (rec.shape.size() == 2) {
          ++n_vis_linear;
          if (rec.kind == fitq::StorageKind::Int8Row) ++n_vis_linear_int8;
        }
      }
      const std::string pfx = "vision_encoder.transformer.layers.";
      if (rec.name.rfind(pfx, 0) == 0) {
        const size_t dot = rec.name.find('.', pfx.size());
        if (dot != std::string::npos) {
          const int l = std::atoi(rec.name.substr(pfx.size(), dot - pfx.size()).c_str());
          if (l > max_l) max_l = l;
        }
      }
    }
    cfg.source_is_int8row = (n_vis_linear > 0 && n_vis_linear == n_vis_linear_int8);
    if (max_l >= 0) cfg.n_layer = max_l + 1;
    if (const auto* w1_0 = ff.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight");
        w1_0 && w1_0->shape.size() == 2) {
      cfg.intermediate_size = static_cast<int>(w1_0->shape[0]);
    }
    if (cfg.d_head <= 0 && cfg.n_head > 0) cfg.d_head = cfg.hidden_size / cfg.n_head;
    if (cfg.n_head <= 0 && cfg.d_head > 0) cfg.n_head = cfg.hidden_size / cfg.d_head;
    if (cfg.n_layer <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.projection_dim <= 0 ||
        cfg.n_head <= 0 || cfg.d_head <= 0 || cfg.n_head * cfg.d_head != cfg.hidden_size || (cfg.d_head % 4) != 0) {
      fail("vision(fitq): invalid Mistral5 Pixtral config (layers={}, H={}, heads={}, d_head={}, ff={}, proj={})",
           cfg.n_layer, cfg.hidden_size, cfg.n_head, cfg.d_head, cfg.intermediate_size, cfg.projection_dim);
    }
    cfg.n_tensors = n_vis_t;
    cfg.total_weight_bytes = total_b;
    return cfg;
  }
  if (is_mistral5_vision_gguf(mf)) {
    cfg.vision_arch = VisionArch::Mistral5;
    if (const auto* pt = mf.kv("clip.projector_type")) cfg.projector_type = pt->as_string();
    else cfg.projector_type = "pixtral_gguf";
    cfg.image_mean[0] = 0.48145466f; cfg.image_mean[1] = 0.4578275f; cfg.image_mean[2] = 0.40821073f;
    cfg.image_std[0] = 0.26862954f;  cfg.image_std[1] = 0.26130258f; cfg.image_std[2] = 0.27577711f;
    if (const auto* mv = mf.kv("clip.vision.image_mean"); mv && mv->floats.size() >= 3) {
      for (int c = 0; c < 3; ++c) cfg.image_mean[c] = static_cast<float>(mv->floats[static_cast<size_t>(c)]);
    }
    if (const auto* sv = mf.kv("clip.vision.image_std"); sv && sv->floats.size() >= 3) {
      for (int c = 0; c < 3; ++c) cfg.image_std[c] = static_cast<float>(sv->floats[static_cast<size_t>(c)]);
    }
    cfg.n_layer = kv_int(mf, "clip.vision.block_count", 30);
    cfg.hidden_size = kv_int(mf, "clip.vision.embedding_length", 2048);
    cfg.n_head = kv_int(mf, "clip.vision.attention.head_count", 16);
    cfg.d_head = cfg.hidden_size / std::max(1, cfg.n_head);
    cfg.intermediate_size = kv_int(mf, "clip.vision.feed_forward_length", 6144);
    cfg.projection_dim = kv_int(mf, "clip.vision.projection_dim", 3072);
    cfg.patch_size = kv_int(mf, "clip.vision.patch_size", 14);
    cfg.spatial_merge_size = kv_int(mf, "clip.vision.spatial_merge_size", mf.tensor("mm.patch_merger.weight") ? 2 : 1);
    cfg.default_image_size = kv_int(mf, "clip.vision.image_size", 1540);
    cfg.ln_eps = kv_float(mf, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_theta = kv_float(mf, "clip.vision.rope.freq_base", 10000.0f);
    cfg.image_token_id = kv_int(mf, "clip.vision.image_token_id", 10);
    cfg.image_start_token_id = -1;
    cfg.image_break_token_id = kv_int(mf, "clip.vision.image_break_token_id", 12);
    cfg.image_end_token_id = kv_int(mf, "clip.vision.image_end_token_id", 13);
    cfg.has_temporal_patch = false;
    cfg.has_post_ln = false;
    cfg.add_pre_mm_projector_layer_norm = (mf.tensor("mm.input_norm.weight") != nullptr || mf.tensor("mm.norm.weight") != nullptr);
    cfg.projector_gelu_tanh = kv_bool(mf, "clip.use_gelu", true);
    const auto all = mf.tensors();
    cfg.n_tensors = static_cast<int>(all.size());
    uint64_t total_b = 0;
    for (const auto* ti : all) {
      if (ti->name.starts_with("v.") || ti->name.starts_with("mm.")) total_b += ti->nbytes;
    }
    cfg.total_weight_bytes = total_b;
    return cfg;
  }
  if (is_gemma4_vision_gguf(mf)) {
    cfg.vision_arch = VisionArch::Gemma4;
    cfg.projector_type = "gemma4_vision";
    const std::string p = (mf.kv("gemma4_vision.block_count") != nullptr) ? "gemma4_vision" : "clip.vision";
    cfg.n_layer = kv_int(mf, p + ".block_count", 27);
    cfg.hidden_size = kv_int(mf, p + ".embedding_length", 1152);
    cfg.intermediate_size = kv_int(mf, p + ".feed_forward_length", 4304);
    cfg.n_head = kv_int(mf, p + ".attention.head_count", 16);
    cfg.d_head = kv_int(mf, p + ".attention.head_dim", cfg.hidden_size / std::max(1, cfg.n_head));
    cfg.patch_size = kv_int(mf, p + ".patch_size", 16);
    cfg.spatial_merge_size = kv_int(mf, p + ".pooling_kernel_size",
                                    kv_int(mf, "clip.vision.spatial_merge_size", 3));
    cfg.position_embedding_size = kv_int(mf, p + ".position_embedding_size", 10240);
    cfg.standardize = kv_bool(mf, p + ".standardize", mf.tensor("v.std_bias") != nullptr);
    cfg.ln_eps = kv_float(mf, p + ".rms_norm_eps",
                          kv_float(mf, "clip.vision.attention.layer_norm_epsilon", 1e-6f));
    cfg.rope_theta = kv_float(mf, p + ".rope.freq_base", 100.0f);
    cfg.default_output_length = kv_int(mf, p + ".default_output_length", 280);
    cfg.image_token_id = kv_int(mf, p + ".image_token_id", 258880);
    cfg.image_start_token_id = kv_int(mf, p + ".image_start_token_id", 255999);
    cfg.image_end_token_id = kv_int(mf, p + ".image_end_token_id", 258882);
    cfg.has_temporal_patch = false;
    cfg.has_post_ln = false;
    const auto* proj_ti = mf.tensor("mm.projection.weight");
    if (!proj_ti) proj_ti = mf.tensor("mm.input_projection.weight");
    if (!proj_ti || proj_ti->shape.size() < 2) fail("vision: gemma4 missing mm.projection.weight");
    const int proj_out = static_cast<int>(proj_ti->shape[1]);
    cfg.projection_dim = kv_int(mf, p + ".text_hidden_size",
                                kv_int(mf, "clip.vision.projection_dim", proj_out));
    const auto* pos_ti = mf.tensor("v.position_embd.weight");
    if (!pos_ti) fail("vision: gemma4 missing v.position_embd.weight");
    cfg.num_position_embeddings = static_cast<int>(pos_ti->n_elems / static_cast<uint64_t>(std::max(1, cfg.hidden_size)));
    if (cfg.num_position_embeddings >= 2 && (cfg.num_position_embeddings % 2) == 0) {
      cfg.position_embedding_size = cfg.num_position_embeddings / 2;
    }
    if (cfg.n_layer <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.projection_dim <= 0 ||
        cfg.n_head <= 0 || cfg.d_head <= 0 || (cfg.d_head % 4) != 0 || cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0) {
      fail("vision: invalid Gemma 4 ViT config (layers={}, hidden={}, ff={}, proj={}, heads={}, d_head={}, patch={}, pool={})",
           cfg.n_layer, cfg.hidden_size, cfg.intermediate_size, cfg.projection_dim, cfg.n_head, cfg.d_head,
           cfg.patch_size, cfg.spatial_merge_size);
    }
    const auto all = mf.tensors();
    cfg.n_tensors = static_cast<int>(all.size());
    uint64_t total_b = 0;
    for (const auto* ti : all) {
      if (ti->name.starts_with("v.") || ti->name.starts_with("mm.")) total_b += ti->nbytes;
    }
    cfg.total_weight_bytes = total_b;
    return cfg;
  }

  if (const auto* pt = mf.kv("clip.projector_type")) cfg.projector_type = pt->as_string();
  cfg.n_layer = kv_int(mf, "clip.vision.block_count", 27);
  cfg.hidden_size = kv_int(mf, "clip.vision.embedding_length", 1152);
  cfg.n_head = kv_int(mf, "clip.vision.attention.head_count", 16);
  cfg.intermediate_size = kv_int(mf, "clip.vision.feed_forward_length", 4304);
  cfg.projection_dim = kv_int(mf, "clip.vision.projection_dim", 2048);
  cfg.patch_size = kv_int(mf, "clip.vision.patch_size", 16);
  cfg.spatial_merge_size = kv_int(mf, "clip.vision.spatial_merge_size", 2);
  cfg.default_image_size = kv_int(mf, "clip.vision.image_size", 768);
  cfg.ln_eps = kv_float(mf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
  cfg.use_gelu = kv_bool(mf, "clip.use_gelu", true);

  if (const auto* mean_v = mf.kv("clip.vision.image_mean"); mean_v && mean_v->floats.size() >= 3) {
    for (int c = 0; c < 3; ++c) cfg.image_mean[c] = static_cast<float>(mean_v->floats[static_cast<size_t>(c)]);
  }
  if (const auto* std_v = mf.kv("clip.vision.image_std"); std_v && std_v->floats.size() >= 3) {
    for (int c = 0; c < 3; ++c) cfg.image_std[c] = static_cast<float>(std_v->floats[static_cast<size_t>(c)]);
  }
  if (const auto* ds_v = mf.kv("clip.vision.is_deepstack_layers"); ds_v && !ds_v->ints.empty()) {
    cfg.deepstack_layers.resize(ds_v->ints.size());
    for (size_t i = 0; i < ds_v->ints.size(); ++i) cfg.deepstack_layers[i] = (ds_v->ints[i] != 0);
  }

  if (cfg.n_layer <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.projection_dim <= 0 ||
      cfg.n_head <= 0 || (cfg.hidden_size % cfg.n_head) != 0 || cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0) {
    fail("vision: invalid ViT config (layers={}, hidden={}, intermediate={}, proj={}, heads={}, patch={}, merge={})",
         cfg.n_layer, cfg.hidden_size, cfg.intermediate_size, cfg.projection_dim, cfg.n_head, cfg.patch_size,
         cfg.spatial_merge_size);
  }
  cfg.d_head = cfg.hidden_size / cfg.n_head;
  if ((cfg.d_head % 4) != 0) {
    fail("vision: d_head {} must be divisible by 4 for 2D Vision RoPE", cfg.d_head);
  }

  const auto* pos_ti = mf.tensor("v.position_embd.weight");
  if (!pos_ti || pos_ti->shape.size() < 2) fail("vision: missing v.position_embd.weight");
  if (pos_ti->shape[1] == 0 || pos_ti->shape[1] > (1ull << 24)) {
    fail("vision: invalid v.position_embd.weight count {}", pos_ti->shape[1]);
  }
  cfg.num_position_embeddings = static_cast<int>(pos_ti->shape[1]);
  const int grid_side = static_cast<int>(std::llround(std::sqrt(static_cast<double>(cfg.num_position_embeddings))));
  if (grid_side <= 0 || grid_side * grid_side != cfg.num_position_embeddings) {
    fail("vision: v.position_embd.weight count {} is not a positive perfect square", cfg.num_position_embeddings);
  }

  cfg.has_temporal_patch = (mf.tensor("v.patch_embd.weight.1") != nullptr);
  cfg.has_post_ln = (mf.tensor("v.post_ln.weight") != nullptr);

  const auto all = mf.tensors();
  cfg.n_tensors = static_cast<int>(all.size());
  uint64_t total_b = 0;
  for (const auto* ti : all) {
    if (ti->name.starts_with("v.") || ti->name.starts_with("mm.")) total_b += ti->nbytes;
  }
  cfg.total_weight_bytes = total_b;
  return cfg;
}

std::string discover_mmproj_path(const std::string& model_path,
                                 const std::string& explicit_mmproj,
                                 int expected_llm_hidden,
                                 bool explicit_is_auto) {
  namespace fs = std::filesystem;
  std::error_code ec;
  auto candidate_compatible = [&](const fs::path& cand) -> bool {
    if (expected_llm_hidden <= 0) return true;
    try {
      const auto cmf = gguf::ModelFiles::open(cand);
      const VisionConfig cfg = parse_vision_config(cmf);
      return cfg.projection_dim == expected_llm_hidden;
    } catch (const std::exception&) {
      return false;
    }
  };
  if (!explicit_mmproj.empty()) {
    if (is_vision_disable_token(explicit_mmproj)) return {};
    const fs::path p = platform::utf8_path(explicit_mmproj);
    if (!fs::is_regular_file(p, ec)) {
      if (explicit_is_auto) return {};
      fail("vision: --mmproj file not found: '{}'", explicit_mmproj);
    }
    if (explicit_is_auto && !candidate_compatible(p)) return {};
    return platform::path_to_utf8(p);
  }
  if (const auto env = platform::env_utf8("VX_MMPROJ"); env && !env->empty()) {
    if (is_vision_disable_token(*env)) return {};
    const fs::path p = platform::utf8_path(*env);
    if (!fs::is_regular_file(p, ec)) fail("vision: VX_MMPROJ file not found: '{}'", *env);
    return platform::path_to_utf8(p);
  }
  if (model_path.empty()) return {};
  const fs::path mp = platform::utf8_path(model_path);
  const fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
  if (dir.empty() || !fs::is_directory(dir, ec)) return {};

  for (const char* preferred : {"mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-F32.gguf",
                                "mmproj-f16.gguf", "mmproj-bf16.gguf", "mmproj-f32.gguf"}) {
    const fs::path cand = dir / preferred;
    if (fs::is_regular_file(cand, ec) && candidate_compatible(cand)) return platform::path_to_utf8(cand);
  }
  std::vector<fs::path> found;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    std::string fn = platform::path_to_utf8(entry.path().filename());
    std::string lo = fn;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo.starts_with("mmproj") && lo.ends_with(".gguf")) found.push_back(entry.path());
  }
  if (found.empty()) return {};
  std::sort(found.begin(), found.end());
  for (const auto& cand : found) {
    if (candidate_compatible(cand)) return platform::path_to_utf8(cand);
  }
  return {};
}

std::string format_vision_summary(const VisionConfig& cfg, const std::string& source_path) {
  return std::format(
      "vision: {} ({}L ViT, H={}, heads={}, d_head={}, ff={}, patch={}, merge={}x{}, out={}, {}, {:.1f} MB{})",
      cfg.projector_type.empty() ? "qwen3vl_merger" : cfg.projector_type,
      cfg.n_layer, cfg.hidden_size, cfg.n_head, cfg.d_head, cfg.intermediate_size,
      cfg.patch_size, cfg.spatial_merge_size, cfg.spatial_merge_size, cfg.projection_dim,
      vision_weight_quant_name(cfg.weight_quant),
      static_cast<double>(cfg.total_weight_bytes) / 1e6,
      source_path.empty() ? "" : std::format(", {}", source_path));
}

std::shared_ptr<VisionEncoder> VisionEncoder::load_file(const std::string& mmproj_path,
                                                        int expected_llm_hidden,
                                                        VisionWeightQuant quant) {
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(mmproj_path));
  return load(mf, mmproj_path, expected_llm_hidden, quant);
}

std::shared_ptr<VisionEncoder> VisionEncoder::load_lazy(const gguf::ModelFiles& mf,
                                                        const std::string& source_path,
                                                        int expected_llm_hidden,
                                                        VisionWeightQuant quant) {
  auto enc = std::make_shared<VisionEncoder>();
  enc->cfg_ = parse_vision_config(mf);
  enc->cfg_.weight_quant = (enc->cfg_.vision_arch == VisionArch::Mistral5) ? quant : VisionWeightQuant::FP16;
  enc->source_path_ = source_path;
  enc->expected_llm_hidden_ = expected_llm_hidden;
  enc->lazy_mode_ = true;
  enc->weights_.reset();
  if (expected_llm_hidden > 0 && enc->cfg_.projection_dim != expected_llm_hidden) {
    fail("vision: vision projection_dim={} does not match text model hidden_size={}",
         enc->cfg_.projection_dim, expected_llm_hidden);
  }
  if (const auto env = platform::env_utf8("VX_VISION_CACHE_ENTRIES"); env && !env->empty()) {
    char* end = nullptr;
    const long long v = std::strtoll(env->c_str(), &end, 10);
    if (end != env->c_str() && *end == '\0') {
      enc->cache_cap_ = static_cast<size_t>(std::clamp<long long>(v, 0, 256));
    }
  }
  return enc;
}

std::shared_ptr<VisionEncoder> VisionEncoder::load(const gguf::ModelFiles& mf,
                                                   const std::string& source_path,
                                                   int expected_llm_hidden,
                                                   VisionWeightQuant quant) {
  auto enc = std::make_shared<VisionEncoder>();
  enc->cfg_ = parse_vision_config(mf);
  enc->cfg_.weight_quant = (enc->cfg_.vision_arch == VisionArch::Mistral5) ? quant : VisionWeightQuant::FP16;
  enc->source_path_ = source_path;
  enc->expected_llm_hidden_ = expected_llm_hidden;
  enc->lazy_mode_ = false;
  if (const auto env = platform::env_utf8("VX_VISION_CACHE_ENTRIES"); env && !env->empty()) {
    char* end = nullptr;
    const long long v = std::strtoll(env->c_str(), &end, 10);
    if (end != env->c_str() && *end == '\0') {
      enc->cache_cap_ = static_cast<size_t>(std::clamp<long long>(v, 0, 256));
    }
  }
  if (expected_llm_hidden > 0 && enc->cfg_.projection_dim != expected_llm_hidden) {
    fail("vision: mmproj projection_dim={} does not match text model hidden_size={}",
         enc->cfg_.projection_dim, expected_llm_hidden);
  }
  for (bool ds : enc->cfg_.deepstack_layers) {
    if (ds) {
      std::fprintf(stderr, "vx: note: mmproj advertises deepstack layers; using primary merged visual embeddings\n");
      break;
    }
  }
  enc->weights_ = enc->build_weights(mf);
  return enc;
}

std::shared_ptr<VisionEncoder::VisionWeights> VisionEncoder::build_weights(const gguf::ModelFiles& mf) const {
  auto w = std::make_shared<VisionWeights>();
  const auto& c = cfg_;
  const uint64_t H = static_cast<uint64_t>(c.hidden_size);
  const uint64_t FF = static_cast<uint64_t>(c.intermediate_size);
  const uint64_t P = static_cast<uint64_t>(c.patch_size);
  const uint64_t pdim = 3ull * P * P;
  const uint64_t odim = static_cast<uint64_t>(c.projection_dim);

  if (c.vision_arch == VisionArch::Mistral5) {
    const int Hi = c.hidden_size;
    const int FFi = c.intermediate_size;
    const int ODi = c.projection_dim;
    const int mdim_i = Hi * c.spatial_merge_size * c.spatial_merge_size;
    const VisionWeightQuant wq = c.weight_quant;
    w->layers.resize(static_cast<size_t>(c.n_layer));

    if (mf.is_fitq() && mf.fitq()) {
      const auto& ff = *mf.fitq();
      const std::vector<float> pw = load_fitq_record_f32(ff, "vision_encoder.patch_conv.weight", H * pdim);
      w->patch_w.resize(pw.size());
      for (size_t i = 0; i < pw.size(); ++i) w->patch_w[i] = f32_to_f16(pw[i]);
      if (ff.find("vision_encoder.ln_pre.weight")) {
        w->pre_ln_w = load_fitq_record_f32(ff, "vision_encoder.ln_pre.weight", H);
      }
      for (int l = 0; l < c.n_layer; ++l) {
        auto& lw = w->layers[static_cast<size_t>(l)];
        lw.weight_quant = wq;
        const std::string pfx = std::format("vision_encoder.transformer.layers.{}.", l);
        lw.ln1_w = load_fitq_record_f32(ff, pfx + "attention_norm.weight", H);
        lw.ln2_w = load_fitq_record_f32(ff, pfx + "ffn_norm.weight", H);
        load_fitq_linear_quant(ff, pfx + "attention.wq.weight", Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
        load_fitq_linear_quant(ff, pfx + "attention.wk.weight", Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
        load_fitq_linear_quant(ff, pfx + "attention.wv.weight", Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
        load_fitq_linear_quant(ff, pfx + "attention.wo.weight", Hi, Hi, wq, lw.out_w, lw.out_q, lw.out_s);
        load_fitq_linear_quant(ff, pfx + "feed_forward.w1.weight", FFi, Hi, wq, lw.up_w, lw.up_q, lw.up_s);
        load_fitq_linear_quant(ff, pfx + "feed_forward.w3.weight", FFi, Hi, wq, lw.up_w, lw.up_q, lw.up_s);
        load_fitq_linear_quant(ff, pfx + "feed_forward.w2.weight", Hi, FFi, wq, lw.dn_w, lw.dn_q, lw.dn_s);
      }
      if (c.add_pre_mm_projector_layer_norm && ff.find("pre_mm_projector_norm.weight")) {
        w->post_ln_w = load_fitq_record_f32(ff, "pre_mm_projector_norm.weight", H);
      }
      if (c.spatial_merge_size > 1 && ff.find("patch_merger.merging_layer.weight")) {
        load_fitq_linear_quant(ff, "patch_merger.merging_layer.weight", Hi, mdim_i, wq,
                               w->mm_merger_w, w->mm_merger_q, w->mm_merger_s);
      }
      load_fitq_linear_quant(ff, "vision_language_adapter.w_in.weight", ODi, Hi, wq, w->mm0_w, w->mm0_q, w->mm0_s);
      load_fitq_linear_quant(ff, "vision_language_adapter.w_out.weight", ODi, ODi, wq, w->mm2_w, w->mm2_q, w->mm2_s);
      return w;
    }

    // GGUF Pixtral / Mistral3 mmproj loader
    w->patch_w = load_tensor_f16(mf, "v.patch_embd.weight", H * pdim);
    if (mf.tensor("v.pre_ln.weight")) w->pre_ln_w = load_tensor_f32(mf, "v.pre_ln.weight", H);
    for (int l = 0; l < c.n_layer; ++l) {
      auto& lw = w->layers[static_cast<size_t>(l)];
      lw.weight_quant = wq;
      const std::string pfx = std::format("v.blk.{}.", l);
      lw.ln1_w = load_any_f32(mf, {pfx + "ln1.weight", pfx + "attn_norm.weight"}, H);
      lw.ln2_w = load_any_f32(mf, {pfx + "ln2.weight", pfx + "ffn_norm.weight"}, H);
      load_gguf_linear_quant(mf, {pfx + "attn_q.weight"}, Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
      load_gguf_linear_quant(mf, {pfx + "attn_k.weight"}, Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
      load_gguf_linear_quant(mf, {pfx + "attn_v.weight"}, Hi, Hi, wq, lw.qkv_w, lw.qkv_q, lw.qkv_s);
      load_gguf_linear_quant(mf, {pfx + "attn_out.weight", pfx + "attn_output.weight"}, Hi, Hi, wq, lw.out_w, lw.out_q, lw.out_s);
      load_gguf_linear_quant(mf, {pfx + "ffn_gate.weight"}, FFi, Hi, wq, lw.up_w, lw.up_q, lw.up_s);
      load_gguf_linear_quant(mf, {pfx + "ffn_up.weight"}, FFi, Hi, wq, lw.up_w, lw.up_q, lw.up_s);
      load_gguf_linear_quant(mf, {pfx + "ffn_down.weight"}, Hi, FFi, wq, lw.dn_w, lw.dn_q, lw.dn_s);
    }
    if (mf.tensor("mm.input_norm.weight")) w->post_ln_w = load_tensor_f32(mf, "mm.input_norm.weight", H);
    else if (mf.tensor("mm.norm.weight")) w->post_ln_w = load_tensor_f32(mf, "mm.norm.weight", H);
    if (c.spatial_merge_size > 1 && mf.tensor("mm.patch_merger.weight")) {
      load_gguf_linear_quant(mf, {"mm.patch_merger.weight"}, Hi, mdim_i, wq, w->mm_merger_w, w->mm_merger_q, w->mm_merger_s);
    }
    load_gguf_linear_quant(mf, {"mm.1.weight", "mm.0.weight"}, ODi, Hi, wq, w->mm0_w, w->mm0_q, w->mm0_s);
    if (mf.tensor("mm.1.bias")) w->mm0_b = load_tensor_f32(mf, "mm.1.bias", odim);
    else if (mf.tensor("mm.0.bias")) w->mm0_b = load_tensor_f32(mf, "mm.0.bias", odim);
    load_gguf_linear_quant(mf, {"mm.3.weight", "mm.2.weight"}, ODi, ODi, wq, w->mm2_w, w->mm2_q, w->mm2_s);
    if (mf.tensor("mm.3.bias")) w->mm2_b = load_tensor_f32(mf, "mm.3.bias", odim);
    else if (mf.tensor("mm.2.bias")) w->mm2_b = load_tensor_f32(mf, "mm.2.bias", odim);
    return w;
  }

  if (c.vision_arch == VisionArch::Gemma4) {
    // Gemma 4 27L SigLIP Vision loader (supports both fused attn_qkv/ffn_gate_up and split q/k/v + gate/up GGUFs!)
    w->patch_w = load_tensor_f16(mf, "v.patch_embd.weight", H * pdim);
    if (mf.tensor("v.patch_embd.bias")) {
      w->patch_b = load_tensor_f32(mf, "v.patch_embd.bias", H);
    }
    w->pos_embd = load_tensor_f32(mf, "v.position_embd.weight",
                                  static_cast<uint64_t>(c.num_position_embeddings) * H);
    if (c.standardize && mf.tensor("v.std_bias") && mf.tensor("v.std_scale")) {
      w->std_bias = load_tensor_f32(mf, "v.std_bias", H);
      w->std_scale = load_tensor_f32(mf, "v.std_scale", H);
    }
    w->layers.resize(static_cast<size_t>(c.n_layer));
    const uint64_t DH = static_cast<uint64_t>(c.d_head);
    for (int l = 0; l < c.n_layer; ++l) {
      auto& lw = w->layers[static_cast<size_t>(l)];
      const std::string pfx = std::format("v.blk.{}.", l);
      lw.ln1_w = load_any_f32(mf, {pfx + "input_norm.weight", pfx + "ln1.weight"}, H);
      lw.post_attn_norm_w = load_any_f32(mf, {pfx + "post_attn_norm.weight", pfx + "ln1_post.weight", pfx + "post_attention_norm.weight"}, H);
      lw.ln2_w = load_any_f32(mf, {pfx + "pre_ffn_norm.weight", pfx + "ln2.weight"}, H);
      lw.post_ffn_norm_w = load_any_f32(mf, {pfx + "post_ffn_norm.weight", pfx + "ln2_post.weight", pfx + "post_ffw_norm.weight"}, H);
      lw.q_norm_w = load_any_f32(mf, {pfx + "attn_q_norm.weight"}, DH);
      lw.k_norm_w = load_any_f32(mf, {pfx + "attn_k_norm.weight"}, DH);

      if (mf.tensor(pfx + "attn_qkv.weight")) {
        lw.qkv_w = load_tensor_f16(mf, pfx + "attn_qkv.weight", 3ull * H * H);
      } else {
        auto wq = load_tensor_f16(mf, pfx + "attn_q.weight", H * H);
        auto wk = load_tensor_f16(mf, pfx + "attn_k.weight", H * H);
        auto wv = load_tensor_f16(mf, pfx + "attn_v.weight", H * H);
        lw.qkv_w.reserve(3ull * H * H);
        lw.qkv_w.insert(lw.qkv_w.end(), wq.begin(), wq.end());
        lw.qkv_w.insert(lw.qkv_w.end(), wk.begin(), wk.end());
        lw.qkv_w.insert(lw.qkv_w.end(), wv.begin(), wv.end());
      }
      lw.out_w = load_any_f16(mf, {pfx + "attn_out.weight", pfx + "attn_output.weight"}, H * H);

      if (mf.tensor(pfx + "ffn_gate_up.weight")) {
        lw.up_w = load_tensor_f16(mf, pfx + "ffn_gate_up.weight", 2ull * FF * H);
      } else {
        auto wg = load_tensor_f16(mf, pfx + "ffn_gate.weight", FF * H);
        auto wu = load_tensor_f16(mf, pfx + "ffn_up.weight", FF * H);
        lw.up_w.reserve(2ull * FF * H);
        lw.up_w.insert(lw.up_w.end(), wg.begin(), wg.end());
        lw.up_w.insert(lw.up_w.end(), wu.begin(), wu.end());
      }
      lw.dn_w = load_tensor_f16(mf, pfx + "ffn_down.weight", H * FF);
    }
    w->mm2_w = load_any_f16(mf, {"mm.projection.weight", "mm.input_projection.weight"}, odim * H);
    if (mf.tensor("mm.projection.bias")) {
      w->mm2_b = load_tensor_f32(mf, "mm.projection.bias", odim);
    }
    return w;
  }

  const uint64_t mdim = H * static_cast<uint64_t>(c.spatial_merge_size * c.spatial_merge_size);

  // Patch Conv3D weights: for still images (temporal_patch_size=2 with identical frames),
  // W_still = W0 + W1 pre-summed in FP32 and stored in FP16 for fast GEMM.
  std::vector<float> pw0 = load_tensor_f32(mf, "v.patch_embd.weight", H * pdim);
  if (c.has_temporal_patch) {
    std::vector<float> pw1 = load_tensor_f32(mf, "v.patch_embd.weight.1", H * pdim);
    for (size_t i = 0; i < pw0.size(); ++i) pw0[i] += pw1[i];
  }
  w->patch_w.resize(pw0.size());
  for (size_t i = 0; i < pw0.size(); ++i) w->patch_w[i] = f32_to_f16(pw0[i]);
  w->patch_b = mf.tensor("v.patch_embd.bias")
                   ? load_tensor_f32(mf, "v.patch_embd.bias", H)
                   : std::vector<float>(H, 0.f);
  w->pos_embd = load_tensor_f32(mf, "v.position_embd.weight",
                                static_cast<uint64_t>(c.num_position_embeddings) * H);

  w->layers.resize(static_cast<size_t>(c.n_layer));
  for (int l = 0; l < c.n_layer; ++l) {
    auto& lw = w->layers[static_cast<size_t>(l)];
    const std::string pfx = std::format("v.blk.{}.", l);
    lw.ln1_w = load_tensor_f32(mf, pfx + "ln1.weight", H);
    lw.ln1_b = load_tensor_f32(mf, pfx + "ln1.bias", H);
    lw.qkv_w = load_tensor_f16(mf, pfx + "attn_qkv.weight", 3ull * H * H);
    lw.qkv_b = load_tensor_f32(mf, pfx + "attn_qkv.bias", 3ull * H);
    lw.out_w = load_tensor_f16(mf, pfx + "attn_out.weight", H * H);
    lw.out_b = load_tensor_f32(mf, pfx + "attn_out.bias", H);
    lw.ln2_w = load_tensor_f32(mf, pfx + "ln2.weight", H);
    lw.ln2_b = load_tensor_f32(mf, pfx + "ln2.bias", H);
    lw.up_w = load_tensor_f16(mf, pfx + "ffn_up.weight", FF * H);
    lw.up_b = load_tensor_f32(mf, pfx + "ffn_up.bias", FF);
    lw.dn_w = load_tensor_f16(mf, pfx + "ffn_down.weight", H * FF);
    lw.dn_b = load_tensor_f32(mf, pfx + "ffn_down.bias", H);
  }

  if (c.has_post_ln) {
    w->post_ln_w = load_tensor_f32(mf, "v.post_ln.weight", H);
    w->post_ln_b = load_tensor_f32(mf, "v.post_ln.bias", H);
  }
  w->mm0_w = load_tensor_f16(mf, "mm.0.weight", mdim * mdim);
  w->mm0_b = load_tensor_f32(mf, "mm.0.bias", mdim);
  w->mm2_w = load_tensor_f16(mf, "mm.2.weight", odim * mdim);
  w->mm2_b = load_tensor_f32(mf, "mm.2.bias", odim);
  return w;
}

std::shared_ptr<const VisionEncoder::VisionWeights> VisionEncoder::acquire_weights() const {
  std::lock_guard lk(load_mu_);
  if (weights_) return weights_;
  if (source_path_.empty()) fail("vision: lazy VisionEncoder has no source_path to load weights from");
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(source_path_));
  weights_ = build_weights(mf);
  return weights_;
}

bool VisionEncoder::weights_loaded() const {
  std::lock_guard lk(load_mu_);
  return weights_ != nullptr;
}

uint64_t VisionEncoder::loaded_weight_bytes() const {
  std::shared_ptr<const VisionWeights> w;
  {
    std::lock_guard lk(load_mu_);
    w = weights_;
  }
  if (!w) return 0;
  uint64_t b = 0;
  b += w->patch_w.size() * sizeof(uint16_t) + w->patch_b.size() * sizeof(float);
  b += w->pre_ln_w.size() * sizeof(float) + w->pos_embd.size() * sizeof(float);
  b += w->post_ln_w.size() * sizeof(float) + w->post_ln_b.size() * sizeof(float);
  b += w->mm_merger_w.size() * sizeof(uint16_t) + w->mm_merger_q.size() + w->mm_merger_s.size() * sizeof(float);
  b += w->mm0_w.size() * sizeof(uint16_t) + w->mm0_q.size() + w->mm0_s.size() * sizeof(float) + w->mm0_b.size() * sizeof(float);
  b += w->mm2_w.size() * sizeof(uint16_t) + w->mm2_q.size() + w->mm2_s.size() * sizeof(float) + w->mm2_b.size() * sizeof(float);
  b += w->std_bias.size() * sizeof(float) + w->std_scale.size() * sizeof(float);
  for (const auto& lw : w->layers) {
    b += lw.qkv_w.size() * sizeof(uint16_t) + lw.qkv_b.size() * sizeof(float);
    b += lw.out_w.size() * sizeof(uint16_t) + lw.out_b.size() * sizeof(float);
    b += lw.ln1_w.size() * sizeof(float) + lw.ln1_b.size() * sizeof(float);
    b += lw.ln2_w.size() * sizeof(float) + lw.ln2_b.size() * sizeof(float);
    b += lw.up_w.size() * sizeof(uint16_t) + lw.up_b.size() * sizeof(float);
    b += lw.dn_w.size() * sizeof(uint16_t) + lw.dn_b.size() * sizeof(float);
    b += lw.qkv_q.size() + lw.qkv_s.size() * sizeof(float);
    b += lw.out_q.size() + lw.out_s.size() * sizeof(float);
    b += lw.up_q.size() + lw.up_s.size() * sizeof(float);
    b += lw.dn_q.size() + lw.dn_s.size() * sizeof(float);
    b += lw.post_attn_norm_w.size() * sizeof(float) + lw.post_ffn_norm_w.size() * sizeof(float);
    b += lw.q_norm_w.size() * sizeof(float) + lw.k_norm_w.size() * sizeof(float);
  }
  return b;
}

void VisionEncoder::unload_weights() const {
  std::shared_ptr<const VisionWeights> dropped;
  {
    std::lock_guard lk(load_mu_);
    if (!lazy_mode_) return;
    dropped = std::move(weights_);
  }
}

std::vector<float> VisionEncoder::interpolate_pos_embed(int gh, int gw) const {
  const auto w = acquire_weights();
  return interpolate_pos_embed_impl(*w, gh, gw);
}

std::vector<float> VisionEncoder::interpolate_pos_embed_impl(const VisionWeights& w, int gh, int gw) const {
  const int H = cfg_.hidden_size;
  const int m = cfg_.spatial_merge_size;
  const int S = static_cast<int>(std::llround(std::sqrt(static_cast<double>(cfg_.num_position_embeddings))));
  const int n_patches = gh * gw;
  std::vector<float> out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));

  int p = 0;
  for (int by = 0; by < gh / m; ++by) {
    for (int bx = 0; bx < gw / m; ++bx) {
      for (int dy = 0; dy < m; ++dy) {
        for (int dx = 0; dx < m; ++dx) {
          const int row = by * m + dy;
          const int col = bx * m + dx;
          // Exact align_corners=true bilinear interpolation matching HuggingFace fast_pos_embed_interpolate
          const double fy = (gh > 1) ? static_cast<double>(row) * static_cast<double>(S - 1) / static_cast<double>(gh - 1) : 0.0;
          const double fx = (gw > 1) ? static_cast<double>(col) * static_cast<double>(S - 1) / static_cast<double>(gw - 1) : 0.0;
          const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, S - 1);
          const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, S - 1);
          const int y1 = std::min(y0 + 1, S - 1);
          const int x1 = std::min(x0 + 1, S - 1);
          const float wy1 = static_cast<float>(fy - static_cast<double>(y0));
          const float wx1 = static_cast<float>(fx - static_cast<double>(x0));
          const float wy0 = 1.0f - wy1;
          const float wx0 = 1.0f - wx1;
          const float w00 = wy0 * wx0;
          const float w01 = wy0 * wx1;
          const float w10 = wy1 * wx0;
          const float w11 = wy1 * wx1;

          const float* p00 = w.pos_embd.data() + static_cast<size_t>(y0 * S + x0) * static_cast<size_t>(H);
          const float* p01 = w.pos_embd.data() + static_cast<size_t>(y0 * S + x1) * static_cast<size_t>(H);
          const float* p10 = w.pos_embd.data() + static_cast<size_t>(y1 * S + x0) * static_cast<size_t>(H);
          const float* p11 = w.pos_embd.data() + static_cast<size_t>(y1 * S + x1) * static_cast<size_t>(H);
          float* dst = out.data() + static_cast<size_t>(p) * static_cast<size_t>(H);
          for (int i = 0; i < H; ++i) {
            dst[i] = w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
          }
          ++p;
        }
      }
    }
  }
  return out;
}

void VisionEncoder::build_vision_rope_2d(int gh, int gw,
                                         std::vector<float>& cos_out,
                                         std::vector<float>& sin_out) const {
  const int m = cfg_.spatial_merge_size;
  const int half = cfg_.d_head / 2;   // 36
  const int quarter = half / 2;       // 18
  const int n_patches = gh * gw;
  std::vector<double> inv_freq(static_cast<size_t>(quarter));
  for (int k = 0; k < quarter; ++k) {
    inv_freq[static_cast<size_t>(k)] = 1.0 / std::pow(10000.0, static_cast<double>(2 * k) / static_cast<double>(half));
  }

  cos_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));
  sin_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));

  int p = 0;
  for (int by = 0; by < gh / m; ++by) {
    for (int bx = 0; bx < gw / m; ++bx) {
      for (int dy = 0; dy < m; ++dy) {
        for (int dx = 0; dx < m; ++dx) {
          const double row = static_cast<double>(by * m + dy);
          const double col = static_cast<double>(bx * m + dx);
          float* c = cos_out.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
          float* s = sin_out.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
          for (int k = 0; k < quarter; ++k) {
            const double ah = row * inv_freq[static_cast<size_t>(k)];
            const double aw = col * inv_freq[static_cast<size_t>(k)];
            c[k] = static_cast<float>(std::cos(ah));
            s[k] = static_cast<float>(std::sin(ah));
            c[quarter + k] = static_cast<float>(std::cos(aw));
            s[quarter + k] = static_cast<float>(std::sin(aw));
          }
          ++p;
        }
      }
    }
  }
}

void VisionEncoder::build_pixtral_rope_2d(int gh, int gw,
                                          std::vector<float>& cos_out,
                                          std::vector<float>& sin_out) const {
  // Exact Mistral / Pixtral `precompute_freqs_cis_2d` (and llama.cpp `build_pixtral` with interleave_freq=true):
  //   inv_freq[i] = 1 / theta^(2*i / DH) for i in [0..DH/2)
  //   h_freqs = inv_freq[0::2] (DH/4), w_freqs = inv_freq[1::2] (DH/4)
  //   freqs_hw = [row * h_freqs, col * w_freqs] (DH/2), applied to adjacent complex pairs (2*i, 2*i+1).
  const int DH = cfg_.d_head;
  const int half = DH / 2;
  const int quarter = half / 2;
  const int n_patches = gh * gw;
  std::vector<double> inv_h(static_cast<size_t>(quarter));
  std::vector<double> inv_w(static_cast<size_t>(quarter));
  for (int k = 0; k < quarter; ++k) {
    inv_h[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(cfg_.rope_theta), static_cast<double>(4 * k) / static_cast<double>(DH));
    inv_w[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(cfg_.rope_theta), static_cast<double>(4 * k + 2) / static_cast<double>(DH));
  }
  cos_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));
  sin_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));
  for (int row = 0; row < gh; ++row) {
    for (int col = 0; col < gw; ++col) {
      const size_t p = static_cast<size_t>(row * gw + col);
      float* c = cos_out.data() + p * static_cast<size_t>(half);
      float* s = sin_out.data() + p * static_cast<size_t>(half);
      for (int k = 0; k < quarter; ++k) {
        const double ah = static_cast<double>(row) * inv_h[static_cast<size_t>(k)];
        const double aw = static_cast<double>(col) * inv_w[static_cast<size_t>(k)];
        c[k] = static_cast<float>(std::cos(ah));
        s[k] = static_cast<float>(std::sin(ah));
        c[quarter + k] = static_cast<float>(std::cos(aw));
        s[quarter + k] = static_cast<float>(std::sin(aw));
      }
    }
  }
}

void VisionEncoder::forward_cpu(const VisionWeights& w,
                                const float* patches,
                                const float* pos_emb,
                                const float* rope_cos,
                                const float* rope_sin,
                                int n_patches,
                                int n_merged,
                                float* out_embeds) const {
  const int H = cfg_.hidden_size;
  const int NH = cfg_.n_head;
  const int DH = cfg_.d_head;
  const int half = DH / 2;
  const int FF = cfg_.intermediate_size;
  const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
  const int mdim = H * cfg_.spatial_merge_size * cfg_.spatial_merge_size;
  const int odim = cfg_.projection_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(DH));

  std::vector<float> x(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> norm(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> qkv(static_cast<size_t>(n_patches) * static_cast<size_t>(3 * H));
  std::vector<float> attn_out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> proj(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> ffn_h(static_cast<size_t>(n_patches) * static_cast<size_t>(FF));

  // Patch embed + learned 2D position embedding
  cpu_linear_f16w(patches, w.patch_w.data(), w.patch_b.data(), n_patches, pdim, H, x.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += pos_emb[i];

  // 27 ViT layers
  for (int l = 0; l < cfg_.n_layer; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];

    // LN1 + QKV
    cpu_layernorm(x.data(), lw.ln1_w.data(), lw.ln1_b.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.qkv_w.data(), lw.qkv_b.data(), n_patches, H, 3 * H, qkv.data());

    // Apply 2D Vision RoPE in-place to Q and K (contiguous [Q(H) | K(H) | V(H)] per patch)
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      for (int p = r0; p < r1; ++p) {
        float* qp = qkv.data() + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
        float* kp = qp + H;
        const float* cp = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(half);
        const float* sp = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(half);
        for (int h = 0; h < NH; ++h) {
          float* qh = qp + h * DH;
          float* kh = kp + h * DH;
          for (int i = 0; i < half; ++i) {
            const float c = cp[i], s = sp[i];
            const float q1 = qh[i], q2 = qh[i + half];
            qh[i] = q1 * c - q2 * s;
            qh[i + half] = q2 * c + q1 * s;
            const float k1 = kh[i], k2 = kh[i + half];
            kh[i] = k1 * c - k2 * s;
            kh[i + half] = k2 * c + k1 * s;
          }
        }
      }
    });

    // Full bidirectional multi-head self-attention (online softmax per query)
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      std::vector<float> scores(static_cast<size_t>(n_patches));
      for (int qi = r0; qi < r1; ++qi) {
        const float* qrow = qkv.data() + static_cast<size_t>(qi) * static_cast<size_t>(3 * H);
        float* orow = attn_out.data() + static_cast<size_t>(qi) * static_cast<size_t>(H);
        for (int h = 0; h < NH; ++h) {
          const float* qh = qrow + h * DH;
          float max_s = -std::numeric_limits<float>::infinity();
          for (int kj = 0; kj < n_patches; ++kj) {
            const float* kh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + H + h * DH;
            float dot = 0.f;
            for (int d = 0; d < DH; ++d) dot += qh[d] * kh[d];
            dot *= scale;
            scores[static_cast<size_t>(kj)] = dot;
            if (dot > max_s) max_s = dot;
          }
          double sum_e = 0.0;
          for (int kj = 0; kj < n_patches; ++kj) {
            const float e = std::exp(scores[static_cast<size_t>(kj)] - max_s);
            scores[static_cast<size_t>(kj)] = e;
            sum_e += static_cast<double>(e);
          }
          const float inv_e = static_cast<float>(1.0 / sum_e);
          float* oh = orow + h * DH;
          std::memset(oh, 0, static_cast<size_t>(DH) * sizeof(float));
          for (int kj = 0; kj < n_patches; ++kj) {
            const float p = scores[static_cast<size_t>(kj)] * inv_e;
            const float* vh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + 2 * H + h * DH;
            for (int d = 0; d < DH; ++d) oh[d] += p * vh[d];
          }
        }
      }
    });

    // O projection + residual 1
    cpu_linear_f16w(attn_out.data(), lw.out_w.data(), lw.out_b.data(), n_patches, H, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    // LN2 + FFN (gelu_pytorch_tanh) + residual 2
    cpu_layernorm(x.data(), lw.ln2_w.data(), lw.ln2_b.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.up_w.data(), lw.up_b.data(), n_patches, H, FF, ffn_h.data());
    if (cfg_.use_gelu) {
      for (float& v : ffn_h) v = gelu_pytorch_tanh(v);
    } else {
      for (float& v : ffn_h) v = gelu_erf(v);
    }
    cpu_linear_f16w(ffn_h.data(), lw.dn_w.data(), lw.dn_b.data(), n_patches, FF, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
  }

  // Post LayerNorm (applied per patch before 2x2 spatial merge)
  if (cfg_.has_post_ln) {
    cpu_layernorm(x.data(), w.post_ln_w.data(), w.post_ln_b.data(), n_patches, H, cfg_.ln_eps, norm.data());
    x.swap(norm);
  }

  // Spatial 2x2 patch merger: x is already in spatial-merge order so reshaping [n_patches, H] -> [n_merged, mdim]
  // directly concatenates each 2x2 block. mm.0 -> GELU -> mm.2 -> out_embeds [n_merged, projection_dim].
  std::vector<float> mm_h(static_cast<size_t>(n_merged) * static_cast<size_t>(mdim));
  cpu_linear_f16w(x.data(), w.mm0_w.data(), w.mm0_b.data(), n_merged, mdim, mdim, mm_h.data());
  for (float& v : mm_h) v = gelu_erf(v);
  cpu_linear_f16w(mm_h.data(), w.mm2_w.data(), w.mm2_b.data(), n_merged, mdim, odim, out_embeds);
}

void VisionEncoder::forward_cpu_gemma4(const VisionWeights& w,
                                       const float* patches,
                                       const float* pos_emb,
                                       const float* rope_cos,
                                       const float* rope_sin,
                                       int grid_h,
                                       int grid_w,
                                       int n_patches,
                                       int n_merged,
                                       float* out_embeds) const {
  const int H = cfg_.hidden_size;
  const int NH = cfg_.n_head;
  const int DH = cfg_.d_head;
  const int spatial = DH / 2;
  const int nf = spatial / 2;
  const int FF = cfg_.intermediate_size;
  const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
  const int odim = cfg_.projection_dim;
  const int pool_k = cfg_.spatial_merge_size;

  std::vector<float> x(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> norm(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> qkv(static_cast<size_t>(n_patches) * static_cast<size_t>(3 * H));
  std::vector<float> attn_out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> proj(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> proj_norm(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> ffn_gu(static_cast<size_t>(n_patches) * static_cast<size_t>(2 * FF));
  std::vector<float> ffn_act(static_cast<size_t>(n_patches) * static_cast<size_t>(FF));

  cpu_linear_f16w(patches, w.patch_w.data(), w.patch_b.empty() ? nullptr : w.patch_b.data(), n_patches, pdim, H, x.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += pos_emb[i];

  auto rms_head_inplace = [&](float* v, const float* w_opt) {
    double sq = 0.0;
    for (int d = 0; d < DH; ++d) sq += static_cast<double>(v[d]) * static_cast<double>(v[d]);
    const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(DH) + static_cast<double>(cfg_.ln_eps)));
    for (int d = 0; d < DH; ++d) v[d] = v[d] * inv * (w_opt ? w_opt[d] : 1.0f);
  };

  for (int l = 0; l < cfg_.n_layer; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    cpu_rmsnorm(x.data(), lw.ln1_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.qkv_w.data(), nullptr, n_patches, H, 3 * H, qkv.data());

    // Per-head Q/K RMSNorm + weightless V RMSNorm + 2D Axial RoPE
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      for (int p = r0; p < r1; ++p) {
        float* row = qkv.data() + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
        const float* cp = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(DH);
        const float* sp = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(DH);
        for (int h = 0; h < NH; ++h) {
          float* qh = row + h * DH;
          float* kh = row + H + h * DH;
          float* vh = row + 2 * H + h * DH;
          rms_head_inplace(qh, lw.q_norm_w.data());
          rms_head_inplace(kh, lw.k_norm_w.data());
          rms_head_inplace(vh, nullptr);
          for (int k = 0; k < nf; ++k) {
            const float cx = cp[k], sx = sp[k];
            const float qx0 = qh[k], qx1 = qh[k + nf];
            qh[k] = qx0 * cx - qx1 * sx;
            qh[k + nf] = qx1 * cx + qx0 * sx;
            const float kx0 = kh[k], kx1 = kh[k + nf];
            kh[k] = kx0 * cx - kx1 * sx;
            kh[k + nf] = kx1 * cx + kx0 * sx;

            const float cy = cp[spatial + k], sy = sp[spatial + k];
            const float qy0 = qh[spatial + k], qy1 = qh[spatial + k + nf];
            qh[spatial + k] = qy0 * cy - qy1 * sy;
            qh[spatial + k + nf] = qy1 * cy + qy0 * sy;
            const float ky0 = kh[spatial + k], ky1 = kh[spatial + k + nf];
            kh[spatial + k] = ky0 * cy - ky1 * sy;
            kh[spatial + k + nf] = ky1 * cy + ky0 * sy;
          }
        }
      }
    });

    // Bidirectional self-attention with scale = 1.0f
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      std::vector<float> scores(static_cast<size_t>(n_patches));
      for (int qi = r0; qi < r1; ++qi) {
        const float* qrow = qkv.data() + static_cast<size_t>(qi) * static_cast<size_t>(3 * H);
        float* orow = attn_out.data() + static_cast<size_t>(qi) * static_cast<size_t>(H);
        for (int h = 0; h < NH; ++h) {
          const float* qh = qrow + h * DH;
          float max_s = -std::numeric_limits<float>::infinity();
          for (int kj = 0; kj < n_patches; ++kj) {
            const float* kh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + H + h * DH;
            float dot = 0.f;
            for (int d = 0; d < DH; ++d) dot += qh[d] * kh[d];
            scores[static_cast<size_t>(kj)] = dot;
            if (dot > max_s) max_s = dot;
          }
          double sum_e = 0.0;
          for (int kj = 0; kj < n_patches; ++kj) {
            const float e = std::exp(scores[static_cast<size_t>(kj)] - max_s);
            scores[static_cast<size_t>(kj)] = e;
            sum_e += static_cast<double>(e);
          }
          const float inv_e = static_cast<float>(1.0 / sum_e);
          float* oh = orow + h * DH;
          std::memset(oh, 0, static_cast<size_t>(DH) * sizeof(float));
          for (int kj = 0; kj < n_patches; ++kj) {
            const float pv = scores[static_cast<size_t>(kj)] * inv_e;
            const float* vh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + 2 * H + h * DH;
            for (int d = 0; d < DH; ++d) oh[d] += pv * vh[d];
          }
        }
      }
    });

    cpu_linear_f16w(attn_out.data(), lw.out_w.data(), nullptr, n_patches, H, H, proj.data());
    cpu_rmsnorm(proj.data(), lw.post_attn_norm_w.data(), n_patches, H, cfg_.ln_eps, proj_norm.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj_norm[i];

    cpu_rmsnorm(x.data(), lw.ln2_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.up_w.data(), nullptr, n_patches, H, 2 * FF, ffn_gu.data());
    for (int p = 0; p < n_patches; ++p) {
      const float* gu = ffn_gu.data() + static_cast<size_t>(p) * static_cast<size_t>(2 * FF);
      float* dst = ffn_act.data() + static_cast<size_t>(p) * static_cast<size_t>(FF);
      for (int i = 0; i < FF; ++i) dst[i] = gelu_pytorch_tanh(gu[i]) * gu[FF + i];
    }
    cpu_linear_f16w(ffn_act.data(), lw.dn_w.data(), nullptr, n_patches, FF, H, proj.data());
    cpu_rmsnorm(proj.data(), lw.post_ffn_norm_w.data(), n_patches, H, cfg_.ln_eps, proj_norm.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj_norm[i];
  }

  // k x k Spatial Avg-Pool * sqrt(H) + optional standardize + weightless RMSNorm -> projection [odim, H]
  const int out_h = grid_h / pool_k;
  const int out_w = grid_w / pool_k;
  const float sqrt_h = std::sqrt(static_cast<float>(H));
  const float inv_k2 = 1.0f / static_cast<float>(pool_k * pool_k);
  const bool has_std = !w.std_bias.empty() && !w.std_scale.empty();
  std::vector<float> pooled(static_cast<size_t>(n_merged) * static_cast<size_t>(H), 0.f);
  for (int oh = 0; oh < out_h; ++oh) {
    for (int ow = 0; ow < out_w; ++ow) {
      float* dst = pooled.data() + static_cast<size_t>(oh * out_w + ow) * static_cast<size_t>(H);
      for (int dy = 0; dy < pool_k; ++dy) {
        for (int dx = 0; dx < pool_k; ++dx) {
          const float* src = x.data() + static_cast<size_t>((oh * pool_k + dy) * grid_w + (ow * pool_k + dx)) * static_cast<size_t>(H);
          for (int d = 0; d < H; ++d) dst[d] += src[d];
        }
      }
      for (int d = 0; d < H; ++d) {
        float v = dst[d] * inv_k2 * sqrt_h;
        if (has_std) v = (v - w.std_bias[static_cast<size_t>(d)]) * w.std_scale[static_cast<size_t>(d)];
        dst[d] = v;
      }
    }
  }
  std::vector<float> pooled_norm(pooled.size());
  cpu_rmsnorm(pooled.data(), nullptr, n_merged, H, cfg_.ln_eps, pooled_norm.data());
  cpu_linear_f16w(pooled_norm.data(), w.mm2_w.data(), w.mm2_b.empty() ? nullptr : w.mm2_b.data(),
                  n_merged, H, odim, out_embeds);
}

void VisionEncoder::forward_cpu_mistral5(const VisionWeights& w,
                                         const float* patches,
                                         const float* rope_cos,
                                         const float* rope_sin,
                                         int grid_h,
                                         int grid_w,
                                         int n_patches,
                                         int n_merged,
                                         float* out_embeds) const {
  const int H = cfg_.hidden_size;
  const int NH = cfg_.n_head;
  const int DH = cfg_.d_head;
  const int half = DH / 2;
  const int FF = cfg_.intermediate_size;
  const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
  const int s = cfg_.spatial_merge_size;
  const int mdim = H * s * s;
  const int odim = cfg_.projection_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(DH));

  std::vector<float> x(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> norm(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> qkv(static_cast<size_t>(n_patches) * static_cast<size_t>(3 * H));
  std::vector<float> attn_out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> proj(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> ffn_gu(static_cast<size_t>(n_patches) * static_cast<size_t>(2 * FF));
  std::vector<float> ffn_act(static_cast<size_t>(n_patches) * static_cast<size_t>(FF));

  // 1) Patch Conv + ln_pre RMSNorm
  cpu_linear_f16w(patches, w.patch_w.data(), w.patch_b.empty() ? nullptr : w.patch_b.data(), n_patches, pdim, H, x.data());
  if (!w.pre_ln_w.empty()) {
    cpu_rmsnorm(x.data(), w.pre_ln_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    x.swap(norm);
  }

  // 2) Pixtral ViT layers (RMSNorm -> QKV -> 2D RoPE -> BiDir Attn -> Wo -> RMSNorm -> SwiGLU)
  for (int l = 0; l < cfg_.n_layer; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    const VisionWeightQuant wq = lw.weight_quant;
    cpu_rmsnorm(x.data(), lw.ln1_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_quant(norm.data(), wq,
                     lw.qkv_w.empty() ? nullptr : lw.qkv_w.data(),
                     lw.qkv_q.empty() ? nullptr : lw.qkv_q.data(),
                     lw.qkv_s.empty() ? nullptr : lw.qkv_s.data(),
                     nullptr, n_patches, H, 3 * H, qkv.data());

    parallel_for_rows(n_patches, [&](int r0, int r1) {
      for (int p = r0; p < r1; ++p) {
        float* qp = qkv.data() + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
        float* kp = qp + H;
        const float* cp = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(half);
        const float* sp = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(half);
        for (int h = 0; h < NH; ++h) {
          float* qh = qp + h * DH;
          float* kh = kp + h * DH;
          // Pixtral native Mistral / llama.cpp GGUF layout uses adjacent complex pairs (2*i, 2*i+1).
          for (int i = 0; i < half; ++i) {
            const float cv = cp[i], sv = sp[i];
            const float q0 = qh[2 * i], q1 = qh[2 * i + 1];
            qh[2 * i] = q0 * cv - q1 * sv;
            qh[2 * i + 1] = q0 * sv + q1 * cv;
            const float k0 = kh[2 * i], k1 = kh[2 * i + 1];
            kh[2 * i] = k0 * cv - k1 * sv;
            kh[2 * i + 1] = k0 * sv + k1 * cv;
          }
        }
      }
    });

    parallel_for_rows(n_patches, [&](int r0, int r1) {
      std::vector<float> scores(static_cast<size_t>(n_patches));
      for (int qi = r0; qi < r1; ++qi) {
        const float* qrow = qkv.data() + static_cast<size_t>(qi) * static_cast<size_t>(3 * H);
        float* orow = attn_out.data() + static_cast<size_t>(qi) * static_cast<size_t>(H);
        for (int h = 0; h < NH; ++h) {
          const float* qh = qrow + h * DH;
          float max_s = -std::numeric_limits<float>::infinity();
          for (int kj = 0; kj < n_patches; ++kj) {
            const float* kh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + H + h * DH;
            float dot = 0.f;
            for (int d = 0; d < DH; ++d) dot += qh[d] * kh[d];
            dot *= scale;
            scores[static_cast<size_t>(kj)] = dot;
            if (dot > max_s) max_s = dot;
          }
          double sum_e = 0.0;
          for (int kj = 0; kj < n_patches; ++kj) {
            const float e = std::exp(scores[static_cast<size_t>(kj)] - max_s);
            scores[static_cast<size_t>(kj)] = e;
            sum_e += static_cast<double>(e);
          }
          const float inv_e = static_cast<float>(1.0 / sum_e);
          float* oh = orow + h * DH;
          std::memset(oh, 0, static_cast<size_t>(DH) * sizeof(float));
          for (int kj = 0; kj < n_patches; ++kj) {
            const float pv = scores[static_cast<size_t>(kj)] * inv_e;
            const float* vh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + 2 * H + h * DH;
            for (int d = 0; d < DH; ++d) oh[d] += pv * vh[d];
          }
        }
      }
    });

    cpu_linear_quant(attn_out.data(), wq,
                     lw.out_w.empty() ? nullptr : lw.out_w.data(),
                     lw.out_q.empty() ? nullptr : lw.out_q.data(),
                     lw.out_s.empty() ? nullptr : lw.out_s.data(),
                     nullptr, n_patches, H, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    cpu_rmsnorm(x.data(), lw.ln2_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_quant(norm.data(), wq,
                     lw.up_w.empty() ? nullptr : lw.up_w.data(),
                     lw.up_q.empty() ? nullptr : lw.up_q.data(),
                     lw.up_s.empty() ? nullptr : lw.up_s.data(),
                     nullptr, n_patches, H, 2 * FF, ffn_gu.data());
    for (int p = 0; p < n_patches; ++p) {
      const float* gu = ffn_gu.data() + static_cast<size_t>(p) * static_cast<size_t>(2 * FF);
      float* dst = ffn_act.data() + static_cast<size_t>(p) * static_cast<size_t>(FF);
      for (int i = 0; i < FF; ++i) dst[i] = silu_f32(gu[i]) * gu[FF + i];
    }
    cpu_linear_quant(ffn_act.data(), wq,
                     lw.dn_w.empty() ? nullptr : lw.dn_w.data(),
                     lw.dn_q.empty() ? nullptr : lw.dn_q.data(),
                     lw.dn_s.empty() ? nullptr : lw.dn_s.data(),
                     nullptr, n_patches, FF, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
  }

  // 3) pre_mm_projector_norm (RMSNorm)
  if (!w.post_ln_w.empty()) {
    cpu_rmsnorm(x.data(), w.post_ln_w.data(), n_patches, H, cfg_.ln_eps, norm.data());
    x.swap(norm);
  }

  // 4) Mistral3PatchMerger (exact F.unfold channel-major [c, dy, dx] -> merging_layer [H, H*s*s])
  const VisionWeightQuant wq = cfg_.weight_quant;
  std::vector<float> merged(static_cast<size_t>(n_merged) * static_cast<size_t>(H));
  if (s > 1 && (!w.mm_merger_w.empty() || !w.mm_merger_q.empty())) {
    const int mh_n = grid_h / s;
    const int mw_n = grid_w / s;
    const int s2 = s * s;
    std::vector<float> unfolded(static_cast<size_t>(n_merged) * static_cast<size_t>(mdim));
    for (int mh = 0; mh < mh_n; ++mh) {
      for (int mw = 0; mw < mw_n; ++mw) {
        float* dst = unfolded.data() + static_cast<size_t>(mh * mw_n + mw) * static_cast<size_t>(mdim);
        for (int c = 0; c < H; ++c) {
          for (int dy = 0; dy < s; ++dy) {
            for (int dx = 0; dx < s; ++dx) {
              const int p = (mh * s + dy) * grid_w + (mw * s + dx);
              dst[c * s2 + dy * s + dx] = x[static_cast<size_t>(p) * static_cast<size_t>(H) + static_cast<size_t>(c)];
            }
          }
        }
      }
    }
    cpu_linear_quant(unfolded.data(), wq,
                     w.mm_merger_w.empty() ? nullptr : w.mm_merger_w.data(),
                     w.mm_merger_q.empty() ? nullptr : w.mm_merger_q.data(),
                     w.mm_merger_s.empty() ? nullptr : w.mm_merger_s.data(),
                     nullptr, n_merged, mdim, H, merged.data());
  } else {
    merged = std::move(x);
  }

  // 5) vision_language_adapter: w_in [OD, H] -> GELU -> w_out [OD, OD]
  std::vector<float> mm_h(static_cast<size_t>(n_merged) * static_cast<size_t>(odim));
  cpu_linear_quant(merged.data(), wq,
                   w.mm0_w.empty() ? nullptr : w.mm0_w.data(),
                   w.mm0_q.empty() ? nullptr : w.mm0_q.data(),
                   w.mm0_s.empty() ? nullptr : w.mm0_s.data(),
                   w.mm0_b.empty() ? nullptr : w.mm0_b.data(),
                   n_merged, H, odim, mm_h.data());
  if (cfg_.projector_gelu_tanh) {
    for (float& v : mm_h) v = gelu_pytorch_tanh(v);
  } else {
    for (float& v : mm_h) v = gelu_erf(v);
  }
  cpu_linear_quant(mm_h.data(), wq,
                   w.mm2_w.empty() ? nullptr : w.mm2_w.data(),
                   w.mm2_q.empty() ? nullptr : w.mm2_q.data(),
                   w.mm2_s.empty() ? nullptr : w.mm2_s.data(),
                   w.mm2_b.empty() ? nullptr : w.mm2_b.data(),
                   n_merged, odim, odim, out_embeds);
}

VisionCacheStats VisionEncoder::cache_stats() const {
  std::lock_guard lk(cache_mu_);
  return VisionCacheStats{cache_hits_, cache_misses_, cache_lru_.size(), cache_cap_};
}

void VisionEncoder::clear_cache() const {
  std::lock_guard lk(cache_mu_);
  cache_map_.clear();
  cache_lru_.clear();
}

bool VisionEncoder::cache_lookup(const std::string& key, VisionSpan& out, bool* ran_cuda_out) const {
  if (cache_cap_ == 0) return false;
  std::lock_guard lk(cache_mu_);
  const auto it = cache_map_.find(key);
  if (it == cache_map_.end()) {
    ++cache_misses_;
    return false;
  }
  cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
  out = it->second->span;
  out.token_offset = 0;
  if (ran_cuda_out) *ran_cuda_out = it->second->ran_cuda;
  ++cache_hits_;
  return true;
}

void VisionEncoder::cache_store(const std::string& key, const VisionSpan& span, bool ran_cuda) const {
  if (cache_cap_ == 0) return;
  std::lock_guard lk(cache_mu_);
  const auto it = cache_map_.find(key);
  if (it != cache_map_.end()) {
    it->second->span = span;
    it->second->span.token_offset = 0;
    it->second->ran_cuda = ran_cuda;
    cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
    return;
  }
  while (cache_lru_.size() >= cache_cap_) {
    cache_map_.erase(cache_lru_.back().key);
    cache_lru_.pop_back();
  }
  VisionSpan stored = span;
  stored.token_offset = 0;
  cache_lru_.push_front(CacheEntry{key, std::move(stored), ran_cuda});
  cache_map_.emplace(cache_lru_.front().key, cache_lru_.begin());
}

VisionSpan VisionEncoder::encode_image_impl(const RgbImage& img,
                                            const std::string& digest_hex,
                                            int64_t max_px,
                                            int cuda_device,
                                            bool* ran_cuda_out) const {
  const auto w = acquire_weights();
  if (cfg_.vision_arch == VisionArch::Mistral5) {
    const PixtralPatchBatch pb = preprocess_pixtral_image(
        img, cfg_.patch_size, cfg_.spatial_merge_size, cfg_.default_image_size,
        max_px, cfg_.image_mean, cfg_.image_std);
    const int n_patches = pb.num_patches;
    const int n_merged = pb.num_merged_tokens;
    const int H = cfg_.hidden_size;
    const int s = cfg_.spatial_merge_size;

    std::vector<float> rope_cos, rope_sin;
    build_pixtral_rope_2d(pb.grid_h, pb.grid_w, rope_cos, rope_sin);

    auto embeds = std::make_shared<std::vector<float>>(
        static_cast<size_t>(n_merged) * static_cast<size_t>(cfg_.projection_dim));
    bool ran_cuda = false;
    if (cuda_device >= 0) {
      if (auto fn = get_cuda_vision_forward()) {
        VisionCudaRequest req;
        req.vision_arch = VisionArch::Mistral5;
        req.weight_quant = cfg_.weight_quant;
        req.device = cuda_device;
        req.n_patches = n_patches;
        req.n_merged = n_merged;
        req.grid_h = pb.grid_h;
        req.grid_w = pb.grid_w;
        req.pool_k = s;
        req.n_layer = cfg_.n_layer;
        req.hidden = H;
        req.n_head = cfg_.n_head;
        req.d_head = cfg_.d_head;
        req.inter = cfg_.intermediate_size;
        req.merge_dim = H * s * s;
        req.out_dim = cfg_.projection_dim;
        req.patch_dim = pb.patch_dim;
        req.ln_eps = cfg_.ln_eps;
        req.use_gelu_tanh = cfg_.projector_gelu_tanh;
        req.patches = pb.patches.data();
        req.pos_emb = nullptr;
        req.rope_cos = rope_cos.data();
        req.rope_sin = rope_sin.data();
        req.patch_w = w->patch_w.data();
        req.patch_b = w->patch_b.empty() ? nullptr : w->patch_b.data();
        req.pre_ln_w = w->pre_ln_w.empty() ? nullptr : w->pre_ln_w.data();
        req.layers = w->layers.data();
        req.post_ln_w = w->post_ln_w.empty() ? nullptr : w->post_ln_w.data();
        req.mm_merger_w = w->mm_merger_w.empty() ? nullptr : w->mm_merger_w.data();
        req.mm_merger_q = w->mm_merger_q.empty() ? nullptr : w->mm_merger_q.data();
        req.mm_merger_s = w->mm_merger_s.empty() ? nullptr : w->mm_merger_s.data();
        req.mm0_w = w->mm0_w.empty() ? nullptr : w->mm0_w.data();
        req.mm0_q = w->mm0_q.empty() ? nullptr : w->mm0_q.data();
        req.mm0_s = w->mm0_s.empty() ? nullptr : w->mm0_s.data();
        req.mm0_b = w->mm0_b.empty() ? nullptr : w->mm0_b.data();
        req.mm2_w = w->mm2_w.empty() ? nullptr : w->mm2_w.data();
        req.mm2_q = w->mm2_q.empty() ? nullptr : w->mm2_q.data();
        req.mm2_s = w->mm2_s.empty() ? nullptr : w->mm2_s.data();
        req.mm2_b = w->mm2_b.empty() ? nullptr : w->mm2_b.data();
        req.out_embeds = embeds->data();
        std::string cuda_err;
        ran_cuda = fn(req, &cuda_err);
        if (!ran_cuda && !cuda_err.empty()) {
          std::fprintf(stderr, "vx: mistral5 vision CUDA fallback to CPU (%s)\n", cuda_err.c_str());
        }
      }
    }
    if (!ran_cuda) {
      forward_cpu_mistral5(*w, pb.patches.data(), rope_cos.data(), rope_sin.data(),
                           pb.grid_h, pb.grid_w, n_patches, n_merged, embeds->data());
    }
    if (ran_cuda_out) *ran_cuda_out = ran_cuda;
    VisionSpan span;
    span.token_offset = 0;
    span.n_tokens = n_merged;
    span.embed_offset = 0;
    span.grid_t = 1;
    span.grid_h = pb.grid_h;
    span.grid_w = pb.grid_w;
    span.merge_size = s;
    span.hidden_dim = cfg_.projection_dim;
    span.embeds = std::move(embeds);
    span.digest_hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
    return span;
  }

  if (cfg_.vision_arch == VisionArch::Gemma4) {
    const int pool_k = cfg_.spatial_merge_size;
    const int side_mult = cfg_.patch_size * pool_k;
    int max_soft = cfg_.default_output_length;
    if (max_pixels_explicit_ && side_mult > 0) {
      max_soft = std::max(1, static_cast<int>(max_px / (static_cast<int64_t>(side_mult) * side_mult)));
    }
    const Gemma4PatchBatch pb = preprocess_gemma4_image(img, cfg_.patch_size, pool_k, max_soft);
    const int n_patches = pb.num_patches;
    const int n_merged = pb.num_merged_tokens;
    const int H = cfg_.hidden_size;
    const int DH = cfg_.d_head;
    const int pos_sz = cfg_.position_embedding_size;

    // 2D factorized position table lookup: pos_emb[y*W+x] = table[0][x] + table[1][y]
    std::vector<float> pos_emb(static_cast<size_t>(n_patches) * static_cast<size_t>(H), 0.f);
    for (int y = 0; y < pb.grid_h; ++y) {
      const int cy = std::clamp(y, 0, pos_sz - 1);
      const float* py = w->pos_embd.data() + static_cast<size_t>(pos_sz + cy) * static_cast<size_t>(H);
      for (int x = 0; x < pb.grid_w; ++x) {
        const int cx = std::clamp(x, 0, pos_sz - 1);
        const float* px = w->pos_embd.data() + static_cast<size_t>(cx) * static_cast<size_t>(H);
        float* dst = pos_emb.data() + static_cast<size_t>(y * pb.grid_w + x) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) dst[d] = px[d] + py[d];
      }
    }

    // 2D Axial RoPE matching Gemma4VisionRotaryEmbedding: [x(0..d/4), x(0..d/4), y(0..d/4), y(0..d/4)]
    const int spatial = DH / 2;
    const int nf = spatial / 2;
    std::vector<double> inv_freq(static_cast<size_t>(nf));
    for (int k = 0; k < nf; ++k) {
      inv_freq[static_cast<size_t>(k)] =
          1.0 / std::pow(static_cast<double>(cfg_.rope_theta), static_cast<double>(2 * k) / static_cast<double>(spatial));
    }
    std::vector<float> rope_cos(static_cast<size_t>(n_patches) * static_cast<size_t>(DH));
    std::vector<float> rope_sin(static_cast<size_t>(n_patches) * static_cast<size_t>(DH));
    for (int y = 0; y < pb.grid_h; ++y) {
      for (int x = 0; x < pb.grid_w; ++x) {
        const size_t p = static_cast<size_t>(y * pb.grid_w + x);
        float* cr = rope_cos.data() + p * static_cast<size_t>(DH);
        float* sr = rope_sin.data() + p * static_cast<size_t>(DH);
        for (int k = 0; k < nf; ++k) {
          const double ax = static_cast<double>(x) * inv_freq[static_cast<size_t>(k)];
          const double ay = static_cast<double>(y) * inv_freq[static_cast<size_t>(k)];
          const float cx = static_cast<float>(std::cos(ax)), sx = static_cast<float>(std::sin(ax));
          const float cy = static_cast<float>(std::cos(ay)), sy = static_cast<float>(std::sin(ay));
          cr[k] = cx; cr[nf + k] = cx; cr[spatial + k] = cy; cr[spatial + nf + k] = cy;
          sr[k] = sx; sr[nf + k] = sx; sr[spatial + k] = sy; sr[spatial + nf + k] = sy;
        }
      }
    }

    auto embeds = std::make_shared<std::vector<float>>(
        static_cast<size_t>(n_merged) * static_cast<size_t>(cfg_.projection_dim));
    bool ran_cuda = false;
    if (cuda_device >= 0) {
      if (auto fn = get_cuda_vision_forward()) {
        VisionCudaRequest req;
        req.vision_arch = VisionArch::Gemma4;
        req.device = cuda_device;
        req.n_patches = n_patches;
        req.n_merged = n_merged;
        req.grid_h = pb.grid_h;
        req.grid_w = pb.grid_w;
        req.pool_k = pool_k;
        req.n_layer = cfg_.n_layer;
        req.hidden = H;
        req.n_head = cfg_.n_head;
        req.d_head = DH;
        req.inter = cfg_.intermediate_size;
        req.out_dim = cfg_.projection_dim;
        req.patch_dim = pb.patch_dim;
        req.ln_eps = cfg_.ln_eps;
        req.patches = pb.patches.data();
        req.pos_emb = pos_emb.data();
        req.rope_cos = rope_cos.data();
        req.rope_sin = rope_sin.data();
        req.patch_w = w->patch_w.data();
        req.patch_b = w->patch_b.empty() ? nullptr : w->patch_b.data();
        req.layers = w->layers.data();
        req.mm2_w = w->mm2_w.data();
        req.mm2_b = w->mm2_b.empty() ? nullptr : w->mm2_b.data();
        req.std_bias = w->std_bias.empty() ? nullptr : w->std_bias.data();
        req.std_scale = w->std_scale.empty() ? nullptr : w->std_scale.data();
        req.out_embeds = embeds->data();
        std::string cuda_err;
        ran_cuda = fn(req, &cuda_err);
        if (!ran_cuda && !cuda_err.empty()) {
          std::fprintf(stderr, "vx: gemma4 vision CUDA fallback to CPU (%s)\n", cuda_err.c_str());
        }
      }
    }
    if (!ran_cuda) {
      forward_cpu_gemma4(*w, pb.patches.data(), pos_emb.data(), rope_cos.data(), rope_sin.data(),
                         pb.grid_h, pb.grid_w, n_patches, n_merged, embeds->data());
    }
    if (ran_cuda_out) *ran_cuda_out = ran_cuda;
    VisionSpan span;
    span.token_offset = 0;
    span.n_tokens = n_merged;
    span.grid_t = 1;
    span.grid_h = pb.grid_h;
    span.grid_w = pb.grid_w;
    span.merge_size = pool_k;
    span.hidden_dim = cfg_.projection_dim;
    span.embeds = std::move(embeds);
    span.digest_hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
    return span;
  }

  const int factor = cfg_.patch_size * cfg_.spatial_merge_size;
  const auto [rh, rw] = smart_resize(img.height, img.width, factor, cfg_.min_pixels, max_px);
  const RgbImage resized = resize_bicubic_rgb(img, rw, rh);
  const PatchBatch pb = extract_spatial_merge_patches(
      resized, cfg_.patch_size, cfg_.spatial_merge_size, cfg_.image_mean, cfg_.image_std);

  const int n_patches = pb.grid_h * pb.grid_w;
  const int merge_unit = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
  const int n_merged = n_patches / merge_unit;

  const std::vector<float> pos_emb = interpolate_pos_embed_impl(*w, pb.grid_h, pb.grid_w);
  std::vector<float> rope_cos, rope_sin;
  build_vision_rope_2d(pb.grid_h, pb.grid_w, rope_cos, rope_sin);

  auto embeds = std::make_shared<std::vector<float>>(
      static_cast<size_t>(n_merged) * static_cast<size_t>(cfg_.projection_dim));

  bool ran_cuda = false;
  if (cuda_device >= 0) {
    if (auto fn = get_cuda_vision_forward()) {
      VisionCudaRequest req;
      req.device = cuda_device;
      req.n_patches = n_patches;
      req.n_merged = n_merged;
      req.n_layer = cfg_.n_layer;
      req.hidden = cfg_.hidden_size;
      req.n_head = cfg_.n_head;
      req.d_head = cfg_.d_head;
      req.inter = cfg_.intermediate_size;
      req.merge_dim = cfg_.hidden_size * merge_unit;
      req.out_dim = cfg_.projection_dim;
      req.patch_dim = 3 * cfg_.patch_size * cfg_.patch_size;
      req.ln_eps = cfg_.ln_eps;
      req.use_gelu_tanh = cfg_.use_gelu;
      req.patches = pb.patches.data();
      req.pos_emb = pos_emb.data();
      req.rope_cos = rope_cos.data();
      req.rope_sin = rope_sin.data();
      req.patch_w = w->patch_w.data();
      req.patch_b = w->patch_b.data();
      req.layers = w->layers.data();
      req.post_ln_w = cfg_.has_post_ln ? w->post_ln_w.data() : nullptr;
      req.post_ln_b = cfg_.has_post_ln ? w->post_ln_b.data() : nullptr;
      req.mm0_w = w->mm0_w.data();
      req.mm0_b = w->mm0_b.data();
      req.mm2_w = w->mm2_w.data();
      req.mm2_b = w->mm2_b.data();
      req.out_embeds = embeds->data();

      std::string cuda_err;
      ran_cuda = fn(req, &cuda_err);
      if (!ran_cuda && !cuda_err.empty()) {
        std::fprintf(stderr, "vx: vision CUDA fallback to CPU (%s)\n", cuda_err.c_str());
      }
    }
  }

  if (!ran_cuda) {
    forward_cpu(*w, pb.patches.data(), pos_emb.data(), rope_cos.data(), rope_sin.data(),
                n_patches, n_merged, embeds->data());
  }
  if (ran_cuda_out) *ran_cuda_out = ran_cuda;

  VisionSpan span;
  span.token_offset = 0;
  span.n_tokens = n_merged;
  span.grid_t = 1;
  span.grid_h = pb.grid_h;
  span.grid_w = pb.grid_w;
  span.merge_size = cfg_.spatial_merge_size;
  span.hidden_dim = cfg_.projection_dim;
  span.embeds = std::move(embeds);
  span.digest_hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
  return span;
}

void VisionEncoder::set_default_max_pixels(int64_t px) {
  const int64_t factor = static_cast<int64_t>(std::max(1, cfg_.patch_size)) *
                         static_cast<int64_t>(std::max(1, cfg_.spatial_merge_size));
  const int64_t min_allowed = std::max<int64_t>(256, 4 * factor * factor);
  const int64_t clamped = std::clamp<int64_t>(px, min_allowed, 16777216);
  cfg_.default_max_pixels = clamped;
  if (clamped < cfg_.min_pixels) cfg_.min_pixels = clamped;
  max_pixels_explicit_ = true;
  clear_cache();
}

VisionSpan VisionEncoder::encode_image(const RgbImage& img,
                                       const std::string& digest_hex,
                                       int64_t max_pixels_override,
                                       int cuda_device,
                                       bool* ran_cuda_out) const {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
    fail("vision: invalid RgbImage {}x{} ({} bytes)", img.width, img.height, img.rgb.size());
  }
  const int64_t max_px = resolve_max_pixels(max_pixels_override, cfg_.default_max_pixels, cfg_.min_pixels, max_pixels_explicit_);
  const std::string hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
  const char req_tag = (cuda_device >= 0 && get_cuda_vision_forward() != nullptr) ? 'g' : 'c';
  const char* pfx = digest_hex.empty() ? "r" : "ri";
  const std::string key = std::format("{}:{}:{}x{}:{}:{}", pfx, req_tag, img.width, img.height, hex, max_px);
  VisionSpan cached;
  if (cache_lookup(key, cached, ran_cuda_out)) return cached;
  bool ran_cuda = false;
  VisionSpan span = encode_image_impl(img, hex, max_px, cuda_device, &ran_cuda);
  if (ran_cuda_out) *ran_cuda_out = ran_cuda;
  const char actual_tag = ran_cuda ? 'g' : 'c';
  const std::string actual_key = std::format("{}:{}:{}x{}:{}:{}", pfx, actual_tag, img.width, img.height, hex, max_px);
  cache_store(actual_key, span, ran_cuda);
  if (actual_tag != req_tag) cache_store(key, span, ran_cuda);
  return span;
}

VisionSpan VisionEncoder::encode_bytes(const uint8_t* data,
                                       size_t len,
                                       int64_t max_pixels_override,
                                       int cuda_device,
                                       bool* ran_cuda_out) const {
  const int64_t max_px = resolve_max_pixels(max_pixels_override, cfg_.default_max_pixels, cfg_.min_pixels, max_pixels_explicit_);
  const std::string hex = sha256_hex_bytes(data, len);
  const char req_tag = (cuda_device >= 0 && get_cuda_vision_forward() != nullptr) ? 'g' : 'c';
  const std::string key = std::format("b:{}:{}:{}", req_tag, hex, max_px);
  VisionSpan cached;
  if (cache_lookup(key, cached, ran_cuda_out)) return cached;
  const RgbImage img = decode_image_bytes(data, len);
  bool ran_cuda = false;
  VisionSpan span = encode_image_impl(img, hex, max_px, cuda_device, &ran_cuda);
  if (ran_cuda_out) *ran_cuda_out = ran_cuda;
  const char actual_tag = ran_cuda ? 'g' : 'c';
  const std::string actual_key = std::format("b:{}:{}:{}", actual_tag, hex, max_px);
  cache_store(actual_key, span, ran_cuda);
  if (actual_tag != req_tag) cache_store(key, span, ran_cuda);
  return span;
}

}  // namespace vx::vision
