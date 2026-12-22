#include "ds41/ds41_engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <type_traits>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <set>
#include <unistd.h>
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif

#include "ds41/ds41_cpu_moe.h"
#include "ds41/ds41_gpu_sampler.cuh"
#include "ds41/ds41_kernels.cuh"
#include "ds41/ds41_plan.h"
#include "quant/nl3.h"
#include "quant/nvfp4.h"
#include "spec/philox.h"
#include "spec/sampler.h"

namespace vx::ds41 {

#if defined(__CUDACC__)
// Codex R5 P1-1: Compile-time guard verifying ds41_cuda_error_is_unrecoverable() matches CUDA 12.9 Runtime API enums.
static_assert(static_cast<int>(cudaErrorIllegalAddress) == 700, "cudaErrorIllegalAddress code mismatch");
static_assert(static_cast<int>(cudaErrorLaunchTimeout) == 702, "cudaErrorLaunchTimeout code mismatch");
static_assert(static_cast<int>(cudaErrorAssert) == 710, "cudaErrorAssert code mismatch");
static_assert(static_cast<int>(cudaErrorHostMemoryAlreadyRegistered) == 712, "cudaErrorHostMemoryAlreadyRegistered code mismatch");
static_assert(static_cast<int>(cudaErrorHardwareStackError) == 714, "cudaErrorHardwareStackError code mismatch");
static_assert(static_cast<int>(cudaErrorIllegalInstruction) == 715, "cudaErrorIllegalInstruction code mismatch");
static_assert(static_cast<int>(cudaErrorMisalignedAddress) == 716, "cudaErrorMisalignedAddress code mismatch");
static_assert(static_cast<int>(cudaErrorInvalidAddressSpace) == 717, "cudaErrorInvalidAddressSpace code mismatch");
static_assert(static_cast<int>(cudaErrorInvalidPc) == 718, "cudaErrorInvalidPc code mismatch");
static_assert(static_cast<int>(cudaErrorLaunchFailure) == 719, "cudaErrorLaunchFailure code mismatch");
static_assert(static_cast<int>(cudaErrorUnknown) == 999, "cudaErrorUnknown code mismatch");
static_assert(!ds41_cuda_error_is_unrecoverable(static_cast<int>(cudaErrorHostMemoryAlreadyRegistered)),
              "cudaErrorHostMemoryAlreadyRegistered must remain recoverable");
static_assert(ds41_cuda_error_is_unrecoverable(static_cast<int>(cudaErrorHardwareStackError)) &&
                  ds41_cuda_error_is_unrecoverable(static_cast<int>(cudaErrorIllegalInstruction)) &&
                  ds41_cuda_error_is_unrecoverable(static_cast<int>(cudaErrorInvalidAddressSpace)),
              "Sticky CUDA device faults must be classified unrecoverable");
#endif

namespace {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline float rng_uniform01(uint64_t seed) {
  return static_cast<float>((splitmix64(seed) >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
}

int32_t sample_top_p_f32(const float* logits, int vocab, float temperature, float top_p, uint64_t rng_key,
                         float* out_prob = nullptr) {
  float max_l = -1e30f;
  int32_t argm = 0;
  for (int i = 0; i < vocab; ++i) {
    if (logits[i] > max_l) { max_l = logits[i]; argm = i; }
  }
  if (temperature <= 0.0f) {
    if (out_prob) *out_prob = 1.0f;
    return argm;
  }
  const float inv_t = 1.0f / std::max(temperature, 1e-5f);
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(256);
  double sum_exp = 0.0;
  for (int i = 0; i < vocab; ++i) {
    const float z = (logits[i] - max_l) * inv_t;
    if (z > -20.0f) {
      const float e = std::exp(z);
      sum_exp += e;
      if (e > 1e-6f) cand.emplace_back(e, i);
    }
  }
  if (cand.empty() || sum_exp <= 0.0) {
    if (out_prob) *out_prob = 1.0f;
    return argm;
  }
  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  const float p_thresh = std::clamp(top_p, 1e-4f, 1.0f);
  float cum = 0.0f;
  size_t cut = 0;
  for (; cut < cand.size(); ++cut) {
    cand[cut].first *= inv_sum;
    cum += cand[cut].first;
    if (cum >= p_thresh) { ++cut; break; }
  }
  if (cut == 0) cut = 1;
  float r = rng_uniform01(rng_key) * cum;
  float acc = 0.0f;
  for (size_t i = 0; i < cut; ++i) {
    acc += cand[i].first;
    if (acc >= r || i + 1 == cut) {
      if (out_prob) *out_prob = cand[i].first / cum;
      return cand[i].second;
    }
  }
  if (out_prob) *out_prob = cand[0].first / cum;
  return cand[0].second;
}

// Extreme Squeeze Pillar 3: Bit-exact host fallback matching GpuSamplerWorkspace::sample_* (FP64 truncate_softmax + Philox4x32-10).
int32_t sample_row_spec_exact_f32(const float* logits, int vocab, float temperature, float top_p,
                                  uint64_t base_seed, int pos_i, int row_i) {
  if (!logits || vocab <= 0) return 0;
  vx::spec::SamplerConfig sc{};
  sc.seed = base_seed;
  sc.temperature = temperature;
  sc.top_k = 0;
  sc.top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
  sc.min_p = 0.0f;
  std::vector<float> z(logits, logits + vocab);
  const vx::spec::Dist d = vx::spec::truncate_softmax(z, sc);
  if (d.empty()) return 0;
  if (sc.greedy() || d.size() == 1) return d.tok[0];
  const double u = vx::spec::uniform(base_seed, pos_i, row_i, 0, vx::spec::Draw::Plain);
  const int32_t ix = vx::spec::sample_index(d, u);
  return d.tok[static_cast<size_t>(std::clamp<int32_t>(ix, 0, static_cast<int32_t>(d.size()) - 1))];
}

bool load_popularity_file(const std::filesystem::path& path, std::vector<uint32_t>* order_out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  uint32_t magic = 0, count = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&count), 4);
  if (!ifs || magic != 0x504F5056u || count == 0 || count > 65536) return false;
  struct Entry { uint32_t key; uint64_t hits; };
  std::vector<Entry> entries(count);
  ifs.read(reinterpret_cast<char*>(entries.data()), static_cast<std::streamsize>(count * sizeof(Entry)));
  if (!ifs) return false;

  double layer_sum[Config::kTotalLayers] = {};
  for (const auto& e : entries) {
    const uint32_t l = e.key / static_cast<uint32_t>(Config::kNumRoutedExperts);
    if (l < static_cast<uint32_t>(Config::kTotalLayers)) layer_sum[l] += static_cast<double>(e.hits);
  }
  struct Ranked { uint32_t key; double prob; uint64_t hits; };
  std::vector<Ranked> ranked;
  ranked.reserve(count);
  for (const auto& e : entries) {
    const uint32_t l = e.key / static_cast<uint32_t>(Config::kNumRoutedExperts);
    const double denom = (l < static_cast<uint32_t>(Config::kTotalLayers) && layer_sum[l] > 0.0) ? layer_sum[l] : 1.0;
    ranked.push_back({e.key, static_cast<double>(e.hits) / denom, e.hits});
  }
  std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) {
    if (a.prob != b.prob) return a.prob > b.prob;
    if (a.hits != b.hits) return a.hits > b.hits;
    return a.key < b.key;
  });
  order_out->clear();
  order_out->reserve(count);
  for (const auto& r : ranked) order_out->push_back(r.key);
  return true;
}

inline float bf16_to_f32_host(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

struct E4M3LutHost {
  float val[256];
  E4M3LutHost() {
    for (int i = 0; i < 256; ++i) val[i] = vx::quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(i));
  }
};
const E4M3LutHost kE4M3LutH;

struct UE8M0LutHost {
  float val[256];
  UE8M0LutHost() {
    for (int i = 0; i < 256; ++i) val[i] = vx::quant::nvfp::ue8m0_to_f32(static_cast<uint8_t>(i));
  }
};
const UE8M0LutHost kUE8M0LutH;

std::string scale_name_for_weight(const std::string& w_name) {
  if (w_name.size() > 7 && w_name.compare(w_name.size() - 7, 7, ".weight") == 0) {
    return w_name.substr(0, w_name.size() - 7) + ".scale";
  }
  return w_name + ".scale";
}

// Universal host row-slice extractor -> FP32 (supports F32, BF16, F16, GGUF_Q8_0, and FP8_E4M3 + UE8M0).
bool extract_host_f32_rows(const VxdsShard& shard, const std::string& name,
                           size_t row_begin, size_t slice_rows, size_t row_elems,
                           float* dst, std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (err) *err = "Missing required tensor: " + name;
    return false;
  }
  const size_t off_el = row_begin * row_elems;
  const size_t n_el = slice_rows * row_elems;

  if (tv->dtype == DType::F32) {
    if ((off_el + n_el) * sizeof(float) > tv->nbytes) {
      if (err) *err = "F32 slice out of bounds for " + name;
      return false;
    }
    std::memcpy(dst, tv->ptr + off_el * sizeof(float), n_el * sizeof(float));
    return true;
  }
  if (tv->dtype == DType::BF16) {
    if ((off_el + n_el) * sizeof(uint16_t) > tv->nbytes) {
      if (err) *err = "BF16 slice out of bounds for " + name;
      return false;
    }
    const auto* src = reinterpret_cast<const uint16_t*>(tv->ptr) + off_el;
    for (size_t i = 0; i < n_el; ++i) dst[i] = bf16_to_f32_host(src[i]);
    return true;
  }
  if (tv->dtype == DType::F16) {
    if ((off_el + n_el) * sizeof(uint16_t) > tv->nbytes) {
      if (err) *err = "F16 slice out of bounds for " + name;
      return false;
    }
    const auto* src = reinterpret_cast<const uint16_t*>(tv->ptr) + off_el;
    for (size_t i = 0; i < n_el; ++i) dst[i] = vx::quant::nl3::half_float(src[i]);
    return true;
  }
  if (tv->dtype == DType::GGUF_Q8_0) {
    if ((off_el % 32) != 0 || (n_el % 32) != 0 || ((off_el + n_el) / 32) * 34 > tv->nbytes) {
      if (err) *err = "Q8_0 slice alignment/bounds mismatch for " + name;
      return false;
    }
    const size_t blk0 = off_el / 32;
    const size_t n_blks = n_el / 32;
    for (size_t b = 0; b < n_blks; ++b) {
      const uint8_t* bp = tv->ptr + (blk0 + b) * 34;
      uint16_t dh = 0;
      std::memcpy(&dh, bp, 2);
      const float d = vx::quant::nl3::half_float(dh);
      const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
      float* out = dst + b * 32;
      for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
    }
    return true;
  }
  if (tv->dtype == DType::FP8_E4M3) {
    const TensorView* tvs = shard.find(scale_name_for_weight(name));
    if (!tvs || (row_elems % 32) != 0 || (off_el + n_el) > tv->nbytes) {
      if (err) *err = "FP8_E4M3 scale/bounds mismatch for " + name;
      return false;
    }
    const size_t s_cols = row_elems / 32;
    if (((row_begin + slice_rows + 31) / 32) * s_cols > tvs->nbytes) {
      if (err) *err = "UE8M0 scale bounds mismatch for " + name;
      return false;
    }
    for (size_t sr = 0; sr < slice_rows; ++sr) {
      const size_t gr = row_begin + sr;
      const uint8_t* wr = tv->ptr + gr * row_elems;
      const uint8_t* sc_r = tvs->ptr + (gr / 32) * s_cols;
      float* dr = dst + sr * row_elems;
      for (size_t bc = 0; bc < s_cols; ++bc) {
        const float sc = kUE8M0LutH.val[sc_r[bc]];
        const uint8_t* wb = wr + bc * 32;
        float* db = dr + bc * 32;
        for (int i = 0; i < 32; ++i) db[i] = kE4M3LutH.val[wb[i]] * sc;
      }
    }
    return true;
  }
  if (err) *err = "Unsupported dtype (" + std::string(VxdsShard::dtype_name(tv->dtype)) + ") on " + name;
  return false;
}

// Universal host row-slice extractor -> FP16 (multi-threaded automatically for >= 4M elements!).
bool extract_host_f16_rows(const VxdsShard& shard, const std::string& name,
                           size_t row_begin, size_t slice_rows, size_t row_elems,
                           uint16_t* dst, std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (err) *err = "Missing required tensor: " + name;
    return false;
  }
  const size_t off_el = row_begin * row_elems;
  const size_t n_el = slice_rows * row_elems;

  if (tv->dtype == DType::F16) {
    if ((off_el + n_el) * sizeof(uint16_t) > tv->nbytes) {
      if (err) *err = "F16 slice out of bounds for " + name;
      return false;
    }
    std::memcpy(dst, tv->ptr + off_el * sizeof(uint16_t), n_el * sizeof(uint16_t));
    return true;
  }

  const size_t n_th = (n_el >= (4ULL << 20) && slice_rows >= 16)
                          ? std::min<size_t>(16, std::max<size_t>(1, std::thread::hardware_concurrency()))
                          : 1;
  if (n_th > 1) {
    std::atomic<bool> ok{true};
    std::string sub_err;
    std::mutex err_mu;
    std::vector<std::thread> ths;
    ths.reserve(n_th);
    for (size_t ti = 0; ti < n_th; ++ti) {
      const size_t r0 = (ti * slice_rows) / n_th;
      const size_t r1 = ((ti + 1) * slice_rows) / n_th;
      if (r0 >= r1) continue;
      ths.emplace_back([&, r0, r1]() {
        std::vector<float> tmp((r1 - r0) * row_elems);
        std::string le;
        if (!extract_host_f32_rows(shard, name, row_begin + r0, r1 - r0, row_elems, tmp.data(), &le)) {
          ok.store(false, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lk(err_mu);
          if (sub_err.empty()) sub_err = le;
          return;
        }
        uint16_t* out = dst + r0 * row_elems;
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = vx::quant::nl3::float_half(tmp[i]);
      });
    }
    for (auto& th : ths) th.join();
    if (!ok.load(std::memory_order_relaxed)) {
      if (err) *err = sub_err;
      return false;
    }
    return true;
  }

  if (tv->dtype == DType::BF16) {
    if ((off_el + n_el) * sizeof(uint16_t) > tv->nbytes) {
      if (err) *err = "BF16 slice out of bounds for " + name;
      return false;
    }
    const auto* src = reinterpret_cast<const uint16_t*>(tv->ptr) + off_el;
    for (size_t i = 0; i < n_el; ++i) dst[i] = vx::quant::nl3::float_half(bf16_to_f32_host(src[i]));
    return true;
  }

  std::vector<float> tmp(n_el);
  if (!extract_host_f32_rows(shard, name, row_begin, slice_rows, row_elems, tmp.data(), err)) return false;
  for (size_t i = 0; i < n_el; ++i) dst[i] = vx::quant::nl3::float_half(tmp[i]);
  return true;
}

size_t tensor_elem_count(const TensorView& tv) {
  size_t n = 1;
  for (uint32_t d = 0; d < tv.ndim; ++d) {
    if (tv.shape[d] > 0) n *= static_cast<size_t>(tv.shape[d]);
  }
  return n;
}

template <typename T>
T* dev_alloc_zero(size_t count, std::vector<void*>& allocs,
                  std::string* err = nullptr, const char* label = nullptr,
                  cudaError_t* out_ce = nullptr) {
  if (out_ce) *out_ce = cudaSuccess;
  void* ptr = nullptr;
  using ElemT = std::conditional_t<std::is_void_v<T>, uint8_t, T>;
  const size_t bytes = count * sizeof(ElemT);
  if (bytes == 0) return nullptr;
  const cudaError_t ce = cudaMalloc(&ptr, bytes);
  if (ce != cudaSuccess) {
    if (out_ce) *out_ce = ce;
    if (err) {
      *err = std::string("cudaMalloc failed") + (label ? (std::string(" for ") + label) : std::string()) +
             " (" + std::to_string(bytes) + " bytes): " + cudaGetErrorString(ce);
    }
    return nullptr;
  }
  const cudaError_t mce = cudaMemset(ptr, 0, bytes);
  if (mce != cudaSuccess) {
    cudaFree(ptr);
    if (out_ce) *out_ce = mce;
    if (err) {
      *err = std::string("cudaMemset failed") + (label ? (std::string(" for ") + label) : std::string()) +
             ": " + cudaGetErrorString(mce);
    }
    return nullptr;
  }
  allocs.push_back(ptr);
  return static_cast<T*>(ptr);
}

DsparkLoadError classify_dspark_cuda_err(cudaError_t ce) {
  return (ce == cudaErrorMemoryAllocation) ? DsparkLoadError::VramInsufficient : DsparkLoadError::Other;
}

bool is_vram_capacity_error_msg(const std::string& msg) {
  return (msg.find("out of memory") != std::string::npos) ||
         (msg.find("VRAM capacity overflow") != std::string::npos) ||
         (msg.find("failed to fit") != std::string::npos);
}

float* dev_alloc_as_f32_row_slice(const VxdsShard& shard, const std::string& name,
                                  size_t row_begin, size_t slice_rows, size_t row_elems,
                                  std::vector<void*>& allocs, bool optional = false, std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (optional) return nullptr;
    if (err) *err = "Missing required tensor: " + name;
    return nullptr;
  }
  const size_t n_el = slice_rows * row_elems;
  const size_t bytes = n_el * sizeof(float);
  void* ptr = nullptr;
  const cudaError_t ce = cudaMalloc(&ptr, bytes);
  if (ce != cudaSuccess) {
    if (err) *err = "cudaMalloc failed for " + name + ": " + cudaGetErrorString(ce);
    return nullptr;
  }
  if (tv->dtype == DType::F32) {
    const size_t off_b = row_begin * row_elems * sizeof(float);
    if (off_b + bytes > tv->nbytes) {
      cudaFree(ptr);
      if (err) *err = "F32 slice out of bounds for " + name;
      return nullptr;
    }
    const cudaError_t mce = cudaMemcpy(ptr, tv->ptr + off_b, bytes, cudaMemcpyHostToDevice);
    if (mce != cudaSuccess) {
      cudaFree(ptr);
      if (err) *err = "F32 H2D copy failed for " + name + ": " + cudaGetErrorString(mce);
      return nullptr;
    }
  } else {
    std::vector<float> tmp(n_el);
    if (!extract_host_f32_rows(shard, name, row_begin, slice_rows, row_elems, tmp.data(), err)) {
      cudaFree(ptr);
      return nullptr;
    }
    const cudaError_t mce = cudaMemcpy(ptr, tmp.data(), bytes, cudaMemcpyHostToDevice);
    if (mce != cudaSuccess) {
      cudaFree(ptr);
      if (err) *err = "F32 H2D copy failed for " + name + ": " + cudaGetErrorString(mce);
      return nullptr;
    }
  }
  allocs.push_back(ptr);
  return static_cast<float*>(ptr);
}

float* dev_alloc_as_f32(const VxdsShard& shard, const std::string& name,
                        std::vector<void*>& allocs, bool optional = false, std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (optional) return nullptr;
    if (err) *err = "Missing required tensor: " + name;
    return nullptr;
  }
  const size_t rows = (tv->ndim >= 2) ? static_cast<size_t>(tv->shape[0]) : 1ULL;
  const size_t cols = tensor_elem_count(*tv) / std::max<size_t>(1, rows);
  return dev_alloc_as_f32_row_slice(shard, name, 0, rows, cols, allocs, optional, err);
}

__half* dev_alloc_as_f16_row_slice_raw(const VxdsShard& shard, const std::string& name,
                                       size_t row_begin, size_t slice_rows, size_t row_elems,
                                       std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (err) *err = "Missing required tensor: " + name;
    return nullptr;
  }
  const size_t n_el = slice_rows * row_elems;
  const size_t bytes = n_el * sizeof(uint16_t);
  void* ptr = nullptr;
  const cudaError_t ce = cudaMalloc(&ptr, bytes);
  if (ce != cudaSuccess) {
    if (err) *err = "cudaMalloc failed for " + name + ": " + cudaGetErrorString(ce);
    return nullptr;
  }
  if (tv->dtype == DType::F16) {
    const size_t off_b = row_begin * row_elems * sizeof(uint16_t);
    if (off_b + bytes > tv->nbytes) {
      cudaFree(ptr);
      if (err) *err = "F16 slice out of bounds for " + name;
      return nullptr;
    }
    const cudaError_t mce = cudaMemcpy(ptr, tv->ptr + off_b, bytes, cudaMemcpyHostToDevice);
    if (mce != cudaSuccess) {
      cudaFree(ptr);
      if (err) *err = "F16 H2D copy failed for " + name + ": " + cudaGetErrorString(mce);
      return nullptr;
    }
    return static_cast<__half*>(ptr);
  }
  std::vector<uint16_t> tmp(n_el);
  if (!extract_host_f16_rows(shard, name, row_begin, slice_rows, row_elems, tmp.data(), err)) {
    cudaFree(ptr);
    return nullptr;
  }
  const cudaError_t mce = cudaMemcpy(ptr, tmp.data(), bytes, cudaMemcpyHostToDevice);
  if (mce != cudaSuccess) {
    cudaFree(ptr);
    if (err) *err = "F16 H2D copy failed for " + name + ": " + cudaGetErrorString(mce);
    return nullptr;
  }
  return static_cast<__half*>(ptr);
}

__half* dev_alloc_as_f16_row_slice(const VxdsShard& shard, const std::string& name,
                                   size_t row_begin, size_t slice_rows, size_t row_elems,
                                   std::vector<void*>& allocs, std::string* err = nullptr) {
  __half* p = dev_alloc_as_f16_row_slice_raw(shard, name, row_begin, slice_rows, row_elems, err);
  if (p) allocs.push_back(p);
  return p;
}

__half* dev_alloc_as_f16(const VxdsShard& shard, const std::string& name,
                         std::vector<void*>& allocs, bool optional = false, std::string* err = nullptr) {
  const TensorView* tv = shard.find(name);
  if (!tv) {
    if (optional) return nullptr;
    if (err) *err = "Missing required tensor: " + name;
    return nullptr;
  }
  const size_t rows = (tv->ndim >= 2) ? static_cast<size_t>(tv->shape[0]) : 1ULL;
  const size_t cols = tensor_elem_count(*tv) / std::max<size_t>(1, rows);
  return dev_alloc_as_f16_row_slice(shard, name, 0, rows, cols, allocs, err);
}

bool ensure_embed_host_f16(const VxdsShard& shard, const uint16_t** out_ptr,
                           std::vector<uint16_t>* owned_buf, std::string* err = nullptr) {
  const TensorView* te = shard.find("embed.weight");
  if (!te) return false;
  if (te->dtype == DType::F16) {
    *out_ptr = reinterpret_cast<const uint16_t*>(te->ptr);
    return true;
  }
  owned_buf->resize(static_cast<size_t>(Config::kVocabSize) * Config::kDim);
  if (!extract_host_f16_rows(shard, "embed.weight", 0, Config::kVocabSize, Config::kDim, owned_buf->data(), err)) {
    owned_buf->clear();
    return false;
  }
  *out_ptr = owned_buf->data();
  return true;
}

bool detect_shard_expert_dtype(const VxdsShard& shard, const std::string& exp0_base, DType* out_dt, std::string* err) {
  if (const TensorView* tv_p = shard.find(exp0_base + ".packed")) {
    *out_dt = tv_p->dtype;
    return true;
  }
  if (const TensorView* tv_w1 = shard.find(exp0_base + ".w1.weight")) {
    if (is_vtq_dtype(tv_w1->dtype)) {
      *out_dt = tv_w1->dtype;
      return true;
    }
    if (tv_w1->dtype == DType::FP4_E2M1_X2) {
      *out_dt = DType::MXFP4_BLK32;
      return true;
    }
    if (err) *err = "Unsupported expert dtype (" + std::string(VxdsShard::dtype_name(tv_w1->dtype)) + ") on " + exp0_base + ".w1.weight";
    return false;
  }
  if (err) *err = "Missing routed expert tensors for " + exp0_base;
  return false;
}

// Loads a 2D quantized linear matrix `[total_rows, total_cols]` sliced to `[row_begin..+slice_rows, col_begin..+slice_cols]`:
//   - `FP8_E4M3` (+ `.scale` `UE8M0`): uploads `[slice_rows, slice_cols]` FP8 + `[slice_rows/32, slice_cols/32]` UE8M0 (`*out_q8p = false`)
//   - `GGUF_Q8_0`: unpacks `34B` blocks into Volta planar `Q8P_BLK32` (`int8_t [slice_rows, slice_cols]` + `__half [slice_rows, slice_cols/32]`, `*out_q8p = true`)
//   - `BF16` / `F16` / `F32`: uploads slice as `FP16` and quantizes on-GPU to `FP8_E4M3 + UE8M0` (`*out_q8p = false`)
bool load_quant_mat(const VxdsShard& shard, const std::string& base_name,
                    size_t total_rows, size_t total_cols,
                    size_t row_begin, size_t slice_rows,
                    size_t col_begin, size_t slice_cols,
                    uint8_t** out_w, uint8_t** out_s, bool* out_q8p,
                    std::vector<void*>& allocs, bool optional = false, std::string* err = nullptr) {
  *out_w = nullptr;
  *out_s = nullptr;
  *out_q8p = false;
  const std::string w_name = base_name + ".weight";
  const TensorView* tv_w = shard.find(w_name);
  if (!tv_w) {
    if (optional) return true;
    if (err) *err = "Missing required tensor: " + w_name;
    return false;
  }
  if ((total_cols % 32) != 0 || (col_begin % 32) != 0 || (slice_cols % 32) != 0 ||
      row_begin + slice_rows > total_rows || col_begin + slice_cols > total_cols) {
    if (err) *err = "Invalid slice bounds for " + w_name;
    return false;
  }

  if (tv_w->dtype == DType::FP8_E4M3) {
    const std::string s_name = base_name + ".scale";
    const TensorView* tv_s = shard.find(s_name);
    if (!tv_s || (total_rows % 32) != 0 || (row_begin % 32) != 0 || (slice_rows % 32) != 0) {
      if (err) *err = "Missing/misaligned UE8M0 scale for " + w_name;
      return false;
    }
    if (tv_w->nbytes != total_rows * total_cols || tv_s->nbytes != (total_rows / 32) * (total_cols / 32)) {
      if (err) *err = "FP8/UE8M0 byte count mismatch for " + w_name;
      return false;
    }
    void* dw = nullptr;
    void* ds = nullptr;
    const size_t wb = slice_rows * slice_cols;
    const size_t sb = (slice_rows / 32) * (slice_cols / 32);
    cudaError_t ce = cudaMalloc(&dw, wb);
    if (ce == cudaSuccess) ce = cudaMalloc(&ds, sb);
    if (ce != cudaSuccess) {
      if (dw) cudaFree(dw);
      if (ds) cudaFree(ds);
      if (err) *err = "cudaMalloc failed for " + w_name + ": " + cudaGetErrorString(ce);
      return false;
    }
    cudaError_t mce = cudaSuccess;
    if (slice_cols == total_cols) {
      mce = cudaMemcpy(dw, tv_w->ptr + row_begin * total_cols, wb, cudaMemcpyHostToDevice);
      if (mce == cudaSuccess) {
        mce = cudaMemcpy(ds, tv_s->ptr + (row_begin / 32) * (total_cols / 32), sb, cudaMemcpyHostToDevice);
      }
    } else {
      mce = cudaMemcpy2D(dw, slice_cols, tv_w->ptr + row_begin * total_cols + col_begin,
                         total_cols, slice_cols, slice_rows, cudaMemcpyHostToDevice);
      if (mce == cudaSuccess) {
        mce = cudaMemcpy2D(ds, slice_cols / 32, tv_s->ptr + (row_begin / 32) * (total_cols / 32) + (col_begin / 32),
                           total_cols / 32, slice_cols / 32, slice_rows / 32, cudaMemcpyHostToDevice);
      }
    }
    if (mce != cudaSuccess) {
      cudaFree(dw);
      cudaFree(ds);
      if (err) *err = "FP8 H2D copy failed for " + w_name + ": " + cudaGetErrorString(mce);
      return false;
    }
    allocs.push_back(dw);
    allocs.push_back(ds);
    *out_w = static_cast<uint8_t*>(dw);
    *out_s = static_cast<uint8_t*>(ds);
    *out_q8p = false;
    return true;
  }

  if (tv_w->dtype == DType::GGUF_Q8_0) {
    const size_t total_blks = total_cols / 32;
    const size_t blk_begin = col_begin / 32;
    const size_t slice_blks = slice_cols / 32;
    if (tv_w->nbytes != total_rows * total_blks * 34) {
      if (err) *err = "GGUF_Q8_0 byte count mismatch for " + w_name;
      return false;
    }
    std::vector<uint8_t> h_w(slice_rows * slice_cols);
    std::vector<uint16_t> h_s(slice_rows * slice_blks);
    for (size_t sr = 0; sr < slice_rows; ++sr) {
      const uint8_t* src_r = tv_w->ptr + ((row_begin + sr) * total_blks + blk_begin) * 34;
      uint8_t* dst_w = h_w.data() + sr * slice_cols;
      uint16_t* dst_s = h_s.data() + sr * slice_blks;
      for (size_t b = 0; b < slice_blks; ++b) {
        std::memcpy(&dst_s[b], src_r + b * 34, 2);
        std::memcpy(dst_w + b * 32, src_r + b * 34 + 2, 32);
      }
    }
    void* dw = nullptr;
    void* ds = nullptr;
    cudaError_t ce = cudaMalloc(&dw, h_w.size());
    if (ce == cudaSuccess) ce = cudaMalloc(&ds, h_s.size() * sizeof(uint16_t));
    if (ce != cudaSuccess) {
      if (dw) cudaFree(dw);
      if (ds) cudaFree(ds);
      if (err) *err = "cudaMalloc failed for Q8P " + w_name + ": " + cudaGetErrorString(ce);
      return false;
    }
    cudaError_t mce = cudaMemcpy(dw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    if (mce == cudaSuccess) {
      mce = cudaMemcpy(ds, h_s.data(), h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }
    if (mce != cudaSuccess) {
      cudaFree(dw);
      cudaFree(ds);
      if (err) *err = "Q8P H2D copy failed for " + w_name + ": " + cudaGetErrorString(mce);
      return false;
    }
    allocs.push_back(dw);
    allocs.push_back(ds);
    *out_w = static_cast<uint8_t*>(dw);
    *out_s = static_cast<uint8_t*>(ds);
    *out_q8p = true;
    return true;
  }

  // Fallback for BF16 / F16 / F32 dense weight: convert slice to FP16 and quantize to FP8_E4M3+UE8M0 on GPU
  if ((slice_rows % 32) != 0) {
    if (err) *err = "Cannot quantize non-multiple-of-32 rows on " + w_name;
    return false;
  }
  std::vector<uint16_t> full_slice;
  if (slice_cols == total_cols) {
    full_slice.resize(slice_rows * slice_cols);
    if (!extract_host_f16_rows(shard, w_name, row_begin, slice_rows, total_cols, full_slice.data(), err)) return false;
  } else {
    std::vector<uint16_t> full_rows(slice_rows * total_cols);
    if (!extract_host_f16_rows(shard, w_name, row_begin, slice_rows, total_cols, full_rows.data(), err)) return false;
    full_slice.resize(slice_rows * slice_cols);
    for (size_t sr = 0; sr < slice_rows; ++sr) {
      std::memcpy(full_slice.data() + sr * slice_cols,
                  full_rows.data() + sr * total_cols + col_begin,
                  slice_cols * sizeof(uint16_t));
    }
  }
  __half* d_tmp = nullptr;
  const cudaError_t tmp_ce = cudaMalloc(&d_tmp, full_slice.size() * sizeof(uint16_t));
  if (tmp_ce != cudaSuccess) {
    if (err) *err = "cudaMalloc temp F16 failed for " + w_name + ": " + cudaGetErrorString(tmp_ce);
    return false;
  }
  const cudaError_t cp_ce =
      cudaMemcpy(d_tmp, full_slice.data(), full_slice.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
  if (cp_ce != cudaSuccess) {
    cudaFree(d_tmp);
    if (err) *err = "F16 H2D staging copy failed for " + w_name + ": " + cudaGetErrorString(cp_ce);
    return false;
  }
  uint8_t* dw = dev_alloc_zero<uint8_t>(slice_rows * slice_cols, allocs, err, (w_name + " (FP8)").c_str());
  uint8_t* ds = dev_alloc_zero<uint8_t>((slice_rows / 32) * (slice_cols / 32), allocs, err, (w_name + " (FP8 scales)").c_str());
  if (!dw || !ds) {
    cudaFree(d_tmp);
    return false;
  }
  kern::launch_quantize_f16_to_fp8_blk32(d_tmp, dw, ds, static_cast<int>(slice_rows), static_cast<int>(slice_cols), nullptr);
  const cudaError_t q_ce = cudaDeviceSynchronize();
  cudaFree(d_tmp);
  if (q_ce != cudaSuccess) {
    if (err) *err = "FP8 quantize sync failed for " + w_name + ": " + cudaGetErrorString(q_ce);
    return false;
  }
  *out_w = dw;
  *out_s = ds;
  *out_q8p = false;
  return true;
}

inline void dispatch_linear_quant(bool is_q8p, const __half* x, const uint8_t* w, const uint8_t* s,
                                  __half* y, int M, int N, int K, cudaStream_t stream,
                                  bool allow_cublas = true, bool* cublas_failed_out = nullptr) {
  if (is_q8p) {
    kern::launch_linear_q8p_sm70(x, reinterpret_cast<const int8_t*>(w), reinterpret_cast<const __half*>(s),
                                 y, M, N, K, stream, allow_cublas, cublas_failed_out);
  } else {
    kern::launch_linear_fp8_sm70(x, w, s, y, M, N, K, stream, allow_cublas, cublas_failed_out);
  }
}

inline void dispatch_linear_quant_to_f32(bool is_q8p, const __half* x, const uint8_t* w, const uint8_t* s,
                                         float* y, int M, int N, int K, cudaStream_t stream,
                                         bool allow_cublas = true, bool* cublas_failed_out = nullptr) {
  if (is_q8p) {
    kern::launch_linear_q8p_to_f32_sm70(x, reinterpret_cast<const int8_t*>(w), reinterpret_cast<const __half*>(s),
                                        y, M, N, K, stream, allow_cublas, cublas_failed_out);
  } else {
    kern::launch_linear_fp8_to_f32_sm70(x, w, s, y, M, N, K, stream, allow_cublas, cublas_failed_out);
  }
}

inline void dispatch_fused_gate_up_swiglu_quant(bool is_q8p, const __half* x,
                                                const uint8_t* w1_w, const uint8_t* w1_s,
                                                const uint8_t* w3_w, const uint8_t* w3_s,
                                                __half* y_mid, __half* y_g, __half* y_u,
                                                int M, int N, int K, float limit, cudaStream_t stream,
                                                bool allow_cublas = true, bool* cublas_failed_out = nullptr) {
  if (is_q8p) {
    kern::launch_fused_gate_up_swiglu_q8p_sm70(
        x, reinterpret_cast<const int8_t*>(w1_w), reinterpret_cast<const __half*>(w1_s),
        reinterpret_cast<const int8_t*>(w3_w), reinterpret_cast<const __half*>(w3_s),
        y_mid, y_g, y_u, M, N, K, limit, stream, allow_cublas, cublas_failed_out);
  } else {
    kern::launch_fused_gate_up_swiglu_fp8_sm70(x, w1_w, w1_s, w3_w, w3_s, y_mid, y_g, y_u,
                                               M, N, K, limit, stream, allow_cublas, cublas_failed_out);
  }
}

inline void dispatch_kv_rmsnorm_rope_fp8(__half* kv, const float* kv_norm,
                                         const float* rcos, const float* rsin,
                                         int M, int head_dim, int rope_dim, float eps,
                                         int start_pos, int pos_stride, bool inverse,
                                         cudaStream_t stream,
                                         uint64_t pos_offs_packed = 0, bool use_pos_offs = false) {
  static const bool fused = []() {
    if (const char* e = std::getenv("VXDS_FUSED_KV_NORM_ROPE"); e && *e) return std::atoi(e) != 0;
    return true;
  }();
  if (fused) {
    kern::launch_rmsnorm_rope_act_quant_fp8_f16(
        kv, kv_norm, rcos, rsin, M, head_dim, rope_dim, eps,
        start_pos, pos_stride, inverse, stream, pos_offs_packed, use_pos_offs);
  } else {
    kern::launch_rmsnorm_f16(kv, kv_norm, kv, M, head_dim, eps, stream);
    kern::launch_rope_act_quant_fp8_f16(
        kv, rcos, rsin, M, 1, head_dim, rope_dim, start_pos, pos_stride, inverse, stream,
        pos_offs_packed, use_pos_offs);
  }
}

inline void dispatch_kv_rmsnorm_rope_fp8_dev(__half* kv, const float* kv_norm,
                                             const float* rcos, const float* rsin,
                                             int M, int head_dim, int rope_dim, float eps,
                                             const int* d_start_pos, int start_pos_add,
                                             int pos_stride, bool inverse,
                                             cudaStream_t stream,
                                             const uint64_t* d_pos_offs_packed = nullptr,
                                             bool use_pos_offs = false) {
  static const bool fused = []() {
    if (const char* e = std::getenv("VXDS_FUSED_KV_NORM_ROPE"); e && *e) return std::atoi(e) != 0;
    return true;
  }();
  if (fused) {
    kern::launch_rmsnorm_rope_act_quant_fp8_f16_dev(
        kv, kv_norm, rcos, rsin, M, head_dim, rope_dim, eps,
        d_start_pos, start_pos_add, pos_stride, inverse, stream, d_pos_offs_packed, use_pos_offs);
  } else {
    kern::launch_rmsnorm_f16(kv, kv_norm, kv, M, head_dim, eps, stream);
    kern::launch_rope_act_quant_fp8_f16_dev(
        kv, rcos, rsin, M, 1, head_dim, rope_dim, d_start_pos, start_pos_add, pos_stride,
        inverse, stream, d_pos_offs_packed, use_pos_offs);
  }
}

inline void host_cpu_pause() {
#if defined(__x86_64__) && !defined(_MSC_VER)
  asm volatile("pause" ::: "memory");
#elif defined(_MSC_VER) && defined(_M_X64)
  _mm_pause();
#endif
}

inline int parse_pool_spin_us(int default_us) {
  if (const char* env = std::getenv("VXDS_POOL_SPIN_US"); env && *env) {
    const int us = std::atoi(env);
    if (us >= 0) return us;
  }
  if (const char* env = std::getenv("VXDS_CPU_SPIN_MS"); env && *env) {
    const int ms = std::atoi(env);
    if (ms >= 0) return ms * 1000;
  }
  return default_us;
}

bool try_enable_p2p(int dev_a, int dev_b) {
  if (dev_a == dev_b) return true;
  int can = 0;
  if (cudaDeviceCanAccessPeer(&can, dev_a, dev_b) != cudaSuccess || !can) return false;
  cudaSetDevice(dev_a);
  cudaError_t rc = cudaDeviceEnablePeerAccess(dev_b, 0);
  if (rc == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return true;
  }
  if (rc != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool check_and_enable_p2p_clique_4(const int devs[4]) {
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      if (a == b) continue;
      int can = 0;
      if (cudaDeviceCanAccessPeer(&can, devs[a], devs[b]) != cudaSuccess || !can) return false;
    }
  }
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      if (a != b && !try_enable_p2p(devs[a], devs[b])) return false;
    }
  }
  return true;
}

bool find_nvlink_clique_4(const std::vector<int>& gpus, int out_nv[4], std::vector<int>& out_serial) {
  const int n = static_cast<int>(gpus.size());
  if (n < 4) return false;
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  std::vector<uint8_t> p2p_mat(nn, 0u);
  std::vector<uint8_t> nat_mat(nn, 0u);
  std::vector<int> prank_mat(nn, 0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      const int da = gpus[static_cast<size_t>(i)];
      const int db = gpus[static_cast<size_t>(j)];
      int can = 0, nat = 0, prank = 0;
      if (cudaDeviceCanAccessPeer(&can, da, db) == cudaSuccess && can) {
        p2p_mat[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = 1u;
        (void)cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported, da, db);
        (void)cudaDeviceGetP2PAttribute(&prank, cudaDevP2PAttrPerformanceRank, da, db);
        nat_mat[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = nat ? 1u : 0u;
        prank_mat[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = prank;
      }
    }
  }
  int best_idx[4] = {-1, -1, -1, -1};
  std::vector<int> aux_idx;
  if (!ds41_find_native_atomic_clique_4(n, p2p_mat, nat_mat, prank_mat, best_idx, aux_idx)) {
    return false;
  }
  for (int k = 0; k < 4; ++k) out_nv[k] = gpus[static_cast<size_t>(best_idx[k])];
  if (!check_and_enable_p2p_clique_4(out_nv)) return false;
  out_serial.clear();
  for (int idx : aux_idx) {
    out_serial.push_back(gpus[static_cast<size_t>(idx)]);
  }
  return true;
}

Ds41TopologyInput probe_live_topology_input(const std::vector<int>& gpus,
                                            bool has_dspark,
                                            bool has_vision,
                                            bool collect_imatrix,
                                            bool has_remote_aux) {
  Ds41TopologyInput tin{};
  const int n = static_cast<int>(gpus.size());
  tin.n_cards = n;
  tin.has_dspark = has_dspark;
  tin.has_vision = has_vision;
  tin.collect_imatrix = collect_imatrix;
  tin.has_remote_aux = has_remote_aux;
  tin.has_link_info = true;
  tin.card_avail_vram_bytes.assign(static_cast<size_t>(n), 0ULL);
  for (int i = 0; i < n; ++i) {
    const int dev = gpus[static_cast<size_t>(i)];
    size_t f = 0, t = 0;
    const cudaError_t sc = cudaSetDevice(dev);
    const cudaError_t mc = (sc == cudaSuccess) ? cudaMemGetInfo(&f, &t) : sc;
    if (mc != cudaSuccess) {
      std::fprintf(stderr, "[ds41] WARNING: cudaMemGetInfo failed on GPU %d (%s); using minimum PP weight\n",
                   dev, cudaGetErrorString(mc));
      (void)cudaGetLastError();
      f = 0;
    }
    tin.card_avail_vram_bytes[static_cast<size_t>(i)] = static_cast<uint64_t>(f);
  }
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  tin.p2p_matrix.assign(nn, 0u);
  tin.native_atomic_matrix.assign(nn, 0u);
  tin.perf_rank_matrix.assign(nn, 0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      const int da = gpus[static_cast<size_t>(i)];
      const int db = gpus[static_cast<size_t>(j)];
      int can = 0, nat = 0, prank = 0;
      if (cudaDeviceCanAccessPeer(&can, da, db) == cudaSuccess && can) {
        const size_t cell = static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j);
        tin.p2p_matrix[cell] = 1u;
        (void)cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported, da, db);
        (void)cudaDeviceGetP2PAttribute(&prank, cudaDevP2PAttrPerformanceRank, da, db);
        tin.native_atomic_matrix[cell] = nat ? 1u : 0u;
        tin.perf_rank_matrix[cell] = prank;
      }
    }
  }
  return tin;
}

bool load_dense_layer(const VxdsShard& shard, const std::string& prefix, int layer_id,
                      bool require_engram, DenseLayerDev& ly, std::vector<void*>& allocs, std::string* err,
                      int tp_rank = 0, int tp_size = 1) {
  ly.layer_id = layer_id;
  ly.attn_norm = dev_alloc_as_f32(shard, prefix + "attn_norm.weight", allocs, false, err);
  if (!ly.attn_norm) return false;
  ly.ffn_norm = dev_alloc_as_f32(shard, prefix + "ffn_norm.weight", allocs, false, err);
  if (!ly.ffn_norm) return false;
  ly.hc_attn_fn = dev_alloc_as_f32(shard, prefix + "hc_attn_fn", allocs, false, err);
  if (!ly.hc_attn_fn) return false;
  ly.hc_attn_base = dev_alloc_as_f32(shard, prefix + "hc_attn_base", allocs, false, err);
  if (!ly.hc_attn_base) return false;
  ly.hc_attn_scale = dev_alloc_as_f32(shard, prefix + "hc_attn_scale", allocs, false, err);
  if (!ly.hc_attn_scale) return false;
  ly.hc_ffn_fn = dev_alloc_as_f32(shard, prefix + "hc_ffn_fn", allocs, false, err);
  if (!ly.hc_ffn_fn) return false;
  ly.hc_ffn_base = dev_alloc_as_f32(shard, prefix + "hc_ffn_base", allocs, false, err);
  if (!ly.hc_ffn_base) return false;
  ly.hc_ffn_scale = dev_alloc_as_f32(shard, prefix + "hc_ffn_scale", allocs, false, err);
  if (!ly.hc_ffn_scale) return false;

  if (!load_quant_mat(shard, prefix + "attn.wq_a", Config::kQLoraRank, Config::kDim,
                      0, Config::kQLoraRank, 0, Config::kDim,
                      &ly.wq_a_w, &ly.wq_a_s, &ly.wq_a_q8p, allocs, false, err)) return false;
  ly.q_norm = dev_alloc_as_f32(shard, prefix + "attn.q_norm.weight", allocs, false, err);
  if (!ly.q_norm) return false;
  if (!load_quant_mat(shard, prefix + "attn.wkv", Config::kHeadDim, Config::kDim,
                      0, Config::kHeadDim, 0, Config::kDim,
                      &ly.wkv_w, &ly.wkv_s, &ly.wkv_q8p, allocs, false, err)) return false;
  ly.kv_norm = dev_alloc_as_f32(shard, prefix + "attn.kv_norm.weight", allocs, false, err);
  if (!ly.kv_norm) return false;

  const size_t total_q_rows = static_cast<size_t>(Config::kNumHeads) * Config::kHeadDim;
  const size_t grp_in = static_cast<size_t>((Config::kNumHeads * Config::kHeadDim) / Config::kOGroups);
  const size_t wo_k_tot = static_cast<size_t>(Config::kOGroups * Config::kOLoraRank);
  if (tp_size <= 1) {
    ly.attn_sink = dev_alloc_as_f32(shard, prefix + "attn.attn_sink", allocs, false, err);
    if (!ly.attn_sink) return false;
    if (!load_quant_mat(shard, prefix + "attn.wq_b", total_q_rows, Config::kQLoraRank,
                        0, total_q_rows, 0, Config::kQLoraRank,
                        &ly.wq_b_w, &ly.wq_b_s, &ly.wq_b_q8p, allocs, false, err)) return false;
    ly.wo_a_w = dev_alloc_as_f16_row_slice(shard, prefix + "attn.wo_a.weight", 0, wo_k_tot, grp_in, allocs, err);
    if (!ly.wo_a_w) return false;
    if (!load_quant_mat(shard, prefix + "attn.wo_b", Config::kDim, wo_k_tot,
                        0, Config::kDim, 0, wo_k_tot,
                        &ly.wo_b_w, &ly.wo_b_s, &ly.wo_b_q8p, allocs, false, err)) return false;
  } else {
    const size_t lh = static_cast<size_t>(Config::kNumHeads / tp_size);
    const size_t lq_rows = lh * Config::kHeadDim;
    const size_t lg = static_cast<size_t>(Config::kOGroups / tp_size);
    const size_t wo_k_loc = lg * Config::kOLoraRank;
    ly.attn_sink = dev_alloc_as_f32_row_slice(shard, prefix + "attn.attn_sink",
                                              static_cast<size_t>(tp_rank) * lh, lh, 1, allocs, false, err);
    if (!ly.attn_sink) return false;
    if (!load_quant_mat(shard, prefix + "attn.wq_b", total_q_rows, Config::kQLoraRank,
                        static_cast<size_t>(tp_rank) * lq_rows, lq_rows, 0, Config::kQLoraRank,
                        &ly.wq_b_w, &ly.wq_b_s, &ly.wq_b_q8p, allocs, false, err)) return false;
    ly.wo_a_w = dev_alloc_as_f16_row_slice(shard, prefix + "attn.wo_a.weight",
                                           static_cast<size_t>(tp_rank) * wo_k_loc, wo_k_loc, grp_in, allocs, err);
    if (!ly.wo_a_w) return false;
    if (!load_quant_mat(shard, prefix + "attn.wo_b", Config::kDim, wo_k_tot,
                        0, Config::kDim, static_cast<size_t>(tp_rank) * wo_k_loc, wo_k_loc,
                        &ly.wo_b_w, &ly.wo_b_s, &ly.wo_b_q8p, allocs, false, err)) return false;
  }
  if (!ly.attn_sink || !ly.wq_a_w || !ly.wq_b_w || !ly.wkv_w || !ly.wo_a_w || !ly.wo_b_w) return false;

  const bool is_backbone = (layer_id < Config::kNumLayers);
  if (is_backbone && Config::is_kv_source(layer_id)) {
    ly.comp_wkv = dev_alloc_as_f32(shard, prefix + "attn.compressor.wkv.weight", allocs, false, err);
    if (!ly.comp_wkv) return false;
    ly.comp_norm = dev_alloc_as_f32(shard, prefix + "attn.compressor.norm.weight", allocs, false, err);
    if (!ly.comp_norm) return false;
    if (Config::compress_ratio(layer_id) > 1) {
      ly.comp_wgate = dev_alloc_as_f32(shard, prefix + "attn.compressor.wgate.weight", allocs, false, err);
      if (!ly.comp_wgate) return false;
      ly.comp_kv_state = dev_alloc_zero<float>(2 * Config::kHeadDim, allocs);
      ly.comp_sc_state = dev_alloc_zero<float>(2 * Config::kHeadDim, allocs);
      ly.comp_kv_hist = dev_alloc_zero<float>((Config::kMaxSpecWindow + 1) * 2 * Config::kHeadDim, allocs);
      ly.comp_sc_hist = dev_alloc_zero<float>((Config::kMaxSpecWindow + 1) * 2 * Config::kHeadDim, allocs);
      if (!ly.comp_kv_state || !ly.comp_sc_state || !ly.comp_kv_hist || !ly.comp_sc_hist) {
        if (err) *err = "cudaMalloc failed for compressor state/history buffers on " + prefix + "attn.compressor";
        return false;
      }
    }
  }

  if (is_backbone && Config::is_index_source(layer_id)) {
    const size_t idx_q_rows = static_cast<size_t>(Config::kIndexNumHeads) * Config::kIndexHeadDim;
    if (!load_quant_mat(shard, prefix + "attn.indexer.wq_b", idx_q_rows, Config::kQLoraRank,
                        0, idx_q_rows, 0, Config::kQLoraRank,
                        &ly.idx_wqb_w, &ly.idx_wqb_s, &ly.idx_wqb_q8p, allocs, false, err)) return false;
    ly.idx_weights_proj = dev_alloc_as_f16(shard, prefix + "attn.indexer.weights_proj.weight", allocs, false, err);
    if (!ly.idx_weights_proj) return false;
    if (Config::is_kv_source(layer_id)) {
      ly.idx_wk = dev_alloc_as_f16(shard, prefix + "attn.indexer.wk.weight", allocs, false, err);
      if (!ly.idx_wk) return false;
      ly.idx_k_norm = dev_alloc_as_f32(shard, prefix + "attn.indexer.k_norm.weight", allocs, false, err);
      if (!ly.idx_k_norm) return false;
    }
    if (!ly.idx_wqb_w || !ly.idx_weights_proj) return false;
  }

  if (is_backbone && Config::engram_index(layer_id) >= 0) {
    if (!load_quant_mat(shard, prefix + "engram.wkv", 5 * Config::kDim, EngramHostRuntime::kOutDim,
                        0, 5 * Config::kDim, 0, EngramHostRuntime::kOutDim,
                        &ly.eng_wkv_w, &ly.eng_wkv_s, &ly.eng_wkv_q8p, allocs, !require_engram, err)) return false;
    ly.eng_q_w = dev_alloc_as_f32(shard, prefix + "engram.q_weight", allocs, !require_engram, err);
    if (require_engram && !ly.eng_q_w) return false;
    ly.eng_k_w = dev_alloc_as_f32(shard, prefix + "engram.k_weight", allocs, !require_engram, err);
    if (require_engram && !ly.eng_k_w) return false;
    if (require_engram && (!ly.eng_wkv_w || !ly.eng_q_w || !ly.eng_k_w)) return false;
  }

  ly.gate_w = dev_alloc_as_f32(shard, prefix + "ffn.gate.weight", allocs, false, err);
  if (!ly.gate_w) return false;
  ly.gate_bias = dev_alloc_as_f32(shard, prefix + "ffn.gate.bias", allocs, false, err);
  if (!ly.gate_bias) return false;
  ly.gate_bias_vl = dev_alloc_as_f32(shard, prefix + "ffn.gate.bias_vl", allocs, true, err);
  bool sh1_q8 = false, sh2_q8 = false, sh3_q8 = false;
  if (tp_size <= 1) {
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w1", Config::kMoeInterDim, Config::kDim,
                        0, Config::kMoeInterDim, 0, Config::kDim,
                        &ly.sh_w1_w, &ly.sh_w1_s, &sh1_q8, allocs, false, err)) return false;
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w2", Config::kDim, Config::kMoeInterDim,
                        0, Config::kDim, 0, Config::kMoeInterDim,
                        &ly.sh_w2_w, &ly.sh_w2_s, &sh2_q8, allocs, false, err)) return false;
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w3", Config::kMoeInterDim, Config::kDim,
                        0, Config::kMoeInterDim, 0, Config::kDim,
                        &ly.sh_w3_w, &ly.sh_w3_s, &sh3_q8, allocs, false, err)) return false;
  } else {
    const size_t li = static_cast<size_t>(Config::kMoeInterDim / tp_size);
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w1", Config::kMoeInterDim, Config::kDim,
                        static_cast<size_t>(tp_rank) * li, li, 0, Config::kDim,
                        &ly.sh_w1_w, &ly.sh_w1_s, &sh1_q8, allocs, false, err)) return false;
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w3", Config::kMoeInterDim, Config::kDim,
                        static_cast<size_t>(tp_rank) * li, li, 0, Config::kDim,
                        &ly.sh_w3_w, &ly.sh_w3_s, &sh3_q8, allocs, false, err)) return false;
    if (!load_quant_mat(shard, prefix + "ffn.shared_experts.w2", Config::kDim, Config::kMoeInterDim,
                        0, Config::kDim, static_cast<size_t>(tp_rank) * li, li,
                        &ly.sh_w2_w, &ly.sh_w2_s, &sh2_q8, allocs, false, err)) return false;
  }
  if (sh1_q8 != sh3_q8) {
    if (err) {
      *err = "Mismatched shared expert w1/w3 quantization format on " + prefix +
             "ffn.shared_experts (fused SwiGLU requires identical w1 and w3 formats)";
    }
    return false;
  }
  ly.sh_q8p = sh1_q8;
  ly.sh_w2_q8p = sh2_q8;
  if (!ly.gate_w || !ly.gate_bias || !ly.sh_w1_w || !ly.sh_w2_w || !ly.sh_w3_w) return false;

  ly.win_kv_cache = dev_alloc_zero<__half>(static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim, allocs);
  ly.win_backup_kv = dev_alloc_zero<__half>(static_cast<size_t>(Config::kMaxSpecWindow) * Config::kHeadDim, allocs);
  if (!ly.win_kv_cache || !ly.win_backup_kv) {
    if (err) *err = "cudaMalloc failed for sliding-window KV buffers on " + prefix;
    return false;
  }
  return true;
}

}  // namespace

// =================================================================================================
// VisionEngine (32L ViT + 3x3 Aligner)
// =================================================================================================

VisionEngine::~VisionEngine() { shutdown(); }

void VisionEngine::shutdown() {
  if (loaded_ || !dev_allocs_.empty() || stream_) cudaSetDevice(dev_);
  for (void* p : dev_allocs_) cudaFree(p);
  dev_allocs_.clear();
  if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
  img_start_h_.clear();
  img_end_h_.clear();
  img_newline_h_.clear();
  loaded_ = false;
}

bool VisionEngine::load(const std::filesystem::path& vxvis_path, int device_id, std::string* err) {
  VxdsShard shard;
  if (!shard.open(vxvis_path, err)) return false;
  return load_from_shard(shard, device_id, err);
}

bool VisionEngine::load_from_shard(const VxdsShard& shard, int device_id, std::string* err) {
  shutdown();
  dev_ = device_id;
  if (cudaSetDevice(dev_) != cudaSuccess) {
    if (err) *err = "VisionEngine: cudaSetDevice failed";
    return false;
  }

  cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
  patch_w_ = dev_alloc_as_f16(shard, "vision.patch_embed.proj.weight", dev_allocs_, false, err);
  patch_b_ = dev_alloc_as_f32(shard, "vision.patch_embed.proj.bias", dev_allocs_, false, err);
  if (!patch_w_ || !patch_b_) { shutdown(); return false; }

  for (int i = 0; i < Config::kVisionLayers; ++i) {
    const std::string p = "vision.blocks." + std::to_string(i) + ".";
    auto& b = blocks_[i];
    b.norm1 = dev_alloc_as_f32(shard, p + "norm1.weight", dev_allocs_, false, err);
    b.wqkv = dev_alloc_as_f16(shard, p + "attn.wqkv.weight", dev_allocs_, false, err);
    b.bqkv = dev_alloc_as_f32(shard, p + "attn.wqkv.bias", dev_allocs_, false, err);
    b.wo = dev_alloc_as_f16(shard, p + "attn.wo.weight", dev_allocs_, false, err);
    b.bo = dev_alloc_as_f32(shard, p + "attn.wo.bias", dev_allocs_, false, err);
    b.norm2 = dev_alloc_as_f32(shard, p + "norm2.weight", dev_allocs_, false, err);
    b.w1 = dev_alloc_as_f16(shard, p + "mlp.w1.weight", dev_allocs_, false, err);
    b.w2 = dev_alloc_as_f16(shard, p + "mlp.w2.weight", dev_allocs_, false, err);
    if (!b.norm1 || !b.wqkv || !b.wo || !b.norm2 || !b.w1 || !b.w2) { shutdown(); return false; }
  }

  final_norm_ = dev_alloc_as_f32(shard, "vision.norm.weight", dev_allocs_, false, err);
  align_w1_ = dev_alloc_as_f16(shard, "aligner.w1.weight", dev_allocs_, false, err);
  align_b1_ = dev_alloc_as_f32(shard, "aligner.w1.bias", dev_allocs_, false, err);
  align_w2_ = dev_alloc_as_f16(shard, "aligner.w2.weight", dev_allocs_, false, err);
  align_b2_ = dev_alloc_as_f32(shard, "aligner.w2.bias", dev_allocs_, false, err);
  if (!final_norm_ || !align_w1_ || !align_w2_) { shutdown(); return false; }

  auto load_delim = [&](const char* name, std::vector<uint16_t>& dst) -> bool {
    if (!shard.find(name)) {
      if (err) *err = std::string("VisionEngine: missing required delimiter tensor '") + name + "'";
      return false;
    }
    dst.resize(Config::kDim);
    std::string ex_err;
    if (!extract_host_f16_rows(shard, name, 0, 1, Config::kDim, dst.data(), &ex_err)) {
      dst.clear();
      if (err) {
        *err = std::string("VisionEngine: failed to load delimiter tensor '") + name + "'" +
               (ex_err.empty() ? std::string() : (": " + ex_err));
      }
      return false;
    }
    return true;
  };
  if (!load_delim("image_start", img_start_h_) ||
      !load_delim("image_end", img_end_h_) ||
      !load_delim("image_newline", img_newline_h_)) {
    shutdown();
    return false;
  }

  loaded_ = true;
  return true;
}

bool VisionEngine::encode_image(const uint16_t* patches_f16, int n_h, int n_w,
                                std::vector<uint16_t>* out_embeds_f16, std::string* err,
                                bool* out_oom) {
  if (out_oom) *out_oom = false;
  if (!loaded_) {
    if (err) *err = "VisionEngine not loaded";
    return false;
  }
  if (!patches_f16 || !out_embeds_f16) {
    if (err) *err = "VisionEngine: null patch or output buffer";
    return false;
  }
  if (n_h <= 0 || n_w <= 0 || static_cast<int64_t>(n_h) * static_cast<int64_t>(n_w) > 16384) {
    if (err) {
      *err = "VisionEngine: invalid patch grid (" + std::to_string(n_h) + "x" + std::to_string(n_w) + ")";
    }
    return false;
  }
  const cudaError_t set_ce = cudaSetDevice(dev_);
  if (set_ce != cudaSuccess) {
    if (err) *err = std::string("VisionEngine: cudaSetDevice failed: ") + cudaGetErrorString(set_ce);
    return false;
  }
  const int n_tok = n_h * n_w;
  const int patch_in = 3 * Config::kVisionPatchSize * Config::kVisionPatchSize;  // 588
  const int vdim = Config::kVisionDim;                                           // 1024
  const int vint = Config::kVisionInterDim;                                      // 2816
  const int r = Config::kVisionDownsample;                                       // 3
  const int out_tok = ((n_h + r - 1) / r) * ((n_w + r - 1) / r);
  const int align_in = vdim * r * r;                                             // 9216

  __half *d_in = nullptr, *d_x = nullptr, *d_n = nullptr, *d_qkv = nullptr;
  __half *d_ao = nullptr, *d_gu = nullptr, *d_mid = nullptr, *d_unf = nullptr, *d_al1 = nullptr, *d_al2 = nullptr;
  auto free_all = [&]() {
    if (d_in) cudaFree(d_in);
    if (d_x) cudaFree(d_x);
    if (d_n) cudaFree(d_n);
    if (d_qkv) cudaFree(d_qkv);
    if (d_ao) cudaFree(d_ao);
    if (d_gu) cudaFree(d_gu);
    if (d_mid) cudaFree(d_mid);
    if (d_unf) cudaFree(d_unf);
    if (d_al1) cudaFree(d_al1);
    if (d_al2) cudaFree(d_al2);
  };
  cudaError_t ce = cudaMalloc(&d_in, static_cast<size_t>(n_tok) * patch_in * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_x, static_cast<size_t>(n_tok) * vdim * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_n, static_cast<size_t>(n_tok) * vdim * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_qkv, static_cast<size_t>(n_tok) * 3 * vdim * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_ao, static_cast<size_t>(n_tok) * vdim * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_gu, static_cast<size_t>(n_tok) * 2 * vint * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_mid, static_cast<size_t>(n_tok) * vint * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_unf, static_cast<size_t>(out_tok) * align_in * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_al1, static_cast<size_t>(out_tok) * Config::kDim * sizeof(__half));
  if (ce == cudaSuccess) ce = cudaMalloc(&d_al2, static_cast<size_t>(out_tok) * Config::kDim * sizeof(__half));
  if (ce != cudaSuccess) {
    if (out_oom) *out_oom = (ce == cudaErrorMemoryAllocation);
    if (err) *err = std::string("VisionEngine: cudaMalloc failed: ") + cudaGetErrorString(ce);
    free_all();
    return false;
  }

  ce = cudaMemcpyAsync(d_in, patches_f16, static_cast<size_t>(n_tok) * patch_in * sizeof(__half),
                       cudaMemcpyHostToDevice, stream_);
  if (ce != cudaSuccess) {
    if (err) *err = std::string("VisionEngine: H2D patch copy failed: ") + cudaGetErrorString(ce);
    free_all();
    return false;
  }

  kern::launch_linear_f16_sm70(d_in, patch_w_, patch_b_, d_x, n_tok, vdim, patch_in, stream_);

  for (int i = 0; i < Config::kVisionLayers; ++i) {
    const auto& b = blocks_[i];
    kern::launch_rmsnorm_f16(d_x, b.norm1, d_n, n_tok, vdim, 1e-6f, stream_);
    kern::launch_linear_f16_sm70(d_n, b.wqkv, b.bqkv, d_qkv, n_tok, 3 * vdim, vdim, stream_);
    kern::launch_vit_2d_rope_f16(d_qkv, n_h, n_w, Config::kVisionHeads, Config::kVisionHeadDim,
                                 Config::kVisionRopeTheta, stream_);
    kern::launch_vit_sdpa_f16(d_qkv, d_ao, n_tok, Config::kVisionHeads, Config::kVisionHeadDim, stream_);
    kern::launch_linear_f16_sm70(d_ao, b.wo, b.bo, d_n, n_tok, vdim, vdim, stream_);
    kern::launch_add_f16_inplace(d_x, d_n, n_tok * vdim, stream_);

    kern::launch_rmsnorm_f16(d_x, b.norm2, d_n, n_tok, vdim, 1e-6f, stream_);
    kern::launch_linear_f16_sm70(d_n, b.w1, nullptr, d_gu, n_tok, 2 * vint, vdim, stream_);
    kern::launch_vit_swiglu_f16(d_gu, d_mid, n_tok, vint, stream_);
    kern::launch_linear_f16_sm70(d_mid, b.w2, nullptr, d_n, n_tok, vdim, vint, stream_);
    kern::launch_add_f16_inplace(d_x, d_n, n_tok * vdim, stream_);
  }

  kern::launch_rmsnorm_f16(d_x, final_norm_, d_n, n_tok, vdim, 1e-6f, stream_);
  kern::launch_vit_aligner_unfold_f16(d_n, d_unf, n_h, n_w, vdim, r, stream_);
  kern::launch_linear_f16_sm70(d_unf, align_w1_, align_b1_, d_al1, out_tok, Config::kDim, align_in, stream_);
  kern::launch_gelu_f16(d_al1, out_tok * Config::kDim, stream_);
  kern::launch_linear_f16_sm70(d_al1, align_w2_, align_b2_, d_al2, out_tok, Config::kDim, Config::kDim, stream_);

  out_embeds_f16->resize(static_cast<size_t>(out_tok) * Config::kDim);
  ce = cudaMemcpyAsync(out_embeds_f16->data(), d_al2, out_embeds_f16->size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost, stream_);
  if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream_);
  if (ce == cudaSuccess) ce = cudaGetLastError();

  free_all();
  if (ce != cudaSuccess) {
    out_embeds_f16->clear();
    if (err) *err = std::string("VisionEngine: CUDA encode failed: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

// =================================================================================================
// Dynamic CPU Affinity Discovery (respects sched_getaffinity, sysconf(_SC_NPROCESSORS_ONLN), NUMA)
// =================================================================================================

namespace {

#ifdef __linux__
inline std::vector<int> parse_sysfs_cpu_list(const std::string& path) {
  std::vector<int> out;
  std::ifstream ifs(path);
  std::string line;
  if (!std::getline(ifs, line)) return out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    const size_t dash = tok.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::atoi(tok.c_str()));
    } else {
      const int a = std::atoi(tok.substr(0, dash).c_str());
      const int b = std::atoi(tok.substr(dash + 1).c_str());
      for (int c = a; c <= b; ++c) out.push_back(c);
    }
  }
  return out;
}

struct HelperCpuTopology {
  cpu_set_t allowed{};
  bool have_allowed = false;
  int n_online = 1;
  std::vector<int> allowed_phys;
  std::vector<std::vector<int>> numa_phys;

  HelperCpuTopology() {
    CPU_ZERO(&allowed);
    have_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
    n_online = (onln > 0) ? static_cast<int>(onln)
                          : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    auto is_allowed = [&](int c) -> bool {
      if (c < 0 || c >= CPU_SETSIZE) return false;
      if (have_allowed) return CPU_ISSET(c, &allowed) != 0;
      return c < n_online;
    };
    auto primary_sib = [](int c) -> int {
      const auto sibs = parse_sysfs_cpu_list("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
      return sibs.empty() ? c : *std::min_element(sibs.begin(), sibs.end());
    };

    std::set<int> seen_global;
    for (int nid = 0; nid < 64; ++nid) {
      const auto ncpus = parse_sysfs_cpu_list("/sys/devices/system/node/node" + std::to_string(nid) + "/cpulist");
      if (ncpus.empty()) continue;
      std::vector<int> node_phys;
      std::set<int> seen_node;
      for (int c : ncpus) {
        if (!is_allowed(c)) continue;
        const int p = primary_sib(c);
        if (seen_node.insert(p).second) {
          node_phys.push_back(c);
          if (seen_global.insert(p).second) allowed_phys.push_back(c);
        }
      }
      if (!node_phys.empty()) numa_phys.push_back(std::move(node_phys));
    }
    if (allowed_phys.empty()) {
      const int limit = std::min(n_online, static_cast<int>(CPU_SETSIZE));
      for (int c = 0; c < limit; ++c) {
        if (!is_allowed(c)) continue;
        const int p = primary_sib(c);
        if (seen_global.insert(p).second) allowed_phys.push_back(c);
      }
    }
  }

  bool cpu_ok(int c) const {
    if (c < 0 || c >= CPU_SETSIZE) return false;
    if (have_allowed) return CPU_ISSET(c, &allowed) != 0;
    return c < n_online;
  }

  void pin_current_thread(int primary_cpu) const {
    if (!cpu_ok(primary_cpu)) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(primary_cpu, &cpuset);
    const auto sibs = parse_sysfs_cpu_list(
        "/sys/devices/system/cpu/cpu" + std::to_string(primary_cpu) + "/topology/thread_siblings_list");
    for (int sib : sibs) {
      if (cpu_ok(sib)) CPU_SET(sib, &cpuset);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  }
};

inline const HelperCpuTopology& helper_cpu_topology() {
  static const HelperCpuTopology kTopo;
  return kTopo;
}

inline void pick_dynamic_helper_cores(int count, bool upper_half, int out[4]) {
  for (int i = 0; i < 4; ++i) out[i] = -1;
  const auto& topo = helper_cpu_topology();
  const int n_nodes = static_cast<int>(topo.numa_phys.size());
  if (n_nodes >= 2) {
    const int base = upper_half ? (n_nodes / 2) : 0;
    for (int i = 0; i < count && i < 4; ++i) {
      const int nid = (base + i) % n_nodes;
      const auto& np = topo.numa_phys[static_cast<size_t>(nid)];
      if (!np.empty()) out[i] = np[0];
    }
    return;
  }
  const int n_phys = static_cast<int>(topo.allowed_phys.size());
  if (n_phys <= 0) return;
  const int half_off = (upper_half && n_phys >= 2) ? (n_phys / 2) : 0;
  const int span = std::max(1, n_phys - half_off);
  const int stride = std::max(1, span / std::max(1, count));
  for (int i = 0; i < count && i < 4; ++i) {
    const int idx = (half_off + i * stride) % n_phys;
    out[i] = topo.allowed_phys[static_cast<size_t>(idx)];
  }
}
#else
inline void pick_dynamic_helper_cores(int /*count*/, bool /*upper_half*/, int out[4]) {
  for (int i = 0; i < 4; ++i) out[i] = -1;
}
#endif

}  // namespace

// =================================================================================================
// TpepLaunchPool: Persistent 2- or 4-rank parallel CUDA kernel launcher
// =================================================================================================

struct TpepLaunchPool {
  static inline void cpu_pause() { host_cpu_pause(); }

  TpepLaunchPool(const int* devs, int n_ranks, const int* ctrl_cores = nullptr)
      : n_ranks_(std::clamp(n_ranks, 2, 4)) {
    int dyn_cores[4] = {-1, -1, -1, -1};
    if (!ctrl_cores) pick_dynamic_helper_cores(n_ranks_, /*upper_half=*/true, dyn_cores);
    const int* cores = ctrl_cores ? ctrl_cores : dyn_cores;
    for (int r = 0; r < n_ranks_; ++r) {
      devs_[r] = devs[r];
      cores_[r] = cores[r];
      done_[r].v.store(0, std::memory_order_relaxed);
    }
    spin_us_ = parse_pool_spin_us(50000);
    for (int r = 1; r < n_ranks_; ++r) {
      workers_[r - 1] = std::thread([this, r]() { worker_loop(r); });
    }
    while (ready_cnt_.load(std::memory_order_acquire) < n_ranks_ - 1) cpu_pause();
  }

  ~TpepLaunchPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
      disp_.epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_all();
    for (int i = 0; i < n_ranks_ - 1; ++i) {
      if (workers_[i].joinable()) workers_[i].join();
    }
  }

  int n_ranks() const { return n_ranks_; }

  template <typename Fn>
  void run_parallel(Fn&& fn) {
    using FnT = std::remove_reference_t<Fn>;
    auto thunk = [](void* ctx, int r) { (*static_cast<FnT*>(ctx))(r); };
    disp_.ctx = const_cast<void*>(static_cast<const void*>(&fn));
    disp_.thunk = thunk;
    const uint64_t next_ep = disp_.epoch.load(std::memory_order_relaxed) + 1;
    disp_.epoch.store(next_ep, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    cudaSetDevice(devs_[0]);
    fn(0);
    for (int r = 1; r < n_ranks_; ++r) {
      while (done_[r].v.load(std::memory_order_acquire) != next_ep) cpu_pause();
    }
  }

 private:
  struct alignas(64) DispatchLine {
    std::atomic<uint64_t> epoch{0};
    void (*thunk)(void*, int) = nullptr;
    void* ctx = nullptr;
  };
  struct alignas(64) DoneSlot {
    std::atomic<uint64_t> v{0};
  };

  void worker_loop(int r) {
#ifdef __linux__
    helper_cpu_topology().pin_current_thread(cores_[r & 3]);
#endif
    cudaSetDevice(devs_[r]);
    ready_cnt_.fetch_add(1, std::memory_order_release);
    uint64_t my_ep = 0;
    while (true) {
      uint64_t cur = disp_.epoch.load(std::memory_order_acquire);
      if (cur == my_ep && !stop_.load(std::memory_order_acquire)) {
        if (spin_us_ > 0) {
          int it = 0;
          std::chrono::steady_clock::time_point t0{};
          bool t0_set = false;
          while ((cur = disp_.epoch.load(std::memory_order_acquire)) == my_ep &&
                 !stop_.load(std::memory_order_relaxed)) {
            cpu_pause();
            ++it;
            if (!t0_set) {
              if (it == 64) {
                t0 = std::chrono::steady_clock::now();
                t0_set = true;
              }
            } else if ((it & 255) == 0) {
              const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
              if (dt >= spin_us_) break;
            }
          }
        }
        if (cur == my_ep && !stop_.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu_);
          sleeping_.fetch_add(1, std::memory_order_seq_cst);
          cv_.wait(lk, [&]() {
            return stop_.load(std::memory_order_seq_cst) ||
                   disp_.epoch.load(std::memory_order_seq_cst) != my_ep;
          });
          sleeping_.fetch_sub(1, std::memory_order_seq_cst);
          cur = disp_.epoch.load(std::memory_order_acquire);
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_ep = cur;
      disp_.thunk(disp_.ctx, r);
      // Codex R14 P1-2: Defense-in-depth — persistent worker threads must never leak a sticky per-thread
      // CUDA error across dispatches (every caller lambda also captures cudaGetLastError() before returning).
      (void)cudaGetLastError();
      done_[r].v.store(my_ep, std::memory_order_release);
    }
  }

  int n_ranks_ = 4;
  int devs_[4] = {0, 0, 0, 0};
  int cores_[4] = {-1, -1, -1, -1};
  int spin_us_ = 50000;
  std::thread workers_[3];
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<int> ready_cnt_{0};
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<int> sleeping_{0};
  DispatchLine disp_;
  DoneSlot done_[4];
};

// Codex R15 P1-1: Unified error-checked 4-rank sync + optional buffer clear helper for LL8 / coll_gate wrap resets.
// Checks every cudaSetDevice / cudaStreamSynchronize / cudaMemsetAsync and unconditionally drains cudaGetLastError()
// across ALL 4 ranks; callers mutate counters ONLY after this returns cudaSuccess!
static cudaError_t ds41_reset_4rank_buffers_checked(const int devs[4], const cudaStream_t streams[4],
                                                    void* const bufs[4], size_t clear_bytes) {
  cudaError_t first_ce = cudaSuccess;
  for (int r = 0; r < 4; ++r) {
    cudaError_t ce = cudaSetDevice(devs[r]);
    if (ce == cudaSuccess && streams[r] != nullptr) ce = cudaStreamSynchronize(streams[r]);
    const cudaError_t lce = cudaGetLastError();
    if (ce == cudaSuccess) ce = lce;
    if (ce != cudaSuccess && first_ce == cudaSuccess) first_ce = ce;
  }
  if (first_ce != cudaSuccess || bufs == nullptr || clear_bytes == 0ULL) return first_ce;
  for (int r = 0; r < 4; ++r) {
    cudaError_t ce = cudaSetDevice(devs[r]);
    if (ce == cudaSuccess && bufs[r] != nullptr) {
      ce = cudaMemsetAsync(bufs[r], 0, clear_bytes, streams[r]);
    }
    if (ce == cudaSuccess && streams[r] != nullptr) {
      ce = cudaStreamSynchronize(streams[r]);
    }
    const cudaError_t lce = cudaGetLastError();
    if (ce == cudaSuccess) ce = lce;
    if (ce != cudaSuccess && first_ce == cudaSuccess) first_ce = ce;
  }
  return first_ce;
}

// =================================================================================================
// DsparkEngine (3L MTP + 128E-K3 + Markov Rank-256 + Confidence, 1-GPU OR 4-GPU NVLink TP+EP-4!)
// =================================================================================================

DsparkEngine::~DsparkEngine() { shutdown(); }

void DsparkEngine::invalidate_graphs() {
  for (int r = 0; r < 4; ++r) {
    auto& rk = tp_ranks_[r];
    if (rk.stream || rk.aux_stream) {
      cudaSetDevice(rk.dev);
      if (rk.stream) (void)cudaStreamSynchronize(rk.stream);
      if (rk.aux_stream) (void)cudaStreamSynchronize(rk.aux_stream);
    }
  }
  for (auto& g : dspark_graphs_) {
    for (int r = 0; r < 4; ++r) {
      if (g.exec[r] != nullptr) {
        cudaSetDevice(tp_ranks_[r].dev);
        cudaGraphExecDestroy(g.exec[r]);
        g.exec[r] = nullptr;
      }
    }
  }
  dspark_graphs_.clear();
}

void DsparkEngine::shutdown() {
  invalidate_graphs();
  if (tp_size_ == 4) {
    for (int r = 0; r < 4; ++r) {
      auto& rk = tp_ranks_[r];
      cudaSetDevice(rk.dev);
      for (int s = 0; s < TpRankState::kGraphArgsRing; ++s) {
        if (rk.graph_args_ev[s]) {
          if (rk.graph_args_in_use[s]) (void)cudaEventSynchronize(rk.graph_args_ev[s]);
          cudaEventDestroy(rk.graph_args_ev[s]);
          rk.graph_args_ev[s] = nullptr;
        }
        rk.graph_args_in_use[s] = false;
      }
      rk.graph_args_cursor = 0;
      if (rk.h_graph_args_ring) { cudaFreeHost(rk.h_graph_args_ring); rk.h_graph_args_ring = nullptr; }
      rk.d_graph_args = nullptr;
      rk.expert_pool.shutdown();
      for (int b = 0; b < 2; ++b) {
        if (rk.attn_ready_ev[b]) { cudaEventDestroy(rk.attn_ready_ev[b]); rk.attn_ready_ev[b] = nullptr; }
        if (rk.attn_ar_done_ev[b]) { cudaEventDestroy(rk.attn_ar_done_ev[b]); rk.attn_ar_done_ev[b] = nullptr; }
        if (rk.ffn_ready_ev[b]) { cudaEventDestroy(rk.ffn_ready_ev[b]); rk.ffn_ready_ev[b] = nullptr; }
        if (rk.ffn_ar_done_ev[b]) { cudaEventDestroy(rk.ffn_ar_done_ev[b]); rk.ffn_ar_done_ev[b] = nullptr; }
      }
      if (rk.h4_ready_ev) { cudaEventDestroy(rk.h4_ready_ev); rk.h4_ready_ev = nullptr; }
      if (rk.mhc_ready_ev) { cudaEventDestroy(rk.mhc_ready_ev); rk.mhc_ready_ev = nullptr; }
      if (rk.x_ready_ev) { cudaEventDestroy(rk.x_ready_ev); rk.x_ready_ev = nullptr; }
      if (rk.kv_ready_ev) { cudaEventDestroy(rk.kv_ready_ev); rk.kv_ready_ev = nullptr; }
      if (rk.router_ready_ev) { cudaEventDestroy(rk.router_ready_ev); rk.router_ready_ev = nullptr; }
      if (rk.aux_stream) { cudaStreamDestroy(rk.aux_stream); rk.aux_stream = nullptr; }
      for (int i = 0; i < Config::kMaxDsparkBlock + 4; ++i) {
        if (rk.markov_ready_ev[i]) { cudaEventDestroy(rk.markov_ready_ev[i]); rk.markov_ready_ev[i] = nullptr; }
      }
      for (int i = 0; i < Config::kMaxSpecWindow; ++i) {
        if (rk.top4z_ready_ev[i]) { cudaEventDestroy(rk.top4z_ready_ev[i]); rk.top4z_ready_ev[i] = nullptr; }
      }
      for (void* p : rk.allocs) cudaFree(p);
      rk.allocs.clear();
      for (int m = 0; m < Config::kNumMtpLayers; ++m) rk.d_expert_ptrs[m] = nullptr;
      rk.stream = nullptr;
      rk.lm_head_f16 = nullptr;
      rk.lm_head_fp8_w = nullptr;
      rk.lm_head_fp8_s = nullptr;
      rk.markov_head_f16 = nullptr;
      rk.markov_head_fp8_w = nullptr;
      rk.markov_head_fp8_s = nullptr;
      rk.markov_head_q8p_w = nullptr;
      rk.markov_head_q8p_s = nullptr;
      rk.d_top2_ll8_buf = nullptr;
      rk.d_ts_state = nullptr;
      rk.d_top4z_local = nullptr;
      rk.d_top4z_global = nullptr;
      rk.d_ts_res = nullptr;
      rk.d_top4z_ll8_buf = nullptr;
      rk.d_top32_local = nullptr;
      rk.main_proj_q8p = false;
      rk.all_vram_gpu_moe = false;
      rk.uniform_vram_dtype = DType::MXFP4_BLK32;
    }
    top2_ll8_flag_ = 0;
    top4z_ll8_flag_ = 0;
    if (h_coll_gate_) { cudaFreeHost(h_coll_gate_); h_coll_gate_ = nullptr; }
    for (int r = 0; r < 4; ++r) d_coll_gate_[r] = nullptr;
    coll_gate_gen_ = 0u;
    coll_launch_aborted_ = false;
    last_fail_state_ = DsparkFailureState{};
    unrecoverable_error_ = false;
    tp_size_ = 1;
    tp_pool_ = nullptr;
  }
  if (loaded_) cudaSetDevice(dev_);
  expert_pool_.shutdown();
  if (h_emb_pin_) { cudaFreeHost(h_emb_pin_); h_emb_pin_ = nullptr; }
  if (h_draft_pin_) { cudaFreeHost(h_draft_pin_); h_draft_pin_ = nullptr; }
  if (h_conf_pin_) { cudaFreeHost(h_conf_pin_); h_conf_pin_ = nullptr; }
  if (h_top2_pin_) { cudaFreeHost(h_top2_pin_); h_top2_pin_ = nullptr; }
  if (h_ts_res_pin_) { cudaFreeHost(h_ts_res_pin_); h_ts_res_pin_ = nullptr; }
  d_top2_ = nullptr;
  d_ts_state_ = nullptr;
  d_top4z_ = nullptr;
  d_ts_res_ = nullptr;
  d_top32_ = nullptr;
  for (void* p : dev_allocs_) cudaFree(p);
  dev_allocs_.clear();
  for (int m = 0; m < Config::kNumMtpLayers; ++m) d_expert_ptrs_[m] = nullptr;
  all_vram_gpu_moe_ = false;
  uniform_vram_dtype_ = DType::MXFP4_BLK32;
  max_ctx_ = Config::kMaxPosEmbed;
  rope_max_pos_ = Config::kMaxPosEmbed;
  main_proj_q8p_ = false;
  markov_head_dev_ = nullptr;
  markov_head_fp8_w_ = nullptr;
  markov_head_fp8_s_ = nullptr;
  markov_head_q8p_w_ = nullptr;
  markov_head_q8p_s_ = nullptr;
  embed_host_owned_.clear();
  shard_.close();
  last_fail_state_ = DsparkFailureState{};
  unrecoverable_error_ = false;
  strict_lossless_ = false;
  last_single_stream_ = nullptr;
  loaded_ = false;
}

bool DsparkEngine::load(const std::filesystem::path& dspark_vxds, int device_id,
                        const __half* lm_head_dev, const uint8_t* lm_head_fp8_w, const uint8_t* lm_head_fp8_s,
                        const uint16_t* embed_host_f16, std::string* err,
                        const VxdsShard* shared_shard_opt,
                        bool exact_head,
                        int max_ctx,
                        uint64_t max_vram_budget_opt,
                        uint64_t min_free_reserve_opt,
                        DsparkLoadError* out_err_kind,
                        bool strict_lossless) {
  auto fail_load = [&](DsparkLoadError kind, const std::string& fallback_msg = {}) -> bool {
    if (out_err_kind) *out_err_kind = kind;
    if (err && err->empty() && !fallback_msg.empty()) *err = fallback_msg;
    shutdown();
    (void)cudaGetLastError();
    return false;
  };
  auto fail_classify = [&](const std::string& fallback_msg) -> bool {
    const cudaError_t last_ce = cudaPeekAtLastError();
    if (last_ce != cudaSuccess) {
      return fail_load(classify_dspark_cuda_err(last_ce), fallback_msg);
    }
    const bool oom = err && is_vram_capacity_error_msg(*err);
    return fail_load(oom ? DsparkLoadError::VramInsufficient : DsparkLoadError::Other, fallback_msg);
  };
  cudaError_t first_ce = cudaSuccess;
  auto alloc_zero = [&](auto& dst, size_t count, std::vector<void*>& allocs, const char* label) {
    using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
    if (first_ce != cudaSuccess) {
      dst = nullptr;
      return;
    }
    cudaError_t ce = cudaSuccess;
    dst = dev_alloc_zero<ElemT>(count, allocs, err, label, &ce);
    if (!dst && ce != cudaSuccess) first_ce = ce;
  };
  if (out_err_kind) *out_err_kind = DsparkLoadError::None;
  shutdown();
  strict_lossless_ = strict_lossless;
  dev_ = device_id;
  max_ctx_ = std::clamp((max_ctx > 0) ? max_ctx : Config::kMaxPosEmbed, 1, Config::kMaxPosEmbed);
  rope_max_pos_ = std::max(max_ctx_ + Config::kMaxDsparkBlock + 8, Config::kSlidingWindow + Config::kMaxDsparkBlock + 8);
  lm_head_dev_ = lm_head_dev;
  lm_head_fp8_w_ = lm_head_fp8_w;
  lm_head_fp8_s_ = lm_head_fp8_s;
  embed_host_f16_ = embed_host_f16;
  const cudaError_t set_ce = cudaSetDevice(dev_);
  if (set_ce != cudaSuccess) {
    return fail_load(classify_dspark_cuda_err(set_ce),
                     std::string("DsparkEngine: cudaSetDevice failed: ") + cudaGetErrorString(set_ce));
  }
  (void)cudaGetLastError();
  const VxdsShard* sh_ptr = shared_shard_opt;
  if (!sh_ptr) {
    if (!shard_.open(dspark_vxds, err)) return fail_load(DsparkLoadError::Other, "DsparkEngine: failed to open drafter shard");
    sh_ptr = &shard_;
  }
  const VxdsShard& sh = *sh_ptr;

  if (!embed_host_f16_) {
    ensure_embed_host_f16(sh, &embed_host_f16_, &embed_host_owned_, nullptr);
  }

  if (!detect_shard_expert_dtype(sh, "mtp.0.ffn.experts.0", &expert_dtype_, err)) {
    return fail_load(DsparkLoadError::Other, "DsparkEngine: failed to detect drafter expert dtype");
  }

  if (!load_quant_mat(sh, "mtp.0.main_proj", Config::kDim, 3 * Config::kDim,
                      0, Config::kDim, 0, 3 * Config::kDim,
                      &main_proj_w_, &main_proj_s_, &main_proj_q8p_, dev_allocs_, false, err)) {
    return fail_classify("DsparkEngine: failed to load mtp.0.main_proj");
  }
  main_norm_w_ = dev_alloc_as_f32(sh, "mtp.0.main_norm.weight", dev_allocs_, false, err);
  out_norm_w_ = dev_alloc_as_f32(sh, "mtp.2.norm.weight", dev_allocs_, false, err);
  markov_embed_dev_ = dev_alloc_as_f16(sh, "mtp.2.markov_head.embed.weight", dev_allocs_, false, err);
  conf_proj_w_ = dev_alloc_as_f32(sh, "mtp.2.confidence_head.proj.weight", dev_allocs_, false, err);
  if (!main_proj_w_ || !main_norm_w_ || !out_norm_w_ || !markov_embed_dev_ || !conf_proj_w_) {
    return fail_classify("DsparkEngine: failed to allocate core drafter weights");
  }

  bool allow_q8p_markov = true;
  if (const auto b = parse_env_bool("VXDS_Q8P_MARKOV_HEAD"); b.has_value()) {
    allow_q8p_markov = *b;
  }
  const TensorView* tv_mk = sh.find("mtp.2.markov_head.head.weight");
  if (allow_q8p_markov && tv_mk && tv_mk->dtype == DType::GGUF_Q8_0) {
    uint8_t* w_u8 = nullptr;
    uint8_t* s_u8 = nullptr;
    bool is_q8p = false;
    if (!load_quant_mat(sh, "mtp.2.markov_head.head", Config::kVocabSize, Config::kDsparkMarkovRank,
                        0, Config::kVocabSize, 0, Config::kDsparkMarkovRank,
                        &w_u8, &s_u8, &is_q8p, dev_allocs_, false, err) || !is_q8p) {
      return fail_classify("DsparkEngine: failed to load lossless Q8P mtp.2.markov_head.head.weight");
    }
    markov_head_q8p_w_ = reinterpret_cast<int8_t*>(w_u8);
    markov_head_q8p_s_ = reinterpret_cast<__half*>(s_u8);
  } else {
    bool use_fp8_markov = !exact_head;
    if (!exact_head) {
      if (const auto b = parse_env_bool("VX_DS41_EXACT_HEAD"); b.has_value()) {
        use_fp8_markov = !*b;
      }
      if (const auto b = parse_env_bool("VXDS_FP8_MARKOV_HEAD"); b.has_value()) {
        use_fp8_markov = *b;
      }
    }
    if (use_fp8_markov) {
      __half* tmp_f16 = dev_alloc_as_f16_row_slice_raw(
          sh, "mtp.2.markov_head.head.weight", 0, Config::kVocabSize, Config::kDsparkMarkovRank, err);
      if (!tmp_f16) return fail_classify("DsparkEngine: failed to allocate FP16 staging for mtp.2.markov_head.head.weight");
      first_ce = cudaSuccess;
      alloc_zero(markov_head_fp8_w_, static_cast<size_t>(Config::kVocabSize) * Config::kDsparkMarkovRank,
                 dev_allocs_, "mtp.2.markov_head.head.weight (FP8)");
      alloc_zero(markov_head_fp8_s_, static_cast<size_t>(Config::kVocabSize / 32) * (Config::kDsparkMarkovRank / 32),
                 dev_allocs_, "mtp.2.markov_head.head.weight (FP8 scales)");
      if (!markov_head_fp8_w_ || !markov_head_fp8_s_) {
        cudaFree(tmp_f16);
        return fail_load(classify_dspark_cuda_err(first_ce),
                         "DsparkEngine: cudaMalloc failed for FP8 markov_head weights/scales");
      }
      kern::launch_quantize_f16_to_fp8_blk32(tmp_f16, markov_head_fp8_w_, markov_head_fp8_s_,
                                             Config::kVocabSize, Config::kDsparkMarkovRank, nullptr);
      const cudaError_t q_ce = cudaDeviceSynchronize();
      cudaFree(tmp_f16);
      if (q_ce != cudaSuccess) {
        return fail_load(classify_dspark_cuda_err(q_ce),
                         std::string("DsparkEngine: FP8 markov_head quantize sync failed: ") + cudaGetErrorString(q_ce));
      }
    } else {
      markov_head_dev_ = dev_alloc_as_f16(sh, "mtp.2.markov_head.head.weight", dev_allocs_, false, err);
      if (!markov_head_dev_) return fail_classify("DsparkEngine: failed to allocate FP16 mtp.2.markov_head.head.weight");
    }
  }

  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    const std::string prefix = "mtp." + std::to_string(m) + ".";
    if (!load_dense_layer(sh, prefix, Config::kNumLayers + m, false, mtp_layers_[m], dev_allocs_, err)) {
      return fail_classify("DsparkEngine: failed to load dense layer " + prefix);
    }
  }

  first_ce = cudaSuccess;
  alloc_zero(rope_cos_, static_cast<size_t>(rope_max_pos_) * (Config::kRopeHeadDim / 2), dev_allocs_, "DsparkEngine RoPE cos");
  alloc_zero(rope_sin_, static_cast<size_t>(rope_max_pos_) * (Config::kRopeHeadDim / 2), dev_allocs_, "DsparkEngine RoPE sin");
  if (!rope_cos_ || !rope_sin_) {
    return fail_load(classify_dspark_cuda_err(first_ce), "DsparkEngine: cudaMalloc RoPE tables failed");
  }
  kern::launch_precompute_rope(rope_cos_, rope_sin_, rope_max_pos_, Config::kRopeHeadDim,
                               0, Config::kRopeTheta, 1.0f, 32.0f, 1.0f, nullptr);

  constexpr int B = Config::kMaxDsparkBlock;
  constexpr int kMaxDsparkTasks = B * Config::kDsparkExpertsPerTok;
  const size_t main_x_elems = static_cast<size_t>(std::max(512, Config::kSlidingWindow)) * Config::kDim;
  const size_t sub_elems = std::max<size_t>({
      static_cast<size_t>(B) * Config::kNumHeads * Config::kHeadDim,
      static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim,
      static_cast<size_t>(B) * (Config::kQLoraRank + Config::kHeadDim),
      static_cast<size_t>(B) * Config::kDim});
  const size_t tmp_elems = std::max<size_t>(
      static_cast<size_t>(B) * Config::kNumHeads * Config::kHeadDim,
      static_cast<size_t>(Config::kSlidingWindow) * Config::kDim);
  first_ce = cudaSuccess;
  alloc_zero(d_main_x_, main_x_elems, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_h4_, static_cast<size_t>(B) * 4 * Config::kDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_h4_alt_, static_cast<size_t>(B) * 4 * Config::kDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_x_norm_, static_cast<size_t>(B) * Config::kDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_sub_, sub_elems, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_tmp_, tmp_elems, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_ao_, static_cast<size_t>(B) * Config::kNumHeads * Config::kHeadDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_sg_, static_cast<size_t>(B) * Config::kMoeInterDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_su_, static_cast<size_t>(B) * Config::kMoeInterDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_sm_, static_cast<size_t>(B) * Config::kMoeInterDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_pre_mix_, static_cast<size_t>(B) * 4, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_next_pre_, static_cast<size_t>(B) * 4, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_post_, static_cast<size_t>(B) * 4, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_comb_, static_cast<size_t>(B) * 16, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_y_accum_, static_cast<size_t>(B) * Config::kDim, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_logits_, static_cast<size_t>(B) * Config::kVocabSize, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_markov_bias_, Config::kVocabSize, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_conf_out_, B, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_draft_ids_, B + 4, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_top2_, B + 4, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_ts_state_, 1, dev_allocs_, "DsparkEngine TreeSpark state");
  alloc_zero(d_top4z_, 1, dev_allocs_, "DsparkEngine TreeSpark top4z");
  alloc_zero(d_ts_res_, 1, dev_allocs_, "DsparkEngine TreeSpark result");
  alloc_zero(d_top32_, B, dev_allocs_, "DsparkEngine Top32 sampler buffer");
  alloc_zero(d_idxs_, static_cast<size_t>(B) * (Config::kSlidingWindow + B), dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_router_idx_, static_cast<size_t>(B) * Config::kDsparkExpertsPerTok, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_router_w_, static_cast<size_t>(B) * Config::kDsparkExpertsPerTok, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_argmax_, 1, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_gpu_tasks_, static_cast<size_t>(kMaxDsparkTasks) * sizeof(kern::HotExpertTask), dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_gpu_tok_ids_, kMaxDsparkTasks, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_gpu_tok_wts_, kMaxDsparkTasks, dev_allocs_, "DsparkEngine runtime buffers");
  alloc_zero(d_gpu_scratch_inter_, static_cast<size_t>(kMaxDsparkTasks) * Config::kMoeInterDim, dev_allocs_, "DsparkEngine runtime buffers");
  if (first_ce != cudaSuccess || !d_main_x_ || !d_h4_ || !d_h4_alt_ || !d_x_norm_ || !d_sub_ || !d_tmp_ || !d_ao_ ||
      !d_sg_ || !d_su_ || !d_sm_ || !d_pre_mix_ || !d_next_pre_ || !d_post_ || !d_comb_ ||
      !d_y_accum_ || !d_logits_ || !d_markov_bias_ || !d_conf_out_ || !d_draft_ids_ || !d_top2_ ||
      !d_ts_state_ || !d_top4z_ || !d_ts_res_ || !d_top32_ ||
      !d_idxs_ || !d_router_idx_ || !d_router_w_ || !d_argmax_ || !d_gpu_tasks_ ||
      !d_gpu_tok_ids_ || !d_gpu_tok_wts_ || !d_gpu_scratch_inter_) {
    return fail_load(classify_dspark_cuda_err(first_ce), "DsparkEngine: cudaMalloc runtime buffers failed");
  }

  size_t f_now = 0, t_now = 0;
  const cudaError_t mem_ce = cudaMemGetInfo(&f_now, &t_now);
  if (mem_ce != cudaSuccess) {
    return fail_load(classify_dspark_cuda_err(mem_ce),
                     std::string("DsparkEngine: cudaMemGetInfo failed: ") + cudaGetErrorString(mem_ce));
  }
  // Keep headroom for main stage activation scratch, cuBLAS workspace, and fair main-model expert share.
  const uint64_t dspark_reserve = std::max<uint64_t>(384ULL << 20, min_free_reserve_opt);
  uint64_t dspark_vram_budget =
      (static_cast<uint64_t>(f_now) > dspark_reserve)
          ? std::min<uint64_t>(10ULL << 30, static_cast<uint64_t>(f_now) - dspark_reserve)
          : 0ULL;
  if (max_vram_budget_opt > 0) {
    dspark_vram_budget = std::min<uint64_t>(dspark_vram_budget, max_vram_budget_opt);
  }
  if (!expert_pool_.init(dev_, Config::kNumLayers, Config::kTotalLayers, sh,
                         dspark_vram_budget, expert_dtype_, nullptr, true, err,
                         /*ep_rank=*/0, /*ep_size=*/1, /*custom_owner_mask=*/nullptr,
                         /*vram_only_aux=*/false, /*forbid_lossy_vram_pack=*/strict_lossless_)) {
    return fail_classify("DsparkEngine: expert pool init failed");
  }

  DType u_dt = expert_dtype_;
  all_vram_gpu_moe_ = (expert_pool_.vram_slots() == expert_pool_.total_experts()) &&
                      !expert_pool_.s3_promo_enabled() &&
                      expert_pool_.vram_dtype_uniform(&u_dt);
  if (all_vram_gpu_moe_) {
    uniform_vram_dtype_ = u_dt;
    std::vector<const uint8_t*> h_ptrs(Config::kDsparkRoutedExperts);
    for (int m = 0; m < Config::kNumMtpLayers; ++m) {
      for (int e = 0; e < Config::kDsparkRoutedExperts; ++e) {
        h_ptrs[static_cast<size_t>(e)] = expert_pool_.vram_ptr(Config::kNumLayers + m, e);
        if (!h_ptrs[static_cast<size_t>(e)]) all_vram_gpu_moe_ = false;
      }
      if (all_vram_gpu_moe_) {
        const uint8_t** dp = dev_alloc_zero<const uint8_t*>(Config::kDsparkRoutedExperts, dev_allocs_);
        if (!dp) {
          (void)cudaGetLastError();
          all_vram_gpu_moe_ = false;
          break;
        }
        if (cudaMemcpy(dp, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
          (void)cudaGetLastError();
          all_vram_gpu_moe_ = false;
          break;
        }
        d_expert_ptrs_[m] = dp;
      }
    }
  }
  cudaError_t hce = cudaMallocHost(&h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_draft_pin_, static_cast<size_t>(B + 4) * sizeof(int32_t));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_conf_pin_, static_cast<size_t>(B) * sizeof(float));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_top2_pin_, static_cast<size_t>(B + 4) * sizeof(kern::Top2Out));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_ts_res_pin_, sizeof(kern::GpuTreeSparkResult));
  if (hce != cudaSuccess || !h_emb_pin_ || !h_draft_pin_ || !h_conf_pin_ || !h_top2_pin_ || !h_ts_res_pin_) {
    return fail_load(classify_dspark_cuda_err(hce),
                     std::string("DsparkEngine: cudaMallocHost pinned buffers failed: ") + cudaGetErrorString(hce));
  }
  if (embed_host_f16_) {
    const uint16_t* noise_emb = embed_host_f16_ + static_cast<size_t>(Config::kDsparkNoiseTokenId) * Config::kDim;
    for (int i = 1; i < B; ++i) {
      std::memcpy(h_emb_pin_ + static_cast<size_t>(i) * Config::kDim, noise_emb, Config::kDim * sizeof(uint16_t));
    }
  }
  h_logits_tmp_.resize(Config::kVocabSize);
  const cudaError_t sync_ce = cudaDeviceSynchronize();
  if (sync_ce != cudaSuccess) {
    return fail_load(classify_dspark_cuda_err(sync_ce),
                     std::string("DsparkEngine: CUDA init sync failed: ") + cudaGetErrorString(sync_ce));
  }
  last_fail_state_ = DsparkFailureState{};
  unrecoverable_error_ = false;
  loaded_ = true;
  return true;
}

bool DsparkEngine::reset_kv(cudaStream_t single_stream_opt) {
  if (!loaded_) return !unrecoverable_error_;
  if (unrecoverable_error_) return false;
  if (needs_recovery()) {
    recover_after_partial_launch_failure(single_stream_opt);
    return !unrecoverable_error_ && !coll_launch_aborted_ && !needs_recovery();
  }
  constexpr size_t kMtpKvBytes = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim * sizeof(__half);
  if (tp_size_ == 4) {
    bool kv_ok = true;
    for (int r = 0; r < 4; ++r) {
      auto& rk = tp_ranks_[r];
      cudaError_t ce = cudaSetDevice(rk.dev);
      // Codex R6 P1-2: Drain any pre-existing CUDA error BEFORE cudaMemsetAsync so a prior recoverable
      // error is not misclassified as a fatal KV-zeroing failure, while preserving sticky device faults!
      if (ce == cudaSuccess) {
        const cudaError_t prev = cudaGetLastError();
        if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(prev))) ce = prev;
      }
      if (ce == cudaSuccess && rk.aux_stream) ce = cudaStreamSynchronize(rk.aux_stream);
      if (ce == cudaSuccess) {
        for (int m = 0; m < Config::kNumMtpLayers; ++m) {
          if (!rk.mtp_layers[m].win_kv_cache) continue;
          ce = cudaMemsetAsync(rk.mtp_layers[m].win_kv_cache, 0, kMtpKvBytes, rk.stream);
          if (ce != cudaSuccess) break;
        }
      }
      if (ce == cudaSuccess) {
        ce = (rk.stream != nullptr) ? cudaStreamSynchronize(rk.stream) : cudaDeviceSynchronize();
      }
      if (ce == cudaSuccess) ce = cudaGetLastError();
      if (ce != cudaSuccess) {
        kv_ok = false;
        (void)cudaGetLastError();
      }
    }
    if (!kv_ok) {
      unrecoverable_error_ = true;
      coll_launch_aborted_ = true;
      return false;
    }
    return true;
  }
  const cudaStream_t zstream = (single_stream_opt != nullptr) ? single_stream_opt : last_single_stream_;
  cudaError_t ce = cudaSetDevice(dev_);
  if (ce == cudaSuccess) {
    const cudaError_t prev = cudaGetLastError();
    if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(prev))) ce = prev;
  }
  if (ce == cudaSuccess) {
    for (int m = 0; m < Config::kNumMtpLayers; ++m) {
      if (!mtp_layers_[m].win_kv_cache) continue;
      ce = cudaMemsetAsync(mtp_layers_[m].win_kv_cache, 0, kMtpKvBytes, zstream);
      if (ce != cudaSuccess) break;
    }
  }
  if (ce == cudaSuccess) {
    ce = (zstream != nullptr) ? cudaStreamSynchronize(zstream) : cudaDeviceSynchronize();
  }
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    unrecoverable_error_ = true;
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void DsparkEngine::recover_after_partial_launch_failure(cudaStream_t single_stream_opt) {
  // Codex R5 P1-3: Keep failure/abort state ARMED until EVERY stream drain, async KV zeroing on the
  // actual non-blocking consumer stream(s), and post-zeroing stream synchronization succeeds!
  if (!loaded_) {
    if (!unrecoverable_error_) {
      coll_launch_aborted_ = false;
      last_fail_state_ = DsparkFailureState{};
    }
    return;
  }
  constexpr size_t kMtpKvBytes = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim * sizeof(__half);
  if (tp_size_ != 4) {
    const cudaStream_t zstream = (single_stream_opt != nullptr) ? single_stream_opt : last_single_stream_;
    cudaError_t dce = cudaSetDevice(dev_);
    (void)cudaGetLastError();
    const bool all_drained = (dce == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
    if (!all_drained) (void)cudaGetLastError();
    bool kv_zero_ok = false;
    if (all_drained && !unrecoverable_error_) {
      cudaError_t zce = cudaSuccess;
      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        if (!mtp_layers_[m].win_kv_cache) continue;
        zce = cudaMemsetAsync(mtp_layers_[m].win_kv_cache, 0, kMtpKvBytes, zstream);
        if (zce != cudaSuccess) break;
      }
      if (zce == cudaSuccess) {
        zce = (zstream != nullptr) ? cudaStreamSynchronize(zstream) : cudaDeviceSynchronize();
      }
      if (zce == cudaSuccess) zce = cudaGetLastError();
      kv_zero_ok = (zce == cudaSuccess);
      if (!kv_zero_ok) (void)cudaGetLastError();
    }
    if (!ds41_recovery_should_clear_failure(unrecoverable_error_, all_drained, kv_zero_ok)) {
      unrecoverable_error_ = true;
      return;  // Keep last_fail_state_ armed!
    }
    last_fail_state_ = DsparkFailureState{};
    return;
  }
  if (h_coll_gate_ != nullptr) {
    const uint32_t target_gen = (coll_gate_gen_ > 0u) ? coll_gate_gen_ : 1u;
    ds41_coll_gate_raise_abort(h_coll_gate_, target_gen);
  }
  bool all_drained = true;
  for (int r = 0; r < 4; ++r) {
    auto& rk = tp_ranks_[r];
    if (cudaSetDevice(rk.dev) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
      continue;
    }
    (void)cudaGetLastError();
    if (rk.stream && cudaStreamSynchronize(rk.stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    }
    if (rk.aux_stream && cudaStreamSynchronize(rk.aux_stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    }
  }
  if (!all_drained || unrecoverable_error_) {
    // Keep abort_gen raised, coll_launch_aborted_, last_fail_state_, & unrecoverable_error_ sticky.
    unrecoverable_error_ = true;
    coll_launch_aborted_ = true;
    return;
  }
  bool kv_zero_ok = true;
  for (int r = 0; r < 4; ++r) {
    auto& rk = tp_ranks_[r];
    cudaError_t zce = cudaSetDevice(rk.dev);
    if (zce == cudaSuccess) {
      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        if (!rk.mtp_layers[m].win_kv_cache) continue;
        zce = cudaMemsetAsync(rk.mtp_layers[m].win_kv_cache, 0, kMtpKvBytes, rk.stream);
        if (zce != cudaSuccess) break;
      }
    }
    if (zce == cudaSuccess) {
      zce = (rk.stream != nullptr) ? cudaStreamSynchronize(rk.stream) : cudaDeviceSynchronize();
    }
    if (zce == cudaSuccess) zce = cudaGetLastError();
    if (zce != cudaSuccess) {
      kv_zero_ok = false;
      (void)cudaGetLastError();
    }
  }
  if (!ds41_recovery_should_clear_failure(unrecoverable_error_, all_drained, kv_zero_ok)) {
    unrecoverable_error_ = true;
    coll_launch_aborted_ = true;
    return;  // Keep last_fail_state_ & coll_launch_aborted_ armed!
  }
  for (int r = 0; r < 4; ++r) {
    auto& rk = tp_ranks_[r];
    for (int s = 0; s < TpRankState::kGraphArgsRing; ++s) rk.graph_args_in_use[s] = false;
    rk.graph_args_cursor = 0;
  }
  if (h_coll_gate_ != nullptr) {
    *h_coll_gate_ = Ds41CollLaunchGate{};
  }
  coll_gate_gen_ = 0u;
  coll_launch_aborted_ = false;
  last_fail_state_ = DsparkFailureState{};
}

bool DsparkEngine::snapshot_kv(DsparkKvSnapshot* out, std::string* err) const {
  if (!out) {
    if (err) *err = "DsparkEngine::snapshot_kv: null output";
    return false;
  }
  out->win_kv.clear();
  if (!loaded_) return true;
  constexpr size_t kLayerElems = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim;
  constexpr size_t kLayerBytes = kLayerElems * sizeof(uint16_t);
  out->win_kv.resize(static_cast<size_t>(Config::kNumMtpLayers) * kLayerElems);
  const int src_dev = (tp_size_ == 4) ? tp_ranks_[0].dev : dev_;
  const cudaError_t dce = cudaSetDevice(src_dev);
  if (dce != cudaSuccess) {
    if (err) *err = std::string("DsparkEngine::snapshot_kv cudaSetDevice failed: ") + cudaGetErrorString(dce);
    return false;
  }
  if (tp_size_ == 4 && tp_ranks_[0].stream) {
    const cudaError_t sce = cudaStreamSynchronize(tp_ranks_[0].stream);
    if (sce != cudaSuccess) {
      if (err) *err = std::string("DsparkEngine::snapshot_kv sync failed: ") + cudaGetErrorString(sce);
      return false;
    }
  }
  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    const __half* src = (tp_size_ == 4) ? tp_ranks_[0].mtp_layers[m].win_kv_cache : mtp_layers_[m].win_kv_cache;
    const cudaError_t ce = cudaMemcpy(out->win_kv.data() + static_cast<size_t>(m) * kLayerElems,
                                      src, kLayerBytes, cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("DsparkEngine::snapshot_kv D2H failed: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  return true;
}

bool DsparkEngine::restore_kv(const DsparkKvSnapshot& snap, std::string* err) {
  if (unrecoverable_error_) {
    if (err) *err = "DsparkEngine::restore_kv: unrecoverable CUDA error (re-init required)";
    return false;
  }
  if (!loaded_) return true;
  constexpr size_t kLayerElems = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim;
  constexpr size_t kLayerBytes = kLayerElems * sizeof(uint16_t);
  if (snap.win_kv.size() != static_cast<size_t>(Config::kNumMtpLayers) * kLayerElems) {
    if (err) *err = "DsparkEngine::restore_kv: snapshot size mismatch";
    return false;
  }
  if (tp_size_ == 4) {
    for (int r = 0; r < 4; ++r) {
      cudaError_t ce = cudaSetDevice(tp_ranks_[r].dev);
      if (ce == cudaSuccess && tp_ranks_[r].stream) ce = cudaStreamSynchronize(tp_ranks_[r].stream);
      if (ce != cudaSuccess) {
        if (ds41_cuda_error_is_unrecoverable(static_cast<int>(ce))) unrecoverable_error_ = true;
        if (err) *err = std::string("DsparkEngine::restore_kv rank sync failed: ") + cudaGetErrorString(ce);
        return false;
      }
      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        ce = cudaMemcpy(tp_ranks_[r].mtp_layers[m].win_kv_cache,
                        snap.win_kv.data() + static_cast<size_t>(m) * kLayerElems,
                        kLayerBytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
          if (ds41_cuda_error_is_unrecoverable(static_cast<int>(ce))) unrecoverable_error_ = true;
          if (err) *err = std::string("DsparkEngine::restore_kv H2D failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
    }
    return true;
  }
  const cudaError_t dce = cudaSetDevice(dev_);
  if (dce != cudaSuccess) {
    if (ds41_cuda_error_is_unrecoverable(static_cast<int>(dce))) unrecoverable_error_ = true;
    if (err) *err = std::string("DsparkEngine::restore_kv cudaSetDevice failed: ") + cudaGetErrorString(dce);
    return false;
  }
  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    const cudaError_t ce = cudaMemcpy(mtp_layers_[m].win_kv_cache,
                                      snap.win_kv.data() + static_cast<size_t>(m) * kLayerElems,
                                      kLayerBytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
      if (ds41_cuda_error_is_unrecoverable(static_cast<int>(ce))) unrecoverable_error_ = true;
      if (err) *err = std::string("DsparkEngine::restore_kv H2D failed: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  return true;
}

bool DsparkEngine::load_tpep4(const std::filesystem::path& dspark_vxds, const int devs[4],
                              const cudaStream_t streams[4],
                              const uint8_t* const lm_head_fp8_w[4], const uint8_t* const lm_head_fp8_s[4],
                              const __half* const lm_head_f16[4],
                              const uint16_t* embed_host_f16, TpepLaunchPool* pool,
                              std::string* err,
                              const VxdsShard* shared_shard_opt,
                              bool exact_head,
                              int max_ctx,
                              const uint64_t min_free_reserve_per_rank_opt[4],
                              DsparkLoadError* out_err_kind,
                              bool strict_lossless) {
  auto fail_load = [&](DsparkLoadError kind, const std::string& fallback_msg = {}) -> bool {
    if (out_err_kind) *out_err_kind = kind;
    if (err && err->empty() && !fallback_msg.empty()) *err = fallback_msg;
    shutdown();
    (void)cudaGetLastError();
    return false;
  };
  auto fail_classify = [&](const std::string& fallback_msg) -> bool {
    const cudaError_t last_ce = cudaPeekAtLastError();
    if (last_ce != cudaSuccess) {
      return fail_load(classify_dspark_cuda_err(last_ce), fallback_msg);
    }
    const bool oom = err && is_vram_capacity_error_msg(*err);
    return fail_load(oom ? DsparkLoadError::VramInsufficient : DsparkLoadError::Other, fallback_msg);
  };
  cudaError_t first_ce = cudaSuccess;
  auto alloc_zero = [&](auto& dst, size_t count, std::vector<void*>& allocs, const char* label) {
    using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
    if (first_ce != cudaSuccess) {
      dst = nullptr;
      return;
    }
    cudaError_t ce = cudaSuccess;
    dst = dev_alloc_zero<ElemT>(count, allocs, err, label, &ce);
    if (!dst && ce != cudaSuccess) first_ce = ce;
  };
  if (out_err_kind) *out_err_kind = DsparkLoadError::None;
  shutdown();
  strict_lossless_ = strict_lossless;
  tp_size_ = 4;
  tp_pool_ = pool;
  dev_ = devs[0];
  max_ctx_ = std::clamp((max_ctx > 0) ? max_ctx : Config::kMaxPosEmbed, 1, Config::kMaxPosEmbed);
  rope_max_pos_ = std::max(max_ctx_ + Config::kMaxDsparkBlock + 8, Config::kSlidingWindow + Config::kMaxDsparkBlock + 8);
  embed_host_f16_ = embed_host_f16;
  const VxdsShard* sh_ptr = shared_shard_opt;
  if (!sh_ptr) {
    if (!shard_.open(dspark_vxds, err)) return fail_load(DsparkLoadError::Other, "DsparkEngine(TP4): failed to open drafter shard");
    sh_ptr = &shard_;
  }
  const VxdsShard& sh = *sh_ptr;

  if (!embed_host_f16_) {
    ensure_embed_host_f16(sh, &embed_host_f16_, &embed_host_owned_, nullptr);
  }
  if (!detect_shard_expert_dtype(sh, "mtp.0.ffn.experts.0", &expert_dtype_, err)) {
    return fail_load(DsparkLoadError::Other, "DsparkEngine(TP4): failed to detect drafter expert dtype");
  }

  bool allow_q8p_markov = true;
  if (const auto b = parse_env_bool("VXDS_Q8P_MARKOV_HEAD"); b.has_value()) {
    allow_q8p_markov = *b;
  }
  const TensorView* tv_mk_tp4 = sh.find("mtp.2.markov_head.head.weight");
  const bool use_q8p_markov = allow_q8p_markov && tv_mk_tp4 && tv_mk_tp4->dtype == DType::GGUF_Q8_0;
  bool use_fp8_markov = !exact_head;
  if (!exact_head) {
    if (const auto b = parse_env_bool("VX_DS41_EXACT_HEAD"); b.has_value()) {
      use_fp8_markov = !*b;
    }
    if (const auto b = parse_env_bool("VXDS_FP8_MARKOV_HEAD"); b.has_value()) {
      use_fp8_markov = *b;
    }
  }
  constexpr int V_LOC = Config::kVocabSize / 4;  // 32320
  constexpr int B = Config::kMaxDsparkBlock;     // 10
  constexpr int kMaxDsparkTasks = B * Config::kDsparkExpertsPerTok;  // 30
  constexpr int kLocalHeads = Config::kNumHeads / 4;      // 16
  constexpr int kLocalShInter = Config::kMoeInterDim / 4; // 576
  const size_t rk_main_x_elems = static_cast<size_t>(std::max(512, Config::kSlidingWindow)) * Config::kDim;
  const size_t rk_sub_elems = std::max<size_t>({
      static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim,
      static_cast<size_t>(B) * kLocalHeads * Config::kHeadDim,
      static_cast<size_t>(B) * Config::kDim,
      static_cast<size_t>(B) * (Config::kQLoraRank + Config::kHeadDim)});
  const size_t rk_tmp_elems = std::max<size_t>(
      static_cast<size_t>(B) * kLocalHeads * Config::kHeadDim,
      static_cast<size_t>(Config::kSlidingWindow) * Config::kDim);
  const size_t rk_ao_elems = std::max<size_t>(
      static_cast<size_t>(B) * kLocalHeads * Config::kHeadDim,
      static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim);

  bool all_ranks_uniform = true;
  for (int r = 0; r < 4; ++r) {
    auto& rk = tp_ranks_[r];
    rk.dev = devs[r];
    rk.stream = streams[r];
    rk.lm_head_fp8_w = lm_head_fp8_w ? lm_head_fp8_w[r] : nullptr;
    rk.lm_head_fp8_s = lm_head_fp8_s ? lm_head_fp8_s[r] : nullptr;
    rk.lm_head_f16 = lm_head_f16 ? lm_head_f16[r] : nullptr;
    const cudaError_t set_ce = cudaSetDevice(rk.dev);
    if (set_ce != cudaSuccess) {
      return fail_load(classify_dspark_cuda_err(set_ce),
                       std::string("DsparkEngine(TP4): cudaSetDevice failed: ") + cudaGetErrorString(set_ce));
    }
    (void)cudaGetLastError();

    if (!load_quant_mat(sh, "mtp.0.main_proj", Config::kDim, 3 * Config::kDim,
                        0, Config::kDim, 0, 3 * Config::kDim,
                        &rk.main_proj_w, &rk.main_proj_s, &rk.main_proj_q8p, rk.allocs, false, err)) {
      return fail_classify("DsparkEngine(TP4): failed to load mtp.0.main_proj");
    }
    rk.main_norm_w = dev_alloc_as_f32(sh, "mtp.0.main_norm.weight", rk.allocs, false, err);
    rk.out_norm_w = dev_alloc_as_f32(sh, "mtp.2.norm.weight", rk.allocs, false, err);
    rk.markov_embed_dev = dev_alloc_as_f16(sh, "mtp.2.markov_head.embed.weight", rk.allocs, false, err);
    rk.conf_proj_w = dev_alloc_as_f32(sh, "mtp.2.confidence_head.proj.weight", rk.allocs, false, err);
    if (!rk.main_proj_w || !rk.main_norm_w || !rk.out_norm_w || !rk.markov_embed_dev || !rk.conf_proj_w) {
      return fail_classify("DsparkEngine(TP4): failed to allocate core drafter weights");
    }

    if (use_q8p_markov) {
      uint8_t* w_u8 = nullptr;
      uint8_t* s_u8 = nullptr;
      bool is_q8p = false;
      if (!load_quant_mat(sh, "mtp.2.markov_head.head", Config::kVocabSize, Config::kDsparkMarkovRank,
                          static_cast<size_t>(r) * V_LOC, V_LOC, 0, Config::kDsparkMarkovRank,
                          &w_u8, &s_u8, &is_q8p, rk.allocs, false, err) || !is_q8p) {
        return fail_classify("DsparkEngine(TP4): failed to load lossless Q8P markov_head");
      }
      rk.markov_head_q8p_w = reinterpret_cast<int8_t*>(w_u8);
      rk.markov_head_q8p_s = reinterpret_cast<__half*>(s_u8);
    } else if (use_fp8_markov) {
      __half* tmp_f16 = dev_alloc_as_f16_row_slice_raw(
          sh, "mtp.2.markov_head.head.weight", static_cast<size_t>(r) * V_LOC, V_LOC, Config::kDsparkMarkovRank, err);
      if (!tmp_f16) return fail_classify("DsparkEngine(TP4): failed to allocate FP16 staging for markov_head");
      const size_t slice_elems = static_cast<size_t>(V_LOC) * Config::kDsparkMarkovRank;
      first_ce = cudaSuccess;
      alloc_zero(rk.markov_head_fp8_w, slice_elems, rk.allocs, "mtp.2.markov_head.head.weight (TP4 FP8)");
      alloc_zero(rk.markov_head_fp8_s, static_cast<size_t>(V_LOC / 32) * (Config::kDsparkMarkovRank / 32),
                 rk.allocs, "mtp.2.markov_head.head.weight (TP4 FP8 scales)");
      if (!rk.markov_head_fp8_w || !rk.markov_head_fp8_s) {
        cudaFree(tmp_f16);
        return fail_load(classify_dspark_cuda_err(first_ce),
                         "DsparkEngine(TP4): cudaMalloc failed for FP8 markov_head weights/scales on GPU " + std::to_string(rk.dev));
      }
      kern::launch_quantize_f16_to_fp8_blk32(tmp_f16, rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                             V_LOC, Config::kDsparkMarkovRank, nullptr);
      const cudaError_t q_ce = cudaDeviceSynchronize();
      cudaFree(tmp_f16);
      if (q_ce != cudaSuccess) {
        return fail_load(classify_dspark_cuda_err(q_ce),
                         std::string("DsparkEngine(TP4): FP8 markov_head quantize sync failed on GPU ") +
                         std::to_string(rk.dev) + ": " + cudaGetErrorString(q_ce));
      }
    } else {
      rk.markov_head_f16 = dev_alloc_as_f16_row_slice(
          sh, "mtp.2.markov_head.head.weight",
          static_cast<size_t>(r) * V_LOC, V_LOC, Config::kDsparkMarkovRank, rk.allocs, err);
      if (!rk.markov_head_f16) return fail_classify("DsparkEngine(TP4): failed to allocate FP16 markov_head");
    }

    for (int m = 0; m < Config::kNumMtpLayers; ++m) {
      const std::string prefix = "mtp." + std::to_string(m) + ".";
      if (!load_dense_layer(sh, prefix, Config::kNumLayers + m, false, rk.mtp_layers[m], rk.allocs, err, r, 4)) {
        return fail_classify("DsparkEngine(TP4): failed to load dense layer " + prefix);
      }
    }

    size_t f_tp4 = 0, t_tp4 = 0;
    const cudaError_t mem_ce = cudaMemGetInfo(&f_tp4, &t_tp4);
    if (mem_ce != cudaSuccess) {
      return fail_load(classify_dspark_cuda_err(mem_ce),
                       std::string("DsparkEngine(TP4): cudaMemGetInfo failed: ") + cudaGetErrorString(mem_ce));
    }
    const uint64_t rank_min_res = min_free_reserve_per_rank_opt ? min_free_reserve_per_rank_opt[r] : 0ULL;
    const uint64_t tp4_reserve = std::max<uint64_t>(256ULL << 20, rank_min_res);
    const uint64_t tp4_budget =
        (static_cast<uint64_t>(f_tp4) > tp4_reserve)
            ? std::min<uint64_t>(4ULL << 30, static_cast<uint64_t>(f_tp4) - tp4_reserve)
            : 0ULL;
    if (!rk.expert_pool.init(rk.dev, Config::kNumLayers, Config::kTotalLayers, sh,
                             tp4_budget, expert_dtype_, nullptr, false, err, r, 4,
                             /*custom_owner_mask=*/nullptr, /*vram_only_aux=*/false,
                             /*forbid_lossy_vram_pack=*/strict_lossless_)) {
      return fail_classify("DsparkEngine(TP4): expert pool init failed on GPU " + std::to_string(rk.dev));
    }
    if (rk.expert_pool.vram_slots() != rk.expert_pool.total_experts()) {
      return fail_load(DsparkLoadError::VramInsufficient,
                       "DsparkEngine(TP4): failed to fit all local DSpark experts in VRAM on GPU " + std::to_string(rk.dev));
    }

    DType rk_dt = expert_dtype_;
    rk.all_vram_gpu_moe = !rk.expert_pool.s3_promo_enabled() && rk.expert_pool.vram_dtype_uniform(&rk_dt);
    if (rk.all_vram_gpu_moe) {
      rk.uniform_vram_dtype = rk_dt;
      std::vector<const uint8_t*> h_ptrs(Config::kDsparkRoutedExperts, nullptr);
      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        for (int e = 0; e < Config::kDsparkRoutedExperts; ++e) {
          if ((e & 3) == r) {
            h_ptrs[static_cast<size_t>(e)] = rk.expert_pool.vram_ptr(Config::kNumLayers + m, e);
            if (!h_ptrs[static_cast<size_t>(e)]) rk.all_vram_gpu_moe = false;
          } else {
            h_ptrs[static_cast<size_t>(e)] = nullptr;
          }
        }
        if (rk.all_vram_gpu_moe) {
          const uint8_t** dp = dev_alloc_zero<const uint8_t*>(Config::kDsparkRoutedExperts, rk.allocs);
          if (!dp || cudaMemcpy(dp, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            rk.all_vram_gpu_moe = false;
            break;
          }
          rk.d_expert_ptrs[m] = dp;
        }
      }
    }
    all_ranks_uniform = all_ranks_uniform && rk.all_vram_gpu_moe;

    first_ce = cudaSuccess;
    alloc_zero(rk.rope_cos, static_cast<size_t>(rope_max_pos_) * (Config::kRopeHeadDim / 2), rk.allocs, "DsparkEngine(TP4) RoPE cos");
    alloc_zero(rk.rope_sin, static_cast<size_t>(rope_max_pos_) * (Config::kRopeHeadDim / 2), rk.allocs, "DsparkEngine(TP4) RoPE sin");
    if (!rk.rope_cos || !rk.rope_sin) {
      return fail_load(classify_dspark_cuda_err(first_ce),
                       "DsparkEngine(TP4): cudaMalloc RoPE tables failed on GPU " + std::to_string(rk.dev));
    }
    kern::launch_precompute_rope(rk.rope_cos, rk.rope_sin, rope_max_pos_, Config::kRopeHeadDim,
                                 0, Config::kRopeTheta, 1.0f, 32.0f, 1.0f, nullptr);

    first_ce = cudaSuccess;
    alloc_zero(rk.d_main_x, rk_main_x_elems, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_h4, static_cast<size_t>(B) * 4 * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_h4_alt, static_cast<size_t>(B) * 4 * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_x_norm, static_cast<size_t>(B) * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_sub, rk_sub_elems, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_tmp, rk_tmp_elems, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_ao, rk_ao_elems, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_sg, static_cast<size_t>(B) * kLocalShInter, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_su, static_cast<size_t>(B) * kLocalShInter, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_sm, static_cast<size_t>(B) * kLocalShInter, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_sub_local[0], static_cast<size_t>(B) * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_sub_local[1], static_cast<size_t>(B) * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_y_accum_buf[0], static_cast<size_t>(B) * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_y_accum_buf[1], static_cast<size_t>(B) * Config::kDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_mhc_scratch, static_cast<size_t>(B) * Config::kDsparkRoutedExperts, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_pre_mix, static_cast<size_t>(B) * 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_next_pre, static_cast<size_t>(B) * 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_post, static_cast<size_t>(B) * 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_comb, static_cast<size_t>(B) * 16, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_logits, static_cast<size_t>(B) * V_LOC, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_conf_out, B, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_idxs, static_cast<size_t>(B) * (Config::kSlidingWindow + B), rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_router_idx, static_cast<size_t>(B) * Config::kDsparkExpertsPerTok, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_router_w, static_cast<size_t>(B) * Config::kDsparkExpertsPerTok, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_draft_ids, B + 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_top2_local, B + 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_top2_global, B + 4, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_top2_ll8_buf, static_cast<size_t>(kern::kTop2Ll8Slots) * 16ULL, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_ts_state, 1, rk.allocs, "DsparkEngine(TP4) TreeSpark state");
    alloc_zero(rk.d_top4z_local, 1, rk.allocs, "DsparkEngine(TP4) TreeSpark top4z local");
    alloc_zero(rk.d_top4z_global, 1, rk.allocs, "DsparkEngine(TP4) TreeSpark top4z global");
    alloc_zero(rk.d_ts_res, 1, rk.allocs, "DsparkEngine(TP4) TreeSpark result");
    alloc_zero(rk.d_top4z_ll8_buf, static_cast<size_t>(kern::kTop4ZLl8Slots) * 4ULL * static_cast<size_t>(kern::kTop4ZWords),
               rk.allocs, "DsparkEngine(TP4) TreeSpark LL8 top4z ring");
    alloc_zero(rk.d_top32_local, B, rk.allocs, "DsparkEngine(TP4) Top32 sampler buffer");
    alloc_zero(rk.d_graph_args, 1, rk.allocs, "DsparkEngine(TP4) graph args");
    alloc_zero(rk.d_gpu_tasks, static_cast<size_t>(kMaxDsparkTasks) * sizeof(kern::HotExpertTask), rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_gpu_tok_ids, kMaxDsparkTasks, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_gpu_tok_wts, kMaxDsparkTasks, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    alloc_zero(rk.d_gpu_scratch_inter, static_cast<size_t>(kMaxDsparkTasks) * Config::kMoeInterDim, rk.allocs, "DsparkEngine(TP4) runtime buffers");
    if (first_ce == cudaSuccess) {
      const cudaError_t gce = cudaMallocHost(
          &rk.h_graph_args_ring,
          static_cast<size_t>(TpRankState::kGraphArgsRing) * sizeof(kern::DsparkGraphArgs));
      if (gce != cudaSuccess) first_ce = gce;
    }
    if (first_ce != cudaSuccess || !rk.d_main_x || !rk.d_h4 || !rk.d_h4_alt || !rk.d_x_norm || !rk.d_sub || !rk.d_tmp || !rk.d_ao ||
        !rk.d_sg || !rk.d_su || !rk.d_sm || !rk.d_sub_local[0] || !rk.d_sub_local[1] ||
        !rk.d_y_accum_buf[0] || !rk.d_y_accum_buf[1] || !rk.d_mhc_scratch || !rk.d_pre_mix ||
        !rk.d_next_pre || !rk.d_post || !rk.d_comb || !rk.d_logits || !rk.d_conf_out || !rk.d_idxs ||
        !rk.d_router_idx || !rk.d_router_w || !rk.d_draft_ids || !rk.d_top2_local || !rk.d_top2_global ||
        !rk.d_top2_ll8_buf || !rk.d_ts_state || !rk.d_top4z_local || !rk.d_top4z_global || !rk.d_ts_res ||
        !rk.d_top4z_ll8_buf || !rk.d_top32_local || !rk.d_graph_args || !rk.h_graph_args_ring ||
        !rk.d_gpu_tasks || !rk.d_gpu_tok_ids || !rk.d_gpu_tok_wts || !rk.d_gpu_scratch_inter) {
      return fail_load(classify_dspark_cuda_err(first_ce),
                       "DsparkEngine(TP4): cudaMalloc runtime buffers failed on GPU " + std::to_string(rk.dev));
    }
    cudaError_t ev_ce = cudaSuccess;
    auto check_ev = [&](cudaError_t ce) {
      if (ev_ce == cudaSuccess && ce != cudaSuccess) ev_ce = ce;
    };
    for (int s = 0; s < TpRankState::kGraphArgsRing; ++s) {
      check_ev(cudaEventCreateWithFlags(&rk.graph_args_ev[s], cudaEventDisableTiming));
      rk.graph_args_in_use[s] = false;
    }
    rk.graph_args_cursor = 0;
    for (int b = 0; b < 2; ++b) {
      check_ev(cudaEventCreateWithFlags(&rk.attn_ready_ev[b], cudaEventDisableTiming));
      check_ev(cudaEventCreateWithFlags(&rk.attn_ar_done_ev[b], cudaEventDisableTiming));
      check_ev(cudaEventCreateWithFlags(&rk.ffn_ready_ev[b], cudaEventDisableTiming));
      check_ev(cudaEventCreateWithFlags(&rk.ffn_ar_done_ev[b], cudaEventDisableTiming));
    }
    check_ev(cudaStreamCreateWithFlags(&rk.aux_stream, cudaStreamNonBlocking));
    check_ev(cudaEventCreateWithFlags(&rk.h4_ready_ev, cudaEventDisableTiming));
    check_ev(cudaEventCreateWithFlags(&rk.mhc_ready_ev, cudaEventDisableTiming));
    check_ev(cudaEventCreateWithFlags(&rk.x_ready_ev, cudaEventDisableTiming));
    check_ev(cudaEventCreateWithFlags(&rk.kv_ready_ev, cudaEventDisableTiming));
    check_ev(cudaEventCreateWithFlags(&rk.router_ready_ev, cudaEventDisableTiming));
    for (int i = 0; i < B + 4; ++i) {
      check_ev(cudaEventCreateWithFlags(&rk.markov_ready_ev[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) {
      check_ev(cudaEventCreateWithFlags(&rk.top4z_ready_ev[i], cudaEventDisableTiming));
    }
    if (ev_ce == cudaSuccess) check_ev(cudaDeviceSynchronize());
    if (ev_ce != cudaSuccess) {
      return fail_load(classify_dspark_cuda_err(ev_ce),
                       "DsparkEngine(TP4): CUDA event/stream creation or sync failed on GPU " +
                       std::to_string(rk.dev) + ": " + cudaGetErrorString(ev_ce));
    }
  }
  // Codex R2 P0-B: Allocate host-mapped generation gate for partial-launch collective cancellation.
  cudaSetDevice(tp_ranks_[0].dev);
  if (cudaHostAlloc(&h_coll_gate_, sizeof(Ds41CollLaunchGate),
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
      !h_coll_gate_) {
    h_coll_gate_ = nullptr;
    return fail_load(DsparkLoadError::Other, "DsparkEngine(TP4): cudaHostAllocMapped for collective launch gate failed");
  }
  *h_coll_gate_ = Ds41CollLaunchGate{};
  coll_gate_gen_ = 0u;
  coll_launch_aborted_ = false;
  last_fail_state_ = DsparkFailureState{};
  unrecoverable_error_ = false;
  for (int r = 0; r < 4; ++r) {
    cudaSetDevice(tp_ranks_[r].dev);
    void* dev_p = nullptr;
    if (cudaHostGetDevicePointer(&dev_p, h_coll_gate_, 0) != cudaSuccess || !dev_p) {
      return fail_load(DsparkLoadError::Other,
                       "DsparkEngine(TP4): cudaHostGetDevicePointer for collective gate failed on GPU " +
                       std::to_string(tp_ranks_[r].dev));
    }
    d_coll_gate_[r] = static_cast<uint64_t*>(dev_p);
    // Codex R10 P0-2 + R11 P2: Eagerly load all gated collective kernels onto each TP4 GPU at init time!
    const cudaError_t pl_ce = kern::preload_ds41_coll_kernels(tp_ranks_[r].dev);
    if (pl_ce != cudaSuccess) {
      std::fprintf(stderr, "[ds41] WARNING: DsparkEngine(TP4) collective kernel preload failed on GPU %d: %s\n",
                   tp_ranks_[r].dev, cudaGetErrorString(pl_ce));
      std::fflush(stderr);
      if (ds41_cuda_error_is_unrecoverable(static_cast<int>(pl_ce))) {
        return fail_load(DsparkLoadError::Other,
                         "DsparkEngine(TP4): unrecoverable CUDA error preloading collective kernels on GPU " +
                         std::to_string(tp_ranks_[r].dev) + ": " + cudaGetErrorString(pl_ce));
      }
    }
  }

  const cudaError_t host_set_ce = cudaSetDevice(devs[0]);
  if (host_set_ce != cudaSuccess) {
    return fail_load(classify_dspark_cuda_err(host_set_ce),
                     std::string("DsparkEngine(TP4): cudaSetDevice failed: ") + cudaGetErrorString(host_set_ce));
  }
  cudaError_t hce = cudaMallocHost(&h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_draft_pin_, static_cast<size_t>(B + 4) * sizeof(int32_t));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_conf_pin_, static_cast<size_t>(B) * sizeof(float));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_top2_pin_, static_cast<size_t>(B + 4) * sizeof(kern::Top2Out));
  if (hce == cudaSuccess) hce = cudaMallocHost(&h_ts_res_pin_, sizeof(kern::GpuTreeSparkResult));
  if (hce != cudaSuccess || !h_emb_pin_ || !h_draft_pin_ || !h_conf_pin_ || !h_top2_pin_ || !h_ts_res_pin_) {
    return fail_load(classify_dspark_cuda_err(hce),
                     std::string("DsparkEngine(TP4): cudaMallocHost pinned buffers failed: ") + cudaGetErrorString(hce));
  }
  if (embed_host_f16_) {
    const uint16_t* noise_emb = embed_host_f16_ + static_cast<size_t>(Config::kDsparkNoiseTokenId) * Config::kDim;
    for (int i = 1; i < B; ++i) {
      std::memcpy(h_emb_pin_ + static_cast<size_t>(i) * Config::kDim, noise_emb, Config::kDim * sizeof(uint16_t));
    }
  }
  h_logits_tmp_.resize(Config::kVocabSize);
  top2_ll8_flag_ = 0;
  top4z_ll8_flag_ = 0;
  all_vram_gpu_moe_ = all_ranks_uniform;
  loaded_ = true;
  return true;
}

bool DsparkEngine::prefill_seed_tpep4(const __half* const main_hidden_devs[4], int seqlen, int start_pos,
                                      bool sync_streams, std::string* err) {
  if (!loaded_ || tp_size_ != 4 || seqlen <= 0) return true;
  if (unrecoverable_error_ || coll_launch_aborted_) {
    if (err) *err = "DsparkEngine::prefill_seed_tpep4: engine poisoned/aborted (re-init or recovery required)";
    return false;
  }
  int take = std::min(seqlen, Config::kSlidingWindow);
  const int seed_pos = start_pos + (seqlen - take);
  if (seed_pos < 0 || seed_pos >= rope_max_pos_) return true;
  if (seed_pos + take > rope_max_pos_) take = rope_max_pos_ - seed_pos;
  if (take <= 0) return true;

  last_fail_state_ = DsparkFailureState{};
  const int src_row_off = seqlen - std::min(seqlen, Config::kSlidingWindow);
  cudaError_t rank_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  bool seed_allow_cublas = true;
  bool seed_cb_fail[4] = {false, false, false, false};
  auto run_r = [&](int r) {
    auto& rk = tp_ranks_[r];
    cudaStream_t sm = rk.stream;
    bool* const cb_fail = seed_allow_cublas ? &seed_cb_fail[r] : nullptr;
    const __half* src = main_hidden_devs[r] + static_cast<size_t>(src_row_off) * (3 * Config::kDim);
    dispatch_linear_quant(rk.main_proj_q8p, src, rk.main_proj_w, rk.main_proj_s, rk.d_tmp, take, Config::kDim, 3 * Config::kDim,
                          sm, seed_allow_cublas, cb_fail);
    if (!seed_cb_fail[r]) {
      kern::launch_rmsnorm_f16(rk.d_tmp, rk.main_norm_w, rk.d_main_x, take, Config::kDim, Config::kRmsNormEps, sm);
      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        auto& ly = rk.mtp_layers[m];
        dispatch_linear_quant(ly.wkv_q8p, rk.d_main_x, ly.wkv_w, ly.wkv_s, rk.d_sub, take, Config::kHeadDim, Config::kDim,
                              sm, seed_allow_cublas, cb_fail);
        if (seed_cb_fail[r]) break;
        dispatch_kv_rmsnorm_rope_fp8(rk.d_sub, ly.kv_norm, rk.rope_cos, rk.rope_sin, take,
                                     Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                     seed_pos, 1, false, sm);
        kern::launch_window_kv_update(rk.d_sub, ly.win_kv_cache, rk.d_idxs, take, seed_pos,
                                      Config::kSlidingWindow, Config::kHeadDim, sm);
      }
    }
    const cudaError_t lce = cudaGetLastError();
    if (lce != cudaSuccess && rank_ce[r] == cudaSuccess) rank_ce[r] = lce;
  };
  auto dispatch_seed_pass = [&]() {
    if (tp_pool_) {
      tp_pool_->run_parallel(run_r);
    } else {
      for (int r = 0; r < 4; ++r) {
        const cudaError_t dce = cudaSetDevice(tp_ranks_[r].dev);
        if (dce != cudaSuccess) {
          rank_ce[r] = dce;
        } else {
          run_r(r);
        }
      }
    }
  };
  dispatch_seed_pass();
  cudaError_t first_ce = cudaSuccess;
  for (int r = 0; r < 4; ++r) {
    if (rank_ce[r] != cudaSuccess && first_ce == cudaSuccess) first_ce = rank_ce[r];
  }
  if (first_ce == cudaSuccess) {
    const Ds41CublasRuntimeAction s_act =
        ds41_resolve_tp4_cublas_runtime_failure(seed_cb_fail, 4, strict_lossless_);
    if (s_act == Ds41CublasRuntimeAction::FailStrict) {
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(tp_ranks_[r].dev);
        if (tp_ranks_[r].stream != nullptr) (void)cudaStreamSynchronize(tp_ranks_[r].stream);
      }
      last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(cudaErrorUnknown));
      if (err) *err = "DsparkEngine::prefill_seed_tpep4: strict_lossless cuBLAS runtime failure";
      return false;
    }
    if (s_act == Ds41CublasRuntimeAction::RetryAllNative) {
      for (int r = 0; r < 4; ++r) {
        cudaError_t sce = cudaSetDevice(tp_ranks_[r].dev);
        if (sce == cudaSuccess && tp_ranks_[r].stream != nullptr) sce = cudaStreamSynchronize(tp_ranks_[r].stream);
        const cudaError_t lce = cudaGetLastError();
        if (sce == cudaSuccess) sce = lce;
        if (sce != cudaSuccess && first_ce == cudaSuccess) first_ce = sce;
        seed_cb_fail[r] = false;
      }
      if (first_ce == cudaSuccess) {
        for (int r = 0; r < 4; ++r) rank_ce[r] = cudaSuccess;
        seed_allow_cublas = false;
        dispatch_seed_pass();
        for (int r = 0; r < 4; ++r) {
          if (rank_ce[r] != cudaSuccess && first_ce == cudaSuccess) first_ce = rank_ce[r];
        }
      }
    }
  }
  if (first_ce == cudaSuccess && sync_streams) {
    for (int r = 0; r < 4; ++r) {
      cudaError_t sce = cudaSetDevice(tp_ranks_[r].dev);
      if (sce == cudaSuccess && tp_ranks_[r].stream != nullptr) sce = cudaStreamSynchronize(tp_ranks_[r].stream);
      const cudaError_t lce = cudaGetLastError();
      if (sce == cudaSuccess) sce = lce;
      if (sce != cudaSuccess && first_ce == cudaSuccess) first_ce = sce;
    }
  }
  if (first_ce != cudaSuccess) {
    last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(first_ce));
    if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
    if (err) *err = std::string("DsparkEngine::prefill_seed_tpep4 failed: ") + cudaGetErrorString(first_ce);
    return false;
  }
  return true;
}

bool DsparkEngine::prefill_seed(const __half* main_hidden_dev, int seqlen, int start_pos, cudaStream_t stream,
                                bool sync_stream, std::string* err) {
  if (!loaded_ || seqlen <= 0) return true;
  if (unrecoverable_error_) {
    if (err) *err = "DsparkEngine::prefill_seed: unrecoverable CUDA error (re-init required)";
    return false;
  }
  int take = std::min(seqlen, Config::kSlidingWindow);
  const int seed_pos = start_pos + (seqlen - take);
  if (seed_pos < 0 || seed_pos >= rope_max_pos_) return true;
  if (seed_pos + take > rope_max_pos_) take = rope_max_pos_ - seed_pos;
  if (take <= 0) return true;

  last_fail_state_ = DsparkFailureState{};
  last_single_stream_ = stream;
  cudaError_t ce = cudaSetDevice(dev_);
  if (ce == cudaSuccess) {
    const __half* src = main_hidden_dev + static_cast<size_t>(seqlen - std::min(seqlen, Config::kSlidingWindow)) * (3 * Config::kDim);
    dispatch_linear_quant(main_proj_q8p_, src, main_proj_w_, main_proj_s_, d_tmp_, take, Config::kDim, 3 * Config::kDim, stream);
    kern::launch_rmsnorm_f16(d_tmp_, main_norm_w_, d_main_x_, take, Config::kDim, Config::kRmsNormEps, stream);

    for (int m = 0; m < Config::kNumMtpLayers; ++m) {
      auto& ly = mtp_layers_[m];
      dispatch_linear_quant(ly.wkv_q8p, d_main_x_, ly.wkv_w, ly.wkv_s, d_sub_, take, Config::kHeadDim, Config::kDim, stream);
      dispatch_kv_rmsnorm_rope_fp8(d_sub_, ly.kv_norm, rope_cos_, rope_sin_, take,
                                   Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                   seed_pos, 1, false, stream);
      kern::launch_window_kv_update(d_sub_, ly.win_kv_cache, d_idxs_, take, seed_pos,
                                    Config::kSlidingWindow, Config::kHeadDim, stream);
    }
    ce = cudaGetLastError();
    if (ce == cudaSuccess && sync_stream) {
      ce = (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
      if (ce == cudaSuccess) ce = cudaGetLastError();
    }
  }
  if (ce != cudaSuccess) {
    last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(ce));
    if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
    if (err) *err = std::string("DsparkEngine::prefill_seed failed: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

int DsparkEngine::draft_block(int32_t last_token_id, const __half* main_hidden_dev, int n_seed, int seed_start_pos,
                              const SamplingParams& samp, int block_size,
                              int32_t* out_draft_ids, float* out_conf,
                              cudaStream_t stream, std::string* err) {
  if (unrecoverable_error_) {
    if (err) *err = "DsparkEngine::draft_block: unrecoverable CUDA error (re-init required)";
    return -1;
  }
  // Codex R6 P1-1: If draft_block returns 0 early (e.g., at max_ctx boundary after async prefill_seed),
  // explicitly synchronize & check stream so async seed errors NEVER go undetected!
  auto sync_prior_and_return_zero = [&]() -> int {
    if (!loaded_) return 0;
    last_single_stream_ = stream;
    cudaError_t ce = cudaSetDevice(dev_);
    if (ce == cudaSuccess) {
      ce = (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    }
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(ce));
      if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
      if (err) *err = std::string("DsparkEngine::draft_block prior seed/stream sync failed: ") + cudaGetErrorString(ce);
      return -1;
    }
    return 0;
  };
  int B = std::clamp(block_size > 0 ? block_size : Config::kDsparkBlockSize, 1, Config::kMaxDsparkBlock);
  if (!loaded_ || !embed_host_f16_ || (!lm_head_dev_ && !lm_head_fp8_w_) || n_seed <= 0 ||
      last_token_id < 0 || last_token_id >= Config::kVocabSize) {
    return sync_prior_and_return_zero();
  }
  const int last_pos = seed_start_pos + n_seed - 1;
  const int seed_take = std::min(n_seed, Config::kSlidingWindow);
  const int actual_seed_pos = seed_start_pos + (n_seed - seed_take);
  const int pos_limit = std::min(rope_max_pos_, max_ctx_);
  if (actual_seed_pos < 0 || last_pos >= rope_max_pos_ || !ds41_dspark_can_draft_at_pos(last_pos, pos_limit, false)) {
    return sync_prior_and_return_zero();
  }
  B = std::min(B, pos_limit - (last_pos + 1));
  if (B <= 0) return sync_prior_and_return_zero();

  last_fail_state_ = DsparkFailureState{};
  last_single_stream_ = stream;
  cudaSetDevice(dev_);
  bool kv_launched = false;
  auto fail_cuda = [&](const char* where, cudaError_t ce,
                       DsparkFailKind kind_override = DsparkFailKind::None) -> int {
    const DsparkFailKind eff_kind = (kind_override != DsparkFailKind::None)
                                        ? kind_override
                                        : (kv_launched ? DsparkFailKind::AsyncExec : DsparkFailKind::PreLaunch);
    last_fail_state_ = ds41_classify_dspark_failure(eff_kind, kv_launched, static_cast<int>(ce));
    if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
    if (err) *err = std::string("DsparkEngine::draft_block ") + where + ": " + cudaGetErrorString(ce);
    return -1;
  };

  const __half* seed_src = main_hidden_dev + static_cast<size_t>(n_seed - seed_take) * (3 * Config::kDim);
  dispatch_linear_quant(main_proj_q8p_, seed_src, main_proj_w_, main_proj_s_, d_tmp_, seed_take, Config::kDim, 3 * Config::kDim, stream);
  kern::launch_rmsnorm_f16(d_tmp_, main_norm_w_, d_main_x_, seed_take, Config::kDim, Config::kRmsNormEps, stream);

  std::memcpy(h_emb_pin_, embed_host_f16_ + static_cast<size_t>(last_token_id) * Config::kDim,
              Config::kDim * sizeof(uint16_t));
  cudaError_t ce = cudaMemcpyAsync(d_x_norm_, h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream);
  if (ce != cudaSuccess) return fail_cuda("H2D embedding copy failed", ce);
  kern::launch_mhc_expand_init(d_x_norm_, d_h4_, d_pre_mix_, B, Config::kDim, stream);

  const int valid_win = std::min(Config::kSlidingWindow, last_pos + 1);
  const int total_k = valid_win + B;
  kern::launch_dspark_build_idxs(d_idxs_, last_pos, Config::kSlidingWindow, B, stream);

  std::vector<int32_t> h_ridx;
  std::vector<float> h_rw;
  if (!all_vram_gpu_moe_) {
    h_ridx.resize(static_cast<size_t>(B) * Config::kDsparkExpertsPerTok);
    h_rw.resize(static_cast<size_t>(B) * Config::kDsparkExpertsPerTok);
  }

  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    auto& ly = mtp_layers_[m];
    kern::launch_mhc_mix_sinkhorn(d_h4_, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                  d_next_pre_, d_post_, d_comb_, d_y_accum_, B, Config::kDim, stream);
    kern::launch_mhc_pre_rmsnorm_f16(d_h4_, d_pre_mix_, ly.attn_norm, d_x_norm_, B, Config::kDim, Config::kRmsNormEps, stream);

    dispatch_linear_quant(ly.wkv_q8p, d_main_x_, ly.wkv_w, ly.wkv_s, d_sub_, seed_take, Config::kHeadDim, Config::kDim, stream);
    dispatch_kv_rmsnorm_rope_fp8(d_sub_, ly.kv_norm, rope_cos_, rope_sin_, seed_take,
                                 Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                 actual_seed_pos, 1, false, stream);
    kv_launched = true;
    kern::launch_window_kv_update(d_sub_, ly.win_kv_cache, d_idxs_, seed_take, actual_seed_pos,
                                  Config::kSlidingWindow, Config::kHeadDim, stream);

    __half* d_qr = d_sub_;
    __half* d_draft_kv = d_sub_ + static_cast<size_t>(B) * Config::kQLoraRank;
    dispatch_linear_quant(ly.wq_a_q8p, d_x_norm_, ly.wq_a_w, ly.wq_a_s, d_qr, B, Config::kQLoraRank, Config::kDim, stream);
    kern::launch_rmsnorm_f16(d_qr, ly.q_norm, d_qr, B, Config::kQLoraRank, Config::kRmsNormEps, stream);
    dispatch_linear_quant(ly.wq_b_q8p, d_qr, ly.wq_b_w, ly.wq_b_s, d_tmp_, B, Config::kNumHeads * Config::kHeadDim, Config::kQLoraRank, stream);
    kern::launch_apply_rope_f16(d_tmp_, rope_cos_, rope_sin_, B, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                last_pos + 1, 1, false, stream);

    dispatch_linear_quant(ly.wkv_q8p, d_x_norm_, ly.wkv_w, ly.wkv_s, d_draft_kv, B, Config::kHeadDim, Config::kDim, stream);
    dispatch_kv_rmsnorm_rope_fp8(d_draft_kv, ly.kv_norm, rope_cos_, rope_sin_, B,
                                 Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                 last_pos + 1, 1, false, stream);

    kern::launch_csa2_sparse_attn_sm70(d_tmp_, ly.win_kv_cache, Config::kSlidingWindow, d_draft_kv, B,
                                       ly.attn_sink, d_idxs_, d_ao_, B, Config::kNumHeads, Config::kHeadDim,
                                       total_k, 1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), stream);
    kern::launch_rope_act_quant_fp8_f16(d_ao_, rope_cos_, rope_sin_, B, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                        last_pos + 1, 1, true, stream);
    kern::launch_blockdiag_woa_f16_sm70(d_ao_, ly.wo_a_w, d_tmp_, B, Config::kOGroups, Config::kOLoraRank,
                                        (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, stream);
    dispatch_linear_quant(ly.wo_b_q8p, d_tmp_, ly.wo_b_w, ly.wo_b_s, d_sub_, B, Config::kDim,
                          Config::kOGroups * Config::kOLoraRank, stream);
    kern::launch_mhc_post(d_sub_, d_h4_, d_post_, d_comb_, d_h4_alt_, B, Config::kDim, stream);
    std::swap(d_h4_, d_h4_alt_);
    std::swap(d_pre_mix_, d_next_pre_);

    kern::launch_mhc_mix_sinkhorn(d_h4_, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                  d_next_pre_, d_post_, d_comb_, d_y_accum_, B, Config::kDim, stream);
    kern::launch_mhc_pre_rmsnorm_f16(d_h4_, d_pre_mix_, ly.ffn_norm, d_x_norm_, B, Config::kDim, Config::kRmsNormEps, stream);

    kern::launch_moe_router_sm70(d_x_norm_, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                 d_router_idx_, d_router_w_, d_y_accum_, B, Config::kDim,
                                 Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                 Config::kRoutedScalingFactor, stream);
    dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, d_x_norm_, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                        d_sm_, d_sg_, d_su_, B, Config::kMoeInterDim, Config::kDim,
                                        Config::kSwigluLimit, stream);
    dispatch_linear_quant_to_f32(ly.sh_w2_q8p, d_sm_, ly.sh_w2_w, ly.sh_w2_s, d_y_accum_, B, Config::kDim, Config::kMoeInterDim, stream);
    if (all_vram_gpu_moe_) {
      if (!kern::launch_dspark_moe_gpu_sm70(
              d_x_norm_, d_router_idx_, d_router_w_, d_expert_ptrs_[m], Config::kDsparkRoutedExperts,
              B, Config::kDsparkExpertsPerTok, uniform_vram_dtype_, d_y_accum_, d_gpu_scratch_inter_,
              static_cast<kern::HotExpertTask*>(d_gpu_tasks_), d_gpu_tok_ids_, d_gpu_tok_wts_,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, stream, strict_lossless_)) {
        const cudaError_t lce = cudaGetLastError();
        return fail_cuda("dspark_moe_gpu_sm70 scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
      }
    } else {
      ce = cudaMemcpyAsync(h_ridx.data(), d_router_idx_, h_ridx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_rw.data(), d_router_w_, h_rw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return fail_cuda("router D2H sync failed", ce);
      expert_pool_.dispatch_layer_moe(Config::kNumLayers + m, d_x_norm_, h_ridx.data(), h_rw.data(),
                                      B, Config::kDsparkExpertsPerTok, d_y_accum_, stream);
      if (expert_pool_.has_error()) {
        last_fail_state_ = ds41_classify_dspark_failure(
            DsparkFailKind::AsyncExec, kv_launched, static_cast<int>(expert_pool_.last_error()));
        if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
        if (err) *err = expert_pool_.last_error_msg();
        return -1;
      }
    }
    kern::launch_mhc_post_f32(d_y_accum_, d_h4_, d_post_, d_comb_, d_h4_alt_, B, Config::kDim, stream);
    std::swap(d_h4_, d_h4_alt_);
    std::swap(d_pre_mix_, d_next_pre_);
  }

  kern::launch_mhc_pre(d_h4_, d_pre_mix_, d_x_norm_, B, Config::kDim, stream);
  kern::launch_rmsnorm_f16(d_x_norm_, out_norm_w_, d_sub_, B, Config::kDim, Config::kRmsNormEps, stream);
  if (lm_head_fp8_w_ && lm_head_fp8_s_) {
    kern::launch_linear_fp8_to_f32_sm70(d_sub_, lm_head_fp8_w_, lm_head_fp8_s_, d_logits_, B, Config::kVocabSize, Config::kDim, stream);
  } else {
    kern::launch_linear_f16_to_f32_sm70(d_sub_, lm_head_dev_, d_logits_, B, Config::kVocabSize, Config::kDim, stream);
  }

  if (samp.temperature <= 0.0f) {
    h_draft_pin_[0] = last_token_id;
    ce = cudaMemcpyAsync(d_draft_ids_, h_draft_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return fail_cuda("H2D draft seed id failed", ce);
    for (int i = 0; i < B; ++i) {
      float* log_i = d_logits_ + static_cast<size_t>(i) * Config::kVocabSize;
      kern::launch_dspark_confidence_dot_indirect(d_x_norm_ + static_cast<size_t>(i) * Config::kDim,
                                                  d_draft_ids_ + i, markov_embed_dev_, conf_proj_w_,
                                                  d_conf_out_ + i, Config::kDim, Config::kDsparkMarkovRank, stream);
      if (markov_head_q8p_w_ && markov_head_q8p_s_) {
        if (!kern::launch_dspark_markov_argmax_q8p_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                        markov_head_q8p_w_, markov_head_q8p_s_,
                                                        log_i, d_draft_ids_ + i + 1,
                                                        Config::kVocabSize, Config::kDsparkMarkovRank, stream)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("markov_argmax_q8p scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
        }
      } else if (markov_head_fp8_w_ && markov_head_fp8_s_) {
        if (!kern::launch_dspark_markov_argmax_fp8_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                        markov_head_fp8_w_, markov_head_fp8_s_,
                                                        log_i, d_draft_ids_ + i + 1,
                                                        Config::kVocabSize, Config::kDsparkMarkovRank, stream)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("markov_argmax_fp8 scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
        }
      } else {
        kern::launch_dspark_markov_add_f16_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                markov_head_dev_, log_i,
                                                Config::kVocabSize, Config::kDsparkMarkovRank, stream);
        kern::launch_argmax_f32(log_i, d_draft_ids_ + i + 1, Config::kVocabSize, stream);
      }
    }
    ce = cudaMemcpyAsync(h_draft_pin_ + 1, d_draft_ids_ + 1, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_conf_pin_, d_conf_out_, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) return fail_cuda("D2H draft ids/conf sync failed", ce);
    for (int i = 0; i < B; ++i) {
      out_draft_ids[i] = h_draft_pin_[i + 1];
      if (out_conf) out_conf[i] = h_conf_pin_[i];
    }
  } else {
    // Wave A.2: Zero-Sync GPU Top-32 Nucleus Sampler (eliminates B x 517 KB pageable D2H + sync stall at T > 0.0f!)
    h_draft_pin_[0] = last_token_id;
    ce = cudaMemcpyAsync(d_draft_ids_, h_draft_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return fail_cuda("H2D draft seed id failed", ce);
    for (int i = 0; i < B; ++i) {
      const float* log_i = d_logits_ + static_cast<size_t>(i) * Config::kVocabSize;
      kern::launch_dspark_confidence_dot_indirect(d_x_norm_ + static_cast<size_t>(i) * Config::kDim,
                                                  d_draft_ids_ + i, markov_embed_dev_, conf_proj_w_,
                                                  d_conf_out_ + i, Config::kDim, Config::kDsparkMarkovRank, stream);
      if (markov_head_q8p_w_ && markov_head_q8p_s_) {
        if (!kern::launch_dspark_markov_top32_q8p_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                       markov_head_q8p_w_, markov_head_q8p_s_,
                                                       log_i, d_top32_ + i,
                                                       Config::kVocabSize, Config::kDsparkMarkovRank, stream)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("markov_top32_q8p scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
        }
      } else if (markov_head_fp8_w_ && markov_head_fp8_s_) {
        if (!kern::launch_dspark_markov_top32_fp8_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                       markov_head_fp8_w_, markov_head_fp8_s_,
                                                       log_i, d_top32_ + i,
                                                       Config::kVocabSize, Config::kDsparkMarkovRank, stream)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("markov_top32_fp8 scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
        }
      } else {
        if (!kern::launch_dspark_markov_top32_f16_sm70(d_draft_ids_ + i, markov_embed_dev_,
                                                       markov_head_dev_,
                                                       log_i, d_top32_ + i,
                                                       Config::kVocabSize, Config::kDsparkMarkovRank, stream)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("markov_top32_f16 scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
        }
      }
      const uint64_t seed_i = samp.seed ^ (static_cast<uint64_t>(last_pos + 1 + i) * 0x9e3779b185ebca87ULL);
      kern::launch_sample_top32_gpu(d_top32_ + i, d_draft_ids_ + i + 1, samp.temperature, samp.top_p, seed_i, stream);
    }
    ce = cudaMemcpyAsync(h_draft_pin_ + 1, d_draft_ids_ + 1, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_conf_pin_, d_conf_out_, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) return fail_cuda("D2H sampled draft ids/conf sync failed", ce);
    for (int i = 0; i < B; ++i) {
      out_draft_ids[i] = h_draft_pin_[i + 1];
      if (out_conf) out_conf[i] = h_conf_pin_[i];
    }
  }
  return B;
}

int DsparkEngine::draft_tree(int32_t last_token_id, const __half* main_hidden_dev, int n_seed, int seed_start_pos,
                             const SamplingParams& samp, int block_size,
                             SpecTree* out_tree, float* out_conf, cudaStream_t stream, std::string* err) {
  static const bool tree_enabled = []() {
    if (const char* env = std::getenv("VXDS_TREE_SPEC"); env && *env) return std::atoi(env) != 0;
    return true;
  }();
  static const int tree_max_m_env = []() {
    if (const char* env = std::getenv("VXDS_TREE_MAX_M"); env && *env) {
      return std::clamp(std::atoi(env), 4, Config::kMaxSpecWindow);
    }
    return 0;
  }();
  static const float tree_min_log_prob = []() {
    if (const char* env = std::getenv("VXDS_TREE_MIN_PROB"); env && *env) {
      const float p = std::strtof(env, nullptr);
      return (p <= 0.0f) ? -1e30f : std::log(std::clamp(p, 1e-4f, 0.95f));
    }
    return std::log(0.15f);
  }();
  const int tree_max_m = (tree_max_m_env > 0) ? tree_max_m_env : default_tree_max_m_;

  if (unrecoverable_error_) {
    out_tree->init_linear(&last_token_id, 1);
    if (err) *err = "DsparkEngine::draft_tree: unrecoverable CUDA error (re-init required)";
    return -1;
  }
  // Codex R6 P1-1: Sync & verify any prior async prefill_seed before returning 0 early!
  auto sync_prior_and_return_zero = [&]() -> int {
    out_tree->init_linear(&last_token_id, 1);
    if (!loaded_) return 0;
    last_single_stream_ = stream;
    cudaError_t ce = cudaSetDevice(dev_);
    if (ce == cudaSuccess) {
      ce = (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    }
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(ce));
      if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
      if (err) *err = std::string("DsparkEngine::draft_tree prior seed/stream sync failed: ") + cudaGetErrorString(ce);
      return -1;
    }
    return 0;
  };
  int B = std::clamp(block_size > 0 ? block_size : Config::kDsparkBlockSize, 1, Config::kMaxDsparkBlock);
  if (!loaded_ || !embed_host_f16_ || (!lm_head_dev_ && !lm_head_fp8_w_) || n_seed <= 0 ||
      last_token_id < 0 || last_token_id >= Config::kVocabSize) {
    return sync_prior_and_return_zero();
  }
  const int last_pos = seed_start_pos + n_seed - 1;
  const int seed_take = std::min(n_seed, Config::kSlidingWindow);
  const int actual_seed_pos = seed_start_pos + (n_seed - seed_take);
  const int pos_limit = std::min(rope_max_pos_, max_ctx_);
  if (actual_seed_pos < 0 || last_pos >= rope_max_pos_ || !ds41_dspark_can_draft_at_pos(last_pos, pos_limit, true)) {
    return sync_prior_and_return_zero();
  }
  B = std::min(B, pos_limit - (last_pos + 2));
  if (B <= 0) {
    return sync_prior_and_return_zero();
  }

  const bool has_markov = (markov_head_q8p_w_ && markov_head_q8p_s_) ||
                          (markov_head_fp8_w_ && markov_head_fp8_s_) ||
                          (markov_head_dev_ != nullptr);
  if (!tree_enabled || !has_markov || B < 2 || !d_ts_state_ || !d_top4z_ || !d_ts_res_ || !h_ts_res_pin_) {
    int32_t tmp_ids[Config::kMaxSpecWindow];
    tmp_ids[0] = last_token_id;
    const int nb = draft_block(last_token_id, main_hidden_dev, n_seed, seed_start_pos, samp, B,
                               tmp_ids + 1, out_conf, stream, err);
    if (nb < 0) {
      out_tree->init_linear(&last_token_id, 1);
      return -1;
    }
    out_tree->init_linear(tmp_ids, nb + 1);
    return nb;
  }

  last_fail_state_ = DsparkFailureState{};
  last_single_stream_ = stream;
  cudaSetDevice(dev_);
  bool kv_launched = false;
  auto fail_cuda = [&](const char* where, cudaError_t ce,
                       DsparkFailKind kind_override = DsparkFailKind::None) -> int {
    const DsparkFailKind eff_kind = (kind_override != DsparkFailKind::None)
                                        ? kind_override
                                        : (kv_launched ? DsparkFailKind::AsyncExec : DsparkFailKind::PreLaunch);
    last_fail_state_ = ds41_classify_dspark_failure(eff_kind, kv_launched, static_cast<int>(ce));
    if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
    out_tree->init_linear(&last_token_id, 1);
    if (err) *err = std::string("DsparkEngine::draft_tree ") + where + ": " + cudaGetErrorString(ce);
    return -1;
  };

  const __half* seed_src = main_hidden_dev + static_cast<size_t>(n_seed - seed_take) * (3 * Config::kDim);
  dispatch_linear_quant(main_proj_q8p_, seed_src, main_proj_w_, main_proj_s_, d_tmp_, seed_take, Config::kDim, 3 * Config::kDim, stream);
  kern::launch_rmsnorm_f16(d_tmp_, main_norm_w_, d_main_x_, seed_take, Config::kDim, Config::kRmsNormEps, stream);

  std::memcpy(h_emb_pin_, embed_host_f16_ + static_cast<size_t>(last_token_id) * Config::kDim,
              Config::kDim * sizeof(uint16_t));
  cudaError_t ce = cudaMemcpyAsync(d_x_norm_, h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream);
  if (ce != cudaSuccess) return fail_cuda("H2D embedding copy failed", ce);
  kern::launch_mhc_expand_init(d_x_norm_, d_h4_, d_pre_mix_, B, Config::kDim, stream);

  const int valid_win = std::min(Config::kSlidingWindow, last_pos + 1);
  const int total_k = valid_win + B;
  kern::launch_dspark_build_idxs(d_idxs_, last_pos, Config::kSlidingWindow, B, stream);

  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    auto& ly = mtp_layers_[m];
    kern::launch_mhc_mix_sinkhorn(d_h4_, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                  d_next_pre_, d_post_, d_comb_, d_y_accum_, B, Config::kDim, stream);
    kern::launch_mhc_pre_rmsnorm_f16(d_h4_, d_pre_mix_, ly.attn_norm, d_x_norm_, B, Config::kDim, Config::kRmsNormEps, stream);

    dispatch_linear_quant(ly.wkv_q8p, d_main_x_, ly.wkv_w, ly.wkv_s, d_sub_, seed_take, Config::kHeadDim, Config::kDim, stream);
    dispatch_kv_rmsnorm_rope_fp8(d_sub_, ly.kv_norm, rope_cos_, rope_sin_, seed_take,
                                 Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                 actual_seed_pos, 1, false, stream);
    kv_launched = true;
    kern::launch_window_kv_update(d_sub_, ly.win_kv_cache, d_idxs_, seed_take, actual_seed_pos,
                                  Config::kSlidingWindow, Config::kHeadDim, stream);

    __half* d_qr = d_sub_;
    __half* d_draft_kv = d_sub_ + static_cast<size_t>(B) * Config::kQLoraRank;
    dispatch_linear_quant(ly.wq_a_q8p, d_x_norm_, ly.wq_a_w, ly.wq_a_s, d_qr, B, Config::kQLoraRank, Config::kDim, stream);
    kern::launch_rmsnorm_f16(d_qr, ly.q_norm, d_qr, B, Config::kQLoraRank, Config::kRmsNormEps, stream);
    dispatch_linear_quant(ly.wq_b_q8p, d_qr, ly.wq_b_w, ly.wq_b_s, d_tmp_, B, Config::kNumHeads * Config::kHeadDim, Config::kQLoraRank, stream);
    kern::launch_apply_rope_f16(d_tmp_, rope_cos_, rope_sin_, B, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                last_pos + 1, 1, false, stream);

    dispatch_linear_quant(ly.wkv_q8p, d_x_norm_, ly.wkv_w, ly.wkv_s, d_draft_kv, B, Config::kHeadDim, Config::kDim, stream);
    dispatch_kv_rmsnorm_rope_fp8(d_draft_kv, ly.kv_norm, rope_cos_, rope_sin_, B,
                                 Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                 last_pos + 1, 1, false, stream);

    kern::launch_csa2_sparse_attn_sm70(d_tmp_, ly.win_kv_cache, Config::kSlidingWindow, d_draft_kv, B,
                                       ly.attn_sink, d_idxs_, d_ao_, B, Config::kNumHeads, Config::kHeadDim,
                                       total_k, 1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), stream);
    kern::launch_rope_act_quant_fp8_f16(d_ao_, rope_cos_, rope_sin_, B, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                        last_pos + 1, 1, true, stream);
    kern::launch_blockdiag_woa_f16_sm70(d_ao_, ly.wo_a_w, d_tmp_, B, Config::kOGroups, Config::kOLoraRank,
                                        (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, stream);
    dispatch_linear_quant(ly.wo_b_q8p, d_tmp_, ly.wo_b_w, ly.wo_b_s, d_sub_, B, Config::kDim,
                          Config::kOGroups * Config::kOLoraRank, stream);
    kern::launch_mhc_post(d_sub_, d_h4_, d_post_, d_comb_, d_h4_alt_, B, Config::kDim, stream);
    std::swap(d_h4_, d_h4_alt_);
    std::swap(d_pre_mix_, d_next_pre_);

    kern::launch_mhc_mix_sinkhorn(d_h4_, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                  d_next_pre_, d_post_, d_comb_, d_y_accum_, B, Config::kDim, stream);
    kern::launch_mhc_pre_rmsnorm_f16(d_h4_, d_pre_mix_, ly.ffn_norm, d_x_norm_, B, Config::kDim, Config::kRmsNormEps, stream);
    kern::launch_moe_router_sm70(d_x_norm_, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                 d_router_idx_, d_router_w_, d_y_accum_, B, Config::kDim,
                                 Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                 Config::kRoutedScalingFactor, stream);
    dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, d_x_norm_, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                        d_sm_, d_sg_, d_su_, B, Config::kMoeInterDim, Config::kDim,
                                        Config::kSwigluLimit, stream);
    dispatch_linear_quant_to_f32(ly.sh_w2_q8p, d_sm_, ly.sh_w2_w, ly.sh_w2_s, d_y_accum_, B, Config::kDim, Config::kMoeInterDim, stream);
    if (all_vram_gpu_moe_) {
      if (!kern::launch_dspark_moe_gpu_sm70(
              d_x_norm_, d_router_idx_, d_router_w_, d_expert_ptrs_[m], Config::kDsparkRoutedExperts,
              B, Config::kDsparkExpertsPerTok, uniform_vram_dtype_, d_y_accum_, d_gpu_scratch_inter_,
              static_cast<kern::HotExpertTask*>(d_gpu_tasks_), d_gpu_tok_ids_, d_gpu_tok_wts_,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, stream, strict_lossless_)) {
        const cudaError_t lce = cudaGetLastError();
        return fail_cuda("dspark_moe_gpu_sm70 scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
      }
    } else {
      std::vector<int32_t> h_ridx(static_cast<size_t>(B) * Config::kDsparkExpertsPerTok);
      std::vector<float> h_rw(static_cast<size_t>(B) * Config::kDsparkExpertsPerTok);
      ce = cudaMemcpyAsync(h_ridx.data(), d_router_idx_, h_ridx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_rw.data(), d_router_w_, h_rw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return fail_cuda("router D2H sync failed", ce);
      expert_pool_.dispatch_layer_moe(Config::kNumLayers + m, d_x_norm_, h_ridx.data(), h_rw.data(),
                                      B, Config::kDsparkExpertsPerTok, d_y_accum_, stream);
      if (expert_pool_.has_error()) {
        last_fail_state_ = ds41_classify_dspark_failure(
            DsparkFailKind::AsyncExec, kv_launched, static_cast<int>(expert_pool_.last_error()));
        if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
        out_tree->init_linear(&last_token_id, 1);
        if (err) *err = expert_pool_.last_error_msg();
        return -1;
      }
    }
    kern::launch_mhc_post_f32(d_y_accum_, d_h4_, d_post_, d_comb_, d_h4_alt_, B, Config::kDim, stream);
    std::swap(d_h4_, d_h4_alt_);
    std::swap(d_pre_mix_, d_next_pre_);
  }

  kern::launch_mhc_pre(d_h4_, d_pre_mix_, d_x_norm_, B, Config::kDim, stream);
  kern::launch_rmsnorm_f16(d_x_norm_, out_norm_w_, d_sub_, B, Config::kDim, Config::kRmsNormEps, stream);
  if (lm_head_fp8_w_ && lm_head_fp8_s_) {
    kern::launch_linear_fp8_to_f32_sm70(d_sub_, lm_head_fp8_w_, lm_head_fp8_s_, d_logits_, B, Config::kVocabSize, Config::kDim, stream);
  } else {
    kern::launch_linear_f16_to_f32_sm70(d_sub_, lm_head_dev_, d_logits_, B, Config::kVocabSize, Config::kDim, stream);
  }

  // Wave A.2: Training-Free TreeSpark (arXiv:2609.22098) Best-First GPU Tree Expansion
  // ZERO extra MTP passes, ZERO 2nd GPU roundtrip sync (1 single 148-byte pinned D2H for both T==0 and T>0!)
  const float inv_temp = (samp.temperature > 0.0f) ? (1.0f / std::max(samp.temperature, 0.05f)) : 1.0f;
  const int M_budget = std::clamp(tree_max_m, 4, Config::kMaxSpecWindow);
  const int n_expand = std::clamp(M_budget - 1, 1, Config::kMaxSpecWindow - 1);
  kern::launch_treespark_init(d_ts_state_, last_token_id, stream);
  for (int s = 0; s < n_expand; ++s) {
    bool mk_ok = false;
    if (markov_head_q8p_w_ && markov_head_q8p_s_) {
      mk_ok = kern::launch_dspark_markov_top4z_q8p_sm70(d_ts_state_, markov_embed_dev_,
                                                        markov_head_q8p_w_, markov_head_q8p_s_,
                                                        d_logits_, d_top4z_, Config::kVocabSize,
                                                        Config::kDsparkMarkovRank, inv_temp, stream);
    } else if (markov_head_fp8_w_ && markov_head_fp8_s_) {
      mk_ok = kern::launch_dspark_markov_top4z_fp8_sm70(d_ts_state_, markov_embed_dev_,
                                                        markov_head_fp8_w_, markov_head_fp8_s_,
                                                        d_logits_, d_top4z_, Config::kVocabSize,
                                                        Config::kDsparkMarkovRank, inv_temp, stream);
    } else {
      mk_ok = kern::launch_dspark_markov_top4z_f16_sm70(d_ts_state_, markov_embed_dev_,
                                                        markov_head_dev_,
                                                        d_logits_, d_top4z_, Config::kVocabSize,
                                                        Config::kDsparkMarkovRank, inv_temp, stream);
    }
    if (!mk_ok) {
      const cudaError_t lce = cudaGetLastError();
      return fail_cuda("markov_top4z scratch alloc failed", lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
    }
    kern::launch_treespark_step(d_ts_state_, d_top4z_, d_x_norm_, markov_embed_dev_, conf_proj_w_,
                                B, M_budget, Config::kDim, Config::kDsparkMarkovRank, inv_temp,
                                Config::kEosTokenId, tree_min_log_prob, stream);
  }
  kern::launch_treespark_finalize(d_ts_state_, d_ts_res_, M_budget, tree_min_log_prob, stream);
  ce = cudaMemcpyAsync(h_ts_res_pin_, d_ts_res_, sizeof(kern::GpuTreeSparkResult), cudaMemcpyDeviceToHost, stream);
  if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) return fail_cuda("TreeSpark D2H sync failed", ce);

  const int res_m = std::clamp(h_ts_res_pin_->M, 1, Config::kMaxSpecWindow);
  out_tree->M = res_m;
  for (int i = 0; i < res_m; ++i) {
    out_tree->tok[i] = h_ts_res_pin_->tok[i];
    out_tree->parent[i] = h_ts_res_pin_->parent[i];
  }
  out_tree->finalize_masks();
  if (out_conf) {
    for (int i = 0; i < B; ++i) out_conf[i] = h_ts_res_pin_->conf[i];
  }
  return res_m - 1;
}

int DsparkEngine::draft_tree_tpep4(int32_t last_token_id, const __half* const main_hidden_devs[4],
                                   int n_seed, int seed_start_pos, const SamplingParams& samp, int block_size,
                                   SpecTree* out_tree, float* out_conf,
                                   uint2* const peer_ll8[4], uint32_t* ll8_flag_ptr, int ll8_num_slots,
                                   std::string* err) {
  static const bool tree_enabled = []() {
    if (const char* env = std::getenv("VXDS_TREE_SPEC"); env && *env) return std::atoi(env) != 0;
    return true;
  }();
  static const int tree_max_m_env = []() {
    if (const char* env = std::getenv("VXDS_TREE_MAX_M"); env && *env) {
      return std::clamp(std::atoi(env), 4, Config::kMaxSpecWindow);
    }
    return 0;
  }();
  static const float tree_min_log_prob = []() {
    if (const char* env = std::getenv("VXDS_TREE_MIN_PROB"); env && *env) {
      const float p = std::strtof(env, nullptr);
      return (p <= 0.0f) ? -1e30f : std::log(std::clamp(p, 1e-4f, 0.95f));
    }
    return std::log(0.15f);
  }();
  const int tree_max_m = (tree_max_m_env > 0) ? tree_max_m_env : default_tree_max_m_;

  if (unrecoverable_error_) {
    out_tree->init_linear(&last_token_id, 1);
    if (err) *err = "DsparkEngine::draft_tree_tpep4: unrecoverable CUDA error (re-init required)";
    return -1;
  }
  if (coll_launch_aborted_) {
    out_tree->init_linear(&last_token_id, 1);
    if (err) *err = "DsparkEngine::draft_tree_tpep4: collective launch aborted (recovery required)";
    return -1;
  }
  // Codex R6 P1-1: Sync & verify ALL 4 TP4 ranks before returning 0 early (e.g., at max_ctx boundary)!
  auto sync_prior_and_return_zero = [&]() -> int {
    out_tree->init_linear(&last_token_id, 1);
    if (!loaded_ || tp_size_ != 4) return 0;
    cudaError_t first_ce = cudaSuccess;
    for (int r = 0; r < 4; ++r) {
      cudaError_t rce = cudaSetDevice(tp_ranks_[r].dev);
      if (rce == cudaSuccess && tp_ranks_[r].stream != nullptr) rce = cudaStreamSynchronize(tp_ranks_[r].stream);
      if (rce == cudaSuccess && tp_ranks_[r].aux_stream != nullptr) rce = cudaStreamSynchronize(tp_ranks_[r].aux_stream);
      if (rce == cudaSuccess) rce = cudaGetLastError();
      if (rce != cudaSuccess && first_ce == cudaSuccess) first_ce = rce;
    }
    if (first_ce != cudaSuccess) {
      last_fail_state_ = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, static_cast<int>(first_ce));
      if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
      if (err) *err = std::string("DsparkEngine::draft_tree_tpep4 prior seed/stream sync failed: ") + cudaGetErrorString(first_ce);
      return -1;
    }
    return 0;
  };
  int B = std::clamp(block_size > 0 ? block_size : Config::kDsparkBlockSize, 1, Config::kMaxDsparkBlock);
  if (!loaded_ || tp_size_ != 4 || !embed_host_f16_ || n_seed <= 0 ||
      last_token_id < 0 || last_token_id >= Config::kVocabSize) {
    return sync_prior_and_return_zero();
  }
  last_fail_state_ = DsparkFailureState{};

  const int last_pos = seed_start_pos + n_seed - 1;
  const int seed_take = std::min(n_seed, Config::kSlidingWindow);
  const int actual_seed_pos = seed_start_pos + (n_seed - seed_take);
  const int pos_limit = std::min(rope_max_pos_, max_ctx_);
  if (actual_seed_pos < 0 || last_pos >= rope_max_pos_ || !ds41_dspark_can_draft_at_pos(last_pos, pos_limit, true)) {
    return sync_prior_and_return_zero();
  }
  B = std::min(B, pos_limit - (last_pos + 2));
  if (B <= 0) {
    return sync_prior_and_return_zero();
  }

  bool kv_launched = false;
  auto fail_cuda = [&](const char* where, cudaError_t ce,
                       DsparkFailKind kind_override = DsparkFailKind::None) -> int {
    const DsparkFailKind eff_kind = (kind_override != DsparkFailKind::None)
                                        ? kind_override
                                        : (kv_launched ? DsparkFailKind::AsyncExec : DsparkFailKind::PreLaunch);
    last_fail_state_ = ds41_classify_dspark_failure(eff_kind, kv_launched, static_cast<int>(ce));
    if (last_fail_state_.unrecoverable) unrecoverable_error_ = true;
    out_tree->init_linear(&last_token_id, 1);
    if (err) *err = std::string("DsparkEngine::draft_tree_tpep4 ") + where + ": " + cudaGetErrorString(ce);
    return -1;
  };
  cudaError_t rank_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  auto rec_rank_ce = [&](int r, cudaError_t ce) {
    if (ce != cudaSuccess && rank_ce[r] == cudaSuccess) rank_ce[r] = ce;
  };
  auto capture_rank_last_err = [&](int r) {
    rec_rank_ce(r, cudaGetLastError());
  };
  auto check_rank_ce = [&](const char* where) -> bool {
    for (int r = 0; r < 4; ++r) {
      if (rank_ce[r] != cudaSuccess) {
        (void)fail_cuda(where, rank_ce[r]);
        return false;
      }
    }
    return true;
  };
  // Codex R5 P1-2 + R14 P1-2: Synchronize ALL 4 ranks' streams (stream + aux_stream) and ALWAYS drain
  // cudaGetLastError() unconditionally so no error stays sticky across dispatches!
  auto sync_all_ranks_and_check = [&](const char* where) -> bool {
    cudaError_t first_ce = cudaSuccess;
    for (int r = 0; r < 4; ++r) {
      if (rank_ce[r] != cudaSuccess && first_ce == cudaSuccess) first_ce = rank_ce[r];
      cudaError_t rce = cudaSetDevice(tp_ranks_[r].dev);
      if (rce == cudaSuccess) {
        if (tp_ranks_[r].stream != nullptr) {
          const cudaError_t ce_s = cudaStreamSynchronize(tp_ranks_[r].stream);
          if (ce_s != cudaSuccess && rce == cudaSuccess) rce = ce_s;
        }
        if (tp_ranks_[r].aux_stream != nullptr) {
          const cudaError_t ce_a = cudaStreamSynchronize(tp_ranks_[r].aux_stream);
          if (ce_a != cudaSuccess && rce == cudaSuccess) rce = ce_a;
        }
      }
      const cudaError_t lce = cudaGetLastError();
      if (rce == cudaSuccess) rce = lce;
      if (rce != cudaSuccess && first_ce == cudaSuccess) first_ce = rce;
    }
    if (first_ce != cudaSuccess) {
      (void)fail_cuda(where, first_ce);
      return false;
    }
    return true;
  };

  auto run_r = [&](auto&& fn) {
    if (tp_pool_) {
      tp_pool_->run_parallel(fn);
    } else {
      for (int r = 0; r < 4; ++r) {
        const cudaError_t dce = cudaSetDevice(tp_ranks_[r].dev);
        if (dce != cudaSuccess) {
          if (rank_ce[r] == cudaSuccess) rank_ce[r] = dce;
        } else {
          fn(r);
        }
      }
    }
  };

  constexpr int V_LOC = Config::kVocabSize / 4;
  constexpr int kLocalHeads = Config::kNumHeads / 4;
  constexpr int kLocalGroups = Config::kOGroups / 4;
  constexpr int kLocalWoK = kLocalGroups * Config::kOLoraRank;
  constexpr int kLocalShInter = Config::kMoeInterDim / 4;

  const int valid_win = std::min(Config::kSlidingWindow, last_pos + 1);
  const int total_k = valid_win + B;

  std::memcpy(h_emb_pin_, embed_host_f16_ + static_cast<size_t>(last_token_id) * Config::kDim,
              Config::kDim * sizeof(uint16_t));
  h_draft_pin_[0] = last_token_id;

  const bool use_ll8 = (all_vram_gpu_moe_ && peer_ll8 != nullptr && ll8_flag_ptr != nullptr && ll8_num_slots >= 4 &&
                        (ll8_num_slots & (ll8_num_slots - 1)) == 0 &&
                        peer_ll8[0] != nullptr && peer_ll8[1] != nullptr &&
                        peer_ll8[2] != nullptr && peer_ll8[3] != nullptr &&
                        B <= Config::kMaxSpecWindow &&
                        (*ll8_flag_ptr) <= (kDs41Ll16MaxFlag - 2u * static_cast<uint32_t>(Config::kNumMtpLayers)));
  uint4* const peer_ll128[4] = {
      peer_ll8 ? reinterpret_cast<uint4*>(peer_ll8[0]) : nullptr,
      peer_ll8 ? reinterpret_cast<uint4*>(peer_ll8[1]) : nullptr,
      peer_ll8 ? reinterpret_cast<uint4*>(peer_ll8[2]) : nullptr,
      peer_ll8 ? reinterpret_cast<uint4*>(peer_ll8[3]) : nullptr};
  static const bool ll8_top2_enabled = []() {
    if (const char* e = std::getenv("VXDS_LL8_TOP2"); e && *e) return std::atoi(e) != 0;
    return true;
  }();

  const bool has_markov = (tp_ranks_[0].markov_head_q8p_w && tp_ranks_[0].markov_head_q8p_s) ||
                          (tp_ranks_[0].markov_head_fp8_w && tp_ranks_[0].markov_head_fp8_s) ||
                          (tp_ranks_[0].markov_head_f16 != nullptr);
  const bool do_treespark = tree_enabled && B >= 2 && has_markov &&
                            tp_ranks_[0].d_ts_state != nullptr && h_ts_res_pin_ != nullptr;
  const float inv_temp = (samp.temperature > 0.0f) ? (1.0f / std::max(samp.temperature, 0.05f)) : 1.0f;
  const int M_budget = std::clamp(tree_max_m, 4, Config::kMaxSpecWindow);
  const int n_expand = std::clamp(M_budget - 1, 1, Config::kMaxSpecWindow - 1);

  // Codex R10 P0-1 + P1-3 + R11 P1-1: Exact-threshold DSpark cuBLAS pre-warm (B>=16 router ONLY; 0 bytes at B=9!)
  // + unanimous 4-rank router implementation consensus BEFORE opening any collective gate!
  const Ds41CublasPrewarmPlan dspark_cb_plan = ds41_layer_needs_cublas_prewarm(
      B, /*compress_ratio=*/0, /*is_kv_source=*/false, /*skip_kv_source=*/false,
      /*use_dual_qkv=*/true, /*main_has_fp8=*/false, /*main_has_q8p=*/false,
      /*aux_has_fp8=*/false, /*aux_has_q8p=*/false,
      Config::kDsparkRoutedExperts, /*rank_runs_router=*/true);
  bool dspark_router_cb_ok[4] = {false, false, false, false};
  if (dspark_cb_plan.need_aux_stream) {
    for (int r = 0; r < 4; ++r) {
      dspark_router_cb_ok[r] = kern::preallocate_ds41_cublas_lease(
          tp_ranks_[r].dev, tp_ranks_[r].aux_stream, dspark_cb_plan.need_aux_w_scratch);
    }
    if (!(dspark_router_cb_ok[0] && dspark_router_cb_ok[1] &&
          dspark_router_cb_ok[2] && dspark_router_cb_ok[3])) {
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(tp_ranks_[r].dev);
        (void)cudaGetLastError();
      }
    }
  }
  const Ds41CublasConsensus dspark_router_cons = ds41_resolve_tp4_cublas_consensus(
      dspark_cb_plan.router_may_use_cublas, strict_lossless_,
      dspark_cb_plan.router_may_use_cublas ? kern::ds41_cublas_available() : false,
      dspark_router_cb_ok, 4);
  if (!dspark_router_cons.ok) {
    return fail_cuda("DSpark TP4 strict_lossless cuBLAS router pre-warm failed on >=1 rank",
                     cudaErrorMemoryAllocation, DsparkFailKind::PreLaunch);
  }
  auto drain_dspark_streams_best_effort = [&]() {
    for (int r = 0; r < 4; ++r) {
      cudaSetDevice(tp_ranks_[r].dev);
      if (tp_ranks_[r].stream != nullptr) (void)cudaStreamSynchronize(tp_ranks_[r].stream);
      if (tp_ranks_[r].aux_stream != nullptr) (void)cudaStreamSynchronize(tp_ranks_[r].aux_stream);
    }
  };
  bool dspark_allow_cublas_router = dspark_router_cons.allow_cublas;
  bool dspark_router_cb_fail[4] = {false, false, false, false};
  bool dspark_allow_cublas_seed_sm = true;
  bool dspark_allow_cublas_seed_aux = true;
  bool dspark_seed_sm_cb_fail[4] = {false, false, false, false};
  bool dspark_seed_aux_cb_fail[4] = {false, false, false, false};

  const bool use_top4z_ll8 =
      (do_treespark && use_ll8 && ll8_top2_enabled &&
       tp_ranks_[0].d_top4z_ll8_buf != nullptr && tp_ranks_[1].d_top4z_ll8_buf != nullptr &&
       tp_ranks_[2].d_top4z_ll8_buf != nullptr && tp_ranks_[3].d_top4z_ll8_buf != nullptr);
  uint2* const peer_top4z_ll8[4] = {tp_ranks_[0].d_top4z_ll8_buf, tp_ranks_[1].d_top4z_ll8_buf,
                                    tp_ranks_[2].d_top4z_ll8_buf, tp_ranks_[3].d_top4z_ll8_buf};
  const int tp4_devs_wrap[4] = {tp_ranks_[0].dev, tp_ranks_[1].dev, tp_ranks_[2].dev, tp_ranks_[3].dev};
  const cudaStream_t tp4_streams_wrap[4] = {tp_ranks_[0].stream, tp_ranks_[1].stream,
                                            tp_ranks_[2].stream, tp_ranks_[3].stream};
  constexpr uint32_t kTop4ZMask = static_cast<uint32_t>(kern::kTop4ZLl8Slots - 1);
  if (use_top4z_ll8 && top4z_ll8_flag_ >= (0xFFFFFF00u - static_cast<uint32_t>(Config::kMaxSpecWindow + 4))) {
    constexpr size_t kTop4ZBytes = static_cast<size_t>(kern::kTop4ZLl8Slots) * 4ULL *
                                   static_cast<size_t>(kern::kTop4ZWords) * sizeof(uint2);
    void* const bufs[4] = {tp_ranks_[0].d_top4z_ll8_buf, tp_ranks_[1].d_top4z_ll8_buf,
                           tp_ranks_[2].d_top4z_ll8_buf, tp_ranks_[3].d_top4z_ll8_buf};
    const cudaError_t wce = ds41_reset_4rank_buffers_checked(tp4_devs_wrap, tp4_streams_wrap, bufs, kTop4ZBytes);
    if (wce != cudaSuccess) return fail_cuda("DSpark top4z LL8 wrap reset failed", wce, DsparkFailKind::PreLaunch);
    top4z_ll8_flag_ = 0u;
  }

  const bool use_top2_ll8 =
      (!do_treespark && use_ll8 && ll8_top2_enabled && samp.temperature <= 0.0f &&
       tp_ranks_[0].d_top2_ll8_buf != nullptr && tp_ranks_[1].d_top2_ll8_buf != nullptr &&
       tp_ranks_[2].d_top2_ll8_buf != nullptr && tp_ranks_[3].d_top2_ll8_buf != nullptr);
  uint2* const peer_top2_ll8[4] = {tp_ranks_[0].d_top2_ll8_buf, tp_ranks_[1].d_top2_ll8_buf,
                                   tp_ranks_[2].d_top2_ll8_buf, tp_ranks_[3].d_top2_ll8_buf};
  constexpr uint32_t kTop2Mask = static_cast<uint32_t>(kern::kTop2Ll8Slots - 1);
  if (use_top2_ll8 && top2_ll8_flag_ >= (0xFFFFFF00u - static_cast<uint32_t>(Config::kMaxDsparkBlock + 4))) {
    constexpr size_t kTop2Bytes = static_cast<size_t>(kern::kTop2Ll8Slots) * 16ULL * sizeof(uint2);
    void* const bufs[4] = {tp_ranks_[0].d_top2_ll8_buf, tp_ranks_[1].d_top2_ll8_buf,
                           tp_ranks_[2].d_top2_ll8_buf, tp_ranks_[3].d_top2_ll8_buf};
    const cudaError_t wce = ds41_reset_4rank_buffers_checked(tp4_devs_wrap, tp4_streams_wrap, bufs, kTop2Bytes);
    if (wce != cudaSuccess) return fail_cuda("DSpark top2 LL8 wrap reset failed", wce, DsparkFailKind::PreLaunch);
    top2_ll8_flag_ = 0u;
  }

  if (use_ll8) {
    uint32_t ll8_attn_flag[Config::kNumMtpLayers] = {};
    int ll8_attn_slot[Config::kNumMtpLayers] = {};
    uint32_t ll8_ffn_flag[Config::kNumMtpLayers] = {};
    int ll8_ffn_slot[Config::kNumMtpLayers] = {};
    const uint32_t slot_mask = static_cast<uint32_t>(ll8_num_slots - 1);
    for (int m = 0; m < Config::kNumMtpLayers; ++m) {
      ll8_attn_flag[m] = ++(*ll8_flag_ptr);
      ll8_attn_slot[m] = static_cast<int>((ll8_attn_flag[m] - 1u) & slot_mask);
      ll8_ffn_flag[m] = ++(*ll8_flag_ptr);
      ll8_ffn_slot[m] = static_cast<int>((ll8_ffn_flag[m] - 1u) & slot_mask);
    }
    uint32_t top4z_flags[Config::kMaxSpecWindow] = {};
    int top4z_slots[Config::kMaxSpecWindow] = {};
    uint32_t top4z_base = 0u;
    if (use_top4z_ll8) {
      top4z_base = top4z_ll8_flag_ + 1u;
      for (int s = 0; s < n_expand; ++s) {
        top4z_flags[s] = ++top4z_ll8_flag_;
        top4z_slots[s] = static_cast<int>((top4z_flags[s] - 1u) & kTop4ZMask);
      }
    }
    uint32_t top2_flags[Config::kMaxDsparkBlock] = {};
    int top2_slots[Config::kMaxDsparkBlock] = {};
    uint32_t top2_base = 0u;
    if (use_top2_ll8) {
      top2_base = top2_ll8_flag_ + 1u;
      for (int i = 0; i < B; ++i) {
        top2_flags[i] = ++top2_ll8_flag_;
        top2_slots[i] = static_cast<int>((top2_flags[i] - 1u) & kTop2Mask);
      }
    }
    const bool use_ll16_coll = (collective_mode_ == Ds41CollectiveMode::Ll16);
    static const bool dspark_graph_en = []() {
      if (const char* e = std::getenv("VXDS_CUDA_GRAPH"); e && *e) return std::atoi(e) != 0;
      return true;
    }();
    const bool can_graph =
        dspark_graph_en && (use_top4z_ll8 || use_top2_ll8) &&
        (seed_take <= Config::kMaxSpecWindow) && (n_seed == seed_take) &&
        (last_pos >= Config::kSlidingWindow) &&
        (tp_ranks_[0].d_graph_args != nullptr) && (tp_ranks_[0].h_graph_args_ring != nullptr) &&
        (h_coll_gate_ != nullptr) && (d_coll_gate_[0] != nullptr);
    const int dspark_devs[4] = {tp_ranks_[0].dev, tp_ranks_[1].dev, tp_ranks_[2].dev, tp_ranks_[3].dev};
    // Codex R8 P0-1 + R9 P0-2/P0-3: Pre-reserve ALL per-rank Q8/Attn/Argmax, VTQ/FP16/Top2, & cuBLAS leases
    // BEFORE opening `dspark_coll_gen` so `emit_rank_body()` NEVER calls `cudaDeviceSynchronize()`,
    // `cudaMalloc()`, `cublasCreate()`, or `cublasDestroy()` while an uncommitted TP4 collective gate is active!
    {
      const int exact_sk = can_graph
                               ? kern::csa2_sparse_attn_splitk(B, kLocalHeads, Config::kSlidingWindow + B)
                               : kern::csa2_sparse_attn_splitk(B, kLocalHeads, total_k);
      const size_t need_attn_rows = (exact_sk > 1) ? (static_cast<size_t>(exact_sk) * B * kLocalHeads) : 0ULL;
      const int total_moe = B * Config::kDsparkExpertsPerTok;
      const int max_m_vtq = (B <= 1) ? 1 : ((B == 2) ? 2 : ((B <= 8) ? 8 : std::min(B, 16)));
      const bool want_f16 = ds41_vtq_batched_uses_f16(kern::vtq_prefill_f16_enabled(), B, max_m_vtq);
      for (int r = 0; r < 4; ++r) {
        const auto& rk = tp_ranks_[r];
        const bool is_vtq = is_vtq_dtype(rk.uniform_vram_dtype);
        const bool need_q8p_top2 = (rk.markov_head_q8p_w != nullptr && rk.markov_head_q8p_s != nullptr);
        const size_t q8_x = is_vtq ? 0ULL : (static_cast<size_t>(B) * (Config::kDim >> 5));
        const size_t q8_mid = is_vtq ? 0ULL : (static_cast<size_t>(total_moe) * (Config::kMoeInterDim >> 5));
        if (!kern::preallocate_dev_q8_scratch_for_step(
                rk.dev, q8_x, q8_mid, need_attn_rows, /*need_argmax=*/!need_q8p_top2,
                /*strict_attn_required=*/strict_lossless_)) {
          const cudaError_t lce = cudaGetLastError();
          return fail_cuda("DSpark pre-step Q8/Attn scratch alloc failed",
                           (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation,
                           DsparkFailKind::PreLaunch);
        }
        const size_t vx = is_vtq ? (static_cast<size_t>(B) * (Config::kDim >> 7)) : 0ULL;
        const size_t vmid = is_vtq ? (static_cast<size_t>(total_moe) * (Config::kMoeInterDim >> 7)) : 0ULL;
        if (is_vtq || need_q8p_top2) {
          if (!kern::preallocate_dev_vtq_scratch_for_step(
                  rk.dev, vx, vmid,
                  (is_vtq && want_f16) ? vx : 0ULL,
                  (is_vtq && want_f16) ? vmid : 0ULL,
                  need_q8p_top2, /*strict_f16_required=*/strict_lossless_ && is_vtq && want_f16)) {
            const cudaError_t lce = cudaGetLastError();
            return fail_cuda("DSpark pre-step VTQ/Top2 scratch alloc failed",
                             (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation,
                             DsparkFailKind::PreLaunch);
          }
        }
      }
    }
    struct DsparkCollGateScope {
      const int* devs;
      explicit DsparkCollGateScope(const int* d) : devs(d) {
        for (int i = 0; i < 4; ++i) kern::ds41_coll_gate_active_begin(devs[i]);
      }
      ~DsparkCollGateScope() {
        for (int i = 0; i < 4; ++i) kern::ds41_coll_gate_active_end(devs[i]);
      }
    };
    auto next_dspark_coll_gen = [&](uint32_t* out_gen) -> cudaError_t {
      if (out_gen) *out_gen = 0u;
      if (h_coll_gate_ == nullptr) return cudaSuccess;
      if (coll_gate_gen_ >= 0x7FFF0000u) {
        const cudaError_t wce = ds41_reset_4rank_buffers_checked(tp4_devs_wrap, tp4_streams_wrap, nullptr, 0ULL);
        if (wce != cudaSuccess) return wce;
        *h_coll_gate_ = Ds41CollLaunchGate{};
        coll_gate_gen_ = 0u;
      }
      ++coll_gate_gen_;
      if (out_gen) *out_gen = coll_gate_gen_;
      return cudaSuccess;
    };
    auto resolve_dspark_gate = [&](uint32_t gen, const char* msg) -> bool {
      if (h_coll_gate_ == nullptr) return true;
      int codes[4] = {static_cast<int>(rank_ce[0]), static_cast<int>(rank_ce[1]),
                      static_cast<int>(rank_ce[2]), static_cast<int>(rank_ce[3])};
      int fail_r = -1;
      if (!ds41_coll_gate_resolve_launch(h_coll_gate_, gen, codes, 4, &fail_r)) {
        coll_launch_aborted_ = true;
        (void)fail_cuda(msg, rank_ce[fail_r], DsparkFailKind::PartialLaunch);
        return false;
      }
      return true;
    };
    uint32_t dspark_coll_gen = 0u;

    struct DsparkCapEvents {
      cudaEvent_t h4 = nullptr;
      cudaEvent_t mhc = nullptr;
      cudaEvent_t x = nullptr;
      cudaEvent_t kv = nullptr;
      cudaEvent_t router = nullptr;
    };
    auto emit_rank_body = [&](int r, bool graph_mode, const DsparkCapEvents* cev = nullptr) {
      auto& rk = tp_ranks_[r];
      cudaStream_t sm = rk.stream;
      cudaStream_t aux = rk.aux_stream;
      const cudaEvent_t ev_h4 = cev ? cev->h4 : rk.h4_ready_ev;
      const cudaEvent_t ev_mhc = cev ? cev->mhc : rk.mhc_ready_ev;
      const cudaEvent_t ev_x = cev ? cev->x : rk.x_ready_ev;
      const cudaEvent_t ev_kv = cev ? cev->kv : rk.kv_ready_ev;
      const cudaEvent_t ev_router = cev ? cev->router : rk.router_ready_ev;
      const kern::DsparkGraphArgs* d_ga = rk.d_graph_args;
      const __half* seed_src = main_hidden_devs[r] + static_cast<size_t>(n_seed - seed_take) * (3 * Config::kDim);
      dispatch_linear_quant(rk.main_proj_q8p, seed_src, rk.main_proj_w, rk.main_proj_s, rk.d_tmp, seed_take, Config::kDim, 3 * Config::kDim, sm);
      kern::launch_rmsnorm_f16(rk.d_tmp, rk.main_norm_w, rk.d_main_x, seed_take, Config::kDim, Config::kRmsNormEps, sm);
      cudaMemcpyAsync(rk.d_x_norm, h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t),
                      cudaMemcpyHostToDevice, sm);
      kern::launch_mhc_expand_init(rk.d_x_norm, rk.d_h4, rk.d_pre_mix, B, Config::kDim, sm);
      if (graph_mode) {
        kern::launch_dspark_build_idxs_dev(rk.d_idxs, &d_ga->last_pos, Config::kSlidingWindow, B, sm);
      } else {
        kern::launch_dspark_build_idxs(rk.d_idxs, last_pos, Config::kSlidingWindow, B, sm);
      }

      const int fixed_sk = kern::csa2_sparse_attn_splitk(B, kLocalHeads, Config::kSlidingWindow + B);
      for (int m = 0; m < Config::kNumMtpLayers && rank_ce[r] == cudaSuccess; ++m) {
        const int buf = m & 1;
        auto& ly = rk.mtp_layers[m];
        rec_rank_ce(r, cudaEventRecord(ev_h4, sm));
        if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, ev_h4, 0));
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_mhc_mix_sinkhorn(rk.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                        rk.d_next_pre, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
          rec_rank_ce(r, cudaEventRecord(ev_mhc, aux));
        }

        if (rank_ce[r] == cudaSuccess) {
          dispatch_linear_quant(ly.wkv_q8p, rk.d_main_x, ly.wkv_w, ly.wkv_s, rk.d_ao, seed_take, Config::kHeadDim, Config::kDim, aux);
          if (graph_mode) {
            dispatch_kv_rmsnorm_rope_fp8_dev(rk.d_ao, ly.kv_norm, rk.rope_cos, rk.rope_sin, seed_take,
                                             Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                             &d_ga->actual_seed_pos, 0, 1, false, aux);
            kern::launch_window_kv_update_dev(rk.d_ao, ly.win_kv_cache, rk.d_idxs, seed_take, &d_ga->actual_seed_pos,
                                              Config::kSlidingWindow, Config::kHeadDim, aux);
          } else {
            dispatch_kv_rmsnorm_rope_fp8(rk.d_ao, ly.kv_norm, rk.rope_cos, rk.rope_sin, seed_take,
                                         Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                         actual_seed_pos, 1, false, aux);
            kern::launch_window_kv_update(rk.d_ao, ly.win_kv_cache, rk.d_idxs, seed_take, actual_seed_pos,
                                          Config::kSlidingWindow, Config::kHeadDim, aux);
          }

          kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4, rk.d_pre_mix, ly.attn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
          rec_rank_ce(r, cudaEventRecord(ev_x, sm));
        }

        __half* d_qr = rk.d_sub;
        __half* d_draft_kv = rk.d_sub + static_cast<size_t>(B) * Config::kQLoraRank;
        if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, ev_x, 0));
        if (rank_ce[r] == cudaSuccess) {
          dispatch_linear_quant(ly.wkv_q8p, rk.d_x_norm, ly.wkv_w, ly.wkv_s, d_draft_kv, B, Config::kHeadDim, Config::kDim, aux);
          if (graph_mode) {
            dispatch_kv_rmsnorm_rope_fp8_dev(d_draft_kv, ly.kv_norm, rk.rope_cos, rk.rope_sin, B,
                                             Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                             &d_ga->last_pos, 1, 1, false, aux);
          } else {
            dispatch_kv_rmsnorm_rope_fp8(d_draft_kv, ly.kv_norm, rk.rope_cos, rk.rope_sin, B,
                                         Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                         last_pos + 1, 1, false, aux);
          }
          rec_rank_ce(r, cudaEventRecord(ev_kv, aux));
        }

        if (rank_ce[r] == cudaSuccess) {
          dispatch_linear_quant(ly.wq_a_q8p, rk.d_x_norm, ly.wq_a_w, ly.wq_a_s, d_qr, B, Config::kQLoraRank, Config::kDim, sm);
          kern::launch_rmsnorm_f16(d_qr, ly.q_norm, d_qr, B, Config::kQLoraRank, Config::kRmsNormEps, sm);
          dispatch_linear_quant(ly.wq_b_q8p, d_qr, ly.wq_b_w, ly.wq_b_s, rk.d_tmp, B, kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm);
          if (graph_mode) {
            kern::launch_apply_rope_f16_dev(rk.d_tmp, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim,
                                            Config::kRopeHeadDim, &d_ga->last_pos, 1, 1, false, sm);
          } else {
            kern::launch_apply_rope_f16(rk.d_tmp, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                        last_pos + 1, 1, false, sm);
          }
          rec_rank_ce(r, cudaStreamWaitEvent(sm, ev_kv, 0));
        }
        if (rank_ce[r] == cudaSuccess) {
          if (graph_mode) {
            kern::launch_csa2_sparse_attn_sm70_dev(rk.d_tmp, ly.win_kv_cache, nullptr, Config::kSlidingWindow,
                                                   d_draft_kv, nullptr, B, ly.attn_sink, rk.d_idxs, rk.d_ao,
                                                   B, kLocalHeads, Config::kHeadDim, &d_ga->total_k, fixed_sk,
                                                   1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
            kern::launch_rope_act_quant_fp8_f16_dev(rk.d_ao, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim,
                                                    Config::kRopeHeadDim, &d_ga->last_pos, 1, 1, true, sm);
          } else {
            kern::launch_csa2_sparse_attn_sm70(rk.d_tmp, ly.win_kv_cache, Config::kSlidingWindow, d_draft_kv, B,
                                               ly.attn_sink, rk.d_idxs, rk.d_ao, B, kLocalHeads, Config::kHeadDim,
                                               total_k, 1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
            kern::launch_rope_act_quant_fp8_f16(rk.d_ao, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                                last_pos + 1, 1, true, sm);
          }
          kern::launch_blockdiag_woa_f16_sm70(rk.d_ao, ly.wo_a_w, rk.d_tmp, B, kLocalGroups, Config::kOLoraRank,
                                              (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm);
          dispatch_linear_quant(ly.wo_b_q8p, rk.d_tmp, ly.wo_b_w, ly.wo_b_s, rk.d_sub_local[buf], B, Config::kDim, kLocalWoK, sm);
          rec_rank_ce(r, cudaStreamWaitEvent(sm, ev_mhc, 0));
        }
        if (rank_ce[r] == cudaSuccess) {
          if (graph_mode) {
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f16_4_mhc_post_devflag(r, rk.d_sub_local[buf], peer_ll128, &d_ga->ll_attn_flags[m], 0u,
                                                                  rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                                  d_coll_gate_[r], &d_ga->coll_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f16_4_mhc_post_devflag(r, rk.d_sub_local[buf], peer_ll128, &d_ga->ll_attn_flags[m], 0u,
                                                                 rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                                 d_coll_gate_[r], &d_ga->coll_gen);
            } else {
              kern::launch_ll8_allreduce_f16_4_mhc_post_devflag(r, rk.d_sub_local[buf], peer_ll8, &d_ga->ll_attn_flags[m], 0u,
                                                                rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                                d_coll_gate_[r], &d_ga->coll_gen);
            }
          } else {
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll128, ll8_attn_slot[m], ll8_attn_flag[m],
                                                          rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                          d_coll_gate_[r], dspark_coll_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll128, ll8_attn_slot[m], ll8_attn_flag[m],
                                                         rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                         d_coll_gate_[r], dspark_coll_gen);
            } else {
              kern::launch_ll8_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll8, ll8_attn_slot[m], ll8_attn_flag[m],
                                                        rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                        d_coll_gate_[r], dspark_coll_gen);
            }
          }
          std::swap(rk.d_h4, rk.d_h4_alt);
          std::swap(rk.d_pre_mix, rk.d_next_pre);

          kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4, rk.d_pre_mix, ly.ffn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
          rec_rank_ce(r, cudaEventRecord(ev_x, sm));
        }

        if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, ev_x, 0));
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_moe_router_sm70(rk.d_x_norm, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                       rk.d_router_idx, rk.d_router_w, rk.d_mhc_scratch, B, Config::kDim,
                                       Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                       Config::kRoutedScalingFactor, aux, dspark_allow_cublas_router,
                                       dspark_allow_cublas_router ? &dspark_router_cb_fail[r] : nullptr);
          rec_rank_ce(r, cudaEventRecord(ev_router, aux));
        }
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_mhc_mix_sinkhorn(rk.d_h4, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                        rk.d_next_pre, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
          rec_rank_ce(r, cudaEventRecord(ev_mhc, aux));
        }
        if (rank_ce[r] == cudaSuccess) {
          dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, rk.d_x_norm, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                              rk.d_sm, rk.d_sg, rk.d_su, B, kLocalShInter, Config::kDim,
                                              Config::kSwigluLimit, sm);
          dispatch_linear_quant_to_f32(ly.sh_w2_q8p, rk.d_sm, ly.sh_w2_w, ly.sh_w2_s, rk.d_y_accum_buf[buf], B, Config::kDim, kLocalShInter, sm);
          rec_rank_ce(r, cudaStreamWaitEvent(sm, ev_router, 0));
        }
        if (rank_ce[r] == cudaSuccess) {
          if (!kern::launch_dspark_moe_gpu_sm70(
                  rk.d_x_norm, rk.d_router_idx, rk.d_router_w, rk.d_expert_ptrs[m], Config::kDsparkRoutedExperts,
                  B, Config::kDsparkExpertsPerTok, rk.uniform_vram_dtype, rk.d_y_accum_buf[buf], rk.d_gpu_scratch_inter,
                  static_cast<kern::HotExpertTask*>(rk.d_gpu_tasks), rk.d_gpu_tok_ids, rk.d_gpu_tok_wts,
                  Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, strict_lossless_)) {
            const cudaError_t lce = cudaGetLastError();
            rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
          }
        }
        if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, ev_mhc, 0));
        if (rank_ce[r] == cudaSuccess) {
          if (graph_mode) {
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f32_4_mhc_post_devflag(r, rk.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flags[m], 0u,
                                                                  /*use_bf16=*/true, rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                                  B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f32_4_mhc_post_devflag(r, rk.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flags[m], 0u,
                                                                 rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                                 B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
            } else {
              kern::launch_ll8_allreduce_f32_4_mhc_post_devflag(r, rk.d_y_accum_buf[buf], peer_ll8, &d_ga->ll_ffn_flags[m], 0u,
                                                                rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                                B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
            }
          } else {
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                          /*use_bf16=*/true, rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                          B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], dspark_coll_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                         rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                         B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], dspark_coll_gen);
            } else {
              kern::launch_ll8_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll8, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                        rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                        B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], dspark_coll_gen);
            }
          }
          std::swap(rk.d_h4, rk.d_h4_alt);
          std::swap(rk.d_pre_mix, rk.d_next_pre);
        }
      }

      kern::launch_mhc_pre(rk.d_h4, rk.d_pre_mix, rk.d_x_norm, B, Config::kDim, sm);
      kern::launch_rmsnorm_f16(rk.d_x_norm, rk.out_norm_w, rk.d_sub, B, Config::kDim, Config::kRmsNormEps, sm);
      if (rk.lm_head_fp8_w && rk.lm_head_fp8_s) {
        kern::launch_linear_fp8_to_f32_sm70(rk.d_sub, rk.lm_head_fp8_w, rk.lm_head_fp8_s, rk.d_logits, B, V_LOC, Config::kDim, sm);
      } else {
        kern::launch_linear_f16_to_f32_sm70(rk.d_sub, rk.lm_head_f16, rk.d_logits, B, V_LOC, Config::kDim, sm);
      }
      if (use_top4z_ll8) {
        if (graph_mode) {
          kern::launch_treespark_init_dev(rk.d_ts_state, &d_ga->last_token_id, sm);
        } else {
          kern::launch_treespark_init(rk.d_ts_state, last_token_id, sm);
        }
        for (int s = 0; s < n_expand; ++s) {
          bool mk_ok = false;
          if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
            mk_ok = kern::launch_dspark_markov_top4z_q8p_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
            mk_ok = kern::launch_dspark_markov_top4z_fp8_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          } else {
            mk_ok = kern::launch_dspark_markov_top4z_f16_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_f16,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          }
          if (!mk_ok) {
            const cudaError_t lce = cudaGetLastError();
            if (rank_ce[r] == cudaSuccess) rank_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
          }
          if (graph_mode) {
            kern::launch_ll8_merge_top4z_4_devflag(r, rk.d_top4z_local, peer_top4z_ll8,
                                                   &d_ga->top4z_flag_base, static_cast<uint32_t>(s),
                                                   rk.d_top4z_global, sm, d_coll_gate_[r], &d_ga->coll_gen);
          } else {
            kern::launch_ll8_merge_top4z_4(r, rk.d_top4z_local, peer_top4z_ll8,
                                           top4z_slots[s], top4z_flags[s], rk.d_top4z_global, sm,
                                           d_coll_gate_[r], dspark_coll_gen);
          }
          kern::launch_treespark_step(rk.d_ts_state, rk.d_top4z_global, rk.d_x_norm, rk.markov_embed_dev,
                                      (r == 0) ? rk.conf_proj_w : nullptr,
                                      B, M_budget, Config::kDim, Config::kDsparkMarkovRank, inv_temp,
                                      Config::kEosTokenId, tree_min_log_prob, sm);
        }
        if (r == 0 && rank_ce[0] == cudaSuccess) {
          kern::launch_treespark_finalize(rk.d_ts_state, rk.d_ts_res, M_budget, tree_min_log_prob, sm);
          const cudaError_t ce0 = cudaMemcpyAsync(h_ts_res_pin_, rk.d_ts_res, sizeof(kern::GpuTreeSparkResult),
                                                  cudaMemcpyDeviceToHost, sm);
          if (ce0 != cudaSuccess) rank_ce[0] = ce0;
        }
      } else {
        if (!do_treespark) {
          rec_rank_ce(r, cudaMemcpyAsync(rk.d_draft_ids, h_draft_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, sm));
        }
        if (use_top2_ll8 && rank_ce[r] == cudaSuccess) {
          for (int i = 0; i < B && rank_ce[r] == cudaSuccess; ++i) {
            const float* log_i = rk.d_logits + static_cast<size_t>(i) * V_LOC;
            if (r == 0) {
              rec_rank_ce(0, cudaEventRecord(ev_x, sm));
              if (rank_ce[0] == cudaSuccess) rec_rank_ce(0, cudaStreamWaitEvent(aux, ev_x, 0));
              if (rank_ce[0] == cudaSuccess) {
                kern::launch_dspark_confidence_dot_indirect(rk.d_x_norm + static_cast<size_t>(i) * Config::kDim,
                                                            rk.d_draft_ids + i, rk.markov_embed_dev, rk.conf_proj_w,
                                                            rk.d_conf_out + i, Config::kDim, Config::kDsparkMarkovRank,
                                                            aux);
              }
            }
            if (rank_ce[r] != cudaSuccess) break;
            bool mk_ok = false;
            if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
              mk_ok = kern::launch_dspark_markov_top2_q8p_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                               rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                               log_i, rk.d_top2_local + i, nullptr,
                                                               V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
            } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
              mk_ok = kern::launch_dspark_markov_top2_fp8_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                               rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                               log_i, rk.d_top2_local + i, nullptr,
                                                               V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
            } else {
              mk_ok = kern::launch_dspark_markov_top2_f16_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                               rk.markov_head_f16,
                                                               log_i, rk.d_top2_local + i, nullptr,
                                                               V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
            }
            if (!mk_ok) {
              const cudaError_t lce = cudaGetLastError();
              if (rank_ce[r] == cudaSuccess) rank_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
            }
            if (graph_mode) {
              kern::launch_ll8_merge_top2_4_devflag(r, rk.d_top2_local + i, peer_top2_ll8,
                                                    &d_ga->top2_flag_base, static_cast<uint32_t>(i),
                                                    (r == 0) ? (rk.d_top2_global + i) : nullptr,
                                                    rk.d_draft_ids + i + 1, sm, d_coll_gate_[r], &d_ga->coll_gen);
            } else {
              kern::launch_ll8_merge_top2_4(r, rk.d_top2_local + i, peer_top2_ll8,
                                            top2_slots[i], top2_flags[i],
                                            (r == 0) ? (rk.d_top2_global + i) : nullptr,
                                            rk.d_draft_ids + i + 1, sm, d_coll_gate_[r], dspark_coll_gen);
            }
          }
          if (r == 0 && rank_ce[0] == cudaSuccess) {
            rec_rank_ce(0, cudaEventRecord(ev_kv, aux));
            if (rank_ce[0] == cudaSuccess) rec_rank_ce(0, cudaStreamWaitEvent(sm, ev_kv, 0));
            if (rank_ce[0] == cudaSuccess) {
              rec_rank_ce(0, cudaMemcpyAsync(h_top2_pin_, rk.d_top2_global, static_cast<size_t>(B) * sizeof(kern::Top2Out),
                                             cudaMemcpyDeviceToHost, sm));
            }
            if (rank_ce[0] == cudaSuccess) {
              rec_rank_ce(0, cudaMemcpyAsync(h_conf_pin_, rk.d_conf_out, static_cast<size_t>(B) * sizeof(float),
                                             cudaMemcpyDeviceToHost, sm));
            }
          }
        }
      }
      capture_rank_last_err(r);
    };

    auto compute_dspark_scratch_gen = [&]() -> uint64_t {
      uint64_t qg[4], vg[4];
      for (int r = 0; r < 4; ++r) {
        qg[r] = kern::dev_q8_scratch_generation(tp_ranks_[r].dev);
        vg[r] = kern::dev_vtq_scratch_generation(tp_ranks_[r].dev);
      }
      return ds41_combine_ranks_scratch_gen(qg, vg);
    };

    bool ran_graph = false;
    if (can_graph) {
      DsparkGraphKey gkey{};
      gkey.seed_take = seed_take;
      gkey.B = B;
      gkey.M_budget = M_budget;
      gkey.mode = use_top4z_ll8 ? 1 : 2;
      std::memcpy(&gkey.inv_temp_bits, &inv_temp, sizeof(uint32_t));
      std::memcpy(&gkey.min_lp_bits, &tree_min_log_prob, sizeof(uint32_t));
      gkey.mh0_ptr = reinterpret_cast<uintptr_t>(main_hidden_devs[0]);
      gkey.ll8_ptr = reinterpret_cast<uintptr_t>(peer_ll8[0]);
      gkey.coll_mode = static_cast<uint8_t>(collective_mode_);
      gkey.allow_cublas_router = dspark_allow_cublas_router ? 1u : 0u;

      DsparkGraphEntry* entry = nullptr;
      for (auto& ge : dspark_graphs_) {
        if (ge.key == gkey) { entry = &ge; break; }
      }
      if (entry == nullptr && dspark_graphs_.size() < 48) {
        dspark_graphs_.push_back(DsparkGraphEntry{});
        entry = &dspark_graphs_.back();
        entry->key = gkey;
      }
      const uint64_t cur_scratch_gen = compute_dspark_scratch_gen();
      if (entry != nullptr && !entry->failed && entry->exec[0] != nullptr &&
          ds41_graph_needs_scratch_invalidation(entry->scratch_gen, cur_scratch_gen)) {
        // P0-4: Underlying DevQ8Scratch/DevVtqScratch reallocated -> sync streams, destroy stale exec & re-warm!
        for (int r = 0; r < 4; ++r) {
          cudaSetDevice(tp_ranks_[r].dev);
          if (tp_ranks_[r].stream) (void)cudaStreamSynchronize(tp_ranks_[r].stream);
          if (tp_ranks_[r].aux_stream) (void)cudaStreamSynchronize(tp_ranks_[r].aux_stream);
          if (entry->exec[r] != nullptr) {
            cudaGraphExecDestroy(entry->exec[r]);
            entry->exec[r] = nullptr;
          }
        }
        entry->scratch_gen = 0ULL;
        entry->warmed = false;
      }
      if (entry != nullptr && !entry->failed) {
        if (!entry->warmed) {
          // Call #1 for this key runs eagerly to warm all lazy device scratch allocations.
          entry->warmed = true;
        } else {
          kern::DsparkGraphArgs ga{};
          ga.last_token_id = last_token_id;
          ga.last_pos = last_pos;
          ga.actual_seed_pos = actual_seed_pos;
          ga.total_k = total_k;
          for (int m = 0; m < Config::kNumMtpLayers; ++m) {
            ga.ll_attn_flags[m] = ll8_attn_flag[m];
            ga.ll_ffn_flags[m] = ll8_ffn_flag[m];
          }
          ga.top4z_flag_base = top4z_base;
          ga.top2_flag_base = top2_base;
          {
            const cudaError_t gce = next_dspark_coll_gen(&dspark_coll_gen);
            if (gce != cudaSuccess) {
              return fail_cuda("DSpark collective gate wrap reset failed", gce, DsparkFailKind::PreLaunch);
            }
          }
          ga.coll_gen = dspark_coll_gen;

          if (entry->exec[0] == nullptr) {
            // Capture independently on each rank (zero GPU execution during capture -> zero collective deadlock!).
            const uint64_t pre_cap_gen = compute_dspark_scratch_gen();
            bool cap_ok = true;
            for (int r = 0; r < 4; ++r) dspark_router_cb_fail[r] = false;
            cudaGraph_t cap_graphs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int r = 0; r < 4; ++r) {
              auto& rk = tp_ranks_[r];
              cudaSetDevice(rk.dev);
              cudaStreamSynchronize(rk.stream);
              cudaStreamSynchronize(rk.aux_stream);
              DsparkCapEvents dcev{};
              auto destroy_dcev = [&]() {
                if (dcev.h4) cudaEventDestroy(dcev.h4);
                if (dcev.mhc) cudaEventDestroy(dcev.mhc);
                if (dcev.x) cudaEventDestroy(dcev.x);
                if (dcev.kv) cudaEventDestroy(dcev.kv);
                if (dcev.router) cudaEventDestroy(dcev.router);
              };
              if (cudaEventCreateWithFlags(&dcev.h4, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&dcev.mhc, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&dcev.x, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&dcev.kv, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&dcev.router, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                destroy_dcev();
                cap_ok = false;
                break;
              }
              if (cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                (void)cudaGetLastError();
                destroy_dcev();
                cap_ok = false;
                break;
              }
              emit_rank_body(r, /*graph_mode=*/true, &dcev);
              const cudaError_t end_ce = cudaStreamEndCapture(rk.stream, &cap_graphs[r]);
              destroy_dcev();
              if (end_ce != cudaSuccess || cap_graphs[r] == nullptr || rank_ce[r] != cudaSuccess ||
                  dspark_router_cb_fail[r]) {
                (void)cudaGetLastError();
                rank_ce[r] = cudaSuccess;
                cap_ok = false;
                break;
              }
            }
            const uint64_t post_cap_gen = compute_dspark_scratch_gen();
            if (cap_ok && post_cap_gen != pre_cap_gen) {
              cap_ok = false;
            }
            if (cap_ok) {
              for (int r = 0; r < 4; ++r) {
                cudaSetDevice(tp_ranks_[r].dev);
                const cudaError_t ice = cudaGraphInstantiate(&entry->exec[r], cap_graphs[r], nullptr, nullptr, 0);
                if (ice != cudaSuccess || entry->exec[r] == nullptr) {
                  (void)cudaGetLastError();
                  cap_ok = false;
                  break;
                }
              }
              if (cap_ok) entry->scratch_gen = post_cap_gen;
            }
            for (int r = 0; r < 4; ++r) {
              if (cap_graphs[r] != nullptr) {
                cudaSetDevice(tp_ranks_[r].dev);
                cudaGraphDestroy(cap_graphs[r]);
              }
            }
            if (!cap_ok) {
              for (int r = 0; r < 4; ++r) {
                if (entry->exec[r] != nullptr) {
                  cudaSetDevice(tp_ranks_[r].dev);
                  cudaGraphExecDestroy(entry->exec[r]);
                  entry->exec[r] = nullptr;
                }
              }
              entry->scratch_gen = 0ULL;
              entry->failed = true;
            }
            // Codex R11 P0-1: Handle runtime cuBLAS router failure during DSpark graph capture cleanly!
            const Ds41CublasRuntimeAction cap_act =
                ds41_resolve_tp4_cublas_runtime_failure(dspark_router_cb_fail, 4, strict_lossless_);
            for (int r = 0; r < 4; ++r) dspark_router_cb_fail[r] = false;
            if (cap_act == Ds41CublasRuntimeAction::FailStrict) {
              return fail_cuda("DSpark TP4 strict_lossless cuBLAS router runtime failure during graph capture",
                               cudaErrorUnknown, DsparkFailKind::PreLaunch);
            }
            if (cap_act == Ds41CublasRuntimeAction::RetryAllNative) {
              dspark_allow_cublas_router = false;
            }
          }

          if (entry->exec[0] != nullptr) {
            // P0-3 + P0-8: Two-phase prepare-all (pinned arg ring with completion events) BEFORE any rank launches!
            cudaError_t prep_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            run_r([&](int r) {
              auto& rk = tp_ranks_[r];
              const int aslot = rk.graph_args_cursor;
              rk.graph_args_cursor = (aslot + 1) & (TpRankState::kGraphArgsRing - 1);
              cudaError_t ce = cudaSuccess;
              if (rk.graph_args_in_use[aslot] && rk.graph_args_ev[aslot] != nullptr) {
                ce = cudaEventQuery(rk.graph_args_ev[aslot]);
                if (ce == cudaErrorNotReady) ce = cudaEventSynchronize(rk.graph_args_ev[aslot]);
                rk.graph_args_in_use[aslot] = false;
              }
              if (ce == cudaSuccess) {
                rk.h_graph_args_ring[aslot] = ga;
                ce = cudaMemcpyAsync(rk.d_graph_args, &rk.h_graph_args_ring[aslot],
                                     sizeof(kern::DsparkGraphArgs), cudaMemcpyHostToDevice, rk.stream);
              }
              if (ce == cudaSuccess && rk.graph_args_ev[aslot] != nullptr) {
                ce = cudaEventRecord(rk.graph_args_ev[aslot], rk.stream);
                if (ce == cudaSuccess) rk.graph_args_in_use[aslot] = true;
              }
              const cudaError_t lce = cudaGetLastError();
              if (ce == cudaSuccess) ce = lce;
              prep_ce[r] = ce;
            });
            int prep_codes[4] = {static_cast<int>(prep_ce[0]), static_cast<int>(prep_ce[1]),
                                 static_cast<int>(prep_ce[2]), static_cast<int>(prep_ce[3])};
            int fail_r = -1;
            if (!ds41_all_ranks_ok(prep_codes, 4, &fail_r)) {
              for (int k = 0; k < 4; ++k) {
                cudaSetDevice(tp_ranks_[k].dev);
                if (tp_ranks_[k].stream) (void)cudaStreamSynchronize(tp_ranks_[k].stream);
                (void)cudaGetLastError();
              }
              return fail_cuda("DSpark graph args H2D failed", prep_ce[fail_r], DsparkFailKind::PreLaunch);
            }
            kv_launched = true;
            {
              DsparkCollGateScope gate_guard(dspark_devs);
              run_r([&](int r) {
                auto& rk = tp_ranks_[r];
                rec_rank_ce(r, cudaGraphLaunch(entry->exec[r], rk.stream));
                capture_rank_last_err(r);
              });
              // Codex R2 P0-B: Commit or abort collective launch gate based on ALL 4 ranks' cudaGraphLaunch status!
              int g_codes[4] = {static_cast<int>(rank_ce[0]), static_cast<int>(rank_ce[1]),
                                static_cast<int>(rank_ce[2]), static_cast<int>(rank_ce[3])};
              int g_fail_r = -1;
              if (!ds41_coll_gate_resolve_launch(h_coll_gate_, dspark_coll_gen, g_codes, 4, &g_fail_r)) {
                coll_launch_aborted_ = true;
                return fail_cuda("DSpark graph launch failed (collective gate aborted)",
                                 rank_ce[g_fail_r], DsparkFailKind::PartialLaunch);
              }
            }
            ran_graph = true;
          }
        }
      }
    }

    if (!ran_graph) {
      // Codex R10 P0-2: Split eager LL16/LL8/LL128 DSpark per collective gate so ZERO non-collective kernels,
      // ZERO cuBLAS ops, and ZERO CUDA 12.9 lazy module loads ever run while a collective gate is uncommitted!
      // (Steady-state captured CUDA Graph replay above still launches the full fused graph in 1 call!)
      kv_launched = true;
      auto run_ll_init = [&]() {
        for (int r = 0; r < 4; ++r) dspark_seed_sm_cb_fail[r] = false;
        run_r([&](int r) {
          auto& rk = tp_ranks_[r];
          cudaStream_t sm = rk.stream;
          const __half* seed_src = main_hidden_devs[r] + static_cast<size_t>(n_seed - seed_take) * (3 * Config::kDim);
          dispatch_linear_quant(rk.main_proj_q8p, seed_src, rk.main_proj_w, rk.main_proj_s, rk.d_tmp, seed_take,
                                Config::kDim, 3 * Config::kDim, sm, dspark_allow_cublas_seed_sm,
                                dspark_allow_cublas_seed_sm ? &dspark_seed_sm_cb_fail[r] : nullptr);
          if (!dspark_seed_sm_cb_fail[r]) {
            kern::launch_rmsnorm_f16(rk.d_tmp, rk.main_norm_w, rk.d_main_x, seed_take, Config::kDim, Config::kRmsNormEps, sm);
            rec_rank_ce(r, cudaMemcpyAsync(rk.d_x_norm, h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, sm));
            if (rank_ce[r] == cudaSuccess) {
              kern::launch_mhc_expand_init(rk.d_x_norm, rk.d_h4, rk.d_pre_mix, B, Config::kDim, sm);
              kern::launch_dspark_build_idxs(rk.d_idxs, last_pos, Config::kSlidingWindow, B, sm);
            }
          }
          capture_rank_last_err(r);
        });
      };
      run_ll_init();
      if (!check_rank_ce("DSpark eager LL init launch failed")) return -1;
      {
        const Ds41CublasRuntimeAction sm_act =
            ds41_resolve_tp4_cublas_runtime_failure(dspark_seed_sm_cb_fail, 4, strict_lossless_);
        if (sm_act == Ds41CublasRuntimeAction::FailStrict) {
          drain_dspark_streams_best_effort();
          return fail_cuda("DSpark eager LL strict_lossless cuBLAS main_proj runtime failure",
                           cudaErrorUnknown, DsparkFailKind::PreLaunch);
        }
        if (sm_act == Ds41CublasRuntimeAction::RetryAllNative) {
          dspark_allow_cublas_seed_sm = false;
          if (!sync_all_ranks_and_check("DSpark eager LL main_proj retry sync failed")) return -1;
          run_ll_init();
          if (!check_rank_ce("DSpark eager LL main_proj native retry failed")) return -1;
        }
      }

      for (int m = 0; m < Config::kNumMtpLayers; ++m) {
        const int buf = m & 1;
        auto run_ll_attn_prep = [&]() {
          for (int r = 0; r < 4; ++r) dspark_seed_aux_cb_fail[r] = false;
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            auto& ly = rk.mtp_layers[m];
            cudaStream_t sm = rk.stream;
            cudaStream_t aux = rk.aux_stream;
            rec_rank_ce(r, cudaEventRecord(rk.h4_ready_ev, sm));
            if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.h4_ready_ev, 0));
            if (rank_ce[r] == cudaSuccess) {
              kern::launch_mhc_mix_sinkhorn(rk.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                            rk.d_next_pre, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
              rec_rank_ce(r, cudaEventRecord(rk.mhc_ready_ev, aux));
            }
            if (rank_ce[r] == cudaSuccess) {
              dispatch_linear_quant(ly.wkv_q8p, rk.d_main_x, ly.wkv_w, ly.wkv_s, rk.d_ao, seed_take, Config::kHeadDim,
                                    Config::kDim, aux, dspark_allow_cublas_seed_aux,
                                    dspark_allow_cublas_seed_aux ? &dspark_seed_aux_cb_fail[r] : nullptr);
            }
            if (rank_ce[r] == cudaSuccess && !dspark_seed_aux_cb_fail[r]) {
              dispatch_kv_rmsnorm_rope_fp8(rk.d_ao, ly.kv_norm, rk.rope_cos, rk.rope_sin, seed_take,
                                           Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                           actual_seed_pos, 1, false, aux);
              kern::launch_window_kv_update(rk.d_ao, ly.win_kv_cache, rk.d_idxs, seed_take, actual_seed_pos,
                                            Config::kSlidingWindow, Config::kHeadDim, aux);

              kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4, rk.d_pre_mix, ly.attn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
              rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));

              __half* d_qr = rk.d_sub;
              __half* d_draft_kv = rk.d_sub + static_cast<size_t>(B) * Config::kQLoraRank;
              if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.x_ready_ev, 0));
              if (rank_ce[r] == cudaSuccess) {
                dispatch_linear_quant(ly.wkv_q8p, rk.d_x_norm, ly.wkv_w, ly.wkv_s, d_draft_kv, B, Config::kHeadDim, Config::kDim, aux);
                dispatch_kv_rmsnorm_rope_fp8(d_draft_kv, ly.kv_norm, rk.rope_cos, rk.rope_sin, B,
                                             Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                             last_pos + 1, 1, false, aux);
                rec_rank_ce(r, cudaEventRecord(rk.kv_ready_ev, aux));
              }
              if (rank_ce[r] == cudaSuccess) {
                dispatch_linear_quant(ly.wq_a_q8p, rk.d_x_norm, ly.wq_a_w, ly.wq_a_s, d_qr, B, Config::kQLoraRank, Config::kDim, sm);
                kern::launch_rmsnorm_f16(d_qr, ly.q_norm, d_qr, B, Config::kQLoraRank, Config::kRmsNormEps, sm);
                dispatch_linear_quant(ly.wq_b_q8p, d_qr, ly.wq_b_w, ly.wq_b_s, rk.d_tmp, B, kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm);
                kern::launch_apply_rope_f16(rk.d_tmp, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                            last_pos + 1, 1, false, sm);
                rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.kv_ready_ev, 0));
              }
              if (rank_ce[r] == cudaSuccess) {
                kern::launch_csa2_sparse_attn_sm70(rk.d_tmp, ly.win_kv_cache, Config::kSlidingWindow, d_draft_kv, B,
                                                   ly.attn_sink, rk.d_idxs, rk.d_ao, B, kLocalHeads, Config::kHeadDim,
                                                   total_k, 1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
                kern::launch_rope_act_quant_fp8_f16(rk.d_ao, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                                    last_pos + 1, 1, true, sm);
                kern::launch_blockdiag_woa_f16_sm70(rk.d_ao, ly.wo_a_w, rk.d_tmp, B, kLocalGroups, Config::kOLoraRank,
                                                    (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm);
                dispatch_linear_quant(ly.wo_b_q8p, rk.d_tmp, ly.wo_b_w, ly.wo_b_s, rk.d_sub_local[buf], B, Config::kDim, kLocalWoK, sm);
                rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.mhc_ready_ev, 0));
              }
            }
            capture_rank_last_err(r);
          });
        };
        run_ll_attn_prep();
        if (!check_rank_ce("DSpark eager LL Attn prep failed")) return -1;
        {
          const Ds41CublasRuntimeAction aux_act =
              ds41_resolve_tp4_cublas_runtime_failure(dspark_seed_aux_cb_fail, 4, strict_lossless_);
          if (aux_act == Ds41CublasRuntimeAction::FailStrict) {
            drain_dspark_streams_best_effort();
            return fail_cuda("DSpark eager LL strict_lossless cuBLAS seed wkv runtime failure",
                             cudaErrorUnknown, DsparkFailKind::AsyncExec);
          }
          if (aux_act == Ds41CublasRuntimeAction::RetryAllNative) {
            dspark_allow_cublas_seed_aux = false;
            if (!sync_all_ranks_and_check("DSpark eager LL seed wkv retry sync failed")) return -1;
            run_ll_attn_prep();
            if (!check_rank_ce("DSpark eager LL seed wkv native retry failed")) return -1;
          }
        }

        uint32_t attn_gen = 0u;
        {
          const cudaError_t gce = next_dspark_coll_gen(&attn_gen);
          if (gce != cudaSuccess) {
            return fail_cuda("DSpark eager Attn AR gate wrap reset failed", gce, DsparkFailKind::AsyncExec);
          }
        }
        {
          DsparkCollGateScope gate_guard(dspark_devs);
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            cudaStream_t sm = rk.stream;
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll128, ll8_attn_slot[m], ll8_attn_flag[m],
                                                          rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                          d_coll_gate_[r], attn_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll128, ll8_attn_slot[m], ll8_attn_flag[m],
                                                         rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                         d_coll_gate_[r], attn_gen);
            } else {
              kern::launch_ll8_allreduce_f16_4_mhc_post(r, rk.d_sub_local[buf], peer_ll8, ll8_attn_slot[m], ll8_attn_flag[m],
                                                        rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm,
                                                        d_coll_gate_[r], attn_gen);
            }
            capture_rank_last_err(r);
          });
          if (!resolve_dspark_gate(attn_gen, "DSpark eager Attn AR launch failed (collective gate aborted)")) return -1;
        }
        for (int r = 0; r < 4; ++r) {
          std::swap(tp_ranks_[r].d_h4, tp_ranks_[r].d_h4_alt);
          std::swap(tp_ranks_[r].d_pre_mix, tp_ranks_[r].d_next_pre);
        }

        auto run_ll_ffn_prep = [&]() {
          for (int r = 0; r < 4; ++r) dspark_router_cb_fail[r] = false;
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            auto& ly = rk.mtp_layers[m];
            cudaStream_t sm = rk.stream;
            cudaStream_t aux = rk.aux_stream;
            kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4, rk.d_pre_mix, ly.ffn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
            rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));

            if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.x_ready_ev, 0));
            if (rank_ce[r] == cudaSuccess) {
              kern::launch_moe_router_sm70(rk.d_x_norm, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                           rk.d_router_idx, rk.d_router_w, rk.d_mhc_scratch, B, Config::kDim,
                                           Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                           Config::kRoutedScalingFactor, aux, dspark_allow_cublas_router,
                                           dspark_allow_cublas_router ? &dspark_router_cb_fail[r] : nullptr);
              rec_rank_ce(r, cudaEventRecord(rk.router_ready_ev, aux));
            }
            if (rank_ce[r] == cudaSuccess) {
              kern::launch_mhc_mix_sinkhorn(rk.d_h4, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                            rk.d_next_pre, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
              rec_rank_ce(r, cudaEventRecord(rk.mhc_ready_ev, aux));
            }
            if (rank_ce[r] == cudaSuccess) {
              dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, rk.d_x_norm, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                                  rk.d_sm, rk.d_sg, rk.d_su, B, kLocalShInter, Config::kDim,
                                                  Config::kSwigluLimit, sm);
              dispatch_linear_quant_to_f32(ly.sh_w2_q8p, rk.d_sm, ly.sh_w2_w, ly.sh_w2_s, rk.d_y_accum_buf[buf], B, Config::kDim, kLocalShInter, sm);
              rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.router_ready_ev, 0));
            }
            if (rank_ce[r] == cudaSuccess && !dspark_router_cb_fail[r]) {
              if (!kern::launch_dspark_moe_gpu_sm70(
                      rk.d_x_norm, rk.d_router_idx, rk.d_router_w, rk.d_expert_ptrs[m], Config::kDsparkRoutedExperts,
                      B, Config::kDsparkExpertsPerTok, rk.uniform_vram_dtype, rk.d_y_accum_buf[buf], rk.d_gpu_scratch_inter,
                      static_cast<kern::HotExpertTask*>(rk.d_gpu_tasks), rk.d_gpu_tok_ids, rk.d_gpu_tok_wts,
                      Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, strict_lossless_)) {
                const cudaError_t lce = cudaGetLastError();
                rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
              }
            }
            if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.mhc_ready_ev, 0));
            capture_rank_last_err(r);
          });
        };
        run_ll_ffn_prep();
        if (!check_rank_ce("DSpark eager LL FFN/MoE launch failed")) return -1;
        {
          // Codex R11 P0-1: Prevent silent per-rank cuBLAS router fallback across TP4 ranks!
          const Ds41CublasRuntimeAction r_act =
              ds41_resolve_tp4_cublas_runtime_failure(dspark_router_cb_fail, 4, strict_lossless_);
          if (r_act == Ds41CublasRuntimeAction::FailStrict) {
            drain_dspark_streams_best_effort();
            return fail_cuda("DSpark TP4 strict_lossless cuBLAS router runtime failure",
                             cudaErrorUnknown, DsparkFailKind::AsyncExec);
          }
          if (r_act == Ds41CublasRuntimeAction::RetryAllNative) {
            dspark_allow_cublas_router = false;
            if (!sync_all_ranks_and_check("DSpark eager LL router retry sync failed")) return -1;
            run_ll_ffn_prep();
            if (!check_rank_ce("DSpark eager LL FFN/MoE native retry failed")) return -1;
          }
        }

        uint32_t ffn_gen = 0u;
        {
          const cudaError_t gce = next_dspark_coll_gen(&ffn_gen);
          if (gce != cudaSuccess) {
            return fail_cuda("DSpark eager FFN AR gate wrap reset failed", gce, DsparkFailKind::AsyncExec);
          }
        }
        {
          DsparkCollGateScope gate_guard(dspark_devs);
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            cudaStream_t sm = rk.stream;
            if (use_ll128_) {
              kern::launch_ll128_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                          /*use_bf16=*/true, rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                          B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], ffn_gen);
            } else if (use_ll16_coll) {
              kern::launch_ll16_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                         rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                         B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], ffn_gen);
            } else {
              kern::launch_ll8_allreduce_f32_4_mhc_post(r, rk.d_y_accum_buf[buf], peer_ll8, ll8_ffn_slot[m], ll8_ffn_flag[m],
                                                        rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt,
                                                        B, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], ffn_gen);
            }
            capture_rank_last_err(r);
          });
          if (!resolve_dspark_gate(ffn_gen, "DSpark eager FFN AR launch failed (collective gate aborted)")) return -1;
        }
        for (int r = 0; r < 4; ++r) {
          std::swap(tp_ranks_[r].d_h4, tp_ranks_[r].d_h4_alt);
          std::swap(tp_ranks_[r].d_pre_mix, tp_ranks_[r].d_next_pre);
        }
      }

      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        cudaStream_t sm = rk.stream;
        kern::launch_mhc_pre(rk.d_h4, rk.d_pre_mix, rk.d_x_norm, B, Config::kDim, sm);
        kern::launch_rmsnorm_f16(rk.d_x_norm, rk.out_norm_w, rk.d_sub, B, Config::kDim, Config::kRmsNormEps, sm);
        if (rk.lm_head_fp8_w && rk.lm_head_fp8_s) {
          kern::launch_linear_fp8_to_f32_sm70(rk.d_sub, rk.lm_head_fp8_w, rk.lm_head_fp8_s, rk.d_logits, B, V_LOC, Config::kDim, sm);
        } else {
          kern::launch_linear_f16_to_f32_sm70(rk.d_sub, rk.lm_head_f16, rk.d_logits, B, V_LOC, Config::kDim, sm);
        }
        if (use_top4z_ll8) {
          kern::launch_treespark_init(rk.d_ts_state, last_token_id, sm);
        } else if (!do_treespark) {
          rec_rank_ce(r, cudaMemcpyAsync(rk.d_draft_ids, h_draft_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, sm));
        }
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("DSpark eager LL lm_head launch failed")) return -1;

      if (use_top4z_ll8) {
        for (int s = 0; s < n_expand; ++s) {
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            cudaStream_t sm = rk.stream;
            bool mk_ok = false;
            if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
              mk_ok = kern::launch_dspark_markov_top4z_q8p_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                                rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                                rk.d_logits, rk.d_top4z_local,
                                                                V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
            } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
              mk_ok = kern::launch_dspark_markov_top4z_fp8_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                                rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                                rk.d_logits, rk.d_top4z_local,
                                                                V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
            } else {
              mk_ok = kern::launch_dspark_markov_top4z_f16_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                                rk.markov_head_f16,
                                                                rk.d_logits, rk.d_top4z_local,
                                                                V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
            }
            if (!mk_ok) {
              const cudaError_t lce = cudaGetLastError();
              if (rank_ce[r] == cudaSuccess) rank_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
            }
            capture_rank_last_err(r);
          });
          if (!check_rank_ce("DSpark eager LL markov top4z failed")) return -1;

          uint32_t t4_gen = 0u;
          {
            const cudaError_t gce = next_dspark_coll_gen(&t4_gen);
            if (gce != cudaSuccess) {
              return fail_cuda("DSpark eager top4z gate wrap reset failed", gce, DsparkFailKind::AsyncExec);
            }
          }
          {
            DsparkCollGateScope gate_guard(dspark_devs);
            run_r([&](int r) {
              auto& rk = tp_ranks_[r];
              kern::launch_ll8_merge_top4z_4(r, rk.d_top4z_local, peer_top4z_ll8,
                                             top4z_slots[s], top4z_flags[s], rk.d_top4z_global, rk.stream,
                                             d_coll_gate_[r], t4_gen);
              capture_rank_last_err(r);
            });
            if (!resolve_dspark_gate(t4_gen, "DSpark eager top4z merge failed (collective gate aborted)")) return -1;
          }

          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            kern::launch_treespark_step(rk.d_ts_state, rk.d_top4z_global, rk.d_x_norm, rk.markov_embed_dev,
                                        (r == 0) ? rk.conf_proj_w : nullptr,
                                        B, M_budget, Config::kDim, Config::kDsparkMarkovRank, inv_temp,
                                        Config::kEosTokenId, tree_min_log_prob, rk.stream);
            capture_rank_last_err(r);
          });
          if (!check_rank_ce("DSpark eager LL treespark step failed")) return -1;
        }
        cudaSetDevice(tp_ranks_[0].dev);
        kern::launch_treespark_finalize(tp_ranks_[0].d_ts_state, tp_ranks_[0].d_ts_res, M_budget, tree_min_log_prob, tp_ranks_[0].stream);
        rec_rank_ce(0, cudaMemcpyAsync(h_ts_res_pin_, tp_ranks_[0].d_ts_res, sizeof(kern::GpuTreeSparkResult),
                                       cudaMemcpyDeviceToHost, tp_ranks_[0].stream));
        capture_rank_last_err(0);
      } else if (use_top2_ll8) {
        for (int i = 0; i < B; ++i) {
          run_r([&](int r) {
            auto& rk = tp_ranks_[r];
            cudaStream_t sm = rk.stream;
            cudaStream_t aux = rk.aux_stream;
            const float* log_i = rk.d_logits + static_cast<size_t>(i) * V_LOC;
            if (r == 0) {
              rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));
              if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.x_ready_ev, 0));
              if (rank_ce[r] == cudaSuccess) {
                kern::launch_dspark_confidence_dot_indirect(rk.d_x_norm + static_cast<size_t>(i) * Config::kDim,
                                                            rk.d_draft_ids + i, rk.markov_embed_dev, rk.conf_proj_w,
                                                            rk.d_conf_out + i, Config::kDim, Config::kDsparkMarkovRank,
                                                            aux);
              }
            }
            if (rank_ce[r] == cudaSuccess) {
              bool mk_ok = false;
              if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
                mk_ok = kern::launch_dspark_markov_top2_q8p_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                                 rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                                 log_i, rk.d_top2_local + i, nullptr,
                                                                 V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
              } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
                mk_ok = kern::launch_dspark_markov_top2_fp8_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                                 rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                                 log_i, rk.d_top2_local + i, nullptr,
                                                                 V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
              } else {
                mk_ok = kern::launch_dspark_markov_top2_f16_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                                 rk.markov_head_f16,
                                                                 log_i, rk.d_top2_local + i, nullptr,
                                                                 V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
              }
              if (!mk_ok) {
                const cudaError_t lce = cudaGetLastError();
                rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
              }
            }
            capture_rank_last_err(r);
          });
          if (!check_rank_ce("DSpark eager LL markov top2 failed")) return -1;

          uint32_t t2_gen = 0u;
          {
            const cudaError_t gce = next_dspark_coll_gen(&t2_gen);
            if (gce != cudaSuccess) {
              return fail_cuda("DSpark eager top2 gate wrap reset failed", gce, DsparkFailKind::AsyncExec);
            }
          }
          {
            DsparkCollGateScope gate_guard(dspark_devs);
            run_r([&](int r) {
              auto& rk = tp_ranks_[r];
              kern::launch_ll8_merge_top2_4(r, rk.d_top2_local + i, peer_top2_ll8,
                                            top2_slots[i], top2_flags[i],
                                            (r == 0) ? (rk.d_top2_global + i) : nullptr,
                                            rk.d_draft_ids + i + 1, rk.stream, d_coll_gate_[r], t2_gen);
              capture_rank_last_err(r);
            });
            if (!resolve_dspark_gate(t2_gen, "DSpark eager top2 merge failed (collective gate aborted)")) return -1;
          }
        }
        cudaSetDevice(tp_ranks_[0].dev);
        auto& rk0 = tp_ranks_[0];
        rec_rank_ce(0, cudaEventRecord(rk0.kv_ready_ev, rk0.aux_stream));
        if (rank_ce[0] == cudaSuccess) rec_rank_ce(0, cudaStreamWaitEvent(rk0.stream, rk0.kv_ready_ev, 0));
        if (rank_ce[0] == cudaSuccess) {
          rec_rank_ce(0, cudaMemcpyAsync(h_top2_pin_, rk0.d_top2_global, static_cast<size_t>(B) * sizeof(kern::Top2Out),
                                         cudaMemcpyDeviceToHost, rk0.stream));
        }
        if (rank_ce[0] == cudaSuccess) {
          rec_rank_ce(0, cudaMemcpyAsync(h_conf_pin_, rk0.d_conf_out, static_cast<size_t>(B) * sizeof(float),
                                         cudaMemcpyDeviceToHost, rk0.stream));
        }
        capture_rank_last_err(0);
      }
    }
    if (!check_rank_ce("LL16/LL8 draft launch/D2H failed")) return -1;
  } else {
  kv_launched = true;
  auto run_p2p_init = [&]() {
    for (int r = 0; r < 4; ++r) dspark_seed_sm_cb_fail[r] = false;
    run_r([&](int r) {
      auto& rk = tp_ranks_[r];
      cudaStream_t sm = rk.stream;
      const __half* seed_src = main_hidden_devs[r] + static_cast<size_t>(n_seed - seed_take) * (3 * Config::kDim);
      dispatch_linear_quant(rk.main_proj_q8p, seed_src, rk.main_proj_w, rk.main_proj_s, rk.d_tmp, seed_take,
                            Config::kDim, 3 * Config::kDim, sm, dspark_allow_cublas_seed_sm,
                            dspark_allow_cublas_seed_sm ? &dspark_seed_sm_cb_fail[r] : nullptr);
      if (!dspark_seed_sm_cb_fail[r]) {
        kern::launch_rmsnorm_f16(rk.d_tmp, rk.main_norm_w, rk.d_main_x, seed_take, Config::kDim, Config::kRmsNormEps, sm);
        rec_rank_ce(r, cudaMemcpyAsync(rk.d_x_norm, h_emb_pin_, static_cast<size_t>(B) * Config::kDim * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, sm));
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_mhc_expand_init(rk.d_x_norm, rk.d_h4, rk.d_pre_mix, B, Config::kDim, sm);
          kern::launch_dspark_build_idxs(rk.d_idxs, last_pos, Config::kSlidingWindow, B, sm);
        }
      }
      capture_rank_last_err(r);
    });
  };
  run_p2p_init();
  if (!check_rank_ce("TP4 DSpark init launch failed")) return -1;
  {
    const Ds41CublasRuntimeAction sm_act =
        ds41_resolve_tp4_cublas_runtime_failure(dspark_seed_sm_cb_fail, 4, strict_lossless_);
    if (sm_act == Ds41CublasRuntimeAction::FailStrict) {
      drain_dspark_streams_best_effort();
      return fail_cuda("DSpark TP4 P2P strict_lossless cuBLAS main_proj runtime failure",
                       cudaErrorUnknown, DsparkFailKind::PreLaunch);
    }
    if (sm_act == Ds41CublasRuntimeAction::RetryAllNative) {
      dspark_allow_cublas_seed_sm = false;
      if (!sync_all_ranks_and_check("DSpark TP4 P2P main_proj retry sync failed")) return -1;
      run_p2p_init();
      if (!check_rank_ce("TP4 DSpark main_proj native retry failed")) return -1;
    }
  }

  for (int m = 0; m < Config::kNumMtpLayers; ++m) {
    const int buf = m & 1;
    auto run_p2p_attn = [&]() {
      for (int r = 0; r < 4; ++r) dspark_seed_aux_cb_fail[r] = false;
      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        auto& ly = rk.mtp_layers[m];
        cudaStream_t sm = rk.stream;
        cudaStream_t aux = rk.aux_stream;
        rec_rank_ce(r, cudaEventRecord(rk.h4_ready_ev, sm));
        if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.h4_ready_ev, 0));
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_mhc_mix_sinkhorn(rk.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                        rk.d_next_pre, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
          rec_rank_ce(r, cudaEventRecord(rk.mhc_ready_ev, aux));
        }
        if (rank_ce[r] == cudaSuccess) {
          dispatch_linear_quant(ly.wkv_q8p, rk.d_main_x, ly.wkv_w, ly.wkv_s, rk.d_ao, seed_take, Config::kHeadDim,
                                Config::kDim, aux, dspark_allow_cublas_seed_aux,
                                dspark_allow_cublas_seed_aux ? &dspark_seed_aux_cb_fail[r] : nullptr);
        }
        if (rank_ce[r] == cudaSuccess && !dspark_seed_aux_cb_fail[r]) {
          dispatch_kv_rmsnorm_rope_fp8(rk.d_ao, ly.kv_norm, rk.rope_cos, rk.rope_sin, seed_take,
                                       Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                       actual_seed_pos, 1, false, aux);
          kern::launch_window_kv_update(rk.d_ao, ly.win_kv_cache, rk.d_idxs, seed_take, actual_seed_pos,
                                        Config::kSlidingWindow, Config::kHeadDim, aux);

          kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4, rk.d_pre_mix, ly.attn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
          rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));

          __half* d_qr = rk.d_sub;
          __half* d_draft_kv = rk.d_sub + static_cast<size_t>(B) * Config::kQLoraRank;
          if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.x_ready_ev, 0));
          if (rank_ce[r] == cudaSuccess) {
            dispatch_linear_quant(ly.wkv_q8p, rk.d_x_norm, ly.wkv_w, ly.wkv_s, d_draft_kv, B, Config::kHeadDim, Config::kDim, aux);
            dispatch_kv_rmsnorm_rope_fp8(d_draft_kv, ly.kv_norm, rk.rope_cos, rk.rope_sin, B,
                                         Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                         last_pos + 1, 1, false, aux);
            rec_rank_ce(r, cudaEventRecord(rk.kv_ready_ev, aux));
          }
          if (rank_ce[r] == cudaSuccess) {
            dispatch_linear_quant(ly.wq_a_q8p, rk.d_x_norm, ly.wq_a_w, ly.wq_a_s, d_qr, B, Config::kQLoraRank, Config::kDim, sm);
            kern::launch_rmsnorm_f16(d_qr, ly.q_norm, d_qr, B, Config::kQLoraRank, Config::kRmsNormEps, sm);
            dispatch_linear_quant(ly.wq_b_q8p, d_qr, ly.wq_b_w, ly.wq_b_s, rk.d_tmp, B, kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm);
            kern::launch_apply_rope_f16(rk.d_tmp, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                        last_pos + 1, 1, false, sm);
            rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.kv_ready_ev, 0));
          }
          if (rank_ce[r] == cudaSuccess) {
            kern::launch_csa2_sparse_attn_sm70(rk.d_tmp, ly.win_kv_cache, Config::kSlidingWindow, d_draft_kv, B,
                                               ly.attn_sink, rk.d_idxs, rk.d_ao, B, kLocalHeads, Config::kHeadDim,
                                               total_k, 1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
            kern::launch_rope_act_quant_fp8_f16(rk.d_ao, rk.rope_cos, rk.rope_sin, B, kLocalHeads, Config::kHeadDim, Config::kRopeHeadDim,
                                                last_pos + 1, 1, true, sm);
            kern::launch_blockdiag_woa_f16_sm70(rk.d_ao, ly.wo_a_w, rk.d_tmp, B, kLocalGroups, Config::kOLoraRank,
                                                (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm);
            if (m >= 2) {
              for (int k = 0; k < 4; ++k) {
                if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].attn_ar_done_ev[buf], 0));
              }
            }
          }
          if (rank_ce[r] == cudaSuccess) {
            dispatch_linear_quant(ly.wo_b_q8p, rk.d_tmp, ly.wo_b_w, ly.wo_b_s, rk.d_sub_local[buf], B, Config::kDim, kLocalWoK, sm);
            rec_rank_ce(r, cudaEventRecord(rk.attn_ready_ev[buf], sm));
          }
        }
        capture_rank_last_err(r);
      });
    };
    run_p2p_attn();
    if (!check_rank_ce("TP4 DSpark attn launch failed")) return -1;
    {
      const Ds41CublasRuntimeAction aux_act =
          ds41_resolve_tp4_cublas_runtime_failure(dspark_seed_aux_cb_fail, 4, strict_lossless_);
      if (aux_act == Ds41CublasRuntimeAction::FailStrict) {
        drain_dspark_streams_best_effort();
        return fail_cuda("DSpark TP4 P2P strict_lossless cuBLAS seed wkv runtime failure",
                         cudaErrorUnknown, DsparkFailKind::AsyncExec);
      }
      if (aux_act == Ds41CublasRuntimeAction::RetryAllNative) {
        dspark_allow_cublas_seed_aux = false;
        if (!sync_all_ranks_and_check("DSpark TP4 P2P seed wkv retry sync failed")) return -1;
        run_p2p_attn();
        if (!check_rank_ce("TP4 DSpark seed wkv native retry failed")) return -1;
      }
    }

    for (int r = 0; r < 4; ++r) dspark_router_cb_fail[r] = false;
    run_r([&](int r) {
      auto& rk = tp_ranks_[r];
      auto& ly = rk.mtp_layers[m];
      cudaStream_t sm = rk.stream;
      cudaStream_t aux = rk.aux_stream;
      for (int k = 0; k < 4; ++k) {
        if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].attn_ready_ev[buf], 0));
      }
      if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.mhc_ready_ev, 0));
      if (rank_ce[r] == cudaSuccess) {
        kern::launch_p2p_allreduce_f16_4_mhc_post(tp_ranks_[0].d_sub_local[buf], tp_ranks_[1].d_sub_local[buf],
                                                  tp_ranks_[2].d_sub_local[buf], tp_ranks_[3].d_sub_local[buf],
                                                  rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm);
        rec_rank_ce(r, cudaEventRecord(rk.attn_ar_done_ev[buf], sm));
      }
      // Codex R14 P1-1: Use local post-AR1 aliases (d_h4_alt / d_next_pre) inside the worker and defer
      // pointer swaps until AFTER check_rank_ce() confirms ALL 4 ranks succeeded!
      if (rank_ce[r] == cudaSuccess) {
        kern::launch_mhc_pre_rmsnorm_f16(rk.d_h4_alt, rk.d_next_pre, ly.ffn_norm, rk.d_x_norm, B, Config::kDim, Config::kRmsNormEps, sm);
        rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));
      }
      if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(aux, rk.x_ready_ev, 0));
      if (rank_ce[r] == cudaSuccess) {
        kern::launch_moe_router_sm70(rk.d_x_norm, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                     rk.d_router_idx, rk.d_router_w, rk.d_mhc_scratch, B, Config::kDim,
                                     Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                     Config::kRoutedScalingFactor, aux, dspark_allow_cublas_router,
                                     dspark_allow_cublas_router ? &dspark_router_cb_fail[r] : nullptr);
        rec_rank_ce(r, cudaEventRecord(rk.router_ready_ev, aux));
      }
      if (rank_ce[r] == cudaSuccess) {
        kern::launch_mhc_mix_sinkhorn(rk.d_h4_alt, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                      rk.d_pre_mix, rk.d_post, rk.d_comb, rk.d_mhc_scratch, B, Config::kDim, aux);
        rec_rank_ce(r, cudaEventRecord(rk.mhc_ready_ev, aux));
      }
      if (rank_ce[r] == cudaSuccess) {
        dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, rk.d_x_norm, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                            rk.d_sm, rk.d_sg, rk.d_su, B, kLocalShInter, Config::kDim,
                                            Config::kSwigluLimit, sm);
        if (m >= 2) {
          for (int k = 0; k < 4; ++k) {
            if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].ffn_ar_done_ev[buf], 0));
          }
        }
      }
      if (rank_ce[r] == cudaSuccess) {
        dispatch_linear_quant_to_f32(ly.sh_w2_q8p, rk.d_sm, ly.sh_w2_w, ly.sh_w2_s, rk.d_y_accum_buf[buf], B, Config::kDim, kLocalShInter, sm);
        rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.router_ready_ev, 0));
      }
      if (rank_ce[r] == cudaSuccess && !dspark_router_cb_fail[r]) {
        if (rk.all_vram_gpu_moe) {
          if (!kern::launch_dspark_moe_gpu_sm70(
                  rk.d_x_norm, rk.d_router_idx, rk.d_router_w, rk.d_expert_ptrs[m], Config::kDsparkRoutedExperts,
                  B, Config::kDsparkExpertsPerTok, rk.uniform_vram_dtype, rk.d_y_accum_buf[buf], rk.d_gpu_scratch_inter,
                  static_cast<kern::HotExpertTask*>(rk.d_gpu_tasks), rk.d_gpu_tok_ids, rk.d_gpu_tok_wts,
                  Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, strict_lossless_)) {
            const cudaError_t lce = cudaGetLastError();
            rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
          }
        } else {
          int32_t h_ridx[Config::kMaxDsparkBlock * Config::kDsparkExpertsPerTok];
          float h_rw[Config::kMaxDsparkBlock * Config::kDsparkExpertsPerTok];
          const size_t nr = static_cast<size_t>(B) * Config::kDsparkExpertsPerTok;
          cudaError_t rce = cudaMemcpyAsync(h_ridx, rk.d_router_idx, nr * sizeof(int32_t), cudaMemcpyDeviceToHost, sm);
          if (rce == cudaSuccess) rce = cudaMemcpyAsync(h_rw, rk.d_router_w, nr * sizeof(float), cudaMemcpyDeviceToHost, sm);
          if (rce == cudaSuccess) rce = cudaStreamSynchronize(sm);
          if (rce != cudaSuccess) {
            rec_rank_ce(r, rce);
          } else {
            rk.expert_pool.dispatch_layer_moe(Config::kNumLayers + m, rk.d_x_norm, h_ridx, h_rw,
                                              B, Config::kDsparkExpertsPerTok, rk.d_y_accum_buf[buf], sm);
            if (rk.expert_pool.has_error()) rec_rank_ce(r, rk.expert_pool.last_error());
          }
        }
      }
      if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaEventRecord(rk.ffn_ready_ev[buf], sm));
      capture_rank_last_err(r);
    });
    if (!check_rank_ce("TP4 DSpark MoE dispatch failed")) return -1;
    for (int r = 0; r < 4; ++r) {
      std::swap(tp_ranks_[r].d_h4, tp_ranks_[r].d_h4_alt);
      std::swap(tp_ranks_[r].d_pre_mix, tp_ranks_[r].d_next_pre);
    }
    {
      // Codex R11 P0-1 + R14 P1-1: Handle runtime cuBLAS router failure unanimously across all 4 P2P ranks!
      const Ds41CublasRuntimeAction r_act =
          ds41_resolve_tp4_cublas_runtime_failure(dspark_router_cb_fail, 4, strict_lossless_);
      if (r_act == Ds41CublasRuntimeAction::FailStrict) {
        drain_dspark_streams_best_effort();
        return fail_cuda("DSpark TP4 P2P strict_lossless cuBLAS router runtime failure",
                         cudaErrorUnknown, DsparkFailKind::AsyncExec);
      }
      if (r_act == Ds41CublasRuntimeAction::RetryAllNative) {
        dspark_allow_cublas_router = false;
        if (!sync_all_ranks_and_check("DSpark TP4 P2P router retry sync failed")) return -1;
        run_r([&](int r) {
          auto& rk = tp_ranks_[r];
          auto& ly = rk.mtp_layers[m];
          cudaStream_t sm = rk.stream;
          cudaStream_t aux = rk.aux_stream;
          kern::launch_moe_router_sm70(rk.d_x_norm, ly.gate_w, ly.gate_bias, nullptr, nullptr,
                                       rk.d_router_idx, rk.d_router_w, rk.d_mhc_scratch, B, Config::kDim,
                                       Config::kDsparkRoutedExperts, Config::kDsparkExpertsPerTok,
                                       Config::kRoutedScalingFactor, aux, /*allow_cublas=*/false, nullptr);
          rec_rank_ce(r, cudaEventRecord(rk.router_ready_ev, aux));
          if (rank_ce[r] == cudaSuccess) {
            dispatch_linear_quant_to_f32(ly.sh_w2_q8p, rk.d_sm, ly.sh_w2_w, ly.sh_w2_s, rk.d_y_accum_buf[buf], B, Config::kDim, kLocalShInter, sm);
            rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.router_ready_ev, 0));
          }
          if (rank_ce[r] == cudaSuccess) {
            if (rk.all_vram_gpu_moe) {
              if (!kern::launch_dspark_moe_gpu_sm70(
                      rk.d_x_norm, rk.d_router_idx, rk.d_router_w, rk.d_expert_ptrs[m], Config::kDsparkRoutedExperts,
                      B, Config::kDsparkExpertsPerTok, rk.uniform_vram_dtype, rk.d_y_accum_buf[buf], rk.d_gpu_scratch_inter,
                      static_cast<kern::HotExpertTask*>(rk.d_gpu_tasks), rk.d_gpu_tok_ids, rk.d_gpu_tok_wts,
                      Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, strict_lossless_)) {
                const cudaError_t lce = cudaGetLastError();
                rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
              }
            } else {
              int32_t h_ridx[Config::kMaxDsparkBlock * Config::kDsparkExpertsPerTok];
              float h_rw[Config::kMaxDsparkBlock * Config::kDsparkExpertsPerTok];
              const size_t nr = static_cast<size_t>(B) * Config::kDsparkExpertsPerTok;
              cudaError_t rce = cudaMemcpyAsync(h_ridx, rk.d_router_idx, nr * sizeof(int32_t), cudaMemcpyDeviceToHost, sm);
              if (rce == cudaSuccess) rce = cudaMemcpyAsync(h_rw, rk.d_router_w, nr * sizeof(float), cudaMemcpyDeviceToHost, sm);
              if (rce == cudaSuccess) rce = cudaStreamSynchronize(sm);
              if (rce != cudaSuccess) {
                rec_rank_ce(r, rce);
              } else {
                rk.expert_pool.dispatch_layer_moe(Config::kNumLayers + m, rk.d_x_norm, h_ridx, h_rw,
                                                  B, Config::kDsparkExpertsPerTok, rk.d_y_accum_buf[buf], sm);
                if (rk.expert_pool.has_error()) rec_rank_ce(r, rk.expert_pool.last_error());
              }
            }
          }
          if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaEventRecord(rk.ffn_ready_ev[buf], sm));
          capture_rank_last_err(r);
        });
        if (!check_rank_ce("TP4 DSpark MoE native router retry failed")) return -1;
      }
    }

    run_r([&](int r) {
      auto& rk = tp_ranks_[r];
      cudaStream_t sm = rk.stream;
      for (int k = 0; k < 4; ++k) {
        if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].ffn_ready_ev[buf], 0));
      }
      if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, rk.mhc_ready_ev, 0));
      if (rank_ce[r] == cudaSuccess) {
        kern::launch_p2p_allreduce_f32_4_mhc_post(tp_ranks_[0].d_y_accum_buf[buf], tp_ranks_[1].d_y_accum_buf[buf],
                                                  tp_ranks_[2].d_y_accum_buf[buf], tp_ranks_[3].d_y_accum_buf[buf],
                                                  rk.d_h4, rk.d_post, rk.d_comb, rk.d_h4_alt, B, Config::kDim, sm);
        rec_rank_ce(r, cudaEventRecord(rk.ffn_ar_done_ev[buf], sm));
      }
      capture_rank_last_err(r);
    });
    if (!check_rank_ce("TP4 DSpark FFN AR launch failed")) return -1;
    // Codex R14 P1-1: Commit pointer swaps strictly AFTER ALL 4 ranks' P2P FFN AR launch checks succeed!
    for (int r = 0; r < 4; ++r) {
      std::swap(tp_ranks_[r].d_h4, tp_ranks_[r].d_h4_alt);
      std::swap(tp_ranks_[r].d_pre_mix, tp_ranks_[r].d_next_pre);
    }
  }

  run_r([&](int r) {
    auto& rk = tp_ranks_[r];
    cudaStream_t sm = rk.stream;
    kern::launch_mhc_pre(rk.d_h4, rk.d_pre_mix, rk.d_x_norm, B, Config::kDim, sm);
    kern::launch_rmsnorm_f16(rk.d_x_norm, rk.out_norm_w, rk.d_sub, B, Config::kDim, Config::kRmsNormEps, sm);
    if (rk.lm_head_fp8_w && rk.lm_head_fp8_s) {
      kern::launch_linear_fp8_to_f32_sm70(rk.d_sub, rk.lm_head_fp8_w, rk.lm_head_fp8_s, rk.d_logits, B, V_LOC, Config::kDim, sm);
    } else {
      kern::launch_linear_f16_to_f32_sm70(rk.d_sub, rk.lm_head_f16, rk.d_logits, B, V_LOC, Config::kDim, sm);
    }
    if (!do_treespark) {
      const cudaError_t mce = cudaMemcpyAsync(rk.d_draft_ids, h_draft_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, sm);
      if (mce != cudaSuccess && rank_ce[r] == cudaSuccess) rank_ce[r] = mce;
    }
    capture_rank_last_err(r);
  });
  if (!check_rank_ce("TP4 DSpark lm_head launch failed")) return -1;
  }

  if (do_treespark) {
    if (!use_top4z_ll8) {
      run_r([&](int r) {
        kern::launch_treespark_init(tp_ranks_[r].d_ts_state, last_token_id, tp_ranks_[r].stream);
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("TP4 TreeSpark init launch failed")) return -1;
      for (int s = 0; s < n_expand; ++s) {
        run_r([&](int r) {
          auto& rk = tp_ranks_[r];
          cudaStream_t sm = rk.stream;
          bool mk_ok = false;
          if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
            mk_ok = kern::launch_dspark_markov_top4z_q8p_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
            mk_ok = kern::launch_dspark_markov_top4z_fp8_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          } else {
            mk_ok = kern::launch_dspark_markov_top4z_f16_sm70(rk.d_ts_state, rk.markov_embed_dev,
                                                              rk.markov_head_f16,
                                                              rk.d_logits, rk.d_top4z_local,
                                                              V_LOC, Config::kDsparkMarkovRank, inv_temp, sm, r * V_LOC);
          }
          if (!mk_ok) {
            const cudaError_t lce = cudaGetLastError();
            rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
          } else {
            rec_rank_ce(r, cudaEventRecord(rk.top4z_ready_ev[s], sm));
          }
          capture_rank_last_err(r);
        });
        if (!check_rank_ce("TP4 Markov top4z scratch alloc failed")) return -1;
        run_r([&](int r) {
          auto& rk = tp_ranks_[r];
          cudaStream_t sm = rk.stream;
          for (int k = 0; k < 4; ++k) {
            if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].top4z_ready_ev[s], 0));
          }
          if (rank_ce[r] == cudaSuccess) {
            kern::launch_p2p_merge_top4z_4(tp_ranks_[0].d_top4z_local, tp_ranks_[1].d_top4z_local,
                                           tp_ranks_[2].d_top4z_local, tp_ranks_[3].d_top4z_local,
                                           rk.d_top4z_global, sm);
            kern::launch_treespark_step(rk.d_ts_state, rk.d_top4z_global, rk.d_x_norm, rk.markov_embed_dev,
                                        (r == 0) ? rk.conf_proj_w : nullptr,
                                        B, M_budget, Config::kDim, Config::kDsparkMarkovRank, inv_temp,
                                        Config::kEosTokenId, tree_min_log_prob, sm);
          }
          capture_rank_last_err(r);
        });
        if (!check_rank_ce("TP4 TreeSpark step launch failed")) return -1;
      }
      cudaSetDevice(tp_ranks_[0].dev);
      kern::launch_treespark_finalize(tp_ranks_[0].d_ts_state, tp_ranks_[0].d_ts_res, M_budget, tree_min_log_prob, tp_ranks_[0].stream);
      const cudaError_t ce0 = cudaMemcpyAsync(h_ts_res_pin_, tp_ranks_[0].d_ts_res, sizeof(kern::GpuTreeSparkResult),
                                              cudaMemcpyDeviceToHost, tp_ranks_[0].stream);
      if (ce0 != cudaSuccess) return fail_cuda("TreeSpark P2P D2H failed", ce0);
    }
    if (!sync_all_ranks_and_check("TreeSpark stream sync/rank error")) return -1;
    const int res_m = std::clamp(h_ts_res_pin_->M, 1, Config::kMaxSpecWindow);
    out_tree->M = res_m;
    for (int i = 0; i < res_m; ++i) {
      out_tree->tok[i] = h_ts_res_pin_->tok[i];
      out_tree->parent[i] = h_ts_res_pin_->parent[i];
    }
    out_tree->finalize_masks();
    static const bool ts_dbg = (std::getenv("VXDS_TREE_DEBUG") != nullptr && std::atoi(std::getenv("VXDS_TREE_DEBUG")) != 0);
    if (ts_dbg) {
      std::fprintf(stderr, "[ts-draft] seed=%d B=%d M_budget=%d res_m=%d is_tree=%d:", last_token_id, B, M_budget, res_m, out_tree->is_tree ? 1 : 0);
      for (int i = 0; i < res_m; ++i) {
        std::fprintf(stderr, " %d(p=%d,d=%d)=%d", i, static_cast<int>(out_tree->parent[i]), static_cast<int>(out_tree->depth[i]), out_tree->tok[i]);
      }
      std::fprintf(stderr, "\n");
    }
    if (out_conf) {
      for (int i = 0; i < B; ++i) out_conf[i] = h_ts_res_pin_->conf[i];
    }
    return res_m - 1;
  }

  if (samp.temperature > 0.0f) {
    // Wave A.2: Zero-Sync GPU Top-32 Nucleus Sampler for VXDS_TREE_SPEC=0 at T > 0.0f (0 D2H loops!)
    for (int i = 0; i < B; ++i) {
      const uint64_t seed_i = samp.seed ^ (static_cast<uint64_t>(last_pos + 1 + i) * 0x9e3779b185ebca87ULL);
      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        cudaStream_t sm = rk.stream;
        const float* log_i = rk.d_logits + static_cast<size_t>(i) * V_LOC;
        if (r == 0) {
          rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));
          if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(rk.aux_stream, rk.x_ready_ev, 0));
          if (rank_ce[r] == cudaSuccess) {
            kern::launch_dspark_confidence_dot_indirect(rk.d_x_norm + static_cast<size_t>(i) * Config::kDim,
                                                        rk.d_draft_ids + i, rk.markov_embed_dev, rk.conf_proj_w,
                                                        rk.d_conf_out + i, Config::kDim, Config::kDsparkMarkovRank,
                                                        rk.aux_stream);
          }
        }
        if (rank_ce[r] == cudaSuccess) {
          bool mk_ok = false;
          if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
            mk_ok = kern::launch_dspark_markov_top32_q8p_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                              rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                              log_i, rk.d_top32_local + i,
                                                              V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
            mk_ok = kern::launch_dspark_markov_top32_fp8_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                              rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                              log_i, rk.d_top32_local + i,
                                                              V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          } else {
            mk_ok = kern::launch_dspark_markov_top32_f16_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                              rk.markov_head_f16,
                                                              log_i, rk.d_top32_local + i,
                                                              V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          }
          if (!mk_ok) {
            const cudaError_t lce = cudaGetLastError();
            rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
          } else {
            rec_rank_ce(r, cudaEventRecord(rk.markov_ready_ev[i], sm));
          }
        }
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("TP4 Markov top32 scratch alloc failed")) return -1;
      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        cudaStream_t sm = rk.stream;
        for (int k = 0; k < 4; ++k) {
          if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].markov_ready_ev[i], 0));
        }
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_p2p_merge_sample_top32_4(tp_ranks_[0].d_top32_local + i, tp_ranks_[1].d_top32_local + i,
                                                tp_ranks_[2].d_top32_local + i, tp_ranks_[3].d_top32_local + i,
                                                rk.d_draft_ids + i + 1, samp.temperature, samp.top_p, seed_i, sm);
        }
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("TP4 Top-32 merge launch failed")) return -1;
    }
    cudaSetDevice(tp_ranks_[0].dev);
    cudaError_t ce0 = cudaEventRecord(tp_ranks_[0].kv_ready_ev, tp_ranks_[0].aux_stream);
    if (ce0 == cudaSuccess) ce0 = cudaStreamWaitEvent(tp_ranks_[0].stream, tp_ranks_[0].kv_ready_ev, 0);
    if (ce0 == cudaSuccess) {
      ce0 = cudaMemcpyAsync(h_draft_pin_ + 1, tp_ranks_[0].d_draft_ids + 1,
                            static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, tp_ranks_[0].stream);
    }
    if (ce0 == cudaSuccess) {
      ce0 = cudaMemcpyAsync(h_conf_pin_, tp_ranks_[0].d_conf_out, static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyDeviceToHost, tp_ranks_[0].stream);
    }
    const cudaError_t lce0 = cudaGetLastError();
    if (ce0 == cudaSuccess) ce0 = lce0;
    if (ce0 != cudaSuccess) return fail_cuda("Top-32 sampling D2H failed", ce0);
    if (!sync_all_ranks_and_check("Top-32 sampling stream sync/rank error")) return -1;
    int32_t lin[Config::kMaxSpecWindow];
    lin[0] = last_token_id;
    int len = 1;
    for (int i = 0; i < B && len < Config::kMaxSpecWindow; ++i) {
      lin[len++] = h_draft_pin_[i + 1];
      if (out_conf) out_conf[i] = h_conf_pin_[i];
      if (h_draft_pin_[i + 1] == Config::kEosTokenId) break;
    }
    out_tree->init_linear(lin, len);
    return len - 1;
  }

  if (use_top2_ll8) {
    if (!sync_all_ranks_and_check("LL8 Top-2 stream sync/rank error")) return -1;
  } else {
    for (int i = 0; i < B; ++i) {
      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        cudaStream_t sm = rk.stream;
        const float* log_i = rk.d_logits + static_cast<size_t>(i) * V_LOC;
        if (r == 0) {
          rec_rank_ce(r, cudaEventRecord(rk.x_ready_ev, sm));
          if (rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(rk.aux_stream, rk.x_ready_ev, 0));
          if (rank_ce[r] == cudaSuccess) {
            kern::launch_dspark_confidence_dot_indirect(rk.d_x_norm + static_cast<size_t>(i) * Config::kDim,
                                                        rk.d_draft_ids + i, rk.markov_embed_dev, rk.conf_proj_w,
                                                        rk.d_conf_out + i, Config::kDim, Config::kDsparkMarkovRank,
                                                        rk.aux_stream);
          }
        }
        if (rank_ce[r] == cudaSuccess) {
          bool mk_ok = false;
          if (rk.markov_head_q8p_w && rk.markov_head_q8p_s) {
            mk_ok = kern::launch_dspark_markov_top2_q8p_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                             rk.markov_head_q8p_w, rk.markov_head_q8p_s,
                                                             log_i, rk.d_top2_local + i, nullptr,
                                                             V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          } else if (rk.markov_head_fp8_w && rk.markov_head_fp8_s) {
            mk_ok = kern::launch_dspark_markov_top2_fp8_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                             rk.markov_head_fp8_w, rk.markov_head_fp8_s,
                                                             log_i, rk.d_top2_local + i, nullptr,
                                                             V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          } else {
            mk_ok = kern::launch_dspark_markov_top2_f16_sm70(rk.d_draft_ids + i, rk.markov_embed_dev,
                                                             rk.markov_head_f16,
                                                             log_i, rk.d_top2_local + i, nullptr,
                                                             V_LOC, Config::kDsparkMarkovRank, sm, r * V_LOC);
          }
          if (!mk_ok) {
            const cudaError_t lce = cudaGetLastError();
            rec_rank_ce(r, (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation);
          } else {
            rec_rank_ce(r, cudaEventRecord(rk.markov_ready_ev[i], sm));
          }
        }
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("TP4 Markov top2 scratch alloc failed")) return -1;
      run_r([&](int r) {
        auto& rk = tp_ranks_[r];
        cudaStream_t sm = rk.stream;
        for (int k = 0; k < 4; ++k) {
          if (k != r && rank_ce[r] == cudaSuccess) rec_rank_ce(r, cudaStreamWaitEvent(sm, tp_ranks_[k].markov_ready_ev[i], 0));
        }
        if (rank_ce[r] == cudaSuccess) {
          kern::launch_p2p_merge_top2_4(tp_ranks_[0].d_top2_local + i, tp_ranks_[1].d_top2_local + i,
                                        tp_ranks_[2].d_top2_local + i, tp_ranks_[3].d_top2_local + i,
                                        (r == 0) ? (rk.d_top2_global + i) : nullptr,
                                        rk.d_draft_ids + i + 1, sm);
        }
        capture_rank_last_err(r);
      });
      if (!check_rank_ce("TP4 Top-2 merge launch failed")) return -1;
    }
    cudaSetDevice(tp_ranks_[0].dev);
    cudaError_t ce0 = cudaEventRecord(tp_ranks_[0].kv_ready_ev, tp_ranks_[0].aux_stream);
    if (ce0 == cudaSuccess) ce0 = cudaStreamWaitEvent(tp_ranks_[0].stream, tp_ranks_[0].kv_ready_ev, 0);
    if (ce0 == cudaSuccess) {
      ce0 = cudaMemcpyAsync(h_top2_pin_, tp_ranks_[0].d_top2_global, static_cast<size_t>(B) * sizeof(kern::Top2Out),
                            cudaMemcpyDeviceToHost, tp_ranks_[0].stream);
    }
    if (ce0 == cudaSuccess) {
      ce0 = cudaMemcpyAsync(h_conf_pin_, tp_ranks_[0].d_conf_out, static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyDeviceToHost, tp_ranks_[0].stream);
    }
    const cudaError_t lce0 = cudaGetLastError();
    if (ce0 == cudaSuccess) ce0 = lce0;
    if (ce0 != cudaSuccess) return fail_cuda("Top-2 D2H failed", ce0);
    if (!sync_all_ranks_and_check("Top-2 stream sync/rank error")) return -1;
  }
  if (out_conf) {
    for (int i = 0; i < B; ++i) out_conf[i] = h_conf_pin_[i];
  }

  int32_t lin[Config::kMaxSpecWindow];
  lin[0] = last_token_id;
  int len = 1;
  for (int i = 0; i < B && len < Config::kMaxSpecWindow; ++i) {
    lin[len++] = h_top2_pin_[i].id1;
    if (h_top2_pin_[i].id1 == Config::kEosTokenId) break;
  }
  out_tree->init_linear(lin, len);
  return len - 1;
}

// =================================================================================================
// Ds41StagePipeline
// =================================================================================================

struct Ds41StagePipeline::EngramPrefetchPool {
  static constexpr int kWorkers = 4;

  EngramPrefetchPool() {
    spin_us_ = parse_pool_spin_us(50000);
    pick_dynamic_helper_cores(kWorkers, /*upper_half=*/false, eng_cores_);
    workers_.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      workers_.emplace_back([this, w]() { loop(w); });
    }
  }

  ~EngramPrefetchPool() {
    stop_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  void start(const EngramHostRuntime* rt, const int64_t* hashes, int seqlen,
             uint16_t* dst0, uint16_t* dst1) {
    rt_ = rt;
    hashes_ = hashes;
    seqlen_ = seqlen;
    dst_[0] = dst0;
    dst_[1] = dst1;
    done_cnt_[0].store(0, std::memory_order_relaxed);
    done_cnt_[1].store(0, std::memory_order_relaxed);
    layer_done_[0].store(false, std::memory_order_relaxed);
    layer_done_[1].store(false, std::memory_order_relaxed);
    const uint64_t ng = gen_.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      (void)ng;
      cv_.notify_all();
    }
  }

  void wait_layer(int li) {
    if (layer_done_[li].load(std::memory_order_acquire)) return;
    if (spin_us_ > 0) {
      int it = 0;
      std::chrono::steady_clock::time_point t0{};
      bool t0_set = false;
      while (!layer_done_[li].load(std::memory_order_acquire)) {
        host_cpu_pause();
        ++it;
        if (!t0_set) {
          if (it == 64) {
            t0 = std::chrono::steady_clock::now();
            t0_set = true;
          }
        } else if ((it & 255) == 0) {
          if (std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count() >= spin_us_) {
            break;
          }
        }
      }
    }
    if (!layer_done_[li].load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lk(done_mu_);
      wait_sleeping_.fetch_add(1, std::memory_order_seq_cst);
      done_cv_.wait(lk, [&]() { return layer_done_[li].load(std::memory_order_seq_cst); });
      wait_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
    }
  }

 private:
  void loop(int wid) {
#ifdef __linux__
    helper_cpu_topology().pin_current_thread(eng_cores_[wid & 3]);
#endif
    uint64_t my_gen = 0;
    while (true) {
      uint64_t cur = gen_.load(std::memory_order_acquire);
      if (cur == my_gen && !stop_.load(std::memory_order_acquire)) {
        if (spin_us_ > 0) {
          int it = 0;
          std::chrono::steady_clock::time_point t_idle{};
          bool t0_set = false;
          while ((cur = gen_.load(std::memory_order_acquire)) == my_gen &&
                 !stop_.load(std::memory_order_relaxed)) {
            host_cpu_pause();
            ++it;
            if (!t0_set) {
              if (it == 64) {
                t_idle = std::chrono::steady_clock::now();
                t0_set = true;
              }
            } else if ((it & 255) == 0) {
              if (std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t_idle)
                      .count() >= spin_us_) {
                break;
              }
            }
          }
        }
        if (cur == my_gen && !stop_.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu_);
          sleeping_.fetch_add(1, std::memory_order_seq_cst);
          cv_.wait(lk, [&]() {
            return stop_.load(std::memory_order_seq_cst) || gen_.load(std::memory_order_seq_cst) != my_gen;
          });
          sleeping_.fetch_sub(1, std::memory_order_seq_cst);
          cur = gen_.load(std::memory_order_acquire);
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_gen = cur;
      const EngramHostRuntime* rt = rt_;
      const int64_t* hashes = hashes_;
      const int seqlen = seqlen_;
      uint16_t* d0 = dst_[0];
      uint16_t* d1 = dst_[1];
      const int t0 = (wid * seqlen) / kWorkers;
      const int t1 = ((wid + 1) * seqlen) / kWorkers;
      if (d0 && t0 < t1) rt->gather_dequant_f16_range(0, hashes, t0, t1, d0);
      if (done_cnt_[0].fetch_add(1, std::memory_order_acq_rel) + 1 == kWorkers) {
        layer_done_[0].store(true, std::memory_order_seq_cst);
        if (wait_sleeping_.load(std::memory_order_seq_cst) > 0) {
          std::lock_guard<std::mutex> dlk(done_mu_);
          done_cv_.notify_all();
        }
      }
      if (d1 && t0 < t1) rt->gather_dequant_f16_range(1, hashes, t0, t1, d1);
      if (done_cnt_[1].fetch_add(1, std::memory_order_acq_rel) + 1 == kWorkers) {
        layer_done_[1].store(true, std::memory_order_seq_cst);
        if (wait_sleeping_.load(std::memory_order_seq_cst) > 0) {
          std::lock_guard<std::mutex> dlk(done_mu_);
          done_cv_.notify_all();
        }
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::atomic<bool> stop_ {false};
  alignas(64) std::atomic<uint64_t> gen_ {0};
  alignas(64) std::atomic<int> sleeping_ {0};
  alignas(64) std::atomic<int> wait_sleeping_ {0};
  int spin_us_ = 50000;
  int eng_cores_[4] = {-1, -1, -1, -1};
  const EngramHostRuntime* rt_ = nullptr;
  const int64_t* hashes_ = nullptr;
  int seqlen_ = 0;
  uint16_t* dst_[2] = {nullptr, nullptr};
  std::atomic<int> done_cnt_[2] {{0}, {0}};
  std::atomic<bool> layer_done_[2] {{true}, {true}};
};

// Persistent 1-thread asynchronous CPU cold-MoE dispatcher (~1 us wake latency, ZERO per-layer mutex/futex!)
struct Ds41StagePipeline::CpuDispatchThread {
  static inline void cpu_pause() { host_cpu_pause(); }

  CpuDispatchThread() {
    spin_us_ = parse_pool_spin_us(50000);
    worker_ = std::thread([this]() { loop(); });
  }

  ~CpuDispatchThread() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
      disp_.epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

  template <typename Fn>
  void launch(Fn& fn) {
    using FnT = std::remove_reference_t<Fn>;
    last_ok_ = true;
    last_err_.clear();
    disp_.ctx = const_cast<void*>(static_cast<const void*>(&fn));
    disp_.thunk = [](void* p, std::string* err_out) -> bool { return (*static_cast<FnT*>(p))(err_out); };
    const uint64_t next_ep = disp_.epoch.load(std::memory_order_relaxed) + 1;
    launched_ep_ = next_ep;
    disp_.epoch.store(next_ep, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_one();
    }
  }

  bool wait(std::string* err = nullptr) {
    const uint64_t target = launched_ep_;
    if (done_ep_.load(std::memory_order_acquire) != target) {
      if (spin_us_ > 0) {
        int it = 0;
        std::chrono::steady_clock::time_point t0{};
        bool t0_set = false;
        while (done_ep_.load(std::memory_order_acquire) != target) {
          cpu_pause();
          ++it;
          if (!t0_set) {
            if (it == 64) {
              t0 = std::chrono::steady_clock::now();
              t0_set = true;
            }
          } else if ((it & 255) == 0) {
            if (std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count() >= spin_us_) {
              break;
            }
          }
        }
      }
      if (done_ep_.load(std::memory_order_acquire) != target) {
        std::unique_lock<std::mutex> lk(done_mu_);
        wait_sleeping_.fetch_add(1, std::memory_order_seq_cst);
        done_cv_.wait(lk, [&]() { return done_ep_.load(std::memory_order_seq_cst) == target; });
        wait_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
      }
    }
    if (!last_ok_) {
      if (err) *err = last_err_.empty() ? "Async host MoE/RemoteAux dispatch failed" : last_err_;
      return false;
    }
    return true;
  }

 private:
  struct alignas(64) DispatchLine {
    std::atomic<uint64_t> epoch{0};
    bool (*thunk)(void*, std::string*) = nullptr;
    void* ctx = nullptr;
  };

  void loop() {
    uint64_t my_ep = 0;
    while (true) {
      uint64_t cur = disp_.epoch.load(std::memory_order_acquire);
      if (cur == my_ep && !stop_.load(std::memory_order_acquire)) {
        if (spin_us_ > 0) {
          int it = 0;
          std::chrono::steady_clock::time_point t0{};
          bool t0_set = false;
          while ((cur = disp_.epoch.load(std::memory_order_acquire)) == my_ep &&
                 !stop_.load(std::memory_order_relaxed)) {
            cpu_pause();
            ++it;
            if (!t0_set) {
              if (it == 64) {
                t0 = std::chrono::steady_clock::now();
                t0_set = true;
              }
            } else if ((it & 255) == 0) {
              if (std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count() >= spin_us_) {
                break;
              }
            }
          }
        }
        if (cur == my_ep && !stop_.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu_);
          sleeping_.fetch_add(1, std::memory_order_seq_cst);
          cv_.wait(lk, [&]() {
            return stop_.load(std::memory_order_seq_cst) ||
                   disp_.epoch.load(std::memory_order_seq_cst) != my_ep;
          });
          sleeping_.fetch_sub(1, std::memory_order_seq_cst);
          cur = disp_.epoch.load(std::memory_order_acquire);
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      my_ep = cur;
      std::string work_err;
      bool ok = false;
      try {
        ok = disp_.thunk(disp_.ctx, &work_err);
      } catch (const std::exception& ex) {
        ok = false;
        work_err = std::string("CpuDispatchThread exception: ") + ex.what();
      } catch (...) {
        ok = false;
        work_err = "CpuDispatchThread unknown exception";
      }
      last_ok_ = ok;
      last_err_ = std::move(work_err);
      done_ep_.store(my_ep, std::memory_order_seq_cst);
      if (wait_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> dlk(done_mu_);
        done_cv_.notify_one();
      }
    }
  }

  int spin_us_ = 50000;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<int> sleeping_{0};
  alignas(64) std::atomic<int> wait_sleeping_{0};
  DispatchLine disp_;
  alignas(64) std::atomic<uint64_t> done_ep_{0};
  uint64_t launched_ep_ = 0;
  bool last_ok_ = true;
  std::string last_err_;
};

namespace {

inline bool tail_skip_renorm_enabled() {
  return get_runtime_tail_skip_renorm();
}

// Unified DeepSeek-V4.1 host routing policy filter:
//   1) B-9 far-context prefill top-k pruning (VoltaXceed-DS pf_router_far_kernel):
//      for prefill positions `start_pos + m < prompt_end_pos - pf_far_near`, keep top `pf_far_topk`
//      of the 6 routed experts (by descending weight, tie -> lower expert id), renormalize kept weights
//      to sum == kRoutedScalingFactor (1.5), and mark dropped slots idx=-1, w=0.
//   2) Dynamic routing gate threshold `route_tau` (VoltaXceed-DS rt_dyn_drop):
//      drop slots with w[k] < route_tau * sum(w), always preserving the highest-weight slot (lowest index on tie),
//      no renormalization.
inline void apply_ds41_routing_policies(int32_t* indices, float* weights, int M, int topk,
                                        int start_pos, int prompt_end_pos,
                                        int pf_far_topk, int pf_far_near, float route_tau) {
  const bool do_b9 = (M > 0) && (pf_far_topk > 0) && (pf_far_topk < topk) &&
                     (prompt_end_pos > 0);
  const bool do_tau = (route_tau > 0.0f && route_tau < 1.0f);
  if (!do_b9 && !do_tau) return;

  const int far_end = do_b9 ? std::max(0, prompt_end_pos - std::max(0, pf_far_near)) : 0;
  for (int m = 0; m < M; ++m) {
    int32_t* idx = indices + static_cast<size_t>(m) * topk;
    float* wt = weights + static_cast<size_t>(m) * topk;

    if (do_b9 && (start_pos + m) < far_end) {
      int order[Config::kNumExpertsPerTok];
      for (int k = 0; k < topk; ++k) order[k] = k;
      for (int a = 1; a < topk; ++a) {
        for (int b = a; b > 0; --b) {
          const int x = order[b], y = order[b - 1];
          const bool better = (wt[x] > wt[y]) || (wt[x] == wt[y] && idx[x] < idx[y]);
          if (!better) break;
          order[b] = y;
          order[b - 1] = x;
        }
      }
      float sum_kept = 0.0f;
      for (int j = 0; j < pf_far_topk; ++j) sum_kept += wt[order[j]];
      bool keep[Config::kNumExpertsPerTok] = {};
      for (int j = 0; j < pf_far_topk; ++j) keep[order[j]] = true;
      const float scale = (sum_kept > 1e-12f) ? (Config::kRoutedScalingFactor / sum_kept) : 0.0f;
      for (int k = 0; k < topk; ++k) {
        if (keep[k]) {
          wt[k] *= scale;
        } else {
          idx[k] = -1;
          wt[k] = 0.0f;
        }
      }
    }

    if (do_tau) {
      float tot = 0.0f;
      int km = -1;
      for (int k = 0; k < topk; ++k) {
        if (idx[k] < 0) continue;
        tot += wt[k];
        if (km < 0 || wt[k] > wt[km]) km = k;
      }
      if (km >= 0 && tot > 0.0f) {
        const float cut = route_tau * tot;
        for (int k = 0; k < topk; ++k) {
          if (k != km && idx[k] >= 0 && wt[k] < cut) {
            idx[k] = -1;
            wt[k] = 0.0f;
          }
        }
      }
    }
  }
}

template <typename IsVramFn>
inline const float* maybe_renorm_tail_skip_weights(const int32_t* indices, const float* weights,
                                                   int M, int topk, IsVramFn&& is_vram,
                                                   float* out_buf) {
  const int ts = get_runtime_tail_skip();
  if (ts <= 0 || M <= 0 || M > Config::kMaxSpecWindow || !tail_skip_renorm_enabled()) {
    return weights;
  }
  uint8_t cold_min_rank[Config::kNumRoutedExperts];
  std::memset(cold_min_rank, 99, sizeof(cold_min_rank));
  bool any_cold = false;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < topk; ++k) {
      const int e = indices[m * topk + k];
      if (e < 0 || e >= Config::kNumRoutedExperts) continue;
      if (!is_vram(e)) {
        any_cold = true;
        if (static_cast<uint8_t>(k) < cold_min_rank[e]) cold_min_rank[e] = static_cast<uint8_t>(k);
      }
    }
  }
  if (!any_cold) return weights;

  bool any_skipped = false;
  for (int m = 0; m < M; ++m) {
    float orig_sum = 0.0f, kept_sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      const int e = indices[m * topk + k];
      const float w = weights[m * topk + k];
      orig_sum += w;
      const bool skipped = (e >= 0 && e < Config::kNumRoutedExperts &&
                            !is_vram(e) && cold_min_rank[e] >= ts);
      if (!skipped) kept_sum += w;
      else any_skipped = true;
    }
    const float sc = (kept_sum > 1e-6f && kept_sum < orig_sum)
                         ? std::min(1.40f, orig_sum / kept_sum)
                         : 1.0f;
    for (int k = 0; k < topk; ++k) {
      out_buf[m * topk + k] = weights[m * topk + k] * sc;
    }
  }
  return any_skipped ? out_buf : weights;
}
}  // namespace

Ds41StagePipeline::Ds41StagePipeline() = default;
Ds41StagePipeline::~Ds41StagePipeline() { shutdown(); }

void Ds41StagePipeline::invalidate_stage_graphs(StageGpu& st) {
  cudaSetDevice(st.dev);
  if (st.stream) (void)cudaStreamSynchronize(st.stream);
  if (st.aux_stream) (void)cudaStreamSynchronize(st.aux_stream);
  if (st.d2h_stream) (void)cudaStreamSynchronize(st.d2h_stream);
  for (auto& g : st.pre_moe_graphs) {
    if (g.exec != nullptr) {
      cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
  }
  st.pre_moe_graphs.clear();
  for (auto& g : st.moe_ar_graphs) {
    if (g.exec != nullptr) {
      cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
  }
  st.moe_ar_graphs.clear();
  for (auto& g : st.split_moe_graphs) {
    if (g.exec != nullptr) {
      cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
  }
  st.split_moe_graphs.clear();
  for (auto& g : st.ar2_graphs) {
    if (g.exec != nullptr) {
      cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
  }
  st.ar2_graphs.clear();
}

void Ds41StagePipeline::invalidate_all_graphs() {
  for (auto& st : stages_) { if (st) invalidate_stage_graphs(*st); }
  for (auto& st : pre_tpep_stages_) { if (st) invalidate_stage_graphs(*st); }
  for (auto& st : tpep_stages_) { if (st) invalidate_stage_graphs(*st); }
  for (auto& st : post_stages_) { if (st) invalidate_stage_graphs(*st); }
  if (dspark_) dspark_->invalidate_graphs();
}

void Ds41StagePipeline::destroy_stage_gpu(StageGpu& st) {
  invalidate_stage_graphs(st);
  cudaSetDevice(st.dev);
  for (int s = 0; s < StageGpu::kGraphArgsRing; ++s) {
    if (st.graph_args_ev[s]) {
      if (st.graph_args_in_use[s]) (void)cudaEventSynchronize(st.graph_args_ev[s]);
      cudaEventDestroy(st.graph_args_ev[s]);
      st.graph_args_ev[s] = nullptr;
    }
    st.graph_args_in_use[s] = false;
  }
  st.graph_args_cursor = 0;
  if (st.h_graph_args_ring) { cudaFreeHost(st.h_graph_args_ring); st.h_graph_args_ring = nullptr; }
  st.d_graph_args = nullptr;
  st.expert_pool.shutdown();
  for (void* p : st.dev_allocs) cudaFree(p);
  st.dev_allocs.clear();
  for (int b = 0; b < 2; ++b) {
    if (st.attn_ready_ev[b]) { cudaEventDestroy(st.attn_ready_ev[b]); st.attn_ready_ev[b] = nullptr; }
    if (st.attn_ar_done_ev[b]) { cudaEventDestroy(st.attn_ar_done_ev[b]); st.attn_ar_done_ev[b] = nullptr; }
    if (st.ffn_ready_ev[b]) { cudaEventDestroy(st.ffn_ready_ev[b]); st.ffn_ready_ev[b] = nullptr; }
    if (st.ffn_ar_done_ev[b]) { cudaEventDestroy(st.ffn_ar_done_ev[b]); st.ffn_ar_done_ev[b] = nullptr; }
  }
  if (st.y_cold_h2d_ev) { cudaEventDestroy(st.y_cold_h2d_ev); st.y_cold_h2d_ev = nullptr; }
  st.y_cold_h2d_pending = false;
  if (st.y_cold_pin_tp) { cudaFreeHost(st.y_cold_pin_tp); st.y_cold_pin_tp = nullptr; }
  for (int b = 0; b < 2; ++b) {
    if (st.y_cold_dev_tp[b]) { cudaFree(st.y_cold_dev_tp[b]); st.y_cold_dev_tp[b] = nullptr; }
  }
  st.max_cold_tp_m = 0;
  for (int a = 0; a < kMaxLocalAuxFold; ++a) {
    for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
      if (st.d_aux_recv_ring[a][s]) { cudaFree(st.d_aux_recv_ring[a][s]); st.d_aux_recv_ring[a][s] = nullptr; }
      if (st.aux_recv_free_ev[a][s]) { cudaEventDestroy(st.aux_recv_free_ev[a][s]); st.aux_recv_free_ev[a][s] = nullptr; }
      st.aux_recv_in_use[a][s] = false;
    }
  }
  if (st.h4_ready_ev) { cudaEventDestroy(st.h4_ready_ev); st.h4_ready_ev = nullptr; }
  if (st.mhc_ready_ev) { cudaEventDestroy(st.mhc_ready_ev); st.mhc_ready_ev = nullptr; }
  if (st.x_ready_ev) { cudaEventDestroy(st.x_ready_ev); st.x_ready_ev = nullptr; }
  if (st.kv_ready_ev) { cudaEventDestroy(st.kv_ready_ev); st.kv_ready_ev = nullptr; }
  if (st.router_done_ev) { cudaEventDestroy(st.router_done_ev); st.router_done_ev = nullptr; }
  if (st.x_d2h_ev) { cudaEventDestroy(st.x_d2h_ev); st.x_d2h_ev = nullptr; }
  st.all_vram_gpu_moe = false;
  st.gpu_moe_tables_bound = false;
  st.uniform_vram_dtype = DType::MXFP4_BLK32;
  st.layer_tier_dtypes.clear();
  st.layer_num_tiers.clear();
  st.d_expert_ptrs.clear();
  st.d_expert_tiers.clear();
  st.d_gpu_tasks = nullptr;
  st.d_gpu_tok_ids = nullptr;
  st.d_gpu_tok_wts = nullptr;
  st.d_gpu_scratch_inter = nullptr;
  if (st.stage_done_ev) { cudaEventDestroy(st.stage_done_ev); st.stage_done_ev = nullptr; }
  if (st.lm_head_ready_ev) { cudaEventDestroy(st.lm_head_ready_ev); st.lm_head_ready_ev = nullptr; }
  if (st.verify_part_ready_ev) { cudaEventDestroy(st.verify_part_ready_ev); st.verify_part_ready_ev = nullptr; }
  if (st.h_router_idx_pin) { cudaFreeHost(st.h_router_idx_pin); st.h_router_idx_pin = nullptr; }
  if (st.h_router_w_pin) { cudaFreeHost(st.h_router_w_pin); st.h_router_w_pin = nullptr; }
  if (st.h_x_pin) { cudaFreeHost(st.h_x_pin); st.h_x_pin = nullptr; }
  if (st.h_draft_next_pin) { cudaFreeHost(st.h_draft_next_pin); st.h_draft_next_pin = nullptr; }
  if (st.h_target_toks_pin) { cudaFreeHost(st.h_target_toks_pin); st.h_target_toks_pin = nullptr; }
  if (st.h_eval_logits_pin) { cudaFreeHost(st.h_eval_logits_pin); st.h_eval_logits_pin = nullptr; }
  st.d_ll8_buf = nullptr;
  st.h_x_pin_cap = 0;
  st.h_imp_mid.clear();
  st.d_imp_x = nullptr;
  st.d_imp_mid = nullptr;
  st.d_lm_head = nullptr;
  st.d_lm_head_fp8_w = nullptr;
  st.d_lm_head_fp8_s = nullptr;
  st.d_verify_part = nullptr;
  st.lm_head_vocab_rows = 0;
  st.super_ws_warmed_m = 0;
  if (st.d2h_stream) { cudaStreamDestroy(st.d2h_stream); st.d2h_stream = nullptr; }
  if (st.aux_stream) { cudaStreamDestroy(st.aux_stream); st.aux_stream = nullptr; }
  if (st.stream) { cudaStreamDestroy(st.stream); st.stream = nullptr; }
}

void Ds41StagePipeline::destroy_local_aux_gpu(LocalAuxGpu& aux) {
  if (aux.p2p_read_ev && aux.p2p_read_pending) {
    cudaEventSynchronize(aux.p2p_read_ev);
  }
  aux.p2p_read_pending = false;
  if (aux.p2p_read_ev) { cudaEventDestroy(aux.p2p_read_ev); aux.p2p_read_ev = nullptr; }
  if (aux.p2p_sup_read_ev && aux.p2p_sup_read_pending) {
    cudaEventSynchronize(aux.p2p_sup_read_ev);
  }
  aux.p2p_sup_read_pending = false;
  if (aux.p2p_sup_read_ev) {
    if (aux.p2p_sup_dev >= 0) cudaSetDevice(aux.p2p_sup_dev);
    cudaEventDestroy(aux.p2p_sup_read_ev);
    aux.p2p_sup_read_ev = nullptr;
  }
  aux.p2p_sup_rank = 0;
  aux.p2p_sup_dev = -1;
  aux.p2p_from_sup_rank = false;
  cudaSetDevice(aux.dev);
  if (aux.preload_dma_pending) {
    cudaError_t pce = cudaSuccess;
    if (aux.preload_ev_recorded && aux.preload_done_ev) {
      pce = cudaEventSynchronize(aux.preload_done_ev);
    } else if (aux.stream) {
      pce = cudaStreamSynchronize(aux.stream);
    }
    if (pce != cudaSuccess && aux.stream) (void)cudaStreamSynchronize(aux.stream);
  }
  aux.preload_dma_pending = false;
  aux.preload_ev_recorded = false;
  aux.preload_src_rank = -1;
  if (aux.preload_done_ev) { cudaEventDestroy(aux.preload_done_ev); aux.preload_done_ev = nullptr; }
  aux.expert_pool.shutdown();
  if (aux.d_x) { cudaFree(aux.d_x); aux.d_x = nullptr; }
  if (aux.d_y) { cudaFree(aux.d_y); aux.d_y = nullptr; }
  if (aux.h_y_pin) { cudaFreeHost(aux.h_y_pin); aux.h_y_pin = nullptr; }
  for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
    if (aux.d_x_ring[s]) { cudaFree(aux.d_x_ring[s]); aux.d_x_ring[s] = nullptr; }
    if (aux.d_y_ring[s]) { cudaFree(aux.d_y_ring[s]); aux.d_y_ring[s] = nullptr; }
    if (aux.h_y_map_ring[s]) { cudaFreeHost(aux.h_y_map_ring[s]); aux.h_y_map_ring[s] = nullptr; }
    aux.d_y_map_st0[s] = nullptr;
    if (aux.ring_done_ev[s]) { cudaEventDestroy(aux.ring_done_ev[s]); aux.ring_done_ev[s] = nullptr; }
  }
  aux.ring_mapped_ok = false;
  aux.ring_active_slot = -1;
  aux.ring_used_this_layer = false;
  aux.ring_p2p_y_this_layer = false;
  aux.max_m = 0;
  aux.active_this_layer = false;
  aux.p2p_from_st0 = false;
  aux.p2p_to_st0 = false;
  aux.super_ws_warmed_m = 0;
  if (aux.done_ev) { cudaEventDestroy(aux.done_ev); aux.done_ev = nullptr; }
  if (aux.stream) { cudaStreamDestroy(aux.stream); aux.stream = nullptr; }
}

void Ds41StagePipeline::shutdown() {
  bool any_s3_active = false;
  auto flush_pool = [&](GpuExpertPool& pool) {
    if (pool.s3_promo_enabled()) any_s3_active = true;
    pool.flush_s3_promo();
  };
  for (auto& st : stages_) { if (st) flush_pool(st->expert_pool); }
  for (auto& st : pre_tpep_stages_) { if (st) flush_pool(st->expert_pool); }
  for (auto& st : tpep_stages_) { if (st) flush_pool(st->expert_pool); }
  for (auto& st : post_stages_) { if (st) flush_pool(st->expert_pool); }

  const bool have_any_stage = !stages_.empty() || !pre_tpep_stages_.empty() || !tpep_stages_.empty() ||
                              !post_stages_.empty() || !local_aux_gpus_.empty();
  if (have_any_stage) {
    const auto cs = aggregate_cache_stats();
    if (dec_prof_enabled_ && dec_prof_.steps > 0) {
      const double inv_s = 1.0 / static_cast<double>(dec_prof_.steps);
      std::fprintf(
          stderr,
          "[ds41 dec-prof] steps=%llu (M_avg=%.2f acc_avg=%.2f) | per-step ms: "
          "attn=%.2f sh=%.2f moe_nv=%.2f local_aux=%.2f remote_aux=%.2f cpu_cold=%.2f ar=%.2f head=%.2f dspark=%.2f | "
          "tot_ms: attn=%.1f sh=%.1f moe_nv=%.1f local_aux=%.1f remote_aux=%.1f cpu_cold=%.1f ar=%.1f head=%.1f dspark=%.1f | "
          "skip_local_aux_layers=%llu skip_remote_aux_layers=%llu s3_promotions=%llu\n",
          static_cast<unsigned long long>(dec_prof_.steps),
          static_cast<double>(dec_prof_.total_tokens) * inv_s,
          static_cast<double>(dec_prof_.accepted_tokens) * inv_s,
          dec_prof_.attn_ms * inv_s, dec_prof_.sh_ms * inv_s, dec_prof_.moe_nv_ms * inv_s,
          dec_prof_.local_aux_ms * inv_s, dec_prof_.remote_aux_ms * inv_s, dec_prof_.cpu_cold_ms * inv_s,
          dec_prof_.ar_ms * inv_s, dec_prof_.head_ms * inv_s, dec_prof_.dspark_ms * inv_s,
          dec_prof_.attn_ms, dec_prof_.sh_ms, dec_prof_.moe_nv_ms,
          dec_prof_.local_aux_ms, dec_prof_.remote_aux_ms, dec_prof_.cpu_cold_ms,
          dec_prof_.ar_ms, dec_prof_.head_ms, dec_prof_.dspark_ms,
          static_cast<unsigned long long>(dec_prof_.skip_local_aux_layers),
          static_cast<unsigned long long>(dec_prof_.skip_remote_aux_layers),
          static_cast<unsigned long long>(cs.s3_promotions));
    }
    if (micro_prof_enabled_) {
      const std::string rep = micro_prof_.format_report();
      if (!rep.empty()) {
        std::fprintf(stderr, "%s", rep.c_str());
      }
    }
    if (cs.lookups > 0 && (any_s3_active || cs.s3_promotions > 0)) {
      const double vram_pct = 100.0 * static_cast<double>(cs.vram_hits) / static_cast<double>(cs.lookups);
      std::fprintf(stderr,
                   "ds41 cache stats (s3-fifo): lookups=%llu vram_hits=%llu (%.1f%%) s3_promotions=%llu\n",
                   static_cast<unsigned long long>(cs.lookups),
                   static_cast<unsigned long long>(cs.vram_hits), vram_pct,
                   static_cast<unsigned long long>(cs.s3_promotions));
    }
  }
  dec_prof_ = DecodeStageProfile{};
  dec_prof_enabled_ = false;
  dec_prof_active_step_ = false;
  micro_prof_.reset(false);
  micro_prof_enabled_ = false;
  decode_acc_ema_ = 4.5;
  decode_acc_steps_ = 0;

  if (remote_aux_) {
    remote_aux_->shutdown();
    remote_aux_.reset();
  }
  for (auto& aux : local_aux_gpus_) {
    if (aux) destroy_local_aux_gpu(*aux);
  }
  local_aux_gpus_.clear();
  ep_aux_mode_ = false;
  tier_waterfill_used_ = true;
  balanced_waterfill_used_ = false;
  aux_p2p_enabled_ = true;
  expert_owner_.clear();
  cold_owner_rank_.clear();
  remote_gpu_of_expert_.clear();
  layer_has_local_aux_.clear();
  layer_has_remote_aux_.clear();
  if (gpu_sampler_) {
    gpu_sampler_->destroy();
    gpu_sampler_.reset();
  }
  dspark_.reset();
  vision_.reset();
  for (auto& st : post_stages_) {
    if (st) destroy_stage_gpu(*st);
  }
  post_stages_.clear();
  tpep_pool_.reset();
  for (auto& st : tpep_stages_) {
    if (st) destroy_stage_gpu(*st);
  }
  tpep_stages_.clear();
  if (h_coll_gate_) { cudaFreeHost(h_coll_gate_); h_coll_gate_ = nullptr; }
  for (int r = 0; r < 4; ++r) d_coll_gate_[r] = nullptr;
  coll_gate_gen_ = 0u;
  coll_launch_aborted_ = false;
  pipeline_poisoned_ = false;
  tpep_enabled_ = false;
  term_is_tpep4_ = false;
  ll8_enabled_ = false;
  ll16_enabled_ = true;
  ll128_enabled_ = false;
  collective_mode_ = Ds41CollectiveMode::Ll16;
  cuda_graph_enabled_ = true;
  split_graphs_enabled_ = true;
  ll8_flag_ = 0;
  ll8_slot_ = 0;
  aux_ring_slot_ = 0;
  pf_super_chunk_ = 0;
  kv_ced_pruned_ = false;
  kv_ced_target_end_pos_ = 0;
  if (super_h_h4_pin_) { cudaFreeHost(super_h_h4_pin_); super_h_h4_pin_ = nullptr; }
  if (super_h_x_cpu_pin_) { cudaFreeHost(super_h_x_cpu_pin_); super_h_x_cpu_pin_ = nullptr; }
  if (super_h_y_cold_pin_) { cudaFreeHost(super_h_y_cold_pin_); super_h_y_cold_pin_ = nullptr; }
  if (super_h_ridx_pin_) { cudaFreeHost(super_h_ridx_pin_); super_h_ridx_pin_ = nullptr; }
  if (super_h_rw_pin_) { cudaFreeHost(super_h_rw_pin_); super_h_rw_pin_ = nullptr; }
  for (int ei = 0; ei < 2; ++ei) {
    if (super_h_eng_pin_[ei]) { cudaFreeHost(super_h_eng_pin_[ei]); super_h_eng_pin_[ei] = nullptr; }
  }
  super_host_cap_ = 0;
  in_super_flush_ = false;
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  ar_attn_in_flight_[0] = ar_attn_in_flight_[1] = false;
  ar_ffn_in_flight_[0] = ar_ffn_in_flight_[1] = false;
  pre_tpep_pool_.reset();
  for (auto& st : pre_tpep_stages_) {
    if (st) destroy_stage_gpu(*st);
  }
  pre_tpep_stages_.clear();
  pre_tpep_enabled_ = false;
  pre_ar_attn_in_flight_[0] = pre_ar_attn_in_flight_[1] = false;
  pre_ar_ffn_in_flight_[0] = pre_ar_ffn_in_flight_[1] = false;
  for (auto& st : stages_) {
    if (st) destroy_stage_gpu(*st);
  }
  stages_.clear();
  cpu_dispatch_.reset();
  engram_pool_.reset();
  engram_prefetched_ = false;
  engram_shard_.close();
  shard_.close();
  for (int i = 0; i < 2; ++i) {
    if (h_engram_pin_[i]) { cudaFreeHost(h_engram_pin_[i]); h_engram_pin_[i] = nullptr; }
  }
  h_engram_pin_cap_ = 0;
  if (h_emb_pin_) { cudaFreeHost(h_emb_pin_); h_emb_pin_ = nullptr; }
  h_emb_pin_cap_ = 0;
  has_engram_ = false;
  actual_exact_head_ = false;
  embed_host_owned_.clear();
  embed_host_f16_ = nullptr;
}

bool Ds41StagePipeline::init_stage_gpu(StageGpu& st, int dev, int l_begin, int l_end, int tp_rank, int tp_size,
                                       bool is_first_stage, bool is_terminal_stage,
                                       const std::vector<uint32_t>* pop_ptr, std::string* err,
                                       bool defer_expert_pool) {
  st.dev = dev;
  st.l_begin = l_begin;
  st.l_end = l_end;
  st.tp_rank = tp_rank;
  st.tp_size = tp_size;

  auto fail_stage = [&](const std::string& msg) -> bool {
    if (err && err->empty()) *err = msg;
    destroy_stage_gpu(st);
    return false;
  };

  if (cudaSetDevice(st.dev) != cudaSuccess) {
    return fail_stage("cudaSetDevice failed for GPU " + std::to_string(st.dev));
  }
  if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaStreamCreateWithFlags(&st.aux_stream, cudaStreamNonBlocking) != cudaSuccess ||
      ((tp_size == 1 || tp_rank == 0) && cudaStreamCreateWithFlags(&st.d2h_stream, cudaStreamNonBlocking) != cudaSuccess) ||
      cudaEventCreateWithFlags(&st.h4_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.mhc_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.x_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.kv_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.router_done_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.x_d2h_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&st.stage_done_ev, cudaEventDisableTiming) != cudaSuccess) {
    return fail_stage("CUDA stream/event creation failed on GPU " + std::to_string(st.dev));
  }
  st.h_x_pin_cap = (tp_size == 1 || tp_rank == 0) ? std::max(cfg_.max_chunk, 64) : 64;
  if (cudaMallocHost(&st.h_router_idx_pin, static_cast<size_t>(cfg_.max_chunk) * Config::kNumExpertsPerTok * sizeof(int32_t)) != cudaSuccess ||
      !st.h_router_idx_pin ||
      cudaMallocHost(&st.h_router_w_pin, static_cast<size_t>(cfg_.max_chunk) * Config::kNumExpertsPerTok * sizeof(float)) != cudaSuccess ||
      !st.h_router_w_pin ||
      cudaMallocHost(&st.h_x_pin, static_cast<size_t>(st.h_x_pin_cap) * Config::kDim * sizeof(uint16_t)) != cudaSuccess ||
      !st.h_x_pin) {
    return fail_stage("cudaMallocHost pinned router/activation buffers failed on GPU " + std::to_string(st.dev));
  }

  const int rope_cap = cfg_.max_ctx + Config::kMaxSpecWindow + 8;
  st.rope_base_cos = dev_alloc_zero<float>(static_cast<size_t>(rope_cap) * (Config::kRopeHeadDim / 2), st.dev_allocs);
  st.rope_base_sin = dev_alloc_zero<float>(static_cast<size_t>(rope_cap) * (Config::kRopeHeadDim / 2), st.dev_allocs);
  st.rope_comp_cos = dev_alloc_zero<float>(static_cast<size_t>(rope_cap) * (Config::kRopeHeadDim / 2), st.dev_allocs);
  st.rope_comp_sin = dev_alloc_zero<float>(static_cast<size_t>(rope_cap) * (Config::kRopeHeadDim / 2), st.dev_allocs);
  if (!st.rope_base_cos || !st.rope_base_sin || !st.rope_comp_cos || !st.rope_comp_sin) {
    return fail_stage("cudaMalloc RoPE tables failed on GPU " + std::to_string(st.dev));
  }
  kern::launch_precompute_rope(st.rope_base_cos, st.rope_base_sin, rope_cap, Config::kRopeHeadDim,
                               0, Config::kRopeTheta, 1.0f, 32.0f, 1.0f, st.stream);
  kern::launch_precompute_rope(st.rope_comp_cos, st.rope_comp_sin, rope_cap, Config::kRopeHeadDim,
                               Config::kYarnOrigMaxPos, Config::kCompressRopeTheta, Config::kYarnFactor,
                               Config::kYarnBetaFast, Config::kYarnBetaSlow, st.stream);

  if (st.l_begin < 0 || st.l_end <= st.l_begin || st.l_end > Config::kNumLayers) {
    return fail_stage("Invalid layer range [" + std::to_string(st.l_begin) + ", " +
                      std::to_string(st.l_end) + ") on GPU " + std::to_string(st.dev));
  }
  st.layers.resize(static_cast<size_t>(st.l_end - st.l_begin));
  bool need_kv_slot[4] = {};
  bool need_cand_mask = false;
  for (int l = st.l_begin; l < st.l_end; ++l) {
    if (!load_dense_layer(shard_, "layers." + std::to_string(l) + ".", l, has_engram_,
                          st.layers[static_cast<size_t>(l - st.l_begin)], st.dev_allocs, err,
                          tp_rank, tp_size)) {
      return fail_stage("Failed loading dense layer L" + std::to_string(l) + " on GPU " + std::to_string(st.dev));
    }
    const int kvs = Config::kv_source_of(l);
    if (kvs >= 0) need_kv_slot[Config::kv_source_slot(kvs)] = true;
    if (l >= Config::kCandidateSourceLayer) need_cand_mask = true;
  }

  for (int s = 0; s < 4; ++s) {
    if (!need_kv_slot[s]) continue;
    const int ratio = (s < 3) ? 2 : 1;
    const size_t cap = static_cast<size_t>(cfg_.max_ctx / ratio) + static_cast<size_t>(Config::kMaxSpecWindow);
    st.compress_kv[s] = dev_alloc_zero<__half>(cap * Config::kHeadDim, st.dev_allocs);
    st.index_k[s] = dev_alloc_zero<__half>(cap * Config::kIndexHeadDim, st.dev_allocs);
    if (!st.compress_kv[s] || !st.index_k[s]) {
      return fail_stage("cudaMalloc CSA2 KV/index cache failed on GPU " + std::to_string(st.dev));
    }
  }
  const size_t MC = static_cast<size_t>(cfg_.max_chunk);
  const size_t ctx_cap = static_cast<size_t>(cfg_.max_ctx) + static_cast<size_t>(Config::kMaxSpecWindow);
  st.shared_topk_idxs = dev_alloc_zero<int32_t>(MC * Config::kIndexTopK, st.dev_allocs);
  if (need_cand_mask) {
    st.candidate_mask = dev_alloc_zero<uint8_t>(MC * ctx_cap, st.dev_allocs);
    if (!st.candidate_mask) {
      return fail_stage("cudaMalloc CSA2 candidate_mask failed on GPU " + std::to_string(st.dev));
    }
  }

  const size_t local_heads = static_cast<size_t>(Config::kNumHeads / tp_size);
  const size_t local_og = static_cast<size_t>(Config::kOGroups / tp_size);
  const size_t local_sh_inter = static_cast<size_t>(Config::kMoeInterDim / tp_size);
  st.d_h4 = dev_alloc_zero<__half>(MC * 4 * Config::kDim, st.dev_allocs);
  st.d_h4_alt = dev_alloc_zero<__half>(MC * 4 * Config::kDim, st.dev_allocs);
  st.d_x = dev_alloc_zero<__half>(MC * Config::kDim, st.dev_allocs);
  st.d_qr = dev_alloc_zero<__half>(MC * Config::kQLoraRank, st.dev_allocs);
  st.d_q = dev_alloc_zero<__half>(MC * local_heads * Config::kHeadDim, st.dev_allocs);
  st.d_kv = dev_alloc_zero<__half>(MC * Config::kHeadDim, st.dev_allocs);
  st.d_win_cat = dev_alloc_zero<__half>((MC + Config::kSlidingWindow) * Config::kHeadDim, st.dev_allocs);
  st.d_attn_o = dev_alloc_zero<__half>(MC * local_heads * Config::kHeadDim, st.dev_allocs);
  st.d_woa_o = dev_alloc_zero<__half>(MC * local_og * Config::kOLoraRank, st.dev_allocs);
  st.d_sub = dev_alloc_zero<__half>(MC * Config::kDim, st.dev_allocs);
  st.d_sh_g = dev_alloc_zero<__half>(MC * local_sh_inter, st.dev_allocs);
  st.d_sh_u = dev_alloc_zero<__half>(MC * local_sh_inter, st.dev_allocs);
  st.d_sh_m = dev_alloc_zero<__half>(MC * local_sh_inter, st.dev_allocs);
  st.d_eng_in = dev_alloc_zero<__half>(MC * EngramHostRuntime::kOutDim, st.dev_allocs);
  st.d_eng_kv = dev_alloc_zero<__half>(MC * 5 * Config::kDim, st.dev_allocs);
  st.d_idx_q = dev_alloc_zero<__half>(MC * Config::kIndexNumHeads * Config::kIndexHeadDim, st.dev_allocs);
  st.d_comp_lat = dev_alloc_zero<__half>(MC * Config::kHeadDim, st.dev_allocs);
  st.d_comp_kv_f32 = dev_alloc_zero<float>(MC * Config::kHeadDim, st.dev_allocs);
  st.d_comp_sc_f32 = dev_alloc_zero<float>(MC * Config::kHeadDim, st.dev_allocs);
  st.d_idx_w = dev_alloc_zero<float>(MC * Config::kIndexNumHeads, st.dev_allocs);
  st.d_idx_scores = dev_alloc_zero<float>(MC * ctx_cap, st.dev_allocs);
  st.d_pre_mix = dev_alloc_zero<float>(MC * 4, st.dev_allocs);
  st.d_next_pre = dev_alloc_zero<float>(MC * 4, st.dev_allocs);
  st.d_post = dev_alloc_zero<float>(MC * 4, st.dev_allocs);
  st.d_comb = dev_alloc_zero<float>(MC * 16, st.dev_allocs);
  st.d_y_accum_buf[0] = dev_alloc_zero<float>(MC * Config::kDim, st.dev_allocs);
  st.d_y_accum = st.d_y_accum_buf[0];
  st.d_mhc_scratch = dev_alloc_zero<float>(MC * 32, st.dev_allocs);
  st.d_router_scores = dev_alloc_zero<float>(MC * Config::kNumRoutedExperts, st.dev_allocs);
  st.d_win_idxs = dev_alloc_zero<int32_t>(MC * Config::kSlidingWindow, st.dev_allocs);
  st.d_full_idxs = dev_alloc_zero<int32_t>(MC * (Config::kSlidingWindow + Config::kIndexTopK), st.dev_allocs);
  st.d_router_idx = dev_alloc_zero<int32_t>(MC * Config::kNumExpertsPerTok, st.dev_allocs);
  st.d_router_w = dev_alloc_zero<float>(MC * Config::kNumExpertsPerTok, st.dev_allocs);
  st.d_img_mask = dev_alloc_zero<uint8_t>(MC, st.dev_allocs);
  st.d_eng_mask = dev_alloc_zero<uint8_t>(MC, st.dev_allocs);
  if (!st.shared_topk_idxs || !st.d_h4 || !st.d_h4_alt || !st.d_x || !st.d_qr || !st.d_q || !st.d_kv ||
      !st.d_win_cat || !st.d_attn_o || !st.d_woa_o || !st.d_sub || !st.d_sh_g || !st.d_sh_u || !st.d_sh_m ||
      !st.d_eng_in || !st.d_eng_kv || !st.d_idx_q || !st.d_comp_lat || !st.d_comp_kv_f32 || !st.d_comp_sc_f32 ||
      !st.d_idx_w || !st.d_idx_scores || !st.d_pre_mix || !st.d_next_pre || !st.d_post || !st.d_comb ||
      !st.d_y_accum_buf[0] || !st.d_mhc_scratch || !st.d_router_scores || !st.d_win_idxs || !st.d_full_idxs ||
      !st.d_router_idx || !st.d_router_w || !st.d_img_mask || !st.d_eng_mask) {
    return fail_stage("cudaMalloc runtime activation buffers failed on GPU " + std::to_string(st.dev));
  }

  if (tp_size > 1) {
    st.d_sub_local[0] = dev_alloc_zero<__half>(MC * Config::kDim, st.dev_allocs);
    st.d_sub_local[1] = dev_alloc_zero<__half>(MC * Config::kDim, st.dev_allocs);
    st.d_y_accum_buf[1] = dev_alloc_zero<float>(MC * Config::kDim, st.dev_allocs);
    if (!st.d_sub_local[0] || !st.d_sub_local[1] || !st.d_y_accum_buf[1]) {
      return fail_stage("cudaMalloc TP allreduce scratch failed on GPU " + std::to_string(st.dev));
    }
    if (tp_size == 4) {
      static_assert(kLl8Slots == kern::kLl8Slots, "kLl8Slots mismatch with ds41_kernels.cuh");
      constexpr size_t kLl8Elems = static_cast<size_t>(kLl8Slots) * 4ULL *
                                   static_cast<size_t>(Config::kMaxSpecWindow) *
                                   static_cast<size_t>(Config::kDim);
      st.d_ll8_buf = dev_alloc_zero<uint2>(kLl8Elems, st.dev_allocs);
      if (!st.d_ll8_buf) {
        return fail_stage("Failed to allocate LL8 NVLink Direct-PUSH buffer on GPU " + std::to_string(st.dev));
      }
      st.d_graph_args = dev_alloc_zero<kern::BackboneLayerGraphArgs>(1, st.dev_allocs);
      if (!st.d_graph_args ||
          cudaMallocHost(&st.h_graph_args_ring,
                         static_cast<size_t>(StageGpu::kGraphArgsRing) * sizeof(kern::BackboneLayerGraphArgs)) != cudaSuccess ||
          !st.h_graph_args_ring) {
        return fail_stage("Failed to allocate CUDA Graph args ring buffer on GPU " + std::to_string(st.dev));
      }
      for (int s = 0; s < StageGpu::kGraphArgsRing; ++s) {
        if (cudaEventCreateWithFlags(&st.graph_args_ev[s], cudaEventDisableTiming) != cudaSuccess) {
          return fail_stage("Failed to create CUDA Graph args ring event on GPU " + std::to_string(st.dev));
        }
        st.graph_args_in_use[s] = false;
      }
      st.graph_args_cursor = 0;
    }
    for (int b = 0; b < 2; ++b) {
      if (cudaEventCreateWithFlags(&st.attn_ready_ev[b], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&st.attn_ar_done_ev[b], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&st.ffn_ready_ev[b], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&st.ffn_ar_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
        return fail_stage("CUDA TP event creation failed on GPU " + std::to_string(st.dev));
      }
    }
    if (tp_rank == 0) {
      st.max_cold_tp_m = cfg_.max_chunk;
      if (cudaMallocHost(&st.y_cold_pin_tp, static_cast<size_t>(st.max_cold_tp_m) * Config::kDim * sizeof(float)) != cudaSuccess ||
          !st.y_cold_pin_tp ||
          cudaMalloc(&st.y_cold_dev_tp[0], static_cast<size_t>(st.max_cold_tp_m) * Config::kDim * sizeof(float)) != cudaSuccess ||
          !st.y_cold_dev_tp[0] ||
          cudaMalloc(&st.y_cold_dev_tp[1], static_cast<size_t>(st.max_cold_tp_m) * Config::kDim * sizeof(float)) != cudaSuccess ||
          !st.y_cold_dev_tp[1] ||
          cudaEventCreateWithFlags(&st.y_cold_h2d_ev, cudaEventDisableTiming) != cudaSuccess) {
        return fail_stage("cudaMallocHost/cudaMalloc TP cold accumulation buffers failed on GPU " + std::to_string(st.dev));
      }
      st.y_cold_h2d_pending = false;
    }
  } else {
    // Wave B.2: Allocate pinned + device cold-output staging on 1x-3x PP stages for concurrent CPU/GPU cold overlap!
    st.max_cold_tp_m = cfg_.max_chunk;
    if (cudaMallocHost(&st.y_cold_pin_tp, static_cast<size_t>(st.max_cold_tp_m) * Config::kDim * sizeof(float)) != cudaSuccess ||
        !st.y_cold_pin_tp ||
        cudaMalloc(&st.y_cold_dev_tp[0], static_cast<size_t>(st.max_cold_tp_m) * Config::kDim * sizeof(float)) != cudaSuccess ||
        !st.y_cold_dev_tp[0] ||
        cudaEventCreateWithFlags(&st.y_cold_h2d_ev, cudaEventDisableTiming) != cudaSuccess) {
      return fail_stage("cudaMallocHost/cudaMalloc PP cold accumulation buffers failed on GPU " + std::to_string(st.dev));
    }
    st.y_cold_h2d_pending = false;
  }

  if (cfg_.collect_imatrix) {
    const size_t nl = static_cast<size_t>(st.l_end - st.l_begin);
    st.d_imp_x = dev_alloc_zero<double>(nl * Config::kDim, st.dev_allocs);
    st.d_imp_mid = dev_alloc_zero<double>(nl * Config::kMoeInterDim, st.dev_allocs);
    if (!st.d_imp_x || !st.d_imp_mid) {
      return fail_stage("cudaMalloc iMatrix buffers failed on GPU " + std::to_string(st.dev));
    }
    st.h_imp_mid.assign(nl * Config::kMoeInterDim, 0.0);
  }

  if (is_terminal_stage && st.l_end == Config::kNumLayers) {
    const int head_tp = (tp_size == 4) ? 4 : 1;
    const int vocab_rows = Config::kVocabSize / head_tp;
    const size_t row_off = (head_tp == 4) ? (static_cast<size_t>(tp_rank) * vocab_rows) : 0ULL;
    st.lm_head_vocab_rows = vocab_rows;
    if (head_tp == 1 || tp_rank == 0) {
      if (cudaMallocHost(&st.h_draft_next_pin, static_cast<size_t>(Config::kMaxSpecWindow) * sizeof(int32_t)) != cudaSuccess ||
          !st.h_draft_next_pin ||
          cudaMallocHost(&st.h_target_toks_pin, static_cast<size_t>(Config::kMaxSpecWindow) * sizeof(int32_t)) != cudaSuccess ||
          !st.h_target_toks_pin) {
        return fail_stage("cudaMallocHost verify token buffers failed on GPU " + std::to_string(st.dev));
      }
    }
    if (head_tp == 4) {
      st.d_verify_part = dev_alloc_zero<kern::VerifyShardPart>(Config::kMaxSpecWindow, st.dev_allocs);
      if (!st.d_verify_part ||
          cudaEventCreateWithFlags(&st.lm_head_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&st.verify_part_ready_ev, cudaEventDisableTiming) != cudaSuccess) {
        return fail_stage("TP4 verify buffer/event allocation failed on GPU " + std::to_string(st.dev));
      }
    }
    st.d_final_norm = dev_alloc_as_f32(shard_, "norm.weight", st.dev_allocs, false, err);
    st.d_logits = dev_alloc_zero<float>(static_cast<size_t>(Config::kMaxSpecWindow) * vocab_rows, st.dev_allocs);
    const size_t main_hidden_rows = std::max(MC, static_cast<size_t>(Config::kSlidingWindow));
    st.d_main_hiddens = dev_alloc_zero<__half>(main_hidden_rows * 3 * Config::kDim, st.dev_allocs);
    if (!st.d_final_norm || !st.d_logits || !st.d_main_hiddens) {
      return fail_stage("Terminal norm/logits/main_hiddens allocation failed on GPU " + std::to_string(st.dev));
    }

    const bool force_exact_head = cfg_.exact_head || cfg_.strict_lossless;
    bool use_fp8_head = !force_exact_head;
    if (!force_exact_head) {
      if (const auto b = parse_env_bool("VX_DS41_EXACT_HEAD"); b.has_value()) {
        use_fp8_head = !*b;
      }
      if (const auto b = parse_env_bool("VXDS_FP8_LM_HEAD"); b.has_value()) {
        use_fp8_head = *b;
      }
    }
    actual_exact_head_ = !use_fp8_head;
    cfg_.exact_head = actual_exact_head_;
    if (use_fp8_head) {
      __half* tmp_f16 = dev_alloc_as_f16_row_slice_raw(shard_, "head.weight", row_off, vocab_rows, Config::kDim, err);
      if (!tmp_f16) return fail_stage("Failed loading head.weight on GPU " + std::to_string(st.dev));
      const size_t slice_elems = static_cast<size_t>(vocab_rows) * Config::kDim;
      st.d_lm_head_fp8_w = dev_alloc_zero<uint8_t>(slice_elems, st.dev_allocs);
      st.d_lm_head_fp8_s = dev_alloc_zero<uint8_t>(static_cast<size_t>(vocab_rows / 32) * (Config::kDim / 32), st.dev_allocs);
      if (!st.d_lm_head_fp8_w || !st.d_lm_head_fp8_s) {
        cudaFree(tmp_f16);
        return fail_stage("cudaMalloc FP8 lm_head failed on GPU " + std::to_string(st.dev));
      }
      kern::launch_quantize_f16_to_fp8_blk32(tmp_f16, st.d_lm_head_fp8_w, st.d_lm_head_fp8_s,
                                             vocab_rows, Config::kDim, st.stream);
      cudaStreamSynchronize(st.stream);
      cudaFree(tmp_f16);
    } else {
      st.d_lm_head = dev_alloc_as_f16_row_slice(shard_, "head.weight", row_off, vocab_rows, Config::kDim, st.dev_allocs, err);
      if (!st.d_lm_head) return fail_stage("Failed loading FP16 head.weight on GPU " + std::to_string(st.dev));
    }
  }

  if (tp_size == 4) {
    // Codex R10 P0-2 + R11 P2: Eagerly load all gated collective kernels onto each TP4 stage GPU at init time!
    const cudaError_t pl_ce = kern::preload_ds41_coll_kernels(st.dev);
    if (pl_ce != cudaSuccess) {
      std::fprintf(stderr, "[ds41] WARNING: Stage GPU %d collective kernel preload failed: %s\n",
                   st.dev, cudaGetErrorString(pl_ce));
      std::fflush(stderr);
      if (ds41_cuda_error_is_unrecoverable(static_cast<int>(pl_ce))) {
        return fail_stage("Unrecoverable CUDA error preloading collective kernels on GPU " +
                          std::to_string(st.dev) + ": " + cudaGetErrorString(pl_ce));
      }
    }
  }
  if (is_first_stage && !cfg_.vision_path.empty()) {
    vision_ = std::make_unique<VisionEngine>();
    const bool share_vis = (cfg_.vision_path == cfg_.vxds_path);
    const bool vis_ok = share_vis ? vision_->load_from_shard(shard_, st.dev, err)
                                  : vision_->load(cfg_.vision_path, st.dev, err);
    if (!vis_ok) return fail_stage("VisionEngine load failed");
  }

  if (is_terminal_stage && tp_size == 1 && st.l_end == Config::kNumLayers && !cfg_.dspark_path.empty()) {
    // Reserve main-stage scratch + Vision workspace (if on this GPU) + 256 MiB + fair main-expert share (up to 1.5 GiB)
    // so DSpark never starves the main model on 1x 16 GiB V100 or serial PP terminal stages.
    if (!try_load_dspark_single_gpu(st, /*main_expert_reserve_bytes=*/0ULL, "GPU", err)) {
      return fail_stage("DsparkEngine load failed");
    }
  }

  if (defer_expert_pool) return true;
  if (!init_stage_expert_pool(st, pop_ptr, err)) {
    return fail_stage("Stage expert pool init failed");
  }
  return true;
}

uint64_t Ds41StagePipeline::vision_runtime_reserve_bytes(int dev) const {
  if (!vision_ || !vision_->is_loaded()) return 0ULL;
  if (dev >= 0 && dev != vision_->device()) return 0ULL;
  return VisionEngine::kRuntimeWorkspaceReserveBytes;
}

uint64_t Ds41StagePipeline::super_chunk_stage_reserve_bytes() const {
  if (pf_super_chunk_ < 1024) return 0ULL;
  const uint64_t m_sup = static_cast<uint64_t>(pf_super_chunk_);
  // Covers d_x (10K) + d_y (20K) + optional GPU-resident d_h4/mHC (40.2K) + DevVtqScratch x_vtq/x_rot_f16 (20K)
  // + 224 MiB fixed (bounded scratch_inter<=18M + mid_rot/mid_vtq 18M + cuBLAS 2-slots/ctx 112M + margin 76M).
  return m_sup * (92ULL << 10) + (224ULL << 20);
}

uint64_t Ds41StagePipeline::compute_stage_reserve_bytes(int dev) const {
  const uint64_t max_m = static_cast<uint64_t>(std::max(cfg_.max_chunk, 256));
  const uint64_t worst_pairs = max_m * static_cast<uint64_t>(Config::kNumExpertsPerTok);
  const uint64_t scratch_res = worst_pairs * static_cast<uint64_t>(Config::kMoeInterDim) * sizeof(float) +
                               max_m * static_cast<uint64_t>(Config::kDim) * sizeof(float);
  const uint64_t cublas_res = (cfg_.max_chunk >= 64) ? (40ULL << 20) : 0ULL;
  const uint64_t base_res = (128ULL << 20) + scratch_res + cublas_res;
  const uint64_t super_res = super_chunk_stage_reserve_bytes();
  return std::max(base_res, super_res) + vision_runtime_reserve_bytes(dev);
}

uint64_t Ds41StagePipeline::compute_stage_vram_budget(const StageGpu& st) const {
  cudaSetDevice(st.dev);
  cudaStreamSynchronize(st.stream);
  size_t f_now = 0, t_now = 0;
  const cudaError_t ce = cudaMemGetInfo(&f_now, &t_now);
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "[ds41] WARNING: cudaMemGetInfo failed on GPU %d (%s); returning 0 expert VRAM budget\n",
                 st.dev, cudaGetErrorString(ce));
    (void)cudaGetLastError();
    return 0ULL;
  }
  const uint64_t reserve_b = compute_stage_reserve_bytes(st.dev);
  return (static_cast<uint64_t>(f_now) > reserve_b) ? (static_cast<uint64_t>(f_now) - reserve_b) : 0ULL;
}

bool Ds41StagePipeline::handle_dspark_load_failure(DsparkLoadError err_kind, const std::string& ds_err,
                                                   const std::string& where_label, std::string* err) {
  const bool is_vram_err = (err_kind == DsparkLoadError::VramInsufficient);
  if (dspark_) {
    dspark_->shutdown();
    dspark_.reset();
  }
  if (is_vram_err) {
    std::fprintf(stderr,
                 "[ds41] WARNING: disabling DSpark on %s due to insufficient VRAM (%s); "
                 "continuing without speculative drafter\n",
                 where_label.c_str(), ds_err.empty() ? "VRAM allocation failed" : ds_err.c_str());
    (void)cudaGetLastError();
    return true;
  }
  if (err) *err = ds_err.empty() ? ("DsparkEngine load failed on " + where_label) : ds_err;
  return false;
}

bool Ds41StagePipeline::try_load_dspark_single_gpu(const StageGpu& st, uint64_t main_expert_reserve_bytes,
                                                   const char* topo_label, std::string* err) {
  if (cfg_.dspark_path.empty()) return true;
  cudaSetDevice(st.dev);
  size_t f_before = 0, t_before = 0;
  const cudaError_t mem_ce = cudaMemGetInfo(&f_before, &t_before);
  const uint64_t stage_res = compute_stage_reserve_bytes(st.dev);
  const uint64_t min_main_res = stage_res + (256ULL << 20);
  if (mem_ce != cudaSuccess) {
    std::fprintf(stderr,
                 "[ds41] WARNING: cudaMemGetInfo failed on %s %d (%s); skipping DSpark to preserve main stage VRAM\n",
                 topo_label, st.dev, cudaGetErrorString(mem_ce));
    (void)cudaGetLastError();
    return true;
  }
  if (static_cast<uint64_t>(f_before) <= min_main_res + (512ULL << 20)) {
    std::fprintf(stderr,
                 "[ds41] WARNING: %s %d has only %.1f MiB free before DSpark (need > %.1f MiB for main scratch + DSpark); "
                 "disabling DSpark speculative drafter\n",
                 topo_label, st.dev, static_cast<double>(f_before) / (1024.0 * 1024.0),
                 static_cast<double>(min_main_res + (512ULL << 20)) / (1024.0 * 1024.0));
    return true;
  }
  const uint64_t main_expert_share = (main_expert_reserve_bytes > 0)
                                         ? main_expert_reserve_bytes
                                         : std::min<uint64_t>(1536ULL << 20, static_cast<uint64_t>(f_before) / 3ULL);
  const uint64_t keep_for_main = min_main_res + main_expert_share;
  const uint64_t dspark_cap = (static_cast<uint64_t>(f_before) > keep_for_main)
                                  ? (static_cast<uint64_t>(f_before) - keep_for_main)
                                  : 0ULL;
  dspark_ = std::make_unique<DsparkEngine>();
  const VxdsShard* shared_ds = (cfg_.dspark_path == cfg_.vxds_path) ? &shard_ : nullptr;
  std::string ds_err;
  DsparkLoadError err_kind = DsparkLoadError::None;
  if (!dspark_->load(cfg_.dspark_path, st.dev, st.d_lm_head, st.d_lm_head_fp8_w, st.d_lm_head_fp8_s,
                     embed_host_f16_, &ds_err, shared_ds, cfg_.exact_head || cfg_.strict_lossless, cfg_.max_ctx,
                     dspark_cap, keep_for_main, &err_kind, cfg_.strict_lossless)) {
    return handle_dspark_load_failure(err_kind, ds_err,
                                      std::string(topo_label) + " " + std::to_string(st.dev), err);
  }
  return true;
}

bool Ds41StagePipeline::try_load_dspark_tpep4(const int nv4[4], std::string* err) {
  if (cfg_.dspark_path.empty()) return true;
  cudaStream_t st_streams[4] = {tpep_stages_[0]->stream, tpep_stages_[1]->stream,
                                tpep_stages_[2]->stream, tpep_stages_[3]->stream};
  const uint8_t* h_w[4] = {tpep_stages_[0]->d_lm_head_fp8_w, tpep_stages_[1]->d_lm_head_fp8_w,
                           tpep_stages_[2]->d_lm_head_fp8_w, tpep_stages_[3]->d_lm_head_fp8_w};
  const uint8_t* h_s[4] = {tpep_stages_[0]->d_lm_head_fp8_s, tpep_stages_[1]->d_lm_head_fp8_s,
                           tpep_stages_[2]->d_lm_head_fp8_s, tpep_stages_[3]->d_lm_head_fp8_s};
  const __half* h_f16[4] = {tpep_stages_[0]->d_lm_head, tpep_stages_[1]->d_lm_head,
                            tpep_stages_[2]->d_lm_head, tpep_stages_[3]->d_lm_head};
  uint64_t tp4_min_reserves[4];
  for (int r = 0; r < 4; ++r) {
    tp4_min_reserves[r] = compute_stage_reserve_bytes(nv4[r]) + (256ULL << 20);
  }
  const VxdsShard* shared_ds_ptr = (cfg_.dspark_path == cfg_.vxds_path) ? &shard_ : nullptr;
  dspark_ = std::make_unique<DsparkEngine>();
  std::string ds_err;
  DsparkLoadError err_kind = DsparkLoadError::None;
  if (!dspark_->load_tpep4(cfg_.dspark_path, nv4, st_streams, h_w, h_s, h_f16,
                           embed_host_f16_, tpep_pool_.get(), &ds_err, shared_ds_ptr,
                           cfg_.exact_head || cfg_.strict_lossless, cfg_.max_ctx, tp4_min_reserves,
                           &err_kind, cfg_.strict_lossless)) {
    return handle_dspark_load_failure(err_kind, ds_err, "4x TP+EP-4", err);
  }
  return true;
}

uint64_t Ds41StagePipeline::compute_aux_vram_budget(const LocalAuxGpu& aux, size_t max_slab_bytes) const {
  cudaSetDevice(aux.dev);
  if (aux.stream) cudaStreamSynchronize(aux.stream);
  size_t f_now = 0, t_now = 0;
  const cudaError_t ce = cudaMemGetInfo(&f_now, &t_now);
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "[ds41] WARNING: cudaMemGetInfo failed on aux GPU %d (%s); returning 0 expert VRAM budget\n",
                 aux.dev, cudaGetErrorString(ce));
    (void)cudaGetLastError();
    return 0ULL;
  }
  const uint64_t max_m = static_cast<uint64_t>(std::max(std::max(cfg_.max_chunk, 256), pf_super_chunk_));
  const uint64_t worst_pairs = std::min<uint64_t>(max_m * static_cast<uint64_t>(Config::kNumExpertsPerTok), 2048ULL);
  const uint64_t inter_res = worst_pairs * static_cast<uint64_t>(Config::kMoeInterDim) * sizeof(float);
  uint64_t reserve_b = 0ULL;
  if (pf_super_chunk_ >= 1024) {
    // Super-chunk headroom on LocalAux (aux.d_x/d_y already sized to aux.max_m; covers DevVtqScratch + bounded
    // scratch_inter<=18M + cuBLAS 1-stream slot/ctx + runtime safety margin so M_cap=2048 activates with 0 OOM!).
    const uint64_t vtq_res = max_m * static_cast<uint64_t>(Config::kDim) * 4ULL +
                             worst_pairs * static_cast<uint64_t>(Config::kMoeInterDim) * 4ULL;
    const uint64_t xy_growth = (static_cast<int>(max_m) > aux.max_m)
                                   ? (max_m * static_cast<uint64_t>(Config::kDim) * (sizeof(__half) + sizeof(float)))
                                   : 0ULL;
    reserve_b = (176ULL << 20) + inter_res + vtq_res + xy_growth;
  } else {
    const uint64_t scratch_res = static_cast<uint64_t>(std::max(cfg_.max_chunk, 256)) *
                                     static_cast<uint64_t>(Config::kNumExpertsPerTok) *
                                     static_cast<uint64_t>(Config::kMoeInterDim) * sizeof(float) +
                                 static_cast<uint64_t>(max_slab_bytes) * 2ULL;
    reserve_b = (96ULL << 20) + scratch_res;
  }
  return (static_cast<uint64_t>(f_now) > reserve_b) ? (static_cast<uint64_t>(f_now) - reserve_b) : 0ULL;
}

bool Ds41StagePipeline::init_stage_expert_pool(StageGpu& st, const std::vector<uint32_t>* pop_ptr, std::string* err,
                                               const std::vector<uint8_t>* custom_owner_mask,
                                               uint64_t vram_budget_override,
                                               ColdRamBudgetCoord* cold_ram_coord) {
  cudaSetDevice(st.dev);
  const uint64_t exp_vram = (vram_budget_override > 0) ? vram_budget_override : compute_stage_vram_budget(st);
  const uint64_t stage_res = compute_stage_reserve_bytes(st.dev);
  const uint64_t extra_live_res =
      (pf_super_chunk_ >= 1024 && stage_res > (80ULL << 20))
          ? (stage_res - (80ULL << 20))
          : vision_runtime_reserve_bytes(st.dev);
  if (!st.expert_pool.init(st.dev, st.l_begin, st.l_end, shard_, exp_vram,
                           expert_dtype_, pop_ptr, cfg_.pin_host_ram, err,
                           st.tp_rank, st.tp_size, custom_owner_mask, /*vram_only_aux=*/false,
                           /*forbid_lossy_vram_pack=*/cfg_.strict_lossless,
                           /*extra_live_reserve_bytes=*/extra_live_res,
                           /*cold_ram_coord=*/cold_ram_coord)) {
    return false;
  }
  const int nl = st.l_end - st.l_begin;
  const bool s3_active = st.expert_pool.s3_promo_enabled();
  st.layer_tier_dtypes.assign(static_cast<size_t>(nl), {expert_dtype_, expert_dtype_});
  st.layer_num_tiers.assign(static_cast<size_t>(nl), 0u);
  bool all_layers_tier_ok = (nl > 0);
  bool any_layer_two_tier = false;
  for (int li = 0; li < nl; ++li) {
    DType dts[2] = {expert_dtype_, expert_dtype_};
    const int n_t = s3_active ? st.expert_pool.all_distinct_dtypes_layer(st.l_begin + li, dts)
                              : st.expert_pool.vram_distinct_dtypes_layer(st.l_begin + li, dts);
    if (n_t == 1) {
      st.layer_tier_dtypes[static_cast<size_t>(li)] = {dts[0], dts[0]};
      st.layer_num_tiers[static_cast<size_t>(li)] = 1u;
    } else if (n_t == 2 && is_vtq_dtype(dts[0]) && is_vtq_dtype(dts[1])) {
      st.layer_tier_dtypes[static_cast<size_t>(li)] = {dts[0], dts[1]};
      st.layer_num_tiers[static_cast<size_t>(li)] = 2u;
      any_layer_two_tier = true;
    } else {
      all_layers_tier_ok = false;
    }
  }
  const bool want_all_vram_tables =
      (!ep_aux_mode_ && custom_owner_mask == nullptr &&
       !s3_active &&
       st.expert_pool.vram_slots() == st.expert_pool.total_experts() &&
       all_layers_tier_ok &&
       !cfg_.collect_imatrix);
  const bool want_ep_aux_tables =
      (ep_aux_mode_ && st.tp_size == 4 && all_layers_tier_ok && !cfg_.collect_imatrix);
  if (want_all_vram_tables || want_ep_aux_tables) {
    st.d_expert_ptrs.assign(static_cast<size_t>(nl), nullptr);
    if (any_layer_two_tier) st.d_expert_tiers.assign(static_cast<size_t>(nl), nullptr);
    std::vector<const uint8_t*> h_ptrs(Config::kNumRoutedExperts, nullptr);
    std::vector<uint8_t> h_tiers(Config::kNumRoutedExperts, 255u);
    bool ok = true;
    for (int li = 0; li < nl; ++li) {
      const int l = st.l_begin + li;
      const uint8_t l_nt = st.layer_num_tiers[static_cast<size_t>(li)];
      const auto& l_dts = st.layer_tier_dtypes[static_cast<size_t>(li)];
      for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
        if (want_all_vram_tables) {
          if ((e % st.tp_size) == st.tp_rank) {
            h_ptrs[static_cast<size_t>(e)] = st.expert_pool.vram_ptr(l, e);
            if (!h_ptrs[static_cast<size_t>(e)]) ok = false;
            if (l_nt == 2u) {
              const DType edt = st.expert_pool.vram_dtype_of(l, e);
              h_tiers[static_cast<size_t>(e)] = (edt == l_dts[0]) ? 0u : 1u;
            }
          } else {
            h_ptrs[static_cast<size_t>(e)] = nullptr;
            h_tiers[static_cast<size_t>(e)] = 255u;
          }
        } else {
          const uint8_t* vp = st.expert_pool.vram_ptr(l, e);
          h_ptrs[static_cast<size_t>(e)] = vp;
          if (l_nt == 2u) {
            if (vp != nullptr) {
              const DType edt = st.expert_pool.vram_dtype_of(l, e);
              h_tiers[static_cast<size_t>(e)] = (edt == l_dts[0]) ? 0u : 1u;
            } else {
              h_tiers[static_cast<size_t>(e)] = 255u;
            }
          }
        }
      }
      const uint8_t** dp = dev_alloc_zero<const uint8_t*>(Config::kNumRoutedExperts, st.dev_allocs);
      if (!dp || cudaMemcpy(dp, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
        ok = false;
        break;
      }
      st.d_expert_ptrs[static_cast<size_t>(li)] = dp;
      if (l_nt == 2u) {
        uint8_t* dt_dev = dev_alloc_zero<uint8_t>(Config::kNumRoutedExperts, st.dev_allocs);
        if (!dt_dev || cudaMemcpy(dt_dev, h_tiers.data(), h_tiers.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
          ok = false;
          break;
        }
        st.d_expert_tiers[static_cast<size_t>(li)] = dt_dev;
      }
    }
    if (ok) {
      constexpr int kMaxTasks = Config::kMaxSpecWindow * Config::kNumExpertsPerTok;
      st.d_gpu_tasks = dev_alloc_zero<uint8_t>(static_cast<size_t>(kMaxTasks) * sizeof(kern::HotExpertTask), st.dev_allocs);
      st.d_gpu_tok_ids = dev_alloc_zero<int32_t>(kMaxTasks, st.dev_allocs);
      st.d_gpu_tok_wts = dev_alloc_zero<float>(kMaxTasks, st.dev_allocs);
      st.d_gpu_scratch_inter = dev_alloc_zero<float>(static_cast<size_t>(kMaxTasks) * Config::kMoeInterDim, st.dev_allocs);
      if (st.d_gpu_tasks && st.d_gpu_tok_ids && st.d_gpu_tok_wts && st.d_gpu_scratch_inter) {
        st.uniform_vram_dtype = st.layer_tier_dtypes[0][0];
        st.all_vram_gpu_moe = want_all_vram_tables;
        st.gpu_moe_tables_bound = true;
        st.expert_pool.bind_gpu_expert_tables(st.d_expert_ptrs, st.d_expert_tiers,
                                              st.layer_tier_dtypes, st.layer_num_tiers);
      }
    }
  }
  return true;
}

bool Ds41StagePipeline::init_expert_pools_parallel(
    const std::vector<StageGpu*>& stage_list,
    const std::vector<LocalAuxGpu*>& aux_list,
    const std::vector<std::vector<uint8_t>>* stage_masks,
    const std::vector<uint64_t>* stage_budgets,
    const std::vector<std::vector<uint8_t>>* aux_masks,
    const std::vector<uint64_t>* aux_budgets,
    const std::vector<uint32_t>* pop_ptr,
    std::string* err,
    const std::vector<int8_t>* remote_gpu_of_expert,
    DType remote_max_dtype) {
  // Pre-warm lazy static singletons on main thread before spawning parallel GPU loader threads (zero data races).
  (void)cpu_moe_num_numa_nodes();
  (void)cpu_moe_use_vtq3_compact();
  (void)cpu_moe_max_nt();

  const bool do_remote = (remote_aux_ != nullptr && remote_aux_->is_connected() && remote_gpu_of_expert != nullptr);
  const size_t total_jobs = stage_list.size() + aux_list.size() + (do_remote ? 1ULL : 0ULL);
  if (total_jobs == 0) return true;

  // Single-GPU fast path: run inline without thread spawn overhead.
  if (total_jobs == 1 && stage_list.size() == 1) {
    const std::vector<uint8_t>* mask_p = (stage_masks && !stage_masks->empty()) ? &(*stage_masks)[0] : nullptr;
    const uint64_t bud = (stage_budgets && !stage_budgets->empty()) ? (*stage_budgets)[0] : 0ULL;
    return init_stage_expert_pool(*stage_list[0], pop_ptr, err, mask_p, bud);
  }

  std::atomic<bool> all_ok{true};
  std::mutex err_mu;
  std::string first_err;
  auto record_err = [&](const std::string& msg) {
    all_ok.store(false, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_err.empty()) first_err = msg;
  };

  std::vector<std::thread> workers;
  workers.reserve(total_jobs);
  ColdRamBudgetCoord cold_coord;
  cold_coord.expected_participants = static_cast<int>(stage_list.size());
  ColdRamBudgetCoord* const coord_ptr = (stage_list.size() > 1) ? &cold_coord : nullptr;

  for (size_t i = 0; i < stage_list.size(); ++i) {
    StageGpu* st_ptr = stage_list[i];
    const std::vector<uint8_t>* mask_p = (stage_masks && i < stage_masks->size()) ? &(*stage_masks)[i] : nullptr;
    const uint64_t bud = (stage_budgets && i < stage_budgets->size()) ? (*stage_budgets)[i] : 0ULL;
    workers.emplace_back([this, st_ptr, mask_p, bud, pop_ptr, coord_ptr, &record_err]() {
      std::string lerr;
      if (!init_stage_expert_pool(*st_ptr, pop_ptr, &lerr, mask_p, bud, coord_ptr)) {
        record_err(lerr.empty() ? ("GPU " + std::to_string(st_ptr->dev) + " expert pool init failed") : lerr);
      }
    });
  }

  for (size_t i = 0; i < aux_list.size(); ++i) {
    LocalAuxGpu* aux_ptr = aux_list[i];
    const std::vector<uint8_t>* mask_p = (aux_masks && i < aux_masks->size()) ? &(*aux_masks)[i] : nullptr;
    const uint64_t bud = (aux_budgets && i < aux_budgets->size()) ? (*aux_budgets)[i] : 0ULL;
    workers.emplace_back([this, aux_ptr, mask_p, bud, pop_ptr, &record_err]() {
      cudaSetDevice(aux_ptr->dev);
      std::string lerr;
      if (!aux_ptr->expert_pool.init(aux_ptr->dev, cfg_.l_begin, cfg_.l_end, shard_, bud,
                                     expert_dtype_, pop_ptr, /*pin_host_ram=*/false, &lerr,
                                     /*ep_rank=*/0, /*ep_size=*/1, mask_p, /*vram_only_aux=*/true,
                                     /*forbid_lossy_vram_pack=*/cfg_.strict_lossless)) {
        record_err(lerr.empty() ? ("Local Aux GPU " + std::to_string(aux_ptr->dev) + " expert pool init failed") : lerr);
      }
    });
  }

  if (do_remote) {
    workers.emplace_back([this, remote_gpu_of_expert, remote_max_dtype, &record_err]() {
      std::string rerr;
      if (!remote_aux_->load_experts(shard_, cfg_.l_begin, cfg_.l_end, remote_max_dtype,
                                     *remote_gpu_of_expert, &rerr)) {
        record_err(rerr.empty() ? "Remote 40GbE aux load_experts failed" : rerr);
      }
    });
  }

  for (auto& th : workers) {
    if (th.joinable()) th.join();
  }

  if (!all_ok.load(std::memory_order_relaxed)) {
    if (err) *err = first_err;
    return false;
  }
  return true;
}

bool Ds41StagePipeline::init(const PipelineConfig& cfg, std::string* err) {
  const auto t_init_start = std::chrono::steady_clock::now();
  shutdown();
  cfg_ = cfg;
  if (cfg_.strict_lossless) {
    auto env_non_empty = [](const char* k) -> const char* {
      const char* v = std::getenv(k);
      return (v && *v) ? v : nullptr;
    };
    if (const auto b = parse_env_bool("VXDS_FP8_LM_HEAD"); b.has_value() && *b) {
      if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VXDS_FP8_LM_HEAD=") + env_non_empty("VXDS_FP8_LM_HEAD");
      return false;
    }
    if (const auto b = parse_env_bool("VXDS_FP8_MARKOV_HEAD"); b.has_value() && *b) {
      if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VXDS_FP8_MARKOV_HEAD=") + env_non_empty("VXDS_FP8_MARKOV_HEAD");
      return false;
    }
    if (const char* v = env_non_empty("VXDS_SMART_VRAM_NV3"); v && std::atoi(v) > 0) {
      if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VXDS_SMART_VRAM_NV3=") + v;
      return false;
    }
    if (const auto b = parse_env_bool("VX_DS41_EXACT_HEAD"); b.has_value() && !*b) {
      if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VX_DS41_EXACT_HEAD=") + env_non_empty("VX_DS41_EXACT_HEAD");
      return false;
    }
    if (const auto b = parse_env_bool("VXDS_LL128"); b.has_value() && *b) {
      if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VXDS_LL128=") + env_non_empty("VXDS_LL128");
      return false;
    }
    const bool has_aux_peer = !cfg_.aux_peer.empty() || (env_non_empty("VXDS_AUX_PEER") != nullptr);
    if (has_aux_peer) {
      if (const auto b = parse_env_bool("VXDS_REMOTE_AUX_FP32"); b.has_value() && !*b) {
        if (err) *err = std::string("strict_lossless (--mode exact/lossless) forbids VXDS_REMOTE_AUX_FP32=") + env_non_empty("VXDS_REMOTE_AUX_FP32");
        return false;
      }
    }
    cfg_.exact_head = true;
  }
  actual_exact_head_ = cfg_.exact_head;
  ll8_flag_ = 0;
  ll8_slot_ = 0;
  bool env_ll8 = true;
  if (const char* e = std::getenv("VXDS_LL8"); e && *e) {
    env_ll8 = (std::atoi(e) != 0);
  }
  bool env_ll16 = true;
  if (const char* e = std::getenv("VXDS_LL16"); e && *e) {
    env_ll16 = (std::atoi(e) != 0);
  }
  bool env_ll128 = false;
  if (const char* e = std::getenv("VXDS_LL128"); e && *e) {
    env_ll128 = (std::atoi(e) != 0);
  }
  collective_mode_ = ds41_resolve_collective_mode(cfg_.strict_lossless, env_ll8, env_ll16, env_ll128);
  ll8_enabled_ = (collective_mode_ != Ds41CollectiveMode::P2pPull);
  ll16_enabled_ = (collective_mode_ == Ds41CollectiveMode::Ll16);
  ll128_enabled_ = (collective_mode_ == Ds41CollectiveMode::Ll128Bf16);
  cuda_graph_enabled_ = true;
  if (const char* env_cg = std::getenv("VXDS_CUDA_GRAPH"); env_cg && *env_cg) {
    cuda_graph_enabled_ = (std::atoi(env_cg) != 0);
  }
  split_graphs_enabled_ = true;
  if (const char* env_sg = std::getenv("VXDS_SPLIT_GRAPHS"); env_sg && *env_sg) {
    split_graphs_enabled_ = (std::atoi(env_sg) != 0);
  }
  adaptive_tree_enabled_ = true;
  if (const char* env_at = std::getenv("VXDS_ADAPTIVE_TREE"); env_at && *env_at) {
    adaptive_tree_enabled_ = (std::atoi(env_at) != 0);
  }
  base_tree_max_m_ = 8;
  decode_acc_ema_ = 4.5;
  decode_acc_steps_ = 0;
  micro_prof_enabled_ = vxds_profile_enabled();
  micro_prof_.reset(micro_prof_enabled_);
  aux_ring_slot_ = 0;
  // Wave G.2: Default super-chunk prefill size = 2048 (4x fewer HBM2/DDR4 reads & cublasGemmEx TC activation at nt~64
  // with minimal ~0.5% VRAM headroom cost across NVLink4/LocalAux/RemoteAux; overridable via VXDS_PF_SUPER_CHUNK).
  pf_super_chunk_ = cfg_.collect_imatrix ? 0 : 2048;
  if (!cfg_.collect_imatrix) {
    if (const char* env_sc = std::getenv("VXDS_PF_SUPER_CHUNK"); env_sc && *env_sc) {
      const int v = std::atoi(env_sc);
      pf_super_chunk_ = (v <= 0) ? 0 : std::clamp(v, cfg_.max_chunk, 4096);
    }
  }
  if (pf_super_chunk_ <= cfg_.max_chunk) pf_super_chunk_ = 0;
  in_super_flush_ = false;
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  aux_p2p_enabled_ = true;
  if (const char* env_ap = std::getenv("VXDS_AUX_P2P"); env_ap && *env_ap) {
    aux_p2p_enabled_ = (std::atoi(env_ap) != 0);
  }
  dec_prof_ = DecodeStageProfile{};
  dec_prof_enabled_ = false;
  dec_prof_active_step_ = false;
  if (const char* env_dp = std::getenv("VXDS_DEC_PROFILE"); env_dp && *env_dp) {
    dec_prof_enabled_ = (std::atoi(env_dp) != 0);
  }
  set_runtime_tail_skip(cfg_.tail_skip);
  set_runtime_tail_skip_renorm(cfg_.tail_skip_renorm ? 1 : 0);
  set_runtime_w2_q8(cfg_.w2_q8 ? 1 : 0);
  if (!shard_.open_any(cfg.vxds_path, err, cfg.engram_meta_bin_path)) return false;
  if (!cfg.extra_vxds_path.empty()) {
    if (!shard_.open_extra_any(cfg.extra_vxds_path, err)) return false;
  }
  for (const auto& ep : cfg.extra_vxds_paths) {
    if (!ep.empty() && !shard_.open_extra_any(ep, err)) return false;
  }
  // Wave B.6: Optional priority overlay shard(s) (e.g. hot VTQ_T3 experts overriding base VTQ_T2 model!)
  if (const char* env_ov = std::getenv("VXDS_OVERLAY"); env_ov && *env_ov) {
    std::string spec(env_ov);
    size_t pos = 0;
    while (pos < spec.size()) {
      size_t sep = spec.find_first_of(",;", pos);
      if (sep == std::string::npos) sep = spec.size();
      std::string part = spec.substr(pos, sep - pos);
      pos = sep + 1;
      if (part.empty()) continue;
      if (!shard_.open_extra_any(std::filesystem::path(part), err, /*allow_override=*/true)) return false;
    }
  }

  auto finish_init = [&]() -> bool {
    if (tpep_enabled_ && tpep_stages_.size() == 4) {
      cudaSetDevice(tpep_stages_[0]->dev);
      if (cudaHostAlloc(&h_coll_gate_, sizeof(Ds41CollLaunchGate),
                        cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
          !h_coll_gate_) {
        h_coll_gate_ = nullptr;
        if (err) *err = "Ds41StagePipeline: cudaHostAllocMapped for collective launch gate failed";
        shutdown();
        return false;
      }
      *h_coll_gate_ = Ds41CollLaunchGate{};
      coll_gate_gen_ = 0u;
      coll_launch_aborted_ = false;
      pipeline_poisoned_ = false;
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
        void* dev_p = nullptr;
        if (cudaHostGetDevicePointer(&dev_p, h_coll_gate_, 0) != cudaSuccess || !dev_p) {
          if (err) {
            *err = "Ds41StagePipeline: cudaHostGetDevicePointer for collective gate failed on GPU " +
                   std::to_string(tpep_stages_[static_cast<size_t>(r)]->dev);
          }
          shutdown();
          return false;
        }
        d_coll_gate_[r] = static_cast<uint64_t*>(dev_p);
      }
    }
    // Wave B.1: Never evict GGUF expert mmap pages if any pool still references raw_cold_w1_ mmap pointers!
    bool any_raw_mmap_cold = false;
    for (const auto& st : stages_) any_raw_mmap_cold = any_raw_mmap_cold || st->expert_pool.has_raw_mmap_cold_refs();
    for (const auto& st : pre_tpep_stages_) any_raw_mmap_cold = any_raw_mmap_cold || st->expert_pool.has_raw_mmap_cold_refs();
    for (const auto& st : tpep_stages_) any_raw_mmap_cold = any_raw_mmap_cold || st->expert_pool.has_raw_mmap_cold_refs();
    for (const auto& st : post_stages_) any_raw_mmap_cold = any_raw_mmap_cold || st->expert_pool.has_raw_mmap_cold_refs();
    for (const auto& aux : local_aux_gpus_) any_raw_mmap_cold = any_raw_mmap_cold || aux->expert_pool.has_raw_mmap_cold_refs();
    if (cfg_.pin_host_ram && !any_raw_mmap_cold) {
      shard_.evict_expert_mmap_pages();
      if (dspark_) dspark_->evict_expert_mmap_pages();
    } else if (cfg_.pin_host_ram && any_raw_mmap_cold) {
      std::fprintf(stderr, "[ds41] Keeping expert mmap pages resident (raw_cold_w1_ active; VtqFast)\n");
    }
    const double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init_start).count();
    int nv4_slots = 0, pre_slots = 0, ser_slots = 0, aux_slots = 0, rem_slots = 0;
    bool any_s3 = false;
    for (const auto& st : stages_) {
      ser_slots += st->expert_pool.vram_slots();
      any_s3 = any_s3 || st->expert_pool.s3_promo_enabled();
    }
    for (const auto& st : post_stages_) {
      ser_slots += st->expert_pool.vram_slots();
      any_s3 = any_s3 || st->expert_pool.s3_promo_enabled();
    }
    for (const auto& st : pre_tpep_stages_) {
      pre_slots += st->expert_pool.vram_slots();
      any_s3 = any_s3 || st->expert_pool.s3_promo_enabled();
    }
    for (const auto& st : tpep_stages_) {
      nv4_slots += st->expert_pool.vram_slots();
      any_s3 = any_s3 || st->expert_pool.s3_promo_enabled();
    }
    for (const auto& aux : local_aux_gpus_) {
      aux_slots += aux->expert_pool.vram_slots();
    }
    if (remote_aux_ && remote_aux_->is_ready()) {
      rem_slots = remote_aux_->loaded_experts();
    }
    const int tot_vram = nv4_slots + pre_slots + ser_slots + aux_slots + rem_slots;
    const int tot_exp = std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts);
    const double pct = 100.0 * static_cast<double>(tot_vram) / static_cast<double>(tot_exp);
    if (dspark_ && dspark_->is_loaded()) {
      dspark_->set_collective_mode(collective_mode_);
      // Wave D.3: Volta sm_70 HMMA.884 / MoE lookup sweet spot is M=8 (override via VXDS_TREE_MAX_M)
      base_tree_max_m_ = 8;
      dspark_->set_default_tree_max_m(base_tree_max_m_);
    }
    std::ostringstream msg;
    msg << "[ds41] Loaded in " << std::fixed;
    msg.precision(1);
    msg << load_sec << "s | ";
    bool first = true;
    auto append_tier = [&](const std::string& label, int cnt) {
      if (cnt <= 0) return;
      if (!first) msg << " + ";
      msg << label << ": " << cnt;
      first = false;
    };
    if (tpep_enabled_) append_tier("NVLink4", nv4_slots);
    if (pre_tpep_enabled_) append_tier("TP+EP-2", pre_slots);
    if (!stages_.empty() || !post_stages_.empty()) append_tier("PP", ser_slots);
    if (!local_aux_gpus_.empty()) {
      append_tier("LocalAux" + std::to_string(local_aux_gpus_.size()), aux_slots);
    }
    if (remote_aux_ && remote_aux_->is_ready() && rem_slots > 0) {
      append_tier("RemoteAux" + std::to_string(remote_aux_->caps().n_gpus) + "(" + remote_aux_->peer_label() + ")",
                  rem_slots);
    }
    if (!first) msg << " = ";
    msg << tot_vram << "/" << tot_exp << " (" << pct << "% VRAM resident, S3-FIFO=" << (any_s3 ? "ON" : "off");
    if (ep_aux_mode_) {
      msg << ", waterfill=" << (balanced_waterfill_used_ ? "balanced" : (tier_waterfill_used_ ? "tier" : "prop"));
    }
    msg << ")";
    std::fprintf(stderr, "%s\n", msg.str().c_str());
    return true;
  };

  if (!detect_shard_expert_dtype(shard_, "layers." + std::to_string(cfg.l_begin) + ".ffn.experts.0", &expert_dtype_, err)) {
    shutdown();
    return false;
  }

  if (ensure_embed_host_f16(shard_, &embed_host_f16_, &embed_host_owned_, err)) {
    h_emb_pin_cap_ = std::max(cfg.max_chunk, 64);
    if (cudaMallocHost(&h_emb_pin_, static_cast<size_t>(h_emb_pin_cap_) * Config::kDim * sizeof(uint16_t)) != cudaSuccess ||
        !h_emb_pin_) {
      h_emb_pin_ = nullptr;
      h_emb_pin_cap_ = 0;
      if (err) *err = "cudaMallocHost failed for pinned embedding buffer";
      shutdown();
      return false;
    }
  } else if (!cfg.embed_for_dspark_path.empty()) {
    VxdsShard emb_sh;
    if (emb_sh.open(cfg.embed_for_dspark_path, nullptr) &&
        ensure_embed_host_f16(emb_sh, &embed_host_f16_, &embed_host_owned_, nullptr)) {
      // If F16 zero-copy was returned from `emb_sh`, copy into `embed_host_owned_` before `emb_sh` closes!
      if (embed_host_owned_.empty()) {
        embed_host_owned_.assign(embed_host_f16_, embed_host_f16_ + static_cast<size_t>(Config::kVocabSize) * Config::kDim);
        embed_host_f16_ = embed_host_owned_.data();
      }
      h_emb_pin_cap_ = std::max(cfg.max_chunk, 64);
      if (cudaMallocHost(&h_emb_pin_, static_cast<size_t>(h_emb_pin_cap_) * Config::kDim * sizeof(uint16_t)) != cudaSuccess ||
          !h_emb_pin_) {
        h_emb_pin_ = nullptr;
        h_emb_pin_cap_ = 0;
        if (err) *err = "cudaMallocHost failed for pinned DSpark embedding buffer";
        shutdown();
        return false;
      }
    }
  }

  bool has_engram_layer_weights = false;
  for (int el : Config::kEngramLayerIds) {
    if (el < cfg.l_begin || el >= cfg.l_end) continue;
    const std::string ep = "layers." + std::to_string(el) + ".engram.";
    if (shard_.find(ep + "wkv.weight") || shard_.find(ep + "wkv.qweight") ||
        shard_.find(ep + "q_weight") || shard_.find(ep + "k_weight") ||
        shard_.find(ep + "short_conv.weight")) {
      has_engram_layer_weights = true;
      break;
    }
  }
  if (has_engram_layer_weights && cfg.engram_path.empty()) {
    const auto allow_b = parse_env_bool("VXDS_ALLOW_NO_ENGRAM");
    const bool allow_no_engram = !cfg_.strict_lossless && allow_b.has_value() && *allow_b;
    if (!allow_no_engram) {
      if (err) {
        *err = "Checkpoint contains Engram projection layers (L1/L14) but no companion Engram GGUF/VXENGRAM table was provided" +
               std::string(cfg_.strict_lossless ? " (strict_lossless forbids disabling Engram)"
                                                : "; pass the Engram table path or set VXDS_ALLOW_NO_ENGRAM=1 to override");
      }
      shutdown();
      return false;
    }
    std::fprintf(stderr, "[ds41] WARNING: VXDS_ALLOW_NO_ENGRAM=1 set; continuing without Engram table despite L1/L14 Engram weights\n");
  }

  if (!cfg.engram_path.empty()) {
    const VxdsShard* eng_src = nullptr;
    if (cfg.engram_path == cfg.vxds_path) {
      eng_src = &shard_;
    } else {
      if (!engram_shard_.open(cfg.engram_path, err)) {
        shutdown();
        return false;
      }
      eng_src = &engram_shard_;
    }
    if (!engram_host_.init_from_shard(*eng_src, cfg.max_ctx, err)) {
      shutdown();
      return false;
    }
    has_engram_ = true;
    h_engram_pin_cap_ = std::max(cfg.max_chunk, 64);
    for (int i = 0; i < 2; ++i) {
      if (cudaMallocHost(&h_engram_pin_[i], static_cast<size_t>(h_engram_pin_cap_) * EngramHostRuntime::kOutDim * sizeof(uint16_t)) != cudaSuccess ||
          !h_engram_pin_[i]) {
        h_engram_pin_[i] = nullptr;
        if (err) *err = "cudaMallocHost failed for pinned Engram gather buffer";
        shutdown();
        return false;
      }
    }
    engram_pool_ = std::make_unique<EngramPrefetchPool>();
  }

  std::vector<int> gpus = cfg.gpu_ids;
  if (gpus.empty()) {
    int cnt = 0;
    cudaGetDeviceCount(&cnt);
    for (int i = 0; i < cnt; ++i) gpus.push_back(i);
  }
  if (gpus.empty()) {
    if (err) *err = "No CUDA GPUs available";
    return false;
  }

  // Guard CSA2 candidate_mask + d_idx_scores VRAM footprint (`max_chunk * (max_ctx + 16) * 5 bytes` per GPU):
  // auto-clamp `cfg_.max_chunk` down (to at least 64) if it would exceed 25% of minimum free VRAM across
  // selected GPUs, or fail cleanly with an actionable message mentioning --ctx / --chunk-max.
  {
    uint64_t min_free_vram = std::numeric_limits<uint64_t>::max();
    bool any_mem_ok = false;
    for (int d : gpus) {
      if (cudaSetDevice(d) != cudaSuccess) {
        (void)cudaGetLastError();
        continue;
      }
      size_t f_b = 0, t_b = 0;
      if (cudaMemGetInfo(&f_b, &t_b) == cudaSuccess) {
        min_free_vram = std::min<uint64_t>(min_free_vram, static_cast<uint64_t>(f_b));
        any_mem_ok = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (any_mem_ok && min_free_vram > 0) {
      const uint64_t ctx_cap = static_cast<uint64_t>(cfg_.max_ctx) + static_cast<uint64_t>(Config::kMaxSpecWindow);
      const uint64_t bytes_per_tok_row = ctx_cap * 5ULL;  // 1B candidate_mask + 4B d_idx_scores
      const uint64_t idx_bytes = static_cast<uint64_t>(cfg_.max_chunk) * bytes_per_tok_row;
      const uint64_t safe_cap = min_free_vram / 4ULL;
      if (idx_bytes > safe_cap) {
        const uint64_t min_chunk_bytes = 64ULL * bytes_per_tok_row;
        if (min_chunk_bytes > min_free_vram / 2ULL) {
          if (err) {
            *err = "CSA2 index/candidate buffers at --ctx " + std::to_string(cfg_.max_ctx) +
                   " --chunk-max " + std::to_string(cfg_.max_chunk) + " require " +
                   std::to_string(idx_bytes >> 20) + " MiB per GPU (minimum at chunk-max=64: " +
                   std::to_string(min_chunk_bytes >> 20) + " MiB), exceeding safe GPU VRAM headroom (" +
                   std::to_string(min_free_vram >> 20) + " MiB free); reduce --ctx or --chunk-max";
          }
          shutdown();
          return false;
        }
        int clamped = static_cast<int>(safe_cap / std::max<uint64_t>(1ULL, bytes_per_tok_row));
        clamped = (clamped / 64) * 64;
        clamped = std::clamp(clamped, 64, cfg_.max_chunk);
        if (clamped < cfg_.max_chunk) {
          std::fprintf(stderr,
                       "[ds41] WARNING: auto-clamping --chunk-max %d -> %d for --ctx %d so CSA2 index buffers "
                       "(%.1f MiB -> %.1f MiB) stay within safe VRAM headroom (min free %.1f MiB)\n",
                       cfg_.max_chunk, clamped, cfg_.max_ctx,
                       static_cast<double>(idx_bytes) / (1024.0 * 1024.0),
                       static_cast<double>(static_cast<uint64_t>(clamped) * bytes_per_tok_row) / (1024.0 * 1024.0),
                       static_cast<double>(min_free_vram) / (1024.0 * 1024.0));
          cfg_.max_chunk = clamped;
        }
      }
    }
  }

  std::vector<uint32_t> pop_order;
  const std::vector<uint32_t>* pop_ptr = nullptr;
  std::filesystem::path pop_path = cfg.popularity_path;
  if (pop_path.empty()) {
    if (const char* ep = std::getenv("VXDS_POPULARITY"); ep && *ep) {
      pop_path = ep;
    } else {
      std::error_code ec;
      const std::filesystem::path sibling = cfg.vxds_path.parent_path() / "deepseek_v41_popularity_L0_39.bin";
      const std::filesystem::path asset = "assets/deepseek_v41_popularity_L0_39.bin";
      if (std::filesystem::is_regular_file(sibling, ec)) pop_path = sibling;
      else if (std::filesystem::is_regular_file(asset, ec)) pop_path = asset;
    }
  }
  if (!pop_path.empty() && load_popularity_file(pop_path, &pop_order)) {
    pop_ptr = &pop_order;
  }

  bool force_pp = false;
  if (const char* env = std::getenv("VXDS_FORCE_PP"); env && *env) {
    force_pp = (std::atoi(env) != 0);
  }
  bool want_tpep = !force_pp;
  if (want_tpep) {
    if (const char* env = std::getenv("VXDS_NVLINK_TPEP"); env && *env) {
      want_tpep = (std::atoi(env) != 0);
    }
  }
  std::string aux_peer_spec = cfg.aux_peer;
  if (aux_peer_spec.empty()) {
    if (const char* env = std::getenv("VXDS_AUX_PEER"); env && *env) {
      aux_peer_spec = env;
    }
  }

  const int total_layers = cfg.l_end - cfg.l_begin;
  const bool is_encoder_range = (cfg.l_begin == 0 && cfg.l_end < Config::kNumLayers);
  const bool is_full_single_node = (cfg.l_begin == 0 && cfg.l_end == Config::kNumLayers);

  int nv4[4] = {-1, -1, -1, -1};
  std::vector<int> serial_gpus;

  auto load_dspark_on_tpep4 = [&]() -> bool {
    return try_load_dspark_tpep4(nv4, err);
  };

  // Codex R3 P1-02: Single shared host topology + layer-range planner (`ds41_select_host_topology`) used by BOTH
  // `vx plan` and `Ds41StagePipeline::init()` so every mode (4+K EP-Aux, pure TP+EP-4, VXDS_EP_AUX=0 hybrids, TP+EP-2,
  // and PP) selects identical card groups and layer ranges!
  Ds41TopologyChoice full_topo{};
  bool full_topo_nv4_ok = false;
  if (is_full_single_node) {
    const Ds41TopologyInput tin = probe_live_topology_input(
        gpus, !cfg.dspark_path.empty(), !cfg.vision_path.empty(), cfg.collect_imatrix, !aux_peer_spec.empty());
    full_topo = ds41_select_host_topology(tin);
    if (!full_topo.ok) {
      if (err) *err = full_topo.error.empty() ? "Invalid DeepSeek-V4.1 host topology" : full_topo.error;
      shutdown();
      return false;
    }
    if (full_topo.tpep4_indices.size() == 4) {
      for (int r = 0; r < 4; ++r) nv4[r] = gpus[static_cast<size_t>(full_topo.tpep4_indices[static_cast<size_t>(r)])];
      full_topo_nv4_ok = check_and_enable_p2p_clique_4(nv4);
    }
  }

  // Wave 2: Generalized Local `4+K` EP-Aux (`4x NVLink Primary` + `K` Local PCIe Aux GPUs) +
  // Optional 2-Server `40 GbE QSFP` Remote EP-Aux (`4+K+R`, e.g. `9x V100` `4+2+3`) with Global Top-K Waterfill!
  // Default ON when a 4-GPU NVLink clique + (1..K local PCIe GPUs OR remote `--aux-peer`/`VXDS_AUX_PEER`) exist;
  // set `VXDS_EP_AUX=0` to preserve legacy `L0..L7` PP mode for exact A/B benchmarking.
  if (is_full_single_node && full_topo.kind == Ds41TopologyKind::TpEp4LocalAux && full_topo_nv4_ok) {
    serial_gpus.clear();
    for (int ai : full_topo.aux_indices) serial_gpus.push_back(gpus[static_cast<size_t>(ai)]);
    if (!serial_gpus.empty() || !aux_peer_spec.empty()) {
      // 1. Initialize 4x NVLink Primary GPUs for ALL 40 layers L0..L39 (deferring expert pools until Waterfill).
      tpep_stages_.reserve(4);
      for (int r = 0; r < 4; ++r) {
        auto st = std::make_unique<StageGpu>();
        if (!init_stage_gpu(*st, nv4[r], 0, Config::kNumLayers, r, 4,
                            (r == 0), true, pop_ptr, err, /*defer_expert_pool=*/true)) {
          shutdown();
          return false;
        }
        tpep_stages_.push_back(std::move(st));
      }
      tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);
      if (!load_dspark_on_tpep4()) {
        shutdown();
        return false;
      }

      // 2. Allocate lightweight activation/output scratch on every Local PCIe Aux GPU (zero dense/KV/DSpark/Vision!).
      const int K = static_cast<int>(serial_gpus.size());
      const int aux_init_m = std::max(std::max(cfg.max_chunk, 64), pf_super_chunk_);
      local_aux_gpus_.reserve(static_cast<size_t>(K));
      for (int a = 0; a < K; ++a) {
        auto aux = std::make_unique<LocalAuxGpu>();
        aux->dev = serial_gpus[static_cast<size_t>(a)];
        aux->aux_idx = a;
        aux->max_m = aux_init_m;
        cudaSetDevice(aux->dev);
        const size_t xb = static_cast<size_t>(aux_init_m) * Config::kDim * sizeof(__half);
        const size_t yb = static_cast<size_t>(aux_init_m) * Config::kDim * sizeof(float);
        if (cudaStreamCreateWithFlags(&aux->stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&aux->done_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&aux->preload_done_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaMalloc(&aux->d_x, xb) != cudaSuccess ||
            cudaMalloc(&aux->d_y, yb) != cudaSuccess ||
            cudaMallocHost(&aux->h_y_pin, yb) != cudaSuccess) {
          if (err) *err = "Failed to allocate Local PCIe Aux GPU " + std::to_string(aux->dev) + " scratch buffers";
          destroy_local_aux_gpu(*aux);
          shutdown();
          return false;
        }
        aux->p2p_to_st0 = try_enable_p2p(tpep_stages_[0]->dev, aux->dev);
        aux->p2p_from_st0 = try_enable_p2p(aux->dev, tpep_stages_[0]->dev);
        if (aux->p2p_to_st0) {
          cudaSetDevice(tpep_stages_[0]->dev);
          if (cudaEventCreateWithFlags(&aux->p2p_read_ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            aux->p2p_read_ev = nullptr;
            aux->p2p_to_st0 = false;
          }
        }
        // Wave G.2b: distribute super-chunk LocalAux P2P across NVLink4 ranks (aux[a] <-> rank a%4)
        // so dual PCIe x8 LocalAux GPUs transfer 40 MiB y / 20 MiB x concurrently instead of serializing on rank 0!
        aux->p2p_sup_rank = 0;
        aux->p2p_sup_dev = -1;
        aux->p2p_from_sup_rank = aux->p2p_from_st0;
        if (a > 0 && tpep_stages_.size() > 1) {
          const int dst_r = static_cast<int>(a % tpep_stages_.size());
          if (dst_r > 0 && try_enable_p2p(tpep_stages_[static_cast<size_t>(dst_r)]->dev, aux->dev)) {
            cudaSetDevice(tpep_stages_[static_cast<size_t>(dst_r)]->dev);
            if (cudaEventCreateWithFlags(&aux->p2p_sup_read_ev, cudaEventDisableTiming) == cudaSuccess) {
              aux->p2p_sup_rank = dst_r;
              aux->p2p_sup_dev = tpep_stages_[static_cast<size_t>(dst_r)]->dev;
              aux->p2p_from_sup_rank = try_enable_p2p(aux->dev, tpep_stages_[static_cast<size_t>(dst_r)]->dev);
            } else {
              cudaGetLastError();
              aux->p2p_sup_read_ev = nullptr;
            }
          }
        }
        // Wave B.3: 4-slot Direct-PUSH decode ring (`M <= kMaxSpecWindow`) on Local Aux + rank 0 receive ring
        if (a < kMaxLocalAuxFold) {
          cudaSetDevice(aux->dev);
          constexpr size_t kRingXBytes = static_cast<size_t>(Config::kMaxSpecWindow) * Config::kDim * sizeof(__half);
          constexpr size_t kRingYBytes = static_cast<size_t>(Config::kMaxSpecWindow) * Config::kDim * sizeof(float);
          bool ring_ok = true;
          for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
            if (cudaMalloc(&aux->d_x_ring[s], kRingXBytes) != cudaSuccess ||
                cudaMalloc(&aux->d_y_ring[s], kRingYBytes) != cudaSuccess ||
                cudaEventCreateWithFlags(&aux->ring_done_ev[s], cudaEventDisableTiming) != cudaSuccess) {
              cudaGetLastError();
              ring_ok = false;
              break;
            }
          }
          if (ring_ok) {
            auto& st0 = *tpep_stages_[0];
            cudaSetDevice(st0.dev);
            bool st0_ev_ok = true;
            for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
              if (cudaEventCreateWithFlags(&st0.aux_recv_free_ev[a][s], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                st0_ev_ok = false;
                break;
              }
            }
            if (st0_ev_ok && aux->p2p_to_st0) {
              bool recv_ok = true;
              for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
                if (cudaMalloc(&st0.d_aux_recv_ring[a][s], kRingYBytes) != cudaSuccess) {
                  cudaGetLastError();
                  recv_ok = false;
                  break;
                }
              }
              if (!recv_ok) {
                for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
                  if (st0.d_aux_recv_ring[a][s]) { cudaFree(st0.d_aux_recv_ring[a][s]); st0.d_aux_recv_ring[a][s] = nullptr; }
                }
              }
            }
            if (st0_ev_ok && (!aux->p2p_to_st0 || st0.d_aux_recv_ring[a][0] == nullptr)) {
              bool map_ok = true;
              for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
                if (cudaHostAlloc(&aux->h_y_map_ring[s], kRingYBytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&aux->d_y_map_st0[s], aux->h_y_map_ring[s], 0) != cudaSuccess) {
                  cudaGetLastError();
                  map_ok = false;
                  break;
                }
              }
              if (map_ok) {
                aux->ring_mapped_ok = true;
              } else {
                for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
                  if (aux->h_y_map_ring[s]) { cudaFreeHost(aux->h_y_map_ring[s]); aux->h_y_map_ring[s] = nullptr; }
                  aux->d_y_map_st0[s] = nullptr;
                }
              }
            }
          } else {
            cudaSetDevice(aux->dev);
            for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) {
              if (aux->d_x_ring[s]) { cudaFree(aux->d_x_ring[s]); aux->d_x_ring[s] = nullptr; }
              if (aux->d_y_ring[s]) { cudaFree(aux->d_y_ring[s]); aux->d_y_ring[s] = nullptr; }
              if (aux->ring_done_ev[s]) { cudaEventDestroy(aux->ring_done_ev[s]); aux->ring_done_ev[s] = nullptr; }
            }
          }
        }
        local_aux_gpus_.push_back(std::move(aux));
      }

      // 3. Determine exact per-expert dtype & 256B-aligned slab bytes across L0..L39 (Wave B.6 mixed-tier byte waterfill!).
      constexpr int kTotExperts = Config::kNumLayers * Config::kNumRoutedExperts;
      std::vector<uint64_t> exp_slab_al(kTotExperts, 0ULL);
      std::vector<DType> exp_dt(kTotExperts, expert_dtype_);
      DType max_exp_dtype = expert_dtype_;
      size_t max_exp_slab = GpuExpertPool::slab_bytes_for_dtype(expert_dtype_);
      bool model_has_vtq = is_vtq_dtype(expert_dtype_);
      uint64_t total_exp_bytes = 0ULL;
      for (int l = 0; l < Config::kNumLayers; ++l) {
        const std::string prefix = "layers." + std::to_string(l) + ".ffn.experts.";
        for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
          const std::string base = prefix + std::to_string(e);
          DType dt = expert_dtype_;
          if (const TensorView* tvp = shard_.find(base + ".packed")) {
            dt = tvp->dtype;
          } else if (const TensorView* tv1 = shard_.find(base + ".w1.weight")) {
            dt = (tv1->dtype == DType::FP4_E2M1_X2) ? DType::MXFP4_BLK32 : tv1->dtype;
          }
          const size_t sb = GpuExpertPool::slab_bytes_for_dtype(dt);
          const uint64_t sb_al = (static_cast<uint64_t>(sb) + 255ULL) & ~255ULL;
          const size_t key_idx = static_cast<size_t>(l * Config::kNumRoutedExperts + e);
          exp_slab_al[key_idx] = sb_al;
          exp_dt[key_idx] = dt;
          if (is_vtq_dtype(dt)) model_has_vtq = true;
          total_exp_bytes += sb_al;
          if (sb > max_exp_slab) {
            max_exp_slab = sb;
            max_exp_dtype = dt;
          }
        }
      }
      const double avg_slab_b = std::max(1.0, static_cast<double>(total_exp_bytes) / static_cast<double>(kTotExperts));

      // 4. Optional Remote 40GbE QSFP Aux Peer (`VXDS_AUX_PEER` / `--aux-peer`).
      const int remote_max_chunk = std::max(cfg_.max_chunk, pf_super_chunk_);
      int R = 0;
      if (!aux_peer_spec.empty()) {
        std::string peer_host;
        uint16_t peer_port = 29410;
        if (!parse_aux_peer_spec(aux_peer_spec, &peer_host, &peer_port)) {
          if (err) *err = "Invalid --aux-peer / VXDS_AUX_PEER spec: '" + aux_peer_spec + "'";
          shutdown();
          return false;
        }
        remote_aux_ = std::make_unique<RemoteAuxClient>();
        remote_aux_->set_strict_lossless(cfg_.strict_lossless);
        remote_aux_->set_allow_w2_q8(!cfg_.strict_lossless && cfg_.w2_q8);
        remote_aux_->set_has_vtq_model(model_has_vtq);
        remote_aux_->set_vtq_cublas_min_nt(kern::vtq_cublas_min_nt());
        remote_aux_->set_vtq_prefill_f16(kern::vtq_prefill_f16_enabled());
        if (!remote_aux_->connect_and_probe(peer_host, peer_port, max_exp_dtype,
                                            Config::kDim, Config::kMoeInterDim, remote_max_chunk, err)) {
          shutdown();
          return false;
        }
        R = remote_aux_->caps().n_gpus;
      }

      // 5. Query exact usable VRAM bytes across ALL G = 4 + K + R GPUs (exact byte accounting instead of worst-case slab!).
      bool want_s3 = true;
      if (const char* env_s3 = std::getenv("VXDS_S3_PROMO"); env_s3 && *env_s3) {
        want_s3 = (std::atoi(env_s3) != 0);
      }
      const bool s3_est = want_s3;

      const int G = 4 + K + R;
      std::vector<uint64_t> nv_budgets(4, 0ULL);
      std::vector<uint64_t> aux_budgets(static_cast<size_t>(K), 0ULL);
      std::vector<uint64_t> cap_bytes(static_cast<size_t>(G), 0ULL);
      std::vector<double> est_slots(static_cast<size_t>(G), 0.0);
      for (int r = 0; r < 4; ++r) {
        nv_budgets[static_cast<size_t>(r)] = compute_stage_vram_budget(*tpep_stages_[static_cast<size_t>(r)]);
        cap_bytes[static_cast<size_t>(r)] =
            GpuExpertPool::estimate_usable_vram_bytes(nv_budgets[static_cast<size_t>(r)], max_exp_dtype, false, s3_est);
        est_slots[static_cast<size_t>(r)] = static_cast<double>(cap_bytes[static_cast<size_t>(r)]) / avg_slab_b;
      }
      for (int a = 0; a < K; ++a) {
        aux_budgets[static_cast<size_t>(a)] = compute_aux_vram_budget(*local_aux_gpus_[static_cast<size_t>(a)], max_exp_slab);
        cap_bytes[static_cast<size_t>(4 + a)] =
            GpuExpertPool::estimate_usable_vram_bytes(aux_budgets[static_cast<size_t>(a)], max_exp_dtype, true, false);
        est_slots[static_cast<size_t>(4 + a)] = static_cast<double>(cap_bytes[static_cast<size_t>(4 + a)]) / avg_slab_b;
      }
      const bool vtq_pf16_en = kern::vtq_prefill_f16_enabled();
      {
        const uint32_t rem_caps_for_res = remote_aux_ ? remote_aux_->caps().cap_flags : 0u;
        const bool reserve_remote_vtq =
            model_has_vtq && remote_aux_ &&
            ds41_remote_worker_allows_vtq(max_exp_dtype, rem_caps_for_res, cfg_.strict_lossless, vtq_pf16_en);
        const uint64_t rem_res = remote_aux_gpu_reserve_bytes(
            max_exp_dtype, Config::kDim, Config::kMoeInterDim, remote_max_chunk,
            static_cast<uint64_t>(max_exp_slab), reserve_remote_vtq);
        for (int rg = 0; rg < R; ++rg) {
          const uint64_t fb = remote_aux_->caps().free_bytes[rg];
          cap_bytes[static_cast<size_t>(4 + K + rg)] = (fb > rem_res) ? (fb - rem_res) : 0ULL;
          est_slots[static_cast<size_t>(4 + K + rg)] = static_cast<double>(cap_bytes[static_cast<size_t>(4 + K + rg)]) / avg_slab_b;
        }
      }

      // 6. Global Top-K Popularity Waterfill across ALL 4 + K + R GPUs tracking exact per-expert byte strides!
      std::vector<uint32_t> global_order;
      global_order.reserve(kTotExperts);
      std::vector<uint8_t> seen(kTotExperts, 0);
      if (pop_ptr != nullptr) {
        for (uint32_t key : *pop_ptr) {
          if (key < static_cast<uint32_t>(kTotExperts) && !seen[key]) {
            seen[key] = 1;
            global_order.push_back(key);
          }
        }
      }
      for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
        for (int l = 0; l < Config::kNumLayers; ++l) {
          const uint32_t key = static_cast<uint32_t>(l * Config::kNumRoutedExperts + e);
          if (!seen[key]) {
            seen[key] = 1;
            global_order.push_back(key);
          }
        }
      }

      std::vector<double> exp_hot_w(kTotExperts, 1.0);
      if (pop_ptr != nullptr) {
        std::array<int, Config::kNumLayers> layer_pop_rank{};
        layer_pop_rank.fill(0);
        for (uint32_t key : global_order) {
          const int l = static_cast<int>(key / static_cast<uint32_t>(Config::kNumRoutedExperts));
          const int rk = layer_pop_rank[static_cast<size_t>(l)]++;
          exp_hot_w[key] = 1.0 / (1.0 + 0.015 * static_cast<double>(rk));
        }
      }

      std::vector<uint64_t> rem_bytes = cap_bytes;
      std::vector<std::array<int, Config::kNumLayers>> layer_cnt(static_cast<size_t>(G));
      for (auto& lc : layer_cnt) lc.fill(0);
      std::vector<std::array<double, Config::kNumLayers>> layer_load(static_cast<size_t>(G));
      for (auto& ll : layer_load) ll.fill(0.0);

      expert_owner_.assign(kTotExperts, -1);
      cold_owner_rank_.assign(kTotExperts, -1);
      std::vector<std::vector<uint8_t>> nv_masks(4, std::vector<uint8_t>(kTotExperts, 0));
      std::vector<std::vector<uint8_t>> aux_masks(static_cast<size_t>(K), std::vector<uint8_t>(kTotExperts, 0));
      std::vector<int8_t> remote_gpu_of_expert(kTotExperts, -1);
      int total_remote_assigned = 0;

      uint64_t total_vram_bytes = 0ULL;
      for (int g = 0; g < G; ++g) total_vram_bytes += cap_bytes[static_cast<size_t>(g)];
      const double est_vram_frac = static_cast<double>(total_vram_bytes) /
                                   static_cast<double>(std::max<uint64_t>(1ULL, total_exp_bytes));

      bool tier_waterfill = true;
      bool tier_wf_explicit = false;
      if (const char* env_tw = std::getenv("VXDS_TIER_WATERFILL"); env_tw && *env_tw) {
        tier_waterfill = (std::atoi(env_tw) != 0);
        tier_wf_explicit = true;
      }
      // Wave D.2 / Wave F: Proportional 9-GPU Hot-Expert Load Balancing (`VXDS_AUX_BALANCE`, auto ON when >= 65% VRAM resident!)
      // Deep-offload configs (< 65% VRAM, e.g. 6x V100 VTQ-T3 @ 34.9%) keep `waterfill=tier` for max local VRAM hit rate.
      bool aux_balance = false;
      if (const char* env_ab = std::getenv("VXDS_AUX_BALANCE"); env_ab && *env_ab) {
        aux_balance = (std::atoi(env_ab) != 0) && (G > 4);
      } else if (!tier_wf_explicit) {
        aux_balance = (G > 4) && (est_vram_frac >= 0.65);
      }
      balanced_waterfill_used_ = aux_balance;
      tier_waterfill_used_ = !aux_balance && tier_waterfill;
      layer_has_local_aux_.assign(Config::kNumLayers, 0);
      layer_has_remote_aux_.assign(Config::kNumLayers, 0);

      // Codex R3 P0-4 + Codex R4 P0-2/P0-3: Unified capability-aware remote expert placement filter!
      //   - Mixed Q8 (strict_lossless + !kAuxCapSafeMixedQ8): forbid mixing MXFP4+NVFP3 on same (layer, remote_gpu).
      //   - Mixed VTQ (!is_vtq_dtype(max_exp_dtype) + !kAuxCapMixedVtqStaging): forbid remote VTQ (missing d_load_raw!).
      //   - VTQ Split-K parity (strict_lossless + !kAuxCapVtqLayerMSplitK): forbid remote VTQ on legacy worker.
      const uint32_t remote_cap_flags = remote_aux_ ? remote_aux_->caps().cap_flags : 0u;
      std::vector<std::array<uint8_t, Config::kNumLayers>> remote_q8_mask(static_cast<size_t>(R));
      for (auto& rm : remote_q8_mask) rm.fill(0u);

      auto commit_expert_gpu = [&](uint32_t key, int best_g, int l, uint64_t need_b) {
        rem_bytes[static_cast<size_t>(best_g)] -= need_b;
        ++layer_cnt[static_cast<size_t>(best_g)][static_cast<size_t>(l)];
        layer_load[static_cast<size_t>(best_g)][static_cast<size_t>(l)] += exp_hot_w[key];
        if (best_g < 4) {
          expert_owner_[key] = static_cast<int8_t>(best_g);
          nv_masks[static_cast<size_t>(best_g)][key] = 1;
        } else if (best_g < 4 + K) {
          const int a = best_g - 4;
          expert_owner_[key] = static_cast<int8_t>(4 + a);
          aux_masks[static_cast<size_t>(a)][key] = 1;
          layer_has_local_aux_[static_cast<size_t>(l)] = 1;
        } else {
          const int rg = best_g - (4 + K);
          expert_owner_[key] = 64;
          remote_gpu_of_expert[key] = static_cast<int8_t>(rg);
          layer_has_remote_aux_[static_cast<size_t>(l)] = 1;
          remote_q8_mask[static_cast<size_t>(rg)][static_cast<size_t>(l)] |= ds41_non_vtq_q8_bit(exp_dt[key]);
          ++total_remote_assigned;
        }
      };

      auto assign_tier = [&](int g_begin, int g_end, uint64_t min_unit_bytes = 0ULL) {
        if (g_begin >= g_end) return;
        const bool is_remote_tier = (g_begin == 4 + K && g_end == G && (g_end - g_begin) > 1);
        const int n_tier = g_end - g_begin;
        std::vector<int> tier_lcnt(static_cast<size_t>(n_tier), 0);
        std::vector<double> tier_lload(static_cast<size_t>(n_tier), 0.0);
        std::vector<uint64_t> eff_rem(static_cast<size_t>(n_tier), 0ULL);
        for (uint32_t key : global_order) {
          if (expert_owner_[key] >= 0) continue;
          const uint64_t need_b = std::max(exp_slab_al[key], min_unit_bytes);
          const int l = static_cast<int>(key / static_cast<uint32_t>(Config::kNumRoutedExperts));
          int best_g = -1;
          if (is_remote_tier) {
            // Extreme Squeeze Wave 1: Compute-weighted LPT load balancing across heterogeneous RemoteAux GPUs
            // (e.g. epyc2 16G+16G+32G) so all 3 cards equalize both count and hot-token load before 32G tail spill!
            for (int ti = 0; ti < n_tier; ++ti) {
              tier_lcnt[static_cast<size_t>(ti)] = layer_cnt[static_cast<size_t>(g_begin + ti)][static_cast<size_t>(l)];
              tier_lload[static_cast<size_t>(ti)] = layer_load[static_cast<size_t>(g_begin + ti)][static_cast<size_t>(l)];
              const bool dt_ok = ds41_remote_gpu_accepts_dtype(
                  remote_q8_mask[static_cast<size_t>(ti)][static_cast<size_t>(l)],
                  exp_dt[key], max_exp_dtype, remote_cap_flags, cfg_.strict_lossless, vtq_pf16_en);
              eff_rem[static_cast<size_t>(ti)] = dt_ok ? rem_bytes[static_cast<size_t>(g_begin + ti)] : 0ULL;
            }
            const int rel = ds41_select_balanced_remote_gpu(
                n_tier, eff_rem.data(), cap_bytes.data() + g_begin, tier_lcnt.data(), need_b, tier_lload.data());
            if (rel >= 0) best_g = g_begin + rel;
          } else {
            double best_ratio = 1e30;
            double best_rem_frac = -1.0;
            for (int g = g_begin; g < g_end; ++g) {
              if (rem_bytes[static_cast<size_t>(g)] < need_b || cap_bytes[static_cast<size_t>(g)] == 0ULL) continue;
              if (g >= 4 + K &&
                  !ds41_remote_gpu_accepts_dtype(
                      remote_q8_mask[static_cast<size_t>(g - (4 + K))][static_cast<size_t>(l)],
                      exp_dt[key], max_exp_dtype, remote_cap_flags, cfg_.strict_lossless, vtq_pf16_en)) {
                continue;
              }
              const double denom = std::max(1.0, est_slots[static_cast<size_t>(g)]);
              const double ratio = static_cast<double>(layer_cnt[static_cast<size_t>(g)][static_cast<size_t>(l)]) / denom;
              const double rem_frac = static_cast<double>(rem_bytes[static_cast<size_t>(g)]) /
                                      static_cast<double>(cap_bytes[static_cast<size_t>(g)]);
              if (best_g < 0 || ratio + 1e-12 < best_ratio ||
                  (std::abs(ratio - best_ratio) <= 1e-12 && rem_frac > best_rem_frac + 1e-12)) {
                best_ratio = ratio;
                best_rem_frac = rem_frac;
                best_g = g;
              }
            }
          }
          if (best_g < 0) continue;  // Smaller VTQ_T2 experts further down global_order may still fit!
          commit_expert_gpu(key, best_g, l, need_b);
        }
      };

      int s3_pin_pct = 80;
      if (const char* env_pin = std::getenv("VXDS_S3_PIN_PCT"); env_pin && *env_pin) {
        s3_pin_pct = std::clamp(std::atoi(env_pin), 0, 100);
      }
      if (aux_balance) {
        // Wave D.5: Smooth per-layer weighted deficit round-robin across local NVLink4 (1.0 ea) + LocalAux (1.0 ea),
        // keeping RemoteAux tier-filled with the coldest tail by default (`VXDS_REMOTE_AUX_WEIGHT=0.0`) so RDMA latency
        // never gets inflated by hot experts while NVLink4 sheds ~33% of hot compute onto zero-wait LocalAux2!
        double remote_weight = 0.0;
        if (const char* env_rw = std::getenv("VXDS_REMOTE_AUX_WEIGHT"); env_rw && *env_rw) {
          remote_weight = std::clamp(std::strtod(env_rw, nullptr), 0.0, 4.0);
        }
        const int g_bal_end = (remote_weight > 0.0) ? G : (4 + K);
        std::vector<double> gpu_w(static_cast<size_t>(g_bal_end), 1.0);
        for (int g = 4 + K; g < g_bal_end; ++g) gpu_w[static_cast<size_t>(g)] = remote_weight;
        std::vector<std::vector<double>> layer_def(
            static_cast<size_t>(Config::kNumLayers), std::vector<double>(static_cast<size_t>(g_bal_end), 0.0));
        for (uint32_t key : global_order) {
          if (expert_owner_[key] >= 0) continue;
          const uint64_t need_b = exp_slab_al[key];
          const int l = static_cast<int>(key / static_cast<uint32_t>(Config::kNumRoutedExperts));
          auto& ldef = layer_def[static_cast<size_t>(l)];
          double w_sum = 0.0;
          int best_g = -1;
          double best_def = -1e30;
          double best_rem_frac = -1.0;
          for (int g = 0; g < g_bal_end; ++g) {
            if (rem_bytes[static_cast<size_t>(g)] < need_b || cap_bytes[static_cast<size_t>(g)] == 0ULL) continue;
            if (g >= 4 + K &&
                !ds41_remote_gpu_accepts_dtype(
                    remote_q8_mask[static_cast<size_t>(g - (4 + K))][static_cast<size_t>(l)],
                    exp_dt[key], max_exp_dtype, remote_cap_flags, cfg_.strict_lossless, vtq_pf16_en)) {
              continue;
            }
            const double wg = gpu_w[static_cast<size_t>(g)];
            w_sum += wg;
            ldef[static_cast<size_t>(g)] += wg;
            const double dg = ldef[static_cast<size_t>(g)];
            const double rf = static_cast<double>(rem_bytes[static_cast<size_t>(g)]) /
                              static_cast<double>(cap_bytes[static_cast<size_t>(g)]);
            if (best_g < 0 || dg > best_def + 1e-12 ||
                (std::abs(dg - best_def) <= 1e-12 && rf > best_rem_frac + 1e-12)) {
              best_def = dg;
              best_rem_frac = rf;
              best_g = g;
            }
          }
          if (best_g < 0) continue;
          ldef[static_cast<size_t>(best_g)] -= w_sum;
          commit_expert_gpu(key, best_g, l, need_b);
        }
        if (g_bal_end < G) {
          assign_tier(g_bal_end, G);
        }
      } else if (tier_waterfill) {
        if (s3_est && G > 4 && total_vram_bytes < total_exp_bytes && s3_pin_pct < 100) {
          const uint64_t cold_bytes = total_exp_bytes - total_vram_bytes;
          const uint64_t cold_per_nv = (cold_bytes + 3ULL) / 4ULL;
          const uint64_t sb_unit = (static_cast<uint64_t>(max_exp_slab) + 255ULL) & ~255ULL;
          uint64_t dyn_bytes[4] = {};
          for (int r = 0; r < 4; ++r) {
            const uint64_t cr = cap_bytes[static_cast<size_t>(r)];
            uint64_t p_b = (cr * static_cast<uint64_t>(s3_pin_pct)) / 100ULL;
            uint64_t d_b = cr - p_b;
            if (cold_per_nv > 0ULL && d_b > cold_per_nv * uint64_t{2}) {
              d_b = std::min<uint64_t>(cr, std::max<uint64_t>(uint64_t{2} * sb_unit, cold_per_nv * uint64_t{2}));
              p_b = cr - d_b;
            }
            dyn_bytes[r] = d_b;
            rem_bytes[static_cast<size_t>(r)] = p_b;
          }
          assign_tier(0, 4);
          assign_tier(4, 4 + K);
          assign_tier(4 + K, G);
          // Wave E.2: Match GpuExpertPool Two-Region Arena Region-1 stride (max slab over non-pinned remaining experts!)
          uint64_t dyn_stride_est = 0ULL;
          for (uint32_t key : global_order) {
            if (expert_owner_[key] < 0 && exp_slab_al[key] > dyn_stride_est) {
              dyn_stride_est = exp_slab_al[key];
            }
          }
          for (int r = 0; r < 4; ++r) rem_bytes[static_cast<size_t>(r)] += dyn_bytes[r];
          assign_tier(0, 4, dyn_stride_est);
        } else {
          assign_tier(0, 4);
          assign_tier(4, 4 + K);
          assign_tier(4 + K, G);
        }
      } else {
        assign_tier(0, G);
      }

      // Assign all remaining CPU-cold experts (-1) uniquely to ONE NVLink rank (0..3) round-robin per layer
      // (mask value 2 = host-cold & S3-FIFO promotable) so host RAM has ZERO duplicate slabs!
      int cold_rr[Config::kNumLayers] = {};
      for (uint32_t key : global_order) {
        if (expert_owner_[key] >= 0) continue;
        const int l = static_cast<int>(key / static_cast<uint32_t>(Config::kNumRoutedExperts));
        const int r = cold_rr[l]++ & 3;
        cold_owner_rank_[key] = static_cast<int8_t>(r);
        nv_masks[static_cast<size_t>(r)][key] = 2;
      }

      if (remote_aux_ && total_remote_assigned == 0) {
        remote_aux_->shutdown();
        remote_aux_.reset();
      }
      remote_gpu_of_expert_ = (remote_aux_ && total_remote_assigned > 0) ? remote_gpu_of_expert : std::vector<int8_t>{};

      // 7. Load ALL 4 NVLink GPUs + K Local PCIe Aux GPUs + Remote 40GbE Worker CONCURRENTLY!
      ep_aux_mode_ = true;
      std::vector<StageGpu*> nv_ptrs;
      nv_ptrs.reserve(4);
      for (auto& st : tpep_stages_) nv_ptrs.push_back(st.get());
      std::vector<LocalAuxGpu*> aux_ptrs;
      aux_ptrs.reserve(local_aux_gpus_.size());
      for (auto& aux : local_aux_gpus_) aux_ptrs.push_back(aux.get());

      if (!init_expert_pools_parallel(
              nv_ptrs, aux_ptrs, &nv_masks, &nv_budgets, &aux_masks, &aux_budgets, pop_ptr, err,
              (remote_aux_ && total_remote_assigned > 0) ? &remote_gpu_of_expert : nullptr, max_exp_dtype)) {
        shutdown();
        return false;
      }

      tpep_enabled_ = true;
      term_is_tpep4_ = true;
      return finish_init();
    }
  }

  // Pure 4-GPU NVLink 2.0 TP+EP-4 single-node mode (e.g. GPUs {2,3,4,5}: L0..L39 + TP-4 lm_head + TP+EP-4 DSpark 3L!)
  if (is_full_single_node && full_topo.kind == Ds41TopologyKind::TpEp4 && full_topo_nv4_ok) {
    tpep_stages_.reserve(4);
    for (int r = 0; r < 4; ++r) {
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, nv4[r], 0, Config::kNumLayers, r, 4,
                          (r == 0), true, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      tpep_stages_.push_back(std::move(st));
    }
    tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);
    if (!load_dspark_on_tpep4()) {
      shutdown();
      return false;
    }
    std::vector<StageGpu*> load_stages;
    for (auto& st : tpep_stages_) load_stages.push_back(st.get());
    if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
      shutdown();
      return false;
    }
    tpep_enabled_ = true;
    term_is_tpep4_ = true;
    return finish_init();
  }

  // Legacy 5x/6x V100 PP+TP+EP modes (preserved when VXDS_EP_AUX=0 or collect_imatrix=true for A/B benchmarking)
  if (is_full_single_node && full_topo_nv4_ok &&
      (full_topo.kind == Ds41TopologyKind::HybridPreTp2TpEp4 ||
       full_topo.kind == Ds41TopologyKind::HybridPreSerialTpEp4 ||
       full_topo.kind == Ds41TopologyKind::HybridPreTpEp4PostSerial)) {
    // Legacy 6x V100 Zero-Serial Mode: Group 1 (PIX P2P TP+EP-2: L0..pre-1) + Group 2 (NV2 TP+EP-4: L[pre..39])
    if (full_topo.kind == Ds41TopologyKind::HybridPreTp2TpEp4) {
      const int pre_layers = full_topo.pre_layers;
      const int pre_devs[2] = {gpus[static_cast<size_t>(full_topo.pre_tp2_indices[0])],
                               gpus[static_cast<size_t>(full_topo.pre_tp2_indices[1])]};
      try_enable_p2p(pre_devs[0], pre_devs[1]);
      try_enable_p2p(pre_devs[1], pre_devs[0]);
      for (int p = 0; p < 2; ++p) {
        for (int r = 0; r < 4; ++r) {
          try_enable_p2p(nv4[r], pre_devs[p]);
          try_enable_p2p(pre_devs[p], nv4[r]);
        }
      }

      pre_tpep_stages_.reserve(2);
      for (int r = 0; r < 2; ++r) {
        auto st = std::make_unique<StageGpu>();
        if (!init_stage_gpu(*st, pre_devs[r], 0, pre_layers, r, 2,
                            (r == 0), false, pop_ptr, err, /*defer_expert_pool=*/true)) {
          shutdown();
          return false;
        }
        pre_tpep_stages_.push_back(std::move(st));
      }
      pre_tpep_pool_ = std::make_unique<TpepLaunchPool>(pre_devs, 2);
      pre_tpep_enabled_ = true;

      tpep_stages_.reserve(4);
      for (int r = 0; r < 4; ++r) {
        auto st = std::make_unique<StageGpu>();
        if (!init_stage_gpu(*st, nv4[r], pre_layers, Config::kNumLayers, r, 4,
                            false, true, pop_ptr, err, /*defer_expert_pool=*/true)) {
          shutdown();
          return false;
        }
        tpep_stages_.push_back(std::move(st));
      }
      tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);

      if (!load_dspark_on_tpep4()) {
        shutdown();
        return false;
      }

      std::vector<StageGpu*> load_stages;
      for (auto& st : pre_tpep_stages_) load_stages.push_back(st.get());
      for (auto& st : tpep_stages_) load_stages.push_back(st.get());
      if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
        shutdown();
        return false;
      }
      tpep_enabled_ = true;
      term_is_tpep4_ = true;
      return finish_init();
    }

    // Legacy 5x V100 Hybrid Mode: Pre-stage L0..pre-1 + NVLink 2.0 TP+EP-4 L[pre..39]
    if (full_topo.kind == Ds41TopologyKind::HybridPreSerialTpEp4) {
      const int pre_layers = full_topo.pre_layers;
      const int pre_dev = gpus[static_cast<size_t>(full_topo.pre_serial_indices[0])];
      auto st_pre = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st_pre, pre_dev, 0, pre_layers, 0, 1,
                          true, false, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      stages_.push_back(std::move(st_pre));
      for (int r = 0; r < 4; ++r) {
        try_enable_p2p(nv4[r], pre_dev);
        try_enable_p2p(pre_dev, nv4[r]);
      }

      tpep_stages_.reserve(4);
      for (int r = 0; r < 4; ++r) {
        auto st = std::make_unique<StageGpu>();
        if (!init_stage_gpu(*st, nv4[r], pre_layers, Config::kNumLayers, r, 4,
                            false, true, pop_ptr, err, /*defer_expert_pool=*/true)) {
          shutdown();
          return false;
        }
        tpep_stages_.push_back(std::move(st));
      }
      tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);

      if (!load_dspark_on_tpep4()) {
        shutdown();
        return false;
      }
      std::vector<StageGpu*> load_stages;
      for (auto& st : stages_) load_stages.push_back(st.get());
      for (auto& st : tpep_stages_) load_stages.push_back(st.get());
      if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
        shutdown();
        return false;
      }
      tpep_enabled_ = true;
      term_is_tpep4_ = true;
      return finish_init();
    }

    // Legacy Pre-Serial + NVLink TP+EP-4 + Post-Serial (exact layer splits from shared `full_topo.card_plans`)
    for (int ci : full_topo.pre_serial_indices) {
      const auto& cp = full_topo.card_plans[static_cast<size_t>(ci)];
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, gpus[static_cast<size_t>(ci)], cp.layer_begin, cp.layer_end, 0, 1,
                          cp.is_first_stage, false, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      stages_.push_back(std::move(st));
    }
    const auto& tp_cp0 = full_topo.card_plans[static_cast<size_t>(full_topo.tpep4_indices[0])];
    tpep_stages_.reserve(4);
    for (int r = 0; r < 4; ++r) {
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, nv4[r], tp_cp0.layer_begin, tp_cp0.layer_end, r, 4,
                          (stages_.empty() && r == 0), false, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      tpep_stages_.push_back(std::move(st));
    }
    {
      const int term_ci = full_topo.post_serial_indices.front();
      const auto& pcp = full_topo.card_plans[static_cast<size_t>(term_ci)];
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, gpus[static_cast<size_t>(term_ci)], pcp.layer_begin, pcp.layer_end, 0, 1,
                          false, true, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      post_stages_.push_back(std::move(st));
    }
    for (size_t si = 0; si + 1 < stages_.size(); ++si) {
      try_enable_p2p(stages_[si + 1]->dev, stages_[si]->dev);
      try_enable_p2p(stages_[si]->dev, stages_[si + 1]->dev);
    }
    if (!stages_.empty()) {
      for (int r = 0; r < 4; ++r) {
        try_enable_p2p(nv4[r], stages_.back()->dev);
        try_enable_p2p(stages_.back()->dev, nv4[r]);
      }
    }
    for (int r = 0; r < 4; ++r) {
      try_enable_p2p(post_stages_[0]->dev, nv4[r]);
      try_enable_p2p(nv4[r], post_stages_[0]->dev);
    }
    std::vector<StageGpu*> load_stages;
    for (auto& st : stages_) load_stages.push_back(st.get());
    for (auto& st : tpep_stages_) load_stages.push_back(st.get());
    for (auto& st : post_stages_) load_stages.push_back(st.get());
    if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
      shutdown();
      return false;
    }
    tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);
    tpep_enabled_ = true;
    return finish_init();
  }

  // Wave 2: 2-GPU TP+EP-2 (BOTH encoder range AND full single-node L0..L39 unless VXDS_FORCE_PP=1!)
  if (gpus.size() == 2 &&
      ((is_full_single_node && full_topo.kind == Ds41TopologyKind::TpEp2) ||
       (want_tpep && is_encoder_range))) {
    bool want_pre_tp2 = true;
    if (const char* env = std::getenv("VXDS_PRE_TP2"); env && *env) want_pre_tp2 = (std::atoi(env) != 0);
    int c01 = 0, c10 = 0;
    cudaDeviceCanAccessPeer(&c01, gpus[0], gpus[1]);
    cudaDeviceCanAccessPeer(&c10, gpus[1], gpus[0]);
    if ((is_full_single_node && full_topo.kind == Ds41TopologyKind::TpEp2) ||
        (want_pre_tp2 && c01 == 1 && c10 == 1)) {
      const int pre_devs[2] = {gpus[0], gpus[1]};
      try_enable_p2p(pre_devs[0], pre_devs[1]);
      try_enable_p2p(pre_devs[1], pre_devs[0]);
      pre_tpep_stages_.reserve(2);
      for (int r = 0; r < 2; ++r) {
        auto st = std::make_unique<StageGpu>();
        if (!init_stage_gpu(*st, pre_devs[r], cfg.l_begin, cfg.l_end, r, 2,
                            (r == 0), (is_full_single_node && r == 0), pop_ptr, err,
                            /*defer_expert_pool=*/true)) {
          shutdown();
          return false;
        }
        pre_tpep_stages_.push_back(std::move(st));
      }
      pre_tpep_pool_ = std::make_unique<TpepLaunchPool>(pre_devs, 2);
      if (is_full_single_node && !cfg.dspark_path.empty()) {
        // On 2x TP+EP-2 rank 0, reserve main-stage scratch + Vision workspace + at least 1.5 GiB for main experts
        // so DSpark never starves rank 0 (which also holds Vision + lm_head).
        if (!try_load_dspark_single_gpu(*pre_tpep_stages_[0], /*main_expert_reserve_bytes=*/1536ULL << 20,
                                        "2x TP+EP-2 rank 0 GPU", err)) {
          shutdown();
          return false;
        }
      }
      std::vector<StageGpu*> load_stages = {pre_tpep_stages_[0].get(), pre_tpep_stages_[1].get()};
      if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
        shutdown();
        return false;
      }
      pre_tpep_enabled_ = true;
      return finish_init();
    }
  }

  if (want_tpep && is_encoder_range && gpus.size() >= 4 &&
      total_layers >= static_cast<int>(gpus.size() - 3) &&
      find_nvlink_clique_4(gpus, nv4, serial_gpus)) {
    const int n_ser = static_cast<int>(serial_gpus.size());
    const int per_ser = (n_ser > 0) ? std::max(1, total_layers / (n_ser + 4)) : 0;
    int cur_l = cfg.l_begin;
    for (int si = 0; si < n_ser; ++si) {
      auto st = std::make_unique<StageGpu>();
      const int lb = cur_l;
      const int le = cur_l + per_ser;
      cur_l = le;
      if (!init_stage_gpu(*st, serial_gpus[static_cast<size_t>(si)], lb, le, 0, 1,
                          (si == 0), false, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      stages_.push_back(std::move(st));
    }
    for (size_t si = 0; si + 1 < stages_.size(); ++si) {
      try_enable_p2p(stages_[si + 1]->dev, stages_[si]->dev);
      try_enable_p2p(stages_[si]->dev, stages_[si + 1]->dev);
    }
    if (!stages_.empty()) {
      for (int r = 0; r < 4; ++r) {
        try_enable_p2p(nv4[r], stages_.back()->dev);
        try_enable_p2p(stages_.back()->dev, nv4[r]);
      }
    }

    tpep_stages_.reserve(4);
    for (int r = 0; r < 4; ++r) {
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, nv4[r], cur_l, cfg.l_end, r, 4,
                          (stages_.empty() && r == 0), false, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      tpep_stages_.push_back(std::move(st));
    }
    std::vector<StageGpu*> load_stages;
    for (auto& st : stages_) load_stages.push_back(st.get());
    for (auto& st : tpep_stages_) load_stages.push_back(st.get());
    if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
      shutdown();
      return false;
    }
    tpep_pool_ = std::make_unique<TpepLaunchPool>(nv4, 4);
    tpep_enabled_ = true;
    return finish_init();
  }

  // Default: VRAM-weighted balanced serial pipeline parallelism (1..min(N, total_layers) GPUs)
  // Shares `ds41_compute_weighted_pp_layer_counts()` identically with `vx plan` (Codex R4 P1-03).
  if (is_full_single_node && full_topo.ok && full_topo.kind == Ds41TopologyKind::Pp) {
    for (int ci : full_topo.primary_indices) {
      const auto& cp = full_topo.card_plans[static_cast<size_t>(ci)];
      auto st = std::make_unique<StageGpu>();
      if (!init_stage_gpu(*st, gpus[static_cast<size_t>(ci)], cp.layer_begin, cp.layer_end, 0, 1,
                          cp.is_first_stage, cp.is_terminal, pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      stages_.push_back(std::move(st));
    }
  } else {
    std::vector<uint64_t> free_vram(gpus.size(), 0ULL);
    for (size_t i = 0; i < gpus.size(); ++i) {
      cudaSetDevice(gpus[i]);
      size_t f = 0, t = 0;
      const cudaError_t mem_ce = cudaMemGetInfo(&f, &t);
      if (mem_ce != cudaSuccess) {
        std::fprintf(stderr, "[ds41] WARNING: cudaMemGetInfo failed on GPU %d (%s); using minimum PP weight\n",
                     gpus[i], cudaGetErrorString(mem_ce));
        (void)cudaGetLastError();
        f = 0;
      }
      free_vram[i] = static_cast<uint64_t>(f);
    }
    const std::vector<int> counts = ds41_compute_weighted_pp_layer_counts(
        static_cast<int>(gpus.size()), free_vram, cfg.l_begin, cfg.l_end,
        !cfg.dspark_path.empty(), !cfg.vision_path.empty());
    gpus.resize(counts.size());
    int cur_l = cfg.l_begin;
    for (size_t gi = 0; gi < counts.size(); ++gi) {
      auto st = std::make_unique<StageGpu>();
      const int lb = cur_l;
      const int le = cur_l + counts[gi];
      cur_l = le;
      if (!init_stage_gpu(*st, gpus[gi], lb, le, 0, 1,
                          (gi == 0), (gi + 1 == counts.size()), pop_ptr, err, /*defer_expert_pool=*/true)) {
        shutdown();
        return false;
      }
      stages_.push_back(std::move(st));
    }
  }
  for (size_t si = 0; si + 1 < stages_.size(); ++si) {
    try_enable_p2p(stages_[si + 1]->dev, stages_[si]->dev);
    try_enable_p2p(stages_[si]->dev, stages_[si + 1]->dev);
  }
  std::vector<StageGpu*> load_stages;
  for (auto& st : stages_) load_stages.push_back(st.get());
  if (!init_expert_pools_parallel(load_stages, {}, nullptr, nullptr, nullptr, nullptr, pop_ptr, err)) {
    shutdown();
    return false;
  }

  return finish_init();
}

cudaError_t Ds41StagePipeline::prepare_coll_gate_wrap(uint32_t* out_next_cand) {
  if (out_next_cand) *out_next_cand = 0u;
  if (!h_coll_gate_) return cudaSuccess;
  if (coll_gate_gen_ >= 0x7FFF0000u) {
    cudaError_t first_ce = cudaSuccess;
    for (size_t r = 0; r < tpep_stages_.size(); ++r) {
      cudaError_t ce = cudaSetDevice(tpep_stages_[r]->dev);
      if (ce == cudaSuccess && tpep_stages_[r]->stream != nullptr) {
        ce = cudaStreamSynchronize(tpep_stages_[r]->stream);
      }
      const cudaError_t lce = cudaGetLastError();
      if (ce == cudaSuccess) ce = lce;
      if (ce != cudaSuccess && first_ce == cudaSuccess) first_ce = ce;
    }
    if (first_ce != cudaSuccess) return first_ce;
    *h_coll_gate_ = Ds41CollLaunchGate{};
    coll_gate_gen_ = 0u;
  }
  if (out_next_cand) *out_next_cand = coll_gate_gen_ + 1u;
  return cudaSuccess;
}

cudaError_t Ds41StagePipeline::next_coll_gen(uint32_t* out_gen) {
  if (out_gen) *out_gen = 0u;
  if (!h_coll_gate_) return cudaSuccess;
  uint32_t cand = 0u;
  const cudaError_t wce = prepare_coll_gate_wrap(&cand);
  if (wce != cudaSuccess) return wce;
  coll_gate_gen_ = cand;
  if (out_gen) *out_gen = coll_gate_gen_;
  return cudaSuccess;
}

cudaError_t Ds41StagePipeline::ensure_ll8_headroom(uint32_t need_flags) {
  if (!ll8_enabled_ || need_flags == 0u || tpep_stages_.size() != 4) return cudaSuccess;
  if (!tpep_stages_[0] || !tpep_stages_[1] || !tpep_stages_[2] || !tpep_stages_[3]) return cudaSuccess;
  if (!tpep_stages_[0]->d_ll8_buf || !tpep_stages_[1]->d_ll8_buf ||
      !tpep_stages_[2]->d_ll8_buf || !tpep_stages_[3]->d_ll8_buf) {
    return cudaSuccess;
  }
  if (need_flags > kDs41Ll16MaxFlag) return cudaErrorInvalidValue;
  if (ll8_flag_ <= (kDs41Ll16MaxFlag - need_flags)) return cudaSuccess;
  constexpr size_t kLl8Bytes = static_cast<size_t>(kLl8Slots) * 4ULL *
                               static_cast<size_t>(Config::kMaxSpecWindow) *
                               static_cast<size_t>(Config::kDim) * sizeof(uint2);
  const int devs[4] = {tpep_stages_[0]->dev, tpep_stages_[1]->dev, tpep_stages_[2]->dev, tpep_stages_[3]->dev};
  const cudaStream_t streams[4] = {tpep_stages_[0]->stream, tpep_stages_[1]->stream,
                                   tpep_stages_[2]->stream, tpep_stages_[3]->stream};
  void* const bufs[4] = {tpep_stages_[0]->d_ll8_buf, tpep_stages_[1]->d_ll8_buf,
                         tpep_stages_[2]->d_ll8_buf, tpep_stages_[3]->d_ll8_buf};
  const cudaError_t wce = ds41_reset_4rank_buffers_checked(devs, streams, bufs, kLl8Bytes);
  if (wce != cudaSuccess) return wce;
  ll8_flag_ = 0u;
  ll8_slot_ = 0;
  return cudaSuccess;
}

void Ds41StagePipeline::recover_after_partial_launch_failure() {
  // Codex R2 P0-B + R3 P0-1 + R5 P1-3: Separate partial-launch recovery from normal reset_kv()!
  // Raise abort_gen atomically (preserving commit_gen) BEFORE touching any stream so launched sibling ranks exit cleanly.
  // Keep failure/abort flags ARMED until EVERY drain, async KV zeroing on consumer streams, and sync succeeds!
  if (h_coll_gate_ != nullptr) {
    const uint32_t target_gen = (coll_gate_gen_ > 0u) ? coll_gate_gen_ : 1u;
    ds41_coll_gate_raise_abort(h_coll_gate_, target_gen);
  }
  cudaStream_t single_dspark_stream = nullptr;
  if (!post_stages_.empty() && post_stages_.back()) single_dspark_stream = post_stages_.back()->stream;
  else if (pre_tpep_enabled_ && !pre_tpep_stages_.empty() && pre_tpep_stages_[0]) single_dspark_stream = pre_tpep_stages_[0]->stream;
  else if (!stages_.empty() && stages_.back()) single_dspark_stream = stages_.back()->stream;

  if (dspark_ && dspark_->needs_recovery()) {
    dspark_->recover_after_partial_launch_failure(single_dspark_stream);
  }
  bool all_drained = !(dspark_ && (dspark_->coll_launch_aborted() || dspark_->unrecoverable_error()));
  auto drain_stage = [&](StageGpu& st) {
    if (cudaSetDevice(st.dev) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
      return;
    }
    (void)cudaGetLastError();
    if (st.stream && cudaStreamSynchronize(st.stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    }
    if (st.aux_stream && cudaStreamSynchronize(st.aux_stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    }
    if (st.d2h_stream && cudaStreamSynchronize(st.d2h_stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    }
  };
  for (auto& aux : local_aux_gpus_) {
    if (!aux) continue;
    if (cudaSetDevice(aux->dev) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
      continue;
    }
    (void)cudaGetLastError();
    if (aux->stream && cudaStreamSynchronize(aux->stream) != cudaSuccess) {
      all_drained = false;
      (void)cudaGetLastError();
    } else {
      aux->p2p_read_pending = false;
      aux->p2p_sup_read_pending = false;
      aux->preload_dma_pending = false;
      aux->preload_ev_recorded = false;
      aux->preload_src_rank = -1;
      aux->active_this_layer = false;
    }
  }
  for (auto& st : stages_) if (st) drain_stage(*st);
  for (auto& st : pre_tpep_stages_) if (st) drain_stage(*st);
  for (auto& st : tpep_stages_) if (st) drain_stage(*st);
  for (auto& st : post_stages_) if (st) drain_stage(*st);

  if (!all_drained || pipeline_poisoned_) {
    // Sticky GPU/stream error (or pre-existing poison) -> keep pipeline poisoned and abort_gen raised!
    pipeline_poisoned_ = true;
    coll_launch_aborted_ = true;
    return;
  }

  // Zero stage KV caches on their actual non-blocking consumer streams + sync BEFORE clearing coll_launch_aborted_!
  bool all_kv_zero_ok = true;
  auto zero_stage_kv = [&](StageGpu& st) {
    cudaError_t ce = cudaSetDevice(st.dev);
    if (ce == cudaSuccess) {
      st.y_cold_h2d_pending = false;
      for (int a = 0; a < kMaxLocalAuxFold; ++a) {
        for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) st.aux_recv_in_use[a][s] = false;
      }
      for (auto& ly : st.layers) {
        if (ly.win_kv_cache) {
          ce = cudaMemsetAsync(ly.win_kv_cache, 0,
                               static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim * sizeof(__half),
                               st.stream);
          if (ce != cudaSuccess) break;
        }
        ly.win_kv_valid_pos = 0;
        ly.win_kv_end_pos = 0;
        if (ly.comp_kv_state) {
          ce = cudaMemsetAsync(ly.comp_kv_state, 0, 2 * Config::kHeadDim * sizeof(float), st.stream);
          if (ce != cudaSuccess) break;
        }
        if (ly.comp_sc_state) {
          ce = cudaMemsetAsync(ly.comp_sc_state, 0, 2 * Config::kHeadDim * sizeof(float), st.stream);
          if (ce != cudaSuccess) break;
        }
      }
    }
    if (ce == cudaSuccess) {
      ce = (st.stream != nullptr) ? cudaStreamSynchronize(st.stream) : cudaDeviceSynchronize();
    }
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      all_kv_zero_ok = false;
      (void)cudaGetLastError();
    }
  };
  for (auto& st : stages_) if (st) zero_stage_kv(*st);
  for (auto& st : pre_tpep_stages_) if (st) zero_stage_kv(*st);
  for (auto& st : tpep_stages_) if (st) zero_stage_kv(*st);
  for (auto& st : post_stages_) if (st) zero_stage_kv(*st);
  if (dspark_ && dspark_->is_loaded() && !dspark_->needs_recovery()) {
    if (!dspark_->reset_kv(single_dspark_stream) || dspark_->unrecoverable_error()) all_kv_zero_ok = false;
  }
  if (!ds41_recovery_should_clear_failure(pipeline_poisoned_, all_drained, all_kv_zero_ok)) {
    pipeline_poisoned_ = true;
    coll_launch_aborted_ = true;
    return;
  }

  decode_acc_ema_ = 4.5;
  decode_acc_steps_ = 0;
  if (dspark_ && dspark_->is_loaded()) dspark_->set_default_tree_max_m(base_tree_max_m_);
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  aux_ring_slot_ = 0;
  if (has_engram_) engram_host_.reset_sequence();
  for (int i = 0; i < 4; ++i) last_kv_len_[i] = 0;
  last_prefill_seqlen_ = 0;
  last_prefill_dspark_rows_ = 0;
  kv_ced_pruned_ = false;
  kv_ced_target_end_pos_ = 0;
  pre_ar_attn_in_flight_[0] = pre_ar_attn_in_flight_[1] = false;
  pre_ar_ffn_in_flight_[0] = pre_ar_ffn_in_flight_[1] = false;
  ar_attn_in_flight_[0] = ar_attn_in_flight_[1] = false;
  ar_ffn_in_flight_[0] = ar_ffn_in_flight_[1] = false;
  for (auto& st : tpep_stages_) {
    if (!st) continue;
    for (int s = 0; s < StageGpu::kGraphArgsRing; ++s) st->graph_args_in_use[s] = false;
    st->graph_args_cursor = 0;
  }
  if (h_coll_gate_ != nullptr) {
    *h_coll_gate_ = Ds41CollLaunchGate{};
  }
  coll_gate_gen_ = 0u;
  coll_launch_aborted_ = false;
}

void Ds41StagePipeline::reset_kv() {
  if (dspark_ && dspark_->unrecoverable_error()) {
    pipeline_poisoned_ = true;
  }
  if (coll_launch_aborted_ || (dspark_ && dspark_->needs_recovery())) {
    recover_after_partial_launch_failure();
    return;
  }
  if (pipeline_poisoned_) return;
  decode_acc_ema_ = 4.5;
  decode_acc_steps_ = 0;
  if (dspark_ && dspark_->is_loaded()) dspark_->set_default_tree_max_m(base_tree_max_m_);
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  aux_ring_slot_ = 0;
  if (has_engram_) engram_host_.reset_sequence();
  for (int i = 0; i < 4; ++i) last_kv_len_[i] = 0;
  last_prefill_seqlen_ = 0;
  last_prefill_dspark_rows_ = 0;
  kv_ced_pruned_ = false;
  kv_ced_target_end_pos_ = 0;
  auto reset_stage = [&](StageGpu& st) {
    cudaError_t ce = cudaSetDevice(st.dev);
    // Codex R6 P1-2: Drain any pre-existing CUDA error BEFORE stream sync / cudaMemsetAsync so a prior
    // recoverable error does not falsely permanently poison the pipeline, while preserving sticky faults!
    if (ce == cudaSuccess) {
      const cudaError_t prev = cudaGetLastError();
      if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(prev))) ce = prev;
    }
    if (ce == cudaSuccess && st.stream) ce = cudaStreamSynchronize(st.stream);
    if (ce == cudaSuccess && st.aux_stream) ce = cudaStreamSynchronize(st.aux_stream);
    if (ce == cudaSuccess && st.d2h_stream) ce = cudaStreamSynchronize(st.d2h_stream);
    if (ce == cudaSuccess) {
      st.y_cold_h2d_pending = false;
      for (int a = 0; a < kMaxLocalAuxFold; ++a) {
        for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) st.aux_recv_in_use[a][s] = false;
      }
      for (auto& ly : st.layers) {
        if (ly.win_kv_cache) {
          ce = cudaMemsetAsync(ly.win_kv_cache, 0,
                               static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim * sizeof(__half),
                               st.stream);
          if (ce != cudaSuccess) break;
        }
        ly.win_kv_valid_pos = 0;
        ly.win_kv_end_pos = 0;
        if (ly.comp_kv_state) {
          ce = cudaMemsetAsync(ly.comp_kv_state, 0, 2 * Config::kHeadDim * sizeof(float), st.stream);
          if (ce != cudaSuccess) break;
        }
        if (ly.comp_sc_state) {
          ce = cudaMemsetAsync(ly.comp_sc_state, 0, 2 * Config::kHeadDim * sizeof(float), st.stream);
          if (ce != cudaSuccess) break;
        }
      }
    }
    if (ce == cudaSuccess) {
      ce = (st.stream != nullptr) ? cudaStreamSynchronize(st.stream) : cudaDeviceSynchronize();
    }
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      pipeline_poisoned_ = true;
      (void)cudaGetLastError();
    }
  };
  for (auto& aux : local_aux_gpus_) {
    if (!aux) continue;
    cudaError_t sce = cudaSetDevice(aux->dev);
    if (sce == cudaSuccess) {
      const cudaError_t prev = cudaGetLastError();
      if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(prev))) sce = prev;
    }
    if (sce == cudaSuccess && aux->stream) sce = cudaStreamSynchronize(aux->stream);
    if (sce == cudaSuccess) {
      aux->p2p_read_pending = false;
      aux->p2p_sup_read_pending = false;
      aux->preload_dma_pending = false;
      aux->preload_ev_recorded = false;
      aux->preload_src_rank = -1;
      aux->active_this_layer = false;
    } else {
      pipeline_poisoned_ = true;
      (void)cudaGetLastError();
    }
  }
  for (auto& st : stages_) reset_stage(*st);
  for (auto& st : pre_tpep_stages_) reset_stage(*st);
  for (auto& st : tpep_stages_) reset_stage(*st);
  for (auto& st : post_stages_) reset_stage(*st);
  pre_ar_attn_in_flight_[0] = pre_ar_attn_in_flight_[1] = false;
  pre_ar_ffn_in_flight_[0] = pre_ar_ffn_in_flight_[1] = false;
  ar_attn_in_flight_[0] = ar_attn_in_flight_[1] = false;
  ar_ffn_in_flight_[0] = ar_ffn_in_flight_[1] = false;
  if (dspark_) {
    cudaStream_t single_dspark_stream = nullptr;
    if (!post_stages_.empty() && post_stages_.back()) single_dspark_stream = post_stages_.back()->stream;
    else if (pre_tpep_enabled_ && !pre_tpep_stages_.empty() && pre_tpep_stages_[0]) single_dspark_stream = pre_tpep_stages_[0]->stream;
    else if (!stages_.empty() && stages_.back()) single_dspark_stream = stages_.back()->stream;
    if (!dspark_->reset_kv(single_dspark_stream) || dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
  }
}

Ds41SnapshotKvStatus Ds41StagePipeline::snapshot_kv(Ds41KvSnapshot* out, int committed_pos, std::string* err) {
  if (!out) {
    if (err) *err = "Ds41StagePipeline::snapshot_kv: null output";
    return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  if (!pf_pending_toks_.empty() && !flush_pending_prefill(err)) {
    return Ds41SnapshotKvStatus::FailedKvMutated;
  }
  *out = Ds41KvSnapshot{};
  out->committed_pos = std::max(0, committed_pos);
  for (int i = 0; i < 4; ++i) out->last_kv_len[i] = last_kv_len_[i];
  out->last_prefill_seqlen = last_prefill_seqlen_;
  out->last_prefill_dspark_rows = last_prefill_dspark_rows_;
  out->ced_pruned = kv_ced_pruned_;
  out->ced_target_end_pos = kv_ced_target_end_pos_;
  if (has_engram_ && !engram_host_.slot_caches.empty()) {
    const auto& sc0 = engram_host_.slot_caches[0];
    const size_t keep = std::min(sc0.size(), static_cast<size_t>(out->committed_pos));
    out->engram_slot_cache.assign(sc0.begin(), sc0.begin() + static_cast<std::ptrdiff_t>(keep));
  }

  auto snap_stage = [&](const StageGpu& st, Ds41KvSnapshot::StageKvSnap& dst) -> bool {
    cudaError_t ce = cudaSetDevice(st.dev);
    if (ce == cudaSuccess && st.stream) ce = cudaStreamSynchronize(st.stream);
    if (ce == cudaSuccess && st.aux_stream) ce = cudaStreamSynchronize(st.aux_stream);
    if (ce == cudaSuccess && st.d2h_stream) ce = cudaStreamSynchronize(st.d2h_stream);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("snapshot_kv sync failed on GPU ") + std::to_string(st.dev) + ": " + cudaGetErrorString(ce);
      return false;
    }
    dst.l_begin = st.l_begin;
    dst.l_end = st.l_end;
    dst.layers.resize(st.layers.size());
    constexpr size_t kWinElems = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim;
    constexpr size_t kCompStateElems = static_cast<size_t>(2) * Config::kHeadDim;
    for (size_t i = 0; i < st.layers.size(); ++i) {
      const auto& ly = st.layers[i];
      auto& lsnap = dst.layers[i];
      lsnap.layer_id = ly.layer_id;
      lsnap.win_kv_valid_pos = ly.win_kv_valid_pos;
      lsnap.win_kv_end_pos = ly.win_kv_end_pos;
      if (ly.win_kv_cache != nullptr) {
        lsnap.win_kv.resize(kWinElems);
        ce = cudaMemcpy(lsnap.win_kv.data(), ly.win_kv_cache, kWinElems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
          if (err) *err = std::string("snapshot_kv win_kv D2H failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
      if (ly.comp_kv_state != nullptr) {
        lsnap.comp_kv_state.resize(kCompStateElems);
        ce = cudaMemcpy(lsnap.comp_kv_state.data(), ly.comp_kv_state, kCompStateElems * sizeof(float), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
          if (err) *err = std::string("snapshot_kv comp_kv_state D2H failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
      if (ly.comp_sc_state != nullptr) {
        lsnap.comp_sc_state.resize(kCompStateElems);
        ce = cudaMemcpy(lsnap.comp_sc_state.data(), ly.comp_sc_state, kCompStateElems * sizeof(float), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
          if (err) *err = std::string("snapshot_kv comp_sc_state D2H failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
    }
    for (int s = 0; s < 4; ++s) {
      dst.comp_rows[s] = 0;
      if (!st.compress_kv[s] || !st.index_k[s]) continue;
      const int ratio = (s < 3) ? 2 : 1;
      const int cap = (cfg_.max_ctx / ratio) + Config::kMaxSpecWindow;
      const int rows = std::clamp(std::max(last_kv_len_[s], out->committed_pos / ratio), 0, cap);
      dst.comp_rows[s] = rows;
      if (rows > 0) {
        dst.compress_kv[s].resize(static_cast<size_t>(rows) * Config::kHeadDim);
        dst.index_k[s].resize(static_cast<size_t>(rows) * Config::kIndexHeadDim);
        ce = cudaMemcpy(dst.compress_kv[s].data(), st.compress_kv[s],
                        dst.compress_kv[s].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        if (ce == cudaSuccess) {
          ce = cudaMemcpy(dst.index_k[s].data(), st.index_k[s],
                          dst.index_k[s].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        }
        if (ce != cudaSuccess) {
          if (err) *err = std::string("snapshot_kv compress_kv/index_k D2H failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
    }
    const int mh_cap = std::max(cfg_.max_chunk, Config::kSlidingWindow);
    const int mh_rows = (st.d_main_hiddens != nullptr) ? std::clamp(last_prefill_dspark_rows_, 0, mh_cap) : 0;
    dst.main_hiddens_rows = mh_rows;
    if (mh_rows > 0) {
      dst.main_hiddens.resize(static_cast<size_t>(mh_rows) * 3 * Config::kDim);
      ce = cudaMemcpy(dst.main_hiddens.data(), st.d_main_hiddens,
                      dst.main_hiddens.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      if (ce != cudaSuccess) {
        if (err) *err = std::string("snapshot_kv main_hiddens D2H failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    return true;
  };

  out->stages.resize(stages_.size());
  for (size_t i = 0; i < stages_.size(); ++i) {
    if (!snap_stage(*stages_[i], out->stages[i])) return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  if (pre_tpep_enabled_ && !pre_tpep_stages_.empty()) {
    out->has_pre_tpep = true;
    if (!snap_stage(*pre_tpep_stages_[0], out->pre_tpep_snap)) return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  if (tpep_enabled_ && !tpep_stages_.empty()) {
    out->has_tpep = true;
    if (!snap_stage(*tpep_stages_[0], out->tpep_snap)) return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  out->post_stages.resize(post_stages_.size());
  for (size_t i = 0; i < post_stages_.size(); ++i) {
    if (!snap_stage(*post_stages_[i], out->post_stages[i])) return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  if (dspark_ && dspark_->is_loaded()) {
    out->has_dspark = true;
    if (!dspark_->snapshot_kv(&out->dspark, err)) return Ds41SnapshotKvStatus::FailedUnmutated;
  }
  return Ds41SnapshotKvStatus::Ok;
}

bool Ds41StagePipeline::restore_kv(const Ds41KvSnapshot& snap, std::string* err) {
  if (pipeline_poisoned_ || (dspark_ && dspark_->unrecoverable_error())) {
    pipeline_poisoned_ = true;
    if (err) *err = "Ds41StagePipeline::restore_kv: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    return false;
  }
  if (snap.stages.size() != stages_.size() ||
      snap.post_stages.size() != post_stages_.size() ||
      snap.has_pre_tpep != (pre_tpep_enabled_ && !pre_tpep_stages_.empty()) ||
      snap.has_tpep != (tpep_enabled_ && !tpep_stages_.empty())) {
    if (err) *err = "Ds41StagePipeline::restore_kv: snapshot topology mismatch";
    return false;
  }
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  aux_ring_slot_ = 0;
  pre_ar_attn_in_flight_[0] = pre_ar_attn_in_flight_[1] = false;
  pre_ar_ffn_in_flight_[0] = pre_ar_ffn_in_flight_[1] = false;
  ar_attn_in_flight_[0] = ar_attn_in_flight_[1] = false;
  ar_ffn_in_flight_[0] = ar_ffn_in_flight_[1] = false;
  for (auto& aux : local_aux_gpus_) {
    if (!aux) continue;
    cudaSetDevice(aux->dev);
    if (aux->stream) cudaStreamSynchronize(aux->stream);
    aux->p2p_read_pending = false;
    aux->p2p_sup_read_pending = false;
  }

  for (int i = 0; i < 4; ++i) last_kv_len_[i] = snap.last_kv_len[i];
  last_prefill_seqlen_ = snap.last_prefill_seqlen;
  last_prefill_dspark_rows_ = snap.last_prefill_dspark_rows;
  kv_ced_pruned_ = snap.ced_pruned;
  kv_ced_target_end_pos_ = snap.ced_target_end_pos;
  if (has_engram_) {
    engram_host_.ensure_slot(0);
    engram_host_.slot_caches[0] = snap.engram_slot_cache;
  }

  auto restore_stage = [&](StageGpu& st, const Ds41KvSnapshot::StageKvSnap& src) -> bool {
    if (src.layers.size() != st.layers.size()) {
      if (err) *err = "restore_kv: stage layer count mismatch";
      return false;
    }
    cudaError_t ce = cudaSetDevice(st.dev);
    if (ce == cudaSuccess && st.stream) ce = cudaStreamSynchronize(st.stream);
    if (ce == cudaSuccess && st.aux_stream) ce = cudaStreamSynchronize(st.aux_stream);
    if (ce == cudaSuccess && st.d2h_stream) ce = cudaStreamSynchronize(st.d2h_stream);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("restore_kv sync failed on GPU ") + std::to_string(st.dev) + ": " + cudaGetErrorString(ce);
      return false;
    }
    st.y_cold_h2d_pending = false;
    for (int a = 0; a < kMaxLocalAuxFold; ++a) {
      for (int s = 0; s < LocalAuxGpu::kRingSlots; ++s) st.aux_recv_in_use[a][s] = false;
    }
    constexpr size_t kWinElems = static_cast<size_t>(Config::kSlidingWindow) * Config::kHeadDim;
    constexpr size_t kCompStateElems = static_cast<size_t>(2) * Config::kHeadDim;
    for (size_t i = 0; i < st.layers.size(); ++i) {
      auto& ly = st.layers[i];
      const auto& lsnap = src.layers[i];
      ly.win_kv_valid_pos = lsnap.win_kv_valid_pos;
      ly.win_kv_end_pos = lsnap.win_kv_end_pos;
      if (ly.win_kv_cache != nullptr) {
        if (lsnap.win_kv.size() == kWinElems) {
          ce = cudaMemcpy(ly.win_kv_cache, lsnap.win_kv.data(), kWinElems * sizeof(uint16_t), cudaMemcpyHostToDevice);
        } else {
          ce = cudaMemset(ly.win_kv_cache, 0, kWinElems * sizeof(uint16_t));
        }
        if (ce != cudaSuccess) {
          if (err) *err = std::string("restore_kv win_kv H2D failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
      if (ly.comp_kv_state != nullptr) {
        if (lsnap.comp_kv_state.size() == kCompStateElems) {
          ce = cudaMemcpy(ly.comp_kv_state, lsnap.comp_kv_state.data(), kCompStateElems * sizeof(float), cudaMemcpyHostToDevice);
        } else {
          ce = cudaMemset(ly.comp_kv_state, 0, kCompStateElems * sizeof(float));
        }
        if (ce != cudaSuccess) {
          if (err) *err = std::string("restore_kv comp_kv_state H2D failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
      if (ly.comp_sc_state != nullptr) {
        if (lsnap.comp_sc_state.size() == kCompStateElems) {
          ce = cudaMemcpy(ly.comp_sc_state, lsnap.comp_sc_state.data(), kCompStateElems * sizeof(float), cudaMemcpyHostToDevice);
        } else {
          ce = cudaMemset(ly.comp_sc_state, 0, kCompStateElems * sizeof(float));
        }
        if (ce != cudaSuccess) {
          if (err) *err = std::string("restore_kv comp_sc_state H2D failed: ") + cudaGetErrorString(ce);
          return false;
        }
      }
    }
    for (int s = 0; s < 4; ++s) {
      if (!st.compress_kv[s] || !st.index_k[s]) continue;
      const int rows = src.comp_rows[s];
      if (rows <= 0) continue;
      const int ratio = (s < 3) ? 2 : 1;
      const int cap = (cfg_.max_ctx / ratio) + Config::kMaxSpecWindow;
      if (rows > cap ||
          src.compress_kv[s].size() != static_cast<size_t>(rows) * Config::kHeadDim ||
          src.index_k[s].size() != static_cast<size_t>(rows) * Config::kIndexHeadDim) {
        if (err) *err = "restore_kv: compressed KV snapshot size mismatch";
        return false;
      }
      ce = cudaMemcpy(st.compress_kv[s], src.compress_kv[s].data(),
                      src.compress_kv[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      if (ce == cudaSuccess) {
        ce = cudaMemcpy(st.index_k[s], src.index_k[s].data(),
                        src.index_k[s].size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      }
      if (ce != cudaSuccess) {
        if (err) *err = std::string("restore_kv compress_kv/index_k H2D failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    if (st.d_main_hiddens != nullptr && src.main_hiddens_rows > 0) {
      const int mh_cap = std::max(cfg_.max_chunk, Config::kSlidingWindow);
      if (src.main_hiddens_rows > mh_cap ||
          src.main_hiddens.size() != static_cast<size_t>(src.main_hiddens_rows) * 3 * Config::kDim) {
        if (err) *err = "restore_kv: main_hiddens snapshot size mismatch";
        return false;
      }
      ce = cudaMemcpy(st.d_main_hiddens, src.main_hiddens.data(),
                      src.main_hiddens.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        if (err) *err = std::string("restore_kv main_hiddens H2D failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    return true;
  };

  for (size_t i = 0; i < stages_.size(); ++i) {
    if (!restore_stage(*stages_[i], snap.stages[i])) return false;
  }
  if (snap.has_pre_tpep) {
    for (auto& st : pre_tpep_stages_) {
      if (!restore_stage(*st, snap.pre_tpep_snap)) return false;
    }
  }
  if (snap.has_tpep) {
    for (auto& st : tpep_stages_) {
      if (!restore_stage(*st, snap.tpep_snap)) return false;
    }
  }
  for (size_t i = 0; i < post_stages_.size(); ++i) {
    if (!restore_stage(*post_stages_[i], snap.post_stages[i])) return false;
  }
  if (dspark_ && dspark_->is_loaded()) {
    if (snap.has_dspark) {
      if (!dspark_->restore_kv(snap.dspark, err)) {
        if (dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
        return false;
      }
    } else {
      cudaStream_t single_dspark_stream = nullptr;
      if (!post_stages_.empty() && post_stages_.back()) single_dspark_stream = post_stages_.back()->stream;
      else if (pre_tpep_enabled_ && !pre_tpep_stages_.empty() && pre_tpep_stages_[0]) single_dspark_stream = pre_tpep_stages_[0]->stream;
      else if (!stages_.empty() && stages_.back()) single_dspark_stream = stages_.back()->stream;
      if (!dspark_->reset_kv(single_dspark_stream)) {
        pipeline_poisoned_ = true;
        if (err) *err = "Ds41StagePipeline::restore_kv: DSpark KV reset failed";
        return false;
      }
    }
  }
  return true;
}

bool Ds41StagePipeline::compute_embedding(const int32_t* token_ids, int seqlen,
                                          std::vector<float>* out_vec, std::string* err) {
  if (!token_ids || seqlen <= 0 || !out_vec) {
    if (err) *err = "Ds41StagePipeline::compute_embedding: invalid arguments";
    return false;
  }
  if (seqlen > cfg_.max_ctx) {
    if (err) *err = "Ds41StagePipeline::compute_embedding: seqlen exceeds max_ctx";
    return false;
  }
  if ((stages_.empty() && pre_tpep_stages_.empty() && tpep_stages_.empty() && post_stages_.empty()) || !embed_host_f16_) {
    if (err) *err = "Ds41StagePipeline::compute_embedding: pipeline not initialized";
    return false;
  }

  // Preserve any active session KV state so embedding extraction is side-effect free.
  int active_pos = 0;
  auto scan_pos = [&](const StageGpu& st) {
    for (const auto& ly : st.layers) {
      if (ly.win_kv_end_pos > active_pos) active_pos = ly.win_kv_end_pos;
    }
  };
  for (const auto& st : stages_) scan_pos(*st);
  if (!pre_tpep_stages_.empty()) scan_pos(*pre_tpep_stages_[0]);
  if (!tpep_stages_.empty()) scan_pos(*tpep_stages_[0]);
  for (const auto& st : post_stages_) scan_pos(*st);

  bool had_active_kv = (active_pos > 0) || !pf_pending_toks_.empty();
  Ds41KvSnapshot saved_kv;
  if (had_active_kv) {
    if (snapshot_kv(&saved_kv, active_pos, err) != Ds41SnapshotKvStatus::Ok) return false;
  }

  struct EmbGuard {
    Ds41StagePipeline* self;
    bool restore;
    const Ds41KvSnapshot* snap;
    ~EmbGuard() {
      self->capture_final_hidden_ = false;
      if (restore) {
        std::string rerr;
        if (!self->restore_kv(*snap, &rerr)) self->reset_kv();
      } else {
        self->reset_kv();
      }
    }
  } guard{this, had_active_kv, &saved_kv};

  reset_kv();
  SamplingParams samp{};
  samp.temperature = 0.0f;
  samp.top_p = 1.0f;
  samp.relax_r = 0.0f;

  int done = 0;
  while (done < seqlen) {
    const int chunk = std::min(cfg_.max_chunk, seqlen - done);
    const bool is_last = (done + chunk == seqlen);
    capture_final_hidden_ = is_last;
    if (is_last) last_final_hidden_f16_.clear();
    int32_t n_acc = 0;
    int32_t acc[Config::kMaxSpecWindow] = {};
    float dconf[Config::kMaxSpecWindow] = {};
    if (!forward_single_node(token_ids + done, chunk, done,
                             /*image_mask=*/nullptr, /*vision_override_f16=*/nullptr,
                             /*is_prefill=*/true, /*run_dspark=*/false, samp,
                             /*in_tree=*/nullptr, &n_acc, acc, /*out_next_tree=*/nullptr, dconf,
                             err, /*out_prof=*/nullptr, /*out_last_logits=*/nullptr,
                             /*host_verify_cb=*/nullptr, /*prompt_total_end_pos=*/seqlen)) {
      return false;
    }
    done += chunk;
  }

  if (last_final_hidden_f16_.size() != static_cast<size_t>(Config::kDim)) {
    if (err) *err = "Ds41StagePipeline::compute_embedding: failed to capture final hidden state";
    return false;
  }

  auto f16_bits_to_f32 = [](uint16_t h) -> float {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
      if (mant == 0) {
        bits = sign;
      } else {
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0) { m <<= 1; --e; }
        m &= 0x03FFu;
        bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
      }
    } else if (exp == 31) {
      bits = sign | 0x7F800000u | (mant << 13);
    } else {
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  out_vec->resize(Config::kDim);
  double sq_sum = 0.0;
  for (int i = 0; i < Config::kDim; ++i) {
    const float v = f16_bits_to_f32(last_final_hidden_f16_[static_cast<size_t>(i)]);
    (*out_vec)[static_cast<size_t>(i)] = v;
    sq_sum += static_cast<double>(v) * static_cast<double>(v);
  }
  const double norm = std::sqrt(sq_sum);
  if (norm > 0.0 && std::isfinite(norm)) {
    const double inv = 1.0 / norm;
    for (int i = 0; i < Config::kDim; ++i) {
      (*out_vec)[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>((*out_vec)[static_cast<size_t>(i)]) * inv);
    }
  }
  return true;
}

void Ds41StagePipeline::commit_spec_window(int start_pos, int seqlen, int n_accepted) {
  if (n_accepted >= seqlen || seqlen <= 1 || seqlen > Config::kMaxSpecWindow) return;
  if (has_engram_) {
    engram_host_.rollback_to(start_pos + n_accepted);
  }
  const size_t state_bytes = static_cast<size_t>(2) * Config::kHeadDim * sizeof(float);
  auto rollback_stage = [&](StageGpu& st) {
    cudaSetDevice(st.dev);
    for (auto& ly : st.layers) {
      kern::launch_window_kv_rollback(ly.win_kv_cache, ly.win_backup_kv, start_pos, seqlen, n_accepted,
                                      Config::kSlidingWindow, Config::kHeadDim, st.stream);
      ly.win_kv_end_pos = start_pos + n_accepted;
      ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, start_pos + n_accepted);
      if (ly.comp_kv_state && ly.comp_kv_hist) {
        cudaMemcpyAsync(ly.comp_kv_state, ly.comp_kv_hist + static_cast<size_t>(n_accepted) * (2 * Config::kHeadDim),
                        state_bytes, cudaMemcpyDeviceToDevice, st.stream);
        cudaMemcpyAsync(ly.comp_sc_state, ly.comp_sc_hist + static_cast<size_t>(n_accepted) * (2 * Config::kHeadDim),
                        state_bytes, cudaMemcpyDeviceToDevice, st.stream);
      }
    }
  };
  for (auto& st : stages_) rollback_stage(*st);
  for (auto& st : pre_tpep_stages_) rollback_stage(*st);
  for (auto& st : tpep_stages_) rollback_stage(*st);
  for (auto& st : post_stages_) rollback_stage(*st);
}

namespace {
inline kern::TreeWindowMeta make_tree_window_meta(const SpecTree& t) {
  kern::TreeWindowMeta m {};
  for (int i = 0; i < t.M; ++i) {
    m.depth[i] = t.depth[i];
    m.anc_mask[i] = t.anc_mask[i];
  }
  return m;
}

inline void build_tree_r2_plan(const SpecTree& t, int start_pos,
                               kern::TreeCompR2Meta* out_r2,
                               kern::TreeIndexerMeta* out_idx,
                               uint64_t* out_rope_offs,
                               int8_t out_slot_of[Config::kMaxSpecWindow]) {
  const int prev_comp = start_pos / 2;
  out_r2->n_pairs = 0;
  std::memset(out_slot_of, -1, Config::kMaxSpecWindow);
  uint64_t rope_offs = 0ULL;
  for (int u = 0; u < t.M; ++u) {
    const int pos_u = start_pos + static_cast<int>(t.depth[u]);
    if ((pos_u & 1) == 1) {
      const int s = out_r2->n_pairs++;
      out_r2->pair_a[s] = t.parent[u];
      out_r2->pair_b[s] = static_cast<int8_t>(u);
      out_slot_of[u] = static_cast<int8_t>(s);
      const int delta = (pos_u / 2) - prev_comp;
      rope_offs |= (static_cast<uint64_t>(delta & 0xF) << (4 * s));
    }
  }
  *out_rope_offs = rope_offs;
  out_idx->prev_comp = prev_comp;
  out_idx->n_new_comp = out_r2->n_pairs;
  for (int m = 0; m < t.M; ++m) {
    out_idx->depth[m] = t.depth[m];
    uint16_t mask = 0u;
    for (int s = 0; s < out_r2->n_pairs; ++s) {
      const int b = static_cast<int>(out_r2->pair_b[s]);
      if ((t.anc_mask[m] & (1u << b)) != 0u) mask |= static_cast<uint16_t>(1u << s);
    }
    out_idx->comp_vis_mask[m] = mask;
  }
}

inline kern::TreeIndexerMeta build_tree_r1_indexer_meta(const SpecTree& t, int start_pos) {
  kern::TreeIndexerMeta m {};
  m.prev_comp = start_pos;
  m.n_new_comp = t.M;
  for (int i = 0; i < t.M; ++i) {
    m.depth[i] = t.depth[i];
    m.comp_vis_mask[i] = t.anc_mask[i];
  }
  return m;
}
}  // namespace

void Ds41StagePipeline::commit_spec_tree(int start_pos, const SpecTree& tree,
                                         const int8_t* accepted_nodes, const int32_t* accepted_ids,
                                         int n_accepted) {
  if (n_accepted <= 0) return;
  if (has_engram_) {
    engram_host_.commit_tokens(accepted_ids, n_accepted, start_pos);
  }

  kern::TreeCommitMeta win_meta {};
  win_meta.count = n_accepted;
  for (int i = 0; i < n_accepted; ++i) win_meta.src_idx[i] = accepted_nodes[i];

  kern::TreeCompR2Meta r2m {};
  kern::TreeIndexerMeta r2idx {};
  uint64_t r2rope = 0ULL;
  int8_t slot_of[Config::kMaxSpecWindow];
  build_tree_r2_plan(tree, start_pos, &r2m, &r2idx, &r2rope, slot_of);

  kern::TreeCommitMeta r2_commit {};
  r2_commit.count = 0;
  for (int i = 0; i < n_accepted; ++i) {
    if (((start_pos + i) & 1) == 1) {
      const int u = static_cast<int>(accepted_nodes[i]);
      r2_commit.src_idx[r2_commit.count++] = slot_of[u];
    }
  }
  const int carry_node = (((start_pos + n_accepted) & 1) == 1) ? static_cast<int>(accepted_nodes[n_accepted - 1]) : -1;
  const int prev_r2 = start_pos / 2;

  kern::TreeCommitMeta r1_commit = win_meta;
  const int prev_r1 = start_pos;

  auto commit_stage = [&](StageGpu& st) {
    cudaSetDevice(st.dev);
    for (auto& ly : st.layers) {
      kern::launch_window_kv_commit_tree(ly.win_backup_kv, ly.win_kv_cache, win_meta,
                                         start_pos, Config::kSlidingWindow, Config::kHeadDim, st.stream);
      ly.win_kv_end_pos = start_pos + n_accepted;
      ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, start_pos + n_accepted);
      if (Config::is_kv_source(ly.layer_id)) {
        const int slot = Config::kv_source_slot(ly.layer_id);
        if (slot >= 0 && slot < 3) {
          kern::launch_csa2_commit_tree_kv(st.compress_kv[slot], st.index_k[slot],
                                           r2_commit, prev_r2, Config::kHeadDim, Config::kIndexHeadDim,
                                           ly.comp_kv_hist, ly.comp_sc_hist,
                                           ly.comp_kv_state, ly.comp_sc_state, carry_node, st.stream);
        } else if (slot == 3) {
          kern::launch_csa2_commit_tree_kv(st.compress_kv[3], st.index_k[3],
                                           r1_commit, prev_r1, Config::kHeadDim, Config::kIndexHeadDim,
                                           nullptr, nullptr, nullptr, nullptr, -1, st.stream);
        }
      }
    }
    for (int s = 0; s < 4; ++s) {
      if (!st.compress_kv[s]) continue;
      bool owned = false;
      for (const auto& ly : st.layers) {
        if (Config::is_kv_source(ly.layer_id) && Config::kv_source_slot(ly.layer_id) == s) { owned = true; break; }
      }
      if (owned) continue;
      if (s < 3) {
        kern::launch_csa2_commit_tree_kv(st.compress_kv[s], st.index_k[s],
                                         r2_commit, prev_r2, Config::kHeadDim, Config::kIndexHeadDim,
                                         nullptr, nullptr, nullptr, nullptr, -1, st.stream);
      } else {
        kern::launch_csa2_commit_tree_kv(st.compress_kv[3], st.index_k[3],
                                         r1_commit, prev_r1, Config::kHeadDim, Config::kIndexHeadDim,
                                         nullptr, nullptr, nullptr, nullptr, -1, st.stream);
      }
    }
  };
  for (auto& st : stages_) commit_stage(*st);
  for (auto& st : pre_tpep_stages_) commit_stage(*st);
  for (auto& st : tpep_stages_) commit_stage(*st);
  for (auto& st : post_stages_) commit_stage(*st);
}

bool Ds41StagePipeline::dump_popularity(const std::filesystem::path& path, std::string* err) const {
  struct Entry { uint32_t key; uint64_t hits; };
  std::vector<Entry> entries;
  auto collect_pool = [&](const GpuExpertPool& pool) {
    const auto& hits = pool.expert_hits();
    const auto& keys = pool.idx_to_global_key();
    const size_t n = std::min(hits.size(), keys.size());
    for (size_t idx = 0; idx < n; ++idx) {
      entries.push_back({keys[idx], hits[idx]});
    }
  };
  for (const auto& st : stages_) collect_pool(st->expert_pool);
  for (const auto& st : pre_tpep_stages_) collect_pool(st->expert_pool);
  for (const auto& st : tpep_stages_) collect_pool(st->expert_pool);
  for (const auto& st : post_stages_) collect_pool(st->expert_pool);
  for (const auto& aux : local_aux_gpus_) collect_pool(aux->expert_pool);
  uint64_t total_hits = 0;
  for (const auto& e : entries) total_hits += e.hits;
  if (total_hits == 0) {
    if (err) *err = "Refusing to dump empty (all-zero) popularity table";
    return false;
  }
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open popularity file for writing: " + path.string();
    return false;
  }
  const uint32_t magic = 0x504F5056u;
  const uint32_t count = static_cast<uint32_t>(entries.size());
  ofs.write(reinterpret_cast<const char*>(&magic), 4);
  ofs.write(reinterpret_cast<const char*>(&count), 4);
  ofs.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(entries.size() * sizeof(Entry)));
  return static_cast<bool>(ofs);
}

bool Ds41StagePipeline::dump_imatrix(const std::filesystem::path& path, std::string* err) const {
  if (!cfg_.collect_imatrix) {
    if (err) *err = "Pipeline was not initialized with collect_imatrix=true";
    return false;
  }
  const int n_layers = cfg_.l_end - cfg_.l_begin;
  if (n_layers <= 0) return false;

  std::vector<double> all_x(static_cast<size_t>(n_layers) * Config::kDim, 0.0);
  std::vector<double> all_mid(static_cast<size_t>(n_layers) * Config::kMoeInterDim, 0.0);
  std::vector<double> tmp_x, tmp_mid;

  auto collect_serial = [&](const std::vector<std::unique_ptr<StageGpu>>& vec) {
    for (const auto& st_ptr : vec) {
      const auto& st = *st_ptr;
      const size_t nl = static_cast<size_t>(st.l_end - st.l_begin);
      cudaSetDevice(st.dev);
      cudaStreamSynchronize(st.stream);
      if (st.d_imp_x) {
        tmp_x.resize(nl * Config::kDim);
        cudaMemcpy(tmp_x.data(), st.d_imp_x, tmp_x.size() * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(st.l_begin - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kDim; ++d) all_x[gl * Config::kDim + d] += tmp_x[li * Config::kDim + d];
        }
      }
      if (st.d_imp_mid) {
        tmp_mid.resize(nl * Config::kMoeInterDim);
        cudaMemcpy(tmp_mid.data(), st.d_imp_mid, tmp_mid.size() * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(st.l_begin - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kMoeInterDim; ++d) all_mid[gl * Config::kMoeInterDim + d] += tmp_mid[li * Config::kMoeInterDim + d];
        }
      }
      if (!st.h_imp_mid.empty()) {
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(st.l_begin - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kMoeInterDim; ++d) all_mid[gl * Config::kMoeInterDim + d] += st.h_imp_mid[li * Config::kMoeInterDim + d];
        }
      }
    }
  };
  collect_serial(stages_);

  auto collect_tpep_imatrix = [&](const std::vector<std::unique_ptr<StageGpu>>& grp) {
    if (grp.empty()) return;
    const int lb = grp[0]->l_begin;
    const size_t nl = static_cast<size_t>(grp[0]->l_end - lb);
    for (size_t r = 0; r < grp.size(); ++r) {
      const auto& st = *grp[r];
      cudaSetDevice(st.dev);
      cudaStreamSynchronize(st.stream);
      if (r == 0 && st.d_imp_x) {
        tmp_x.resize(nl * Config::kDim);
        cudaMemcpy(tmp_x.data(), st.d_imp_x, tmp_x.size() * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(lb - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kDim; ++d) all_x[gl * Config::kDim + d] += tmp_x[li * Config::kDim + d];
        }
      }
      if (st.d_imp_mid) {
        tmp_mid.resize(nl * Config::kMoeInterDim);
        cudaMemcpy(tmp_mid.data(), st.d_imp_mid, tmp_mid.size() * sizeof(double), cudaMemcpyDeviceToHost);
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(lb - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kMoeInterDim; ++d) all_mid[gl * Config::kMoeInterDim + d] += tmp_mid[li * Config::kMoeInterDim + d];
        }
      }
      if (!st.h_imp_mid.empty()) {
        for (size_t li = 0; li < nl; ++li) {
          const size_t gl = static_cast<size_t>(lb - cfg_.l_begin) + li;
          for (int d = 0; d < Config::kMoeInterDim; ++d) all_mid[gl * Config::kMoeInterDim + d] += st.h_imp_mid[li * Config::kMoeInterDim + d];
        }
      }
    }
  };
  if (pre_tpep_enabled_) collect_tpep_imatrix(pre_tpep_stages_);
  if (tpep_enabled_) collect_tpep_imatrix(tpep_stages_);
  collect_serial(post_stages_);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open imatrix file for writing: " + path.string();
    return false;
  }
  struct ImtxHdr {
    uint32_t magic;
    int32_t l_begin;
    int32_t l_end;
    int32_t dim;
    int32_t inter_dim;
  } hdr {0x58544D49u, cfg_.l_begin, cfg_.l_end, Config::kDim, Config::kMoeInterDim};
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (int li = 0; li < n_layers; ++li) {
    ofs.write(reinterpret_cast<const char*>(all_x.data() + static_cast<size_t>(li) * Config::kDim),
              static_cast<std::streamsize>(Config::kDim * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(all_mid.data() + static_cast<size_t>(li) * Config::kMoeInterDim),
              static_cast<std::streamsize>(Config::kMoeInterDim * sizeof(double)));
  }
  return static_cast<bool>(ofs);
}

void Ds41StagePipeline::run_l20_kv_proj_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen,
                                                 bool allow_cublas_f32, bool* cublas_failed_out) {
  const int l = ly.layer_id;
  if (l != Config::kCandidateSourceLayer || seqlen <= 0) return;
  cudaStream_t sm = st.stream;
  kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.attn_norm, st.d_x,
                                   seqlen, Config::kDim, Config::kRmsNormEps, sm);
  kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, seqlen, Config::kHeadDim, Config::kDim,
                               sm, allow_cublas_f32, cublas_failed_out);
}

cudaError_t Ds41StagePipeline::run_l20_kv_commit_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos) {
  const int l = ly.layer_id;
  if (l != Config::kCandidateSourceLayer || seqlen <= 0) return cudaSuccess;
  cudaStream_t sm = st.stream;
  const int slot = Config::kv_source_slot(l);  // slot 3
  const float* rcos = st.rope_comp_cos;
  const float* rsin = st.rope_comp_sin;
  kern::launch_rmsnorm_f32_to_f16(st.d_comp_kv_f32, ly.comp_norm, st.d_comp_lat,
                                  seqlen, Config::kHeadDim, Config::kRmsNormEps, sm);
  __half* ik_dst = st.index_k[slot] + static_cast<size_t>(start_pos) * Config::kIndexHeadDim;
  kern::launch_linear_f16_sm70(st.d_comp_lat, ly.idx_wk, nullptr, ik_dst,
                               seqlen, Config::kIndexHeadDim, Config::kHeadDim, sm);
  kern::launch_rmsnorm_f16(ik_dst, ly.idx_k_norm, ik_dst, seqlen, Config::kIndexHeadDim, Config::kRmsNormEps, sm);
  kern::launch_apply_rope_f16(ik_dst, rcos, rsin, seqlen, 1, Config::kIndexHeadDim, Config::kRopeHeadDim,
                              start_pos, 1, false, sm, 0ULL, false);
  kern::launch_act_quant_fp4_inplace(ik_dst, seqlen, Config::kIndexHeadDim, 32, false, sm);

  __half* ckv_dst = st.compress_kv[slot] + static_cast<size_t>(start_pos) * Config::kHeadDim;
  cudaError_t ce = cudaMemcpyAsync(ckv_dst, st.d_comp_lat, static_cast<size_t>(seqlen) * Config::kHeadDim * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, sm);
  kern::launch_apply_rope_f16(ckv_dst, rcos, rsin, seqlen, 1, Config::kHeadDim, Config::kRopeHeadDim,
                              start_pos, 1, false, sm, 0ULL, false);
  kern::launch_act_quant_fp4_inplace(ckv_dst, seqlen, Config::kHeadDim, Config::kCompressKvGroupSize, true, sm);
  const cudaError_t lce = cudaGetLastError();
  return (ce != cudaSuccess) ? ce : lce;
}

cudaError_t Ds41StagePipeline::run_l20_kv_only_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos) {
  run_l20_kv_proj_on_stage(st, ly, seqlen, true, nullptr);
  const cudaError_t pce = cudaGetLastError();
  if (pce != cudaSuccess) return pce;
  return run_l20_kv_commit_on_stage(st, ly, seqlen, start_pos);
}

template <int TP_N>
bool Ds41StagePipeline::run_l20_kv_only_tpep(std::vector<std::unique_ptr<StageGpu>>& group, TpepLaunchPool* pool,
                                             int layer_idx, int seqlen, int start_pos, std::string* err) {
  if (seqlen <= 0) return true;
  cudaError_t rank_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  auto run_ranks = [&](auto&& fn) {
    if (pool) {
      pool->run_parallel(fn);
    } else {
      for (int r = 0; r < TP_N; ++r) {
        const cudaError_t dce = cudaSetDevice(group[static_cast<size_t>(r)]->dev);
        if (dce != cudaSuccess) {
          if (rank_ce[r] == cudaSuccess) rank_ce[r] = dce;
          continue;
        }
        fn(r);
      }
    }
  };
  auto sync_group_streams = [&]() -> cudaError_t {
    cudaError_t first_ce = cudaSuccess;
    for (int r = 0; r < TP_N; ++r) {
      cudaError_t rce = cudaSetDevice(group[static_cast<size_t>(r)]->dev);
      if (rce == cudaSuccess && group[static_cast<size_t>(r)]->stream != nullptr) {
        rce = cudaStreamSynchronize(group[static_cast<size_t>(r)]->stream);
      }
      const cudaError_t lce = cudaGetLastError();
      if (rce == cudaSuccess) rce = lce;
      if (rce != cudaSuccess && first_ce == cudaSuccess) first_ce = rce;
    }
    return first_ce;
  };

  // Codex R12 P0-1 + R13 P0-1: Run L20 F32 projection into scratch first and check ALL worker CUDA submission
  // errors + resolve TP4 cuBLAS runtime consensus BEFORE committing index_k / compress_kv!
  [[maybe_unused]] bool l20_cb_fail[4] = {false, false, false, false};
  bool allow_cb = true;
  for (int attempt = 0; attempt < 2; ++attempt) {
    for (int r = 0; r < 4; ++r) {
      l20_cb_fail[r] = false;
      rank_ce[r] = cudaSuccess;
    }
    run_ranks([&](int r) {
      auto& st = *group[static_cast<size_t>(r)];
      auto& ly = st.layers[static_cast<size_t>(layer_idx)];
      run_l20_kv_proj_on_stage(st, ly, seqlen, allow_cb,
                               (TP_N == 4 && allow_cb) ? &l20_cb_fail[r] : nullptr);
      const cudaError_t lce = cudaGetLastError();
      if (lce != cudaSuccess && rank_ce[r] == cudaSuccess) rank_ce[r] = lce;
    });
    {
      int codes[4] = {static_cast<int>(rank_ce[0]), static_cast<int>(rank_ce[1]),
                      static_cast<int>(rank_ce[2]), static_cast<int>(rank_ce[3])};
      int fail_r = -1;
      const int first_err = ds41_first_rank_cuda_error(codes, TP_N, &fail_r);
      if (first_err != 0) {
        (void)sync_group_streams();
        if (err) {
          *err = std::string("CUDA L20 KV precompute projection launch failed on rank ") +
                 std::to_string(fail_r) + ": " + cudaGetErrorString(static_cast<cudaError_t>(first_err));
        }
        return false;
      }
    }
    if constexpr (TP_N != 4) break;
    const Ds41CublasRuntimeAction act =
        ds41_resolve_tp4_cublas_runtime_failure(l20_cb_fail, 4, cfg_.strict_lossless);
    if (act == Ds41CublasRuntimeAction::Proceed) break;
    if (act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
      (void)sync_group_streams();
      if (err) *err = "CUDA TP4 strict_lossless L20 KV precompute cuBLAS runtime failure";
      return false;
    }
    const cudaError_t sce = sync_group_streams();
    if (sce != cudaSuccess) {
      if (err) {
        *err = std::string("CUDA TP4 L20 KV precompute retry sync failed: ") + cudaGetErrorString(sce);
      }
      return false;
    }
    allow_cb = false;
  }

  for (int r = 0; r < 4; ++r) rank_ce[r] = cudaSuccess;
  run_ranks([&](int r) {
    auto& st = *group[static_cast<size_t>(r)];
    auto& ly = st.layers[static_cast<size_t>(layer_idx)];
    const cudaError_t cce = run_l20_kv_commit_on_stage(st, ly, seqlen, start_pos);
    if (cce != cudaSuccess && rank_ce[r] == cudaSuccess) rank_ce[r] = cce;
  });
  {
    int codes[4] = {static_cast<int>(rank_ce[0]), static_cast<int>(rank_ce[1]),
                    static_cast<int>(rank_ce[2]), static_cast<int>(rank_ce[3])};
    int fail_r = -1;
    const int first_err = ds41_first_rank_cuda_error(codes, TP_N, &fail_r);
    if (first_err != 0) {
      (void)sync_group_streams();
      if (err) {
        *err = std::string("CUDA L20 KV precompute commit launch failed on rank ") +
               std::to_string(fail_r) + ": " + cudaGetErrorString(static_cast<cudaError_t>(first_err));
      }
      return false;
    }
  }
  return true;
}

bool Ds41StagePipeline::run_layer_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos,
                                           const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                                           int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                                           const SpecTree* tree, CedLayerCtx* ced, std::string* err) {
  const int l = ly.layer_id;
  const bool is_tree = (tree != nullptr && tree->is_tree);
  const uint64_t pos_offs = is_tree ? tree->pack_depths() : 0ULL;
  cudaStream_t sm = st.stream;

  const int eng_i = Config::engram_index(l);
  if (eng_i >= 0 && has_engram_ && engram_hashes_host != nullptr) {
    uint16_t* eng_buf = nullptr;
    if (engram_prefetched_ && engram_pool_ && h_engram_pin_[eng_i] != nullptr && seqlen <= h_engram_pin_cap_) {
      engram_pool_->wait_layer(eng_i);
      eng_buf = h_engram_pin_[eng_i];
    } else {
      if (h_engram_pin_[eng_i] != nullptr && seqlen <= h_engram_pin_cap_) {
        eng_buf = h_engram_pin_[eng_i];
      } else {
        h_engram_gather_.resize(static_cast<size_t>(seqlen) * EngramHostRuntime::kOutDim);
        eng_buf = h_engram_gather_.data();
      }
      engram_host_.gather_dequant_f16(eng_i, engram_hashes_host, seqlen, eng_buf);
    }
    cudaMemcpyAsync(st.d_eng_in, eng_buf,
                    static_cast<size_t>(seqlen) * EngramHostRuntime::kOutDim * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, sm);
    dispatch_linear_quant(ly.eng_wkv_q8p, st.d_eng_in, ly.eng_wkv_w, ly.eng_wkv_s, st.d_eng_kv,
                          seqlen, 5 * Config::kDim, EngramHostRuntime::kOutDim, sm);
    kern::launch_engram_gate_add_sm70(st.d_h4, st.d_eng_kv, ly.eng_q_w, ly.eng_k_w,
                                      img_mask_host ? st.d_eng_mask : nullptr,
                                      seqlen, Config::kDim, Config::kRmsNormEps, Config::kEngramClampVal, sm);
  }

  if (l >= 37 && l <= 39 && st.d_main_hiddens != nullptr) {
    if (ced && ced->clamp_dspark_tail) {
      const int chunk_end_pos = start_pos + seqlen;
      const int l39_begin = (ced->prompt_end_pos > 0)
                                ? std::max(start_pos, ced->prompt_end_pos - Config::kSlidingWindow)
                                : std::max(start_pos, chunk_end_pos - Config::kSlidingWindow);
      const int take = std::min(seqlen, chunk_end_pos - l39_begin);
      if (take > 0) {
        const int src_row = seqlen - take;
        kern::launch_mhc_mean(st.d_h4 + static_cast<size_t>(src_row) * 4 * Config::kDim, st.d_sub, take, Config::kDim, sm);
        const cudaError_t mh_ce = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(l - 37) * Config::kDim,
                                                    3 * Config::kDim * sizeof(__half),
                                                    st.d_sub, Config::kDim * sizeof(__half),
                                                    Config::kDim * sizeof(__half), take, cudaMemcpyDeviceToDevice, sm);
        if (mh_ce != cudaSuccess) {
          if (err) *err = std::string("CUDA d_main_hiddens copy failed on L") + std::to_string(l) + ": " + cudaGetErrorString(mh_ce);
          return false;
        }
        ced->dspark_seed_len = take;
      }
    } else {
      kern::launch_mhc_mean(st.d_h4, st.d_sub, seqlen, Config::kDim, sm);
      const cudaError_t mh_ce = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(l - 37) * Config::kDim,
                                                  3 * Config::kDim * sizeof(__half),
                                                  st.d_sub, Config::kDim * sizeof(__half),
                                                  Config::kDim * sizeof(__half), seqlen, cudaMemcpyDeviceToDevice, sm);
      if (mh_ce != cudaSuccess) {
        if (err) *err = std::string("CUDA d_main_hiddens copy failed on L") + std::to_string(l) + ": " + cudaGetErrorString(mh_ce);
        return false;
      }
    }
  }

  cudaEventRecord(st.h4_ready_ev, sm);
  cudaStreamWaitEvent(st.aux_stream, st.h4_ready_ev, 0);
  kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
  cudaEventRecord(st.mhc_ready_ev, st.aux_stream);
  kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.attn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);

  const int ratio = Config::compress_ratio(l);
  const float* rcos = (ratio > 0) ? st.rope_comp_cos : st.rope_base_cos;
  const float* rsin = (ratio > 0) ? st.rope_comp_sin : st.rope_base_sin;

  dispatch_linear_quant(ly.wq_a_q8p, st.d_x, ly.wq_a_w, ly.wq_a_s, st.d_qr, seqlen, Config::kQLoraRank, Config::kDim, sm);
  kern::launch_rmsnorm_f16(st.d_qr, ly.q_norm, st.d_qr, seqlen, Config::kQLoraRank, Config::kRmsNormEps, sm);
  dispatch_linear_quant(ly.wq_b_q8p, st.d_qr, ly.wq_b_w, ly.wq_b_s, st.d_q, seqlen,
                        Config::kNumHeads * Config::kHeadDim, Config::kQLoraRank, sm);
  kern::launch_apply_rope_f16(st.d_q, rcos, rsin, seqlen, Config::kNumHeads, Config::kHeadDim,
                              Config::kRopeHeadDim, start_pos, 1, false, sm, pos_offs, is_tree);

  dispatch_linear_quant(ly.wkv_q8p, st.d_x, ly.wkv_w, ly.wkv_s, st.d_kv, seqlen, Config::kHeadDim, Config::kDim, sm);
  dispatch_kv_rmsnorm_rope_fp8(st.d_kv, ly.kv_norm, rcos, rsin, seqlen,
                               Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                               start_pos, 1, false, sm, pos_offs, is_tree);
  const int old_cnt_ov = (ced && ced->active && l >= Config::kCandidateSourceLayer)
                             ? ((ly.win_kv_end_pos == start_pos)
                                    ? std::min(ly.win_kv_valid_pos, Config::kSlidingWindow)
                                    : 0)
                             : -1;
  if (is_tree) {
    kern::launch_window_kv_gather_and_idxs_tree(st.d_kv, ly.win_kv_cache, ly.win_backup_kv, st.d_win_cat, st.d_win_idxs,
                                                make_tree_window_meta(*tree), seqlen, tree->max_depth(), start_pos,
                                                Config::kSlidingWindow, Config::kHeadDim, sm);
  } else {
    kern::launch_window_kv_gather_commit_sm70(st.d_kv, ly.win_kv_cache,
                                              (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.win_backup_kv : nullptr,
                                              st.d_win_cat, st.d_win_idxs, seqlen, start_pos,
                                              Config::kSlidingWindow, Config::kHeadDim, sm, old_cnt_ov);
  }

  const int old_cnt = (old_cnt_ov >= 0) ? old_cnt_ov : std::min(start_pos, Config::kSlidingWindow);
  const int advance_win = is_tree ? (tree->max_depth() + 1) : seqlen;
  ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, old_cnt + advance_win);
  ly.win_kv_end_pos = start_pos + advance_win;
  const __half* win_kv_ptr = st.d_win_cat;
  const int win_len = old_cnt + seqlen;
  const int win_cols = is_tree ? std::min(old_cnt + tree->max_depth() + 1, Config::kSlidingWindow)
                               : std::min(win_len, Config::kSlidingWindow);

  const __half* comp_kv_ptr = nullptr;
  int comp_len = 0;
  int total_topk = win_cols;
  int32_t* attn_idxs = st.d_win_idxs;

  if (ratio > 0) {
    const int kvs_layer = Config::kv_source_of(l);
    const int slot = Config::kv_source_slot(kvs_layer);
    *active_kv_slot = slot;
    const int prev_comp = start_pos / ratio;
    int new_comp = 0;
    uint64_t comp_rope_offs = pos_offs;
    kern::TreeCompR2Meta r2m {};
    kern::TreeIndexerMeta idxm {};
    int8_t r2_slot_of[Config::kMaxSpecWindow];
    const bool skip_kv_src = (ced && ced->skip_kv_source && l == Config::kCandidateSourceLayer);
    if (is_tree) {
      if (ratio == 1) {
        new_comp = seqlen;
        comp_len = prev_comp + new_comp;
        idxm = build_tree_r1_indexer_meta(*tree, start_pos);
      } else {
        build_tree_r2_plan(*tree, start_pos, &r2m, &idxm, &comp_rope_offs, r2_slot_of);
        new_comp = r2m.n_pairs;
        comp_len = prev_comp + new_comp;
      }
    } else if (skip_kv_src && ced->full_comp_len >= 0) {
      comp_len = ced->full_comp_len;
      new_comp = 0;
    } else {
      comp_len = (start_pos + seqlen) / ratio;
      new_comp = comp_len - prev_comp;
    }
    *active_comp_len = comp_len;

    if (Config::is_kv_source(l) && !skip_kv_src) {
      if (ratio == 1) {
        if (new_comp > 0) {
          kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, seqlen, Config::kHeadDim, Config::kDim, sm);
          kern::launch_rmsnorm_f32_to_f16(st.d_comp_kv_f32, ly.comp_norm, st.d_comp_lat, seqlen, Config::kHeadDim, Config::kRmsNormEps, sm);
        }
      } else {
        kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, seqlen, Config::kHeadDim, Config::kDim, sm);
        kern::launch_linear_f32_sm70(st.d_x, ly.comp_wgate, st.d_comp_sc_f32, seqlen, Config::kHeadDim, Config::kDim, sm);
        if (is_tree) {
          kern::launch_csa2_compress_r2_tree(st.d_comp_kv_f32, st.d_comp_sc_f32, ly.comp_norm,
                                             ly.comp_kv_state, ly.comp_sc_state,
                                             ly.comp_kv_hist, ly.comp_sc_hist,
                                             st.d_comp_lat, r2m, seqlen, Config::kHeadDim, Config::kRmsNormEps, sm);
        } else {
          kern::launch_csa2_compress_r2_pool(st.d_comp_kv_f32, st.d_comp_sc_f32, ly.comp_norm,
                                             ly.comp_kv_state, ly.comp_sc_state,
                                             (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.comp_kv_hist : nullptr,
                                             (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.comp_sc_hist : nullptr,
                                             st.d_comp_lat, seqlen, start_pos, Config::kHeadDim, Config::kRmsNormEps, sm);
        }
      }
      if (new_comp > 0) {
        __half* ik_dst = st.index_k[slot] + static_cast<size_t>(prev_comp) * Config::kIndexHeadDim;
        kern::launch_linear_f16_sm70(st.d_comp_lat, ly.idx_wk, nullptr, ik_dst, new_comp, Config::kIndexHeadDim, Config::kHeadDim, sm);
        kern::launch_rmsnorm_f16(ik_dst, ly.idx_k_norm, ik_dst, new_comp, Config::kIndexHeadDim, Config::kRmsNormEps, sm);
        kern::launch_apply_rope_f16(ik_dst, rcos, rsin, new_comp, 1, Config::kIndexHeadDim, Config::kRopeHeadDim,
                                    prev_comp * ratio, ratio, false, sm, comp_rope_offs, is_tree);
        kern::launch_act_quant_fp4_inplace(ik_dst, new_comp, Config::kIndexHeadDim, 32, false, sm);
      }
    }

    if (Config::is_index_source(l) && comp_len > 0) {
      dispatch_linear_quant(ly.idx_wqb_q8p, st.d_qr, ly.idx_wqb_w, ly.idx_wqb_s, st.d_idx_q,
                            seqlen, Config::kIndexNumHeads * Config::kIndexHeadDim, Config::kQLoraRank, sm);
      kern::launch_apply_rope_f16(st.d_idx_q, rcos, rsin, seqlen, Config::kIndexNumHeads, Config::kIndexHeadDim,
                                  Config::kRopeHeadDim, start_pos, 1, false, sm, pos_offs, is_tree);
      kern::launch_act_quant_fp4_inplace(st.d_idx_q, seqlen, Config::kIndexNumHeads * Config::kIndexHeadDim, 32, false, sm);
      kern::launch_linear_f16_to_f32_sm70(st.d_x, ly.idx_weights_proj, st.d_idx_w, seqlen, Config::kIndexNumHeads, Config::kDim, sm);

      const uint8_t* cmask = (l > Config::kCandidateSourceLayer &&
                              comp_len > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize)
                                 ? (st.candidate_mask + static_cast<size_t>(ced ? ced->cand_row_offset : 0) * comp_len)
                                 : nullptr;
      const int k_sel = std::min(Config::kIndexTopK, comp_len);
      *active_topk_k = k_sel;
      if (ced) ced->topk_win_len = win_len;
      if (is_tree) {
        kern::launch_csa2_indexer_score_tree(st.d_idx_q, st.index_k[slot], st.d_idx_w, cmask, st.d_idx_scores,
                                             idxm, seqlen, comp_len, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
        if (l == Config::kCandidateSourceLayer) {
          kern::launch_csa2_select_candidates(st.d_idx_scores, st.candidate_mask, seqlen, start_pos, comp_len, ratio,
                                              Config::kCandidateTopKBlocks, Config::kCandidateBlockSize, sm,
                                              /*use_tree=*/true, idxm);
        }
        kern::launch_csa2_indexer_topk_tree(st.d_idx_scores, st.shared_topk_idxs, seqlen, comp_len, k_sel, win_len, sm);
      } else {
        kern::launch_csa2_indexer_score(st.d_idx_q, st.index_k[slot], st.d_idx_w, cmask, st.d_idx_scores,
                                        seqlen, start_pos, comp_len, ratio, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
        if (l == Config::kCandidateSourceLayer) {
          kern::launch_csa2_select_candidates(st.d_idx_scores, st.candidate_mask, seqlen, start_pos, comp_len, ratio,
                                              Config::kCandidateTopKBlocks, Config::kCandidateBlockSize, sm);
        }
        kern::launch_csa2_indexer_topk(st.d_idx_scores, st.shared_topk_idxs, seqlen, start_pos, comp_len, ratio,
                                       k_sel, win_len, sm);
      }
    }

    if (Config::is_kv_source(l) && !skip_kv_src && new_comp > 0) {
      __half* ckv_dst = st.compress_kv[slot] + static_cast<size_t>(prev_comp) * Config::kHeadDim;
      cudaMemcpyAsync(ckv_dst, st.d_comp_lat, static_cast<size_t>(new_comp) * Config::kHeadDim * sizeof(__half),
                      cudaMemcpyDeviceToDevice, sm);
      kern::launch_apply_rope_f16(ckv_dst, rcos, rsin, new_comp, 1, Config::kHeadDim, Config::kRopeHeadDim,
                                  prev_comp * ratio, ratio, false, sm, comp_rope_offs, is_tree);
      kern::launch_act_quant_fp4_inplace(ckv_dst, new_comp, Config::kHeadDim, Config::kCompressKvGroupSize, true, sm);
    }

    if (comp_len > 0 && *active_topk_k > 0) {
      comp_kv_ptr = st.compress_kv[slot];
      total_topk = win_cols + *active_topk_k;
      const int topk_off_rows = (ced && !Config::is_index_source(l)) ? ced->topk_row_offset : 0;
      const int topk_delta = (ced && ced->active && !Config::is_index_source(l)) ? (win_len - ced->topk_win_len) : 0;
      kern::launch_concat_attn_idxs(st.d_win_idxs, win_cols,
                                    st.shared_topk_idxs + static_cast<size_t>(topk_off_rows) * (*active_topk_k),
                                    *active_topk_k, st.d_full_idxs, seqlen, sm, topk_delta);
      attn_idxs = st.d_full_idxs;
    }
  }

  kern::launch_csa2_sparse_attn_sm70(st.d_q, win_kv_ptr, win_len, comp_kv_ptr, comp_len,
                                     ly.attn_sink, attn_idxs, st.d_attn_o,
                                     seqlen, Config::kNumHeads, Config::kHeadDim, total_topk,
                                     1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
  kern::launch_rope_act_quant_fp8_f16(st.d_attn_o, rcos, rsin, seqlen, Config::kNumHeads, Config::kHeadDim,
                                      Config::kRopeHeadDim, start_pos, 1, true, sm, pos_offs, is_tree);
  kern::launch_blockdiag_woa_f16_sm70(st.d_attn_o, ly.wo_a_w, st.d_woa_o, seqlen,
                                      Config::kOGroups, Config::kOLoraRank,
                                      (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm);
  dispatch_linear_quant(ly.wo_b_q8p, st.d_woa_o, ly.wo_b_w, ly.wo_b_s, st.d_sub, seqlen, Config::kDim,
                        Config::kOGroups * Config::kOLoraRank, sm);
  cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0);
  kern::launch_mhc_post(st.d_sub, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm);
  std::swap(st.d_h4, st.d_h4_alt);
  std::swap(st.d_pre_mix, st.d_next_pre);

  kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.ffn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);
  cudaEventRecord(st.x_ready_ev, sm);
  if (cfg_.collect_imatrix && st.d_imp_x != nullptr) {
    const size_t li = static_cast<size_t>(l - st.l_begin);
    kern::launch_accum_sq_f16(st.d_x, st.d_imp_x + li * Config::kDim, seqlen, Config::kDim, sm);
  }

  const bool b9_chunk_active =
      (cfg_.pf_far_topk > 0 && ced != nullptr && ced->prompt_end_pos > 0 &&
       start_pos < (ced->prompt_end_pos - cfg_.pf_far_near));
  const size_t li_cur = static_cast<size_t>(l - st.l_begin);
  const bool stage_all_vram_gpu =
      st.all_vram_gpu_moe && !cfg_.collect_imatrix && cfg_.route_tau <= 0.0f && !b9_chunk_active &&
      seqlen <= Config::kMaxSpecWindow &&
      li_cur < st.d_expert_ptrs.size() && st.d_expert_ptrs[li_cur] != nullptr;
  const bool has_offload = (st.expert_pool.vram_slots() < st.expert_pool.total_experts());
  const bool want_x_d2h = (!stage_all_vram_gpu && has_offload && cpu_moe_max_nt() > 0 &&
                           st.h_x_pin != nullptr && seqlen <= st.h_x_pin_cap);
  bool x_d2h_launched = false;
  if (want_x_d2h && st.d2h_stream != nullptr) {
    cudaStreamWaitEvent(st.d2h_stream, st.x_ready_ev, 0);
    cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, st.d2h_stream);
    cudaEventRecord(st.x_d2h_ev, st.d2h_stream);
    x_d2h_launched = true;
  }

  cudaStreamWaitEvent(st.aux_stream, st.x_ready_ev, 0);
  kern::launch_moe_router_sm70(st.d_x, ly.gate_w, ly.gate_bias, ly.gate_bias_vl,
                               img_mask_host ? st.d_img_mask : nullptr,
                               st.d_router_idx, st.d_router_w, st.d_router_scores, seqlen, Config::kDim,
                               Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                               Config::kRoutedScalingFactor, st.aux_stream);
  if (!stage_all_vram_gpu) {
    const size_t n_route = static_cast<size_t>(seqlen) * Config::kNumExpertsPerTok;
    cudaMemcpyAsync(st.h_router_idx_pin, st.d_router_idx, n_route * sizeof(int32_t), cudaMemcpyDeviceToHost, st.aux_stream);
    cudaMemcpyAsync(st.h_router_w_pin, st.d_router_w, n_route * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream);
    if (want_x_d2h && !x_d2h_launched) {
      cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                      cudaMemcpyDeviceToHost, st.aux_stream);
      cudaEventRecord(st.x_d2h_ev, st.aux_stream);
      x_d2h_launched = true;
    }
  }
  cudaEventRecord(st.router_done_ev, st.aux_stream);
  kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
  cudaEventRecord(st.mhc_ready_ev, st.aux_stream);

  dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, st.d_x, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                      st.d_sh_m, st.d_sh_g, st.d_sh_u, seqlen, Config::kMoeInterDim, Config::kDim,
                                      Config::kSwigluLimit, sm);
  dispatch_linear_quant_to_f32(ly.sh_w2_q8p, st.d_sh_m, ly.sh_w2_w, ly.sh_w2_s, st.d_y_accum, seqlen, Config::kDim, Config::kMoeInterDim, sm);

  if (stage_all_vram_gpu) {
    cudaStreamWaitEvent(sm, st.router_done_ev, 0);
    const uint8_t l_nt = (li_cur < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_cur] : 0u;
    bool moe_ok = false;
    if (l_nt == 2u && li_cur < st.d_expert_tiers.size() && st.d_expert_tiers[li_cur] != nullptr) {
      moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
          st.d_x, st.d_router_idx, st.d_router_w, st.d_expert_ptrs[li_cur], st.d_expert_tiers[li_cur],
          Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
          st.layer_tier_dtypes[li_cur][0], st.layer_tier_dtypes[li_cur][1],
          st.d_y_accum, st.d_gpu_scratch_inter,
          static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
          Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
    } else {
      const DType l_dt = (li_cur < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_cur][0] : st.uniform_vram_dtype;
      moe_ok = kern::launch_dspark_moe_gpu_sm70(
          st.d_x, st.d_router_idx, st.d_router_w, st.d_expert_ptrs[li_cur],
          Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
          st.d_y_accum, st.d_gpu_scratch_inter,
          static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
          Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
    }
    if (!moe_ok) {
      const cudaError_t lce = cudaGetLastError();
      if (err) {
        *err = std::string("CUDA all-VRAM MoE scratch alloc failed on L") + std::to_string(l) + ": " +
               cudaGetErrorString(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
      }
      return false;
    }
  } else {
    const cudaError_t r_ce = cudaEventSynchronize(st.router_done_ev);
    if (r_ce != cudaSuccess) {
      if (err) *err = std::string("CUDA router sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(r_ce);
      return false;
    }
    apply_ds41_routing_policies(st.h_router_idx_pin, st.h_router_w_pin, seqlen, Config::kNumExpertsPerTok,
                                start_pos, ced ? ced->prompt_end_pos : -1,
                                cfg_.pf_far_topk, cfg_.pf_far_near, cfg_.route_tau);
    double* d_imp_mid_ptr = (cfg_.collect_imatrix && st.d_imp_mid != nullptr)
                                ? (st.d_imp_mid + li_cur * Config::kMoeInterDim)
                                : nullptr;
    double* h_imp_mid_ptr = (cfg_.collect_imatrix && !st.h_imp_mid.empty())
                                ? (st.h_imp_mid.data() + li_cur * Config::kMoeInterDim)
                                : nullptr;
    float renorm_w_buf[Config::kMaxSpecWindow * Config::kNumExpertsPerTok];
    const float* eff_router_w = maybe_renorm_tail_skip_weights(
        st.h_router_idx_pin, st.h_router_w_pin, seqlen, Config::kNumExpertsPerTok,
        [&](int e) { return st.expert_pool.vram_ptr(l, e) != nullptr; }, renorm_w_buf);

    // Wave B.2: Concurrent EPYC AVX2 CPU cold + GPU hot + PCIe H2D GPU cold overlap on 1x-3x V100!
    const bool use_stage_overlap =
        has_offload && cpu_moe_max_nt() > 0 && st.y_cold_pin_tp != nullptr &&
        st.y_cold_dev_tp[0] != nullptr && seqlen <= st.max_cold_tp_m &&
        st.h_x_pin != nullptr && seqlen <= st.h_x_pin_cap;
    if (use_stage_overlap) {
      thread_local std::vector<DeferredColdGroup> stage_cpu_cold_tls;
      std::vector<DeferredColdGroup>* const stage_cpu_cold_ptr = &stage_cpu_cold_tls;
      stage_cpu_cold_ptr->clear();
      st.expert_pool.dispatch_layer_moe(l, st.d_x, st.h_router_idx_pin, eff_router_w,
                                        seqlen, Config::kNumExpertsPerTok, st.d_y_accum, sm,
                                        nullptr, stage_cpu_cold_ptr, d_imp_mid_ptr, h_imp_mid_ptr,
                                        /*defer_gpu_cold=*/true);
      if (st.expert_pool.has_error()) {
        if (err) *err = st.expert_pool.last_error_msg();
        return false;
      }
      bool x_d2h_synced = false;
      bool cpu_produced = false;
      const size_t expected_cpu_groups = stage_cpu_cold_ptr->size();
      const bool have_cpu_cold = expected_cpu_groups > 0;
      const bool have_gpu_cold = st.expert_pool.has_deferred_gpu_cold();
      auto run_stage_cpu_cold = [&](std::string* work_err) -> bool {
        auto& stage_cpu_cold = *stage_cpu_cold_ptr;
        if (stage_cpu_cold.empty()) return true;
        cudaSetDevice(st.dev);
        if (x_d2h_launched) {
          const cudaError_t xce = cudaEventSynchronize(st.x_d2h_ev);
          if (xce != cudaSuccess) {
            if (work_err) *work_err = std::string("Activation D2H sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(xce);
            return false;
          }
          x_d2h_synced = true;
        } else {
          const cudaError_t xce = cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                                  cudaMemcpyDeviceToHost, st.d2h_stream ? st.d2h_stream : st.aux_stream);
          if (xce != cudaSuccess || cudaStreamSynchronize(st.d2h_stream ? st.d2h_stream : st.aux_stream) != cudaSuccess) {
            if (work_err) *work_err = "Activation D2H failed on L" + std::to_string(l);
            return false;
          }
          x_d2h_synced = true;
        }
        const size_t n_exec = run_deferred_cpu_cold_groups(
            st.h_x_pin, seqlen, stage_cpu_cold,
            Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
            st.y_cold_pin_tp, /*initial_accumulate=*/false, h_imp_mid_ptr);
        cpu_produced = (n_exec > 0);
        if (n_exec != expected_cpu_groups) {
          if (work_err) {
            *work_err = "Stage CPU cold group mismatch on L" + std::to_string(l) +
                        " (expected " + std::to_string(expected_cpu_groups) + ", ran " + std::to_string(n_exec) + ")";
          }
          return false;
        }
        return true;
      };
      if (have_cpu_cold && st.y_cold_h2d_pending) {
        const cudaError_t yce = cudaEventSynchronize(st.y_cold_h2d_ev);
        st.y_cold_h2d_pending = false;
        if (yce != cudaSuccess) {
          if (err) *err = std::string("Cold H2D event sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(yce);
          return false;
        }
      }
      bool host_ok = true;
      std::string host_err;
      if (have_cpu_cold && have_gpu_cold) {
        if (!cpu_dispatch_) cpu_dispatch_ = std::make_unique<CpuDispatchThread>();
        cpu_dispatch_->launch(run_stage_cpu_cold);
        st.expert_pool.run_deferred_gpu_cold();
        host_ok = cpu_dispatch_->wait(&host_err);
      } else if (have_gpu_cold) {
        st.expert_pool.run_deferred_gpu_cold();
      } else if (have_cpu_cold) {
        // Still runs concurrently with all GPU hot experts already queued on `sm`!
        host_ok = run_stage_cpu_cold(&host_err);
      }
      if (st.expert_pool.has_error()) {
        if (err) *err = st.expert_pool.last_error_msg();
        return false;
      }
      if (!host_ok) {
        if (err) *err = host_err.empty() ? ("Stage CPU cold MoE failed on L" + std::to_string(l)) : host_err;
        return false;
      }
      if (have_cpu_cold && cpu_produced) {
        const size_t y_bytes = static_cast<size_t>(seqlen) * Config::kDim * sizeof(float);
        cudaMemcpyAsync(st.y_cold_dev_tp[0], st.y_cold_pin_tp, y_bytes, cudaMemcpyHostToDevice, sm);
        cudaEventRecord(st.y_cold_h2d_ev, sm);
        st.y_cold_h2d_pending = true;
        kern::launch_vec_add_f32(st.d_y_accum, st.y_cold_dev_tp[0], seqlen * Config::kDim, sm);
      }
      if (x_d2h_launched && !x_d2h_synced && st.d2h_stream != nullptr) {
        cudaStreamWaitEvent(sm, st.x_d2h_ev, 0);
      }
    } else {
      const uint16_t* x_host_pre = nullptr;
      if (x_d2h_launched) {
        cudaEventSynchronize(st.x_d2h_ev);
        x_host_pre = st.h_x_pin;
      }
      st.expert_pool.dispatch_layer_moe(l, st.d_x, st.h_router_idx_pin, eff_router_w,
                                        seqlen, Config::kNumExpertsPerTok, st.d_y_accum, sm, x_host_pre,
                                        nullptr, d_imp_mid_ptr, h_imp_mid_ptr);
      if (st.expert_pool.has_error()) {
        if (err) *err = st.expert_pool.last_error_msg();
        return false;
      }
    }
  }

  cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0);
  kern::launch_mhc_post_f32(st.d_y_accum, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm);
  std::swap(st.d_h4, st.d_h4_alt);
  std::swap(st.d_pre_mix, st.d_next_pre);
  return true;
}

template <int TP_N>
bool Ds41StagePipeline::run_layer_tpep(std::vector<std::unique_ptr<StageGpu>>& group, TpepLaunchPool* pool,
                                       bool ar_attn[2], bool ar_ffn[2],
                                       int layer_idx, int seqlen, int start_pos,
                                       const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                                       int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                                       const SpecTree* tree, CedLayerCtx* ced, std::string* err,
                                       bool is_prefill) {
  StageGpu* stp[TP_N];
  for (int r = 0; r < TP_N; ++r) stp[r] = group[static_cast<size_t>(r)].get();
  const int l = stp[0]->layers[static_cast<size_t>(layer_idx)].layer_id;
  const int buf = layer_idx & 1;
  const bool is_tree = (tree != nullptr && tree->is_tree);
  const uint64_t pos_offs = is_tree ? tree->pack_depths() : 0ULL;

  const int eng_i = Config::engram_index(l);
  const bool do_mprof = micro_prof_enabled_;
  Ds41PhaseCounters* const mp_c = do_mprof ? (is_prefill ? &micro_prof_.prefill : &micro_prof_.decode) : nullptr;
  auto mp_now = []() { return std::chrono::steady_clock::now(); };
  auto mp_us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) -> double {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  const auto mp_eng0 = do_mprof ? mp_now() : std::chrono::steady_clock::time_point{};
  uint16_t* eng_buf = nullptr;
  size_t eng_bytes = 0;
  if (eng_i >= 0 && has_engram_ && engram_hashes_host != nullptr) {
    if (engram_prefetched_ && engram_pool_ && h_engram_pin_[eng_i] != nullptr && seqlen <= h_engram_pin_cap_) {
      engram_pool_->wait_layer(eng_i);
      eng_buf = h_engram_pin_[eng_i];
    } else {
      if (h_engram_pin_[eng_i] != nullptr && seqlen <= h_engram_pin_cap_) {
        eng_buf = h_engram_pin_[eng_i];
      } else {
        h_engram_gather_.resize(static_cast<size_t>(seqlen) * EngramHostRuntime::kOutDim);
        eng_buf = h_engram_gather_.data();
      }
      engram_host_.gather_dequant_f16(eng_i, engram_hashes_host, seqlen, eng_buf);
    }
    eng_bytes = static_cast<size_t>(seqlen) * EngramHostRuntime::kOutDim * sizeof(uint16_t);
    if (do_mprof) mp_c->engram_us += mp_us(mp_eng0, mp_now());
  }

  static const bool use_mt_launch = []() {
    if (const char* e = std::getenv("VXDS_TPEP_MT_LAUNCH")) return std::atoi(e) != 0;
    return true;
  }();
  auto run_ranks = [&](auto&& fn) {
    if (use_mt_launch && pool) {
      pool->run_parallel(fn);
    } else {
      for (int r = 0; r < TP_N; ++r) {
        cudaSetDevice(stp[r]->dev);
        fn(r);
      }
    }
  };

  constexpr int kLocalHeads = Config::kNumHeads / TP_N;
  constexpr int kLocalGroups = Config::kOGroups / TP_N;
  constexpr int kLocalWoK = kLocalGroups * Config::kOLoraRank;
  const int ratio = Config::compress_ratio(l);
  const auto& ly0 = stp[0]->layers[static_cast<size_t>(layer_idx)];
  const int old_cnt_ov = (ced && ced->active && l >= Config::kCandidateSourceLayer)
                             ? ((ly0.win_kv_end_pos == start_pos)
                                    ? std::min(ly0.win_kv_valid_pos, Config::kSlidingWindow)
                                    : 0)
                             : -1;
  const int old_cnt = (old_cnt_ov >= 0) ? old_cnt_ov : std::min(start_pos, Config::kSlidingWindow);
  const int advance_win = is_tree ? (tree->max_depth() + 1) : seqlen;
  const int win_len = old_cnt + seqlen;
  const int win_cols = is_tree ? std::min(old_cnt + tree->max_depth() + 1, Config::kSlidingWindow)
                               : std::min(win_len, Config::kSlidingWindow);
  const bool skip_kv_src = (ced && ced->skip_kv_source && l == Config::kCandidateSourceLayer);
  const int cand_row_off = (ced && l > Config::kCandidateSourceLayer) ? ced->cand_row_offset : 0;
  const int topk_row_off = (ced && !Config::is_index_source(l)) ? ced->topk_row_offset : 0;
  const int topk_delta = (ced && ced->active && !Config::is_index_source(l)) ? (win_len - ced->topk_win_len) : 0;

  kern::TreeWindowMeta twm {};
  kern::TreeCompR2Meta r2m {};
  kern::TreeIndexerMeta idxm {};
  uint64_t comp_rope_offs = pos_offs;
  int8_t r2_slot_of[Config::kMaxSpecWindow];
  int tree_new_comp = 0;
  if (is_tree) {
    twm = make_tree_window_meta(*tree);
    if (ratio == 1) {
      tree_new_comp = seqlen;
      idxm = build_tree_r1_indexer_meta(*tree, start_pos);
    } else if (ratio == 2) {
      build_tree_r2_plan(*tree, start_pos, &r2m, &idxm, &comp_rope_offs, r2_slot_of);
      tree_new_comp = r2m.n_pairs;
    }
  }

  int out_kv_slot = *active_kv_slot;
  int out_comp_len = *active_comp_len;
  int out_topk_k = *active_topk_k;

  static const bool pf_prof = (std::getenv("VXDS_PF_PROFILE") != nullptr && std::atoi(std::getenv("VXDS_PF_PROFILE")) != 0);
  const bool do_pfp = pf_prof && (seqlen >= 512);
  const bool do_decp = dec_prof_active_step_ && (seqlen <= Config::kMaxSpecWindow);
  auto prof_ms = [](auto a, auto b) -> double {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  auto sync_all_ranks = [&]() {
    for (int r = 0; r < TP_N; ++r) {
      cudaSetDevice(stp[r]->dev);
      cudaStreamSynchronize(stp[r]->stream);
    }
    return std::chrono::steady_clock::now();
  };
  auto pfp_sync = [&]() {
    if (!do_pfp) return std::chrono::steady_clock::now();
    return sync_all_ranks();
  };
  auto decp_sync = [&]() {
    if (!do_decp) return std::chrono::steady_clock::now();
    return sync_all_ranks();
  };

  [[maybe_unused]] bool use_ll8 = false;
  [[maybe_unused]] uint2* peer_ll8[4] = {nullptr, nullptr, nullptr, nullptr};
  [[maybe_unused]] uint4* peer_ll128[4] = {nullptr, nullptr, nullptr, nullptr};
  if constexpr (TP_N == 4) {
    use_ll8 = ll8_enabled_ && (seqlen <= Config::kMaxSpecWindow) &&
              stp[0]->d_ll8_buf != nullptr && stp[1]->d_ll8_buf != nullptr &&
              stp[2]->d_ll8_buf != nullptr && stp[3]->d_ll8_buf != nullptr;
    if (use_ll8) {
      for (int r = 0; r < 4; ++r) {
        peer_ll8[r] = stp[r]->d_ll8_buf;
        peer_ll128[r] = reinterpret_cast<uint4*>(stp[r]->d_ll8_buf);
      }
    }
  }
  [[maybe_unused]] auto prepare_ll8_wrap = [&](uint32_t* out_next_cand) -> cudaError_t {
    if (out_next_cand) *out_next_cand = 0u;
    if constexpr (TP_N == 4) {
      if (ll8_flag_ >= kDs41Ll16MaxFlag) {
        constexpr size_t kLl8Bytes = static_cast<size_t>(kLl8Slots) * 4ULL *
                                     static_cast<size_t>(Config::kMaxSpecWindow) *
                                     static_cast<size_t>(Config::kDim) * sizeof(uint2);
        const int devs[4] = {stp[0]->dev, stp[1]->dev, stp[2]->dev, stp[3]->dev};
        const cudaStream_t streams[4] = {stp[0]->stream, stp[1]->stream, stp[2]->stream, stp[3]->stream};
        void* const bufs[4] = {stp[0]->d_ll8_buf, stp[1]->d_ll8_buf, stp[2]->d_ll8_buf, stp[3]->d_ll8_buf};
        const cudaError_t wce = ds41_reset_4rank_buffers_checked(devs, streams, bufs, kLl8Bytes);
        if (wce != cudaSuccess) return wce;
        ll8_flag_ = 0u;
        ll8_slot_ = 0;
      }
      if (out_next_cand) *out_next_cand = ll8_flag_ + 1u;
    }
    return cudaSuccess;
  };
  [[maybe_unused]] auto advance_ll8 = [&](uint32_t* out_flag, int* out_slot) -> cudaError_t {
    if constexpr (TP_N == 4) {
      uint32_t cand = 0u;
      const cudaError_t wce = prepare_ll8_wrap(&cand);
      if (wce != cudaSuccess) return wce;
      ll8_flag_ = cand;
      ll8_slot_ = static_cast<int>((ll8_flag_ - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
      *out_flag = ll8_flag_;
      *out_slot = ll8_slot_;
    }
    return cudaSuccess;
  };

  static const bool allow_all_vram_gpu = []() {
    if (const char* e = std::getenv("VXDS_ALL_VRAM_GPU")) return std::atoi(e) != 0;
    return true;
  }();
  const bool b9_chunk_active =
      (cfg_.pf_far_topk > 0 && ced != nullptr && ced->prompt_end_pos > 0 &&
       start_pos < (ced->prompt_end_pos - cfg_.pf_far_near));
  bool all_vram_gpu = (allow_all_vram_gpu && !ep_aux_mode_ && !cfg_.collect_imatrix &&
                       cfg_.route_tau <= 0.0f && !b9_chunk_active &&
                       seqlen <= Config::kMaxSpecWindow);
  for (int r = 0; r < TP_N && all_vram_gpu; ++r) {
    all_vram_gpu = all_vram_gpu && stp[r]->all_vram_gpu_moe &&
                   (static_cast<size_t>(layer_idx) < stp[r]->d_expert_ptrs.size()) &&
                   (stp[r]->d_expert_ptrs[static_cast<size_t>(layer_idx)] != nullptr);
  }

  // Wave B.3: Remove `(seqlen >= 64)` decode barrier so Local Aux P2P is active during decode too!
  bool may_need_host_x = false;
  [[maybe_unused]] const bool use_aux_p2p_m = aux_p2p_enabled_;
  if (!all_vram_gpu) {
    if constexpr (TP_N == 4) {
      if (ep_aux_mode_) {
        const size_t rel_l = static_cast<size_t>(l - cfg_.l_begin);
        if (remote_aux_ && remote_aux_->is_ready() &&
            (rel_l >= layer_has_remote_aux_.size() || layer_has_remote_aux_[rel_l] != 0)) {
          may_need_host_x = true;
        }
        if (!may_need_host_x && !local_aux_gpus_.empty() &&
            (rel_l >= layer_has_local_aux_.size() || layer_has_local_aux_[rel_l] != 0)) {
          for (const auto& aux : local_aux_gpus_) {
            if (!(use_aux_p2p_m && aux->p2p_from_st0)) {
              may_need_host_x = true;
              break;
            }
          }
        }
      }
    }
    if (!may_need_host_x && cpu_moe_max_nt() > 0) {
      for (int r = 0; r < TP_N; ++r) {
        if (stp[r]->expert_pool.vram_slots() < stp[r]->expert_pool.total_experts()) {
          may_need_host_x = true;
          break;
        }
      }
    }
  }
  bool x_d2h_launched = may_need_host_x && (seqlen <= stp[0]->h_x_pin_cap) && (stp[0]->h_x_pin != nullptr);

  [[maybe_unused]] uint32_t ll8_attn_flag = 0;
  [[maybe_unused]] int ll8_attn_slot = 0;
  if constexpr (TP_N == 4) {
    if (use_ll8) {
      // Reserve headroom for both AR1 & AR2 before entering the layer so Dual-u64 seq16 never wraps mid-layer!
      if (ll8_flag_ > (kDs41Ll16MaxFlag - 2u)) {
        constexpr size_t kLl8Bytes = static_cast<size_t>(kLl8Slots) * 4ULL *
                                     static_cast<size_t>(Config::kMaxSpecWindow) *
                                     static_cast<size_t>(Config::kDim) * sizeof(uint2);
        const int devs[4] = {stp[0]->dev, stp[1]->dev, stp[2]->dev, stp[3]->dev};
        const cudaStream_t streams[4] = {stp[0]->stream, stp[1]->stream, stp[2]->stream, stp[3]->stream};
        void* const bufs[4] = {stp[0]->d_ll8_buf, stp[1]->d_ll8_buf, stp[2]->d_ll8_buf, stp[3]->d_ll8_buf};
        const cudaError_t hce = ds41_reset_4rank_buffers_checked(devs, streams, bufs, kLl8Bytes);
        if (hce != cudaSuccess) {
          if (err) *err = std::string("CUDA LL16/LL8 layer headroom wrap reset failed on L") + std::to_string(l) + ": " + cudaGetErrorString(hce);
          return false;
        }
        ll8_flag_ = 0u;
        ll8_slot_ = 0;
      }
      const cudaError_t wce = advance_ll8(&ll8_attn_flag, &ll8_attn_slot);
      if (wce != cudaSuccess) {
        if (err) *err = std::string("CUDA LL8 AR1 wrap reset failed on L") + std::to_string(l) + ": " + cudaGetErrorString(wce);
        return false;
      }
    }
  }

  const auto pt0 = pfp_sync();
  const auto dt0 = decp_sync();
  cudaError_t tp_mh_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  static const bool use_dual_qkv = []() {
    if (const char* e = std::getenv("VXDS_DUAL_QKV")) return std::atoi(e) != 0;
    return true;
  }();
  bool allow_cublas_router = true;
  bool allow_cublas_f32 = true;
  bool allow_cublas_dense_sm = true;
  [[maybe_unused]] bool allow_cublas_dense_aux = true;
  [[maybe_unused]] bool tp_f32_cb_fail[4] = {false, false, false, false};
  [[maybe_unused]] bool tp_router_cb_fail[4] = {false, false, false, false};
  [[maybe_unused]] bool tp_dense_sm_cb_fail[4] = {false, false, false, false};
  [[maybe_unused]] bool tp_dense_aux_cb_fail[4] = {false, false, false, false};
  [[maybe_unused]] bool ffn_retry_pass = false;

  const int kvs_layer_tp = (ratio > 0) ? Config::kv_source_of(l) : -1;
  const int kv_slot_tp = (kvs_layer_tp >= 0) ? Config::kv_source_slot(kvs_layer_tp) : -1;
  const int prev_comp_tp = (ratio > 0) ? (start_pos / ratio) : 0;
  const int comp_len_tp = (ratio > 0)
                              ? ((skip_kv_src && ced && ced->full_comp_len >= 0)
                                     ? ced->full_comp_len
                                     : (is_tree ? (prev_comp_tp + tree_new_comp) : ((start_pos + seqlen) / ratio)))
                              : 0;
  const int new_comp_tp = (ratio > 0 && !skip_kv_src) ? (comp_len_tp - prev_comp_tp) : 0;

  constexpr int kLocalShInter = Config::kMoeInterDim / TP_N;
  [[maybe_unused]] uint32_t eager_attn_coll_gen = 0u;
  cudaError_t tp_ar1_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  // Codex R13 P0-1: Shared per-worker CUDA submission error collection & stream sync helpers across ALL TP phases.
  [[maybe_unused]] auto sync_tp_streams_for_retry = [&]() -> cudaError_t {
    cudaError_t first_ce = cudaSuccess;
    for (int r = 0; r < TP_N; ++r) {
      cudaError_t rce = cudaSetDevice(stp[r]->dev);
      if (rce == cudaSuccess) {
        if (stp[r]->stream) {
          const cudaError_t ce = cudaStreamSynchronize(stp[r]->stream);
          if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
        }
        if (stp[r]->aux_stream) {
          const cudaError_t ce = cudaStreamSynchronize(stp[r]->aux_stream);
          if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
        }
        if (stp[r]->d2h_stream) {
          const cudaError_t ce = cudaStreamSynchronize(stp[r]->d2h_stream);
          if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
        }
      }
      const cudaError_t lce = cudaGetLastError();
      if (rce == cudaSuccess) rce = lce;
      if (rce != cudaSuccess && first_ce == cudaSuccess) first_ce = rce;
    }
    return first_ce;
  };
  cudaError_t tp_phase_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  auto clear_tp_phase_ce = [&]() {
    for (int r = 0; r < 4; ++r) tp_phase_ce[r] = cudaSuccess;
  };
  auto rec_tp_ce = [&](int r, cudaError_t ce) {
    if (ce != cudaSuccess && tp_phase_ce[r] == cudaSuccess) tp_phase_ce[r] = ce;
  };
  auto check_tp_phase_ce = [&](const char* what) -> bool {
    int codes[4] = {static_cast<int>(tp_phase_ce[0]), static_cast<int>(tp_phase_ce[1]),
                    static_cast<int>(tp_phase_ce[2]), static_cast<int>(tp_phase_ce[3])};
    int fail_r = -1;
    const int first_err = ds41_first_rank_cuda_error(codes, TP_N, &fail_r);
    if (first_err != 0) {
      (void)sync_tp_streams_for_retry();
      if (err) {
        *err = std::string("CUDA TP ") + what + " failed on L" + std::to_string(l) +
               " rank " + std::to_string(fail_r) + ": " +
               cudaGetErrorString(static_cast<cudaError_t>(first_err));
      }
      return false;
    }
    return true;
  };
  auto rec_ar1_ce = [&](int r, cudaError_t ce) {
    if (ce != cudaSuccess && tp_ar1_ce[r] == cudaSuccess) tp_ar1_ce[r] = ce;
  };
  auto do_attn_ar = [&](int r) {
    auto& st = *stp[r];
    cudaStream_t sm = st.stream;
    rec_ar1_ce(r, cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0));
    if (tp_ar1_ce[r] == cudaSuccess) {
      if constexpr (TP_N == 2) {
        for (int k = 0; k < TP_N; ++k) {
          if (k != r && tp_ar1_ce[r] == cudaSuccess) rec_ar1_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ready_ev[buf], 0));
        }
        if (tp_ar1_ce[r] == cudaSuccess) {
          kern::launch_p2p_allreduce_f16_2_mhc_post(stp[0]->d_sub_local[buf], stp[1]->d_sub_local[buf],
                                                    st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm);
          rec_ar1_ce(r, cudaEventRecord(st.attn_ar_done_ev[buf], sm));
        }
      } else {
        if (use_ll8) {
          if (ll128_enabled_) {
            kern::launch_ll128_allreduce_f16_4_mhc_post(r, st.d_sub_local[buf], peer_ll128, ll8_attn_slot, ll8_attn_flag,
                                                        st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                        d_coll_gate_[r], eager_attn_coll_gen);
          } else if (ll16_enabled_) {
            kern::launch_ll16_allreduce_f16_4_mhc_post(r, st.d_sub_local[buf], peer_ll128, ll8_attn_slot, ll8_attn_flag,
                                                       st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                       d_coll_gate_[r], eager_attn_coll_gen);
          } else {
            kern::launch_ll8_allreduce_f16_4_mhc_post(r, st.d_sub_local[buf], peer_ll8, ll8_attn_slot, ll8_attn_flag,
                                                      st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                      d_coll_gate_[r], eager_attn_coll_gen);
          }
        } else {
          for (int k = 0; k < TP_N; ++k) {
            if (k != r && tp_ar1_ce[r] == cudaSuccess) rec_ar1_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ready_ev[buf], 0));
          }
          if (tp_ar1_ce[r] == cudaSuccess) {
            kern::launch_p2p_allreduce_f16_4_mhc_post(stp[0]->d_sub_local[buf], stp[1]->d_sub_local[buf],
                                                      stp[2]->d_sub_local[buf], stp[3]->d_sub_local[buf],
                                                      st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm);
            rec_ar1_ce(r, cudaEventRecord(st.attn_ar_done_ev[buf], sm));
          }
        }
      }
    }
    rec_ar1_ce(r, cudaGetLastError());
  };

  cudaError_t tp_moe_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
  auto do_ffn_prep_sh = [&](int r) {
    auto& st = *stp[r];
    auto& ly = st.layers[static_cast<size_t>(layer_idx)];
    cudaStream_t sm = st.stream;

    kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.ffn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);
    rec_tp_ce(r, cudaEventRecord(st.x_ready_ev, sm));
    if (tp_phase_ce[r] == cudaSuccess && r == 0 && cfg_.collect_imatrix && !ffn_retry_pass && st.d_imp_x != nullptr) {
      kern::launch_accum_sq_f16(st.d_x, st.d_imp_x + static_cast<size_t>(layer_idx) * Config::kDim,
                                seqlen, Config::kDim, sm);
    }

    // Wave 2/3B: Start `x` D2H on dedicated `d2h_stream` IMMEDIATELY after `mhc_pre_rmsnorm_f16` (in parallel with router!)
    // ONLY when this layer may need host `h_x_pin` (skips idle `x` D2H on 100% VRAM / P2P-only layers!).
    if (tp_phase_ce[r] == cudaSuccess && x_d2h_launched && r == 0 && st.d2h_stream != nullptr) {
      rec_tp_ce(r, cudaStreamWaitEvent(st.d2h_stream, st.x_ready_ev, 0));
      if (tp_phase_ce[r] == cudaSuccess) {
        rec_tp_ce(r, cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                     cudaMemcpyDeviceToHost, st.d2h_stream));
      }
      if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(st.x_d2h_ev, st.d2h_stream));
    }

    bool* const router_cb_fail = (TP_N == 4 && allow_cublas_router) ? &tp_router_cb_fail[r] : nullptr;
    bool* const ffn_sm_cb_fail = (TP_N == 4 && allow_cublas_dense_sm) ? &tp_dense_sm_cb_fail[r] : nullptr;
    if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaStreamWaitEvent(st.aux_stream, st.x_ready_ev, 0));
    if (tp_phase_ce[r] == cudaSuccess) {
      if (all_vram_gpu) {
        kern::launch_moe_router_sm70(st.d_x, ly.gate_w, ly.gate_bias, ly.gate_bias_vl,
                                     img_mask_host ? st.d_img_mask : nullptr,
                                     st.d_router_idx, st.d_router_w, st.d_router_scores, seqlen, Config::kDim,
                                     Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                                     Config::kRoutedScalingFactor, st.aux_stream, allow_cublas_router, router_cb_fail);
        rec_tp_ce(r, cudaEventRecord(st.router_done_ev, st.aux_stream));
      } else if (r == 0) {
        kern::launch_moe_router_sm70(st.d_x, ly.gate_w, ly.gate_bias, ly.gate_bias_vl,
                                     img_mask_host ? st.d_img_mask : nullptr,
                                     st.d_router_idx, st.d_router_w, st.d_router_scores, seqlen, Config::kDim,
                                     Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                                     Config::kRoutedScalingFactor, st.aux_stream, allow_cublas_router, router_cb_fail);
        const size_t n_route = static_cast<size_t>(seqlen) * Config::kNumExpertsPerTok;
        rec_tp_ce(r, cudaMemcpyAsync(st.h_router_idx_pin, st.d_router_idx, n_route * sizeof(int32_t), cudaMemcpyDeviceToHost, st.aux_stream));
        if (tp_phase_ce[r] == cudaSuccess) {
          rec_tp_ce(r, cudaMemcpyAsync(st.h_router_w_pin, st.d_router_w, n_route * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream));
        }
        if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(st.router_done_ev, st.aux_stream));
        if (tp_phase_ce[r] == cudaSuccess && x_d2h_launched && st.d2h_stream == nullptr) {
          rec_tp_ce(r, cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, st.aux_stream));
          if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(st.x_d2h_ev, st.aux_stream));
        }
      }
    }
    if (tp_phase_ce[r] == cudaSuccess) {
      kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                    st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
      rec_tp_ce(r, cudaEventRecord(st.mhc_ready_ev, st.aux_stream));
    }
    if (tp_phase_ce[r] == cudaSuccess) {
      dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, st.d_x, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                          st.d_sh_m, st.d_sh_g, st.d_sh_u, seqlen, kLocalShInter, Config::kDim,
                                          Config::kSwigluLimit, sm, allow_cublas_dense_sm, ffn_sm_cb_fail);
      if (ar_ffn[buf]) {
        for (int k = 0; k < TP_N; ++k) {
          if (k != r && tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaStreamWaitEvent(sm, stp[k]->ffn_ar_done_ev[buf], 0));
        }
      }
    }
    if (tp_phase_ce[r] == cudaSuccess) {
      dispatch_linear_quant_to_f32(ly.sh_w2_q8p, st.d_sh_m, ly.sh_w2_w, ly.sh_w2_s, st.d_y_accum_buf[buf],
                                   seqlen, Config::kDim, kLocalShInter, sm, allow_cublas_dense_sm, ffn_sm_cb_fail);
    }
    if (tp_phase_ce[r] == cudaSuccess && all_vram_gpu && !do_decp && !tp_router_cb_fail[r] && !tp_dense_sm_cb_fail[r]) {
      rec_tp_ce(r, cudaStreamWaitEvent(sm, st.router_done_ev, 0));
      if (tp_phase_ce[r] == cudaSuccess) {
        const size_t li_u = static_cast<size_t>(layer_idx);
        const uint8_t l_nt = (li_u < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_u] : 0u;
        bool moe_ok = false;
        if (l_nt == 2u && li_u < st.d_expert_tiers.size() && st.d_expert_tiers[li_u] != nullptr) {
          moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
              st.d_x, st.d_router_idx, st.d_router_w,
              st.d_expert_ptrs[li_u], st.d_expert_tiers[li_u],
              Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
              st.layer_tier_dtypes[li_u][0], st.layer_tier_dtypes[li_u][1],
              st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
              static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
        } else {
          const DType l_dt = (li_u < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_u][0] : st.uniform_vram_dtype;
          moe_ok = kern::launch_dspark_moe_gpu_sm70(
              st.d_x, st.d_router_idx, st.d_router_w, st.d_expert_ptrs[li_u],
              Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
              st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
              static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
        }
        if (!moe_ok) {
          const cudaError_t lce = cudaGetLastError();
          tp_moe_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
        }
        if (!use_ll8) rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], sm));
      }
    }
    rec_tp_ce(r, cudaGetLastError());
  };

  auto pt_attn = pt0;
  bool pre_moe_ran_graph = false;
  bool full_layer_ran_graph = false;
  [[maybe_unused]] uint32_t ll8_ffn_flag_pre = 0u;
  [[maybe_unused]] int ll8_ffn_slot_pre = 0;
  struct Tp4CollGateScope {
    int devs[4] = {-1, -1, -1, -1};
    bool active = false;
    Tp4CollGateScope(StageGpu* const* stages, bool en) : active(en) {
      if (active) {
        for (int i = 0; i < 4; ++i) {
          devs[i] = stages[i]->dev;
          kern::ds41_coll_gate_active_begin(devs[i]);
        }
      }
    }
    ~Tp4CollGateScope() {
      if (active) {
        for (int i = 0; i < 4; ++i) kern::ds41_coll_gate_active_end(devs[i]);
      }
    }
  };
  if constexpr (TP_N == 4) {
    // Codex R8 P0-1 + R9 P0-1/P0-2/P0-3/P1-3: Pre-reserve exact per-rank Split-K Attn scratch,
    // gate-internal all_vram_gpu MoE scratch (ONLY when `all_vram_gpu` actually runs inside the gate!),
    // and cuBLAS stream leases BEFORE any TP4 gated collective!
    const int prev_comp_p = (ratio > 0) ? (start_pos / ratio) : 0;
    const int comp_len_p = (ratio > 0)
                               ? ((skip_kv_src && ced && ced->full_comp_len >= 0)
                                      ? ced->full_comp_len
                                      : (is_tree ? (prev_comp_p + tree_new_comp) : ((start_pos + seqlen) / ratio)))
                               : 0;
    const int exact_total_topk = ds41_compute_exact_attn_total_topk(
        ratio, Config::is_index_source(l), win_cols, comp_len_p, *active_topk_k, Config::kIndexTopK);
    const int exact_sk = kern::csa2_sparse_attn_splitk(seqlen, kLocalHeads, exact_total_topk);
    const size_t need_attn_rows = (exact_sk > 1) ? (static_cast<size_t>(exact_sk) * seqlen * kLocalHeads) : 0ULL;
    const int total_moe = seqlen * Config::kNumExpertsPerTok;
    const int max_m_vtq = (seqlen <= 1) ? 1 : ((seqlen == 2) ? 2 : ((seqlen <= 8) ? 8 : std::min(seqlen, 16)));
    const bool want_f16 = ds41_vtq_batched_uses_f16(kern::vtq_prefill_f16_enabled(), seqlen, max_m_vtq);
    const bool need_gated_gpu_moe = ds41_tp4_needs_gated_all_vram_moe_prealloc(all_vram_gpu);
    const size_t li_u = static_cast<size_t>(layer_idx);
    for (int r = 0; r < 4; ++r) {
      const auto& st = *stp[r];
      bool need_vtq = false;
      bool need_q8 = false;
      if (need_gated_gpu_moe) {
        const uint8_t l_nt = (li_u < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_u] : 0u;
        const DType dt0 = (li_u < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_u][0] : st.uniform_vram_dtype;
        need_vtq = is_vtq_dtype(dt0);
        need_q8 = !is_vtq_dtype(dt0);
        if (l_nt == 2u && li_u < st.layer_tier_dtypes.size()) {
          const DType dt1 = st.layer_tier_dtypes[li_u][1];
          if (is_vtq_dtype(dt1)) need_vtq = true;
          else need_q8 = true;
        }
      }
      const size_t q8_x = need_q8 ? (static_cast<size_t>(seqlen) * (Config::kDim >> 5)) : 0ULL;
      const size_t q8_mid = need_q8 ? (static_cast<size_t>(total_moe) * (Config::kMoeInterDim >> 5)) : 0ULL;
      if (need_attn_rows > 0 || need_q8) {
        if (!kern::preallocate_dev_q8_scratch_for_step(
                st.dev, q8_x, q8_mid, need_attn_rows, false,
                /*strict_attn_required=*/cfg_.strict_lossless)) {
          const cudaError_t lce = cudaGetLastError();
          if (err) {
            *err = std::string("CUDA TP4 pre-step Q8/Attn scratch alloc failed on L") + std::to_string(l) +
                   " rank " + std::to_string(r) + ": " +
                   cudaGetErrorString(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
          }
          return false;
        }
      }
      if (need_vtq) {
        const size_t vx = static_cast<size_t>(seqlen) * (Config::kDim >> 7);
        const size_t vmid = static_cast<size_t>(total_moe) * (Config::kMoeInterDim >> 7);
        if (!kern::preallocate_dev_vtq_scratch_for_step(
                st.dev, vx, vmid,
                want_f16 ? vx : 0ULL,
                want_f16 ? vmid : 0ULL,
                false, /*strict_f16_required=*/cfg_.strict_lossless && want_f16)) {
          const cudaError_t lce = cudaGetLastError();
          if (err) {
            *err = std::string("CUDA TP4 pre-step VTQ scratch alloc failed on L") + std::to_string(l) +
                   " rank " + std::to_string(r) + ": " +
                   cudaGetErrorString(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation);
          }
          return false;
        }
      }
      // Codex R10 P0-1 + P1-3 + R11 P1-1: Exact per-stream cuBLAS pre-warming + all-rank consensus!
    }
    const bool aux_has_q8p_lin = ly0.wkv_q8p;
    const bool aux_has_fp8_lin = !ly0.wkv_q8p;
    const bool main_has_q8p_lin = ly0.wq_a_q8p || ly0.wq_b_q8p || ly0.wo_b_q8p || ly0.sh_q8p || ly0.sh_w2_q8p ||
                                  (ratio > 0 && Config::is_index_source(l) && comp_len_p > 0 && ly0.idx_wqb_q8p) ||
                                  (eng_buf != nullptr && ly0.eng_wkv_q8p);
    const bool main_has_fp8_lin = !(ly0.wq_a_q8p && ly0.wq_b_q8p && ly0.wo_b_q8p && ly0.sh_q8p && ly0.sh_w2_q8p) ||
                                  (ratio > 0 && Config::is_index_source(l) && comp_len_p > 0 && !ly0.idx_wqb_q8p) ||
                                  (eng_buf != nullptr && !ly0.eng_wkv_q8p);
    bool rank_router_cb_ok[4] = {false, false, false, false};
    bool rank_f32_cb_ok[4] = {false, false, false, false};
    bool rank_main_dense_cb_ok[4] = {false, false, false, false};
    bool rank_aux_dense_cb_ok[4] = {false, false, false, false};
    bool any_router_cb = false;
    bool any_f32_cb = false;
    bool any_main_dense_cb = false;
    bool any_aux_dense_cb = false;
    bool any_cb_failed = false;
    for (int r = 0; r < 4; ++r) {
      const auto& st = *stp[r];
      const Ds41CublasPrewarmPlan cp = ds41_layer_needs_cublas_prewarm(
          seqlen, ratio, Config::is_kv_source(l), skip_kv_src, use_dual_qkv,
          main_has_fp8_lin, main_has_q8p_lin, aux_has_fp8_lin, aux_has_q8p_lin,
          Config::kNumRoutedExperts, all_vram_gpu || (r == 0));
      bool ok_sm = true;
      bool ok_aux = true;
      if (cp.need_stream) {
        ok_sm = kern::preallocate_ds41_cublas_lease(st.dev, st.stream, cp.need_stream_w_scratch);
        if (!ok_sm) any_cb_failed = true;
      }
      if (cp.need_aux_stream) {
        ok_aux = kern::preallocate_ds41_cublas_lease(st.dev, st.aux_stream, cp.need_aux_w_scratch);
        if (!ok_aux) any_cb_failed = true;
      }
      if (cp.router_may_use_cublas) {
        any_router_cb = true;
        rank_router_cb_ok[r] = ok_aux;
      }
      if (cp.f32_comp_may_use_cublas) {
        any_f32_cb = true;
        rank_f32_cb_ok[r] = use_dual_qkv ? ok_aux : ok_sm;
      }
      if (cp.main_dense_may_use_cublas) {
        any_main_dense_cb = true;
        rank_main_dense_cb_ok[r] = ok_sm;
      }
      if (cp.aux_dense_may_use_cublas) {
        any_aux_dense_cb = true;
        rank_aux_dense_cb_ok[r] = ok_aux;
      }
    }
    if (any_cb_failed) {
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(stp[r]->dev);
        (void)cudaGetLastError();
      }
    }
    const bool cb_avail = (any_router_cb || any_f32_cb || any_main_dense_cb || any_aux_dense_cb)
                              ? kern::ds41_cublas_available()
                              : false;
    const Ds41CublasConsensus router_cons = ds41_resolve_tp4_cublas_consensus(
        any_router_cb, cfg_.strict_lossless, cb_avail, rank_router_cb_ok, all_vram_gpu ? 4 : 1);
    const Ds41CublasConsensus f32_cons = ds41_resolve_tp4_cublas_consensus(
        any_f32_cb, cfg_.strict_lossless, cb_avail, rank_f32_cb_ok, 4);
    const Ds41CublasConsensus main_dense_cons = ds41_resolve_tp4_cublas_consensus(
        any_main_dense_cb, cfg_.strict_lossless, cb_avail, rank_main_dense_cb_ok, 4);
    const Ds41CublasConsensus aux_dense_cons = ds41_resolve_tp4_cublas_consensus(
        any_aux_dense_cb, cfg_.strict_lossless, cb_avail, rank_aux_dense_cb_ok, 4);
    if (!router_cons.ok || !f32_cons.ok || !main_dense_cons.ok || !aux_dense_cons.ok) {
      if (err) {
        *err = std::string("CUDA TP4 strict_lossless cuBLAS pre-warm failed on L") + std::to_string(l) +
               " (router_ok=" + std::to_string(router_cons.ok ? 1 : 0) +
               ", f32_comp_ok=" + std::to_string(f32_cons.ok ? 1 : 0) +
               ", main_dense_ok=" + std::to_string(main_dense_cons.ok ? 1 : 0) +
               ", aux_dense_ok=" + std::to_string(aux_dense_cons.ok ? 1 : 0) + ")";
      }
      return false;
    }
    allow_cublas_router = router_cons.allow_cublas;
    allow_cublas_f32 = f32_cons.allow_cublas;
    allow_cublas_dense_sm = main_dense_cons.allow_cublas;
    allow_cublas_dense_aux = aux_dense_cons.allow_cublas;
  }

  [[maybe_unused]] auto compute_tp4_scratch_gen = [&]() -> uint64_t {
    if constexpr (TP_N == 4) {
      uint64_t qg[4], vg[4];
      for (int r = 0; r < 4; ++r) {
        qg[r] = kern::dev_q8_scratch_generation(stp[r]->dev);
        vg[r] = kern::dev_vtq_scratch_generation(stp[r]->dev);
      }
      return ds41_combine_ranks_scratch_gen(qg, vg);
    }
    return 1ULL;
  };
  [[maybe_unused]] auto copy_zc_ffn_flag_async = [](StageGpu& st, uint32_t flag_val, uint32_t coll_gen_val) -> cudaError_t {
    static_assert(offsetof(kern::BackboneLayerGraphArgs, coll_gen) ==
                      offsetof(kern::BackboneLayerGraphArgs, ll_ffn_flag) + sizeof(uint32_t),
                  "ll_ffn_flag and coll_gen must be contiguous for single 8-byte H2D");
    const int aslot = st.graph_args_cursor;
    st.graph_args_cursor = (aslot + 1) & (StageGpu::kGraphArgsRing - 1);
    if (st.graph_args_in_use[aslot] && st.graph_args_ev[aslot] != nullptr) {
      cudaError_t qce = cudaEventQuery(st.graph_args_ev[aslot]);
      if (qce == cudaErrorNotReady) qce = cudaEventSynchronize(st.graph_args_ev[aslot]);
      st.graph_args_in_use[aslot] = false;
      if (qce != cudaSuccess) return qce;
    }
    st.h_graph_args_ring[aslot].ll_ffn_flag = flag_val;
    st.h_graph_args_ring[aslot].coll_gen = coll_gen_val;
    cudaError_t ce = cudaMemcpyAsync(&st.d_graph_args->ll_ffn_flag,
                                     &st.h_graph_args_ring[aslot].ll_ffn_flag,
                                     2 * sizeof(uint32_t), cudaMemcpyHostToDevice, st.stream);
    if (ce == cudaSuccess && st.graph_args_ev[aslot] != nullptr) {
      ce = cudaEventRecord(st.graph_args_ev[aslot], st.stream);
      if (ce == cudaSuccess) st.graph_args_in_use[aslot] = true;
    }
    const cudaError_t lce = cudaGetLastError();
    return (ce != cudaSuccess) ? ce : lce;
  };

  if constexpr (TP_N == 4) {
    const int kvs_l_g = (ratio > 0) ? Config::kv_source_of(l) : -1;
    const int kv_slot_g = (kvs_l_g >= 0) ? Config::kv_source_slot(kvs_l_g) : -1;
    const int prev_comp_g = (ratio > 0) ? (start_pos / ratio) : 0;
    const int comp_len_g = (ratio > 0)
                               ? (is_tree ? (prev_comp_g + tree_new_comp) : ((start_pos + seqlen) / ratio))
                               : 0;
    const bool has_eng_g = (eng_buf != nullptr);
    const bool eng_pin_ready_g =
        has_eng_g && (eng_i >= 0) && (h_engram_pin_[eng_i] != nullptr) &&
        (seqlen <= h_engram_pin_cap_) && (eng_buf == h_engram_pin_[eng_i]) &&
        (stp[0]->d_eng_in != nullptr) && (stp[1]->d_eng_in != nullptr) &&
        (stp[2]->d_eng_in != nullptr) && (stp[3]->d_eng_in != nullptr);
    const bool is_idx_src_g = (ratio > 0 && Config::is_index_source(l) && !Config::is_kv_source(l) && comp_len_g > 0);
    const int comp_cap_bucket_g = is_idx_src_g ? ds41_indexer_comp_cap_bucket(comp_len_g) : 0;
    const bool use_tc_idx_g = is_idx_src_g && (comp_len_g >= 256);
    const bool has_cmask_g =
        is_idx_src_g && (l > Config::kCandidateSourceLayer) &&
        (comp_len_g > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize) &&
        (stp[0]->candidate_mask != nullptr);
    const int topk_k_g = (ratio > 0) ? (is_idx_src_g ? std::min(Config::kIndexTopK, comp_len_g) : (*active_topk_k)) : 0;
    const bool has_comp_g = (ratio > 0 && comp_len_g > 0 && topk_k_g > 0 && kv_slot_g >= 0);
    const int total_topk_g = has_comp_g ? (win_cols + topk_k_g) : win_cols;
    const int attn_sk_g = kern::csa2_sparse_attn_splitk(seqlen, kLocalHeads, total_topk_g);
    Ds41BackboneGraphEligibilityInput g_in{};
    g_in.graph_enabled = cuda_graph_enabled_;
    g_in.tp_n = TP_N;
    g_in.use_ll_collective = use_ll8;
    g_in.layer_id = l;
    g_in.seqlen = seqlen;
    g_in.start_pos = start_pos;
    g_in.comp_len = comp_len_g;
    g_in.has_img_mask = (img_mask_host != nullptr);
    g_in.collect_imatrix = cfg_.collect_imatrix;
    g_in.has_engram_on_layer = has_eng_g;
    g_in.is_ced_active = (ced != nullptr && ced->active);
    g_in.skip_kv_source = skip_kv_src;
    g_in.is_profiling = (do_decp || do_pfp);
    g_in.engram_pinned_ready = eng_pin_ready_g;
    g_in.is_tree = is_tree;
    auto copy_backbone_graph_args_async = [](StageGpu& st, const kern::BackboneLayerGraphArgs& args) -> cudaError_t {
      const int aslot = st.graph_args_cursor;
      st.graph_args_cursor = (aslot + 1) & (StageGpu::kGraphArgsRing - 1);
      if (st.graph_args_in_use[aslot] && st.graph_args_ev[aslot] != nullptr) {
        cudaError_t qce = cudaEventQuery(st.graph_args_ev[aslot]);
        if (qce == cudaErrorNotReady) qce = cudaEventSynchronize(st.graph_args_ev[aslot]);
        st.graph_args_in_use[aslot] = false;
        if (qce != cudaSuccess) return qce;
      }
      st.h_graph_args_ring[aslot] = args;
      cudaError_t ce = cudaMemcpyAsync(st.d_graph_args, &st.h_graph_args_ring[aslot],
                                       sizeof(kern::BackboneLayerGraphArgs), cudaMemcpyHostToDevice, st.stream);
      if (ce == cudaSuccess && st.graph_args_ev[aslot] != nullptr) {
        ce = cudaEventRecord(st.graph_args_ev[aslot], st.stream);
        if (ce == cudaSuccess) st.graph_args_in_use[aslot] = true;
      }
      const cudaError_t lce = cudaGetLastError();
      return (ce != cudaSuccess) ? ce : lce;
    };
    const bool pre_graph_elig =
        ds41_is_backbone_graph_eligible(g_in) && !ar_attn[buf] && !ar_ffn[buf] &&
        (stp[0]->d_graph_args != nullptr) && (stp[0]->h_graph_args_ring != nullptr) &&
        (h_coll_gate_ != nullptr) && (d_coll_gate_[0] != nullptr);

    if (pre_graph_elig) {
      StageGpu::PreMoeGraphKey gkey{};
      gkey.layer_idx = layer_idx;
      gkey.seqlen = seqlen;
      gkey.attn_sk = attn_sk_g;
      gkey.comp_cap_bucket = comp_cap_bucket_g;
      gkey.flags = static_cast<uint16_t>(
          (is_tree ? 1u : 0u) |
          (has_comp_g ? 2u : 0u) |
          (all_vram_gpu ? 4u : 0u) |
          (x_d2h_launched ? 8u : 0u) |
          ((static_cast<uint16_t>(collective_mode_) & 3u) << 4u) |
          (allow_cublas_router ? 64u : 0u) |
          (allow_cublas_f32 ? 128u : 0u) |
          (has_eng_g ? 256u : 0u) |
          (allow_cublas_dense_sm ? 512u : 0u) |
          (allow_cublas_dense_aux ? 1024u : 0u) |
          (is_idx_src_g ? 2048u : 0u) |
          (has_cmask_g ? 4096u : 0u) |
          (use_tc_idx_g ? 8192u : 0u));
      gkey.h4_ptr = reinterpret_cast<uintptr_t>(stp[0]->d_h4);

      StageGpu::PreMoeGraphEntry* ent[4] = {nullptr, nullptr, nullptr, nullptr};
      bool all_ent_ok = true;
      for (int r = 0; r < 4; ++r) {
        auto& vec = stp[r]->pre_moe_graphs;
        for (auto& e : vec) {
          if (e.key == gkey) { ent[r] = &e; break; }
        }
        if (ent[r] == nullptr && vec.size() < 96) {
          vec.push_back(StageGpu::PreMoeGraphEntry{});
          ent[r] = &vec.back();
          ent[r]->key = gkey;
        }
        if (ent[r] == nullptr || ent[r]->failed) { all_ent_ok = false; break; }
      }

      const uint64_t cur_scratch_gen = compute_tp4_scratch_gen();
      if (all_ent_ok && ent[0]->exec != nullptr) {
        bool stale_scratch = false;
        for (int r = 0; r < 4; ++r) {
          if (ds41_graph_needs_scratch_invalidation(ent[r]->scratch_gen, cur_scratch_gen)) {
            stale_scratch = true;
            break;
          }
        }
        if (stale_scratch) {
          // P0-4: Underlying DevQ8Scratch/DevVtqScratch reallocated -> sync, destroy stale graphs & re-warm!
          for (int r = 0; r < 4; ++r) {
            cudaSetDevice(stp[r]->dev);
            if (stp[r]->stream) (void)cudaStreamSynchronize(stp[r]->stream);
            if (stp[r]->aux_stream) (void)cudaStreamSynchronize(stp[r]->aux_stream);
            if (stp[r]->d2h_stream) (void)cudaStreamSynchronize(stp[r]->d2h_stream);
            if (ent[r]->exec != nullptr) {
              cudaGraphExecDestroy(ent[r]->exec);
              ent[r]->exec = nullptr;
            }
            ent[r]->scratch_gen = 0ULL;
            ent[r]->warmed = false;
          }
        }
      }

      if (all_ent_ok) {
        if (!ent[0]->warmed) {
          // Nit 1: Do NOT increment graph_misses here; eager fallthrough below increments graph_misses once!
          for (int r = 0; r < 4; ++r) ent[r]->warmed = true;
        } else {
          if (all_vram_gpu) {
            const cudaError_t wce = advance_ll8(&ll8_ffn_flag_pre, &ll8_ffn_slot_pre);
            if (wce != cudaSuccess) {
              if (err) *err = std::string("CUDA LL8 Pre-MoE graph wrap reset failed on L") + std::to_string(l) + ": " + cudaGetErrorString(wce);
              return false;
            }
          }
          uint32_t pre_coll_gen = 0u;
          {
            const cudaError_t gce = next_coll_gen(&pre_coll_gen);
            if (gce != cudaSuccess) {
              if (err) *err = std::string("CUDA Pre-MoE graph gate wrap reset failed on L") + std::to_string(l) + ": " + cudaGetErrorString(gce);
              return false;
            }
          }
          kern::BackboneLayerGraphArgs bga{};
          bga.start_pos = start_pos;
          bga.win_len = win_len;
          bga.win_cols = win_cols;
          bga.comp_len = comp_len_g;
          bga.topk_k = topk_k_g;
          bga.total_topk = total_topk_g;
          bga.topk_delta = topk_delta;
          bga.max_depth = is_tree ? tree->max_depth() : 0;
          bga.ll_attn_flag = ll8_attn_flag;
          bga.ll_ffn_flag = ll8_ffn_flag_pre;
          bga.coll_gen = pre_coll_gen;
          bga.pos_offs_packed = pos_offs;
          bga.twm = twm;
          bga.idxm = idxm;

          static const bool use_dual_qkv_g = []() {
            if (const char* e = std::getenv("VXDS_DUAL_QKV")) return std::atoi(e) != 0;
            return true;
          }();
          struct PreMoeCapEvents {
            cudaEvent_t h4 = nullptr;
            cudaEvent_t mhc = nullptr;
            cudaEvent_t x = nullptr;
            cudaEvent_t kv = nullptr;
            cudaEvent_t x_d2h = nullptr;
            cudaEvent_t router = nullptr;
          };
          auto emit_pre_moe_graph_rank = [&](int r, const PreMoeCapEvents& cev) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(layer_idx)];
            cudaStream_t sm = st.stream;
            const kern::BackboneLayerGraphArgs* d_ga = st.d_graph_args;
            bool* const g_sm_cb_fail = allow_cublas_dense_sm ? &tp_dense_sm_cb_fail[r] : nullptr;
            bool* const g_aux_cb_fail = (use_dual_qkv_g ? allow_cublas_dense_aux : allow_cublas_dense_sm)
                                            ? (use_dual_qkv_g ? &tp_dense_aux_cb_fail[r] : &tp_dense_sm_cb_fail[r])
                                            : nullptr;
            const bool g_kv_allow_cb = use_dual_qkv_g ? allow_cublas_dense_aux : allow_cublas_dense_sm;

            // Pillar 3: L1 Engram captured inside Pre-MoE Graph (`st.d_eng_in` pre-uploaded in Phase A!).
            if (has_eng_g) {
              dispatch_linear_quant(ly.eng_wkv_q8p, st.d_eng_in, ly.eng_wkv_w, ly.eng_wkv_s, st.d_eng_kv,
                                    seqlen, 5 * Config::kDim, EngramHostRuntime::kOutDim, sm,
                                    allow_cublas_dense_sm, g_sm_cb_fail);
              kern::launch_engram_gate_add_sm70(st.d_h4, st.d_eng_kv, ly.eng_q_w, ly.eng_k_w,
                                                nullptr, seqlen, Config::kDim, Config::kRmsNormEps,
                                                Config::kEngramClampVal, sm);
            }

            if (l >= 37 && l <= 39 && st.d_main_hiddens != nullptr) {
              kern::launch_mhc_mean(st.d_h4, st.d_sub, seqlen, Config::kDim, sm);
              tp_mh_ce[r] = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(l - 37) * Config::kDim,
                                              3 * Config::kDim * sizeof(__half),
                                              st.d_sub, Config::kDim * sizeof(__half),
                                              Config::kDim * sizeof(__half), seqlen, cudaMemcpyDeviceToDevice, sm);
            }
            cudaEventRecord(cev.h4, sm);
            cudaStreamWaitEvent(st.aux_stream, cev.h4, 0);
            kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                          st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
            cudaEventRecord(cev.mhc, st.aux_stream);
            kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.attn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);

            const float* rcos = (ratio > 0) ? st.rope_comp_cos : st.rope_base_cos;
            const float* rsin = (ratio > 0) ? st.rope_comp_sin : st.rope_base_sin;
            cudaStream_t kv_sm = use_dual_qkv_g ? st.aux_stream : sm;
            if (use_dual_qkv_g) {
              cudaEventRecord(cev.x, sm);
              cudaStreamWaitEvent(st.aux_stream, cev.x, 0);
            }
            dispatch_linear_quant(ly.wkv_q8p, st.d_x, ly.wkv_w, ly.wkv_s, st.d_kv, seqlen, Config::kHeadDim, Config::kDim,
                                  kv_sm, g_kv_allow_cb, g_aux_cb_fail);
            dispatch_kv_rmsnorm_rope_fp8_dev(st.d_kv, ly.kv_norm, rcos, rsin, seqlen,
                                             Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                             &d_ga->start_pos, 0, 1, false, kv_sm, &d_ga->pos_offs_packed, is_tree);
            if (is_tree) {
              kern::launch_window_kv_gather_and_idxs_tree_dev(st.d_kv, ly.win_kv_cache, ly.win_backup_kv,
                                                              st.d_win_cat, st.d_win_idxs, d_ga, seqlen,
                                                              Config::kSlidingWindow, Config::kHeadDim, kv_sm);
            } else {
              kern::launch_window_kv_gather_commit_sm70_dev(st.d_kv, ly.win_kv_cache, ly.win_backup_kv,
                                                            st.d_win_cat, st.d_win_idxs, seqlen, &d_ga->start_pos,
                                                            Config::kSlidingWindow, Config::kHeadDim, kv_sm, -1);
            }
            if (use_dual_qkv_g) cudaEventRecord(cev.kv, st.aux_stream);

            dispatch_linear_quant(ly.wq_a_q8p, st.d_x, ly.wq_a_w, ly.wq_a_s, st.d_qr, seqlen, Config::kQLoraRank, Config::kDim,
                                  sm, allow_cublas_dense_sm, g_sm_cb_fail);
            kern::launch_rmsnorm_f16(st.d_qr, ly.q_norm, st.d_qr, seqlen, Config::kQLoraRank, Config::kRmsNormEps, sm);
            dispatch_linear_quant(ly.wq_b_q8p, st.d_qr, ly.wq_b_w, ly.wq_b_s, st.d_q, seqlen,
                                  kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm, allow_cublas_dense_sm, g_sm_cb_fail);
            kern::launch_apply_rope_f16_dev(st.d_q, rcos, rsin, seqlen, kLocalHeads, Config::kHeadDim,
                                            Config::kRopeHeadDim, &d_ga->start_pos, 0, 1, false, sm,
                                            &d_ga->pos_offs_packed, is_tree);

            // Pillar 3: Index-Source layers (L24, L28, L32, L36) captured via bucketed `_dev` indexer kernels!
            if (is_idx_src_g) {
              dispatch_linear_quant(ly.idx_wqb_q8p, st.d_qr, ly.idx_wqb_w, ly.idx_wqb_s, st.d_idx_q,
                                    seqlen, Config::kIndexNumHeads * Config::kIndexHeadDim, Config::kQLoraRank, sm,
                                    allow_cublas_dense_sm, g_sm_cb_fail);
              kern::launch_apply_rope_f16_dev(st.d_idx_q, rcos, rsin, seqlen, Config::kIndexNumHeads,
                                              Config::kIndexHeadDim, Config::kRopeHeadDim, &d_ga->start_pos,
                                              0, 1, false, sm, &d_ga->pos_offs_packed, is_tree);
              kern::launch_act_quant_fp4_inplace(st.d_idx_q, seqlen,
                                                 Config::kIndexNumHeads * Config::kIndexHeadDim, 32, false, sm);
              kern::launch_linear_f16_to_f32_sm70(st.d_x, ly.idx_weights_proj, st.d_idx_w, seqlen,
                                                  Config::kIndexNumHeads, Config::kDim, sm);
            }

            if (use_dual_qkv_g) cudaStreamWaitEvent(sm, cev.kv, 0);
            if (is_idx_src_g) {
              const uint8_t* cmask_g = has_cmask_g ? st.candidate_mask : nullptr;
              if (is_tree) {
                kern::launch_csa2_indexer_score_tree_dev(st.d_idx_q, st.index_k[kv_slot_g], st.d_idx_w, cmask_g,
                                                         st.d_idx_scores, seqlen, d_ga, comp_cap_bucket_g,
                                                         use_tc_idx_g, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
                kern::launch_csa2_indexer_topk_tree_dev(st.d_idx_scores, st.shared_topk_idxs, seqlen, d_ga, sm);
              } else {
                kern::launch_csa2_indexer_score_dev(st.d_idx_q, st.index_k[kv_slot_g], st.d_idx_w, cmask_g,
                                                    st.d_idx_scores, seqlen, d_ga, comp_cap_bucket_g, use_tc_idx_g,
                                                    ratio, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
                kern::launch_csa2_indexer_topk_dev(st.d_idx_scores, st.shared_topk_idxs, seqlen, d_ga, ratio, sm);
              }
            }
            int32_t* attn_idxs_g = st.d_win_idxs;
            if (has_comp_g) {
              kern::launch_concat_attn_idxs_dev(st.d_win_idxs, st.shared_topk_idxs, st.d_full_idxs, seqlen, d_ga, sm);
              attn_idxs_g = st.d_full_idxs;
            }
            kern::launch_csa2_sparse_attn_sm70_dev(st.d_q, st.d_win_cat, &d_ga->win_len, 0,
                                                   has_comp_g ? st.compress_kv[kv_slot_g] : nullptr,
                                                   has_comp_g ? &d_ga->comp_len : nullptr, 0,
                                                   ly.attn_sink, attn_idxs_g, st.d_attn_o,
                                                   seqlen, kLocalHeads, Config::kHeadDim,
                                                   &d_ga->total_topk, attn_sk_g,
                                                   1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
            kern::launch_rope_act_quant_fp8_f16_dev(st.d_attn_o, rcos, rsin, seqlen, kLocalHeads, Config::kHeadDim,
                                                    Config::kRopeHeadDim, &d_ga->start_pos, 0, 1, true, sm,
                                                    &d_ga->pos_offs_packed, is_tree);
            kern::launch_blockdiag_woa_f16_sm70(st.d_attn_o, ly.wo_a_w, st.d_woa_o, seqlen,
                                                kLocalGroups, Config::kOLoraRank,
                                                (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm,
                                                allow_cublas_dense_sm, g_sm_cb_fail);
            dispatch_linear_quant(ly.wo_b_q8p, st.d_woa_o, ly.wo_b_w, ly.wo_b_s, st.d_sub_local[buf], seqlen,
                                  Config::kDim, kLocalWoK, sm, allow_cublas_dense_sm, g_sm_cb_fail);

            cudaStreamWaitEvent(sm, cev.mhc, 0);
            if (ll128_enabled_) {
              kern::launch_ll128_allreduce_f16_4_mhc_post_devflag(r, st.d_sub_local[buf], peer_ll128, &d_ga->ll_attn_flag, 0u,
                                                                  st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                                  d_coll_gate_[r], &d_ga->coll_gen);
            } else if (ll16_enabled_) {
              kern::launch_ll16_allreduce_f16_4_mhc_post_devflag(r, st.d_sub_local[buf], peer_ll128, &d_ga->ll_attn_flag, 0u,
                                                                 st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                                 d_coll_gate_[r], &d_ga->coll_gen);
            } else {
              kern::launch_ll8_allreduce_f16_4_mhc_post_devflag(r, st.d_sub_local[buf], peer_ll8, &d_ga->ll_attn_flag, 0u,
                                                                st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                                d_coll_gate_[r], &d_ga->coll_gen);
            }
            __half* const h4_mid = st.d_h4_alt;
            __half* const h4_orig = st.d_h4;
            float* const pre_mid = st.d_next_pre;
            float* const pre_orig = st.d_pre_mix;

            kern::launch_mhc_pre_rmsnorm_f16(h4_mid, pre_mid, ly.ffn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);
            cudaEventRecord(cev.x, sm);
            if (x_d2h_launched && r == 0 && st.d2h_stream != nullptr) {
              cudaStreamWaitEvent(st.d2h_stream, cev.x, 0);
              cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, st.d2h_stream);
              cudaEventRecord(cev.x_d2h, st.d2h_stream);
            }
            cudaStreamWaitEvent(st.aux_stream, cev.x, 0);
            bool* const cap_r_cb_fail = allow_cublas_router ? &tp_router_cb_fail[r] : nullptr;
            if (all_vram_gpu) {
              kern::launch_moe_router_sm70(st.d_x, ly.gate_w, ly.gate_bias, ly.gate_bias_vl, nullptr,
                                           st.d_router_idx, st.d_router_w, st.d_router_scores, seqlen, Config::kDim,
                                           Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                                           Config::kRoutedScalingFactor, st.aux_stream, allow_cublas_router, cap_r_cb_fail);
              cudaEventRecord(cev.router, st.aux_stream);
            } else if (r == 0) {
              kern::launch_moe_router_sm70(st.d_x, ly.gate_w, ly.gate_bias, ly.gate_bias_vl, nullptr,
                                           st.d_router_idx, st.d_router_w, st.d_router_scores, seqlen, Config::kDim,
                                           Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                                           Config::kRoutedScalingFactor, st.aux_stream, allow_cublas_router, cap_r_cb_fail);
              const size_t n_route = static_cast<size_t>(seqlen) * Config::kNumExpertsPerTok;
              cudaMemcpyAsync(st.h_router_idx_pin, st.d_router_idx, n_route * sizeof(int32_t), cudaMemcpyDeviceToHost, st.aux_stream);
              cudaMemcpyAsync(st.h_router_w_pin, st.d_router_w, n_route * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream);
              if (x_d2h_launched && st.d2h_stream == nullptr) {
                cudaMemcpyAsync(st.h_x_pin, st.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, st.aux_stream);
              }
            }
            kern::launch_mhc_mix_sinkhorn(h4_mid, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                          pre_orig, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
            cudaEventRecord(cev.mhc, st.aux_stream);

            dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, st.d_x, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                                st.d_sh_m, st.d_sh_g, st.d_sh_u, seqlen, kLocalShInter, Config::kDim,
                                                Config::kSwigluLimit, sm, allow_cublas_dense_sm, g_sm_cb_fail);
            dispatch_linear_quant_to_f32(ly.sh_w2_q8p, st.d_sh_m, ly.sh_w2_w, ly.sh_w2_s, st.d_y_accum_buf[buf],
                                         seqlen, Config::kDim, kLocalShInter, sm, allow_cublas_dense_sm, g_sm_cb_fail);

            if (all_vram_gpu) {
              cudaStreamWaitEvent(sm, cev.router, 0);
              const size_t li_u = static_cast<size_t>(layer_idx);
              const uint8_t l_nt = (li_u < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_u] : 0u;
              bool moe_ok = false;
              if (l_nt == 2u && li_u < st.d_expert_tiers.size() && st.d_expert_tiers[li_u] != nullptr) {
                moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
                    st.d_x, st.d_router_idx, st.d_router_w,
                    st.d_expert_ptrs[li_u], st.d_expert_tiers[li_u],
                    Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
                    st.layer_tier_dtypes[li_u][0], st.layer_tier_dtypes[li_u][1],
                    st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                    static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                    Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
              } else {
                const DType l_dt = (li_u < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_u][0] : st.uniform_vram_dtype;
                moe_ok = kern::launch_dspark_moe_gpu_sm70(
                    st.d_x, st.d_router_idx, st.d_router_w, st.d_expert_ptrs[li_u],
                    Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
                    st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                    static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                    Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
              }
              if (!moe_ok) {
                const cudaError_t lce = cudaGetLastError();
                tp_moe_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
              }
              cudaStreamWaitEvent(sm, cev.mhc, 0);
              if (ll128_enabled_) {
                kern::launch_ll128_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                                                                    /*use_bf16=*/true, h4_mid, st.d_post, st.d_comb, h4_orig,
                                                                    seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
              } else if (ll16_enabled_) {
                kern::launch_ll16_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                                                                   h4_mid, st.d_post, st.d_comb, h4_orig,
                                                                   seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
              } else {
                kern::launch_ll8_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll8, &d_ga->ll_ffn_flag, 0u,
                                                                  h4_mid, st.d_post, st.d_comb, h4_orig,
                                                                  seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
              }
            } else {
              // Join forked aux_stream & d2h_stream back onto sm before ending stream capture!
              cudaStreamWaitEvent(sm, cev.mhc, 0);
              if (x_d2h_launched && r == 0 && st.d2h_stream != nullptr) {
                cudaStreamWaitEvent(sm, cev.x_d2h, 0);
              }
            }
          };

          if (ent[0]->exec == nullptr) {
            const uint64_t pre_cap_gen = compute_tp4_scratch_gen();
            bool cap_ok = true;
            for (int r = 0; r < 4; ++r) {
              tp_router_cb_fail[r] = false;
              tp_dense_sm_cb_fail[r] = false;
              tp_dense_aux_cb_fail[r] = false;
            }
            cudaGraph_t cap_g[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int r = 0; r < 4; ++r) {
              auto& st = *stp[r];
              cudaSetDevice(st.dev);
              cudaStreamSynchronize(st.stream);
              cudaStreamSynchronize(st.aux_stream);
              if (st.d2h_stream) cudaStreamSynchronize(st.d2h_stream);
              // Use dedicated capture-only fork/join events so live runtime events (st.x_ready_ev, etc.)
              // NEVER enter CUDA's stream-capture state and can never fail external cross-device waits!
              PreMoeCapEvents cev{};
              auto destroy_cev = [&]() {
                if (cev.h4) cudaEventDestroy(cev.h4);
                if (cev.mhc) cudaEventDestroy(cev.mhc);
                if (cev.x) cudaEventDestroy(cev.x);
                if (cev.kv) cudaEventDestroy(cev.kv);
                if (cev.x_d2h) cudaEventDestroy(cev.x_d2h);
                if (cev.router) cudaEventDestroy(cev.router);
              };
              if (cudaEventCreateWithFlags(&cev.h4, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&cev.mhc, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&cev.x, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&cev.kv, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&cev.x_d2h, cudaEventDisableTiming) != cudaSuccess ||
                  cudaEventCreateWithFlags(&cev.router, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                destroy_cev();
                cap_ok = false;
                break;
              }
              if (cudaStreamBeginCapture(st.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                (void)cudaGetLastError();
                destroy_cev();
                cap_ok = false;
                break;
              }
              emit_pre_moe_graph_rank(r, cev);
              const cudaError_t ece = cudaStreamEndCapture(st.stream, &cap_g[r]);
              destroy_cev();
              if (ece != cudaSuccess || cap_g[r] == nullptr || tp_mh_ce[r] != cudaSuccess ||
                  tp_moe_ce[r] != cudaSuccess || tp_router_cb_fail[r] ||
                  tp_dense_sm_cb_fail[r] || tp_dense_aux_cb_fail[r]) {
                (void)cudaGetLastError();
                tp_mh_ce[r] = cudaSuccess;
                tp_moe_ce[r] = cudaSuccess;
                cap_ok = false;
                break;
              }
            }
            const uint64_t post_cap_gen = compute_tp4_scratch_gen();
            if (cap_ok && post_cap_gen != pre_cap_gen) {
              cap_ok = false;
            }
            if (cap_ok) {
              for (int r = 0; r < 4; ++r) {
                cudaSetDevice(stp[r]->dev);
                const cudaError_t ice = cudaGraphInstantiate(&ent[r]->exec, cap_g[r], nullptr, nullptr, 0);
                if (ice != cudaSuccess || ent[r]->exec == nullptr) {
                  (void)cudaGetLastError();
                  cap_ok = false;
                  break;
                }
                ent[r]->scratch_gen = post_cap_gen;
              }
            }
            for (int r = 0; r < 4; ++r) {
              if (cap_g[r] != nullptr) {
                cudaSetDevice(stp[r]->dev);
                cudaGraphDestroy(cap_g[r]);
              }
            }
            if (!cap_ok) {
              for (int r = 0; r < 4; ++r) {
                if (ent[r]->exec != nullptr) {
                  cudaSetDevice(stp[r]->dev);
                  cudaGraphExecDestroy(ent[r]->exec);
                  ent[r]->exec = nullptr;
                }
                ent[r]->scratch_gen = 0ULL;
                ent[r]->failed = true;
              }
            }
            // Codex R11 P0-1: Handle runtime cuBLAS failure during Backbone graph capture cleanly!
            const Ds41CublasRuntimeAction cap_act =
                ds41_resolve_tp4_cublas_runtime_failure(tp_router_cb_fail, all_vram_gpu ? 4 : 1, cfg_.strict_lossless);
            const Ds41CublasRuntimeAction cap_sm_act =
                ds41_resolve_tp4_cublas_runtime_failure(tp_dense_sm_cb_fail, 4, cfg_.strict_lossless);
            const Ds41CublasRuntimeAction cap_aux_act =
                ds41_resolve_tp4_cublas_runtime_failure(tp_dense_aux_cb_fail, 4, cfg_.strict_lossless);
            for (int r = 0; r < 4; ++r) {
              tp_router_cb_fail[r] = false;
              tp_dense_sm_cb_fail[r] = false;
              tp_dense_aux_cb_fail[r] = false;
            }
            if (cap_act == Ds41CublasRuntimeAction::FailStrict ||
                cap_sm_act == Ds41CublasRuntimeAction::FailStrict ||
                cap_aux_act == Ds41CublasRuntimeAction::FailStrict) {
              if (err) {
                *err = std::string("CUDA TP4 strict_lossless cuBLAS runtime failure during graph capture on L") +
                       std::to_string(l);
              }
              return false;
            }
            if (cap_act == Ds41CublasRuntimeAction::RetryAllNative) allow_cublas_router = false;
            if (cap_sm_act == Ds41CublasRuntimeAction::RetryAllNative) allow_cublas_dense_sm = false;
            if (cap_aux_act == Ds41CublasRuntimeAction::RetryAllNative) allow_cublas_dense_aux = false;
          }

          if (ent[0]->exec != nullptr) {
            const auto mp_g0 = do_mprof ? mp_now() : std::chrono::steady_clock::time_point{};
            // P0-3 + P0-8 + Pillar 3: Phase A — prepare & H2D graph args (+ pinned Engram input on L1) on all 4 ranks!
            cudaError_t prep_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            run_ranks([&](int r) {
              cudaError_t ce = copy_backbone_graph_args_async(*stp[r], bga);
              if (ce == cudaSuccess && has_eng_g) {
                ce = cudaMemcpyAsync(stp[r]->d_eng_in, eng_buf, eng_bytes, cudaMemcpyHostToDevice, stp[r]->stream);
                const cudaError_t elce = cudaGetLastError();
                if (ce == cudaSuccess) ce = elce;
              }
              prep_ce[r] = ce;
            });
            int prep_codes[4] = {static_cast<int>(prep_ce[0]), static_cast<int>(prep_ce[1]),
                                 static_cast<int>(prep_ce[2]), static_cast<int>(prep_ce[3])};
            int fail_r = -1;
            if (!ds41_all_ranks_ok(prep_codes, 4, &fail_r)) {
              for (int k = 0; k < 4; ++k) {
                cudaSetDevice(stp[k]->dev);
                if (stp[k]->stream) (void)cudaStreamSynchronize(stp[k]->stream);
                (void)cudaGetLastError();
              }
              if (err) {
                *err = std::string("CUDA backbone graph args H2D failed on L") + std::to_string(l) +
                       " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(prep_ce[fail_r]);
              }
              return false;
            }
            // P0-8 + Codex R2 P0-B + R15 P1-2: Phase B — launch graph on all 4 ranks, merge cudaGetLastError()
            // immediately after cudaGraphLaunch() into launch_ce[r] for gate resolution, and keep post_ev_ce[r]
            // strictly for post-event record errors!
            cudaError_t launch_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            cudaError_t post_ev_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            {
              Tp4CollGateScope gate_guard(stp, true);
              run_ranks([&](int r) {
                auto& st = *stp[r];
                cudaError_t gce = cudaGraphLaunch(ent[r]->exec, st.stream);
                const cudaError_t glce = cudaGetLastError();
                if (gce == cudaSuccess) gce = glce;
                launch_ce[r] = gce;
                if (gce == cudaSuccess && !all_vram_gpu && r == 0) {
                  cudaError_t ece = cudaEventRecord(st.router_done_ev, st.stream);
                  if (ece == cudaSuccess) ece = cudaEventRecord(st.x_ready_ev, st.stream);
                  if (ece == cudaSuccess && x_d2h_launched) ece = cudaEventRecord(st.x_d2h_ev, st.stream);
                  const cudaError_t elce = cudaGetLastError();
                  if (ece == cudaSuccess) ece = elce;
                  post_ev_ce[r] = ece;
                }
              });
              int launch_codes[4] = {static_cast<int>(launch_ce[0]), static_cast<int>(launch_ce[1]),
                                     static_cast<int>(launch_ce[2]), static_cast<int>(launch_ce[3])};
              if (!ds41_coll_gate_resolve_launch(h_coll_gate_, pre_coll_gen, launch_codes, 4, &fail_r)) {
                coll_launch_aborted_ = true;
                for (int r = 0; r < 4; ++r) {
                  if (launch_ce[r] != cudaSuccess) {
                    cudaSetDevice(stp[r]->dev);
                    (void)cudaGetLastError();
                  }
                }
                if (err) {
                  *err = std::string("CUDA backbone graph launch failed on L") + std::to_string(l) +
                         " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(launch_ce[fail_r]);
                }
                return false;
              }
            }
            int post_ev_codes[4] = {static_cast<int>(post_ev_ce[0]), static_cast<int>(post_ev_ce[1]),
                                    static_cast<int>(post_ev_ce[2]), static_cast<int>(post_ev_ce[3])};
            if (!ds41_all_ranks_ok(post_ev_codes, 4, &fail_r)) {
              for (int k = 0; k < 4; ++k) {
                cudaSetDevice(stp[k]->dev);
                if (stp[k]->stream) (void)cudaStreamSynchronize(stp[k]->stream);
                (void)cudaGetLastError();
              }
              if (err) {
                *err = std::string("CUDA backbone graph post-event record failed on L") + std::to_string(l) +
                       " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(post_ev_ce[fail_r]);
              }
              return false;
            }
            // P0-8: Phase C — commit logical swaps & KV metadata ONLY after all 4 ranks launched cleanly!
            for (int r = 0; r < 4; ++r) {
              auto& st = *stp[r];
              auto& ly = st.layers[static_cast<size_t>(layer_idx)];
              if (!all_vram_gpu) {
                std::swap(st.d_h4, st.d_h4_alt);
                std::swap(st.d_pre_mix, st.d_next_pre);
              }
              ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, old_cnt + advance_win);
              ly.win_kv_end_pos = start_pos + advance_win;
            }
            if (ratio > 0) {
              out_kv_slot = kv_slot_g;
              out_comp_len = comp_len_g;
              out_topk_k = topk_k_g;
            }
            pre_moe_ran_graph = true;
            full_layer_ran_graph = all_vram_gpu;
            if (do_mprof) {
              const auto mp_g1 = sync_all_ranks();
              ++mp_c->graph_hits;
              if (full_layer_ran_graph) {
                mp_c->vram_moe_us += mp_us(mp_g0, mp_g1);
                ++mp_c->layers;
                mp_c->total_lookups += static_cast<uint64_t>(seqlen) * Config::kNumExpertsPerTok;
                mp_c->vram_hits += static_cast<uint64_t>(seqlen) * Config::kNumExpertsPerTok;
              } else {
                mp_c->csa2_attn_us += mp_us(mp_g0, mp_g1);
              }
            }
          }
        }
      }
    }
  }

  if (full_layer_ran_graph) {
    *active_kv_slot = out_kv_slot;
    *active_comp_len = out_comp_len;
    *active_topk_k = out_topk_k;
    ar_attn[buf] = false;
    ar_ffn[buf] = false;
    return true;
  }

  if (!pre_moe_ran_graph) {
    if constexpr (TP_N == 4) {
      if (use_ll8 && h_coll_gate_ != nullptr) {
        const cudaError_t gce = next_coll_gen(&eager_attn_coll_gen);
        if (gce != cudaSuccess) {
          if (err) *err = std::string("CUDA eager Attn AR1 gate wrap reset failed on L") + std::to_string(l) + ": " + cudaGetErrorString(gce);
          return false;
        }
      }
    }
    auto resolve_eager_ar1_gate = [&]() -> bool {
      int ar1_codes[4] = {static_cast<int>(tp_ar1_ce[0]), static_cast<int>(tp_ar1_ce[1]),
                          static_cast<int>(tp_ar1_ce[2]), static_cast<int>(tp_ar1_ce[3])};
      int ar1_fail_r = -1;
      if constexpr (TP_N == 4) {
        if (use_ll8 && h_coll_gate_ != nullptr) {
          if (!ds41_coll_gate_resolve_launch(h_coll_gate_, eager_attn_coll_gen, ar1_codes, 4, &ar1_fail_r)) {
            coll_launch_aborted_ = true;
            if (err) {
              *err = std::string("CUDA eager Attn AR1 launch failed on L") + std::to_string(l) +
                     " rank " + std::to_string(ar1_fail_r) + ": " + cudaGetErrorString(tp_ar1_ce[ar1_fail_r]);
            }
            return false;
          }
          for (int r = 0; r < TP_N; ++r) {
            std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
            std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
          }
          return true;
        }
      }
      const int first_err = ds41_first_rank_cuda_error(ar1_codes, TP_N, &ar1_fail_r);
      if (first_err != 0) {
        (void)sync_tp_streams_for_retry();
        if (err) {
          *err = std::string("CUDA eager Attn AR1 launch failed on L") + std::to_string(l) +
                 " rank " + std::to_string(ar1_fail_r) + ": " +
                 cudaGetErrorString(static_cast<cudaError_t>(first_err));
        }
        return false;
      }
      for (int r = 0; r < TP_N; ++r) {
        std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
        std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
      }
      return true;
    };
    // Codex R11 P0-1 + R12 P1-1/P1-2/P1-3 + R13 P0-1/P1-1: Consensus-safe eager attention + FFN execution helpers.
    // Every split TP phase captures per-worker CUDA return/last-error codes AND every cuBLAS projection resolves
    // `FailStrict` vs `RetryAllNative` BEFORE any in-place `d_h4` add, KV cache commit, or AR1 collective!
    auto run_attn_consensus = [&]() -> bool {
      // Stage 1: Engram projection into scratch `st.d_eng_kv` BEFORE irreversible in-place `d_h4` add!
      if (eng_buf != nullptr) {
        for (int attempt = 0; attempt < 2; ++attempt) {
          clear_tp_phase_ce();
          for (int r = 0; r < 4; ++r) tp_dense_sm_cb_fail[r] = false;
          run_ranks([&](int r) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(layer_idx)];
            cudaStream_t sm = st.stream;
            if (attempt == 0) {
              rec_tp_ce(r, cudaMemcpyAsync(st.d_eng_in, eng_buf, eng_bytes, cudaMemcpyHostToDevice, sm));
            }
            if (tp_phase_ce[r] == cudaSuccess) {
              dispatch_linear_quant(ly.eng_wkv_q8p, st.d_eng_in, ly.eng_wkv_w, ly.eng_wkv_s, st.d_eng_kv,
                                    seqlen, 5 * Config::kDim, EngramHostRuntime::kOutDim, sm,
                                    allow_cublas_dense_sm,
                                    (TP_N == 4 && allow_cublas_dense_sm) ? &tp_dense_sm_cb_fail[r] : nullptr);
            }
            rec_tp_ce(r, cudaGetLastError());
          });
          if (!check_tp_phase_ce("Engram projection")) return false;
          if constexpr (TP_N != 4) break;
          const Ds41CublasRuntimeAction eng_act =
              ds41_resolve_tp4_cublas_runtime_failure(tp_dense_sm_cb_fail, 4, cfg_.strict_lossless);
          if (eng_act == Ds41CublasRuntimeAction::Proceed) break;
          if (eng_act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
            (void)sync_tp_streams_for_retry();
            if (err) {
              *err = std::string("CUDA TP4 strict_lossless cuBLAS Engram projection runtime failure on L") +
                     std::to_string(l);
            }
            return false;
          }
          const cudaError_t sce = sync_tp_streams_for_retry();
          if (sce != cudaSuccess) {
            if (err) {
              *err = std::string("CUDA TP4 Engram retry sync failed on L") + std::to_string(l) +
                     ": " + cudaGetErrorString(sce);
            }
            return false;
          }
          allow_cublas_dense_sm = false;
        }
        clear_tp_phase_ce();
        run_ranks([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(layer_idx)];
          kern::launch_engram_gate_add_sm70(st.d_h4, st.d_eng_kv, ly.eng_q_w, ly.eng_k_w,
                                            img_mask_host ? st.d_eng_mask : nullptr,
                                            seqlen, Config::kDim, Config::kRmsNormEps, Config::kEngramClampVal,
                                            st.stream);
          rec_tp_ce(r, cudaGetLastError());
        });
        if (!check_tp_phase_ce("Engram gate_add")) return false;
      }

      // Stage 2a: Capture L37..39 main hiddens + mHC mix + pre-RMSNorm into `st.d_x` (read-only for projections).
      clear_tp_phase_ce();
      run_ranks([&](int r) {
        auto& st = *stp[r];
        auto& ly = st.layers[static_cast<size_t>(layer_idx)];
        cudaStream_t sm = st.stream;
        if (l >= 37 && l <= 39 && st.d_main_hiddens != nullptr) {
          if (ced && ced->clamp_dspark_tail) {
            const int chunk_end_pos = start_pos + seqlen;
            const int l39_begin = (ced->prompt_end_pos > 0)
                                      ? std::max(start_pos, ced->prompt_end_pos - Config::kSlidingWindow)
                                      : std::max(start_pos, chunk_end_pos - Config::kSlidingWindow);
            const int take = std::min(seqlen, chunk_end_pos - l39_begin);
            if (take > 0) {
              const int src_row = seqlen - take;
              kern::launch_mhc_mean(st.d_h4 + static_cast<size_t>(src_row) * 4 * Config::kDim, st.d_sub, take, Config::kDim, sm);
              tp_mh_ce[r] = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(l - 37) * Config::kDim,
                                              3 * Config::kDim * sizeof(__half),
                                              st.d_sub, Config::kDim * sizeof(__half),
                                              Config::kDim * sizeof(__half), take, cudaMemcpyDeviceToDevice, sm);
              rec_tp_ce(r, tp_mh_ce[r]);
              if (r == 0) ced->dspark_seed_len = take;
            }
          } else {
            kern::launch_mhc_mean(st.d_h4, st.d_sub, seqlen, Config::kDim, sm);
            tp_mh_ce[r] = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(l - 37) * Config::kDim,
                                            3 * Config::kDim * sizeof(__half),
                                            st.d_sub, Config::kDim * sizeof(__half),
                                            Config::kDim * sizeof(__half), seqlen, cudaMemcpyDeviceToDevice, sm);
            rec_tp_ce(r, tp_mh_ce[r]);
          }
        }
        if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(st.h4_ready_ev, sm));
        if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaStreamWaitEvent(st.aux_stream, st.h4_ready_ev, 0));
        if (tp_phase_ce[r] == cudaSuccess) {
          kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                        st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, seqlen, Config::kDim, st.aux_stream);
          rec_tp_ce(r, cudaEventRecord(st.mhc_ready_ev, st.aux_stream));
        }
        if (tp_phase_ce[r] == cudaSuccess) {
          kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.attn_norm, st.d_x, seqlen, Config::kDim, Config::kRmsNormEps, sm);
        }
        rec_tp_ce(r, cudaGetLastError());
      });
      if (!check_tp_phase_ce("Attn prep / mHC mix")) return false;

      // Stage 2b (Codex R13 P1-1): Pure-scratch pre-KV projections (`wkv`, `comp_wkv`/`comp_wgate`, `wq_a`, `wq_b`, `idx_wqb`).
      // Uses shared `Ds41PreKvCublasRetryState` (4 attempts = 3 independent cuBLAS paths + 1 all-native pass) so all 6
      // sequential failure permutations converge cleanly BEFORE any KV cache or state is mutated!
      [[maybe_unused]] Ds41PreKvCublasRetryState prekv_retry{allow_cublas_dense_sm, allow_cublas_dense_aux, allow_cublas_f32, 0};
      for (int attempt = 0; attempt < kDs41PreKvMaxAttempts; ++attempt) {
        clear_tp_phase_ce();
        for (int r = 0; r < 4; ++r) {
          tp_f32_cb_fail[r] = false;
          tp_dense_sm_cb_fail[r] = false;
          tp_dense_aux_cb_fail[r] = false;
        }
        run_ranks([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(layer_idx)];
          cudaStream_t sm = st.stream;
          cudaStream_t kv_sm = use_dual_qkv ? st.aux_stream : sm;
          bool* const sm_cb_fail = (TP_N == 4 && allow_cublas_dense_sm) ? &tp_dense_sm_cb_fail[r] : nullptr;
          bool* const aux_cb_fail = (TP_N == 4 && (use_dual_qkv ? allow_cublas_dense_aux : allow_cublas_dense_sm))
                                        ? (use_dual_qkv ? &tp_dense_aux_cb_fail[r] : &tp_dense_sm_cb_fail[r])
                                        : nullptr;
          bool* const f32_cb_fail = (TP_N == 4 && allow_cublas_f32) ? &tp_f32_cb_fail[r] : nullptr;
          const bool kv_allow_cb = use_dual_qkv ? allow_cublas_dense_aux : allow_cublas_dense_sm;

          if (use_dual_qkv && attempt == 0) {
            rec_tp_ce(r, cudaEventRecord(st.x_ready_ev, sm));
            if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaStreamWaitEvent(st.aux_stream, st.x_ready_ev, 0));
          }
          if (tp_phase_ce[r] == cudaSuccess) {
            dispatch_linear_quant(ly.wkv_q8p, st.d_x, ly.wkv_w, ly.wkv_s, st.d_kv, seqlen, Config::kHeadDim, Config::kDim,
                                  kv_sm, kv_allow_cb, aux_cb_fail);
            if (ratio > 0 && Config::is_kv_source(l) && !skip_kv_src) {
              if (ratio == 1) {
                if (new_comp_tp > 0) {
                  kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, seqlen, Config::kHeadDim, Config::kDim,
                                               kv_sm, allow_cublas_f32, f32_cb_fail);
                }
              } else {
                kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, seqlen, Config::kHeadDim, Config::kDim,
                                             kv_sm, allow_cublas_f32, f32_cb_fail);
                if (!tp_f32_cb_fail[r]) {
                  kern::launch_linear_f32_sm70(st.d_x, ly.comp_wgate, st.d_comp_sc_f32, seqlen, Config::kHeadDim, Config::kDim,
                                               kv_sm, allow_cublas_f32, f32_cb_fail);
                }
              }
            }
            dispatch_linear_quant(ly.wq_a_q8p, st.d_x, ly.wq_a_w, ly.wq_a_s, st.d_qr, seqlen, Config::kQLoraRank, Config::kDim,
                                  sm, allow_cublas_dense_sm, sm_cb_fail);
            if (!tp_dense_sm_cb_fail[r]) {
              kern::launch_rmsnorm_f16(st.d_qr, ly.q_norm, st.d_qr, seqlen, Config::kQLoraRank, Config::kRmsNormEps, sm);
              dispatch_linear_quant(ly.wq_b_q8p, st.d_qr, ly.wq_b_w, ly.wq_b_s, st.d_q, seqlen,
                                    kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm, allow_cublas_dense_sm, sm_cb_fail);
            }
            if (!tp_dense_sm_cb_fail[r] && ratio > 0 && Config::is_index_source(l) && comp_len_tp > 0) {
              dispatch_linear_quant(ly.idx_wqb_q8p, st.d_qr, ly.idx_wqb_w, ly.idx_wqb_s, st.d_idx_q,
                                    seqlen, Config::kIndexNumHeads * Config::kIndexHeadDim, Config::kQLoraRank, sm,
                                    allow_cublas_dense_sm, sm_cb_fail);
            }
          }
          rec_tp_ce(r, cudaGetLastError());
        });
        if (!check_tp_phase_ce("Pre-KV attention projections")) return false;
        if constexpr (TP_N != 4) break;
        const Ds41PreKvRetryDecision dec = ds41_step_prekv_cublas_retry(
            &prekv_retry, tp_dense_sm_cb_fail, tp_dense_aux_cb_fail, tp_f32_cb_fail, cfg_.strict_lossless);
        if (dec == Ds41PreKvRetryDecision::Proceed) break;
        if (dec == Ds41PreKvRetryDecision::Fail) {
          (void)sync_tp_streams_for_retry();
          if (err) {
            *err = std::string("CUDA TP4 cuBLAS pre-KV attention projection runtime failure on L") +
                   std::to_string(l);
          }
          return false;
        }
        const cudaError_t sce = sync_tp_streams_for_retry();
        if (sce != cudaSuccess) {
          if (err) {
            *err = std::string("CUDA TP4 pre-KV attention retry sync failed on L") + std::to_string(l) +
                   ": " + cudaGetErrorString(sce);
          }
          return false;
        }
        allow_cublas_dense_sm = prekv_retry.allow_dense_sm;
        allow_cublas_dense_aux = prekv_retry.allow_dense_aux;
        allow_cublas_f32 = prekv_retry.allow_f32;
      }

      // Stage 3: KV cache commit + Indexer + CSA2 Sparse Attention + RoPE/FP8 quant (ZERO cuBLAS calls!).
      clear_tp_phase_ce();
      run_ranks([&](int r) {
        auto& st = *stp[r];
        auto& ly = st.layers[static_cast<size_t>(layer_idx)];
        cudaStream_t sm = st.stream;
        cudaStream_t kv_sm = use_dual_qkv ? st.aux_stream : sm;
        const float* rcos = (ratio > 0) ? st.rope_comp_cos : st.rope_base_cos;
        const float* rsin = (ratio > 0) ? st.rope_comp_sin : st.rope_base_sin;

        dispatch_kv_rmsnorm_rope_fp8(st.d_kv, ly.kv_norm, rcos, rsin, seqlen,
                                     Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                     start_pos, 1, false, kv_sm, pos_offs, is_tree);
        if (is_tree) {
          kern::launch_window_kv_gather_and_idxs_tree(st.d_kv, ly.win_kv_cache, ly.win_backup_kv, st.d_win_cat, st.d_win_idxs,
                                                      twm, seqlen, tree->max_depth(), start_pos,
                                                      Config::kSlidingWindow, Config::kHeadDim, kv_sm);
        } else {
          kern::launch_window_kv_gather_commit_sm70(st.d_kv, ly.win_kv_cache,
                                                    (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.win_backup_kv : nullptr,
                                                    st.d_win_cat, st.d_win_idxs, seqlen, start_pos,
                                                    Config::kSlidingWindow, Config::kHeadDim, kv_sm, old_cnt_ov);
        }
        ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, old_cnt + advance_win);
        ly.win_kv_end_pos = start_pos + advance_win;
        if (ratio > 0 && Config::is_kv_source(l) && !skip_kv_src) {
          if (ratio == 1) {
            if (new_comp_tp > 0) {
              kern::launch_rmsnorm_f32_to_f16(st.d_comp_kv_f32, ly.comp_norm, st.d_comp_lat, seqlen, Config::kHeadDim, Config::kRmsNormEps, kv_sm);
            }
          } else {
            if (is_tree) {
              kern::launch_csa2_compress_r2_tree(st.d_comp_kv_f32, st.d_comp_sc_f32, ly.comp_norm,
                                                 ly.comp_kv_state, ly.comp_sc_state,
                                                 ly.comp_kv_hist, ly.comp_sc_hist,
                                                 st.d_comp_lat, r2m, seqlen, Config::kHeadDim, Config::kRmsNormEps, kv_sm);
            } else {
              kern::launch_csa2_compress_r2_pool(st.d_comp_kv_f32, st.d_comp_sc_f32, ly.comp_norm,
                                                 ly.comp_kv_state, ly.comp_sc_state,
                                                 (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.comp_kv_hist : nullptr,
                                                 (seqlen <= Config::kMaxSpecWindow && start_pos > 0) ? ly.comp_sc_hist : nullptr,
                                                 st.d_comp_lat, seqlen, start_pos, Config::kHeadDim, Config::kRmsNormEps, kv_sm);
            }
          }
          if (new_comp_tp > 0) {
            __half* ik_dst = st.index_k[kv_slot_tp] + static_cast<size_t>(prev_comp_tp) * Config::kIndexHeadDim;
            kern::launch_linear_f16_sm70(st.d_comp_lat, ly.idx_wk, nullptr, ik_dst, new_comp_tp, Config::kIndexHeadDim, Config::kHeadDim, kv_sm);
            kern::launch_rmsnorm_f16(ik_dst, ly.idx_k_norm, ik_dst, new_comp_tp, Config::kIndexHeadDim, Config::kRmsNormEps, kv_sm);
            kern::launch_apply_rope_f16(ik_dst, rcos, rsin, new_comp_tp, 1, Config::kIndexHeadDim, Config::kRopeHeadDim,
                                        prev_comp_tp * ratio, ratio, false, kv_sm, comp_rope_offs, is_tree);
            kern::launch_act_quant_fp4_inplace(ik_dst, new_comp_tp, Config::kIndexHeadDim, 32, false, kv_sm);

            __half* ckv_dst = st.compress_kv[kv_slot_tp] + static_cast<size_t>(prev_comp_tp) * Config::kHeadDim;
            rec_tp_ce(r, cudaMemcpyAsync(ckv_dst, st.d_comp_lat, static_cast<size_t>(new_comp_tp) * Config::kHeadDim * sizeof(__half),
                                         cudaMemcpyDeviceToDevice, kv_sm));
            if (tp_phase_ce[r] == cudaSuccess) {
              kern::launch_apply_rope_f16(ckv_dst, rcos, rsin, new_comp_tp, 1, Config::kHeadDim, Config::kRopeHeadDim,
                                          prev_comp_tp * ratio, ratio, false, kv_sm, comp_rope_offs, is_tree);
              kern::launch_act_quant_fp4_inplace(ckv_dst, new_comp_tp, Config::kHeadDim, Config::kCompressKvGroupSize, true, kv_sm);
            }
          }
        }
        if (tp_phase_ce[r] == cudaSuccess && use_dual_qkv) rec_tp_ce(r, cudaEventRecord(st.kv_ready_ev, st.aux_stream));

        if (tp_phase_ce[r] == cudaSuccess) {
          kern::launch_apply_rope_f16(st.d_q, rcos, rsin, seqlen, kLocalHeads, Config::kHeadDim,
                                      Config::kRopeHeadDim, start_pos, 1, false, sm, pos_offs, is_tree);
        }
        const __half* comp_kv_ptr = nullptr;
        int total_topk = win_cols;
        int32_t* attn_idxs = st.d_win_idxs;
        bool kv_waited = false;
        if (tp_phase_ce[r] == cudaSuccess && ratio > 0) {
          const int slot = kv_slot_tp;
          int local_topk_k = *active_topk_k;
          if (Config::is_index_source(l) && comp_len_tp > 0) {
            kern::launch_apply_rope_f16(st.d_idx_q, rcos, rsin, seqlen, Config::kIndexNumHeads, Config::kIndexHeadDim,
                                        Config::kRopeHeadDim, start_pos, 1, false, sm, pos_offs, is_tree);
            kern::launch_act_quant_fp4_inplace(st.d_idx_q, seqlen, Config::kIndexNumHeads * Config::kIndexHeadDim, 32, false, sm);
            kern::launch_linear_f16_to_f32_sm70(st.d_x, ly.idx_weights_proj, st.d_idx_w, seqlen, Config::kIndexNumHeads, Config::kDim, sm);
            if (use_dual_qkv && !kv_waited) {
              rec_tp_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
              kv_waited = true;
            }
            if (tp_phase_ce[r] == cudaSuccess) {
              const uint8_t* cmask = (l > Config::kCandidateSourceLayer &&
                                      comp_len_tp > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize)
                                         ? (st.candidate_mask + static_cast<size_t>(cand_row_off) * comp_len_tp)
                                         : nullptr;
              local_topk_k = std::min(Config::kIndexTopK, comp_len_tp);
              if (r == 0 && ced) ced->topk_win_len = win_len;
              if (is_tree) {
                kern::launch_csa2_indexer_score_tree(st.d_idx_q, st.index_k[slot], st.d_idx_w, cmask, st.d_idx_scores,
                                                     idxm, seqlen, comp_len_tp, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
                if (l == Config::kCandidateSourceLayer) {
                  kern::launch_csa2_select_candidates(st.d_idx_scores, st.candidate_mask, seqlen, start_pos, comp_len_tp, ratio,
                                                      Config::kCandidateTopKBlocks, Config::kCandidateBlockSize, sm,
                                                      /*use_tree=*/true, idxm);
                }
                kern::launch_csa2_indexer_topk_tree(st.d_idx_scores, st.shared_topk_idxs, seqlen, comp_len_tp, local_topk_k, win_len, sm);
              } else {
                kern::launch_csa2_indexer_score(st.d_idx_q, st.index_k[slot], st.d_idx_w, cmask, st.d_idx_scores,
                                                seqlen, start_pos, comp_len_tp, ratio, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
                if (l == Config::kCandidateSourceLayer) {
                  kern::launch_csa2_select_candidates(st.d_idx_scores, st.candidate_mask, seqlen, start_pos, comp_len_tp, ratio,
                                                      Config::kCandidateTopKBlocks, Config::kCandidateBlockSize, sm);
                }
                kern::launch_csa2_indexer_topk(st.d_idx_scores, st.shared_topk_idxs, seqlen, start_pos, comp_len_tp, ratio,
                                               local_topk_k, win_len, sm);
              }
            }
          }
          if (tp_phase_ce[r] == cudaSuccess && comp_len_tp > 0 && local_topk_k > 0) {
            if (use_dual_qkv && !kv_waited) {
              rec_tp_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
              kv_waited = true;
            }
            if (tp_phase_ce[r] == cudaSuccess) {
              comp_kv_ptr = st.compress_kv[slot];
              total_topk = win_cols + local_topk_k;
              kern::launch_concat_attn_idxs(st.d_win_idxs, win_cols,
                                            st.shared_topk_idxs + static_cast<size_t>(topk_row_off) * local_topk_k,
                                            local_topk_k, st.d_full_idxs, seqlen, sm, topk_delta);
              attn_idxs = st.d_full_idxs;
            }
          }
          if (tp_phase_ce[r] == cudaSuccess && r == 0) {
            out_kv_slot = slot;
            out_comp_len = comp_len_tp;
            out_topk_k = local_topk_k;
          }
        }
        if (tp_phase_ce[r] == cudaSuccess && use_dual_qkv && !kv_waited) rec_tp_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
        if (tp_phase_ce[r] == cudaSuccess) {
          kern::launch_csa2_sparse_attn_sm70(st.d_q, st.d_win_cat, win_len, comp_kv_ptr, comp_len_tp,
                                             ly.attn_sink, attn_idxs, st.d_attn_o,
                                             seqlen, kLocalHeads, Config::kHeadDim, total_topk,
                                             1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
          kern::launch_rope_act_quant_fp8_f16(st.d_attn_o, rcos, rsin, seqlen, kLocalHeads, Config::kHeadDim,
                                              Config::kRopeHeadDim, start_pos, 1, true, sm, pos_offs, is_tree);
        }
        rec_tp_ce(r, cudaGetLastError());
      });
      if (!check_tp_phase_ce("KV commit / Sparse Attn")) return false;

      // Stage 4: Output projection (`wo_a` + `wo_b` into scratch `d_woa_o` / `d_sub_local[buf]`) BEFORE AR1!
      for (int attempt = 0; attempt < 2; ++attempt) {
        clear_tp_phase_ce();
        for (int r = 0; r < 4; ++r) tp_dense_sm_cb_fail[r] = false;
        run_ranks([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(layer_idx)];
          cudaStream_t sm = st.stream;
          bool* const sm_cb_fail = (TP_N == 4 && allow_cublas_dense_sm) ? &tp_dense_sm_cb_fail[r] : nullptr;
          kern::launch_blockdiag_woa_f16_sm70(st.d_attn_o, ly.wo_a_w, st.d_woa_o, seqlen,
                                              kLocalGroups, Config::kOLoraRank,
                                              (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm,
                                              allow_cublas_dense_sm, sm_cb_fail);
          if (!tp_dense_sm_cb_fail[r]) {
            if (attempt == 0 && ar_attn[buf]) {
              for (int k = 0; k < TP_N; ++k) {
                if (k != r && tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ar_done_ev[buf], 0));
              }
            }
            if (tp_phase_ce[r] == cudaSuccess) {
              dispatch_linear_quant(ly.wo_b_q8p, st.d_woa_o, ly.wo_b_w, ly.wo_b_s, st.d_sub_local[buf], seqlen,
                                    Config::kDim, kLocalWoK, sm, allow_cublas_dense_sm, sm_cb_fail);
              if (!use_ll8 && !tp_dense_sm_cb_fail[r]) rec_tp_ce(r, cudaEventRecord(st.attn_ready_ev[buf], sm));
            }
          }
          rec_tp_ce(r, cudaGetLastError());
        });
        if (!check_tp_phase_ce("Output projection")) return false;
        if constexpr (TP_N != 4) break;
        const Ds41CublasRuntimeAction wo_act =
            ds41_resolve_tp4_cublas_runtime_failure(tp_dense_sm_cb_fail, 4, cfg_.strict_lossless);
        if (wo_act == Ds41CublasRuntimeAction::Proceed) break;
        if (wo_act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
          (void)sync_tp_streams_for_retry();
          if (err) {
            *err = std::string("CUDA TP4 strict_lossless cuBLAS output projection runtime failure on L") +
                   std::to_string(l);
          }
          return false;
        }
        const cudaError_t sce = sync_tp_streams_for_retry();
        if (sce != cudaSuccess) {
          if (err) {
            *err = std::string("CUDA TP4 output projection retry sync failed on L") + std::to_string(l) +
                   ": " + cudaGetErrorString(sce);
          }
          return false;
        }
        allow_cublas_dense_sm = false;
      }
      return true;
    };
    auto run_ffn_prep_consensus = [&]() -> bool {
      for (int attempt = 0; attempt < 3; ++attempt) {
        clear_tp_phase_ce();
        for (int r = 0; r < 4; ++r) {
          tp_router_cb_fail[r] = false;
          tp_dense_sm_cb_fail[r] = false;
        }
        ffn_retry_pass = (attempt > 0);
        run_ranks(do_ffn_prep_sh);
        ffn_retry_pass = false;
        // Codex R12 P1-3 + R13 P0-1: Preserve any existing MoE or worker CUDA submission error BEFORE cuBLAS retry!
        for (int r = 0; r < TP_N; ++r) {
          if (tp_moe_ce[r] != cudaSuccess) {
            (void)sync_tp_streams_for_retry();
            if (err) {
              *err = std::string("CUDA TP all-VRAM MoE scratch alloc failed on L") + std::to_string(l) +
                     ": " + cudaGetErrorString(tp_moe_ce[r]);
            }
            return false;
          }
        }
        if (!check_tp_phase_ce("FFN prep / Shared FFN")) return false;
        if constexpr (TP_N != 4) return true;
        const Ds41CublasRuntimeAction r_act =
            ds41_resolve_tp4_cublas_runtime_failure(tp_router_cb_fail, all_vram_gpu ? 4 : 1, cfg_.strict_lossless);
        const Ds41CublasRuntimeAction d_act =
            ds41_resolve_tp4_cublas_runtime_failure(tp_dense_sm_cb_fail, 4, cfg_.strict_lossless);
        if (r_act == Ds41CublasRuntimeAction::Proceed && d_act == Ds41CublasRuntimeAction::Proceed) {
          return true;
        }
        if (r_act == Ds41CublasRuntimeAction::FailStrict || d_act == Ds41CublasRuntimeAction::FailStrict || attempt == 2) {
          (void)sync_tp_streams_for_retry();
          if (err) {
            *err = std::string("CUDA TP4 cuBLAS router/FFN runtime failure on L") + std::to_string(l);
          }
          return false;
        }
        const cudaError_t sce = sync_tp_streams_for_retry();
        if (sce != cudaSuccess) {
          if (err) {
            *err = std::string("CUDA TP4 router/FFN retry sync failed on L") + std::to_string(l) +
                   ": " + cudaGetErrorString(sce);
          }
          return false;
        }
        if (r_act == Ds41CublasRuntimeAction::RetryAllNative) allow_cublas_router = false;
        if (d_act == Ds41CublasRuntimeAction::RetryAllNative) allow_cublas_dense_sm = false;
      }
      return false;
    };
    if (do_mprof) ++mp_c->graph_misses;
    if (do_decp || do_mprof) {
      const auto mp_a0 = do_mprof ? sync_all_ranks() : dt0;
      if (!run_attn_consensus()) return false;
      const auto dt_attn = sync_all_ranks();
      if (do_decp) dec_prof_.attn_ms += prof_ms(dt0, dt_attn);
      if (do_mprof) mp_c->csa2_attn_us += mp_us(mp_a0, dt_attn);
      for (int r = 0; r < 4; ++r) tp_ar1_ce[r] = cudaSuccess;
      {
        Tp4CollGateScope gate_guard(stp, (TP_N == 4) && use_ll8 && h_coll_gate_ != nullptr);
        run_ranks(do_attn_ar);
        if (!resolve_eager_ar1_gate()) return false;
      }
      const auto dt_ar1 = sync_all_ranks();
      if (do_decp) dec_prof_.ar_ms += prof_ms(dt_attn, dt_ar1);
      if (do_mprof) mp_c->nvlink_ar_us += mp_us(dt_attn, dt_ar1);
      if (!run_ffn_prep_consensus()) return false;
      const auto dt_sh = sync_all_ranks();
      if (do_decp) dec_prof_.sh_ms += prof_ms(dt_ar1, dt_sh);
      if (do_mprof) mp_c->dense_mhc_us += mp_us(dt_ar1, dt_sh);
      if (all_vram_gpu && do_decp) {
        clear_tp_phase_ce();
        run_ranks([&](int r) {
          auto& st = *stp[r];
          cudaStream_t sm = st.stream;
          rec_tp_ce(r, cudaStreamWaitEvent(sm, st.router_done_ev, 0));
          if (tp_phase_ce[r] == cudaSuccess) {
            const size_t li_u = static_cast<size_t>(layer_idx);
            const uint8_t l_nt = (li_u < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_u] : 0u;
            bool moe_ok = false;
            if (l_nt == 2u && li_u < st.d_expert_tiers.size() && st.d_expert_tiers[li_u] != nullptr) {
              moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
                  st.d_x, st.d_router_idx, st.d_router_w,
                  st.d_expert_ptrs[li_u], st.d_expert_tiers[li_u],
                  Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
                  st.layer_tier_dtypes[li_u][0], st.layer_tier_dtypes[li_u][1],
                  st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                  static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                  Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
            } else {
              const DType l_dt = (li_u < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_u][0] : st.uniform_vram_dtype;
              moe_ok = kern::launch_dspark_moe_gpu_sm70(
                  st.d_x, st.d_router_idx, st.d_router_w, st.d_expert_ptrs[li_u],
                  Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
                  st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                  static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                  Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
            }
            if (!moe_ok) {
              const cudaError_t lce = cudaGetLastError();
              tp_moe_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
            } else if (!use_ll8) {
              rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], sm));
            }
          }
          rec_tp_ce(r, cudaGetLastError());
        });
        if (!check_tp_phase_ce("all-VRAM MoE")) return false;
        const auto dt_nv_all = sync_all_ranks();
        dec_prof_.moe_nv_ms += prof_ms(dt_sh, dt_nv_all);
        if (do_mprof) mp_c->vram_moe_us += mp_us(dt_sh, dt_nv_all);
      } else if (all_vram_gpu && do_mprof) {
        // do_ffn_prep_sh already launched all_vram_gpu MoE when !do_decp; account lookups/hits.
        mp_c->total_lookups += static_cast<uint64_t>(seqlen) * Config::kNumExpertsPerTok;
        mp_c->vram_hits += static_cast<uint64_t>(seqlen) * Config::kNumExpertsPerTok;
      }
    } else if (use_ll8 && !do_pfp) {
      // Codex R10 P0-2 + R11 P0-1: Consensus-checked attn outside gate, gate ONLY preloaded AR1 collective,
      // commit AR1 gate immediately, then consensus-checked do_ffn_prep_sh AFTER gate commit!
      if (!run_attn_consensus()) return false;
      for (int r = 0; r < 4; ++r) tp_ar1_ce[r] = cudaSuccess;
      {
        Tp4CollGateScope gate_guard(stp, (TP_N == 4) && use_ll8 && h_coll_gate_ != nullptr);
        run_ranks(do_attn_ar);
        if (!resolve_eager_ar1_gate()) return false;
      }
      if (!run_ffn_prep_consensus()) return false;
    } else {
      if (!run_attn_consensus()) return false;
      pt_attn = pfp_sync();
      for (int r = 0; r < 4; ++r) tp_ar1_ce[r] = cudaSuccess;
      {
        Tp4CollGateScope gate_guard(stp, (TP_N == 4) && use_ll8 && h_coll_gate_ != nullptr);
        run_ranks(do_attn_ar);
        if (!resolve_eager_ar1_gate()) return false;
      }
      if (!run_ffn_prep_consensus()) return false;
    }
  }
  *active_kv_slot = out_kv_slot;
  *active_comp_len = out_comp_len;
  *active_topk_k = out_topk_k;
  ar_attn[buf] = !use_ll8;
  for (int r = 0; r < TP_N; ++r) {
    if (tp_mh_ce[r] != cudaSuccess) {
      if (err) *err = std::string("CUDA TP d_main_hiddens copy failed on L") + std::to_string(l) + ": " + cudaGetErrorString(tp_mh_ce[r]);
      return false;
    }
    if (tp_moe_ce[r] != cudaSuccess) {
      if (err) *err = std::string("CUDA TP all-VRAM MoE scratch alloc failed on L") + std::to_string(l) + ": " + cudaGetErrorString(tp_moe_ce[r]);
      return false;
    }
  }
  const auto pt_sh = pfp_sync();

  const float* extra_cold = nullptr;
  [[maybe_unused]] kern::ExtraF32Ptrs extra_aux_ptrs {};
  [[maybe_unused]] int active_ring_aux_cnt = 0;
  [[maybe_unused]] int active_ring_aux_idx[kMaxLocalAuxFold] = {};
  [[maybe_unused]] int active_ring_aux_slot[kMaxLocalAuxFold] = {};
  int pfp_n_cpu_cold = 0;
  int dyn_cpu_nt = -1;
  auto pt_moe_gpu = pt_sh;
  auto pt_moe_cpu = pt_sh;
  const size_t y_elems = static_cast<size_t>(seqlen) * Config::kDim;
  [[maybe_unused]] bool remote_dispatched = false;
  [[maybe_unused]] bool remote_waited = false;
  bool early_cpu_in_flight = false;
  auto abort_layer = [&](const std::string& msg, bool skip_rank_sync = false) -> bool {
    if (err) *err = msg;
    if (early_cpu_in_flight && cpu_dispatch_) {
      (void)cpu_dispatch_->wait(nullptr);
      early_cpu_in_flight = false;
    }
    if constexpr (TP_N == 4) {
      if (remote_dispatched && !remote_waited && remote_aux_) {
        std::vector<float> sink(y_elems);
        (void)remote_aux_->wait_and_accumulate(sink.data(), y_elems, false, nullptr);
        remote_waited = true;
      }
      for (auto& aux : local_aux_gpus_) {
        if (aux && (aux->active_this_layer || aux->preload_dma_pending)) {
          cudaSetDevice(aux->dev);
          const cudaError_t sce = aux->stream ? cudaStreamSynchronize(aux->stream) : cudaSuccess;
          if (sce == cudaSuccess) {
            aux->active_this_layer = false;
            aux->preload_dma_pending = false;
            aux->preload_ev_recorded = false;
            aux->preload_src_rank = -1;
          } else {
            pipeline_poisoned_ = true;
            (void)cudaGetLastError();
          }
        }
      }
    }
    if (!skip_rank_sync) {
      for (int r = 0; r < TP_N; ++r) {
        cudaSetDevice(stp[r]->dev);
        if (stp[r]->stream) (void)cudaStreamSynchronize(stp[r]->stream);
        if (stp[r]->aux_stream) (void)cudaStreamSynchronize(stp[r]->aux_stream);
        if (stp[r]->d2h_stream) (void)cudaStreamSynchronize(stp[r]->d2h_stream);
      }
    }
    return false;
  };
  if (!all_vram_gpu) {
    const size_t y_bytes = y_elems * sizeof(float);

    const auto mp_hs0 = do_mprof ? mp_now() : std::chrono::steady_clock::time_point{};
    cudaSetDevice(stp[0]->dev);
    const cudaError_t r_ce = cudaEventSynchronize(stp[0]->router_done_ev);
    if (r_ce != cudaSuccess) {
      return abort_layer(std::string("CUDA router sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(r_ce));
    }
    apply_ds41_routing_policies(stp[0]->h_router_idx_pin, stp[0]->h_router_w_pin, seqlen, Config::kNumExpertsPerTok,
                                start_pos, ced ? ced->prompt_end_pos : -1,
                                cfg_.pf_far_topk, cfg_.pf_far_near, cfg_.route_tau);
    // Wave E.3.4: Reap any completed background S3-FIFO promotion ONCE before scanning `vram_ptr` so
    // `maybe_renorm_tail_skip_weights`, early CPU cold dispatch, and `dispatch_layer_moe` see frozen residency!
    for (int r = 0; r < TP_N; ++r) {
      stp[r]->expert_pool.poll_s3_promo();
    }
    [[maybe_unused]] const size_t layer_owner_off =
        ep_aux_mode_ ? (static_cast<size_t>(l - cfg_.l_begin) * static_cast<size_t>(Config::kNumRoutedExperts)) : 0ULL;
    float renorm_w_buf[Config::kMaxSpecWindow * Config::kNumExpertsPerTok];
    const float* eff_router_w = maybe_renorm_tail_skip_weights(
        stp[0]->h_router_idx_pin, stp[0]->h_router_w_pin, seqlen, Config::kNumExpertsPerTok,
        [&](int e) -> bool {
          if constexpr (TP_N == 4) {
            if (ep_aux_mode_) {
              const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
              if (own >= 4) return true;  // Local PCIe Aux or Remote 40GbE Aux (100% VRAM resident)
              if (own >= 0) return stp[own]->expert_pool.vram_ptr(l, e) != nullptr;
              const int8_t cr = cold_owner_rank_[layer_owner_off + static_cast<size_t>(e)];
              return (cr >= 0 && cr < 4) ? (stp[cr]->expert_pool.vram_ptr(l, e) != nullptr) : false;
            }
          }
          return stp[e & (TP_N - 1)]->expert_pool.vram_ptr(l, e) != nullptr;
        },
        renorm_w_buf);

    bool x_d2h_synced = false;
    auto ensure_x_d2h = [&](std::string* x_err) -> bool {
      if (x_d2h_synced) return true;
      auto& st0 = *stp[0];
      if (!st0.h_x_pin || seqlen > st0.h_x_pin_cap) {
        if (x_err) *x_err = "Pinned host activation buffer unavailable on L" + std::to_string(l);
        return false;
      }
      cudaSetDevice(st0.dev);
      cudaError_t xce = cudaSuccess;
      if (!x_d2h_launched) {
        cudaStream_t xsm = (st0.d2h_stream != nullptr) ? st0.d2h_stream : st0.aux_stream;
        if (!pre_moe_ran_graph) xce = cudaStreamWaitEvent(xsm, st0.x_ready_ev, 0);
        if (xce == cudaSuccess) {
          xce = cudaMemcpyAsync(st0.h_x_pin, st0.d_x, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, xsm);
        }
        if (xce == cudaSuccess) xce = cudaEventRecord(st0.x_d2h_ev, xsm);
        if (xce != cudaSuccess) {
          if (x_err) *x_err = std::string("Activation D2H launch failed on L") + std::to_string(l) + ": " + cudaGetErrorString(xce);
          return false;
        }
        x_d2h_launched = true;
      }
      xce = cudaEventSynchronize(st0.x_d2h_ev);
      if (xce != cudaSuccess) {
        if (x_err) *x_err = std::string("Activation D2H sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(xce);
        return false;
      }
      x_d2h_synced = true;
      return true;
    };
    auto ensure_y_cold_pin_free = [&](std::string* y_err) -> bool {
      auto& st0 = *stp[0];
      if (st0.y_cold_h2d_pending) {
        cudaSetDevice(st0.dev);
        const cudaError_t yce = cudaEventSynchronize(st0.y_cold_h2d_ev);
        st0.y_cold_h2d_pending = false;
        if (yce != cudaSuccess) {
          if (y_err) *y_err = std::string("Cold H2D event sync failed on L") + std::to_string(l) + ": " + cudaGetErrorString(yce);
          return false;
        }
      }
      return true;
    };

    // Wave D.3 + E.3.4: Zero-Bubble Local/NVLink/Remote + Early CPU Cold Launch Overlap!
    [[maybe_unused]] bool any_local_aux = false;
    [[maybe_unused]] bool any_local_aux_host = false;
    [[maybe_unused]] bool any_local_aux_p2p = false;
    [[maybe_unused]] bool any_remote = false;
    [[maybe_unused]] int ep_layer_ring_slot = 0;
    [[maybe_unused]] bool ep_any_used_ring = false;
    [[maybe_unused]] thread_local std::vector<RemoteExpertAssign> remote_assigns;
    [[maybe_unused]] const size_t x_bytes_ep = static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t);
    [[maybe_unused]] auto dispatch_local_aux_one = [&](int a) -> bool {
      if constexpr (TP_N == 4) {
        auto& aux = *local_aux_gpus_[static_cast<size_t>(a)];
        const int32_t* r_idx = stp[0]->h_router_idx_pin;
        const bool use_p2p_x = use_aux_p2p_m && aux.p2p_from_st0;
        const bool use_p2p_y = use_aux_p2p_m && aux.p2p_to_st0;
        const bool can_ring = (seqlen <= Config::kMaxSpecWindow) && (a < kMaxLocalAuxFold) &&
                              (aux.d_x_ring[ep_layer_ring_slot] != nullptr) &&
                              (aux.d_y_ring[ep_layer_ring_slot] != nullptr) &&
                              (aux.ring_done_ev[ep_layer_ring_slot] != nullptr) &&
                              (stp[0]->aux_recv_free_ev[a][ep_layer_ring_slot] != nullptr) &&
                              ((use_p2p_y && stp[0]->d_aux_recv_ring[a][ep_layer_ring_slot] != nullptr) ||
                               (aux.ring_mapped_ok && aux.h_y_map_ring[ep_layer_ring_slot] != nullptr &&
                                aux.d_y_map_st0[ep_layer_ring_slot] != nullptr));
        if (can_ring) {
          ep_any_used_ring = true;
          aux.ring_used_this_layer = true;
          aux.ring_active_slot = ep_layer_ring_slot;
          aux.ring_p2p_y_this_layer = true;
          any_local_aux_p2p = true;
          const char* ring_step = "setDevice";
          cudaError_t ace = cudaSetDevice(aux.dev);
          if (ace == cudaSuccess && stp[0]->aux_recv_in_use[a][ep_layer_ring_slot]) {
            ring_step = "wait_free";
            ace = cudaStreamWaitEvent(aux.stream, stp[0]->aux_recv_free_ev[a][ep_layer_ring_slot], 0);
            if (ace == cudaSuccess) stp[0]->aux_recv_in_use[a][ep_layer_ring_slot] = false;
          }
          if (ace == cudaSuccess) {
            if (use_p2p_x) {
              if (!pre_moe_ran_graph) {
                ring_step = "wait_x";
                ace = cudaStreamWaitEvent(aux.stream, stp[0]->x_ready_ev, 0);
              }
              if (ace == cudaSuccess) {
                ring_step = "p2p_x";
                ace = cudaMemcpyPeerAsync(aux.d_x_ring[ep_layer_ring_slot], aux.dev,
                                          stp[0]->d_x, stp[0]->dev, x_bytes_ep, aux.stream);
              }
            } else {
              ring_step = "h2d_x";
              ace = cudaMemcpyAsync(aux.d_x_ring[ep_layer_ring_slot], stp[0]->h_x_pin, x_bytes_ep,
                                    cudaMemcpyHostToDevice, aux.stream);
            }
          }
          if (ace == cudaSuccess) {
            ring_step = "memset_y";
            ace = cudaMemsetAsync(aux.d_y_ring[ep_layer_ring_slot], 0, y_bytes, aux.stream);
          }
          const cudaError_t prep_lce = cudaGetLastError();
          if (ace == cudaSuccess && prep_lce != cudaSuccess) {
            ring_step = "last_err";
            ace = prep_lce;
          }
          if (ace != cudaSuccess) {
            return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " ring prep/H2D/memset failed (" +
                               std::string(ring_step) + ") on L" +
                               std::to_string(l) + ": " + cudaGetErrorString(ace));
          }
          aux.expert_pool.dispatch_layer_moe(l, aux.d_x_ring[ep_layer_ring_slot], r_idx, eff_router_w,
                                             seqlen, Config::kNumExpertsPerTok, aux.d_y_ring[ep_layer_ring_slot],
                                             aux.stream, nullptr, nullptr, nullptr, nullptr, /*defer_gpu_cold=*/false);
          if (aux.expert_pool.has_error()) {
            return abort_layer(aux.expert_pool.last_error_msg());
          }
          if (use_p2p_y && stp[0]->d_aux_recv_ring[a][ep_layer_ring_slot] != nullptr) {
            ace = cudaMemcpyPeerAsync(stp[0]->d_aux_recv_ring[a][ep_layer_ring_slot], stp[0]->dev,
                                      aux.d_y_ring[ep_layer_ring_slot], aux.dev, y_bytes, aux.stream);
          } else {
            ace = cudaMemcpyAsync(aux.h_y_map_ring[ep_layer_ring_slot], aux.d_y_ring[ep_layer_ring_slot],
                                  y_bytes, cudaMemcpyDeviceToHost, aux.stream);
          }
          if (ace == cudaSuccess) ace = cudaEventRecord(aux.ring_done_ev[ep_layer_ring_slot], aux.stream);
          const cudaError_t push_lce = cudaGetLastError();
          if (ace == cudaSuccess) ace = push_lce;
          if (ace != cudaSuccess) {
            return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " ring Direct-PUSH/event failed on L" +
                               std::to_string(l) + ": " + cudaGetErrorString(ace));
          }
          return true;
        }
        if (use_p2p_y) any_local_aux_p2p = true;
        else any_local_aux_host = true;
        cudaError_t ace = cudaSetDevice(aux.dev);
        if (ace != cudaSuccess) {
          (void)cudaGetLastError();
          return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " setDevice failed on L" +
                             std::to_string(l) + ": " + cudaGetErrorString(ace));
        }
        if (seqlen > aux.max_m) {
          if (aux.p2p_read_ev && aux.p2p_read_pending) {
            const cudaError_t sce = cudaEventSynchronize(aux.p2p_read_ev);
            if (sce != cudaSuccess) {
              (void)cudaGetLastError();
              return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " p2p_read sync failed on L" +
                                 std::to_string(l) + ": " + cudaGetErrorString(sce));
            }
            aux.p2p_read_pending = false;
          }
          __half* new_dx = nullptr;
          float* new_dy = nullptr;
          float* new_hy = nullptr;
          cudaError_t rce = cudaMalloc(&new_dx, x_bytes_ep);
          if (rce == cudaSuccess && new_dx) rce = cudaMalloc(&new_dy, y_bytes);
          if (rce == cudaSuccess && new_dy) rce = cudaMallocHost(&new_hy, y_bytes);
          if (rce != cudaSuccess || !new_dx || !new_dy || !new_hy) {
            (void)cudaGetLastError();
            if (new_dx) cudaFree(new_dx);
            if (new_dy) cudaFree(new_dy);
            if (new_hy) cudaFreeHost(new_hy);
            return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " scratch realloc failed: " +
                               cudaGetErrorString((rce != cudaSuccess) ? rce : cudaErrorMemoryAllocation));
          }
          if (aux.d_x) cudaFree(aux.d_x);
          if (aux.d_y) cudaFree(aux.d_y);
          if (aux.h_y_pin) cudaFreeHost(aux.h_y_pin);
          aux.d_x = new_dx;
          aux.d_y = new_dy;
          aux.h_y_pin = new_hy;
          aux.max_m = seqlen;
        }
        if (aux.p2p_read_pending && aux.p2p_read_ev != nullptr) {
          ace = cudaStreamWaitEvent(aux.stream, aux.p2p_read_ev, 0);
          if (ace == cudaSuccess) aux.p2p_read_pending = false;
        }
        if (ace == cudaSuccess) {
          if (use_p2p_x) {
            if (!pre_moe_ran_graph) ace = cudaStreamWaitEvent(aux.stream, stp[0]->x_ready_ev, 0);
            if (ace == cudaSuccess) {
              ace = cudaMemcpyPeerAsync(aux.d_x, aux.dev, stp[0]->d_x, stp[0]->dev, x_bytes_ep, aux.stream);
            }
          } else {
            ace = cudaMemcpyAsync(aux.d_x, stp[0]->h_x_pin, x_bytes_ep, cudaMemcpyHostToDevice, aux.stream);
          }
        }
        if (ace == cudaSuccess) ace = cudaMemsetAsync(aux.d_y, 0, y_bytes, aux.stream);
        const cudaError_t prep_lce = cudaGetLastError();
        if (ace == cudaSuccess) ace = prep_lce;
        if (ace != cudaSuccess) {
          return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " prep/H2D/memset failed on L" +
                             std::to_string(l) + ": " + cudaGetErrorString(ace));
        }
        aux.expert_pool.dispatch_layer_moe(l, aux.d_x, r_idx, eff_router_w,
                                           seqlen, Config::kNumExpertsPerTok, aux.d_y, aux.stream,
                                           nullptr, nullptr, nullptr, nullptr, /*defer_gpu_cold=*/false);
        if (aux.expert_pool.has_error()) {
          return abort_layer(aux.expert_pool.last_error_msg());
        }
        if (!use_p2p_y) {
          ace = cudaMemcpyAsync(aux.h_y_pin, aux.d_y, y_bytes, cudaMemcpyDeviceToHost, aux.stream);
        }
        if (ace == cudaSuccess) ace = cudaEventRecord(aux.done_ev, aux.stream);
        const cudaError_t done_lce = cudaGetLastError();
        if (ace == cudaSuccess) ace = done_lce;
        if (ace != cudaSuccess) {
          return abort_layer("Local Aux GPU " + std::to_string(aux.dev) + " D2H/done_ev failed on L" +
                             std::to_string(l) + ": " + cudaGetErrorString(ace));
        }
        return true;
      } else {
        (void)a;
        return true;
      }
    };

    // Pass 1: Identify active LocalAux / RemoteAux targets (zero CUDA launches yet so early CPU cold can fire first!).
    if constexpr (TP_N == 4) {
      if (ep_aux_mode_) {
        const int n_local_aux = static_cast<int>(local_aux_gpus_.size());
        const bool has_remote = (remote_aux_ != nullptr && remote_aux_->is_ready());
        for (int a = 0; a < n_local_aux; ++a) {
          auto& aux = *local_aux_gpus_[static_cast<size_t>(a)];
          aux.active_this_layer = false;
          aux.ring_used_this_layer = false;
          aux.ring_p2p_y_this_layer = false;
          aux.ring_active_slot = -1;
        }
        remote_assigns.clear();
        int16_t remote_pos[Config::kNumRoutedExperts];
        std::memset(remote_pos, -1, sizeof(remote_pos));

        const int32_t* r_idx = stp[0]->h_router_idx_pin;
        const int n_route_tot = seqlen * Config::kNumExpertsPerTok;
        for (int p = 0; p < n_route_tot; ++p) {
          const int e = r_idx[p];
          if (e < 0 || e >= Config::kNumRoutedExperts) continue;
          const float w = eff_router_w[p];
          if (w == 0.0f) continue;
          const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
          if (own >= 4 && own < 4 + n_local_aux) {
            local_aux_gpus_[static_cast<size_t>(own - 4)]->active_this_layer = true;
            any_local_aux = true;
          } else if (own == 64) {
            if (!has_remote) {
              return abort_layer("Remote EP-Aux worker unavailable on L" + std::to_string(l) +
                                 " while remote-owned expert " + std::to_string(e) + " was routed");
            }
            const int m = p / Config::kNumExpertsPerTok;
            int16_t& rp = remote_pos[e];
            if (rp < 0) {
              rp = static_cast<int16_t>(remote_assigns.size());
              remote_assigns.emplace_back();
              remote_assigns.back().reset(e);
            }
            remote_assigns[static_cast<size_t>(rp)].push(m, w);
          }
        }
        any_remote = !remote_assigns.empty();

        if (do_decp) {
          if (n_local_aux > 0 && !any_local_aux) ++dec_prof_.skip_local_aux_layers;
          if (has_remote && !any_remote) ++dec_prof_.skip_remote_aux_layers;
        }
      }
    }

    const bool overlap_pf_cold = (seqlen >= 128);
    thread_local std::vector<DeferredColdGroup> all_cpu_cold_tls;
    std::vector<DeferredColdGroup>* const all_cpu_cold_ptr = &all_cpu_cold_tls;
    all_cpu_cold_ptr->clear();

    // Wave E.3.4: Zero-Bubble Early CPU Cold Launch + Lossless Decode CPU <-> GPU Cold Stealing!
    // Right after `router_done_ev`, collect decode cold experts and fire `CpuDispatchThread` BEFORE LocalAux + NVLink4
    // launch loops so EPYC AVX2 cold execution runs in true 100% parallel overlap with GPU hot MoE!
    // When `n_cold >= 6` on decode (`seqlen <= 16`, `VXDS_DECODE_GPU_COLD=1` opt-in; Wave F default OFF), steal up to 1
    // highest-`nt` cold expert per NVLink rank to `deferred_gpu_cold_` via async H2D (100% mathematically lossless).
    bool early_cpu_launched = false;
    int decode_steal_expert[4] = {-1, -1, -1, -1};
    bool any_decode_gpu_cold = false;
    bool any_early_gpu_cold = false;
    double early_cpu_ms = 0.0;
    auto run_cpu_cold_only = [&](std::string* work_err) -> bool {
      auto& all_cpu_cold = *all_cpu_cold_ptr;
      if (all_cpu_cold.empty()) return true;
      const auto dt_c0 = (do_decp || do_mprof) ? std::chrono::steady_clock::now() : pt_sh;
      auto& st0 = *stp[0];
      double* h_imp_mid_ptr = (cfg_.collect_imatrix && !st0.h_imp_mid.empty())
                                  ? (st0.h_imp_mid.data() + static_cast<size_t>(layer_idx) * Config::kMoeInterDim)
                                  : nullptr;
      const size_t expected = all_cpu_cold.size();
      const size_t n_exec = run_deferred_cpu_cold_groups(
          st0.h_x_pin, seqlen, all_cpu_cold,
          Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
          st0.y_cold_pin_tp, /*initial_accumulate=*/false, h_imp_mid_ptr);
      if (do_decp || do_mprof) early_cpu_ms = prof_ms(dt_c0, std::chrono::steady_clock::now());
      if (n_exec != expected) {
        if (work_err) {
          *work_err = "TP CPU cold group mismatch on L" + std::to_string(l) +
                      " (expected " + std::to_string(expected) + ", ran " + std::to_string(n_exec) + ")";
        }
        return false;
      }
      return true;
    };

    const int eff_decode_cpu_nt = cpu_moe_max_nt();
    const bool can_early_cpu = (!overlap_pf_cold) && (!cfg_.collect_imatrix) &&
                               (eff_decode_cpu_nt > 0) &&
                               (stp[0]->y_cold_pin_tp != nullptr) &&
                               (seqlen <= stp[0]->max_cold_tp_m);
    int scanned_cold_exps = -1;
    if (do_mprof) {
      const int32_t* r_idx_mp = stp[0]->h_router_idx_pin;
      const int n_rt_mp = seqlen * Config::kNumExpertsPerTok;
      uint64_t l_tot = 0ULL, l_hit = 0ULL;
      for (int p = 0; p < n_rt_mp; ++p) {
        const int e = r_idx_mp[p];
        if (e < 0 || e >= Config::kNumRoutedExperts || eff_router_w[p] == 0.0f) continue;
        ++l_tot;
        bool is_vram = false;
        if constexpr (TP_N == 4) {
          if (ep_aux_mode_) {
            const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
            if (own >= 4) is_vram = true;
            else if (own >= 0) is_vram = (stp[own]->expert_pool.vram_ptr(l, e) != nullptr);
            else {
              const int8_t cr = cold_owner_rank_[layer_owner_off + static_cast<size_t>(e)];
              is_vram = (cr >= 0 && cr < 4) && (stp[cr]->expert_pool.vram_ptr(l, e) != nullptr);
            }
          } else {
            is_vram = (stp[e & 3]->expert_pool.vram_ptr(l, e) != nullptr);
          }
        } else {
          is_vram = (stp[e & (TP_N - 1)]->expert_pool.vram_ptr(l, e) != nullptr);
        }
        if (is_vram) ++l_hit;
      }
      mp_c->total_lookups += l_tot;
      mp_c->vram_hits += l_hit;
    }
    if (can_early_cpu) {
      int16_t cold_slot_e[Config::kNumRoutedExperts];
      uint8_t cold_min_rk[Config::kNumRoutedExperts];
      int8_t cold_rk_of[Config::kNumRoutedExperts];
      std::memset(cold_slot_e, -1, sizeof(cold_slot_e));
      std::memset(cold_min_rk, 99, sizeof(cold_min_rk));
      std::memset(cold_rk_of, -1, sizeof(cold_rk_of));
      thread_local std::vector<DeferredColdGroup> early_raw;
      early_raw.clear();

      const int32_t* r_idx = stp[0]->h_router_idx_pin;
      for (int m = 0; m < seqlen; ++m) {
        for (int k = 0; k < Config::kNumExpertsPerTok; ++k) {
          const int p = m * Config::kNumExpertsPerTok + k;
          const int e = r_idx[p];
          if (e < 0 || e >= Config::kNumRoutedExperts) continue;
          const float w = eff_router_w[p];
          if (w == 0.0f) continue;
          int owner_r = -1;
          if constexpr (TP_N == 4) {
            if (ep_aux_mode_) {
              const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
              if (own >= 4) continue;
              owner_r = (own >= 0) ? static_cast<int>(own)
                                   : static_cast<int>(cold_owner_rank_[layer_owner_off + static_cast<size_t>(e)]);
            } else {
              owner_r = e & 3;
            }
          } else {
            owner_r = e & (TP_N - 1);
          }
          if (owner_r < 0 || owner_r >= TP_N) continue;
          if (stp[owner_r]->expert_pool.vram_ptr(l, e) != nullptr) continue;
          if (static_cast<uint8_t>(k) < cold_min_rk[e]) cold_min_rk[e] = static_cast<uint8_t>(k);
          cold_rk_of[e] = static_cast<int8_t>(owner_r);
          int16_t s = cold_slot_e[e];
          if (s < 0) {
            cold_slot_e[e] = static_cast<int16_t>(early_raw.size());
            early_raw.emplace_back();
            auto& g = early_raw.back();
            g.expert = e;
            g.n_inline = 1;
            g.s_toks[0] = m;
            g.s_wts[0] = w;
          } else {
            auto& g = early_raw[static_cast<size_t>(s)];
            if (g.toks.empty()) {
              if (g.n_inline < 16) {
                g.s_toks[g.n_inline] = m;
                g.s_wts[g.n_inline] = w;
                ++g.n_inline;
              } else {
                g.toks.assign(g.s_toks, g.s_toks + 16);
                g.wts.assign(g.s_wts, g.s_wts + 16);
                g.toks.push_back(m);
                g.wts.push_back(w);
              }
            } else {
              g.toks.push_back(m);
              g.wts.push_back(w);
            }
          }
        }
      }
      scanned_cold_exps = static_cast<int>(early_raw.size());

      // Extreme Squeeze: Zero-Cold Fast-Path MoE + AR2 CUDA Graph!
      // On 9x/6x V100 when ALL routed experts on this layer hit NVLink4 VRAM (cold_count == 0, !any_local_aux, !any_remote),
      // replay a single per-rank CUDA Graph (`launch_dspark_moe_gpu[_mixed]_sm70` + `LL16/LL8/LL128 FFN AR2 + mHC Post`)
      // reading `stp[0]->d_router_idx`/`d_router_w` directly over NVLink P2P!
      if constexpr (TP_N == 4) {
        if (scanned_cold_exps == 0 && ep_aux_mode_ && !any_local_aux && !any_remote && use_ll8) {
          bool tables_ok = (eff_router_w == stp[0]->h_router_w_pin) && (cfg_.route_tau <= 0.0f) && !b9_chunk_active &&
                           (h_coll_gate_ != nullptr) && (d_coll_gate_[0] != nullptr);
          bool has_vtq_tier = false;
          uint64_t combined_s3_gen = 0ULL;
          const size_t li_chk = static_cast<size_t>(layer_idx);
          for (int r = 0; r < 4 && tables_ok; ++r) {
            tables_ok = tables_ok && stp[r]->gpu_moe_tables_bound &&
                        (li_chk < stp[r]->d_expert_ptrs.size()) &&
                        (stp[r]->d_expert_ptrs[li_chk] != nullptr) &&
                        (stp[r]->d_graph_args != nullptr) && (stp[r]->h_graph_args_ring != nullptr);
            const uint8_t l_nt = (li_chk < stp[r]->layer_num_tiers.size()) ? stp[r]->layer_num_tiers[li_chk] : 0u;
            if (l_nt >= 1u && li_chk < stp[r]->layer_tier_dtypes.size()) {
              if (is_vtq_dtype(stp[r]->layer_tier_dtypes[li_chk][0])) has_vtq_tier = true;
              if (l_nt >= 2u && is_vtq_dtype(stp[r]->layer_tier_dtypes[li_chk][1])) has_vtq_tier = true;
            } else if (is_vtq_dtype(stp[r]->uniform_vram_dtype)) {
              has_vtq_tier = true;
            }
            combined_s3_gen = (combined_s3_gen * 1315423911ULL) ^
                              (stp[r]->expert_pool.s3_generation() + 0x9e3779b97f4a7c15ULL);
          }
          if (combined_s3_gen == 0ULL) combined_s3_gen = 1ULL;
          // P0-7 + Codex R3 P0-3: Gate VTQ layers out of Zero-Cold graph whenever VTQ FP16 prefill or
          // cuBLAS single-expert dispatch could diverge precision/reduction from batched HMMA!
          if (ds41_is_moe_vram_graph_eligible(cuda_graph_enabled_, TP_N, use_ll8, seqlen,
                                              cfg_.collect_imatrix, do_decp || do_pfp,
                                              tables_ok, /*cold_count=*/0, any_local_aux, any_remote,
                                              combined_s3_gen, 0ULL,
                                              has_vtq_tier, kern::vtq_prefill_f16_enabled(),
                                              kern::vtq_cublas_min_nt())) {
            if (do_mprof) mp_c->host_launch_sync_us += mp_us(mp_hs0, mp_now());

            StageGpu::MoeArGraphKey mkey{};
            mkey.layer_idx = layer_idx;
            mkey.seqlen = seqlen;
            mkey.coll_mode = static_cast<uint8_t>(collective_mode_);
            mkey.h4_ptr = reinterpret_cast<uintptr_t>(stp[0]->d_h4);

            StageGpu::MoeArGraphEntry* ment[4] = {nullptr, nullptr, nullptr, nullptr};
            bool m_ok = true;
            for (int r = 0; r < 4; ++r) {
              auto& vec = stp[r]->moe_ar_graphs;
              for (auto& e : vec) {
                if (e.key == mkey) { ment[r] = &e; break; }
              }
              if (ment[r] == nullptr && vec.size() < 96) {
                vec.push_back(StageGpu::MoeArGraphEntry{});
                ment[r] = &vec.back();
                ment[r]->key = mkey;
              }
              if (ment[r] == nullptr || ment[r]->failed) { m_ok = false; break; }
            }
            const uint64_t cur_zc_scratch_gen = compute_tp4_scratch_gen();
            if (m_ok && ment[0]->exec != nullptr) {
              bool need_inv_s3 = false;
              bool need_inv_scr = false;
              for (int r = 0; r < 4; ++r) {
                if (ment[r]->s3_gen != combined_s3_gen) need_inv_s3 = true;
                if (ds41_graph_needs_scratch_invalidation(ment[r]->scratch_gen, cur_zc_scratch_gen)) {
                  need_inv_scr = true;
                }
              }
              if (need_inv_s3 || need_inv_scr) {
                // P0-4: Sync streams on all ranks before destroying stale Zero-Cold graph execs!
                for (int r = 0; r < 4; ++r) {
                  cudaSetDevice(stp[r]->dev);
                  if (stp[r]->stream) (void)cudaStreamSynchronize(stp[r]->stream);
                  if (ment[r]->exec != nullptr) {
                    cudaGraphExecDestroy(ment[r]->exec);
                    ment[r]->exec = nullptr;
                  }
                  ment[r]->s3_gen = 0ULL;
                  ment[r]->scratch_gen = 0ULL;
                  if (need_inv_scr) ment[r]->warmed = false;
                }
              }
            }
            if (m_ok) {
              auto emit_zero_cold_moe_rank = [&](int r) -> cudaError_t {
                auto& st = *stp[r];
                cudaStream_t sm = st.stream;
                const size_t li_u = static_cast<size_t>(layer_idx);
                const uint8_t l_nt = (li_u < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_u] : 0u;
                bool moe_ok = false;
                if (l_nt == 2u && li_u < st.d_expert_tiers.size() && st.d_expert_tiers[li_u] != nullptr) {
                  moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
                      st.d_x, stp[0]->d_router_idx, stp[0]->d_router_w,
                      st.d_expert_ptrs[li_u], st.d_expert_tiers[li_u],
                      Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
                      st.layer_tier_dtypes[li_u][0], st.layer_tier_dtypes[li_u][1],
                      st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                      static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                      Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
                } else {
                  const DType l_dt = (li_u < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_u][0] : st.uniform_vram_dtype;
                  moe_ok = kern::launch_dspark_moe_gpu_sm70(
                      st.d_x, stp[0]->d_router_idx, stp[0]->d_router_w, st.d_expert_ptrs[li_u],
                      Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
                      st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                      static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                      Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
                }
                const cudaError_t lce = cudaGetLastError();
                if (!moe_ok) return (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
                return lce;
              };
              auto emit_zero_cold_ar2_rank = [&](int r, bool graph_mode, int ll_slot, uint32_t ll_flag, uint32_t cgen) -> cudaError_t {
                auto& st = *stp[r];
                cudaStream_t sm = st.stream;
                if (graph_mode) {
                  const kern::BackboneLayerGraphArgs* d_ga = st.d_graph_args;
                  if (ll128_enabled_) {
                    kern::launch_ll128_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                                                                        /*use_bf16=*/true, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                                        seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
                  } else if (ll16_enabled_) {
                    kern::launch_ll16_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                                                                       st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                                       seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
                  } else {
                    kern::launch_ll8_allreduce_f32_4_mhc_post_devflag(r, st.d_y_accum_buf[buf], peer_ll8, &d_ga->ll_ffn_flag, 0u,
                                                                      st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                                      seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], &d_ga->coll_gen);
                  }
                } else {
                  if (ll128_enabled_) {
                    kern::launch_ll128_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll128, ll_slot, ll_flag,
                                                                /*use_bf16=*/true, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                                seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], cgen);
                  } else if (ll16_enabled_) {
                    kern::launch_ll16_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll128, ll_slot, ll_flag,
                                                               st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                               seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], cgen);
                  } else {
                    kern::launch_ll8_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll8, ll_slot, ll_flag,
                                                              st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                              seqlen, Config::kDim, sm, nullptr, {}, d_coll_gate_[r], cgen);
                  }
                }
                return cudaGetLastError();
              };

              const auto mp_zm0 = do_mprof ? mp_now() : std::chrono::steady_clock::time_point{};
              bool ran_zc_graph = false;
              if (!ment[0]->warmed) {
                // P0-8 + Codex R14 P0-1: Two-phase Zero-Cold warmup — capture event-wait & MoE errors across ALL 4 ranks
                // (unconditionally draining cudaGetLastError()) BEFORE advancing ll8/coll_gate or launching AR2!
                cudaError_t warm_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
                auto rec_warm_ce = [&](int r, cudaError_t ce) {
                  if (ce != cudaSuccess && warm_ce[r] == cudaSuccess) warm_ce[r] = ce;
                };
                run_ranks([&](int r) {
                  auto& st = *stp[r];
                  if (!pre_moe_ran_graph) rec_warm_ce(r, cudaStreamWaitEvent(st.stream, st.mhc_ready_ev, 0));
                  if (warm_ce[r] == cudaSuccess && r == 0 && !pre_moe_ran_graph && x_d2h_launched && !x_d2h_synced && st.d2h_stream != nullptr) {
                    rec_warm_ce(r, cudaStreamWaitEvent(st.stream, st.x_d2h_ev, 0));
                  }
                  if (warm_ce[r] == cudaSuccess) rec_warm_ce(r, emit_zero_cold_moe_rank(r));
                  rec_warm_ce(r, cudaGetLastError());
                });
                int warm_codes[4] = {static_cast<int>(warm_ce[0]), static_cast<int>(warm_ce[1]),
                                     static_cast<int>(warm_ce[2]), static_cast<int>(warm_ce[3])};
                int fail_r = -1;
                if (!ds41_all_ranks_ok(warm_codes, 4, &fail_r)) {
                  return abort_layer(std::string("Zero-cold VRAM MoE warm launch failed on L") + std::to_string(l) +
                                     " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(warm_ce[fail_r]));
                }
                uint32_t ll8_ffn_flag_z = 0u;
                int ll8_ffn_slot_z = 0;
                const cudaError_t lwce = advance_ll8(&ll8_ffn_flag_z, &ll8_ffn_slot_z);
                if (lwce != cudaSuccess) {
                  return abort_layer(std::string("Zero-cold VRAM AR2 warm LL8 wrap reset failed on L") +
                                     std::to_string(l) + ": " + cudaGetErrorString(lwce));
                }
                uint32_t zc_coll_gen = 0u;
                const cudaError_t gwce = next_coll_gen(&zc_coll_gen);
                if (gwce != cudaSuccess) {
                  return abort_layer(std::string("Zero-cold VRAM AR2 warm gate wrap reset failed on L") +
                                     std::to_string(l) + ": " + cudaGetErrorString(gwce));
                }
                cudaError_t ar2_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
                {
                  Tp4CollGateScope gate_guard(stp, true);
                  run_ranks([&](int r) {
                    ar2_ce[r] = emit_zero_cold_ar2_rank(r, /*graph_mode=*/false, ll8_ffn_slot_z, ll8_ffn_flag_z, zc_coll_gen);
                  });
                  int ar2_codes[4] = {static_cast<int>(ar2_ce[0]), static_cast<int>(ar2_ce[1]),
                                      static_cast<int>(ar2_ce[2]), static_cast<int>(ar2_ce[3])};
                  if (!ds41_coll_gate_resolve_launch(h_coll_gate_, zc_coll_gen, ar2_codes, 4, &fail_r)) {
                    coll_launch_aborted_ = true;
                    return abort_layer(std::string("Zero-cold VRAM AR2 warm launch failed on L") + std::to_string(l) +
                                           " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(ar2_ce[fail_r]),
                                       /*skip_rank_sync=*/true);
                  }
                }
                for (int r = 0; r < 4; ++r) {
                  ment[r]->warmed = true;
                  std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
                  std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
                }
                if (do_mprof) ++mp_c->graph_misses;
                ran_zc_graph = true;
              } else {
                if (ment[0]->exec == nullptr) {
                  const uint64_t pre_cap_gen = compute_tp4_scratch_gen();
                  bool cap_ok = true;
                  cudaGraph_t cap_g[4] = {nullptr, nullptr, nullptr, nullptr};
                  for (int r = 0; r < 4; ++r) {
                    auto& st = *stp[r];
                    cudaSetDevice(st.dev);
                    cudaStreamSynchronize(st.stream);
                    if (cudaStreamBeginCapture(st.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                      (void)cudaGetLastError();
                      cap_ok = false;
                      break;
                    }
                    const cudaError_t ok_m = emit_zero_cold_moe_rank(r);
                    const cudaError_t ok_a = (ok_m == cudaSuccess)
                                                 ? emit_zero_cold_ar2_rank(r, /*graph_mode=*/true, 0, 0u, 0u)
                                                 : ok_m;
                    const cudaError_t ece = cudaStreamEndCapture(st.stream, &cap_g[r]);
                    if (ok_m != cudaSuccess || ok_a != cudaSuccess || ece != cudaSuccess || cap_g[r] == nullptr) {
                      (void)cudaGetLastError();
                      cap_ok = false;
                      break;
                    }
                  }
                  const uint64_t post_cap_gen = compute_tp4_scratch_gen();
                  if (cap_ok && post_cap_gen != pre_cap_gen) {
                    cap_ok = false;
                  }
                  if (cap_ok) {
                    for (int r = 0; r < 4; ++r) {
                      cudaSetDevice(stp[r]->dev);
                      const cudaError_t ice = cudaGraphInstantiate(&ment[r]->exec, cap_g[r], nullptr, nullptr, 0);
                      if (ice != cudaSuccess || ment[r]->exec == nullptr) {
                        (void)cudaGetLastError();
                        cap_ok = false;
                        break;
                      }
                      ment[r]->s3_gen = combined_s3_gen;
                      ment[r]->scratch_gen = post_cap_gen;
                    }
                  }
                  for (int r = 0; r < 4; ++r) {
                    if (cap_g[r] != nullptr) {
                      cudaSetDevice(stp[r]->dev);
                      cudaGraphDestroy(cap_g[r]);
                    }
                  }
                  if (!cap_ok) {
                    for (int r = 0; r < 4; ++r) {
                      if (ment[r]->exec != nullptr) {
                        cudaSetDevice(stp[r]->dev);
                        cudaGraphExecDestroy(ment[r]->exec);
                        ment[r]->exec = nullptr;
                      }
                      ment[r]->s3_gen = 0ULL;
                      ment[r]->scratch_gen = 0ULL;
                      ment[r]->failed = true;
                    }
                  }
                }
                if (ment[0]->exec != nullptr) {
                  // P0-3 + P0-8 + Codex R14 P0-1 + R15 P1-1: Phase A — run error-checked counter wrap resets, then
                  // capture event-wait errors AND H2D flag prep on ALL 4 ranks (aborting H2D on wait failure and
                  // draining cudaGetLastError()). Advance counters, launch Zero-Cold graph, and swap pointers ONLY
                  // after ALL 4 ranks succeed!
                  uint32_t ll8_ffn_flag_cand = 0u;
                  const cudaError_t lwce = prepare_ll8_wrap(&ll8_ffn_flag_cand);
                  if (lwce != cudaSuccess) {
                    return abort_layer(std::string("Zero-cold graph LL8 wrap reset failed on L") +
                                       std::to_string(l) + ": " + cudaGetErrorString(lwce));
                  }
                  uint32_t zc_coll_gen_cand = 0u;
                  const cudaError_t gwce = prepare_coll_gate_wrap(&zc_coll_gen_cand);
                  if (gwce != cudaSuccess) {
                    return abort_layer(std::string("Zero-cold graph gate wrap reset failed on L") +
                                       std::to_string(l) + ": " + cudaGetErrorString(gwce));
                  }
                  cudaError_t prep_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
                  auto rec_prep_ce = [&](int r, cudaError_t ce) {
                    if (ce != cudaSuccess && prep_ce[r] == cudaSuccess) prep_ce[r] = ce;
                  };
                  run_ranks([&](int r) {
                    auto& st = *stp[r];
                    if (!pre_moe_ran_graph) rec_prep_ce(r, cudaStreamWaitEvent(st.stream, st.mhc_ready_ev, 0));
                    if (prep_ce[r] == cudaSuccess && r == 0 && !pre_moe_ran_graph && x_d2h_launched && !x_d2h_synced && st.d2h_stream != nullptr) {
                      rec_prep_ce(r, cudaStreamWaitEvent(st.stream, st.x_d2h_ev, 0));
                    }
                    if (prep_ce[r] == cudaSuccess) {
                      rec_prep_ce(r, copy_zc_ffn_flag_async(st, ll8_ffn_flag_cand, zc_coll_gen_cand));
                    }
                    rec_prep_ce(r, cudaGetLastError());
                  });
                  int prep_codes[4] = {static_cast<int>(prep_ce[0]), static_cast<int>(prep_ce[1]),
                                       static_cast<int>(prep_ce[2]), static_cast<int>(prep_ce[3])};
                  int fail_r = -1;
                  if (!ds41_all_ranks_ok(prep_codes, 4, &fail_r)) {
                    return abort_layer(std::string("Zero-cold graph prep/flag H2D failed on L") + std::to_string(l) +
                                       " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(prep_ce[fail_r]));
                  }
                  // Phase B — advance LL8 & collective gate generation, launch Zero-Cold graph on all 4 ranks & resolve gate BEFORE committing swaps!
                  uint32_t ll8_ffn_flag_z = 0u;
                  int ll8_ffn_slot_z = 0;
                  const cudaError_t awce = advance_ll8(&ll8_ffn_flag_z, &ll8_ffn_slot_z);
                  if (awce != cudaSuccess) {
                    return abort_layer(std::string("Zero-cold graph LL8 advance failed on L") +
                                       std::to_string(l) + ": " + cudaGetErrorString(awce));
                  }
                  (void)ll8_ffn_flag_z;
                  (void)ll8_ffn_slot_z;
                  uint32_t zc_coll_gen = 0u;
                  const cudaError_t ngce = next_coll_gen(&zc_coll_gen);
                  if (ngce != cudaSuccess) {
                    return abort_layer(std::string("Zero-cold graph gate advance failed on L") +
                                       std::to_string(l) + ": " + cudaGetErrorString(ngce));
                  }
                  cudaError_t launch_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
                  {
                    Tp4CollGateScope gate_guard(stp, true);
                    run_ranks([&](int r) {
                      cudaError_t ce = cudaGraphLaunch(ment[r]->exec, stp[r]->stream);
                      const cudaError_t lce = cudaGetLastError();
                      if (ce == cudaSuccess) ce = lce;
                      launch_ce[r] = ce;
                    });
                    int launch_codes[4] = {static_cast<int>(launch_ce[0]), static_cast<int>(launch_ce[1]),
                                           static_cast<int>(launch_ce[2]), static_cast<int>(launch_ce[3])};
                    if (!ds41_coll_gate_resolve_launch(h_coll_gate_, zc_coll_gen, launch_codes, 4, &fail_r)) {
                      coll_launch_aborted_ = true;
                      for (int r = 0; r < 4; ++r) {
                        if (launch_ce[r] != cudaSuccess) {
                          cudaSetDevice(stp[r]->dev);
                          (void)cudaGetLastError();
                        }
                      }
                      return abort_layer(std::string("Zero-cold graph launch failed on L") + std::to_string(l) +
                                             " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(launch_ce[fail_r]),
                                         /*skip_rank_sync=*/true);
                    }
                  }
                  // Phase C — commit pointer swaps ONLY after all 4 ranks succeeded!
                  for (int r = 0; r < 4; ++r) {
                    std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
                    std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
                  }
                  if (do_mprof) ++mp_c->graph_hits;
                  ran_zc_graph = true;
                }
              }
              if (ran_zc_graph) {
                ar_ffn[buf] = false;
                if (do_mprof) {
                  const auto mp_zm1 = sync_all_ranks();
                  mp_c->vram_moe_us += mp_us(mp_zm0, mp_zm1);
                  ++mp_c->layers;
                }
                return true;
              }
            }
          }
        }
      }

      const int ts_rank = get_runtime_tail_skip();
      thread_local std::vector<int> cpu_cand_idxs;
      cpu_cand_idxs.clear();
      bool rank_has_gpu_cold[4] = {false, false, false, false};
      bool early_ok = true;
      for (int ci = 0; ci < static_cast<int>(early_raw.size()); ++ci) {
        auto& g = early_raw[static_cast<size_t>(ci)];
        if (ts_rank > 0 && seqlen <= Config::kMaxSpecWindow && cold_min_rk[g.expert] >= ts_rank) continue;
        const int r = static_cast<int>(cold_rk_of[g.expert]);
        if (g.n_tok() <= eff_decode_cpu_nt) {
          if (!stp[r]->expert_pool.get_cold_expert_info(l, g.expert, &g.slab, &g.striped, &g.dtype)) {
            early_ok = false;
            break;
          }
          cpu_cand_idxs.push_back(ci);
        } else {
          if (r >= 0 && r < 4) rank_has_gpu_cold[r] = true;
          any_early_gpu_cold = true;
        }
      }

      if (early_ok && !cpu_cand_idxs.empty()) {
        static const int decode_gpu_cold_env = []() {
          if (const char* e = std::getenv("VXDS_DECODE_GPU_COLD"); e && *e) return std::atoi(e);
          return 0;  // Wave F: avoid PCIe H2D decode cold-steal thrash by default (opt-in via VXDS_DECODE_GPU_COLD=1)
        }();
        const bool allow_decode_steal =
            (seqlen <= Config::kMaxSpecWindow) &&
            (static_cast<int>(cpu_cand_idxs.size()) >= 6) &&
            (decode_gpu_cold_env > 0);
        if (allow_decode_steal) {
          int best_ci[4] = {-1, -1, -1, -1};
          int best_nt[4] = {0, 0, 0, 0};
          for (int ci : cpu_cand_idxs) {
            const auto& g = early_raw[static_cast<size_t>(ci)];
            const int r = static_cast<int>(cold_rk_of[g.expert]);
            if (r < 0 || r >= TP_N || rank_has_gpu_cold[r]) continue;
            const int nt = g.n_tok();
            if (best_ci[r] < 0 || nt > best_nt[r]) {
              best_ci[r] = ci;
              best_nt[r] = nt;
            }
          }
          for (int r = 0; r < TP_N; ++r) {
            if (best_ci[r] >= 0) {
              decode_steal_expert[r] = early_raw[static_cast<size_t>(best_ci[r])].expert;
              any_decode_gpu_cold = true;
            }
          }
        }

        for (int ci : cpu_cand_idxs) {
          auto& g = early_raw[static_cast<size_t>(ci)];
          const int r = static_cast<int>(cold_rk_of[g.expert]);
          if (r >= 0 && r < TP_N && decode_steal_expert[r] == g.expert) continue;
          all_cpu_cold_ptr->push_back(std::move(g));
        }

        if (!all_cpu_cold_ptr->empty()) {
          std::string xerr, yerr;
          if (!ensure_x_d2h(&xerr)) return abort_layer(xerr);
          if (!ensure_y_cold_pin_free(&yerr)) return abort_layer(yerr);
          if constexpr (TP_N == 4) {
            if (ep_aux_mode_ && any_remote && !remote_dispatched) {
              remote_aux_->dispatch_async(l - cfg_.l_begin, seqlen, stp[0]->h_x_pin, remote_assigns);
              remote_dispatched = true;
            }
          }
          if (!cpu_dispatch_) cpu_dispatch_ = std::make_unique<CpuDispatchThread>();
          pfp_n_cpu_cold = static_cast<int>(all_cpu_cold_ptr->size());
          cpu_dispatch_->launch(run_cpu_cold_only);
          early_cpu_in_flight = true;
          early_cpu_launched = true;
        }
      }
    }

    if constexpr (TP_N == 4) {
      if (ep_aux_mode_) {
        const int n_local_aux = static_cast<int>(local_aux_gpus_.size());
        ep_layer_ring_slot = aux_ring_slot_ & (LocalAuxGpu::kRingSlots - 1);
        bool x_d2h_ready_now = x_d2h_synced;
        if (!x_d2h_ready_now && x_d2h_launched && stp[0]->x_d2h_ev != nullptr) {
          cudaSetDevice(stp[0]->dev);
          if (cudaEventQuery(stp[0]->x_d2h_ev) == cudaSuccess) {
            x_d2h_synced = true;
            x_d2h_ready_now = true;
          }
        }

        // Wave G: Sync tiny `x_d2h` immediately before NVLink4 hot MoE launch whenever RemoteAux
        // or non-P2P LocalAux needs host `x`, so 40GbE RPC + remote GPUs overlap 100% with NVLink4!
        bool any_local_needs_host_x = false;
        if (any_local_aux) {
          for (int a = 0; a < n_local_aux; ++a) {
            auto& aux = *local_aux_gpus_[static_cast<size_t>(a)];
            if (aux.active_this_layer && !(use_aux_p2p_m && aux.p2p_from_st0)) {
              any_local_needs_host_x = true;
              break;
            }
          }
        }
        if (((any_remote && !remote_dispatched) || any_local_needs_host_x) && !x_d2h_ready_now) {
          std::string xerr;
          if (!ensure_x_d2h(&xerr)) return abort_layer(xerr);
          x_d2h_ready_now = true;
        }

        if (any_remote && !remote_dispatched) {
          remote_aux_->dispatch_async(l - cfg_.l_begin, seqlen, stp[0]->h_x_pin, remote_assigns);
          remote_dispatched = true;
        }
        if (any_local_aux) {
          for (int a = 0; a < n_local_aux; ++a) {
            auto& aux = *local_aux_gpus_[static_cast<size_t>(a)];
            if (!aux.active_this_layer) continue;
            if (!dispatch_local_aux_one(a)) return false;
          }
        }
      }
    }

    // Wave-3B Dynamic Per-Layer Cost-Equilibrium CPU/GPU Prefill Cold Balancer (`VXDS_PF_DYNAMIC_SPLIT=1` default ON):
    // Scans this layer's router indices (< 0.02 ms for M=512) and solves for `dyn_cpu_nt` in [4, 48] equalizing
    // EPYC DDR4 cold time (~0.35 ms * (1 + 0.03 * nt) per expert) vs GPU hot + PCIe H2D cold (~1.4 ms per expert / TP_N).
    static const bool pf_dyn_split_en = []() {
      if (const char* e = std::getenv("VXDS_PF_DYNAMIC_SPLIT"); e && *e) return std::atoi(e) != 0;
      return true;
    }();
    static const bool pf_cpu_nt_forced = (std::getenv("VXDS_CPU_COLD_MAX_NT") != nullptr) ||
                                         (std::getenv("VXDS_PF_CPU_MAX_NT") != nullptr);
    if (overlap_pf_cold && pf_dyn_split_en && !pf_cpu_nt_forced && cpu_moe_max_nt() > 0) {
      int nt_all[Config::kNumRoutedExperts] = {};
      const int32_t* r_idx = stp[0]->h_router_idx_pin;
      const int n_route_tot = seqlen * Config::kNumExpertsPerTok;
      for (int p = 0; p < n_route_tot; ++p) {
        const int e = r_idx[p];
        if (e >= 0 && e < Config::kNumRoutedExperts && eff_router_w[p] != 0.0f) {
          ++nt_all[e];
        }
      }
      const double slab_scale = std::max(
          0.4, static_cast<double>(stp[0]->expert_pool.expert_slab_bytes()) / 13824000.0);
      // Wave G/G.2 calibrated on Dual-EPYC 64-core DDR4: Vtq2Fast40/Vtq3Fast (~0.10-0.12 ms) vs canonical VTQ (~0.28 ms)
      // vs ~4.20 ms/expert over contended 4-GPU PCIe H2D.
      const bool has_vtq_fast = stp[0]->expert_pool.has_vtq2_fast() || stp[0]->expert_pool.has_vtq3_fast();
      const double cpu_base_ms = (has_vtq_fast ? 0.11 : 0.28) * slab_scale;
      const double gpu_h2d_ms = 4.20 * slab_scale;
      double cpu_bin[66] = {};
      double gpu_bin[TP_N][66] = {};
      int hot_cnt[TP_N] = {};
      int hot_toks[TP_N] = {};
      int total_cold_exps = 0;
      for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
        const int nt = nt_all[e];
        if (nt <= 0) continue;
        int owner_r = -1;
        if constexpr (TP_N == 4) {
          if (ep_aux_mode_) {
            const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
            if (own >= 4) continue;  // Owned by LocalAux / RemoteAux (100% VRAM resident)
            owner_r = (own >= 0) ? static_cast<int>(own)
                                 : static_cast<int>(cold_owner_rank_[layer_owner_off + static_cast<size_t>(e)]);
          } else {
            owner_r = e & 3;
          }
        } else {
          owner_r = e & (TP_N - 1);
        }
        if (owner_r < 0 || owner_r >= TP_N) continue;
        if (stp[owner_r]->expert_pool.vram_ptr(l, e) != nullptr) {
          ++hot_cnt[owner_r];
          hot_toks[owner_r] += nt;
        } else {
          ++total_cold_exps;
          const int b = (nt > 64) ? 65 : nt;
          cpu_bin[b] += cpu_base_ms * (1.0 + 0.025 * static_cast<double>(nt));
          gpu_bin[owner_r][b] += gpu_h2d_ms + 0.004 * static_cast<double>(nt);
        }
      }
      if (total_cold_exps > 0) {
        double t_hot_rank[TP_N] = {};
        for (int r = 0; r < TP_N; ++r) {
          t_hot_rank[r] = 0.08 * static_cast<double>(hot_cnt[r]) + 0.005 * static_cast<double>(hot_toks[r]);
        }
        double cpu_pref[66] = {};
        for (int b = 1; b <= 64; ++b) cpu_pref[b] = cpu_pref[b - 1] + cpu_bin[b];
        double gpu_suff[TP_N][67] = {};
        for (int r = 0; r < TP_N; ++r) {
          for (int b = 65; b >= 1; --b) gpu_suff[r][b] = gpu_suff[r][b + 1] + gpu_bin[r][b];
        }
        int best_t = 4;
        double best_wall = 1e30;
        double best_gap = 1e30;
        for (int t = 4; t <= 64; ++t) {
          const double c_ms = cpu_pref[t];
          double g_ms = 0.0;
          for (int r = 0; r < TP_N; ++r) {
            const double rg = t_hot_rank[r] + gpu_suff[r][t + 1];
            if (rg > g_ms) g_ms = rg;
          }
          const double wall = std::max(c_ms, g_ms);
          const double gap = std::abs(c_ms - g_ms);
          if (wall + 1e-6 < best_wall || (std::abs(wall - best_wall) <= 1e-6 && gap < best_gap)) {
            best_wall = wall;
            best_gap = gap;
            best_t = t;
          }
        }
        dyn_cpu_nt = best_t;
      }
    }

    if (do_mprof) mp_c->host_launch_sync_us += mp_us(mp_hs0, mp_now());
    const bool defer_gpu_cold_layer = overlap_pf_cold || any_decode_gpu_cold || (early_cpu_launched && any_early_gpu_cold);
    thread_local std::vector<DeferredColdGroup> rank_cold_tls[4];
    std::vector<DeferredColdGroup>* const rank_cold = rank_cold_tls;
    for (int r = 0; r < TP_N; ++r) rank_cold[r].clear();
    const auto dt_nv0 = (do_decp || do_mprof) ? std::chrono::steady_clock::now() : pt_sh;
    // Extreme Squeeze Pillar 3: Split Graph 2A (NVLink4 Local VRAM MoE via `k_dspark_build_moe_tasks`
    // filtered on `d_expert_ptrs != nullptr`) — unlocks CUDA Graph coverage on 4+2 and 4+2+3R across
    // M = 1..16 (including M > 8 VTQ in non-strict mode, 0-ULP strict_lossless parity!) while overlapping
    // 100% with LocalAux P2P, RemoteAux RDMA, and EPYC AVX2 CPU-cold MoE! (`VXDS_SPLIT_GRAPHS=0` opt-out.)
    bool ran_split_moe_graph = false;
    if constexpr (TP_N == 4) {
      if (ep_aux_mode_ && use_ll8 && cuda_graph_enabled_ && split_graphs_enabled_ &&
          seqlen <= Config::kMaxSpecWindow &&
          stp[0]->d_router_idx != nullptr && stp[0]->d_router_w != nullptr) {
        const size_t li_s = static_cast<size_t>(layer_idx);
        bool s_tables_ok = true;
        bool s_has_vtq_tier = false;
        uint64_t s_combined_s3_gen = 0ULL;
        for (int r = 0; r < 4 && s_tables_ok; ++r) {
          s_tables_ok = s_tables_ok && stp[r]->gpu_moe_tables_bound &&
                        (li_s < stp[r]->d_expert_ptrs.size()) &&
                        (stp[r]->d_expert_ptrs[li_s] != nullptr);
          const uint8_t l_nt = (li_s < stp[r]->layer_num_tiers.size()) ? stp[r]->layer_num_tiers[li_s] : 0u;
          if (l_nt >= 1u && li_s < stp[r]->layer_tier_dtypes.size()) {
            if (is_vtq_dtype(stp[r]->layer_tier_dtypes[li_s][0])) s_has_vtq_tier = true;
            if (l_nt >= 2u && is_vtq_dtype(stp[r]->layer_tier_dtypes[li_s][1])) s_has_vtq_tier = true;
          } else if (is_vtq_dtype(stp[r]->uniform_vram_dtype)) {
            s_has_vtq_tier = true;
          }
          s_combined_s3_gen = (s_combined_s3_gen * 1315423911ULL) ^
                              (stp[r]->expert_pool.s3_generation() + 0x9e3779b97f4a7c15ULL);
        }
        if (s_combined_s3_gen == 0ULL) s_combined_s3_gen = 1ULL;
        const bool router_w_unmod = (eff_router_w == stp[0]->h_router_w_pin) && (cfg_.route_tau <= 0.0f) && !b9_chunk_active;
        const bool cold_handled = !any_decode_gpu_cold && ((scanned_cold_exps == 0) || early_cpu_launched);
        if (ds41_is_split_moe_graph_eligible(cuda_graph_enabled_, split_graphs_enabled_, TP_N, ep_aux_mode_,
                                             seqlen, cfg_.collect_imatrix, do_decp || do_pfp,
                                             s_tables_ok, defer_gpu_cold_layer, router_w_unmod, cold_handled,
                                             s_has_vtq_tier, kern::vtq_prefill_f16_enabled(),
                                             kern::vtq_cublas_min_nt(), cfg_.strict_lossless)) {
          StageGpu::SplitMoeGraphKey skey{};
          skey.layer_idx = layer_idx;
          skey.seqlen = seqlen;
          skey.buf_idx = static_cast<uint8_t>(buf);

          StageGpu::SplitMoeGraphEntry* sent[4] = {nullptr, nullptr, nullptr, nullptr};
          bool s_ok = true;
          for (int r = 0; r < 4; ++r) {
            auto& vec = stp[r]->split_moe_graphs;
            for (auto& e : vec) {
              if (e.key == skey) { sent[r] = &e; break; }
            }
            if (sent[r] == nullptr && vec.size() < 96) {
              vec.push_back(StageGpu::SplitMoeGraphEntry{});
              sent[r] = &vec.back();
              sent[r]->key = skey;
            }
            if (sent[r] == nullptr || sent[r]->failed) { s_ok = false; break; }
          }
          const uint64_t cur_s_scr_gen = compute_tp4_scratch_gen();
          if (s_ok && sent[0]->exec != nullptr) {
            bool inv_s3 = false;
            bool inv_scr = false;
            for (int r = 0; r < 4; ++r) {
              if (sent[r]->s3_gen != s_combined_s3_gen) inv_s3 = true;
              if (ds41_graph_needs_scratch_invalidation(sent[r]->scratch_gen, cur_s_scr_gen)) inv_scr = true;
            }
            if (inv_s3 || inv_scr) {
              for (int r = 0; r < 4; ++r) {
                cudaSetDevice(stp[r]->dev);
                if (stp[r]->stream) (void)cudaStreamSynchronize(stp[r]->stream);
                if (sent[r]->exec != nullptr) {
                  cudaGraphExecDestroy(sent[r]->exec);
                  sent[r]->exec = nullptr;
                }
                sent[r]->s3_gen = 0ULL;
                sent[r]->scratch_gen = 0ULL;
                if (inv_scr) sent[r]->warmed = false;
              }
            }
          }
          if (s_ok) {
            auto emit_split_moe_rank = [&](int r) -> cudaError_t {
              auto& st = *stp[r];
              cudaStream_t sm = st.stream;
              const uint8_t l_nt = (li_s < st.layer_num_tiers.size()) ? st.layer_num_tiers[li_s] : 0u;
              bool moe_ok = false;
              if (l_nt == 2u && li_s < st.d_expert_tiers.size() && st.d_expert_tiers[li_s] != nullptr) {
                moe_ok = kern::launch_dspark_moe_gpu_mixed_sm70(
                    st.d_x, stp[0]->d_router_idx, stp[0]->d_router_w,
                    st.d_expert_ptrs[li_s], st.d_expert_tiers[li_s],
                    Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok,
                    st.layer_tier_dtypes[li_s][0], st.layer_tier_dtypes[li_s][1],
                    st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                    static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                    Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
              } else {
                const DType l_dt = (li_s < st.layer_tier_dtypes.size()) ? st.layer_tier_dtypes[li_s][0] : st.uniform_vram_dtype;
                moe_ok = kern::launch_dspark_moe_gpu_sm70(
                    st.d_x, stp[0]->d_router_idx, stp[0]->d_router_w, st.d_expert_ptrs[li_s],
                    Config::kNumRoutedExperts, seqlen, Config::kNumExpertsPerTok, l_dt,
                    st.d_y_accum_buf[buf], st.d_gpu_scratch_inter,
                    static_cast<kern::HotExpertTask*>(st.d_gpu_tasks), st.d_gpu_tok_ids, st.d_gpu_tok_wts,
                    Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, sm, cfg_.strict_lossless);
              }
              const cudaError_t lce = cudaGetLastError();
              if (!moe_ok) return (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
              return lce;
            };
            if (!sent[0]->warmed) {
              clear_tp_phase_ce();
              run_ranks([&](int r) {
                rec_tp_ce(r, emit_split_moe_rank(r));
                if (tp_phase_ce[r] == cudaSuccess && !use_ll8 && r != 0) {
                  rec_tp_ce(r, cudaEventRecord(stp[r]->ffn_ready_ev[buf], stp[r]->stream));
                }
                rec_tp_ce(r, cudaGetLastError());
              });
              for (int r = 0; r < 4; ++r) {
                if (tp_phase_ce[r] != cudaSuccess) {
                  return abort_layer(std::string("CUDA Split Graph 2A MoE warm failed on L") + std::to_string(l) +
                                     " rank " + std::to_string(r) + ": " + cudaGetErrorString(tp_phase_ce[r]));
                }
              }
              for (int r = 0; r < 4; ++r) sent[r]->warmed = true;
              if (do_mprof) ++mp_c->graph_misses;
              ran_split_moe_graph = true;
            } else {
              if (sent[0]->exec == nullptr) {
                const uint64_t pre_cap_gen = compute_tp4_scratch_gen();
                bool cap_ok = true;
                cudaGraph_t cap_g[4] = {nullptr, nullptr, nullptr, nullptr};
                for (int r = 0; r < 4; ++r) {
                  auto& st = *stp[r];
                  cudaSetDevice(st.dev);
                  cudaStreamSynchronize(st.stream);
                  if (cudaStreamBeginCapture(st.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    (void)cudaGetLastError();
                    cap_ok = false;
                    break;
                  }
                  const cudaError_t ok_m = emit_split_moe_rank(r);
                  const cudaError_t ece = cudaStreamEndCapture(st.stream, &cap_g[r]);
                  if (ok_m != cudaSuccess || ece != cudaSuccess || cap_g[r] == nullptr) {
                    (void)cudaGetLastError();
                    cap_ok = false;
                    break;
                  }
                }
                const uint64_t post_cap_gen = compute_tp4_scratch_gen();
                if (cap_ok && post_cap_gen != pre_cap_gen) cap_ok = false;
                if (cap_ok) {
                  for (int r = 0; r < 4; ++r) {
                    cudaSetDevice(stp[r]->dev);
                    const cudaError_t ice = cudaGraphInstantiate(&sent[r]->exec, cap_g[r], nullptr, nullptr, 0);
                    if (ice != cudaSuccess || sent[r]->exec == nullptr) {
                      (void)cudaGetLastError();
                      cap_ok = false;
                      break;
                    }
                    sent[r]->s3_gen = s_combined_s3_gen;
                    sent[r]->scratch_gen = post_cap_gen;
                  }
                }
                for (int r = 0; r < 4; ++r) {
                  if (cap_g[r] != nullptr) {
                    cudaSetDevice(stp[r]->dev);
                    cudaGraphDestroy(cap_g[r]);
                  }
                }
                if (!cap_ok) {
                  for (int r = 0; r < 4; ++r) {
                    if (sent[r]->exec != nullptr) {
                      cudaSetDevice(stp[r]->dev);
                      cudaGraphExecDestroy(sent[r]->exec);
                      sent[r]->exec = nullptr;
                    }
                    sent[r]->s3_gen = 0ULL;
                    sent[r]->scratch_gen = 0ULL;
                    sent[r]->failed = true;
                  }
                }
              }
              if (sent[0]->exec != nullptr) {
                clear_tp_phase_ce();
                run_ranks([&](int r) {
                  auto& st = *stp[r];
                  rec_tp_ce(r, cudaGraphLaunch(sent[r]->exec, st.stream));
                  if (tp_phase_ce[r] == cudaSuccess && !use_ll8 && r != 0) {
                    rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], st.stream));
                  }
                  rec_tp_ce(r, cudaGetLastError());
                });
                for (int r = 0; r < 4; ++r) {
                  if (tp_phase_ce[r] != cudaSuccess) {
                    return abort_layer(std::string("CUDA Split Graph 2A MoE launch failed on L") + std::to_string(l) +
                                       " rank " + std::to_string(r) + ": " + cudaGetErrorString(tp_phase_ce[r]));
                  }
                }
                if (do_mprof) ++mp_c->graph_hits;
                ran_split_moe_graph = true;
              }
            }
          }
        }
      }
    }
    if (!ran_split_moe_graph) {
      clear_tp_phase_ce();
      run_ranks([&](int r) {
        auto& st = *stp[r];
        double* d_imp_mid_ptr = (cfg_.collect_imatrix && st.d_imp_mid != nullptr)
                                    ? (st.d_imp_mid + static_cast<size_t>(layer_idx) * Config::kMoeInterDim)
                                    : nullptr;
        st.expert_pool.dispatch_layer_moe(l, st.d_x, stp[0]->h_router_idx_pin, eff_router_w,
                                          seqlen, Config::kNumExpertsPerTok, st.d_y_accum_buf[buf], st.stream,
                                          nullptr, &rank_cold[r], d_imp_mid_ptr, nullptr,
                                          defer_gpu_cold_layer, dyn_cpu_nt,
                                          early_cpu_launched, decode_steal_expert[r]);
        if (!use_ll8 && !defer_gpu_cold_layer && r != 0) rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], st.stream));
        rec_tp_ce(r, cudaGetLastError());
      });
      for (int r = 0; r < TP_N; ++r) {
        if (stp[r]->expert_pool.has_error()) {
          return abort_layer(stp[r]->expert_pool.last_error_msg());
        }
        if (tp_phase_ce[r] != cudaSuccess) {
          return abort_layer(std::string("CUDA TP MoE dispatch failed on L") + std::to_string(l) +
                             " rank " + std::to_string(r) + ": " + cudaGetErrorString(tp_phase_ce[r]));
        }
      }
    }
    if constexpr (TP_N == 4) {
      if (ep_aux_mode_ && ep_any_used_ring) ++aux_ring_slot_;
    }
    if (do_decp || do_mprof) {
      const auto dt_nv1 = sync_all_ranks();
      if (do_decp) dec_prof_.moe_nv_ms += prof_ms(dt_nv0, dt_nv1);
      if (do_mprof) mp_c->vram_moe_us += mp_us(dt_nv0, dt_nv1);
    }
    if (!early_cpu_launched) {
      all_cpu_cold_ptr->clear();
      for (int r = 0; r < TP_N; ++r) {
        for (auto& g : rank_cold[r]) all_cpu_cold_ptr->push_back(std::move(g));
      }
      pfp_n_cpu_cold = static_cast<int>(all_cpu_cold_ptr->size());
    }

    bool have_extra_host = false;
    auto run_aux_host_work = [&](std::string* work_err) -> bool {
      if constexpr (TP_N == 4) {
        if (any_local_aux_host) {
          const auto dt_la0 = (do_decp || do_mprof) ? std::chrono::steady_clock::now() : pt_sh;
          for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
            auto& aux = *local_aux_gpus_[a];
            if (!aux.active_this_layer) continue;
            if (aux.ring_used_this_layer && aux.ring_p2p_y_this_layer) continue;
            if (use_aux_p2p_m && aux.p2p_to_st0) continue;
            cudaSetDevice(aux.dev);
            const cudaError_t lce = cudaEventSynchronize(aux.done_ev);
            if (lce != cudaSuccess) {
              if (work_err) {
                *work_err = std::string("Local Aux GPU ") + std::to_string(aux.dev) + " sync failed on L" +
                            std::to_string(l) + ": " + cudaGetErrorString(lce);
              }
              return false;
            }
            if (!have_extra_host) {
              std::memcpy(stp[0]->y_cold_pin_tp, aux.h_y_pin, y_bytes);
              have_extra_host = true;
            } else {
              vec_add_f32_avx2(stp[0]->y_cold_pin_tp, aux.h_y_pin, y_elems);
            }
          }
          if (do_decp) dec_prof_.local_aux_ms += prof_ms(dt_la0, std::chrono::steady_clock::now());
          if (do_mprof) mp_c->local_aux_p2p_us += mp_us(dt_la0, mp_now());
        }
        if (any_remote) {
          const auto dt_ra0 = (do_decp || do_mprof) ? std::chrono::steady_clock::now() : pt_sh;
          remote_waited = true;
          if (!remote_aux_ || !remote_aux_->is_ready()) {
            if (work_err) *work_err = "Remote EP-Aux worker became unavailable on L" + std::to_string(l);
            return false;
          }
          std::string rerr;
          if (!remote_aux_->wait_and_accumulate(stp[0]->y_cold_pin_tp, y_elems, have_extra_host, &rerr)) {
            std::fprintf(stderr, "[ds41-remote-aux] ERROR on L%d: %s\n", l, rerr.c_str());
            if (work_err) *work_err = "Remote EP-Aux RPC failed on L" + std::to_string(l) + ": " + rerr;
            return false;
          }
          have_extra_host = true;
          if (do_decp) dec_prof_.remote_aux_ms += prof_ms(dt_ra0, std::chrono::steady_clock::now());
          if (do_mprof) {
            const RemoteAuxRpcTiming rt = remote_aux_->last_rpc_timing();
            mp_c->remote_aux_rdma_send_us += rt.send_us;
            mp_c->remote_aux_rdma_wait_us += rt.wait_us;
            mp_c->remote_aux_worker_us += rt.worker_us;
          }
        }
      } else {
        (void)work_err;
      }
      return true;
    };
    auto run_host_cold_and_aux_work = [&](std::string* work_err) -> bool {
      if (!all_cpu_cold_ptr->empty()) {
        if (!ensure_x_d2h(work_err)) return false;
        if (!run_cpu_cold_only(work_err)) return false;
        have_extra_host = true;
        if (do_decp) dec_prof_.cpu_cold_ms += early_cpu_ms;
        if (do_mprof) mp_c->cpu_cold_avx2_us += early_cpu_ms * 1000.0;
      }
      return run_aux_host_work(work_err);
    };

    const bool need_host_work = (pfp_n_cpu_cold > 0) || any_local_aux_host || any_remote;
    if (need_host_work && !early_cpu_launched) {
      std::string yerr;
      if (!ensure_y_cold_pin_free(&yerr)) return abort_layer(yerr);
    }

    bool host_ok = true;
    std::string host_err;
    if (early_cpu_launched) {
      if (defer_gpu_cold_layer) {
        bool any_gpu_cold = false;
        for (int r = 0; r < TP_N; ++r) {
          if (stp[r]->expert_pool.has_deferred_gpu_cold()) { any_gpu_cold = true; break; }
        }
        if (any_gpu_cold) {
          clear_tp_phase_ce();
          run_ranks([&](int r) {
            auto& st = *stp[r];
            st.expert_pool.run_deferred_gpu_cold();
            if (!use_ll8 && r != 0) rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], st.stream));
            rec_tp_ce(r, cudaGetLastError());
          });
        } else if (!use_ll8) {
          clear_tp_phase_ce();
          for (int r = 1; r < TP_N; ++r) {
            rec_tp_ce(r, cudaSetDevice(stp[r]->dev));
            if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(stp[r]->ffn_ready_ev[buf], stp[r]->stream));
          }
        } else {
          clear_tp_phase_ce();
        }
      }
      host_ok = cpu_dispatch_->wait(&host_err);
      early_cpu_in_flight = false;
      if (host_ok) {
        have_extra_host = true;
        if (do_decp) dec_prof_.cpu_cold_ms += early_cpu_ms;
        if (do_mprof) mp_c->cpu_cold_avx2_us += early_cpu_ms * 1000.0;
        if (any_local_aux_host || any_remote) {
          if (do_pfp) {
            cpu_dispatch_->launch(run_aux_host_work);
            early_cpu_in_flight = true;
            pt_moe_gpu = pfp_sync();
            host_ok = cpu_dispatch_->wait(&host_err);
            early_cpu_in_flight = false;
          } else {
            host_ok = run_aux_host_work(&host_err);
          }
        } else {
          pt_moe_gpu = pfp_sync();
        }
      } else {
        pt_moe_gpu = pfp_sync();
      }
    } else if (defer_gpu_cold_layer) {
      bool any_gpu_cold = false;
      for (int r = 0; r < TP_N; ++r) {
        if (stp[r]->expert_pool.has_deferred_gpu_cold()) { any_gpu_cold = true; break; }
      }
      // Wave G: Overlap host cold + RemoteAux + LocalAux asynchronously behind NVLink4 hot MoE
      // AND deferred GPU cold EVEN WHEN `any_gpu_cold == false`!
      const bool async_host = need_host_work && (any_gpu_cold || do_pfp || !use_ll8);
      if (async_host) {
        if (!cpu_dispatch_) cpu_dispatch_ = std::make_unique<CpuDispatchThread>();
        cpu_dispatch_->launch(run_host_cold_and_aux_work);
        early_cpu_in_flight = true;
      }
      if (any_gpu_cold) {
        clear_tp_phase_ce();
        run_ranks([&](int r) {
          auto& st = *stp[r];
          st.expert_pool.run_deferred_gpu_cold();
          if (!use_ll8 && r != 0) rec_tp_ce(r, cudaEventRecord(st.ffn_ready_ev[buf], st.stream));
          rec_tp_ce(r, cudaGetLastError());
        });
      } else if (!use_ll8) {
        clear_tp_phase_ce();
        for (int r = 1; r < TP_N; ++r) {
          rec_tp_ce(r, cudaSetDevice(stp[r]->dev));
          if (tp_phase_ce[r] == cudaSuccess) rec_tp_ce(r, cudaEventRecord(stp[r]->ffn_ready_ev[buf], stp[r]->stream));
        }
      } else {
        clear_tp_phase_ce();
      }
      pt_moe_gpu = pfp_sync();
      if (async_host) {
        host_ok = cpu_dispatch_->wait(&host_err);
        early_cpu_in_flight = false;
      } else if (need_host_work) {
        host_ok = run_host_cold_and_aux_work(&host_err);
      }
    } else {
      if (need_host_work && do_pfp) {
        if (!cpu_dispatch_) cpu_dispatch_ = std::make_unique<CpuDispatchThread>();
        cpu_dispatch_->launch(run_host_cold_and_aux_work);
        early_cpu_in_flight = true;
        pt_moe_gpu = pfp_sync();
        host_ok = cpu_dispatch_->wait(&host_err);
        early_cpu_in_flight = false;
      } else {
        if (need_host_work) host_ok = run_host_cold_and_aux_work(&host_err);
        pt_moe_gpu = pfp_sync();
      }
    }
    // Codex R2 P0-01 + R13 P0-1: ALWAYS check deferred GPU cold & worker CUDA errors after join!
    for (int r = 0; r < TP_N; ++r) {
      if (stp[r]->expert_pool.has_error()) {
        return abort_layer(stp[r]->expert_pool.last_error_msg());
      }
      if (tp_phase_ce[r] != cudaSuccess) {
        return abort_layer(std::string("CUDA TP deferred GPU cold / event record failed on L") + std::to_string(l) +
                           " rank " + std::to_string(r) + ": " + cudaGetErrorString(tp_phase_ce[r]));
      }
    }
    if (!host_ok) {
      return abort_layer(host_err.empty() ? ("Host MoE/RemoteAux execution failed on L" + std::to_string(l)) : host_err);
    }

    // Wave B.3: 4-slot Direct-PUSH Local Aux ring (folded straight into LL16/LL128/LL8 FFN AR!) & prefill P2P accumulate
    if constexpr (TP_N == 4) {
      if (any_local_aux_p2p) {
        const auto mp_la0 = do_mprof ? mp_now() : std::chrono::steady_clock::time_point{};
        auto& st0 = *stp[0];
        cudaError_t pce = cudaSetDevice(st0.dev);
        for (size_t a = 0; a < local_aux_gpus_.size() && pce == cudaSuccess; ++a) {
          auto& aux = *local_aux_gpus_[a];
          if (!aux.active_this_layer) continue;
          if (aux.ring_used_this_layer && aux.ring_p2p_y_this_layer) {
            const int rslot = aux.ring_active_slot;
            pce = cudaStreamWaitEvent(st0.stream, aux.ring_done_ev[rslot], 0);
            if (pce != cudaSuccess) break;
            const float* src_ptr = (use_aux_p2p_m && aux.p2p_to_st0 && st0.d_aux_recv_ring[a][rslot] != nullptr)
                                       ? st0.d_aux_recv_ring[a][rslot]
                                       : aux.d_y_map_st0[rslot];
            if (use_ll8 && extra_aux_ptrs.n < 5) {
              extra_aux_ptrs.p[extra_aux_ptrs.n++] = src_ptr;
              if (active_ring_aux_cnt < kMaxLocalAuxFold) {
                active_ring_aux_idx[active_ring_aux_cnt] = static_cast<int>(a);
                active_ring_aux_slot[active_ring_aux_cnt] = rslot;
                ++active_ring_aux_cnt;
              }
            } else {
              kern::launch_vec_add_f32(st0.d_y_accum_buf[buf], src_ptr, seqlen * Config::kDim, st0.stream);
              pce = cudaEventRecord(st0.aux_recv_free_ev[a][rslot], st0.stream);
              if (pce == cudaSuccess) st0.aux_recv_in_use[a][rslot] = true;
            }
            continue;
          }
          if (!(use_aux_p2p_m && aux.p2p_to_st0)) continue;
          pce = cudaStreamWaitEvent(st0.stream, aux.done_ev, 0);
          if (pce != cudaSuccess) break;
          kern::launch_vec_add_f32(st0.d_y_accum_buf[buf], aux.d_y, seqlen * Config::kDim, st0.stream);
          if (aux.p2p_read_ev != nullptr) {
            pce = cudaEventRecord(aux.p2p_read_ev, st0.stream);
            if (pce == cudaSuccess) aux.p2p_read_pending = true;
          }
        }
        const cudaError_t lce = cudaGetLastError();
        if (pce == cudaSuccess) pce = lce;
        if (pce != cudaSuccess) {
          return abort_layer(std::string("CUDA LocalAux P2P accumulate failed on L") + std::to_string(l) +
                             ": " + cudaGetErrorString(pce));
        }
        if (do_mprof) {
          const cudaError_t sce = cudaStreamSynchronize(st0.stream);
          if (sce != cudaSuccess) {
            return abort_layer(std::string("CUDA LocalAux P2P profile sync failed on L") + std::to_string(l) +
                               ": " + cudaGetErrorString(sce));
          }
          mp_c->local_aux_p2p_us += mp_us(mp_la0, mp_now());
        }
      }
    }

    if (have_extra_host) {
      auto& st0 = *stp[0];
      cudaError_t hce = cudaSetDevice(st0.dev);
      static const bool use_fused_cold_ar = []() {
        if (const char* e = std::getenv("VXDS_FUSED_COLD_AR")) return std::atoi(e) != 0;
        return true;
      }();
      if (hce == cudaSuccess) {
        hce = cudaMemcpyAsync(st0.y_cold_dev_tp[buf], st0.y_cold_pin_tp, y_bytes, cudaMemcpyHostToDevice, st0.stream);
      }
      if (hce == cudaSuccess) {
        hce = cudaEventRecord(st0.y_cold_h2d_ev, st0.stream);
        if (hce == cudaSuccess) st0.y_cold_h2d_pending = true;
      }
      if (hce == cudaSuccess) {
        if (use_fused_cold_ar) {
          extra_cold = st0.y_cold_dev_tp[buf];
        } else {
          kern::launch_vec_add_f32(st0.d_y_accum_buf[buf], st0.y_cold_dev_tp[buf], seqlen * Config::kDim, st0.stream);
        }
      }
      const cudaError_t lce = cudaGetLastError();
      if (hce == cudaSuccess) hce = lce;
      if (hce != cudaSuccess) {
        return abort_layer(std::string("CUDA host cold H2D failed on L") + std::to_string(l) +
                           ": " + cudaGetErrorString(hce));
      }
    }
    pt_moe_cpu = pfp_sync();

    {
      cudaError_t fce = cudaSetDevice(stp[0]->dev);
      // Guarantee `d2h_stream` has finished reading `st0.d_x` before subsequent layers/lm_head can overwrite it.
      if (fce == cudaSuccess && x_d2h_launched && !x_d2h_synced && stp[0]->d2h_stream != nullptr) {
        fce = cudaStreamWaitEvent(stp[0]->stream, stp[0]->x_d2h_ev, 0);
      }
      if (fce == cudaSuccess && !use_ll8) fce = cudaEventRecord(stp[0]->ffn_ready_ev[buf], stp[0]->stream);
      const cudaError_t lce = cudaGetLastError();
      if (fce == cudaSuccess) fce = lce;
      if (fce != cudaSuccess) {
        return abort_layer(std::string("CUDA rank0 pre-AR2 event sync failed on L") + std::to_string(l) +
                           ": " + cudaGetErrorString(fce));
      }
    }
  }

  const auto dt_ar2_0 = (do_decp || do_mprof) ? std::chrono::steady_clock::now() : pt_sh;
  // Extreme Squeeze Pillar 3: Split Graph 2B (Fused Extra-Aux + Dual-u64 LL16/LL128/LL8 AR2 + mHC Post),
  // keyed by `(layer_idx, seqlen, coll_mode, have_extra_host, aux_ptrs, h4_ptr)`. Preserves ALL Codex R13/R14/R15
  // error-capture, wrap-reset, collective-gate, aux_recv_free_ev, and deferred pointer-swap invariants!
  bool ran_ar2_graph = false;
  if constexpr (TP_N == 4) {
    if (ds41_is_ar2_graph_eligible(cuda_graph_enabled_, split_graphs_enabled_, TP_N, use_ll8, seqlen,
                                   do_decp || do_pfp,
                                   (h_coll_gate_ != nullptr) && (d_coll_gate_[0] != nullptr),
                                   extra_aux_ptrs.n, kMaxLocalAuxFold) &&
        (stp[0]->d_graph_args != nullptr) && (stp[0]->h_graph_args_ring != nullptr)) {
      StageGpu::Ar2GraphKey akey{};
      akey.layer_idx = layer_idx;
      akey.seqlen = seqlen;
      akey.buf_idx = static_cast<uint8_t>(buf);
      akey.coll_mode = static_cast<uint8_t>(collective_mode_);
      akey.have_extra_host = (extra_cold != nullptr) ? 1u : 0u;
      akey.n_aux = static_cast<uint8_t>(extra_aux_ptrs.n);
      akey.h4_ptr = reinterpret_cast<uintptr_t>(stp[0]->d_h4);
      akey.extra_cold_ptr = reinterpret_cast<uintptr_t>(extra_cold);
      for (int k = 0; k < extra_aux_ptrs.n && k < 4; ++k) {
        akey.aux_ptrs[k] = reinterpret_cast<uintptr_t>(extra_aux_ptrs.p[k]);
      }

      StageGpu::Ar2GraphEntry* aent[4] = {nullptr, nullptr, nullptr, nullptr};
      bool a_ok = true;
      for (int r = 0; r < 4; ++r) {
        auto& vec = stp[r]->ar2_graphs;
        for (auto& e : vec) {
          if (e.key == akey) { aent[r] = &e; break; }
        }
        if (aent[r] == nullptr && vec.size() < 128) {
          vec.push_back(StageGpu::Ar2GraphEntry{});
          aent[r] = &vec.back();
          aent[r]->key = akey;
        }
        if (aent[r] == nullptr || aent[r]->failed) { a_ok = false; break; }
      }

      if (a_ok) {
        if (!aent[0]->warmed) {
          for (int r = 0; r < 4; ++r) aent[r]->warmed = true;
          if (do_mprof) ++mp_c->graph_misses;
        } else {
          if (aent[0]->exec == nullptr) {
            bool cap_ok = true;
            cudaGraph_t cap_g[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int r = 0; r < 4; ++r) {
              auto& st = *stp[r];
              cudaSetDevice(st.dev);
              cudaStreamSynchronize(st.stream);
              if (cudaStreamBeginCapture(st.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                (void)cudaGetLastError();
                cap_ok = false;
                break;
              }
              const kern::BackboneLayerGraphArgs* d_ga = st.d_graph_args;
              if (ll128_enabled_) {
                kern::launch_ll128_allreduce_f32_4_mhc_post_devflag(
                    r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                    /*use_bf16=*/true, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, st.stream,
                    (r == 0) ? extra_cold : nullptr, (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                    d_coll_gate_[r], &d_ga->coll_gen);
              } else if (ll16_enabled_) {
                kern::launch_ll16_allreduce_f32_4_mhc_post_devflag(
                    r, st.d_y_accum_buf[buf], peer_ll128, &d_ga->ll_ffn_flag, 0u,
                    st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, st.stream,
                    (r == 0) ? extra_cold : nullptr, (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                    d_coll_gate_[r], &d_ga->coll_gen);
              } else {
                kern::launch_ll8_allreduce_f32_4_mhc_post_devflag(
                    r, st.d_y_accum_buf[buf], peer_ll8, &d_ga->ll_ffn_flag, 0u,
                    st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, st.stream,
                    (r == 0) ? extra_cold : nullptr, (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                    d_coll_gate_[r], &d_ga->coll_gen);
              }
              const cudaError_t kce = cudaGetLastError();
              const cudaError_t ece = cudaStreamEndCapture(st.stream, &cap_g[r]);
              if (kce != cudaSuccess || ece != cudaSuccess || cap_g[r] == nullptr) {
                (void)cudaGetLastError();
                cap_ok = false;
                break;
              }
            }
            if (cap_ok) {
              for (int r = 0; r < 4; ++r) {
                cudaSetDevice(stp[r]->dev);
                const cudaError_t ice = cudaGraphInstantiate(&aent[r]->exec, cap_g[r], nullptr, nullptr, 0);
                if (ice != cudaSuccess || aent[r]->exec == nullptr) {
                  (void)cudaGetLastError();
                  cap_ok = false;
                  break;
                }
              }
            }
            for (int r = 0; r < 4; ++r) {
              if (cap_g[r] != nullptr) {
                cudaSetDevice(stp[r]->dev);
                cudaGraphDestroy(cap_g[r]);
              }
            }
            if (!cap_ok) {
              for (int r = 0; r < 4; ++r) {
                if (aent[r]->exec != nullptr) {
                  cudaSetDevice(stp[r]->dev);
                  cudaGraphExecDestroy(aent[r]->exec);
                  aent[r]->exec = nullptr;
                }
                aent[r]->failed = true;
              }
            }
          }
          if (aent[0]->exec != nullptr) {
            uint32_t ll8_ffn_flag_cand = 0u;
            const cudaError_t lwce = prepare_ll8_wrap(&ll8_ffn_flag_cand);
            if (lwce != cudaSuccess) {
              return abort_layer(std::string("Split Graph 2B LL8 wrap reset failed on L") +
                                 std::to_string(l) + ": " + cudaGetErrorString(lwce));
            }
            uint32_t ar2_coll_gen_cand = 0u;
            const cudaError_t gwce = prepare_coll_gate_wrap(&ar2_coll_gen_cand);
            if (gwce != cudaSuccess) {
              return abort_layer(std::string("Split Graph 2B gate wrap reset failed on L") +
                                 std::to_string(l) + ": " + cudaGetErrorString(gwce));
            }
            cudaError_t prep_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            auto rec_prep_ce = [&](int r, cudaError_t ce) {
              if (ce != cudaSuccess && prep_ce[r] == cudaSuccess) prep_ce[r] = ce;
            };
            run_ranks([&](int r) {
              auto& st = *stp[r];
              if (!pre_moe_ran_graph) rec_prep_ce(r, cudaStreamWaitEvent(st.stream, st.mhc_ready_ev, 0));
              if (prep_ce[r] == cudaSuccess) {
                rec_prep_ce(r, copy_zc_ffn_flag_async(st, ll8_ffn_flag_cand, ar2_coll_gen_cand));
              }
              rec_prep_ce(r, cudaGetLastError());
            });
            int prep_codes[4] = {static_cast<int>(prep_ce[0]), static_cast<int>(prep_ce[1]),
                                 static_cast<int>(prep_ce[2]), static_cast<int>(prep_ce[3])};
            int fail_r = -1;
            if (!ds41_all_ranks_ok(prep_codes, 4, &fail_r)) {
              return abort_layer(std::string("Split Graph 2B prep/flag H2D failed on L") + std::to_string(l) +
                                 " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(prep_ce[fail_r]));
            }
            uint32_t ll8_ffn_flag_g = 0u;
            int ll8_ffn_slot_g = 0;
            const cudaError_t awce = advance_ll8(&ll8_ffn_flag_g, &ll8_ffn_slot_g);
            if (awce != cudaSuccess) {
              return abort_layer(std::string("Split Graph 2B LL8 advance failed on L") +
                                 std::to_string(l) + ": " + cudaGetErrorString(awce));
            }
            (void)ll8_ffn_flag_g;
            (void)ll8_ffn_slot_g;
            uint32_t ar2_coll_gen_g = 0u;
            const cudaError_t ngce = next_coll_gen(&ar2_coll_gen_g);
            if (ngce != cudaSuccess) {
              return abort_layer(std::string("Split Graph 2B gate advance failed on L") +
                                 std::to_string(l) + ": " + cudaGetErrorString(ngce));
            }
            cudaError_t launch_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
            {
              Tp4CollGateScope gate_guard(stp, true);
              run_ranks([&](int r) {
                cudaError_t ce = cudaGraphLaunch(aent[r]->exec, stp[r]->stream);
                const cudaError_t lce = cudaGetLastError();
                if (ce == cudaSuccess) ce = lce;
                launch_ce[r] = ce;
              });
              int launch_codes[4] = {static_cast<int>(launch_ce[0]), static_cast<int>(launch_ce[1]),
                                     static_cast<int>(launch_ce[2]), static_cast<int>(launch_ce[3])};
              if (!ds41_coll_gate_resolve_launch(h_coll_gate_, ar2_coll_gen_g, launch_codes, 4, &fail_r)) {
                coll_launch_aborted_ = true;
                for (int r = 0; r < 4; ++r) {
                  if (launch_ce[r] != cudaSuccess) {
                    cudaSetDevice(stp[r]->dev);
                    (void)cudaGetLastError();
                  }
                }
                return abort_layer(std::string("Split Graph 2B AR2 launch failed on L") + std::to_string(l) +
                                       " rank " + std::to_string(fail_r) + ": " + cudaGetErrorString(launch_ce[fail_r]),
                                   /*skip_rank_sync=*/true);
              }
            }
            if (active_ring_aux_cnt > 0) {
              cudaError_t rfree_ce = cudaSetDevice(stp[0]->dev);
              for (int k = 0; k < active_ring_aux_cnt && rfree_ce == cudaSuccess; ++k) {
                const int ai = active_ring_aux_idx[k];
                const int rs = active_ring_aux_slot[k];
                rfree_ce = cudaEventRecord(stp[0]->aux_recv_free_ev[ai][rs], stp[0]->stream);
                if (rfree_ce == cudaSuccess) stp[0]->aux_recv_in_use[ai][rs] = true;
              }
              const cudaError_t rlce = cudaGetLastError();
              if (rfree_ce == cudaSuccess) rfree_ce = rlce;
              if (rfree_ce != cudaSuccess) {
                return abort_layer(std::string("Split Graph 2B aux_recv_free_ev record failed on L") +
                                   std::to_string(l) + ": " + cudaGetErrorString(rfree_ce));
              }
            }
            for (int r = 0; r < 4; ++r) {
              std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
              std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
            }
            ar_ffn[buf] = false;
            if (do_mprof) ++mp_c->graph_hits;
            ran_ar2_graph = true;
          }
        }
      }
    }
  }

  if (!ran_ar2_graph) {
    [[maybe_unused]] uint32_t ll8_ffn_flag = 0;
    [[maybe_unused]] int ll8_ffn_slot = 0;
    [[maybe_unused]] uint32_t ar2_coll_gen = 0u;
    if constexpr (TP_N == 4) {
      if (use_ll8) {
        const cudaError_t lwce = advance_ll8(&ll8_ffn_flag, &ll8_ffn_slot);
        if (lwce != cudaSuccess) {
          return abort_layer(std::string("CUDA LL8 AR2 wrap reset failed on L") + std::to_string(l) +
                             ": " + cudaGetErrorString(lwce));
        }
        if (h_coll_gate_ != nullptr) {
          const cudaError_t gwce = next_coll_gen(&ar2_coll_gen);
          if (gwce != cudaSuccess) {
            return abort_layer(std::string("CUDA AR2 gate wrap reset failed on L") + std::to_string(l) +
                               ": " + cudaGetErrorString(gwce));
          }
        }
      }
    }

    cudaError_t ar2_launch_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
    auto rec_ar2_ce = [&](int r, cudaError_t ce) {
      if (ce != cudaSuccess && ar2_launch_ce[r] == cudaSuccess) ar2_launch_ce[r] = ce;
    };
    {
      Tp4CollGateScope gate_guard(stp, (TP_N == 4) && use_ll8 && h_coll_gate_ != nullptr);
      run_ranks([&](int r) {
        auto& st = *stp[r];
        cudaStream_t sm = st.stream;
        if (!pre_moe_ran_graph) rec_ar2_ce(r, cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0));
        if (ar2_launch_ce[r] == cudaSuccess) {
          if constexpr (TP_N == 2) {
            for (int k = 0; k < TP_N; ++k) {
              if (k != r && ar2_launch_ce[r] == cudaSuccess) rec_ar2_ce(r, cudaStreamWaitEvent(sm, stp[k]->ffn_ready_ev[buf], 0));
            }
            if (ar2_launch_ce[r] == cudaSuccess) {
              kern::launch_p2p_allreduce_f32_2_mhc_post(stp[0]->d_y_accum_buf[buf], stp[1]->d_y_accum_buf[buf],
                                                        st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                        extra_cold);
              rec_ar2_ce(r, cudaEventRecord(st.ffn_ar_done_ev[buf], sm));
            }
          } else {
            if (use_ll8) {
              if (ll128_enabled_) {
                kern::launch_ll128_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot, ll8_ffn_flag,
                                                            /*use_bf16=*/true, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt,
                                                            seqlen, Config::kDim, sm,
                                                            (r == 0) ? extra_cold : nullptr,
                                                            (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                                                            d_coll_gate_[r], ar2_coll_gen);
              } else if (ll16_enabled_) {
                kern::launch_ll16_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll128, ll8_ffn_slot, ll8_ffn_flag,
                                                           st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                           (r == 0) ? extra_cold : nullptr,
                                                           (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                                                           d_coll_gate_[r], ar2_coll_gen);
              } else {
                kern::launch_ll8_allreduce_f32_4_mhc_post(r, st.d_y_accum_buf[buf], peer_ll8, ll8_ffn_slot, ll8_ffn_flag,
                                                          st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                          (r == 0) ? extra_cold : nullptr,
                                                          (r == 0) ? extra_aux_ptrs : kern::ExtraF32Ptrs{},
                                                          d_coll_gate_[r], ar2_coll_gen);
              }
              rec_ar2_ce(r, cudaGetLastError());
              if (ar2_launch_ce[r] == cudaSuccess && r == 0 && active_ring_aux_cnt > 0) {
                for (int k = 0; k < active_ring_aux_cnt; ++k) {
                  const int ai = active_ring_aux_idx[k];
                  const int rs = active_ring_aux_slot[k];
                  const cudaError_t ece = cudaEventRecord(st.aux_recv_free_ev[ai][rs], sm);
                  rec_ar2_ce(r, ece);
                  if (ece == cudaSuccess) st.aux_recv_in_use[ai][rs] = true;
                }
              }
            } else {
              for (int k = 0; k < TP_N; ++k) {
                if (k != r && ar2_launch_ce[r] == cudaSuccess) rec_ar2_ce(r, cudaStreamWaitEvent(sm, stp[k]->ffn_ready_ev[buf], 0));
              }
              if (ar2_launch_ce[r] == cudaSuccess) {
                kern::launch_p2p_allreduce_f32_4_mhc_post(stp[0]->d_y_accum_buf[buf], stp[1]->d_y_accum_buf[buf],
                                                          stp[2]->d_y_accum_buf[buf], stp[3]->d_y_accum_buf[buf],
                                                          st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, seqlen, Config::kDim, sm,
                                                          extra_cold);
                rec_ar2_ce(r, cudaEventRecord(st.ffn_ar_done_ev[buf], sm));
              }
            }
          }
        }
        rec_ar2_ce(r, cudaGetLastError());
      });
      int ar2_codes[4] = {static_cast<int>(ar2_launch_ce[0]), static_cast<int>(ar2_launch_ce[1]),
                          static_cast<int>(ar2_launch_ce[2]), static_cast<int>(ar2_launch_ce[3])};
      int ar2_fail_r = -1;
      if constexpr (TP_N == 4) {
        if (use_ll8 && h_coll_gate_ != nullptr) {
          if (!ds41_coll_gate_resolve_launch(h_coll_gate_, ar2_coll_gen, ar2_codes, 4, &ar2_fail_r)) {
            coll_launch_aborted_ = true;
            if (err) {
              *err = std::string("CUDA eager FFN AR2 launch failed on L") + std::to_string(l) +
                     " rank " + std::to_string(ar2_fail_r) + ": " + cudaGetErrorString(ar2_launch_ce[ar2_fail_r]);
            }
            return false;
          }
        } else {
          const int first_err = ds41_first_rank_cuda_error(ar2_codes, TP_N, &ar2_fail_r);
          if (first_err != 0) {
            (void)sync_tp_streams_for_retry();
            if (err) {
              *err = std::string("CUDA eager FFN AR2 launch failed on L") + std::to_string(l) +
                     " rank " + std::to_string(ar2_fail_r) + ": " +
                     cudaGetErrorString(static_cast<cudaError_t>(first_err));
            }
            return false;
          }
        }
      } else {
        const int first_err = ds41_first_rank_cuda_error(ar2_codes, TP_N, &ar2_fail_r);
        if (first_err != 0) {
          (void)sync_tp_streams_for_retry();
          if (err) {
            *err = std::string("CUDA eager FFN AR2 launch failed on L") + std::to_string(l) +
                   " rank " + std::to_string(ar2_fail_r) + ": " +
                   cudaGetErrorString(static_cast<cudaError_t>(first_err));
          }
          return false;
        }
      }
    }
    for (int r = 0; r < TP_N; ++r) {
      std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
      std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
    }
    ar_ffn[buf] = !use_ll8;
  }
  if (do_decp || do_mprof) {
    const auto dt_ar2_1 = sync_all_ranks();
    if (do_decp) {
      dec_prof_.ar_ms += prof_ms(dt_ar2_0, dt_ar2_1);
      ++dec_prof_.layers;
    }
    if (do_mprof) {
      mp_c->nvlink_ar_us += mp_us(dt_ar2_0, dt_ar2_1);
      ++mp_c->layers;
    }
  }
  if (do_pfp) {
    const auto pt_end = pfp_sync();
    if (l <= 3 || l == 8 || l == 14 || l == 20 || l == 21 || l == 39) {
      std::fprintf(stderr,
                   "[pf-prof] L%02d (TP%d M=%d cpu_nt=%d): attn=%.1fms sh=%.1fms moe_gpu=%.1fms moe_cpu=%.1fms(n=%d) ar2=%.1fms | tot=%.1fms\n",
                   l, TP_N, seqlen, dyn_cpu_nt, prof_ms(pt0, pt_attn), prof_ms(pt_attn, pt_sh), prof_ms(pt_sh, pt_moe_gpu),
                   prof_ms(pt_moe_gpu, pt_moe_cpu), pfp_n_cpu_cold, prof_ms(pt_moe_cpu, pt_end), prof_ms(pt0, pt_end));
    }
  }
  return true;
}

bool Ds41StagePipeline::run_layer_tpep4(int layer_idx, int seqlen, int start_pos,
                                        const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                                        int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                                        const SpecTree* tree, CedLayerCtx* ced, std::string* err,
                                        bool is_prefill) {
  return run_layer_tpep<4>(tpep_stages_, tpep_pool_.get(), ar_attn_in_flight_, ar_ffn_in_flight_,
                           layer_idx, seqlen, start_pos, img_mask_host, engram_hashes_host,
                           active_kv_slot, active_comp_len, active_topk_k, tree, ced, err, is_prefill);
}


bool Ds41StagePipeline::forward_encoder(const int32_t* token_ids, int seqlen, int start_pos,
                                        const uint8_t* image_mask, const uint16_t* vision_override_f16,
                                        std::vector<uint16_t>* out_x_fp16, std::vector<float>* out_pre_mix,
                                        std::string* err, Csa2Handoff* out_csa2,
                                        std::optional<bool> is_prefill) {
  const bool eff_is_prefill = is_prefill.value_or(seqlen > Config::kMaxSpecWindow);
  if (pipeline_poisoned_) {
    if (err) *err = "forward_encoder: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    return false;
  }
  if ((stages_.empty() && pre_tpep_stages_.empty() && tpep_stages_.empty()) || !embed_host_f16_) {
    if (err) *err = "Encoder pipeline not initialized or missing embed.weight";
    return false;
  }
  if (!token_ids || !out_x_fp16 || !out_pre_mix || seqlen <= 0 || seqlen > cfg_.max_chunk ||
      start_pos < 0 || start_pos + seqlen > cfg_.max_ctx) {
    if (err) {
      *err = "forward_encoder: invalid args (seqlen=" + std::to_string(seqlen) +
             ", start_pos=" + std::to_string(start_pos) +
             ", max_chunk=" + std::to_string(cfg_.max_chunk) +
             ", max_ctx=" + std::to_string(cfg_.max_ctx) + ")";
    }
    return false;
  }

  auto fail_enc = [&](const std::string& msg) -> bool {
    if (engram_prefetched_ && engram_pool_) {
      engram_pool_->wait_layer(1);
      engram_prefetched_ = false;
    }
    if (err) *err = msg;
    if (dspark_ && dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
    if (coll_launch_aborted_ || (dspark_ && dspark_->needs_recovery())) {
      recover_after_partial_launch_failure();
    } else if (!pipeline_poisoned_) {
      reset_kv();
    }
    return false;
  };
  auto check_ce = [&](cudaError_t ce, const char* what) -> bool {
    if (ce != cudaSuccess) {
      return fail_enc(std::string("forward_encoder: ") + what + ": " + cudaGetErrorString(ce));
    }
    return true;
  };

  std::vector<uint8_t> engram_mask;
  const uint8_t* emask_ptr = nullptr;
  if (image_mask != nullptr) {
    engram_mask.resize(static_cast<size_t>(seqlen));
    for (int i = 0; i < seqlen; ++i) engram_mask[static_cast<size_t>(i)] = image_mask[i] ? 0 : 1;
    emask_ptr = engram_mask.data();
  }
  engram_prefetched_ = false;
  if (has_engram_) {
    h_engram_hashes_.resize(static_cast<size_t>(seqlen) * EngramHostRuntime::kNumLayers * EngramHostRuntime::kHashCols);
    engram_host_.compute_hashes(token_ids, seqlen, start_pos, emask_ptr, h_engram_hashes_.data());
    if (engram_pool_ && h_engram_pin_[0] != nullptr && h_engram_pin_[1] != nullptr && seqlen <= h_engram_pin_cap_) {
      engram_pool_->start(&engram_host_, h_engram_hashes_.data(), seqlen, h_engram_pin_[0], h_engram_pin_[1]);
      engram_prefetched_ = true;
    }
  }

  std::vector<uint16_t> h_emb(static_cast<size_t>(seqlen) * Config::kDim);
  for (int i = 0; i < seqlen; ++i) {
    const int32_t tid = token_ids[i];
    if (image_mask && image_mask[i] && vision_override_f16) {
      std::memcpy(h_emb.data() + static_cast<size_t>(i) * Config::kDim,
                  vision_override_f16 + static_cast<size_t>(i) * Config::kDim,
                  Config::kDim * sizeof(uint16_t));
    } else {
      if (tid < 0 || tid >= Config::kVocabSize) {
        return fail_enc("forward_encoder: token_id out of range: " + std::to_string(tid));
      }
      std::memcpy(h_emb.data() + static_cast<size_t>(i) * Config::kDim,
                  embed_host_f16_ + static_cast<size_t>(tid) * Config::kDim,
                  Config::kDim * sizeof(uint16_t));
    }
  }

  int active_kv_slot = -1, active_comp_len = 0, active_topk_k = 0;

  if (!stages_.empty()) {
    auto& st0 = *stages_[0];
    cudaSetDevice(st0.dev);
    if (!check_ce(cudaMemcpyAsync(st0.d_x, h_emb.data(), h_emb.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, st0.stream),
                  "H2D embedding copy")) {
      return false;
    }
    kern::launch_mhc_expand_init(st0.d_x, st0.d_h4, st0.d_pre_mix, seqlen, Config::kDim, st0.stream);
  } else if (pre_tpep_enabled_) {
    for (int r = 0; r < 2; ++r) {
      auto& st = *pre_tpep_stages_[static_cast<size_t>(r)];
      cudaSetDevice(st.dev);
      if (!check_ce(cudaMemcpyAsync(st.d_x, h_emb.data(), h_emb.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D embedding copy (TP2)")) {
        return false;
      }
      kern::launch_mhc_expand_init(st.d_x, st.d_h4, st.d_pre_mix, seqlen, Config::kDim, st.stream);
    }
  } else {
    for (int r = 0; r < 4; ++r) {
      auto& st = *tpep_stages_[static_cast<size_t>(r)];
      cudaSetDevice(st.dev);
      if (!check_ce(cudaMemcpyAsync(st.d_x, h_emb.data(), h_emb.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D embedding copy (TP4)")) {
        return false;
      }
      kern::launch_mhc_expand_init(st.d_x, st.d_h4, st.d_pre_mix, seqlen, Config::kDim, st.stream);
    }
  }

  std::string layer_err;
  for (size_t si = 0; si < stages_.size(); ++si) {
    auto& st = *stages_[si];
    cudaSetDevice(st.dev);
    if (image_mask) {
      if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D img_mask") ||
          !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D eng_mask")) {
        return false;
      }
    }

    for (auto& ly : st.layers) {
      if (!run_layer_on_stage(st, ly, seqlen, start_pos, image_mask,
                              has_engram_ ? h_engram_hashes_.data() : nullptr,
                              &active_kv_slot, &active_comp_len, &active_topk_k,
                              nullptr, nullptr, &layer_err)) {
        return fail_enc(layer_err.empty() ? "forward_encoder: run_layer_on_stage failed" : layer_err);
      }
    }

    const bool has_next_serial = (si + 1 < stages_.size());
    const bool handoff_to_tpep = (!has_next_serial && tpep_enabled_);
    if (has_next_serial || handoff_to_tpep) {
      StageGpu& nxt0 = has_next_serial ? *stages_[si + 1] : *tpep_stages_[0];
      const size_t x_bytes = static_cast<size_t>(seqlen) * 4 * Config::kDim * sizeof(__half);
      const size_t p_bytes = static_cast<size_t>(seqlen) * 4 * sizeof(float);
      const int next_slot = Config::kv_source_of(nxt0.l_begin) >= 0
                                ? Config::kv_source_slot(Config::kv_source_of(nxt0.l_begin))
                                : -1;
      int new_rows = 0, prev_rows = 0;
      const bool xfer_kv = (next_slot >= 0 && next_slot == active_kv_slot &&
                            st.compress_kv[next_slot] && nxt0.compress_kv[next_slot]);
      if (xfer_kv) {
        const int ratio = (next_slot < 3) ? 2 : 1;
        prev_rows = start_pos / ratio;
        new_rows = active_comp_len - prev_rows;
      }

      static const bool allow_p2p_handoff = (std::getenv("VXDS_DISABLE_P2P_HANDOFF") == nullptr);
      auto dst_can_p2p = [&](int ddev) -> bool {
        if (!allow_p2p_handoff) return false;
        if (ddev == st.dev) return true;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, ddev, st.dev);
        return can == 1;
      };
      bool all_p2p = true;
      if (has_next_serial) {
        all_p2p = dst_can_p2p(stages_[si + 1]->dev);
      } else {
        for (int r = 0; r < 4; ++r) all_p2p = all_p2p && dst_can_p2p(tpep_stages_[static_cast<size_t>(r)]->dev);
      }

      if (all_p2p) {
        cudaSetDevice(st.dev);
        if (!check_ce(cudaEventRecord(st.stage_done_ev, st.stream), "stage_done_ev record")) return false;
        auto p2p_to_dst = [&](StageGpu& dst) -> bool {
          cudaSetDevice(dst.dev);
          if (!check_ce(cudaStreamWaitEvent(dst.stream, st.stage_done_ev, 0), "P2P wait stage_done_ev")) return false;
          if (!check_ce(cudaMemcpyPeerAsync(dst.d_h4, dst.dev, st.d_h4, st.dev, x_bytes, dst.stream), "P2P d_h4")) return false;
          if (!check_ce(cudaMemcpyPeerAsync(dst.d_pre_mix, dst.dev, st.d_pre_mix, st.dev, p_bytes, dst.stream), "P2P d_pre_mix")) return false;
          if (xfer_kv && dst.compress_kv[next_slot]) {
            if (new_rows > 0) {
              if (!check_ce(cudaMemcpyPeerAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, dst.dev,
                                                st.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, st.dev,
                                                static_cast<size_t>(new_rows) * Config::kHeadDim * sizeof(uint16_t), dst.stream),
                            "P2P compress_kv")) {
                return false;
              }
              if (!check_ce(cudaMemcpyPeerAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, dst.dev,
                                                st.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, st.dev,
                                                static_cast<size_t>(new_rows) * Config::kIndexHeadDim * sizeof(uint16_t), dst.stream),
                            "P2P index_k")) {
                return false;
              }
            }
            if (active_topk_k > 0) {
              if (!check_ce(cudaMemcpyPeerAsync(dst.shared_topk_idxs, dst.dev, st.shared_topk_idxs, st.dev,
                                                static_cast<size_t>(seqlen) * active_topk_k * sizeof(int32_t), dst.stream),
                            "P2P shared_topk_idxs")) {
                return false;
              }
            }
          }
          return true;
        };
        if (has_next_serial) {
          if (!p2p_to_dst(*stages_[si + 1])) return false;
        } else {
          for (int r = 0; r < 4; ++r) {
            if (!p2p_to_dst(*tpep_stages_[static_cast<size_t>(r)])) return false;
          }
        }
      } else {
        h_x_stage_.resize(static_cast<size_t>(seqlen) * 4 * Config::kDim);
        h_pre_stage_.resize(static_cast<size_t>(seqlen) * 4);
        if (!check_ce(cudaMemcpyAsync(h_x_stage_.data(), st.d_h4, x_bytes, cudaMemcpyDeviceToHost, st.stream), "stage D2H d_h4") ||
            !check_ce(cudaMemcpyAsync(h_pre_stage_.data(), st.d_pre_mix, p_bytes, cudaMemcpyDeviceToHost, st.stream), "stage D2H d_pre_mix")) {
          return false;
        }
        if (xfer_kv) {
          if (new_rows > 0) {
            h_comp_kv_xfer_.resize(static_cast<size_t>(new_rows) * Config::kHeadDim);
            h_idx_k_xfer_.resize(static_cast<size_t>(new_rows) * Config::kIndexHeadDim);
            if (!check_ce(cudaMemcpyAsync(h_comp_kv_xfer_.data(),
                                          st.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                          h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st.stream),
                          "stage D2H compress_kv") ||
                !check_ce(cudaMemcpyAsync(h_idx_k_xfer_.data(),
                                          st.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                          h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st.stream),
                          "stage D2H index_k")) {
              return false;
            }
          }
          if (active_topk_k > 0) {
            h_topk_xfer_.resize(static_cast<size_t>(seqlen) * active_topk_k);
            if (!check_ce(cudaMemcpyAsync(h_topk_xfer_.data(), st.shared_topk_idxs,
                                          h_topk_xfer_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st.stream),
                          "stage D2H shared_topk_idxs")) {
              return false;
            }
          }
        }
        if (!check_ce(cudaStreamSynchronize(st.stream), "stage handoff sync")) return false;

        auto upload_to_dst = [&](StageGpu& dst) -> bool {
          cudaSetDevice(dst.dev);
          if (!check_ce(cudaMemcpyAsync(dst.d_h4, h_x_stage_.data(), x_bytes, cudaMemcpyHostToDevice, dst.stream), "stage H2D d_h4") ||
              !check_ce(cudaMemcpyAsync(dst.d_pre_mix, h_pre_stage_.data(), p_bytes, cudaMemcpyHostToDevice, dst.stream), "stage H2D d_pre_mix")) {
            return false;
          }
          if (xfer_kv && dst.compress_kv[next_slot]) {
            if (new_rows > 0) {
              if (!check_ce(cudaMemcpyAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                            h_comp_kv_xfer_.data(), h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                            "stage H2D compress_kv") ||
                  !check_ce(cudaMemcpyAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                            h_idx_k_xfer_.data(), h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                            "stage H2D index_k")) {
                return false;
              }
            }
            if (active_topk_k > 0) {
              if (!check_ce(cudaMemcpyAsync(dst.shared_topk_idxs, h_topk_xfer_.data(),
                                            h_topk_xfer_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, dst.stream),
                            "stage H2D shared_topk_idxs")) {
                return false;
              }
            }
          }
          return true;
        };

        if (has_next_serial) {
          if (!upload_to_dst(*stages_[si + 1])) return false;
        } else {
          for (int r = 0; r < 4; ++r) {
            if (!upload_to_dst(*tpep_stages_[static_cast<size_t>(r)])) return false;
          }
        }
      }
    }
  }

  if (pre_tpep_enabled_) {
    if (image_mask) {
      for (int r = 0; r < 2; ++r) {
        auto& st = *pre_tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D img_mask (TP2)") ||
            !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D eng_mask (TP2)")) {
          return false;
        }
      }
    }
    const int n_pre_layers = static_cast<int>(pre_tpep_stages_[0]->layers.size());
    for (int li = 0; li < n_pre_layers; ++li) {
      if (!run_layer_tpep<2>(pre_tpep_stages_, pre_tpep_pool_.get(), pre_ar_attn_in_flight_, pre_ar_ffn_in_flight_,
                             li, seqlen, start_pos, image_mask,
                             has_engram_ ? h_engram_hashes_.data() : nullptr,
                             &active_kv_slot, &active_comp_len, &active_topk_k,
                             nullptr, nullptr, &layer_err, eff_is_prefill)) {
        return fail_enc(layer_err.empty() ? "forward_encoder: run_layer_tpep<2> failed" : layer_err);
      }
    }
  }

  if (tpep_enabled_) {
    if (image_mask) {
      for (int r = 0; r < 4; ++r) {
        auto& st = *tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D img_mask (TP4)") ||
            !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D eng_mask (TP4)")) {
          return false;
        }
      }
    }
    const int n_tp_layers = static_cast<int>(tpep_stages_[0]->layers.size());
    for (int li = 0; li < n_tp_layers; ++li) {
      if (!run_layer_tpep4(li, seqlen, start_pos, image_mask,
                           has_engram_ ? h_engram_hashes_.data() : nullptr,
                           &active_kv_slot, &active_comp_len, &active_topk_k,
                           nullptr, nullptr, &layer_err, eff_is_prefill)) {
        return fail_enc(layer_err.empty() ? "forward_encoder: run_layer_tpep4 failed" : layer_err);
      }
    }
  }

  auto& last = tpep_enabled_ ? *tpep_stages_[0] : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
  cudaSetDevice(last.dev);
  out_x_fp16->resize(static_cast<size_t>(seqlen) * 4 * Config::kDim);
  out_pre_mix->resize(static_cast<size_t>(seqlen) * 4);
  if (!check_ce(cudaMemcpyAsync(out_x_fp16->data(), last.d_h4, out_x_fp16->size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, last.stream),
                "D2H out_x_fp16") ||
      !check_ce(cudaMemcpyAsync(out_pre_mix->data(), last.d_pre_mix, out_pre_mix->size() * sizeof(float),
                                cudaMemcpyDeviceToHost, last.stream),
                "D2H out_pre_mix")) {
    return false;
  }
  if (out_csa2 != nullptr) {
    out_csa2->comp_len = 0;
    out_csa2->topk_k = 0;
    out_csa2->comp_kv.clear();
    out_csa2->idx_k.clear();
    out_csa2->cand_mask.clear();
    out_csa2->topk_idxs.clear();
    if (cfg_.l_end > Config::kCandidateSourceLayer && last.compress_kv[3] != nullptr) {
      out_csa2->comp_len = active_comp_len;
      out_csa2->comp_kv.resize(static_cast<size_t>(seqlen) * Config::kHeadDim);
      out_csa2->idx_k.resize(static_cast<size_t>(seqlen) * Config::kIndexHeadDim);
      if (!check_ce(cudaMemcpyAsync(out_csa2->comp_kv.data(),
                                    last.compress_kv[3] + static_cast<size_t>(start_pos) * Config::kHeadDim,
                                    out_csa2->comp_kv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, last.stream),
                    "D2H out_csa2.comp_kv") ||
          !check_ce(cudaMemcpyAsync(out_csa2->idx_k.data(),
                                    last.index_k[3] + static_cast<size_t>(start_pos) * Config::kIndexHeadDim,
                                    out_csa2->idx_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, last.stream),
                    "D2H out_csa2.idx_k")) {
        return false;
      }
      if (last.candidate_mask != nullptr &&
          active_comp_len > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize) {
        out_csa2->cand_mask.resize(static_cast<size_t>(seqlen) * static_cast<size_t>(active_comp_len));
        if (!check_ce(cudaMemcpyAsync(out_csa2->cand_mask.data(), last.candidate_mask,
                                      out_csa2->cand_mask.size(), cudaMemcpyDeviceToHost, last.stream),
                      "D2H out_csa2.cand_mask")) {
          return false;
        }
      }
      if (!Config::is_index_source(cfg_.l_end) && active_topk_k > 0) {
        out_csa2->topk_k = active_topk_k;
        out_csa2->topk_idxs.resize(static_cast<size_t>(seqlen) * static_cast<size_t>(active_topk_k));
        if (!check_ce(cudaMemcpyAsync(out_csa2->topk_idxs.data(), last.shared_topk_idxs,
                                      out_csa2->topk_idxs.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, last.stream),
                      "D2H out_csa2.topk_idxs")) {
          return false;
        }
      }
    }
  }
  if (!check_ce(cudaStreamSynchronize(last.stream), "final D2H sync") ||
      !check_ce(cudaGetLastError(), "final CUDA error check")) {
    return false;
  }
  if (engram_prefetched_ && engram_pool_) {
    engram_pool_->wait_layer(1);
    engram_prefetched_ = false;
  }
  return true;
}

bool Ds41StagePipeline::forward_decoder(const uint16_t* in_x_fp16, const float* in_pre_mix,
                                        const int32_t* input_ids, int seqlen, int start_pos,
                                        const uint8_t* image_mask, bool is_prefill, bool run_dspark,
                                        bool return_last_logits, const SamplingParams& samp,
                                        int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                                        int32_t* out_n_draft, int32_t out_draft[Config::kMaxSpecWindow], float out_draft_conf[Config::kMaxSpecWindow],
                                        std::vector<float>* out_last_logits, std::string* err,
                                        const Csa2Handoff* in_csa2, DecoderStepProfile* out_prof) {
  if (pipeline_poisoned_) {
    if (err) *err = "forward_decoder: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    return false;
  }
  if (stages_.empty()) {
    if (err) *err = "Decoder pipeline not initialized";
    return false;
  }
  if (!in_x_fp16 || !in_pre_mix || !out_n_accepted || !out_accepted || !out_n_draft ||
      (!is_prefill && seqlen > 1 && !input_ids) ||
      (run_dspark && (!out_draft || !out_draft_conf)) ||
      seqlen <= 0 || seqlen > cfg_.max_chunk || start_pos < 0 || start_pos + seqlen > cfg_.max_ctx) {
    if (err) {
      *err = "forward_decoder: invalid args (seqlen=" + std::to_string(seqlen) +
             ", start_pos=" + std::to_string(start_pos) +
             ", max_chunk=" + std::to_string(cfg_.max_chunk) +
             ", max_ctx=" + std::to_string(cfg_.max_ctx) + ")";
    }
    return false;
  }

  auto fail_dec = [&](const std::string& msg) -> bool {
    *out_n_accepted = 0;
    *out_n_draft = 0;
    if (out_last_logits) out_last_logits->clear();
    if (err) *err = msg;
    if (dspark_ && dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
    if (coll_launch_aborted_ || (dspark_ && dspark_->needs_recovery())) {
      recover_after_partial_launch_failure();
    } else if (!pipeline_poisoned_) {
      reset_kv();
    }
    return false;
  };
  auto check_ce = [&](cudaError_t ce, const char* what) -> bool {
    if (ce != cudaSuccess) {
      return fail_dec(std::string("forward_decoder: ") + what + ": " + cudaGetErrorString(ce));
    }
    return true;
  };

  auto t_dec0 = std::chrono::steady_clock::now();

  auto& st0 = *stages_[0];
  cudaSetDevice(st0.dev);
  if (!check_ce(cudaMemcpyAsync(st0.d_h4, in_x_fp16, static_cast<size_t>(seqlen) * 4 * Config::kDim * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, st0.stream),
                "H2D in_x_fp16") ||
      !check_ce(cudaMemcpyAsync(st0.d_pre_mix, in_pre_mix, static_cast<size_t>(seqlen) * 4 * sizeof(float),
                                cudaMemcpyHostToDevice, st0.stream),
                "H2D in_pre_mix")) {
    return false;
  }

  int active_kv_slot = -1, active_comp_len = 0, active_topk_k = 0;
  if (cfg_.l_begin > Config::kCandidateSourceLayer && in_csa2 != nullptr) {
    active_kv_slot = 3;
    active_comp_len = in_csa2->comp_len;
    active_topk_k = in_csa2->topk_k;
    if (!in_csa2->comp_kv.empty() && st0.compress_kv[3] != nullptr) {
      if (!check_ce(cudaMemcpyAsync(st0.compress_kv[3] + static_cast<size_t>(start_pos) * Config::kHeadDim,
                                    in_csa2->comp_kv.data(), in_csa2->comp_kv.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, st0.stream),
                    "H2D in_csa2.comp_kv")) {
        return false;
      }
    }
    if (!in_csa2->idx_k.empty() && st0.index_k[3] != nullptr) {
      if (!check_ce(cudaMemcpyAsync(st0.index_k[3] + static_cast<size_t>(start_pos) * Config::kIndexHeadDim,
                                    in_csa2->idx_k.data(), in_csa2->idx_k.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, st0.stream),
                    "H2D in_csa2.idx_k")) {
        return false;
      }
    }
    if (!in_csa2->cand_mask.empty() && st0.candidate_mask != nullptr) {
      if (!check_ce(cudaMemcpyAsync(st0.candidate_mask, in_csa2->cand_mask.data(),
                                    in_csa2->cand_mask.size(), cudaMemcpyHostToDevice, st0.stream),
                    "H2D in_csa2.cand_mask")) {
        return false;
      }
    }
    if (!in_csa2->topk_idxs.empty() && st0.shared_topk_idxs != nullptr) {
      if (!check_ce(cudaMemcpyAsync(st0.shared_topk_idxs, in_csa2->topk_idxs.data(),
                                    in_csa2->topk_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st0.stream),
                    "H2D in_csa2.topk_idxs")) {
        return false;
      }
    }
  }

  std::string layer_err;
  for (size_t si = 0; si < stages_.size(); ++si) {
    auto& st = *stages_[si];
    cudaSetDevice(st.dev);
    if (image_mask) {
      if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D img_mask")) {
        return false;
      }
    }

    for (auto& ly : st.layers) {
      if (!run_layer_on_stage(st, ly, seqlen, start_pos, image_mask, nullptr,
                              &active_kv_slot, &active_comp_len, &active_topk_k,
                              nullptr, nullptr, &layer_err)) {
        return fail_dec(layer_err.empty() ? "forward_decoder: run_layer_on_stage failed" : layer_err);
      }
    }

    if (si + 1 < stages_.size()) {
      auto& nxt = *stages_[si + 1];
      const size_t x_bytes = static_cast<size_t>(seqlen) * 4 * Config::kDim * sizeof(__half);
      const size_t p_bytes = static_cast<size_t>(seqlen) * 4 * sizeof(float);
      const int prev_rows = start_pos;
      const int new_rows = seqlen;
      const bool xfer_kv = (st.compress_kv[3] && nxt.compress_kv[3]);
      const bool xfer_cand = (st.candidate_mask && nxt.candidate_mask &&
                              active_comp_len > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize);

      static const bool allow_p2p_handoff = (std::getenv("VXDS_DISABLE_P2P_HANDOFF") == nullptr);
      int can_p2p = 0;
      if (allow_p2p_handoff) {
        if (nxt.dev == st.dev) can_p2p = 1;
        else cudaDeviceCanAccessPeer(&can_p2p, nxt.dev, st.dev);
      }

      if (can_p2p == 1) {
        cudaSetDevice(st.dev);
        if (!check_ce(cudaEventRecord(st.stage_done_ev, st.stream), "stage_done_ev record")) return false;
        cudaSetDevice(nxt.dev);
        if (!check_ce(cudaStreamWaitEvent(nxt.stream, st.stage_done_ev, 0), "P2P wait stage_done_ev") ||
            !check_ce(cudaMemcpyPeerAsync(nxt.d_h4, nxt.dev, st.d_h4, st.dev, x_bytes, nxt.stream), "P2P d_h4") ||
            !check_ce(cudaMemcpyPeerAsync(nxt.d_pre_mix, nxt.dev, st.d_pre_mix, st.dev, p_bytes, nxt.stream), "P2P d_pre_mix")) {
          return false;
        }
        if (xfer_kv) {
          if (!check_ce(cudaMemcpyPeerAsync(nxt.compress_kv[3] + static_cast<size_t>(prev_rows) * Config::kHeadDim, nxt.dev,
                                            st.compress_kv[3] + static_cast<size_t>(prev_rows) * Config::kHeadDim, st.dev,
                                            static_cast<size_t>(new_rows) * Config::kHeadDim * sizeof(uint16_t), nxt.stream),
                        "P2P compress_kv") ||
              !check_ce(cudaMemcpyPeerAsync(nxt.index_k[3] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, nxt.dev,
                                            st.index_k[3] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, st.dev,
                                            static_cast<size_t>(new_rows) * Config::kIndexHeadDim * sizeof(uint16_t), nxt.stream),
                        "P2P index_k")) {
            return false;
          }
        }
        if (active_topk_k > 0) {
          if (!check_ce(cudaMemcpyPeerAsync(nxt.shared_topk_idxs, nxt.dev, st.shared_topk_idxs, st.dev,
                                            static_cast<size_t>(seqlen) * active_topk_k * sizeof(int32_t), nxt.stream),
                        "P2P shared_topk_idxs")) {
            return false;
          }
        }
        if (xfer_cand) {
          if (!check_ce(cudaMemcpyPeerAsync(nxt.candidate_mask, nxt.dev, st.candidate_mask, st.dev,
                                            static_cast<size_t>(seqlen) * active_comp_len, nxt.stream),
                        "P2P candidate_mask")) {
            return false;
          }
        }
      } else {
        h_x_stage_.resize(static_cast<size_t>(seqlen) * 4 * Config::kDim);
        h_pre_stage_.resize(static_cast<size_t>(seqlen) * 4);
        if (!check_ce(cudaMemcpyAsync(h_x_stage_.data(), st.d_h4, x_bytes, cudaMemcpyDeviceToHost, st.stream), "stage D2H d_h4") ||
            !check_ce(cudaMemcpyAsync(h_pre_stage_.data(), st.d_pre_mix, p_bytes, cudaMemcpyDeviceToHost, st.stream), "stage D2H d_pre_mix")) {
          return false;
        }

        if (xfer_kv) {
          h_comp_kv_xfer_.resize(static_cast<size_t>(new_rows) * Config::kHeadDim);
          h_idx_k_xfer_.resize(static_cast<size_t>(new_rows) * Config::kIndexHeadDim);
          if (!check_ce(cudaMemcpyAsync(h_comp_kv_xfer_.data(), st.compress_kv[3] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                        h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st.stream),
                        "stage D2H compress_kv") ||
              !check_ce(cudaMemcpyAsync(h_idx_k_xfer_.data(), st.index_k[3] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                        h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st.stream),
                        "stage D2H index_k")) {
            return false;
          }
        }
        if (active_topk_k > 0) {
          h_topk_xfer_.resize(static_cast<size_t>(seqlen) * active_topk_k);
          if (!check_ce(cudaMemcpyAsync(h_topk_xfer_.data(), st.shared_topk_idxs, h_topk_xfer_.size() * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st.stream),
                        "stage D2H shared_topk_idxs")) {
            return false;
          }
        }
        if (xfer_cand) {
          h_cand_xfer_.resize(static_cast<size_t>(seqlen) * active_comp_len);
          if (!check_ce(cudaMemcpyAsync(h_cand_xfer_.data(), st.candidate_mask, h_cand_xfer_.size(),
                                        cudaMemcpyDeviceToHost, st.stream),
                        "stage D2H candidate_mask")) {
            return false;
          }
        }
        if (!check_ce(cudaStreamSynchronize(st.stream), "stage handoff sync")) return false;

        cudaSetDevice(nxt.dev);
        if (!check_ce(cudaMemcpyAsync(nxt.d_h4, h_x_stage_.data(), x_bytes, cudaMemcpyHostToDevice, nxt.stream), "stage H2D d_h4") ||
            !check_ce(cudaMemcpyAsync(nxt.d_pre_mix, h_pre_stage_.data(), p_bytes, cudaMemcpyHostToDevice, nxt.stream), "stage H2D d_pre_mix")) {
          return false;
        }
        if (xfer_kv) {
          if (!check_ce(cudaMemcpyAsync(nxt.compress_kv[3] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                        h_comp_kv_xfer_.data(), h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, nxt.stream),
                        "stage H2D compress_kv") ||
              !check_ce(cudaMemcpyAsync(nxt.index_k[3] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                        h_idx_k_xfer_.data(), h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, nxt.stream),
                        "stage H2D index_k")) {
            return false;
          }
        }
        if (active_topk_k > 0) {
          if (!check_ce(cudaMemcpyAsync(nxt.shared_topk_idxs, h_topk_xfer_.data(), h_topk_xfer_.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, nxt.stream),
                        "stage H2D shared_topk_idxs")) {
            return false;
          }
        }
        if (xfer_cand && !h_cand_xfer_.empty()) {
          if (!check_ce(cudaMemcpyAsync(nxt.candidate_mask, h_cand_xfer_.data(), h_cand_xfer_.size(),
                                        cudaMemcpyHostToDevice, nxt.stream),
                        "stage H2D candidate_mask")) {
            return false;
          }
        }
      }
    }
  }

  auto& term = *stages_.back();
  cudaSetDevice(term.dev);
  static const bool step_prof = (std::getenv("VXDS_STEP_PROFILE") != nullptr);
  if (step_prof && out_prof) {
    if (!check_ce(cudaStreamSynchronize(term.stream), "step_prof sync")) return false;
  }
  auto t_head0 = std::chrono::steady_clock::now();
  if (out_prof) {
    out_prof->layers_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_head0 - t_dec0).count());
  }
  kern::launch_mhc_pre_rmsnorm_f16(term.d_h4, term.d_pre_mix, term.d_final_norm, term.d_x, seqlen, Config::kDim, Config::kRmsNormEps, term.stream);

  const int n_eval = is_prefill ? 1 : std::min(seqlen, Config::kMaxSpecWindow);
  const __half* eval_x = is_prefill ? (term.d_x + static_cast<size_t>(seqlen - 1) * Config::kDim) : term.d_x;
  if (term.d_lm_head_fp8_w != nullptr) {
    kern::launch_linear_fp8_to_f32_sm70(eval_x, term.d_lm_head_fp8_w, term.d_lm_head_fp8_s, term.d_logits,
                                        n_eval, Config::kVocabSize, Config::kDim, term.stream);
  } else {
    kern::launch_linear_f16_to_f32_sm70(eval_x, term.d_lm_head, term.d_logits, n_eval, Config::kVocabSize, Config::kDim, term.stream);
  }

  int32_t target_toks[Config::kMaxSpecWindow] = {};
  if (samp.temperature <= 0.0f) {
    int32_t* d_am = term.d_router_idx;
    if (!is_prefill && n_eval > 1 && samp.relax_r > 0.0f) {
      int32_t* h_dn = term.h_draft_next_pin ? term.h_draft_next_pin : target_toks;
      for (int i = 0; i < n_eval; ++i) {
        h_dn[i] = (i + 1 < n_eval) ? input_ids[i + 1] : -1;
      }
      int32_t* d_draft_next = term.d_router_idx + Config::kMaxSpecWindow;
      if (!check_ce(cudaMemcpyAsync(d_draft_next, h_dn, static_cast<size_t>(n_eval) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, term.stream),
                    "H2D draft_next")) {
        return false;
      }
      if (!kern::launch_verify_relaxed_sm70(term.d_logits, d_draft_next, d_am, n_eval, Config::kVocabSize,
                                            samp.relax_r, Config::kPadTokenId, 128000, term.stream)) {
        const cudaError_t lce = cudaGetLastError();
        return check_ce(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation, "verify_relaxed scratch alloc");
      }
    } else {
      for (int i = 0; i < n_eval; ++i) {
        kern::launch_argmax_f32(term.d_logits + static_cast<size_t>(i) * Config::kVocabSize, d_am + i, Config::kVocabSize, term.stream);
      }
    }
    int32_t* h_tt = term.h_target_toks_pin ? term.h_target_toks_pin : target_toks;
    if (!check_ce(cudaMemcpyAsync(h_tt, d_am, static_cast<size_t>(n_eval) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, term.stream),
                  "D2H target_toks") ||
        !check_ce(cudaStreamSynchronize(term.stream), "target_toks sync") ||
        !check_ce(cudaGetLastError(), "target_toks CUDA check")) {
      return false;
    }
    if (h_tt != target_toks) std::memcpy(target_toks, h_tt, static_cast<size_t>(n_eval) * sizeof(int32_t));
  } else {
    std::vector<float> h_eval_logits(static_cast<size_t>(n_eval) * Config::kVocabSize);
    if (!check_ce(cudaMemcpyAsync(h_eval_logits.data(), term.d_logits, h_eval_logits.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, term.stream),
                  "D2H eval logits") ||
        !check_ce(cudaStreamSynchronize(term.stream), "eval logits sync") ||
        !check_ce(cudaGetLastError(), "eval logits CUDA check")) {
      return false;
    }
    for (int i = 0; i < n_eval; ++i) {
      const int pos_i = is_prefill ? (start_pos + seqlen - 1) : (start_pos + i);
      target_toks[i] = sample_top_p_f32(h_eval_logits.data() + static_cast<size_t>(i) * Config::kVocabSize,
                                        Config::kVocabSize, samp.temperature, samp.top_p,
                                        samp.seed ^ (static_cast<uint64_t>(pos_i) * 0x9e3779b185ebca87ULL));
    }
  }
  auto t_head1 = std::chrono::steady_clock::now();
  if (out_prof) {
    out_prof->head_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_head1 - t_head0).count());
  }

  int n_acc = 0;
  if (is_prefill || n_eval == 1) {
    out_accepted[0] = target_toks[0];
    n_acc = 1;
  } else {
    for (int i = 0; i < n_eval; ++i) {
      out_accepted[n_acc++] = target_toks[i];
      if (i + 1 < n_eval && target_toks[i] != input_ids[i + 1]) {
        break;
      }
    }
  }
  *out_n_accepted = n_acc;

  if (!is_prefill && n_acc < seqlen) {
    commit_spec_window(start_pos, seqlen, n_acc);
  }

  if (return_last_logits && out_last_logits != nullptr) {
    out_last_logits->resize(Config::kVocabSize);
    const int last_idx = is_prefill ? 0 : (n_acc - 1);
    if (!check_ce(cudaMemcpy(out_last_logits->data(), term.d_logits + static_cast<size_t>(last_idx) * Config::kVocabSize,
                             Config::kVocabSize * sizeof(float), cudaMemcpyDeviceToHost),
                  "D2H out_last_logits") ||
        !check_ce(cudaGetLastError(), "out_last_logits CUDA check")) {
      return false;
    }
  }

  *out_n_draft = 0;
  auto t_ds0 = std::chrono::steady_clock::now();
  if (dspark_ && dspark_->is_loaded()) {
    if (is_prefill) {
      last_prefill_seqlen_ = seqlen;
      last_prefill_dspark_rows_ = seqlen;
      std::string ps_err;
      if (!dspark_->prefill_seed(term.d_main_hiddens, seqlen, start_pos, term.stream,
                                 /*sync_stream=*/!run_dspark, &ps_err)) {
        return fail_dec(ps_err.empty() ? "forward_decoder: DSpark prefill_seed failed" : ps_err);
      }
    }
    if (run_dspark) {
      const int dspark_b = std::clamp((samp.dspark_block > 0) ? samp.dspark_block : Config::kDsparkBlockSize,
                                      1, Config::kMaxDsparkBlock);
      std::string ds_err;
      int nd = 0;
      if (is_prefill) {
        const __half* last_mh = term.d_main_hiddens + static_cast<size_t>(seqlen - 1) * (3 * Config::kDim);
        nd = dspark_->draft_block(out_accepted[0], last_mh, 1, start_pos + seqlen - 1, samp,
                                  dspark_b, out_draft, out_draft_conf, term.stream, &ds_err);
      } else {
        nd = dspark_->draft_block(out_accepted[n_acc - 1], term.d_main_hiddens, n_acc, start_pos, samp,
                                  dspark_b, out_draft, out_draft_conf, term.stream, &ds_err);
      }
      if (nd < 0) {
        return fail_dec(ds_err.empty() ? "forward_decoder: DSpark draft_block failed" : ds_err);
      }
      *out_n_draft = nd;
    }
  }
  if (out_prof) {
    auto t_ds1 = std::chrono::steady_clock::now();
    out_prof->dspark_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_ds1 - t_ds0).count());
  }
  return true;
}

bool Ds41StagePipeline::draft_initial_tree(int32_t first_token_id, int last_prompt_pos,
                                           const SamplingParams& samp,
                                           SpecTree* out_tree, float out_draft_conf[Config::kMaxSpecWindow],
                                           bool* out_kv_mutated, std::string* err) {
  if (out_kv_mutated) *out_kv_mutated = false;
  if (!out_tree) return false;
  if (pipeline_poisoned_) {
    if (out_kv_mutated) *out_kv_mutated = true;
    if (err) *err = "draft_initial_tree: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    out_tree->init_linear(&first_token_id, 1);
    return false;
  }
  if (!pf_pending_toks_.empty()) {
    if (!flush_pending_prefill(err)) {
      if (out_kv_mutated) *out_kv_mutated = true;
      out_tree->init_linear(&first_token_id, 1);
      return false;
    }
  }
  out_tree->init_linear(&first_token_id, 1);
  const int valid_rows = (last_prefill_dspark_rows_ > 0) ? last_prefill_dspark_rows_ : last_prefill_seqlen_;
  if (!dspark_ || !dspark_->is_loaded() || valid_rows <= 0 || last_prompt_pos < 0) return false;
  const int dspark_b = std::clamp((samp.dspark_block > 0) ? samp.dspark_block : Config::kDsparkBlockSize,
                                  1, Config::kMaxDsparkBlock);
  const size_t off = static_cast<size_t>(valid_rows - 1) * (3 * Config::kDim);
  if (dspark_->is_tpep4() && term_is_tpep4_) {
    const __half* last_mh4[4] = {
        tpep_stages_[0]->d_main_hiddens + off,
        tpep_stages_[1]->d_main_hiddens + off,
        tpep_stages_[2]->d_main_hiddens + off,
        tpep_stages_[3]->d_main_hiddens + off};
    uint2* const ds_ll8[4] = {tpep_stages_[0]->d_ll8_buf, tpep_stages_[1]->d_ll8_buf,
                              tpep_stages_[2]->d_ll8_buf, tpep_stages_[3]->d_ll8_buf};
    uint2* const* ds_ll8_ptr = (ll8_enabled_ && ds_ll8[0] && ds_ll8[1] && ds_ll8[2] && ds_ll8[3]) ? ds_ll8 : nullptr;
    if (ds_ll8_ptr != nullptr) {
      const cudaError_t hce = ensure_ll8_headroom(2u * static_cast<uint32_t>(Config::kNumMtpLayers));
      if (hce != cudaSuccess) {
        if (err) *err = std::string("draft_initial_tree: LL16/LL8 headroom wrap reset failed: ") + cudaGetErrorString(hce);
        if (ds41_cuda_error_is_unrecoverable(static_cast<int>(hce))) pipeline_poisoned_ = true;
        if (pipeline_poisoned_ && out_kv_mutated) *out_kv_mutated = true;
        out_tree->init_linear(&first_token_id, 1);
        return false;
      }
    }
    uint32_t* ds_ll8_flag = ds_ll8_ptr ? &ll8_flag_ : nullptr;
    std::string ds_err;
    const int nd = dspark_->draft_tree_tpep4(first_token_id, last_mh4, 1, last_prompt_pos, samp,
                                             dspark_b, out_tree, out_draft_conf,
                                             ds_ll8_ptr, ds_ll8_flag, kLl8Slots, &ds_err);
    if (nd < 0) {
      std::fprintf(stderr, "[ds41] draft_initial_tree failed: %s\n", ds_err.c_str());
      if (err) *err = ds_err.empty() ? "draft_initial_tree: DSpark draft_tree_tpep4 failed" : ds_err;
      // Codex R3 P1-1 + Codex R4 P1-1: Handle PartialLaunch AND post-launch AsyncExec (e.g. gate watchdog trap)!
      // Any post-launch async error may have mutated MTP KV, and unrecoverable errors MUST poison the pipeline!
      const bool kv_mut = dspark_->kv_possibly_mutated();
      if (dspark_->needs_recovery()) {
        dspark_->recover_after_partial_launch_failure();
      }
      if (dspark_->coll_launch_aborted() || dspark_->unrecoverable_error()) {
        pipeline_poisoned_ = true;
      }
      if (kv_mut || pipeline_poisoned_) {
        if (out_kv_mutated) *out_kv_mutated = true;
      }
      out_tree->init_linear(&first_token_id, 1);
      return false;
    }
    return nd > 0;
  }
  StageGpu* term_ptr = !post_stages_.empty()
                           ? post_stages_.back().get()
                           : (pre_tpep_enabled_ && !pre_tpep_stages_.empty()
                                  ? pre_tpep_stages_[0].get()
                                  : (!stages_.empty() ? stages_.back().get() : nullptr));
  if (!term_ptr || !term_ptr->d_main_hiddens) return false;
  StageGpu& term = *term_ptr;
  cudaSetDevice(term.dev);
  std::string ds_err;
  const int nd = dspark_->draft_tree(first_token_id, term.d_main_hiddens + off, 1, last_prompt_pos, samp,
                                     dspark_b, out_tree, out_draft_conf, term.stream, &ds_err);
  if (nd < 0) {
    std::fprintf(stderr, "[ds41] draft_initial_tree failed: %s\n", ds_err.c_str());
    if (err) *err = ds_err.empty() ? "draft_initial_tree: DSpark draft_tree failed" : ds_err;
    const bool kv_mut = dspark_->kv_possibly_mutated();
    if (dspark_->needs_recovery()) {
      dspark_->recover_after_partial_launch_failure(term.stream);
    }
    if (dspark_->unrecoverable_error()) {
      pipeline_poisoned_ = true;
    }
    if (kv_mut || pipeline_poisoned_) {
      if (out_kv_mutated) *out_kv_mutated = true;
    }
    out_tree->init_linear(&first_token_id, 1);
    return false;
  }
  cudaError_t ce = cudaStreamSynchronize(term.stream);
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "[ds41] draft_initial_tree CUDA sync failed: %s\n", cudaGetErrorString(ce));
    if (err) *err = std::string("draft_initial_tree: CUDA sync failed: ") + cudaGetErrorString(ce);
    if (ds41_cuda_error_is_unrecoverable(static_cast<int>(ce))) {
      pipeline_poisoned_ = true;
    } else if (dspark_->is_loaded()) {
      if (!dspark_->reset_kv(term.stream) || dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
    }
    if (out_kv_mutated) *out_kv_mutated = true;
    out_tree->init_linear(&first_token_id, 1);
    return false;
  }
  return nd > 0;
}

bool Ds41StagePipeline::flush_pending_prefill(std::string* err) {
  if (pf_pending_toks_.empty()) return true;
  std::vector<int32_t> batch = std::move(pf_pending_toks_);
  const int b_start = pf_pending_start_pos_;
  const int b_end = pf_pending_end_pos_;
  pf_pending_toks_.clear();
  pf_pending_start_pos_ = -1;
  pf_pending_end_pos_ = -1;
  int32_t n_acc = 0;
  int32_t acc[Config::kMaxSpecWindow] = {};
  float dconf[Config::kMaxSpecWindow] = {};
  return run_super_chunk_prefill(batch.data(), static_cast<int>(batch.size()), b_start, b_end,
                                 /*is_final=*/false, /*run_dspark=*/false, SamplingParams{},
                                 &n_acc, acc, nullptr, dconf, nullptr, err);
}

bool Ds41StagePipeline::run_super_chunk_prefill(
    const int32_t* toks, int M_tot, int start_pos, int prompt_end_pos,
    bool is_final, bool run_dspark, const SamplingParams& samp,
    int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
    SpecTree* out_next_tree, float out_draft_conf[Config::kMaxSpecWindow],
    std::vector<float>* out_last_logits, std::string* err) {
  if (pipeline_poisoned_) {
    if (out_n_accepted) *out_n_accepted = 0;
    if (out_last_logits) out_last_logits->clear();
    if (out_next_tree) out_next_tree->M = 0;
    if (err) *err = "run_super_chunk_prefill: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    return false;
  }
  if (!toks || M_tot <= 0 || !out_n_accepted || !out_accepted) {
    if (err) *err = "run_super_chunk_prefill: invalid arguments";
    return false;
  }
  const int m_attn = std::min(cfg_.max_chunk, 512);

  auto fallback_chunked = [&]() -> bool {
    struct FlushGuard {
      bool& flag;
      explicit FlushGuard(bool& f) : flag(f) { flag = true; }
      ~FlushGuard() { flag = false; }
    } guard(in_super_flush_);
    for (int off = 0; off < M_tot; off += m_attn) {
      const int ch = std::min(m_attn, M_tot - off);
      const bool ch_last = (off + ch >= M_tot);
      if (!forward_single_node(
              toks + off, ch, start_pos + off, nullptr, nullptr,
              /*is_prefill=*/true, ch_last ? run_dspark : false, samp,
              nullptr, out_n_accepted, out_accepted,
              ch_last ? out_next_tree : nullptr, out_draft_conf, err, nullptr,
              ch_last ? out_last_logits : nullptr, nullptr, prompt_end_pos, nullptr)) {
        return false;
      }
    }
    return true;
  };

  static const bool pf_prof = (std::getenv("VXDS_PF_PROFILE") != nullptr && std::atoi(std::getenv("VXDS_PF_PROFILE")) != 0);

  if (M_tot < 1024 || pf_super_chunk_ <= m_attn) {
    return fallback_chunked();
  }

  // Dynamic VRAM check across all active stage & LocalAux GPUs to guarantee zero OOM!
  // Stage GPUs need d_x(10K) + d_y(20K) + VtqAct128/x_rot_f16(20K) + 180 MiB bounded scratch/cuBLAS guard
  // (d_h4 is allocated opportunistically below ONLY if ample post-h4 VRAM headroom remains!).
  // LocalAux GPUs need xy_growth (0 when pre-sized to aux.max_m) + VtqAct128/x_rot_f16(20K) + 144 MiB guard.
  std::vector<StageGpu*> all_stages;
  for (auto& s : stages_) all_stages.push_back(s.get());
  for (auto& s : pre_tpep_stages_) all_stages.push_back(s.get());
  for (auto& s : tpep_stages_) all_stages.push_back(s.get());
  for (auto& s : post_stages_) all_stages.push_back(s.get());
  uint64_t min_stage_free = std::numeric_limits<uint64_t>::max();
  std::vector<uint64_t> stage_free_vram(all_stages.size(), 0ULL);
  for (size_t si = 0; si < all_stages.size(); ++si) {
    StageGpu* st = all_stages[si];
    cudaSetDevice(st->dev);
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
      stage_free_vram[si] = static_cast<uint64_t>(fb);
      min_stage_free = std::min<uint64_t>(min_stage_free, static_cast<uint64_t>(fb));
    } else {
      (void)cudaGetLastError();
      return fallback_chunked();
    }
  }
  uint64_t min_aux_free = std::numeric_limits<uint64_t>::max();
  std::vector<uint64_t> aux_free_vram(local_aux_gpus_.size(), 0ULL);
  for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
    cudaSetDevice(local_aux_gpus_[a]->dev);
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
      aux_free_vram[a] = static_cast<uint64_t>(fb);
      min_aux_free = std::min<uint64_t>(min_aux_free, static_cast<uint64_t>(fb));
    } else {
      (void)cudaGetLastError();
      return fallback_chunked();
    }
  }
  auto m_cap_fits = [&](int m) -> bool {
    // Per-GPU warm-workspace check (Codex R3 P2-2): each stage and LocalAux GPU only uses the warm headroom
    // formula after THAT GPU has actually executed a super-chunk layer at >= m (CED-skipped downstream stages stay cold).
    for (size_t si = 0; si < all_stages.size(); ++si) {
      const bool st_warm = (m <= all_stages[si]->super_ws_warmed_m);
      const uint64_t st_need = st_warm
                                   ? (static_cast<uint64_t>(m) * (30ULL << 10) + (48ULL << 20))
                                   : (static_cast<uint64_t>(m) * (52ULL << 10) + (180ULL << 20));
      if (st_need > stage_free_vram[si]) return false;
    }
    for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
      const bool aux_warm = (m <= local_aux_gpus_[a]->super_ws_warmed_m);
      const uint64_t xy_extra = (m > local_aux_gpus_[a]->max_m)
                                    ? (static_cast<uint64_t>(m) * (30ULL << 10))
                                    : 0ULL;
      const uint64_t aux_need = aux_warm
                                    ? (xy_extra + (32ULL << 20))
                                    : (xy_extra + static_cast<uint64_t>(m) * (22ULL << 10) + (144ULL << 20));
      if (aux_need > aux_free_vram[a]) return false;
    }
    return true;
  };
  int M_cap = std::min(M_tot, pf_super_chunk_);
  while (M_cap >= 1024 && !m_cap_fits(M_cap)) {
    const int next_m = ((M_cap - 1) / m_attn) * m_attn;
    M_cap = next_m;
  }
  if (M_cap < 1024) {
    if (pf_prof) {
      std::fprintf(stderr,
                   "[pf-prof-super] FALLBACK to chunked M=%d (pf_super=%d M_tot=%d min_stage_free=%.1fMiB min_aux_free=%.1fMiB)\n",
                   m_attn, pf_super_chunk_, M_tot,
                   static_cast<double>(min_stage_free) / (1024.0 * 1024.0),
                   local_aux_gpus_.empty() ? 0.0 : (static_cast<double>(min_aux_free) / (1024.0 * 1024.0)));
    }
    return fallback_chunked();
  }
  if (M_tot > M_cap) {
    for (int off = 0; off < M_tot; off += M_cap) {
      if (pipeline_poisoned_) {
        if (out_n_accepted) *out_n_accepted = 0;
        if (out_last_logits) out_last_logits->clear();
        if (out_next_tree) out_next_tree->M = 0;
        if (err && err->empty()) {
          *err = "run_super_chunk_prefill: pipeline poisoned between recursive sub-chunks (re-init required)";
        }
        return false;
      }
      const int sl = std::min(M_cap, M_tot - off);
      const bool sl_final = is_final && (off + sl >= M_tot);
      if (!run_super_chunk_prefill(toks + off, sl, start_pos + off, prompt_end_pos,
                                   sl_final, sl_final ? run_dspark : false, samp,
                                   out_n_accepted, out_accepted,
                                   sl_final ? out_next_tree : nullptr, out_draft_conf,
                                   sl_final ? out_last_logits : nullptr, err)) {
        return false;
      }
    }
    return true;
  }

  for (int i = 0; i < M_tot; ++i) {
    if (toks[i] < 0 || toks[i] >= Config::kVocabSize) {
      if (err) *err = "run_super_chunk_prefill: token_id out of range: " + std::to_string(toks[i]);
      reset_kv();
      return false;
    }
  }

  // RAII container for temporary per-stage super-chunk GPU buffers (`d_x_super`, `d_y_super`, GPU-resident `d_h4`) and host staging
  struct SuperGpuSlot {
    int dev = 0;
    __half* d_x = nullptr;
    float* d_y = nullptr;
    __half* d_h4 = nullptr;       // [M_tot, 4, kDim] GPU-resident h4 (eliminates 32-64 GiB PCIe bounce!)
    float* d_pre = nullptr;       // [M_tot, 4]
    float* d_next_pre = nullptr;  // [M_tot, 4]
    float* d_post = nullptr;      // [M_tot, 4]
    float* d_comb = nullptr;      // [M_tot, 16]
  };
  struct SuperScratch {
    std::vector<SuperGpuSlot> gpus;
    uint16_t* h_h4_pin = nullptr;
    std::vector<uint16_t> h_h4_vec;
    uint16_t* h_h4 = nullptr;
    uint16_t* h_x_cpu_pin = nullptr;
    std::vector<uint16_t> h_x_cpu_vec;
    uint16_t* h_x_cpu = nullptr;
    float* h_y_cold_pin = nullptr;
    std::vector<float> h_y_cold_vec;
    float* h_y_cold = nullptr;
    int32_t* h_ridx_pin = nullptr;
    float* h_rw_pin = nullptr;
    std::vector<int32_t> h_ridx_vec;
    std::vector<float> h_rw_vec;
    int32_t* h_ridx = nullptr;
    float* h_rw = nullptr;
    std::vector<float> h_pre, h_next_pre, h_post, h_comb;
    std::vector<int32_t> h_topk, h_topk_sub;
    std::vector<uint8_t> h_cand;
    uint16_t* h_eng_super[2] = {nullptr, nullptr};
    std::vector<uint16_t> h_eng_super_vec[2];

    ~SuperScratch() {
      for (auto& g : gpus) {
        cudaSetDevice(g.dev);
        if (g.d_x) cudaFree(g.d_x);
        if (g.d_y) cudaFree(g.d_y);
        if (g.d_h4) cudaFree(g.d_h4);
        if (g.d_pre) cudaFree(g.d_pre);
        if (g.d_next_pre) cudaFree(g.d_next_pre);
        if (g.d_post) cudaFree(g.d_post);
        if (g.d_comb) cudaFree(g.d_comb);
      }
      if (h_h4_pin) cudaFreeHost(h_h4_pin);
      if (h_x_cpu_pin) cudaFreeHost(h_x_cpu_pin);
      if (h_y_cold_pin) cudaFreeHost(h_y_cold_pin);
      if (h_ridx_pin) cudaFreeHost(h_ridx_pin);
      if (h_rw_pin) cudaFreeHost(h_rw_pin);
    }

    bool alloc_host_x_y(int M) {
      if (h_x_cpu && h_y_cold) return true;
      const size_t x_el = static_cast<size_t>(M) * Config::kDim;
      if (cudaMallocHost(&h_x_cpu_pin, x_el * sizeof(uint16_t)) == cudaSuccess && h_x_cpu_pin) {
        h_x_cpu = h_x_cpu_pin;
      } else {
        (void)cudaGetLastError();
        h_x_cpu_pin = nullptr;
        h_x_cpu_vec.resize(x_el);
        h_x_cpu = h_x_cpu_vec.data();
      }
      if (cudaMallocHost(&h_y_cold_pin, x_el * sizeof(float)) == cudaSuccess && h_y_cold_pin) {
        h_y_cold = h_y_cold_pin;
      } else {
        (void)cudaGetLastError();
        h_y_cold_pin = nullptr;
        h_y_cold_vec.resize(x_el);
        h_y_cold = h_y_cold_vec.data();
      }
      return true;
    }
  } sc;

  sc.gpus.resize(all_stages.size());
  const size_t x_super_bytes = static_cast<size_t>(M_tot) * Config::kDim * sizeof(__half);
  const size_t y_super_bytes = static_cast<size_t>(M_tot) * Config::kDim * sizeof(float);
  for (size_t i = 0; i < all_stages.size(); ++i) {
    sc.gpus[i].dev = all_stages[i]->dev;
    cudaSetDevice(sc.gpus[i].dev);
    if (cudaMalloc(&sc.gpus[i].d_x, x_super_bytes) != cudaSuccess ||
        cudaMalloc(&sc.gpus[i].d_y, y_super_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return fallback_chunked();
    }
  }
  bool h4_gpu_resident = true;
  if (const char* env_h4g = std::getenv("VXDS_SUPER_GPU_H4"); env_h4g && *env_h4g) {
    h4_gpu_resident = (std::atoi(env_h4g) != 0);
  }
  if (h4_gpu_resident) {
    const size_t h4_super_bytes = static_cast<size_t>(M_tot) * 4 * Config::kDim * sizeof(__half);
    const size_t pre_super_bytes = static_cast<size_t>(M_tot) * 4 * sizeof(float);
    const size_t comb_super_bytes = static_cast<size_t>(M_tot) * 16 * sizeof(float);
    // Opportunistic GPU-resident h4: ONLY enable if every stage GPU preserves full DevVtqScratch + bounded
    // scratch_inter + cuBLAS headroom AFTER d_h4 allocation (zero chance of starving Phase 2 kernels!).
    const uint64_t h4_need = static_cast<uint64_t>(h4_super_bytes) + 3ULL * static_cast<uint64_t>(pre_super_bytes) +
                             static_cast<uint64_t>(comb_super_bytes);
    for (size_t i = 0; i < all_stages.size(); ++i) {
      const uint64_t post_h4_guard = (M_tot <= all_stages[i]->super_ws_warmed_m)
                                         ? (48ULL << 20)
                                         : (static_cast<uint64_t>(M_tot) * (22ULL << 10) + (180ULL << 20));
      cudaSetDevice(sc.gpus[i].dev);
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || static_cast<uint64_t>(fb) < h4_need + post_h4_guard) {
        (void)cudaGetLastError();
        h4_gpu_resident = false;
        break;
      }
    }
    if (h4_gpu_resident) {
      for (size_t i = 0; i < all_stages.size(); ++i) {
        cudaSetDevice(sc.gpus[i].dev);
        if (cudaMalloc(&sc.gpus[i].d_h4, h4_super_bytes) != cudaSuccess ||
            cudaMalloc(&sc.gpus[i].d_pre, pre_super_bytes) != cudaSuccess ||
            cudaMalloc(&sc.gpus[i].d_next_pre, pre_super_bytes) != cudaSuccess ||
            cudaMalloc(&sc.gpus[i].d_post, pre_super_bytes) != cudaSuccess ||
            cudaMalloc(&sc.gpus[i].d_comb, comb_super_bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          h4_gpu_resident = false;
          break;
        }
      }
      if (!h4_gpu_resident) {
        for (auto& g : sc.gpus) {
          cudaSetDevice(g.dev);
          if (g.d_h4) { cudaFree(g.d_h4); g.d_h4 = nullptr; }
          if (g.d_pre) { cudaFree(g.d_pre); g.d_pre = nullptr; }
          if (g.d_next_pre) { cudaFree(g.d_next_pre); g.d_next_pre = nullptr; }
          if (g.d_post) { cudaFree(g.d_post); g.d_post = nullptr; }
          if (g.d_comb) { cudaFree(g.d_comb); g.d_comb = nullptr; }
        }
      }
    }
  }
  if (pf_prof) {
    std::fprintf(stderr,
                 "[pf-prof-super] ACTIVE M_cap=%d (start=%d) h4_gpu=%d min_free_vram=%.1fMiB (stage=%.1fMiB aux=%.1fMiB)\n",
                 M_tot, start_pos, h4_gpu_resident ? 1 : 0,
                 static_cast<double>(std::min(min_stage_free, min_aux_free)) / (1024.0 * 1024.0),
                 static_cast<double>(min_stage_free) / (1024.0 * 1024.0),
                 local_aux_gpus_.empty() ? 0.0 : (static_cast<double>(min_aux_free) / (1024.0 * 1024.0)));
  }
  auto find_gpu_slot = [&](const StageGpu* st) -> SuperGpuSlot& {
    for (size_t i = 0; i < all_stages.size(); ++i) {
      if (all_stages[i] == st) return sc.gpus[i];
    }
    return sc.gpus[0];
  };

  // Persist pinned host staging buffers across super-chunks (0 VRAM cost, eliminates 140 MiB cudaMallocHost + page-fault per call!)
  if (M_tot > super_host_cap_) {
    if (super_h_h4_pin_) { cudaFreeHost(super_h_h4_pin_); super_h_h4_pin_ = nullptr; }
    if (super_h_x_cpu_pin_) { cudaFreeHost(super_h_x_cpu_pin_); super_h_x_cpu_pin_ = nullptr; }
    if (super_h_y_cold_pin_) { cudaFreeHost(super_h_y_cold_pin_); super_h_y_cold_pin_ = nullptr; }
    if (super_h_ridx_pin_) { cudaFreeHost(super_h_ridx_pin_); super_h_ridx_pin_ = nullptr; }
    if (super_h_rw_pin_) { cudaFreeHost(super_h_rw_pin_); super_h_rw_pin_ = nullptr; }
    for (int ei = 0; ei < 2; ++ei) {
      if (super_h_eng_pin_[ei]) { cudaFreeHost(super_h_eng_pin_[ei]); super_h_eng_pin_[ei] = nullptr; }
    }
    super_host_cap_ = 0;
    const size_t h4_b = static_cast<size_t>(M_tot) * 4 * Config::kDim * sizeof(uint16_t);
    const size_t x_b = static_cast<size_t>(M_tot) * Config::kDim * sizeof(uint16_t);
    const size_t y_b = static_cast<size_t>(M_tot) * Config::kDim * sizeof(float);
    const size_t r_el = static_cast<size_t>(M_tot) * Config::kNumExpertsPerTok;
    const size_t eng_b = static_cast<size_t>(M_tot) * EngramHostRuntime::kOutDim * sizeof(uint16_t);
    bool pin_ok = (cudaMallocHost(&super_h_h4_pin_, h4_b) == cudaSuccess &&
                   cudaMallocHost(&super_h_x_cpu_pin_, x_b) == cudaSuccess &&
                   cudaMallocHost(&super_h_y_cold_pin_, y_b) == cudaSuccess &&
                   cudaMallocHost(&super_h_ridx_pin_, r_el * sizeof(int32_t)) == cudaSuccess &&
                   cudaMallocHost(&super_h_rw_pin_, r_el * sizeof(float)) == cudaSuccess);
    if (pin_ok && has_engram_) {
      pin_ok = (cudaMallocHost(&super_h_eng_pin_[0], eng_b) == cudaSuccess &&
                cudaMallocHost(&super_h_eng_pin_[1], eng_b) == cudaSuccess);
    }
    if (pin_ok) {
      super_host_cap_ = M_tot;
    } else {
      (void)cudaGetLastError();
      if (super_h_h4_pin_) { cudaFreeHost(super_h_h4_pin_); super_h_h4_pin_ = nullptr; }
      if (super_h_x_cpu_pin_) { cudaFreeHost(super_h_x_cpu_pin_); super_h_x_cpu_pin_ = nullptr; }
      if (super_h_y_cold_pin_) { cudaFreeHost(super_h_y_cold_pin_); super_h_y_cold_pin_ = nullptr; }
      if (super_h_ridx_pin_) { cudaFreeHost(super_h_ridx_pin_); super_h_ridx_pin_ = nullptr; }
      if (super_h_rw_pin_) { cudaFreeHost(super_h_rw_pin_); super_h_rw_pin_ = nullptr; }
      for (int ei = 0; ei < 2; ++ei) {
        if (super_h_eng_pin_[ei]) { cudaFreeHost(super_h_eng_pin_[ei]); super_h_eng_pin_[ei] = nullptr; }
      }
    }
  }
  const size_t h4_elems = static_cast<size_t>(M_tot) * 4 * Config::kDim;
  if (super_host_cap_ >= M_tot && super_h_h4_pin_) {
    sc.h_h4 = super_h_h4_pin_;
    sc.h_x_cpu = super_h_x_cpu_pin_;
    sc.h_y_cold = super_h_y_cold_pin_;
    sc.h_ridx = super_h_ridx_pin_;
    sc.h_rw = super_h_rw_pin_;
    if (has_engram_) {
      sc.h_eng_super[0] = super_h_eng_pin_[0];
      sc.h_eng_super[1] = super_h_eng_pin_[1];
    }
  } else {
    if (cudaMallocHost(&sc.h_h4_pin, h4_elems * sizeof(uint16_t)) == cudaSuccess && sc.h_h4_pin) {
      sc.h_h4 = sc.h_h4_pin;
    } else {
      (void)cudaGetLastError();
      sc.h_h4_pin = nullptr;
      sc.h_h4_vec.resize(h4_elems);
      sc.h_h4 = sc.h_h4_vec.data();
    }
    const size_t n_route_super = static_cast<size_t>(M_tot) * Config::kNumExpertsPerTok;
    if (cudaMallocHost(&sc.h_ridx_pin, n_route_super * sizeof(int32_t)) == cudaSuccess && sc.h_ridx_pin &&
        cudaMallocHost(&sc.h_rw_pin, n_route_super * sizeof(float)) == cudaSuccess && sc.h_rw_pin) {
      sc.h_ridx = sc.h_ridx_pin;
      sc.h_rw = sc.h_rw_pin;
    } else {
      (void)cudaGetLastError();
      if (sc.h_ridx_pin) { cudaFreeHost(sc.h_ridx_pin); sc.h_ridx_pin = nullptr; }
      if (sc.h_rw_pin) { cudaFreeHost(sc.h_rw_pin); sc.h_rw_pin = nullptr; }
      sc.h_ridx_vec.resize(n_route_super);
      sc.h_rw_vec.resize(n_route_super);
      sc.h_ridx = sc.h_ridx_vec.data();
      sc.h_rw = sc.h_rw_vec.data();
    }
  }
  sc.h_pre.resize(static_cast<size_t>(M_tot) * 4);
  sc.h_next_pre.resize(static_cast<size_t>(M_tot) * 4);
  sc.h_post.resize(static_cast<size_t>(M_tot) * 4);
  sc.h_comb.resize(static_cast<size_t>(M_tot) * 16);
  sc.h_topk.assign(static_cast<size_t>(M_tot) * Config::kIndexTopK, -1);

  // Initialize h4 (4 identical copies of embed[tid]) and pre_mix ({1, 0, 0, 0}) matching k_mhc_expand_init bit-for-bit!
  for (int i = 0; i < M_tot; ++i) {
    const uint16_t* src_e = embed_host_f16_ + static_cast<size_t>(toks[i]) * Config::kDim;
    uint16_t* dst_h4 = sc.h_h4 + static_cast<size_t>(i) * 4 * Config::kDim;
    for (int c = 0; c < 4; ++c) {
      std::memcpy(dst_h4 + static_cast<size_t>(c) * Config::kDim, src_e, Config::kDim * sizeof(uint16_t));
    }
    sc.h_pre[static_cast<size_t>(i) * 4 + 0] = 1.0f;
    sc.h_pre[static_cast<size_t>(i) * 4 + 1] = 0.0f;
    sc.h_pre[static_cast<size_t>(i) * 4 + 2] = 0.0f;
    sc.h_pre[static_cast<size_t>(i) * 4 + 3] = 0.0f;
  }

  const bool do_mprof_sup = micro_prof_enabled_;
  const auto sup_wall_t0 = do_mprof_sup ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto sup_us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) -> double {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  bool super_engram_in_flight = false;
  if (has_engram_) {
    const auto mp_se0 = do_mprof_sup ? std::chrono::steady_clock::now() : sup_wall_t0;
    h_engram_hashes_.resize(static_cast<size_t>(M_tot) * EngramHostRuntime::kNumLayers * EngramHostRuntime::kHashCols);
    engram_host_.compute_hashes(toks, M_tot, start_pos, nullptr, h_engram_hashes_.data());
    if (!sc.h_eng_super[0] || !sc.h_eng_super[1]) {
      const size_t eng_el = static_cast<size_t>(M_tot) * EngramHostRuntime::kOutDim;
      sc.h_eng_super_vec[0].resize(eng_el);
      sc.h_eng_super_vec[1].resize(eng_el);
      sc.h_eng_super[0] = sc.h_eng_super_vec[0].data();
      sc.h_eng_super[1] = sc.h_eng_super_vec[1].data();
    }
    // Wave G.2b: launch background Engram gather for BOTH L01 (layer 0) and L14 (layer 1) BEFORE L00 starts!
    // L01 overlaps with L00 (~70-150 ms) and L14 overlaps 100% with L02..L13 (~800 ms) -> saves ~200 ms per 2048 toks!
    if (!engram_pool_) engram_pool_ = std::make_unique<EngramPrefetchPool>();
    engram_pool_->start(&engram_host_, h_engram_hashes_.data(), M_tot,
                        sc.h_eng_super[0], sc.h_eng_super[1]);
    super_engram_in_flight = true;
    if (do_mprof_sup) micro_prof_.prefill.engram_us += sup_us(mp_se0, std::chrono::steady_clock::now());
  }

  // Track in-flight async host/remote/LocalAux operations so `sc.h_x_cpu` and `sc.h_y_cold`
  // are NEVER freed by `~SuperScratch()` while RemoteAux I/O or LocalAux DMA is still active!
  bool super_cpu_in_flight = false;
  bool super_remote_in_flight = false;
  bool super_remote_preloaded = false;
  size_t super_remote_y_elems = 0;
  bool super_local_aux_launched = false;
  auto drain_super_in_flight = [&]() -> bool {
    bool ok = true;
    if (super_engram_in_flight && engram_pool_) {
      engram_pool_->wait_layer(1);
      super_engram_in_flight = false;
    }
    if (super_cpu_in_flight && cpu_dispatch_) {
      if (!cpu_dispatch_->wait(nullptr)) ok = false;
      super_cpu_in_flight = false;
    }
    if (super_remote_in_flight && remote_aux_) {
      if (sc.h_y_cold != nullptr && super_remote_y_elems <= static_cast<size_t>(M_tot) * Config::kDim) {
        if (!remote_aux_->wait_and_accumulate(sc.h_y_cold, super_remote_y_elems, false, nullptr)) ok = false;
      } else {
        std::vector<float> sink(std::max<size_t>(1ULL, super_remote_y_elems));
        if (!remote_aux_->wait_and_accumulate(sink.data(), super_remote_y_elems, false, nullptr)) ok = false;
      }
      super_remote_in_flight = false;
      super_remote_preloaded = false;
    } else if (super_remote_preloaded && remote_aux_) {
      if (!remote_aux_->flush_preloads(nullptr)) ok = false;
      super_remote_preloaded = false;
    }
    // P1-2 + Codex R2 P1-B + R3 P1-2: ALWAYS drain EVERY LocalAux GPU with pending preload or compute DMA,
    // NEVER clear pending flags if stream sync fails, and propagate ok=false to caller!
    for (auto& aux : local_aux_gpus_) {
      if (aux && (aux->active_this_layer || aux->preload_dma_pending || super_local_aux_launched)) {
        cudaSetDevice(aux->dev);
        const cudaError_t sce = aux->stream ? cudaStreamSynchronize(aux->stream) : cudaSuccess;
        if (sce == cudaSuccess) {
          aux->active_this_layer = false;
          aux->preload_dma_pending = false;
          aux->preload_ev_recorded = false;
          aux->preload_src_rank = -1;
        } else {
          pipeline_poisoned_ = true;
          ok = false;
          (void)cudaGetLastError();
        }
      }
    }
    super_local_aux_launched = false;
    for (StageGpu* st : all_stages) {
      cudaSetDevice(st->dev);
      if (st->stream && cudaStreamSynchronize(st->stream) != cudaSuccess) {
        pipeline_poisoned_ = true;
        ok = false;
        (void)cudaGetLastError();
      }
      if (st->aux_stream && cudaStreamSynchronize(st->aux_stream) != cudaSuccess) {
        pipeline_poisoned_ = true;
        ok = false;
        (void)cudaGetLastError();
      }
      if (st->d2h_stream && cudaStreamSynchronize(st->d2h_stream) != cudaSuccess) {
        pipeline_poisoned_ = true;
        ok = false;
        (void)cudaGetLastError();
      }
    }
    return ok && !pipeline_poisoned_;
  };
  struct SuperInFlightGuard {
    decltype(drain_super_in_flight)& drain;
    bool armed = true;
    ~SuperInFlightGuard() {
      if (armed) (void)drain();
    }
  } super_guard{drain_super_in_flight, true};

  auto fail_super = [&](const std::string& msg, bool already_drained = false) -> bool {
    super_guard.armed = false;
    if (!already_drained) (void)drain_super_in_flight();
    if (out_n_accepted) *out_n_accepted = 0;
    if (out_last_logits) out_last_logits->clear();
    if (out_next_tree) out_next_tree->M = 0;
    if (err) *err = msg;
    if (dspark_ && dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
    if (coll_launch_aborted_ || (dspark_ && dspark_->needs_recovery())) {
      recover_after_partial_launch_failure();
    } else if (!pipeline_poisoned_) {
      reset_kv();
    }
    return false;
  };
  auto check_ce = [&](cudaError_t ce, const char* what) -> bool {
    if (ce != cudaSuccess) {
      return fail_super(std::string("run_super_chunk_prefill: ") + what + ": " + cudaGetErrorString(ce));
    }
    return true;
  };

  const int chunk_end = start_pos + M_tot;
  const int eff_prompt_end = (prompt_end_pos > 0) ? std::max(prompt_end_pos, chunk_end) : chunk_end;
  const bool need_outputs = (out_last_logits != nullptr) || run_dspark || is_final;
  const bool ced_active = cfg_.ced_min && (eff_prompt_end > 0) && (!need_outputs || chunk_end >= eff_prompt_end);
  int cur_start = start_pos;
  int cur_len = M_tot;
  int row_base = 0;
  int active_kv_slot = -1;
  int active_comp_len = 0;
  int active_topk_k = 0;
  int super_topk_off = 0;
  int super_cand_off = 0;
  int cand_stride = 0;
  bool ced_skipped_tail = false;
  int take_dspark = 0;

  auto handoff_kv_between = [&](StageGpu& src, StageGpu& dst) -> bool {
    const int next_slot = Config::kv_source_of(dst.l_begin) >= 0
                              ? Config::kv_source_slot(Config::kv_source_of(dst.l_begin))
                              : -1;
    if (next_slot < 0 || next_slot != active_kv_slot || !src.compress_kv[next_slot] || !dst.compress_kv[next_slot]) return true;
    const int ratio = (next_slot < 3) ? 2 : 1;
    const int prev_rows = start_pos / ratio;
    const int new_rows = active_comp_len - prev_rows;
    if (new_rows <= 0) return true;
    int can_p2p = (dst.dev == src.dev) ? 1 : 0;
    if (!can_p2p) cudaDeviceCanAccessPeer(&can_p2p, dst.dev, src.dev);
    cudaSetDevice(src.dev);
    if (!check_ce(cudaStreamSynchronize(src.stream), "super handoff_kv sync")) return false;
    if (can_p2p == 1) {
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaMemcpyPeerAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, dst.dev,
                                        src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, src.dev,
                                        static_cast<size_t>(new_rows) * Config::kHeadDim * sizeof(uint16_t), dst.stream),
                    "super handoff P2P compress_kv") ||
          !check_ce(cudaMemcpyPeerAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, dst.dev,
                                        src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, src.dev,
                                        static_cast<size_t>(new_rows) * Config::kIndexHeadDim * sizeof(uint16_t), dst.stream),
                    "super handoff P2P index_k")) {
        return false;
      }
    } else {
      h_comp_kv_xfer_.resize(static_cast<size_t>(new_rows) * Config::kHeadDim);
      h_idx_k_xfer_.resize(static_cast<size_t>(new_rows) * Config::kIndexHeadDim);
      cudaSetDevice(src.dev);
      if (!check_ce(cudaMemcpy(h_comp_kv_xfer_.data(), src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                               h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                    "super handoff D2H compress_kv") ||
          !check_ce(cudaMemcpy(h_idx_k_xfer_.data(), src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                               h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                    "super handoff D2H index_k")) {
        return false;
      }
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaMemcpyAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                    h_comp_kv_xfer_.data(), h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                    "super handoff H2D compress_kv") ||
          !check_ce(cudaMemcpyAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                    h_idx_k_xfer_.data(), h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                    "super handoff H2D index_k")) {
        return false;
      }
    }
    return true;
  };

  auto run_super_group = [&](StageGpu* const* stp, int tp_n, TpepLaunchPool* pool, int n_layers,
                             bool need_host_export) -> bool {
    const int kLocalHeads = Config::kNumHeads / tp_n;
    const int kLocalGroups = Config::kOGroups / tp_n;
    const int kLocalWoK = kLocalGroups * Config::kOLoraRank;
    const int kLocalShInter = Config::kMoeInterDim / tp_n;
    __half* d_x_sup[4] = {};
    float* d_y_sup[4] = {};
    __half* d_h4_sup[4] = {};
    float* d_pre_sup[4] = {};
    float* d_next_pre_sup[4] = {};
    float* d_post_sup[4] = {};
    float* d_comb_sup[4] = {};
    for (int r = 0; r < tp_n; ++r) {
      auto& sl = find_gpu_slot(stp[r]);
      d_x_sup[r] = sl.d_x;
      d_y_sup[r] = sl.d_y;
      d_h4_sup[r] = sl.d_h4;
      d_pre_sup[r] = sl.d_pre;
      d_next_pre_sup[r] = sl.d_next_pre;
      d_post_sup[r] = sl.d_post;
      d_comb_sup[r] = sl.d_comb;
    }
    auto run_r = [&](auto&& fn) {
      if (tp_n > 1 && pool) {
        pool->run_parallel(fn);
      } else {
        for (int r = 0; r < tp_n; ++r) {
          cudaSetDevice(stp[r]->dev);
          fn(r);
        }
      }
    };

    // Wave G: Upload initial `(h4, pre)` ONCE per stage group when GPU-resident (eliminates 32-64 GiB PCIe traffic!)
    if (h4_gpu_resident && cur_len > 0) {
      cudaError_t up_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
      run_r([&](int r) {
        auto& st = *stp[r];
        cudaError_t ce = cudaMemcpyAsync(
            d_h4_sup[r] + static_cast<size_t>(row_base) * 4 * Config::kDim,
            sc.h_h4 + static_cast<size_t>(row_base) * 4 * Config::kDim,
            static_cast<size_t>(cur_len) * 4 * Config::kDim * sizeof(__half),
            cudaMemcpyHostToDevice, st.stream);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(
              d_pre_sup[r] + static_cast<size_t>(row_base) * 4,
              sc.h_pre.data() + static_cast<size_t>(row_base) * 4,
              static_cast<size_t>(cur_len) * 4 * sizeof(float),
              cudaMemcpyHostToDevice, st.stream);
        }
        const cudaError_t lce = cudaGetLastError();
        if (ce == cudaSuccess) ce = lce;
        up_ce[r] = ce;
      });
      for (int r = 0; r < tp_n; ++r) {
        if (!check_ce(up_ce[r], "super GPU-resident initial h4/pre H2D")) return false;
      }
    }

    auto prof_ms_sup = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) -> double {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double sum_attn_ms = 0.0, sum_sh_ms = 0.0, sum_moe_nv_ms = 0.0;
    double sum_laux_ms = 0.0, sum_raux_ms = 0.0, sum_cpu_ms = 0.0, sum_gc_ms = 0.0, sum_ar2_ms = 0.0, sum_wall_ms = 0.0;
    int prof_layers_ran = 0;
    int group_ran_max_m = 0;
    std::vector<int> aux_ran_max_m(local_aux_gpus_.size(), 0);
    auto sync_local_aux_preload = [&](LocalAuxGpu& aux, const char* where) -> bool {
      if (!aux.preload_dma_pending) return true;
      cudaSetDevice(aux.dev);
      cudaError_t pce = cudaSuccess;
      if (aux.preload_ev_recorded && aux.preload_done_ev != nullptr) {
        pce = cudaEventSynchronize(aux.preload_done_ev);
      } else if (aux.stream != nullptr) {
        pce = cudaStreamSynchronize(aux.stream);
      }
      if (pce != cudaSuccess && aux.stream != nullptr) {
        (void)cudaGetLastError();
        pce = cudaStreamSynchronize(aux.stream);
      }
      if (pce != cudaSuccess) {
        // Codex R2 P1-B: Preserve preload_dma_pending and poison pipeline if DMA cannot be confirmed drained!
        pipeline_poisoned_ = true;
        return fail_super(std::string("LocalAux preload sync failed (") + where + ") on GPU " +
                          std::to_string(aux.dev) + ": " + cudaGetErrorString(pce));
      }
      aux.preload_dma_pending = false;
      aux.preload_ev_recorded = false;
      aux.preload_src_rank = -1;
      return true;
    };
    // Extreme Squeeze: Pre-size LocalAux (d_x, d_y, h_y_pin) ONCE before Layer 0 so Phase-1 P2P X-slice
    // streaming overlaps 100% with Attention/SharedFFN with zero mid-layer cudaMalloc!
    if (tp_n == 4 && ep_aux_mode_ && !local_aux_gpus_.empty()) {
      const size_t x_b_tot = static_cast<size_t>(M_tot) * Config::kDim * sizeof(__half);
      const size_t y_b_tot = static_cast<size_t>(M_tot) * Config::kDim * sizeof(float);
      for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
        auto& aux = *local_aux_gpus_[a];
        if (M_tot <= aux.max_m && aux.d_x && aux.d_y && aux.h_y_pin) continue;
        cudaSetDevice(aux.dev);
        if (aux.p2p_read_ev && aux.p2p_read_pending) {
          if (!check_ce(cudaEventSynchronize(aux.p2p_read_ev), "pre-size LocalAux p2p_read sync")) return false;
          aux.p2p_read_pending = false;
        }
        if (aux.p2p_sup_read_ev && aux.p2p_sup_read_pending) {
          if (!check_ce(cudaEventSynchronize(aux.p2p_sup_read_ev), "pre-size LocalAux p2p_sup_read sync")) return false;
          aux.p2p_sup_read_pending = false;
        }
        if (!sync_local_aux_preload(aux, "pre-size realloc")) return false;
        __half* new_dx = nullptr;
        float* new_dy = nullptr;
        float* new_hy = nullptr;
        auto try_pre_aux = [&]() -> bool {
          if (cudaMalloc(&new_dx, x_b_tot) == cudaSuccess && new_dx &&
              cudaMalloc(&new_dy, y_b_tot) == cudaSuccess && new_dy &&
              cudaMallocHost(&new_hy, y_b_tot) == cudaSuccess && new_hy) {
            return true;
          }
          (void)cudaGetLastError();
          if (new_dx) { cudaFree(new_dx); new_dx = nullptr; }
          if (new_dy) { cudaFree(new_dy); new_dy = nullptr; }
          if (new_hy) { cudaFreeHost(new_hy); new_hy = nullptr; }
          return false;
        };
        bool ok_pre = try_pre_aux();
        if (!ok_pre && (aux.d_x || aux.d_y || aux.h_y_pin)) {
          if (aux.stream) (void)cudaStreamSynchronize(aux.stream);
          if (aux.d_x) { cudaFree(aux.d_x); aux.d_x = nullptr; }
          if (aux.d_y) { cudaFree(aux.d_y); aux.d_y = nullptr; }
          if (aux.h_y_pin) { cudaFreeHost(aux.h_y_pin); aux.h_y_pin = nullptr; }
          aux.max_m = 0;
          ok_pre = try_pre_aux();
        }
        if (ok_pre) {
          if (aux.d_x) cudaFree(aux.d_x);
          if (aux.d_y) cudaFree(aux.d_y);
          if (aux.h_y_pin) cudaFreeHost(aux.h_y_pin);
          aux.d_x = new_dx;
          aux.d_y = new_dy;
          aux.h_y_pin = new_hy;
          aux.max_m = M_tot;
        }
      }
    }
    bool prev_layer_phase3_async = false;
    bool super_y_cold_h2d_pending = false;
    static const bool remote_preload_env = []() {
      if (const char* e = std::getenv("VXDS_REMOTE_PRELOAD"); e && *e) return std::atoi(e) != 0;
      return true;
    }();
    static const bool local_aux_preload_env = []() {
      if (const char* e = std::getenv("VXDS_LOCAL_AUX_PRELOAD"); e && *e) return std::atoi(e) != 0;
      return true;
    }();
    static const bool sup_inter_layer_async_env = []() {
      if (const char* e = std::getenv("VXDS_SUPER_ASYNC_LAYERS"); e && *e) return std::atoi(e) != 0;
      return true;
    }();

    for (int li = 0; li < n_layers; ++li) {
      const int l = stp[0]->layers[static_cast<size_t>(li)].layer_id;
      const auto lp_t0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      double lp_attn_ms = 0.0, lp_sh_ms = 0.0, lp_moe_nv_ms = 0.0;
      double lp_laux_ms = 0.0, lp_raux_ms = 0.0, lp_cpu_ms = 0.0, lp_gc_ms = 0.0, lp_ar2_ms = 0.0;

      auto sync_super_streams = [&]() -> cudaError_t {
        cudaError_t first_ce = cudaSuccess;
        for (int r = 0; r < tp_n; ++r) {
          cudaError_t rce = cudaSetDevice(stp[r]->dev);
          if (rce == cudaSuccess) {
            if (stp[r]->stream) {
              const cudaError_t ce = cudaStreamSynchronize(stp[r]->stream);
              if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
            }
            if (stp[r]->aux_stream) {
              const cudaError_t ce = cudaStreamSynchronize(stp[r]->aux_stream);
              if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
            }
            if (stp[r]->d2h_stream) {
              const cudaError_t ce = cudaStreamSynchronize(stp[r]->d2h_stream);
              if (ce != cudaSuccess && rce == cudaSuccess) rce = ce;
            }
          }
          const cudaError_t lce = cudaGetLastError();
          if (rce == cudaSuccess) rce = lce;
          if (rce != cudaSuccess && first_ce == cudaSuccess) first_ce = rce;
        }
        return first_ce;
      };
      // Codex R13 P0-1: Per-worker CUDA submission error collection across ALL Super-Chunk L20 & split TP phases!
      cudaError_t sc_rank_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
      auto clear_sc_rank_ce = [&]() {
        for (int r = 0; r < 4; ++r) sc_rank_ce[r] = cudaSuccess;
      };
      auto rec_sc_ce = [&](int r, cudaError_t ce) {
        if (ce != cudaSuccess && sc_rank_ce[r] == cudaSuccess) sc_rank_ce[r] = ce;
      };
      auto check_sc_rank_ce = [&](const char* what) -> bool {
        int codes[4] = {static_cast<int>(sc_rank_ce[0]), static_cast<int>(sc_rank_ce[1]),
                        static_cast<int>(sc_rank_ce[2]), static_cast<int>(sc_rank_ce[3])};
        int fail_r = -1;
        const int first_err = ds41_first_rank_cuda_error(codes, tp_n, &fail_r);
        if (first_err != 0) {
          (void)sync_super_streams();
          return fail_super(std::string("CUDA ") + what + " failed on L" + std::to_string(l) +
                            " rank " + std::to_string(fail_r) + ": " +
                            cudaGetErrorString(static_cast<cudaError_t>(first_err)));
        }
        return true;
      };

      // Always pre-populate L20 global KV + index_k for the entire super-chunk in sub-chunks (guarantees fixed comp_len == chunk_end & CED-min exactness!)
      // Codex R12 P0-1 + R13 P0-1: Collect ALL worker CUDA submission errors AND resolve TP4 cuBLAS F32 runtime
      // consensus BEFORE committing index_k / compress_kv or marking active_comp_len / skip_kv_l20!
      bool skip_kv_l20 = false;
      if (l == Config::kCandidateSourceLayer) {
        bool l20_allow_cb = true;
        for (int off = 0; off < cur_len; off += m_attn) {
          const int mc = std::min(m_attn, cur_len - off);
          const int sub_pos = cur_start + off;
          const int row_abs = row_base + off;
          bool l20_cb_fail[4] = {false, false, false, false};
          for (int attempt = 0; attempt < 2; ++attempt) {
            clear_sc_rank_ce();
            for (int r = 0; r < 4; ++r) l20_cb_fail[r] = false;
            run_r([&](int r) {
              auto& st = *stp[r];
              auto& ly = st.layers[static_cast<size_t>(li)];
              if (attempt == 0) {
                if (h4_gpu_resident) {
                  rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, d_h4_sup[r] + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                               static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, st.stream));
                  rec_sc_ce(r, cudaMemcpyAsync(st.d_pre_mix, d_pre_sup[r] + static_cast<size_t>(row_abs) * 4,
                                               static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st.stream));
                } else {
                  rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, sc.h_h4 + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                               static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyHostToDevice, st.stream));
                  rec_sc_ce(r, cudaMemcpyAsync(st.d_pre_mix, sc.h_pre.data() + static_cast<size_t>(row_abs) * 4,
                                               static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyHostToDevice, st.stream));
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                run_l20_kv_proj_on_stage(st, ly, mc, l20_allow_cb,
                                         (tp_n == 4 && l20_allow_cb) ? &l20_cb_fail[r] : nullptr);
              }
              rec_sc_ce(r, cudaGetLastError());
            });
            if (!check_sc_rank_ce("super L20 KV projection")) return false;
            if (tp_n != 4) break;
            const Ds41CublasRuntimeAction l20_act =
                ds41_resolve_tp4_cublas_runtime_failure(l20_cb_fail, 4, cfg_.strict_lossless);
            if (l20_act == Ds41CublasRuntimeAction::Proceed) break;
            if (l20_act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
              (void)sync_super_streams();
              return fail_super("CUDA TP4 strict_lossless super-chunk L20 KV precompute cuBLAS runtime failure");
            }
            const cudaError_t sce = sync_super_streams();
            if (sce != cudaSuccess) {
              return fail_super(std::string("CUDA TP4 super-chunk L20 KV precompute retry sync failed: ") +
                                cudaGetErrorString(sce));
            }
            l20_allow_cb = false;
          }
          clear_sc_rank_ce();
          run_r([&](int r) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(li)];
            rec_sc_ce(r, run_l20_kv_commit_on_stage(st, ly, mc, sub_pos));
          });
          if (!check_sc_rank_ce("super L20 KV commit")) return false;
        }
        active_kv_slot = Config::kv_source_slot(l);
        active_comp_len = chunk_end;
        skip_kv_l20 = true;
      }

      if (ced_active && l >= Config::kCandidateSourceLayer) {
        const int k_dec = l - Config::kCandidateSourceLayer;
        const int need_begin = std::max(cur_start, eff_prompt_end - Config::kSlidingWindow * (20 - k_dec));
        if (need_begin >= chunk_end) {
          kv_ced_pruned_ = true;
          kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, eff_prompt_end);
          ced_skipped_tail = true;
          break;
        }
        if (need_begin > cur_start) {
          kv_ced_pruned_ = true;
          kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, eff_prompt_end);
          const int drop = need_begin - cur_start;
          row_base += drop;
          cur_start = need_begin;
          cur_len = chunk_end - need_begin;
          if (l > Config::kCandidateSourceLayer) super_cand_off += drop;
          if (!Config::is_index_source(l)) super_topk_off += drop;
        }
        if (l == Config::kCandidateSourceLayer) super_cand_off = 0;
        if (Config::is_index_source(l)) super_topk_off = 0;
      }

      const int ratio = Config::compress_ratio(l);
      const int kvs_layer = (ratio > 0) ? Config::kv_source_of(l) : -1;
      const int kv_slot = (kvs_layer >= 0) ? Config::kv_source_slot(kvs_layer) : -1;
      const int eng_i = Config::engram_index(l);
      const bool l20_need_cand = (l == Config::kCandidateSourceLayer &&
                                  chunk_end > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize);
      if (l20_need_cand) {
        cand_stride = chunk_end;
        sc.h_cand.resize(static_cast<size_t>(cur_len) * static_cast<size_t>(cand_stride));
      }
      if (l >= 37 && l <= 39) {
        take_dspark = std::min(cur_len, Config::kSlidingWindow);
      }

      // ---- PHASE 1: Sub-chunked Attention (`m_attn <= 512`, double-buffered!) + FFN Pre-Norm + Shared Expert + Router ----
      // + Extreme Squeeze 4-Way Pipelined X-Slice Preload to LocalAux (P2P) AND RemoteAux (40GbE RDMA) during Phase 1!
      if (eng_i >= 0 && has_engram_ && super_engram_in_flight && engram_pool_) {
        const auto mp_ew0 = do_mprof_sup ? std::chrono::steady_clock::now() : lp_t0;
        engram_pool_->wait_layer(eng_i);
        if (eng_i == 1) super_engram_in_flight = false;
        if (do_mprof_sup) micro_prof_.prefill.engram_us += sup_us(mp_ew0, std::chrono::steady_clock::now());
      }
      const size_t rel_l_sup = static_cast<size_t>(l - cfg_.l_begin);
      const bool layer_may_remote =
          (tp_n == 4 && ep_aux_mode_ && remote_aux_ != nullptr && remote_aux_->is_ready() &&
           (rel_l_sup >= layer_has_remote_aux_.size() || layer_has_remote_aux_[rel_l_sup] != 0));
      const bool layer_may_local_aux =
          (tp_n == 4 && ep_aux_mode_ && !local_aux_gpus_.empty() &&
           (rel_l_sup >= layer_has_local_aux_.size() || layer_has_local_aux_[rel_l_sup] != 0));
      const bool prefetch_x_d2h = (sc.h_x_cpu != nullptr) && (layer_may_remote || cpu_moe_max_nt() > 0);
      // P0-2: Gate RemoteAux X-slice preload on negotiated worker capability (`supports_preload_x()`)!
      const bool can_preload_remote =
          remote_preload_env && layer_may_remote && prefetch_x_d2h && remote_aux_->supports_preload_x();

      std::vector<Ds41LocalAuxSuperRoute> aux_pre_rt(local_aux_gpus_.size());
      std::vector<bool> aux_x_preloaded(local_aux_gpus_.size(), false);
      if (local_aux_preload_env && layer_may_local_aux) {
        for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
          auto& aux = *local_aux_gpus_[a];
          aux_pre_rt[a] = ds41_resolve_local_aux_super_route(
              /*active=*/true, aux_p2p_enabled_, tp_n,
              aux.p2p_from_st0, aux.p2p_to_st0, aux.p2p_read_ev != nullptr,
              aux.p2p_sup_rank, aux.p2p_from_sup_rank, aux.p2p_sup_read_ev != nullptr);
          if (aux_pre_rt[a].x_src_rank >= 0 && aux.d_x != nullptr && aux.max_m >= cur_len) {
            aux_x_preloaded[a] = true;
          }
        }
      }
      int prev_pre_off = -1;
      int prev_pre_mc = 0;
      int remote_preloaded_rows = 0;

      for (int off = 0; off < cur_len; off += m_attn) {
        const int mc = std::min(m_attn, cur_len - off);
        const int sub_pos = cur_start + off;
        const int row_abs = row_base + off;
        const int sub_buf = (off / m_attn) & 1;

        uint16_t* eng_buf = nullptr;
        size_t eng_bytes = 0;
        if (eng_i >= 0 && has_engram_) {
          eng_buf = sc.h_eng_super[eng_i] + static_cast<size_t>(row_abs) * EngramHostRuntime::kOutDim;
          eng_bytes = static_cast<size_t>(mc) * EngramHostRuntime::kOutDim * sizeof(uint16_t);
        }

        const auto& ly0 = stp[0]->layers[static_cast<size_t>(li)];
        const int old_cnt_ov = (ced_active && l >= Config::kCandidateSourceLayer)
                                   ? ((ly0.win_kv_end_pos == sub_pos)
                                          ? std::min(ly0.win_kv_valid_pos, Config::kSlidingWindow)
                                          : 0)
                                   : -1;
        const int old_cnt = (old_cnt_ov >= 0) ? old_cnt_ov : std::min(sub_pos, Config::kSlidingWindow);
        const int win_len = old_cnt + mc;
        const int win_cols = std::min(win_len, Config::kSlidingWindow);
        const int prev_comp = (ratio > 0) ? (sub_pos / ratio) : 0;
        const bool use_full_l20_comp = (l >= Config::kCandidateSourceLayer);
        const int comp_len_sub = (ratio > 0)
                                     ? (use_full_l20_comp ? chunk_end : ((sub_pos + mc) / ratio))
                                     : 0;
        const int new_comp = (ratio > 0 && !skip_kv_l20) ? (comp_len_sub - prev_comp) : 0;
        const int k_sel_sub = (ratio > 0 && comp_len_sub > 0) ? std::min(Config::kIndexTopK, comp_len_sub) : 0;
        const int reuse_topk_k = (ratio > 0 && !Config::is_index_source(l) && active_topk_k > 0)
                                     ? active_topk_k
                                     : k_sel_sub;

        const int32_t* h_topk_src = nullptr;
        if (ratio > 0 && !Config::is_index_source(l) && reuse_topk_k > 0) {
          if (reuse_topk_k == Config::kIndexTopK) {
            h_topk_src = sc.h_topk.data() + static_cast<size_t>(super_topk_off + off) * Config::kIndexTopK;
          } else {
            sc.h_topk_sub.resize(static_cast<size_t>(mc) * reuse_topk_k);
            for (int r_i = 0; r_i < mc; ++r_i) {
              std::memcpy(sc.h_topk_sub.data() + static_cast<size_t>(r_i) * reuse_topk_k,
                          sc.h_topk.data() + static_cast<size_t>(super_topk_off + off + r_i) * Config::kIndexTopK,
                          static_cast<size_t>(reuse_topk_k) * sizeof(int32_t));
            }
            h_topk_src = sc.h_topk_sub.data();
          }
        }
        const bool need_cand_upload = (ratio > 0 && Config::is_index_source(l) && l > Config::kCandidateSourceLayer &&
                                       comp_len_sub > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize &&
                                       !sc.h_cand.empty());

        cudaError_t mh_rank_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
        bool sc_allow_cb_sm = true;
        bool sc_allow_cb_aux = true;
        bool sc_allow_cb_f32 = true;
        bool sc_sm_cb_fail[4] = {false, false, false, false};
        bool sc_aux_cb_fail[4] = {false, false, false, false};
        bool sc_f32_cb_fail[4] = {false, false, false, false};

        // Codex R12 P1-2 + R13 P0-1: Stage 1 — Load h4/pre_mix + Engram projection consensus BEFORE irreversible `d_h4` add!
        clear_sc_rank_ce();
        run_r([&](int r) {
          auto& st = *stp[r];
          cudaStream_t sm = st.stream;
          if (off > 0) rec_sc_ce(r, cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0));
          if (sc_rank_ce[r] == cudaSuccess) {
            if (h4_gpu_resident) {
              rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, d_h4_sup[r] + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, sm));
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_pre_mix, d_pre_sup[r] + static_cast<size_t>(row_abs) * 4,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, sm));
              }
            } else {
              rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, sc.h_h4 + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyHostToDevice, sm));
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_pre_mix, sc.h_pre.data() + static_cast<size_t>(row_abs) * 4,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyHostToDevice, sm));
              }
            }
          }
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super Stage 1 h4/pre load")) return false;
        if (eng_buf != nullptr) {
          for (int attempt = 0; attempt < 2; ++attempt) {
            clear_sc_rank_ce();
            for (int r = 0; r < 4; ++r) sc_sm_cb_fail[r] = false;
            run_r([&](int r) {
              auto& st = *stp[r];
              auto& ly = st.layers[static_cast<size_t>(li)];
              cudaStream_t sm = st.stream;
              if (attempt == 0) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_eng_in, eng_buf, eng_bytes, cudaMemcpyHostToDevice, sm));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                dispatch_linear_quant(ly.eng_wkv_q8p, st.d_eng_in, ly.eng_wkv_w, ly.eng_wkv_s, st.d_eng_kv,
                                      mc, 5 * Config::kDim, EngramHostRuntime::kOutDim, sm, sc_allow_cb_sm,
                                      (tp_n == 4 && sc_allow_cb_sm) ? &sc_sm_cb_fail[r] : nullptr);
              }
              rec_sc_ce(r, cudaGetLastError());
            });
            if (!check_sc_rank_ce("super Stage 1 Engram projection")) return false;
            if (tp_n != 4) break;
            const Ds41CublasRuntimeAction eng_act =
                ds41_resolve_tp4_cublas_runtime_failure(sc_sm_cb_fail, 4, cfg_.strict_lossless);
            if (eng_act == Ds41CublasRuntimeAction::Proceed) break;
            if (eng_act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
              (void)sync_super_streams();
              return fail_super(std::string("CUDA TP4 strict_lossless super-chunk Engram cuBLAS runtime failure on L") +
                                std::to_string(l));
            }
            const cudaError_t sce = sync_super_streams();
            if (sce != cudaSuccess) {
              return fail_super(std::string("CUDA TP4 super-chunk Engram retry sync failed on L") +
                                std::to_string(l) + ": " + cudaGetErrorString(sce));
            }
            sc_allow_cb_sm = false;
          }
          clear_sc_rank_ce();
          run_r([&](int r) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(li)];
            kern::launch_engram_gate_add_sm70(st.d_h4, st.d_eng_kv, ly.eng_q_w, ly.eng_k_w, nullptr,
                                              mc, Config::kDim, Config::kRmsNormEps, Config::kEngramClampVal, st.stream);
            rec_sc_ce(r, cudaGetLastError());
          });
          if (!check_sc_rank_ce("super Stage 1 Engram gate_add")) return false;
        }

        // Stage 2a: L37..39 main hiddens + mHC mix + pre-RMSNorm (`st.d_x`).
        clear_sc_rank_ce();
        run_r([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(li)];
          cudaStream_t sm = st.stream;
          if (l >= 37 && l <= 39 && st.d_main_hiddens != nullptr && take_dspark > 0) {
            const int tail_begin = cur_len - take_dspark;
            const int ov_lo = std::max(off, tail_begin);
            const int ov_hi = std::min(off + mc, cur_len);
            if (ov_hi > ov_lo) {
              const int src_row = ov_lo - off;
              const int dst_row = ov_lo - tail_begin;
              const int ov_n = ov_hi - ov_lo;
              kern::launch_mhc_mean(st.d_h4 + static_cast<size_t>(src_row) * 4 * Config::kDim, st.d_sub, ov_n, Config::kDim, sm);
              mh_rank_ce[r] = cudaMemcpy2DAsync(st.d_main_hiddens + static_cast<size_t>(dst_row) * (3 * Config::kDim) +
                                                    static_cast<size_t>(l - 37) * Config::kDim,
                                                3 * Config::kDim * sizeof(__half),
                                                st.d_sub, Config::kDim * sizeof(__half),
                                                Config::kDim * sizeof(__half), ov_n, cudaMemcpyDeviceToDevice, sm);
              rec_sc_ce(r, mh_rank_ce[r]);
            }
          }
          if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaEventRecord(st.h4_ready_ev, sm));
          if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(st.aux_stream, st.h4_ready_ev, 0));
          if (sc_rank_ce[r] == cudaSuccess) {
            kern::launch_mhc_mix_sinkhorn(st.d_h4, ly.hc_attn_fn, ly.hc_attn_scale, ly.hc_attn_base,
                                          st.d_next_pre, st.d_post, st.d_comb, st.d_mhc_scratch, mc, Config::kDim, st.aux_stream);
            rec_sc_ce(r, cudaEventRecord(st.mhc_ready_ev, st.aux_stream));
          }
          if (sc_rank_ce[r] == cudaSuccess) {
            kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, ly.attn_norm, st.d_x, mc, Config::kDim, Config::kRmsNormEps, sm);
          }
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super Stage 2a attn prep / mHC mix")) return false;

        // Stage 2b (Codex R13 P1-1): Pure-scratch pre-KV projections (`wkv`, `comp_wkv`/`comp_wgate`, `wq_a`, `wq_b`, `idx_wqb`)
        // using shared `Ds41PreKvCublasRetryState` (4 attempts = 3 independent cuBLAS paths + 1 all-native pass) BEFORE KV commit!
        Ds41PreKvCublasRetryState sc_prekv_retry{sc_allow_cb_sm, sc_allow_cb_aux, sc_allow_cb_f32, 0};
        for (int attempt = 0; attempt < kDs41PreKvMaxAttempts; ++attempt) {
          clear_sc_rank_ce();
          for (int r = 0; r < 4; ++r) {
            sc_sm_cb_fail[r] = false;
            sc_aux_cb_fail[r] = false;
            sc_f32_cb_fail[r] = false;
          }
          run_r([&](int r) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(li)];
            cudaStream_t sm = st.stream;
            bool* const sm_cb = (tp_n == 4 && sc_allow_cb_sm) ? &sc_sm_cb_fail[r] : nullptr;
            bool* const aux_cb = (tp_n == 4 && sc_allow_cb_aux) ? &sc_aux_cb_fail[r] : nullptr;
            bool* const f32_cb = (tp_n == 4 && sc_allow_cb_f32) ? &sc_f32_cb_fail[r] : nullptr;

            if (attempt == 0) {
              rec_sc_ce(r, cudaEventRecord(st.x_ready_ev, sm));
              if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(st.aux_stream, st.x_ready_ev, 0));
            }
            if (sc_rank_ce[r] == cudaSuccess) {
              dispatch_linear_quant(ly.wkv_q8p, st.d_x, ly.wkv_w, ly.wkv_s, st.d_kv, mc, Config::kHeadDim, Config::kDim,
                                    st.aux_stream, sc_allow_cb_aux, aux_cb);
              if (ratio > 0 && Config::is_kv_source(l) && !skip_kv_l20) {
                if (ratio == 1) {
                  if (new_comp > 0) {
                    kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, mc, Config::kHeadDim, Config::kDim,
                                                 st.aux_stream, sc_allow_cb_f32, f32_cb);
                  }
                } else {
                  kern::launch_linear_f32_sm70(st.d_x, ly.comp_wkv, st.d_comp_kv_f32, mc, Config::kHeadDim, Config::kDim,
                                               st.aux_stream, sc_allow_cb_f32, f32_cb);
                  if (!sc_f32_cb_fail[r]) {
                    kern::launch_linear_f32_sm70(st.d_x, ly.comp_wgate, st.d_comp_sc_f32, mc, Config::kHeadDim, Config::kDim,
                                                 st.aux_stream, sc_allow_cb_f32, f32_cb);
                  }
                }
              }
              dispatch_linear_quant(ly.wq_a_q8p, st.d_x, ly.wq_a_w, ly.wq_a_s, st.d_qr, mc, Config::kQLoraRank, Config::kDim,
                                    sm, sc_allow_cb_sm, sm_cb);
              if (!sc_sm_cb_fail[r]) {
                kern::launch_rmsnorm_f16(st.d_qr, ly.q_norm, st.d_qr, mc, Config::kQLoraRank, Config::kRmsNormEps, sm);
                dispatch_linear_quant(ly.wq_b_q8p, st.d_qr, ly.wq_b_w, ly.wq_b_s, st.d_q, mc,
                                      kLocalHeads * Config::kHeadDim, Config::kQLoraRank, sm, sc_allow_cb_sm, sm_cb);
              }
              if (!sc_sm_cb_fail[r] && ratio > 0 && Config::is_index_source(l) && comp_len_sub > 0) {
                dispatch_linear_quant(ly.idx_wqb_q8p, st.d_qr, ly.idx_wqb_w, ly.idx_wqb_s, st.d_idx_q,
                                      mc, Config::kIndexNumHeads * Config::kIndexHeadDim, Config::kQLoraRank, sm,
                                      sc_allow_cb_sm, sm_cb);
              }
            }
            rec_sc_ce(r, cudaGetLastError());
          });
          if (!check_sc_rank_ce("super Stage 2b pre-KV attention projections")) return false;
          if (tp_n != 4) break;
          const Ds41PreKvRetryDecision dec = ds41_step_prekv_cublas_retry(
              &sc_prekv_retry, sc_sm_cb_fail, sc_aux_cb_fail, sc_f32_cb_fail, cfg_.strict_lossless);
          if (dec == Ds41PreKvRetryDecision::Proceed) break;
          if (dec == Ds41PreKvRetryDecision::Fail) {
            (void)sync_super_streams();
            return fail_super(std::string("CUDA TP4 super-chunk cuBLAS pre-KV attention runtime failure on L") +
                              std::to_string(l));
          }
          const cudaError_t sce = sync_super_streams();
          if (sce != cudaSuccess) {
            return fail_super(std::string("CUDA TP4 super-chunk pre-KV attention retry sync failed on L") +
                              std::to_string(l) + ": " + cudaGetErrorString(sce));
          }
          sc_allow_cb_sm = sc_prekv_retry.allow_dense_sm;
          sc_allow_cb_aux = sc_prekv_retry.allow_dense_aux;
          sc_allow_cb_f32 = sc_prekv_retry.allow_f32;
        }

        // Stage 3: KV cache commit + Indexer + CSA2 Sparse Attention + RoPE/FP8 quant (ZERO cuBLAS calls!).
        clear_sc_rank_ce();
        run_r([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(li)];
          cudaStream_t sm = st.stream;
          const float* rcos = (ratio > 0) ? st.rope_comp_cos : st.rope_base_cos;
          const float* rsin = (ratio > 0) ? st.rope_comp_sin : st.rope_base_sin;

          dispatch_kv_rmsnorm_rope_fp8(st.d_kv, ly.kv_norm, rcos, rsin, mc,
                                       Config::kHeadDim, Config::kRopeHeadDim, Config::kRmsNormEps,
                                       sub_pos, 1, false, st.aux_stream);
          kern::launch_window_kv_gather_commit_sm70(st.d_kv, ly.win_kv_cache, nullptr,
                                                    st.d_win_cat, st.d_win_idxs, mc, sub_pos,
                                                    Config::kSlidingWindow, Config::kHeadDim, st.aux_stream, old_cnt_ov);
          ly.win_kv_valid_pos = std::min(Config::kSlidingWindow, old_cnt + mc);
          ly.win_kv_end_pos = sub_pos + mc;

          if (ratio > 0 && Config::is_kv_source(l) && !skip_kv_l20) {
            if (ratio == 1) {
              if (new_comp > 0) {
                kern::launch_rmsnorm_f32_to_f16(st.d_comp_kv_f32, ly.comp_norm, st.d_comp_lat, mc, Config::kHeadDim, Config::kRmsNormEps, st.aux_stream);
              }
            } else {
              kern::launch_csa2_compress_r2_pool(st.d_comp_kv_f32, st.d_comp_sc_f32, ly.comp_norm,
                                                 ly.comp_kv_state, ly.comp_sc_state, nullptr, nullptr,
                                                 st.d_comp_lat, mc, sub_pos, Config::kHeadDim, Config::kRmsNormEps, st.aux_stream);
            }
            if (new_comp > 0) {
              __half* ik_dst = st.index_k[kv_slot] + static_cast<size_t>(prev_comp) * Config::kIndexHeadDim;
              kern::launch_linear_f16_sm70(st.d_comp_lat, ly.idx_wk, nullptr, ik_dst, new_comp, Config::kIndexHeadDim, Config::kHeadDim, st.aux_stream);
              kern::launch_rmsnorm_f16(ik_dst, ly.idx_k_norm, ik_dst, new_comp, Config::kIndexHeadDim, Config::kRmsNormEps, st.aux_stream);
              kern::launch_apply_rope_f16(ik_dst, rcos, rsin, new_comp, 1, Config::kIndexHeadDim, Config::kRopeHeadDim,
                                          prev_comp * ratio, ratio, false, st.aux_stream);
              kern::launch_act_quant_fp4_inplace(ik_dst, new_comp, Config::kIndexHeadDim, 32, false, st.aux_stream);

              __half* ckv_dst = st.compress_kv[kv_slot] + static_cast<size_t>(prev_comp) * Config::kHeadDim;
              rec_sc_ce(r, cudaMemcpyAsync(ckv_dst, st.d_comp_lat, static_cast<size_t>(new_comp) * Config::kHeadDim * sizeof(__half),
                                           cudaMemcpyDeviceToDevice, st.aux_stream));
              if (sc_rank_ce[r] == cudaSuccess) {
                kern::launch_apply_rope_f16(ckv_dst, rcos, rsin, new_comp, 1, Config::kHeadDim, Config::kRopeHeadDim,
                                            prev_comp * ratio, ratio, false, st.aux_stream);
                kern::launch_act_quant_fp4_inplace(ckv_dst, new_comp, Config::kHeadDim, Config::kCompressKvGroupSize, true, st.aux_stream);
              }
            }
          }
          if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaEventRecord(st.kv_ready_ev, st.aux_stream));

          if (sc_rank_ce[r] == cudaSuccess) {
            kern::launch_apply_rope_f16(st.d_q, rcos, rsin, mc, kLocalHeads, Config::kHeadDim,
                                        Config::kRopeHeadDim, sub_pos, 1, false, sm);
          }

          const __half* comp_kv_ptr = nullptr;
          int total_topk = win_cols;
          int32_t* attn_idxs = st.d_win_idxs;
          bool kv_waited = false;

          if (sc_rank_ce[r] == cudaSuccess && ratio > 0) {
            if (Config::is_index_source(l) && comp_len_sub > 0) {
              kern::launch_apply_rope_f16(st.d_idx_q, rcos, rsin, mc, Config::kIndexNumHeads, Config::kIndexHeadDim,
                                          Config::kRopeHeadDim, sub_pos, 1, false, sm);
              kern::launch_act_quant_fp4_inplace(st.d_idx_q, mc, Config::kIndexNumHeads * Config::kIndexHeadDim, 32, false, sm);
              kern::launch_linear_f16_to_f32_sm70(st.d_x, ly.idx_weights_proj, st.d_idx_w, mc, Config::kIndexNumHeads, Config::kDim, sm);
              rec_sc_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
              kv_waited = true;

              const uint8_t* cmask = nullptr;
              if (sc_rank_ce[r] == cudaSuccess && need_cand_upload) {
                rec_sc_ce(r, cudaMemcpyAsync(st.candidate_mask,
                                             sc.h_cand.data() + static_cast<size_t>(super_cand_off + off) * static_cast<size_t>(cand_stride),
                                             static_cast<size_t>(mc) * static_cast<size_t>(cand_stride), cudaMemcpyHostToDevice, sm));
                cmask = st.candidate_mask;
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                kern::launch_csa2_indexer_score(st.d_idx_q, st.index_k[kv_slot], st.d_idx_w, cmask, st.d_idx_scores,
                                                mc, sub_pos, comp_len_sub, ratio, Config::kIndexNumHeads, Config::kIndexHeadDim, sm);
                if (l == Config::kCandidateSourceLayer) {
                  kern::launch_csa2_select_candidates(st.d_idx_scores, st.candidate_mask, mc, sub_pos, comp_len_sub, ratio,
                                                      Config::kCandidateTopKBlocks, Config::kCandidateBlockSize, sm);
                  if (r == 0 && l20_need_cand) {
                    rec_sc_ce(r, cudaMemcpyAsync(sc.h_cand.data() + static_cast<size_t>(off) * static_cast<size_t>(cand_stride),
                                                 st.candidate_mask, static_cast<size_t>(mc) * static_cast<size_t>(cand_stride),
                                                 cudaMemcpyDeviceToHost, sm));
                  }
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                // Store RAW compressed indices (offset = 0) so reuse layers apply their exact `win_len` via `topk_idx_delta`!
                kern::launch_csa2_indexer_topk(st.d_idx_scores, st.shared_topk_idxs, mc, sub_pos, comp_len_sub, ratio,
                                               k_sel_sub, /*offset=*/0, sm);
                if (r == 0) {
                  if (k_sel_sub == Config::kIndexTopK) {
                    rec_sc_ce(r, cudaMemcpyAsync(sc.h_topk.data() + static_cast<size_t>(off) * Config::kIndexTopK,
                                                 st.shared_topk_idxs, static_cast<size_t>(mc) * Config::kIndexTopK * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, sm));
                  } else {
                    sc.h_topk_sub.resize(static_cast<size_t>(mc) * k_sel_sub);
                    rec_sc_ce(r, cudaMemcpyAsync(sc.h_topk_sub.data(), st.shared_topk_idxs,
                                                 static_cast<size_t>(mc) * k_sel_sub * sizeof(int32_t), cudaMemcpyDeviceToHost, sm));
                  }
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                comp_kv_ptr = st.compress_kv[kv_slot];
                total_topk = win_cols + k_sel_sub;
                kern::launch_concat_attn_idxs(st.d_win_idxs, win_cols, st.shared_topk_idxs, k_sel_sub,
                                              st.d_full_idxs, mc, sm, win_len);
                attn_idxs = st.d_full_idxs;
              }
            } else if (!Config::is_index_source(l) && reuse_topk_k > 0 && h_topk_src != nullptr) {
              rec_sc_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
              kv_waited = true;
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.shared_topk_idxs, h_topk_src,
                                             static_cast<size_t>(mc) * reuse_topk_k * sizeof(int32_t), cudaMemcpyHostToDevice, sm));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                comp_kv_ptr = st.compress_kv[kv_slot];
                total_topk = win_cols + reuse_topk_k;
                kern::launch_concat_attn_idxs(st.d_win_idxs, win_cols, st.shared_topk_idxs, reuse_topk_k,
                                              st.d_full_idxs, mc, sm, win_len);
                attn_idxs = st.d_full_idxs;
              }
            }
          }

          if (sc_rank_ce[r] == cudaSuccess && !kv_waited) rec_sc_ce(r, cudaStreamWaitEvent(sm, st.kv_ready_ev, 0));
          if (sc_rank_ce[r] == cudaSuccess) {
            kern::launch_csa2_sparse_attn_sm70(st.d_q, st.d_win_cat, win_len, comp_kv_ptr,
                                               (comp_kv_ptr != nullptr) ? std::max(comp_len_sub, active_comp_len) : 0,
                                               ly.attn_sink, attn_idxs, st.d_attn_o,
                                               mc, kLocalHeads, Config::kHeadDim, total_topk,
                                               1.0f / std::sqrt(static_cast<float>(Config::kHeadDim)), sm);
            kern::launch_rope_act_quant_fp8_f16(st.d_attn_o, rcos, rsin, mc, kLocalHeads, Config::kHeadDim,
                                                Config::kRopeHeadDim, sub_pos, 1, true, sm);
          }
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super Stage 3 KV commit / Sparse Attn")) return false;

        // Stage 4: Output projection (`wo_a` + `wo_b`) with FailStrict vs RetryAllNative consensus BEFORE AR1!
        for (int attempt = 0; attempt < 2; ++attempt) {
          clear_sc_rank_ce();
          for (int r = 0; r < 4; ++r) sc_sm_cb_fail[r] = false;
          run_r([&](int r) {
            auto& st = *stp[r];
            auto& ly = st.layers[static_cast<size_t>(li)];
            cudaStream_t sm = st.stream;
            bool* const sm_cb = (tp_n == 4 && sc_allow_cb_sm) ? &sc_sm_cb_fail[r] : nullptr;
            kern::launch_blockdiag_woa_f16_sm70(st.d_attn_o, ly.wo_a_w, st.d_woa_o, mc,
                                                kLocalGroups, Config::kOLoraRank,
                                                (Config::kNumHeads * Config::kHeadDim) / Config::kOGroups, sm,
                                                sc_allow_cb_sm, sm_cb);
            if (!sc_sm_cb_fail[r]) {
              if (attempt == 0 && tp_n > 1 && off >= 2 * m_attn) {
                for (int k = 0; k < tp_n; ++k) {
                  if (k != r && sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ar_done_ev[sub_buf], 0));
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                __half* attn_dst = (tp_n > 1) ? st.d_sub_local[sub_buf] : st.d_sub;
                dispatch_linear_quant(ly.wo_b_q8p, st.d_woa_o, ly.wo_b_w, ly.wo_b_s, attn_dst, mc,
                                      Config::kDim, kLocalWoK, sm, sc_allow_cb_sm, sm_cb);
                if (tp_n > 1 && !sc_sm_cb_fail[r]) rec_sc_ce(r, cudaEventRecord(st.attn_ready_ev[sub_buf], sm));
              }
            }
            rec_sc_ce(r, cudaGetLastError());
          });
          if (!check_sc_rank_ce("super Stage 4 output projection")) return false;
          if (tp_n != 4) break;
          const Ds41CublasRuntimeAction wo_act =
              ds41_resolve_tp4_cublas_runtime_failure(sc_sm_cb_fail, 4, cfg_.strict_lossless);
          if (wo_act == Ds41CublasRuntimeAction::Proceed) break;
          if (wo_act == Ds41CublasRuntimeAction::FailStrict || attempt == 1) {
            (void)sync_super_streams();
            return fail_super(std::string("CUDA TP4 strict_lossless super-chunk output projection cuBLAS runtime failure on L") +
                              std::to_string(l));
          }
          const cudaError_t sce = sync_super_streams();
          if (sce != cudaSuccess) {
            return fail_super(std::string("CUDA TP4 super-chunk output projection retry sync failed on L") +
                              std::to_string(l) + ": " + cudaGetErrorString(sce));
          }
          sc_allow_cb_sm = false;
        }

        // Flush previous sub-chunk's finished X D2H slice to RemoteAux over 40GbE RDMA BEFORE this sub-chunk
        // overwrites `stp[0]->x_d2h_ev`! Previous slice completed ~4 ms ago -> near-zero host wait!
        if (can_preload_remote && prev_pre_off >= 0) {
          cudaSetDevice(stp[0]->dev);
          if (!check_ce(cudaEventSynchronize(stp[0]->x_d2h_ev), "super preload x_d2h sync")) return false;
          remote_aux_->preload_x_slice_async(
              l - cfg_.l_begin, prev_pre_off, prev_pre_mc, cur_len,
              sc.h_x_cpu + static_cast<size_t>(prev_pre_off) * Config::kDim);
          remote_preloaded_rows += prev_pre_mc;
          super_remote_preloaded = true;
          prev_pre_off = -1;
          prev_pre_mc = 0;
        }

        const auto sub_t0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
        bool sc_router_cb_fail = false;
        clear_sc_rank_ce();
        run_r([&](int r) {
          auto& st = *stp[r];
          auto& ly = st.layers[static_cast<size_t>(li)];
          cudaStream_t sm = st.stream;
          rec_sc_ce(r, cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0));
          if (sc_rank_ce[r] == cudaSuccess) {
            if (tp_n == 4) {
              for (int k = 0; k < 4; ++k) {
                if (k != r && sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ready_ev[sub_buf], 0));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                kern::launch_p2p_allreduce_f16_4_mhc_post(stp[0]->d_sub_local[sub_buf], stp[1]->d_sub_local[sub_buf],
                                                          stp[2]->d_sub_local[sub_buf], stp[3]->d_sub_local[sub_buf],
                                                          st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
                rec_sc_ce(r, cudaEventRecord(st.attn_ar_done_ev[sub_buf], sm));
              }
            } else if (tp_n == 2) {
              for (int k = 0; k < 2; ++k) {
                if (k != r && sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(sm, stp[k]->attn_ready_ev[sub_buf], 0));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                kern::launch_p2p_allreduce_f16_2_mhc_post(stp[0]->d_sub_local[sub_buf], stp[1]->d_sub_local[sub_buf],
                                                          st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
                rec_sc_ce(r, cudaEventRecord(st.attn_ar_done_ev[sub_buf], sm));
              }
            } else {
              kern::launch_mhc_post(st.d_sub, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
            }
          }
          if (sc_rank_ce[r] == cudaSuccess) {
            if (h4_gpu_resident) {
              rec_sc_ce(r, cudaMemcpyAsync(d_h4_sup[r] + static_cast<size_t>(row_abs) * 4 * Config::kDim, st.d_h4_alt,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, sm));
            } else if (r == 0) {
              rec_sc_ce(r, cudaMemcpyAsync(sc.h_h4 + static_cast<size_t>(row_abs) * 4 * Config::kDim, st.d_h4_alt,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToHost, sm));
            }
          }
          __half* x_dst = d_x_sup[r] + static_cast<size_t>(off) * Config::kDim;
          if (sc_rank_ce[r] == cudaSuccess) {
            kern::launch_mhc_pre_rmsnorm_f16(st.d_h4_alt, st.d_next_pre, ly.ffn_norm, x_dst, mc, Config::kDim, Config::kRmsNormEps, sm);
            rec_sc_ce(r, cudaEventRecord(st.x_ready_ev, sm));
          }
          if (sc_rank_ce[r] == cudaSuccess && r == 0 && prefetch_x_d2h && st.d2h_stream != nullptr) {
            rec_sc_ce(r, cudaStreamWaitEvent(st.d2h_stream, st.x_ready_ev, 0));
            if (sc_rank_ce[r] == cudaSuccess) {
              rec_sc_ce(r, cudaMemcpyAsync(sc.h_x_cpu + static_cast<size_t>(off) * Config::kDim, x_dst,
                                           static_cast<size_t>(mc) * Config::kDim * sizeof(__half),
                                           cudaMemcpyDeviceToHost, st.d2h_stream));
            }
            if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaEventRecord(st.x_d2h_ev, st.d2h_stream));
          }
          if (sc_rank_ce[r] == cudaSuccess && (r == 0 || h4_gpu_resident)) {
            rec_sc_ce(r, cudaStreamWaitEvent(st.aux_stream, st.x_ready_ev, 0));
            if (sc_rank_ce[r] == cudaSuccess && r == 0) {
              kern::launch_moe_router_sm70(x_dst, ly.gate_w, ly.gate_bias, ly.gate_bias_vl, nullptr,
                                           st.d_router_idx, st.d_router_w, st.d_router_scores, mc, Config::kDim,
                                           Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
                                           Config::kRoutedScalingFactor, st.aux_stream, true,
                                           (tp_n == 4 && cfg_.strict_lossless) ? &sc_router_cb_fail : nullptr);
              if (!sc_router_cb_fail) {
                const size_t nr = static_cast<size_t>(mc) * Config::kNumExpertsPerTok;
                rec_sc_ce(r, cudaMemcpyAsync(sc.h_ridx + static_cast<size_t>(off) * Config::kNumExpertsPerTok,
                                             st.d_router_idx, nr * sizeof(int32_t), cudaMemcpyDeviceToHost, st.aux_stream));
                if (sc_rank_ce[r] == cudaSuccess) {
                  rec_sc_ce(r, cudaMemcpyAsync(sc.h_rw + static_cast<size_t>(off) * Config::kNumExpertsPerTok,
                                               st.d_router_w, nr * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream));
                }
              }
              if (sc_rank_ce[r] == cudaSuccess && prefetch_x_d2h && st.d2h_stream == nullptr) {
                rec_sc_ce(r, cudaMemcpyAsync(sc.h_x_cpu + static_cast<size_t>(off) * Config::kDim, x_dst,
                                             static_cast<size_t>(mc) * Config::kDim * sizeof(__half),
                                             cudaMemcpyDeviceToHost, st.aux_stream));
                if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaEventRecord(st.x_d2h_ev, st.aux_stream));
              }
            }
            if (sc_rank_ce[r] == cudaSuccess) {
              kern::launch_mhc_mix_sinkhorn(st.d_h4_alt, ly.hc_ffn_fn, ly.hc_ffn_scale, ly.hc_ffn_base,
                                            st.d_pre_mix, st.d_post, st.d_comb, st.d_mhc_scratch, mc, Config::kDim, st.aux_stream);
              if (h4_gpu_resident) {
                rec_sc_ce(r, cudaMemcpyAsync(d_next_pre_sup[r] + static_cast<size_t>(row_abs) * 4, st.d_pre_mix,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st.aux_stream));
                if (sc_rank_ce[r] == cudaSuccess) {
                  rec_sc_ce(r, cudaMemcpyAsync(d_post_sup[r] + static_cast<size_t>(off) * 4, st.d_post,
                                               static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st.aux_stream));
                }
                if (sc_rank_ce[r] == cudaSuccess) {
                  rec_sc_ce(r, cudaMemcpyAsync(d_comb_sup[r] + static_cast<size_t>(off) * 16, st.d_comb,
                                               static_cast<size_t>(mc) * 16 * sizeof(float), cudaMemcpyDeviceToDevice, st.aux_stream));
                }
              } else {
                rec_sc_ce(r, cudaMemcpyAsync(sc.h_next_pre.data() + static_cast<size_t>(row_abs) * 4, st.d_pre_mix,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream));
                if (sc_rank_ce[r] == cudaSuccess) {
                  rec_sc_ce(r, cudaMemcpyAsync(sc.h_post.data() + static_cast<size_t>(off) * 4, st.d_post,
                                               static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream));
                }
                if (sc_rank_ce[r] == cudaSuccess) {
                  rec_sc_ce(r, cudaMemcpyAsync(sc.h_comb.data() + static_cast<size_t>(off) * 16, st.d_comb,
                                               static_cast<size_t>(mc) * 16 * sizeof(float), cudaMemcpyDeviceToHost, st.aux_stream));
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaEventRecord(st.mhc_ready_ev, st.aux_stream));
            }
          }
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super AR1 / router / mHC")) return false;
        for (int r = 0; r < tp_n; ++r) {
          std::swap(stp[r]->d_h4, stp[r]->d_h4_alt);
          std::swap(stp[r]->d_pre_mix, stp[r]->d_next_pre);
        }
        if (sc_router_cb_fail) {
          (void)sync_super_streams();
          return fail_super(std::string("CUDA TP4 strict_lossless super-chunk cuBLAS router runtime failure on L") +
                            std::to_string(l));
        }
        if (can_preload_remote) {
          prev_pre_off = off;
          prev_pre_mc = mc;
        }
        // Stream `mc`-row X slice directly into LocalAux VRAM via PCIe P2P while NVLink4 finishes Attention sub-chunks!
        if (tp_n == 4 && layer_may_local_aux) {
          const size_t slice_xb = static_cast<size_t>(mc) * Config::kDim * sizeof(__half);
          for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
            if (!aux_x_preloaded[a]) continue;
            auto& aux = *local_aux_gpus_[a];
            const int x_src_r = aux_pre_rt[a].x_src_rank;
            cudaSetDevice(aux.dev);
            cudaError_t pace = cudaStreamWaitEvent(aux.stream, stp[x_src_r]->x_ready_ev, 0);
            if (pace == cudaSuccess) {
              pace = cudaMemcpyPeerAsync(aux.d_x + static_cast<size_t>(off) * Config::kDim, aux.dev,
                                         d_x_sup[x_src_r] + static_cast<size_t>(off) * Config::kDim,
                                         stp[x_src_r]->dev, slice_xb, aux.stream);
            }
            if (pace == cudaSuccess) {
              // Codex R2 P1-B: Mark pending IMMEDIATELY upon cudaMemcpyPeerAsync success (BEFORE cudaEventRecord)!
              aux.preload_dma_pending = true;
              aux.preload_ev_recorded = false;
              aux.preload_src_rank = x_src_r;
              if (aux.preload_done_ev != nullptr) {
                const cudaError_t ece = cudaEventRecord(aux.preload_done_ev, aux.stream);
                if (ece == cudaSuccess) {
                  aux.preload_ev_recorded = true;
                } else {
                  (void)cudaGetLastError();
                  const cudaError_t sce = cudaStreamSynchronize(aux.stream);
                  if (sce != cudaSuccess) {
                    pipeline_poisoned_ = true;
                    return fail_super(std::string("LocalAux preload event/sync failed on GPU ") +
                                      std::to_string(aux.dev) + ": " + cudaGetErrorString(sce));
                  }
                  aux.preload_dma_pending = false;
                  aux.preload_ev_recorded = false;
                  aux.preload_src_rank = -1;
                  aux_x_preloaded[a] = false;
                }
              }
            } else {
              (void)cudaGetLastError();
              aux_x_preloaded[a] = false;
            }
          }
        }
        if (pf_prof || do_mprof_sup) {
          for (int r = 0; r < tp_n; ++r) { cudaSetDevice(stp[r]->dev); cudaStreamSynchronize(stp[r]->stream); }
          const auto sub_t1 = std::chrono::steady_clock::now();
          lp_attn_ms += prof_ms_sup(sub_t0, sub_t1);
          if (do_mprof_sup) micro_prof_.prefill.csa2_attn_us += sup_us(sub_t0, sub_t1);
        }

        // Sync sub-chunk if we need to pad short k_sel_sub < 512 rows into fixed-stride h_topk
        if (ratio > 0 && Config::is_index_source(l) && k_sel_sub > 0 && k_sel_sub < Config::kIndexTopK) {
          cudaSetDevice(stp[0]->dev);
          if (!check_ce(cudaStreamSynchronize(stp[0]->stream), "super topk_sub sync")) return false;
          for (int r_i = 0; r_i < mc; ++r_i) {
            int32_t* dst_row = sc.h_topk.data() + static_cast<size_t>(off + r_i) * Config::kIndexTopK;
            std::memcpy(dst_row, sc.h_topk_sub.data() + static_cast<size_t>(r_i) * k_sel_sub,
                        static_cast<size_t>(k_sel_sub) * sizeof(int32_t));
            for (int k = k_sel_sub; k < Config::kIndexTopK; ++k) dst_row[k] = -1;
          }
        }
        for (int r = 0; r < tp_n; ++r) {
          if (!check_ce(mh_rank_ce[r], "super d_main_hiddens copy")) return false;
        }
      }  // end Phase 1 sub-chunks

      // Flush the final sub-chunk's X slice to RemoteAux over 40GbE RDMA IMMEDIATELY after Phase 1 Attention!
      if (can_preload_remote && prev_pre_off >= 0) {
        cudaSetDevice(stp[0]->dev);
        if (!check_ce(cudaEventSynchronize(stp[0]->x_d2h_ev), "super preload final x_d2h sync")) return false;
        remote_aux_->preload_x_slice_async(
            l - cfg_.l_begin, prev_pre_off, prev_pre_mc, cur_len,
            sc.h_x_cpu + static_cast<size_t>(prev_pre_off) * Config::kDim);
        remote_preloaded_rows += prev_pre_mc;
        super_remote_preloaded = true;
      }

      if (ratio > 0) {
        active_kv_slot = kv_slot;
        active_comp_len = skip_kv_l20 ? chunk_end : (chunk_end / ratio);
        if (Config::is_index_source(l) && active_comp_len > 0) {
          active_topk_k = std::min(Config::kIndexTopK, active_comp_len);
        }
      }

      // ---- PHASE 2: ONE Layer-Wide MoE FFN across ALL `cur_len` tokens (4-Way Full Overlap!) ----
      // Sync ONLY `stp[0]->aux_stream` (for h_ridx/h_rw) + `x_d2h_ev` (if needed), NEVER blocking on Shared FFN!
      const auto mp_hs_sup0 = do_mprof_sup ? std::chrono::steady_clock::now() : lp_t0;
      cudaSetDevice(stp[0]->dev);
      if (!check_ce(cudaStreamSynchronize(stp[0]->aux_stream), "super router/mhc sync")) {
        return false;
      }
      if (prefetch_x_d2h && !can_preload_remote) {
        if (!check_ce(cudaEventSynchronize(stp[0]->x_d2h_ev), "super x_d2h sync")) return false;
      }
      apply_ds41_routing_policies(sc.h_ridx, sc.h_rw, cur_len, Config::kNumExpertsPerTok,
                                  cur_start, eff_prompt_end,
                                  cfg_.pf_far_topk, cfg_.pf_far_near, cfg_.route_tau);

      const size_t y_elems_cur = static_cast<size_t>(cur_len) * Config::kDim;
      const size_t x_bytes_cur = y_elems_cur * sizeof(uint16_t);
      const size_t y_bytes_cur = y_elems_cur * sizeof(float);
      bool x_cpu_ready = prefetch_x_d2h;
      auto ensure_super_x_cpu = [&]() -> bool {
        if (x_cpu_ready) return true;
        sc.alloc_host_x_y(M_tot);
        cudaSetDevice(stp[0]->dev);
        if (!check_ce(cudaEventSynchronize(stp[0]->x_ready_ev), "super x_ready sync") ||
            !check_ce(cudaMemcpy(sc.h_x_cpu, d_x_sup[0], x_bytes_cur, cudaMemcpyDeviceToHost), "super x D2H")) {
          return false;
        }
        x_cpu_ready = true;
        return true;
      };

      bool any_remote = false;
      bool any_local_aux_host = false;
      bool any_local_aux_p2p = false;
      std::vector<Ds41LocalAuxSuperRoute> aux_routes(local_aux_gpus_.size());
      int remote_max_gpu_exps = 0;
      int remote_max_gpu_toks = 0;
      if (tp_n == 4 && ep_aux_mode_) {
        const size_t layer_owner_off = static_cast<size_t>(l - cfg_.l_begin) * Config::kNumRoutedExperts;
        const int n_local_aux = static_cast<int>(local_aux_gpus_.size());
        const bool has_remote = (remote_aux_ != nullptr && remote_aux_->is_ready());
        bool any_local_aux = false;
        for (int a = 0; a < n_local_aux; ++a) local_aux_gpus_[static_cast<size_t>(a)]->active_this_layer = false;
        thread_local std::vector<RemoteExpertAssign> remote_assigns;
        remote_assigns.clear();
        int16_t remote_pos[Config::kNumRoutedExperts];
        std::memset(remote_pos, -1, sizeof(remote_pos));
        const int n_route_tot = cur_len * Config::kNumExpertsPerTok;
        for (int p = 0; p < n_route_tot; ++p) {
          const int e = sc.h_ridx[p];
          if (e < 0 || e >= Config::kNumRoutedExperts || sc.h_rw[p] == 0.0f) continue;
          const int8_t own = expert_owner_[layer_owner_off + static_cast<size_t>(e)];
          if (own >= 4 && own < 4 + n_local_aux) {
            local_aux_gpus_[static_cast<size_t>(own - 4)]->active_this_layer = true;
            any_local_aux = true;
          } else if (own == 64) {
            if (!has_remote) return fail_super("RemoteAux unavailable during super-chunk on L" + std::to_string(l));
            const int m = p / Config::kNumExpertsPerTok;
            int16_t& rp = remote_pos[e];
            if (rp < 0) {
              rp = static_cast<int16_t>(remote_assigns.size());
              remote_assigns.emplace_back();
              remote_assigns.back().reset(e);
            }
            remote_assigns[static_cast<size_t>(rp)].push(m, sc.h_rw[p]);
          }
        }
        any_remote = !remote_assigns.empty();
        if (any_remote) {
          // Nit 3: Compute true per-remote-GPU maximum experts & tokens using remote_gpu_of_expert_!
          const int nr_gpus = std::clamp(remote_aux_->caps().n_gpus, 1, kMaxRemoteAuxGpus);
          int per_rg_exps[kMaxRemoteAuxGpus] = {};
          int per_rg_toks[kMaxRemoteAuxGpus] = {};
          int tot_rem_toks = 0;
          bool have_exact_map = (layer_owner_off + Config::kNumRoutedExperts <= remote_gpu_of_expert_.size());
          for (const auto& ra : remote_assigns) {
            const int nt = ra.n_tok();
            tot_rem_toks += nt;
            if (have_exact_map) {
              const int8_t mapped = remote_gpu_of_expert_[layer_owner_off + static_cast<size_t>(ra.expert)];
              if (mapped >= 0 && mapped < nr_gpus) {
                ++per_rg_exps[mapped];
                per_rg_toks[mapped] += nt;
              } else {
                have_exact_map = false;
              }
            }
          }
          if (have_exact_map) {
            remote_max_gpu_exps = 0;
            remote_max_gpu_toks = 0;
            for (int g = 0; g < nr_gpus; ++g) {
              if (per_rg_exps[g] > remote_max_gpu_exps) remote_max_gpu_exps = per_rg_exps[g];
              if (per_rg_toks[g] > remote_max_gpu_toks) remote_max_gpu_toks = per_rg_toks[g];
            }
          } else {
            remote_max_gpu_exps = (static_cast<int>(remote_assigns.size()) + nr_gpus - 1) / nr_gpus;
            remote_max_gpu_toks = (tot_rem_toks + nr_gpus - 1) / nr_gpus;
          }
          if (!ensure_super_x_cpu()) return false;
          const int eff_preloaded =
              (can_preload_remote && remote_preloaded_rows == cur_len) ? cur_len : 0;
          remote_aux_->dispatch_async(l - cfg_.l_begin, cur_len, sc.h_x_cpu, remote_assigns, eff_preloaded);
          super_remote_in_flight = true;
          super_remote_preloaded = false;
          super_remote_y_elems = y_elems_cur;
        } else if (super_remote_preloaded && remote_aux_) {
          if (!remote_aux_->flush_preloads(err)) return fail_super("RemoteAux preload flush failed");
          super_remote_preloaded = false;
        }
        if (any_local_aux) {
          for (int a = 0; a < n_local_aux; ++a) {
            auto& aux = *local_aux_gpus_[static_cast<size_t>(a)];
            const Ds41LocalAuxSuperRoute rt = ds41_resolve_local_aux_super_route(
                aux.active_this_layer, aux_p2p_enabled_, tp_n,
                aux.p2p_from_st0, aux.p2p_to_st0, aux.p2p_read_ev != nullptr,
                aux.p2p_sup_rank, aux.p2p_from_sup_rank, aux.p2p_sup_read_ev != nullptr);
            aux_routes[static_cast<size_t>(a)] = rt;
            if (rt.y_dst_rank == -2) continue;
            const bool use_p2p_x = (rt.x_src_rank >= 0);
            const bool use_p2p_y = (rt.y_dst_rank >= 0);
            const int x_src_r = rt.x_src_rank;
            if (!use_p2p_x && !ensure_super_x_cpu()) return false;
            if (use_p2p_y) any_local_aux_p2p = true;
            else any_local_aux_host = true;
            if (!check_ce(cudaSetDevice(aux.dev), "super LocalAux setDevice")) return false;
            if (cur_len > aux.max_m) {
              if (aux.p2p_read_ev && aux.p2p_read_pending) {
                if (!check_ce(cudaEventSynchronize(aux.p2p_read_ev), "mid-layer LocalAux p2p_read sync")) return false;
                aux.p2p_read_pending = false;
              }
              if (aux.p2p_sup_read_ev && aux.p2p_sup_read_pending) {
                if (!check_ce(cudaEventSynchronize(aux.p2p_sup_read_ev), "mid-layer LocalAux p2p_sup_read sync")) return false;
                aux.p2p_sup_read_pending = false;
              }
              if (!sync_local_aux_preload(aux, "mid-layer realloc")) return false;
              __half* new_dx = nullptr;
              float* new_dy = nullptr;
              float* new_hy = nullptr;
              auto try_alloc_aux_xy = [&]() -> bool {
                if (cudaMalloc(&new_dx, x_bytes_cur) == cudaSuccess && new_dx &&
                    cudaMalloc(&new_dy, y_bytes_cur) == cudaSuccess && new_dy &&
                    cudaMallocHost(&new_hy, y_bytes_cur) == cudaSuccess && new_hy) {
                  return true;
                }
                (void)cudaGetLastError();
                if (new_dx) { cudaFree(new_dx); new_dx = nullptr; }
                if (new_dy) { cudaFree(new_dy); new_dy = nullptr; }
                if (new_hy) { cudaFreeHost(new_hy); new_hy = nullptr; }
                return false;
              };
              bool aux_xy_ok = try_alloc_aux_xy();
              if (!aux_xy_ok && (aux.d_x || aux.d_y || aux.h_y_pin)) {
                if (aux.stream) (void)cudaStreamSynchronize(aux.stream);
                if (aux.d_x) { cudaFree(aux.d_x); aux.d_x = nullptr; }
                if (aux.d_y) { cudaFree(aux.d_y); aux.d_y = nullptr; }
                if (aux.h_y_pin) { cudaFreeHost(aux.h_y_pin); aux.h_y_pin = nullptr; }
                aux.max_m = 0;
                aux_xy_ok = try_alloc_aux_xy();
              }
              if (!aux_xy_ok) {
                return fail_super("LocalAux super-chunk realloc failed on GPU " + std::to_string(aux.dev));
              }
              if (aux.d_x) cudaFree(aux.d_x);
              if (aux.d_y) cudaFree(aux.d_y);
              if (aux.h_y_pin) cudaFreeHost(aux.h_y_pin);
              aux.d_x = new_dx;
              aux.d_y = new_dy;
              aux.h_y_pin = new_hy;
              aux.max_m = cur_len;
            }
            cudaError_t ace = cudaSuccess;
            if (aux.p2p_read_pending && aux.p2p_read_ev != nullptr) {
              ace = cudaStreamWaitEvent(aux.stream, aux.p2p_read_ev, 0);
              if (ace == cudaSuccess) aux.p2p_read_pending = false;
            }
            if (ace == cudaSuccess && aux.p2p_sup_read_pending && aux.p2p_sup_read_ev != nullptr) {
              ace = cudaStreamWaitEvent(aux.stream, aux.p2p_sup_read_ev, 0);
              if (ace == cudaSuccess) aux.p2p_sup_read_pending = false;
            }
            if (ace == cudaSuccess) {
              if (use_p2p_x && aux_x_preloaded[static_cast<size_t>(a)] &&
                  x_src_r == aux_pre_rt[static_cast<size_t>(a)].x_src_rank) {
                // All `cur_len` rows of `aux.d_x` were already streamed over PCIe P2P during Phase 1!
                ace = cudaSuccess;
              } else if (use_p2p_x) {
                ace = cudaStreamWaitEvent(aux.stream, stp[x_src_r]->x_ready_ev, 0);
                if (ace == cudaSuccess) {
                  ace = cudaMemcpyPeerAsync(aux.d_x, aux.dev, d_x_sup[x_src_r], stp[x_src_r]->dev, x_bytes_cur, aux.stream);
                }
              } else {
                ace = cudaMemcpyAsync(aux.d_x, sc.h_x_cpu, x_bytes_cur, cudaMemcpyHostToDevice, aux.stream);
              }
            }
            if (ace == cudaSuccess) ace = cudaMemsetAsync(aux.d_y, 0, y_bytes_cur, aux.stream);
            const cudaError_t prep_lce = cudaGetLastError();
            if (ace == cudaSuccess) ace = prep_lce;
            if (!check_ce(ace, "super LocalAux prep/H2D/memset")) return false;
            super_local_aux_launched = true;
            aux.expert_pool.dispatch_layer_moe(l, aux.d_x, sc.h_ridx, sc.h_rw,
                                               cur_len, Config::kNumExpertsPerTok, aux.d_y, aux.stream,
                                               nullptr, nullptr, nullptr, nullptr, /*defer_gpu_cold=*/false);
            if (aux.expert_pool.has_error()) return fail_super(aux.expert_pool.last_error_msg());
            if (!use_p2p_y) {
              if (!check_ce(cudaMemcpyAsync(aux.h_y_pin, aux.d_y, y_bytes_cur, cudaMemcpyDeviceToHost, aux.stream),
                            "super LocalAux D2H")) {
                return false;
              }
            }
            cudaError_t dce = cudaEventRecord(aux.done_ev, aux.stream);
            const cudaError_t done_lce = cudaGetLastError();
            if (dce == cudaSuccess) dce = done_lce;
            if (!check_ce(dce, "super LocalAux done_ev record")) return false;
            aux_ran_max_m[static_cast<size_t>(a)] = std::max(aux_ran_max_m[static_cast<size_t>(a)], cur_len);
          }
        }
      }

      // Extreme Squeeze: Calibrated 4-Way Cost-Equilibrium CPU/GPU Cold Balancer for Super-Chunk!
      // Explicitly models Phase-1 RemoteAux X-preload + max-remote-GPU compute + FP32/FP16 return.
      int dyn_cpu_nt = -1;
      static const bool sup_dyn_split_en = []() {
        if (const char* e = std::getenv("VXDS_PF_DYNAMIC_SPLIT"); e && *e) return std::atoi(e) != 0;
        return true;
      }();
      static const bool sup_cpu_nt_forced = (std::getenv("VXDS_CPU_COLD_MAX_NT") != nullptr) ||
                                            (std::getenv("VXDS_PF_CPU_MAX_NT") != nullptr);
      if (sup_dyn_split_en && !sup_cpu_nt_forced && cpu_moe_max_nt() > 0 && cur_len >= 128) {
        int nt_all[Config::kNumRoutedExperts] = {};
        const int n_route_tot = cur_len * Config::kNumExpertsPerTok;
        for (int p = 0; p < n_route_tot; ++p) {
          const int e = sc.h_ridx[p];
          if (e >= 0 && e < Config::kNumRoutedExperts && sc.h_rw[p] != 0.0f) {
            ++nt_all[e];
          }
        }
        const double slab_scale = std::max(
            0.4, static_cast<double>(stp[0]->expert_pool.expert_slab_bytes()) / 13824000.0);
        const bool has_vtq_fast = stp[0]->expert_pool.has_vtq2_fast() || stp[0]->expert_pool.has_vtq3_fast();
        const double cpu_base_ms = (has_vtq_fast ? 0.14 : 0.30) * slab_scale;
        const double gpu_h2d_ms = 1.65 * slab_scale;
        Ds41SuperBalInput bal_in{};
        bal_in.cur_len = cur_len;
        bal_in.tp_n = tp_n;
        bal_in.any_remote = any_remote;
        bal_in.remote_strict_fp32 = !remote_aux_should_return_fp16(cfg_.strict_lossless, remote_aux_force_fp32_env(), cur_len);
        bal_in.remote_preloaded_frac = (remote_preloaded_rows == cur_len) ? 0.90 : 0.0;
        bal_in.remote_max_gpu_experts = remote_max_gpu_exps;
        bal_in.remote_max_gpu_toks = remote_max_gpu_toks;
        int hot_cnt[4] = {};
        int hot_toks[4] = {};
        int total_cold_exps = 0;
        uint64_t sup_vram_hits = 0ULL;
        uint64_t sup_tot_lookups = 0ULL;
        const size_t loff_bal = static_cast<size_t>(l - cfg_.l_begin) * Config::kNumRoutedExperts;
        for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
          const int nt = nt_all[e];
          if (nt <= 0) continue;
          sup_tot_lookups += static_cast<uint64_t>(nt);
          int owner_r = -1;
          if (tp_n == 4 && ep_aux_mode_) {
            const int8_t own = expert_owner_[loff_bal + static_cast<size_t>(e)];
            if (own >= 4) {
              sup_vram_hits += static_cast<uint64_t>(nt);
              continue;
            }
            owner_r = (own >= 0) ? static_cast<int>(own)
                                 : static_cast<int>(cold_owner_rank_[loff_bal + static_cast<size_t>(e)]);
          } else {
            owner_r = (tp_n > 1) ? (e % tp_n) : 0;
          }
          if (owner_r < 0 || owner_r >= tp_n) continue;
          if (stp[owner_r]->expert_pool.vram_ptr(l, e) != nullptr) {
            sup_vram_hits += static_cast<uint64_t>(nt);
            ++hot_cnt[owner_r];
            hot_toks[owner_r] += nt;
          } else {
            ++total_cold_exps;
            const int b = (nt > kSuperBalMaxNt) ? (kSuperBalMaxNt + 1) : nt;
            bal_in.cpu_bin[b] += cpu_base_ms + 0.028 * static_cast<double>(nt);
            bal_in.gpu_bin[owner_r][b] += gpu_h2d_ms + 0.0025 * static_cast<double>(nt);
          }
        }
        if (do_mprof_sup) {
          micro_prof_.prefill.total_lookups += sup_tot_lookups;
          micro_prof_.prefill.vram_hits += sup_vram_hits;
        }
        if (total_cold_exps > 0) {
          // Extreme Squeeze Wave 1: Shared FFN now runs on NVLink4 in Phase 2 (overlapped with RemoteAux/LocalAux/CPU)!
          const double sh_ffn_ms = 0.0025 * static_cast<double>(cur_len);
          for (int r = 0; r < tp_n; ++r) {
            bal_in.t_hot_rank[r] = sh_ffn_ms + 0.04 * static_cast<double>(hot_cnt[r]) + 0.0025 * static_cast<double>(hot_toks[r]);
          }
          if (tp_n == 4 && any_local_aux_p2p) {
            for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
              const int dst_r = aux_routes[a].y_dst_rank;
              if (dst_r >= 0) bal_in.t_hot_rank[dst_r] += 0.0040 * static_cast<double>(cur_len);
            }
          }
          dyn_cpu_nt = ds41_solve_super_chunk_cpu_nt(bal_in);
        }
      }
      if (do_mprof_sup) micro_prof_.prefill.host_launch_sync_us += sup_us(mp_hs_sup0, std::chrono::steady_clock::now());

      // Extreme Squeeze Wave 1: Run Shared FFN in Phase 2 AFTER kicking RemoteAux + LocalAux so all 4 tiers overlap!
      // Preserves exact `sh_mc <= m_attn` sub-chunking (0 extra VRAM, 100% bit-exact FP32 output into `d_y_sup[r]`)
      // and waits on previous layer's `ffn_ar_done_ev[0]` before overwriting `d_y_sup[r]`.
      {
        const auto sub_sh0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
        bool sc_sh_allow_cb = true;
        bool sc_sh_cb_fail[4] = {false, false, false, false};
        for (int sh_off = 0; sh_off < cur_len; sh_off += m_attn) {
          const int sh_mc = std::min(m_attn, cur_len - sh_off);
          auto run_sc_shared_ffn = [&](bool wait_prev) {
            clear_sc_rank_ce();
            for (int r = 0; r < 4; ++r) sc_sh_cb_fail[r] = false;
            run_r([&](int r) {
              auto& st = *stp[r];
              auto& ly = st.layers[static_cast<size_t>(li)];
              cudaStream_t sm = st.stream;
              if (wait_prev && sh_off == 0 && prev_layer_phase3_async && tp_n > 1) {
                for (int k = 0; k < tp_n; ++k) {
                  if (k != r && sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(sm, stp[k]->ffn_ar_done_ev[0], 0));
                }
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                bool* const sh_cb = (tp_n == 4 && sc_sh_allow_cb) ? &sc_sh_cb_fail[r] : nullptr;
                __half* x_dst = d_x_sup[r] + static_cast<size_t>(sh_off) * Config::kDim;
                float* y_dst = d_y_sup[r] + static_cast<size_t>(sh_off) * Config::kDim;
                dispatch_fused_gate_up_swiglu_quant(ly.sh_q8p, x_dst, ly.sh_w1_w, ly.sh_w1_s, ly.sh_w3_w, ly.sh_w3_s,
                                                    st.d_sh_m, st.d_sh_g, st.d_sh_u, sh_mc, kLocalShInter, Config::kDim,
                                                    Config::kSwigluLimit, sm, sc_sh_allow_cb, sh_cb);
                if (!sc_sh_cb_fail[r]) {
                  dispatch_linear_quant_to_f32(ly.sh_w2_q8p, st.d_sh_m, ly.sh_w2_w, ly.sh_w2_s, y_dst,
                                               sh_mc, Config::kDim, kLocalShInter, sm, sc_sh_allow_cb, sh_cb);
                }
              }
              rec_sc_ce(r, cudaGetLastError());
            });
          };
          run_sc_shared_ffn(true);
          if (!check_sc_rank_ce("super Shared FFN")) return false;
          if (tp_n == 4) {
            const Ds41CublasRuntimeAction sh_act =
                ds41_resolve_tp4_cublas_runtime_failure(sc_sh_cb_fail, 4, cfg_.strict_lossless);
            if (sh_act == Ds41CublasRuntimeAction::FailStrict) {
              (void)sync_super_streams();
              return fail_super(std::string("CUDA TP4 strict_lossless super-chunk Shared FFN cuBLAS runtime failure on L") +
                                std::to_string(l));
            }
            if (sh_act == Ds41CublasRuntimeAction::RetryAllNative) {
              const cudaError_t sce = sync_super_streams();
              if (sce != cudaSuccess) {
                return fail_super(std::string("CUDA TP4 super-chunk Shared FFN retry sync failed on L") +
                                  std::to_string(l) + ": " + cudaGetErrorString(sce));
              }
              sc_sh_allow_cb = false;
              run_sc_shared_ffn(false);
              if (!check_sc_rank_ce("super Shared FFN native retry")) return false;
            }
          }
        }
        prev_layer_phase3_async = false;
        if (pf_prof || do_mprof_sup) {
          for (int r = 0; r < tp_n; ++r) { cudaSetDevice(stp[r]->dev); cudaStreamSynchronize(stp[r]->stream); }
          const auto sub_sh1 = std::chrono::steady_clock::now();
          lp_sh_ms += prof_ms_sup(sub_sh0, sub_sh1);
          if (do_mprof_sup) micro_prof_.prefill.dense_mhc_us += sup_us(sub_sh0, sub_sh1);
        }
      }

      thread_local std::vector<DeferredColdGroup> rank_cold_tls[4];
      std::vector<DeferredColdGroup>* const rank_cold = rank_cold_tls;
      for (int r = 0; r < tp_n; ++r) rank_cold[r].clear();
      const auto t_nv0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
      clear_sc_rank_ce();
      run_r([&](int r) {
        auto& st = *stp[r];
        st.expert_pool.dispatch_layer_moe(l, d_x_sup[r], sc.h_ridx, sc.h_rw,
                                          cur_len, Config::kNumExpertsPerTok, d_y_sup[r], st.stream,
                                          nullptr, &rank_cold[r], nullptr, nullptr, /*defer_gpu_cold=*/true,
                                          dyn_cpu_nt);
        rec_sc_ce(r, cudaGetLastError());
      });
      for (int r = 0; r < tp_n; ++r) {
        if (stp[r]->expert_pool.has_error()) return fail_super(stp[r]->expert_pool.last_error_msg());
      }
      if (!check_sc_rank_ce("super MoE dispatch")) return false;
      if (pf_prof || do_mprof_sup) {
        for (int r = 0; r < tp_n; ++r) { cudaSetDevice(stp[r]->dev); cudaStreamSynchronize(stp[r]->stream); }
        const auto t_nv1 = std::chrono::steady_clock::now();
        lp_moe_nv_ms = prof_ms_sup(t_nv0, t_nv1);
        if (do_mprof_sup) micro_prof_.prefill.vram_moe_us += sup_us(t_nv0, t_nv1);
      }
      thread_local std::vector<DeferredColdGroup> all_cpu_cold_tls;
      std::vector<DeferredColdGroup>* const all_cpu_cold_ptr = &all_cpu_cold_tls;
      all_cpu_cold_ptr->clear();
      for (int r = 0; r < tp_n; ++r) {
        for (auto& g : rank_cold[r]) all_cpu_cold_ptr->push_back(std::move(g));
      }
      const size_t expected_super_cpu = all_cpu_cold_ptr->size();
      const bool need_host_work = (expected_super_cpu > 0) || any_local_aux_host || any_remote;
      bool have_extra_host = false;
      if (need_host_work) {
        sc.alloc_host_x_y(M_tot);
        if (expected_super_cpu > 0 && !ensure_super_x_cpu()) return false;
        if (super_y_cold_h2d_pending && stp[0]->y_cold_h2d_ev != nullptr) {
          cudaSetDevice(stp[0]->dev);
          if (!check_ce(cudaEventSynchronize(stp[0]->y_cold_h2d_ev), "super prev y_cold H2D sync")) return false;
          super_y_cold_h2d_pending = false;
        }
      }
      auto run_super_host_work = [&](std::string* werr) -> bool {
        auto& all_cpu_cold = *all_cpu_cold_ptr;
        if (!all_cpu_cold.empty()) {
          const auto t_c0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
          const size_t n_exec = run_deferred_cpu_cold_groups(
              sc.h_x_cpu, cur_len, all_cpu_cold,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
              sc.h_y_cold, /*initial_accumulate=*/false, nullptr);
          if (pf_prof || do_mprof_sup) {
            const auto t_c1 = std::chrono::steady_clock::now();
            lp_cpu_ms = prof_ms_sup(t_c0, t_c1);
            if (do_mprof_sup) micro_prof_.prefill.cpu_cold_avx2_us += sup_us(t_c0, t_c1);
          }
          if (n_exec != expected_super_cpu) {
            if (werr) {
              *werr = "super CPU cold group mismatch on L" + std::to_string(l) +
                      " (expected " + std::to_string(expected_super_cpu) + ", ran " + std::to_string(n_exec) + ")";
            }
            return false;
          }
          if (n_exec > 0) have_extra_host = true;
        }
        if (tp_n == 4 && any_local_aux_host) {
          const auto t_la0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
          for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
            if (aux_routes[a].y_dst_rank != -1) continue;
            auto& aux = *local_aux_gpus_[a];
            cudaSetDevice(aux.dev);
            const cudaError_t lce = cudaEventSynchronize(aux.done_ev);
            if (lce != cudaSuccess) {
              if (werr) *werr = std::string("super LocalAux sync failed: ") + cudaGetErrorString(lce);
              return false;
            }
            if (!have_extra_host) {
              std::memcpy(sc.h_y_cold, aux.h_y_pin, y_bytes_cur);
              have_extra_host = true;
            } else {
              vec_add_f32_avx2_mt(sc.h_y_cold, aux.h_y_pin, y_elems_cur);
            }
          }
          if (pf_prof || do_mprof_sup) {
            const auto t_la1 = std::chrono::steady_clock::now();
            lp_laux_ms += prof_ms_sup(t_la0, t_la1);
            if (do_mprof_sup) micro_prof_.prefill.local_aux_p2p_us += sup_us(t_la0, t_la1);
          }
        }
        if (tp_n == 4 && any_remote) {
          const auto t_ra0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
          std::string rerr;
          const bool rok = remote_aux_->wait_and_accumulate(sc.h_y_cold, y_elems_cur, have_extra_host, &rerr);
          super_remote_in_flight = false;
          if (pf_prof || do_mprof_sup) {
            lp_raux_ms += prof_ms_sup(t_ra0, std::chrono::steady_clock::now());
            if (do_mprof_sup) {
              const RemoteAuxRpcTiming rt = remote_aux_->last_rpc_timing();
              micro_prof_.prefill.remote_aux_rdma_send_us += rt.send_us;
              micro_prof_.prefill.remote_aux_rdma_wait_us += rt.wait_us;
              micro_prof_.prefill.remote_aux_worker_us += rt.worker_us;
            }
          }
          if (!rok) {
            if (werr) *werr = "super RemoteAux RPC failed on L" + std::to_string(l) + ": " + rerr;
            return false;
          }
          have_extra_host = true;
        }
        return true;
      };

      bool any_gpu_cold = false;
      int n_gpu_cold_ranks = 0;
      for (int r = 0; r < tp_n; ++r) {
        if (stp[r]->expert_pool.has_deferred_gpu_cold()) {
          any_gpu_cold = true;
          ++n_gpu_cold_ranks;
        }
      }
      cudaError_t local_aux_p2p_ce = cudaSuccess;
      auto queue_local_aux_p2p = [&]() {
        if (!(tp_n == 4 && any_local_aux_p2p)) return;
        for (size_t a = 0; a < local_aux_gpus_.size() && local_aux_p2p_ce == cudaSuccess; ++a) {
          const auto& rt = aux_routes[a];
          if (rt.y_dst_rank < 0) continue;
          auto& aux = *local_aux_gpus_[a];
          const int dst_r = rt.y_dst_rank;
          auto& dst_st = *stp[dst_r];
          cudaError_t ce = cudaSetDevice(dst_st.dev);
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(dst_st.stream, aux.done_ev, 0);
          if (ce == cudaSuccess) {
            kern::launch_vec_add_f32(d_y_sup[dst_r], aux.d_y, cur_len * Config::kDim, dst_st.stream);
            if (rt.use_sup_read_ev) {
              ce = cudaEventRecord(aux.p2p_sup_read_ev, dst_st.stream);
              if (ce == cudaSuccess) aux.p2p_sup_read_pending = true;
            } else if (aux.p2p_read_ev != nullptr) {
              ce = cudaEventRecord(aux.p2p_read_ev, dst_st.stream);
              if (ce == cudaSuccess) aux.p2p_read_pending = true;
            }
          }
          const cudaError_t lce = cudaGetLastError();
          if (ce == cudaSuccess) ce = lce;
          if (ce != cudaSuccess) local_aux_p2p_ce = ce;
        }
      };

      bool host_ok = true;
      std::string host_err;
      clear_sc_rank_ce();
      if (need_host_work && any_gpu_cold) {
        if (!cpu_dispatch_) cpu_dispatch_ = std::make_unique<CpuDispatchThread>();
        cpu_dispatch_->launch(run_super_host_work);
        super_cpu_in_flight = true;
        const auto t_gc0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
        run_r([&](int r) {
          stp[r]->expert_pool.run_deferred_gpu_cold();
          rec_sc_ce(r, cudaGetLastError());
        });
        if (pf_prof || do_mprof_sup) {
          for (int r = 0; r < tp_n; ++r) { cudaSetDevice(stp[r]->dev); cudaStreamSynchronize(stp[r]->stream); }
          const auto t_gc1 = std::chrono::steady_clock::now();
          lp_gc_ms = prof_ms_sup(t_gc0, t_gc1);
          if (do_mprof_sup) micro_prof_.prefill.vram_moe_us += sup_us(t_gc0, t_gc1);
        }
        // Wave G.2b: queue LocalAux P2P pull BEFORE waiting on CPU/RemoteAux so PCIe x8 P2P overlaps 100%!
        queue_local_aux_p2p();
        host_ok = cpu_dispatch_->wait(&host_err);
        super_cpu_in_flight = false;
      } else if (any_gpu_cold) {
        const auto t_gc0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
        run_r([&](int r) {
          stp[r]->expert_pool.run_deferred_gpu_cold();
          rec_sc_ce(r, cudaGetLastError());
        });
        if (pf_prof || do_mprof_sup) {
          for (int r = 0; r < tp_n; ++r) { cudaSetDevice(stp[r]->dev); cudaStreamSynchronize(stp[r]->stream); }
          const auto t_gc1 = std::chrono::steady_clock::now();
          lp_gc_ms = prof_ms_sup(t_gc0, t_gc1);
          if (do_mprof_sup) micro_prof_.prefill.vram_moe_us += sup_us(t_gc0, t_gc1);
        }
        queue_local_aux_p2p();
      } else if (need_host_work) {
        queue_local_aux_p2p();
        host_ok = run_super_host_work(&host_err);
      } else {
        queue_local_aux_p2p();
      }
      for (int r = 0; r < tp_n; ++r) {
        if (stp[r]->expert_pool.has_error()) return fail_super(stp[r]->expert_pool.last_error_msg());
      }
      if (!check_sc_rank_ce("super deferred GPU cold")) return false;
      if (local_aux_p2p_ce != cudaSuccess) {
        return fail_super(std::string("super LocalAux P2P queue failed on L") + std::to_string(l) +
                          ": " + cudaGetErrorString(local_aux_p2p_ce));
      }
      if (!host_ok) return fail_super(host_err.empty() ? ("super host MoE failed on L" + std::to_string(l)) : host_err);

      if ((pf_prof || do_mprof_sup) && tp_n == 4 && any_local_aux_p2p) {
        // Measure ONLY the exposed LocalAux P2P tail remaining after CPU/RemoteAux finished!
        const auto t_lp0 = std::chrono::steady_clock::now();
        for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
          const int dst_r = aux_routes[a].y_dst_rank;
          if (dst_r < 0) continue;
          cudaSetDevice(stp[dst_r]->dev);
          cudaStreamSynchronize(stp[dst_r]->stream);
        }
        const auto t_lp1 = std::chrono::steady_clock::now();
        lp_laux_ms += prof_ms_sup(t_lp0, t_lp1);
        if (do_mprof_sup) micro_prof_.prefill.local_aux_p2p_us += sup_us(t_lp0, t_lp1);
      }
      if (have_extra_host) {
        auto& st0 = *stp[0];
        cudaSetDevice(st0.dev);
        for (int off = 0; off < cur_len; off += m_attn) {
          const int mc = std::min(m_attn, cur_len - off);
          const int ybuf = (st0.y_cold_dev_tp[1] != nullptr) ? ((off / m_attn) & 1) : 0;
          const size_t yb = static_cast<size_t>(mc) * Config::kDim * sizeof(float);
          if (!check_ce(cudaMemcpyAsync(st0.y_cold_dev_tp[ybuf], sc.h_y_cold + static_cast<size_t>(off) * Config::kDim,
                                        yb, cudaMemcpyHostToDevice, st0.stream),
                        "super cold H2D")) {
            return false;
          }
          kern::launch_vec_add_f32(d_y_sup[0] + static_cast<size_t>(off) * Config::kDim,
                                   st0.y_cold_dev_tp[ybuf], mc * Config::kDim, st0.stream);
        }
        if (st0.y_cold_h2d_ev != nullptr) {
          if (!check_ce(cudaEventRecord(st0.y_cold_h2d_ev, st0.stream), "super cold H2D event record")) {
            return false;
          }
          super_y_cold_h2d_pending = true;
        }
      }

      if (tp_n > 1) {
        clear_sc_rank_ce();
        run_r([&](int r) {
          rec_sc_ce(r, cudaEventRecord(stp[r]->ffn_ready_ev[0], stp[r]->stream));
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super ffn_ready_ev record")) return false;
      }

      // ---- PHASE 3: Sub-chunked FFN AllReduce + mHC Post across `cur_len` tokens ----
      const auto t_ar2_0 = (pf_prof || do_mprof_sup) ? std::chrono::steady_clock::now() : lp_t0;
      for (int off = 0; off < cur_len; off += m_attn) {
        const int mc = std::min(m_attn, cur_len - off);
        const int row_abs = row_base + off;
        clear_sc_rank_ce();
        run_r([&](int r) {
          auto& st = *stp[r];
          cudaStream_t sm = st.stream;
          if (off == 0) {
            if (h4_gpu_resident) rec_sc_ce(r, cudaStreamWaitEvent(sm, st.mhc_ready_ev, 0));
            if (tp_n > 1) {
              for (int k = 0; k < tp_n; ++k) {
                if (k != r && sc_rank_ce[r] == cudaSuccess) rec_sc_ce(r, cudaStreamWaitEvent(sm, stp[k]->ffn_ready_ev[0], 0));
              }
            }
          }
          if (sc_rank_ce[r] == cudaSuccess) {
            if (h4_gpu_resident) {
              rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, d_h4_sup[r] + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, sm));
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_post, d_post_sup[r] + static_cast<size_t>(off) * 4,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyDeviceToDevice, sm));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_comb, d_comb_sup[r] + static_cast<size_t>(off) * 16,
                                             static_cast<size_t>(mc) * 16 * sizeof(float), cudaMemcpyDeviceToDevice, sm));
              }
            } else {
              rec_sc_ce(r, cudaMemcpyAsync(st.d_h4, sc.h_h4 + static_cast<size_t>(row_abs) * 4 * Config::kDim,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyHostToDevice, sm));
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_post, sc.h_post.data() + static_cast<size_t>(off) * 4,
                                             static_cast<size_t>(mc) * 4 * sizeof(float), cudaMemcpyHostToDevice, sm));
              }
              if (sc_rank_ce[r] == cudaSuccess) {
                rec_sc_ce(r, cudaMemcpyAsync(st.d_comb, sc.h_comb.data() + static_cast<size_t>(off) * 16,
                                             static_cast<size_t>(mc) * 16 * sizeof(float), cudaMemcpyHostToDevice, sm));
              }
            }
          }
          if (sc_rank_ce[r] == cudaSuccess) {
            const size_t yoff = static_cast<size_t>(off) * Config::kDim;
            if (tp_n == 4) {
              kern::launch_p2p_allreduce_f32_4_mhc_post(d_y_sup[0] + yoff, d_y_sup[1] + yoff,
                                                        d_y_sup[2] + yoff, d_y_sup[3] + yoff,
                                                        st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
            } else if (tp_n == 2) {
              kern::launch_p2p_allreduce_f32_2_mhc_post(d_y_sup[0] + yoff, d_y_sup[1] + yoff,
                                                        st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
            } else {
              kern::launch_mhc_post_f32(d_y_sup[0] + yoff, st.d_h4, st.d_post, st.d_comb, st.d_h4_alt, mc, Config::kDim, sm);
            }
            if (h4_gpu_resident) {
              rec_sc_ce(r, cudaMemcpyAsync(d_h4_sup[r] + static_cast<size_t>(row_abs) * 4 * Config::kDim, st.d_h4_alt,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, sm));
            } else if (r == 0) {
              rec_sc_ce(r, cudaMemcpyAsync(sc.h_h4 + static_cast<size_t>(row_abs) * 4 * Config::kDim, st.d_h4_alt,
                                           static_cast<size_t>(mc) * 4 * Config::kDim * sizeof(__half), cudaMemcpyDeviceToHost, sm));
            }
          }
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super Phase 3 FFN AR2 / mHC post")) return false;
      }
      if (tp_n == 4 && ep_aux_mode_) {
        // P1-2 + Codex R2 P1-B: Ensure source NVLink rank stream NEVER overwrites d_x_sup[src_r] on Layer li+1 before
        // ANY LocalAux GPU (active OR inactive!) finishes its Phase-1 P2P X-slice read!
        for (auto& aux_p : local_aux_gpus_) {
          if (aux_p && aux_p->preload_dma_pending &&
              aux_p->preload_src_rank >= 0 && aux_p->preload_src_rank < tp_n) {
            bool waited = false;
            if (aux_p->preload_ev_recorded && aux_p->preload_done_ev != nullptr) {
              cudaSetDevice(stp[aux_p->preload_src_rank]->dev);
              if (cudaStreamWaitEvent(stp[aux_p->preload_src_rank]->stream, aux_p->preload_done_ev, 0) == cudaSuccess) {
                waited = true;
              } else {
                (void)cudaGetLastError();
              }
            }
            if (!waited) {
              if (!sync_local_aux_preload(*aux_p, "phase3 cross-stream fallback")) return false;
            }
          }
        }
      }
      if (tp_n > 1) {
        clear_sc_rank_ce();
        run_r([&](int r) {
          rec_sc_ce(r, cudaEventRecord(stp[r]->ffn_ar_done_ev[0], stp[r]->stream));
          rec_sc_ce(r, cudaGetLastError());
        });
        if (!check_sc_rank_ce("super ffn_ar_done_ev record")) return false;
      }
      const bool must_sync_phase3 =
          !sup_inter_layer_async_env || pf_prof || do_mprof_sup || !h4_gpu_resident ||
          Config::is_index_source(l) || (li + 1 == n_layers);
      if (must_sync_phase3) {
        for (int r = 0; r < tp_n; ++r) {
          cudaSetDevice(stp[r]->dev);
          if (!check_ce(cudaStreamSynchronize(stp[r]->stream), "super phase3 sync")) return false;
        }
        super_y_cold_h2d_pending = false;
        for (auto& aux_p : local_aux_gpus_) {
          if (aux_p) {
            if (!sync_local_aux_preload(*aux_p, "phase3 sync")) return false;
            aux_p->p2p_read_pending = false;
            aux_p->p2p_sup_read_pending = false;
          }
        }
        prev_layer_phase3_async = false;
      } else {
        prev_layer_phase3_async = true;
      }
      group_ran_max_m = std::max(group_ran_max_m, cur_len);
      if (do_mprof_sup) {
        micro_prof_.prefill.nvlink_ar_us += sup_us(t_ar2_0, std::chrono::steady_clock::now());
        ++micro_prof_.prefill.layers;
      }
      if (pf_prof) {
        const auto lp_t1 = std::chrono::steady_clock::now();
        lp_ar2_ms = prof_ms_sup(t_ar2_0, lp_t1);
        const double lp_wall = prof_ms_sup(lp_t0, lp_t1);
        sum_attn_ms += lp_attn_ms;
        sum_sh_ms += lp_sh_ms;
        sum_moe_nv_ms += lp_moe_nv_ms;
        sum_laux_ms += lp_laux_ms;
        sum_raux_ms += lp_raux_ms;
        sum_cpu_ms += lp_cpu_ms;
        sum_gc_ms += lp_gc_ms;
        sum_ar2_ms += lp_ar2_ms;
        sum_wall_ms += lp_wall;
        ++prof_layers_ran;
        if (l == 0 || l == 1 || l == 2 || l == 8 || l == 14 || l == 20 || l == 30 || l == 39) {
          std::fprintf(stderr,
                       "[pf-prof-super] L%02d (TP%d M=%d cpu_nt=%d): attn=%.1fms sh=%.1fms moe_nv=%.1fms local_aux=%.1fms remote_aux=%.1fms cpu_cold=%.1fms(n=%zu) gpu_cold=%.1fms(r=%d) ar2=%.1fms | tot=%.1fms\n",
                       l, tp_n, cur_len, dyn_cpu_nt, lp_attn_ms, lp_sh_ms, lp_moe_nv_ms,
                       lp_laux_ms, lp_raux_ms, lp_cpu_ms, expected_super_cpu,
                       lp_gc_ms, n_gpu_cold_ranks, lp_ar2_ms, lp_wall);
        }
      }
      if (h4_gpu_resident) {
        for (int r = 0; r < tp_n; ++r) {
          std::swap(d_pre_sup[r], d_next_pre_sup[r]);
          auto& sl = find_gpu_slot(stp[r]);
          std::swap(sl.d_pre, sl.d_next_pre);
        }
      } else {
        std::swap(sc.h_pre, sc.h_next_pre);
      }
    }  // end layers
    if (pf_prof && prof_layers_ran > 0) {
      std::fprintf(stderr,
                   "[pf-prof-super] TOTAL (%d layers TP%d M=%d h4_gpu=%d): attn=%.1fms sh=%.1fms moe_nv=%.1fms local_aux=%.1fms remote_aux=%.1fms cpu_cold=%.1fms gpu_cold=%.1fms ar2=%.1fms | wall=%.1fms\n",
                   prof_layers_ran, tp_n, M_tot, h4_gpu_resident ? 1 : 0,
                   sum_attn_ms, sum_sh_ms, sum_moe_nv_ms, sum_laux_ms, sum_raux_ms,
                   sum_cpu_ms, sum_gc_ms, sum_ar2_ms, sum_wall_ms);
    }
    for (int r = 0; r < tp_n; ++r) {
      stp[r]->super_ws_warmed_m = std::max(stp[r]->super_ws_warmed_m, group_ran_max_m);
    }
    if (tp_n == 4 && ep_aux_mode_) {
      for (size_t a = 0; a < local_aux_gpus_.size(); ++a) {
        local_aux_gpus_[a]->super_ws_warmed_m = std::max(local_aux_gpus_[a]->super_ws_warmed_m, aux_ran_max_m[a]);
      }
    }
    if (h4_gpu_resident && need_host_export && !ced_skipped_tail && cur_len > 0) {
      cudaSetDevice(stp[0]->dev);
      if (!check_ce(cudaMemcpy(sc.h_h4 + static_cast<size_t>(row_base) * 4 * Config::kDim,
                               d_h4_sup[0] + static_cast<size_t>(row_base) * 4 * Config::kDim,
                               static_cast<size_t>(cur_len) * 4 * Config::kDim * sizeof(__half),
                               cudaMemcpyDeviceToHost),
                    "super stage-boundary h4 D2H") ||
          !check_ce(cudaMemcpy(sc.h_pre.data() + static_cast<size_t>(row_base) * 4,
                               d_pre_sup[0] + static_cast<size_t>(row_base) * 4,
                               static_cast<size_t>(cur_len) * 4 * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "super stage-boundary pre D2H")) {
        return false;
      }
    }
    return true;
  };

  // Run all stage groups in exact architectural order (pre -> tpep -> post)
  if (pre_tpep_enabled_) {
    StageGpu* p2[2] = {pre_tpep_stages_[0].get(), pre_tpep_stages_[1].get()};
    const bool has_next_grp = tpep_enabled_ || !post_stages_.empty();
    if (!run_super_group(p2, 2, pre_tpep_pool_.get(), static_cast<int>(pre_tpep_stages_[0]->layers.size()), has_next_grp)) {
      return false;
    }
    if (tpep_enabled_) {
      for (int r = 0; r < 4; ++r) {
        if (!handoff_kv_between(*pre_tpep_stages_[static_cast<size_t>(r >> 1)], *tpep_stages_[static_cast<size_t>(r)])) {
          return false;
        }
      }
    }
  } else {
    for (size_t si = 0; si < stages_.size(); ++si) {
      StageGpu* p1[1] = {stages_[si].get()};
      const bool has_next_serial = (si + 1 < stages_.size());
      const bool handoff_to_tpep = (!has_next_serial && tpep_enabled_);
      const bool has_next_grp = has_next_serial || handoff_to_tpep || !post_stages_.empty();
      if (!ced_skipped_tail) {
        if (!run_super_group(p1, 1, nullptr, static_cast<int>(stages_[si]->layers.size()), has_next_grp)) return false;
      }
      if (has_next_serial) {
        if (!handoff_kv_between(*stages_[si], *stages_[si + 1])) return false;
      } else if (handoff_to_tpep) {
        for (int r = 0; r < 4; ++r) {
          if (!handoff_kv_between(*stages_[si], *tpep_stages_[static_cast<size_t>(r)])) return false;
        }
      }
    }
  }

  if (tpep_enabled_) {
    StageGpu* p4[4] = {tpep_stages_[0].get(), tpep_stages_[1].get(), tpep_stages_[2].get(), tpep_stages_[3].get()};
    const bool has_next_grp = !post_stages_.empty();
    if (!ced_skipped_tail) {
      if (!run_super_group(p4, 4, tpep_pool_.get(), static_cast<int>(tpep_stages_[0]->layers.size()), has_next_grp)) return false;
    }
    if (!post_stages_.empty()) {
      if (!handoff_kv_between(*tpep_stages_[0], *post_stages_[0])) return false;
    }
  }

  for (size_t pi = 0; pi < post_stages_.size(); ++pi) {
    StageGpu* p1[1] = {post_stages_[pi].get()};
    const bool has_next_grp = (pi + 1 < post_stages_.size());
    if (!ced_skipped_tail) {
      if (!run_super_group(p1, 1, nullptr, static_cast<int>(post_stages_[pi]->layers.size()), has_next_grp)) return false;
    }
    if (pi + 1 < post_stages_.size()) {
      if (!handoff_kv_between(*post_stages_[pi], *post_stages_[pi + 1])) return false;
    }
  }

  if (super_engram_in_flight && engram_pool_) {
    engram_pool_->wait_layer(1);
    super_engram_in_flight = false;
  }
  pre_ar_attn_in_flight_[0] = pre_ar_attn_in_flight_[1] = false;
  pre_ar_ffn_in_flight_[0] = pre_ar_ffn_in_flight_[1] = false;
  ar_attn_in_flight_[0] = ar_attn_in_flight_[1] = false;
  ar_ffn_in_flight_[0] = ar_ffn_in_flight_[1] = false;

  if (ced_skipped_tail || !is_final) {
    for (StageGpu* st : all_stages) {
      cudaSetDevice(st->dev);
      if (!check_ce(cudaGetLastError(), "super non-final CUDA check")) return false;
    }
    // Codex R3 P1-2: Explicitly verify final stream/DMA drain BEFORE returning true!
    if (!drain_super_in_flight()) {
      return fail_super("run_super_chunk_prefill: final stream/DMA drain failed (non-final)", /*already_drained=*/true);
    }
    super_guard.armed = false;
    if (do_mprof_sup) {
      ++micro_prof_.prefill.steps;
      micro_prof_.prefill.tokens += static_cast<uint64_t>(M_tot);
      micro_prof_.prefill.wall_us += sup_us(sup_wall_t0, std::chrono::steady_clock::now());
    }
    *out_n_accepted = 1;
    out_accepted[0] = 0;
    return true;
  }

  // Final super-chunk: compute terminal `lm_head` on ONLY the very last row (`cur_len - 1`) + DSpark seed!
  const int last_row_abs = row_base + cur_len - 1;
  int32_t next_tok = 0;
  if (term_is_tpep4_) {
    constexpr int V_LOC = Config::kVocabSize / 4;
    for (int r = 0; r < 4; ++r) {
      auto& st = *tpep_stages_[static_cast<size_t>(r)];
      cudaSetDevice(st.dev);
      if (h4_gpu_resident) {
        const auto& sl = find_gpu_slot(&st);
        if (!check_ce(cudaMemcpyAsync(st.d_h4, sl.d_h4 + static_cast<size_t>(last_row_abs) * 4 * Config::kDim,
                                      4ULL * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, st.stream),
                      "super final TP4 h4 D2D") ||
            !check_ce(cudaMemcpyAsync(st.d_pre_mix, sl.d_pre + static_cast<size_t>(last_row_abs) * 4,
                                      4ULL * sizeof(float), cudaMemcpyDeviceToDevice, st.stream),
                      "super final TP4 pre D2D")) {
          return false;
        }
      } else {
        if (!check_ce(cudaMemcpyAsync(st.d_h4, sc.h_h4 + static_cast<size_t>(last_row_abs) * 4 * Config::kDim,
                                      4ULL * Config::kDim * sizeof(__half), cudaMemcpyHostToDevice, st.stream),
                      "super final TP4 h4 H2D") ||
            !check_ce(cudaMemcpyAsync(st.d_pre_mix, sc.h_pre.data() + static_cast<size_t>(last_row_abs) * 4,
                                      4ULL * sizeof(float), cudaMemcpyHostToDevice, st.stream),
                      "super final TP4 pre H2D")) {
          return false;
        }
      }
      kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, st.d_final_norm, st.d_x, 1, Config::kDim, Config::kRmsNormEps, st.stream);
      if (r == 0 && capture_final_hidden_) {
        last_final_hidden_f16_.resize(Config::kDim);
        if (!check_ce(cudaMemcpyAsync(last_final_hidden_f16_.data(), st.d_x,
                                      Config::kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost, st.stream),
                      "super final TP4 hidden D2H")) {
          return false;
        }
      }
      if (st.d_lm_head_fp8_w != nullptr) {
        kern::launch_linear_fp8_to_f32_sm70(st.d_x, st.d_lm_head_fp8_w, st.d_lm_head_fp8_s, st.d_logits, 1, V_LOC, Config::kDim, st.stream);
      } else {
        kern::launch_linear_f16_to_f32_sm70(st.d_x, st.d_lm_head, st.d_logits, 1, V_LOC, Config::kDim, st.stream);
      }
    }
    if (samp.temperature <= 0.0f && out_last_logits == nullptr) {
      kern::TreeChildrenMeta chm {};
      const float* lg0 = tpep_stages_[0]->d_logits;
      const float* lg1 = tpep_stages_[1]->d_logits;
      const float* lg2 = tpep_stages_[2]->d_logits;
      const float* lg3 = tpep_stages_[3]->d_logits;
      for (int r = 0; r < 4; ++r) {
        auto& st = *tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!kern::launch_verify_tree_relaxed_shard_sm70(lg0, lg1, lg2, lg3, r, V_LOC, Config::kVocabSize,
                                                         chm, st.d_verify_part, 1, 0.0f, Config::kPadTokenId, 128000, st.stream)) {
          const cudaError_t lce = cudaGetLastError();
          return check_ce(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation, "super TP4 verify shard scratch alloc");
        }
        if (r != 0) {
          if (!check_ce(cudaEventRecord(st.verify_part_ready_ev, st.stream), "super TP4 verify_part_ready_ev record")) {
            return false;
          }
        }
      }
      auto& st0 = *tpep_stages_[0];
      cudaSetDevice(st0.dev);
      for (int k = 1; k < 4; ++k) {
        if (!check_ce(cudaStreamWaitEvent(st0.stream, tpep_stages_[static_cast<size_t>(k)]->verify_part_ready_ev, 0),
                      "super TP4 verify_part_ready_ev wait")) {
          return false;
        }
      }
      kern::launch_verify_tree_relaxed_p2p4_merge_sm70(
          tpep_stages_[0]->d_verify_part, tpep_stages_[1]->d_verify_part,
          tpep_stages_[2]->d_verify_part, tpep_stages_[3]->d_verify_part,
          chm, st0.d_router_idx, 1, Config::kVocabSize, 0.0f, Config::kPadTokenId, 128000, st0.stream);
      if (!check_ce(cudaMemcpyAsync(&next_tok, st0.d_router_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, st0.stream), "super TP4 argmax D2H") ||
          !check_ce(cudaStreamSynchronize(st0.stream), "super TP4 argmax sync")) {
        return false;
      }
    } else {
      bool sup_sampled_gpu = false;
      if (samp.temperature > 0.0f && out_last_logits == nullptr) {
        if (!gpu_sampler_) gpu_sampler_ = std::make_unique<kern::GpuSamplerWorkspace>();
        kern::GpuSampleParams gp{};
        gp.temperature = samp.temperature;
        gp.top_p = (samp.top_p > 0.0f && samp.top_p <= 1.0f) ? samp.top_p : 1.0f;
        gp.base_seed = samp.seed;
        gp.start_pos = chunk_end - 1;
        gp.is_tree = false;
        const int devs4[4] = {tpep_stages_[0]->dev, tpep_stages_[1]->dev,
                              tpep_stages_[2]->dev, tpep_stages_[3]->dev};
        const cudaStream_t streams4[4] = {tpep_stages_[0]->stream, tpep_stages_[1]->stream,
                                          tpep_stages_[2]->stream, tpep_stages_[3]->stream};
        const float* const d_lg4[4] = {tpep_stages_[0]->d_logits, tpep_stages_[1]->d_logits,
                                       tpep_stages_[2]->d_logits, tpep_stages_[3]->d_logits};
        bool any_fb = true;
        uint32_t fb_mask = 1u;
        const bool ok = gpu_sampler_->sample_tp4(devs4, streams4, d_lg4, 1, V_LOC, Config::kVocabSize,
                                                 gp, &next_tok, &any_fb, &fb_mask);
        for (int r = 0; r < 4; ++r) {
          cudaSetDevice(devs4[r]);
          if (!check_ce(cudaGetLastError(), "super TP4 gpu_sampler CUDA check")) return false;
        }
        if (ok && !any_fb && fb_mask == 0u) sup_sampled_gpu = true;
      }
      if (!sup_sampled_gpu) {
        std::vector<float> logits(Config::kVocabSize);
        for (int r = 0; r < 4; ++r) {
          auto& st = *tpep_stages_[static_cast<size_t>(r)];
          cudaSetDevice(st.dev);
          if (!check_ce(cudaMemcpyAsync(logits.data() + static_cast<size_t>(r) * V_LOC, st.d_logits,
                                        static_cast<size_t>(V_LOC) * sizeof(float), cudaMemcpyDeviceToHost, st.stream),
                        "super TP4 logits D2H")) {
            return false;
          }
        }
        for (int r = 0; r < 4; ++r) {
          cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
          if (!check_ce(cudaStreamSynchronize(tpep_stages_[static_cast<size_t>(r)]->stream), "super TP4 logits sync")) return false;
        }
        if (samp.temperature <= 0.0f) {
          next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        } else {
          next_tok = sample_row_spec_exact_f32(logits.data(), Config::kVocabSize, samp.temperature, samp.top_p,
                                               samp.seed, chunk_end - 1, 0);
        }
        if (out_last_logits) *out_last_logits = std::move(logits);
      }
    }
  } else {
    StageGpu& term = !post_stages_.empty() ? *post_stages_.back() : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
    cudaSetDevice(term.dev);
    if (h4_gpu_resident) {
      const auto& sl = find_gpu_slot(&term);
      if (!check_ce(cudaMemcpyAsync(term.d_h4, sl.d_h4 + static_cast<size_t>(last_row_abs) * 4 * Config::kDim,
                                    4ULL * Config::kDim * sizeof(__half), cudaMemcpyDeviceToDevice, term.stream),
                    "super final h4 D2D") ||
          !check_ce(cudaMemcpyAsync(term.d_pre_mix, sl.d_pre + static_cast<size_t>(last_row_abs) * 4,
                                    4ULL * sizeof(float), cudaMemcpyDeviceToDevice, term.stream),
                    "super final pre D2D")) {
        return false;
      }
    } else {
      if (!check_ce(cudaMemcpyAsync(term.d_h4, sc.h_h4 + static_cast<size_t>(last_row_abs) * 4 * Config::kDim,
                                    4ULL * Config::kDim * sizeof(__half), cudaMemcpyHostToDevice, term.stream),
                    "super final h4 H2D") ||
          !check_ce(cudaMemcpyAsync(term.d_pre_mix, sc.h_pre.data() + static_cast<size_t>(last_row_abs) * 4,
                                    4ULL * sizeof(float), cudaMemcpyHostToDevice, term.stream),
                    "super final pre H2D")) {
        return false;
      }
    }
    kern::launch_mhc_pre_rmsnorm_f16(term.d_h4, term.d_pre_mix, term.d_final_norm, term.d_x, 1, Config::kDim, Config::kRmsNormEps, term.stream);
    if (capture_final_hidden_) {
      last_final_hidden_f16_.resize(Config::kDim);
      if (!check_ce(cudaMemcpyAsync(last_final_hidden_f16_.data(), term.d_x,
                                    Config::kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost, term.stream),
                    "super final hidden D2H")) {
        return false;
      }
    }
    if (term.d_lm_head_fp8_w != nullptr) {
      kern::launch_linear_fp8_to_f32_sm70(term.d_x, term.d_lm_head_fp8_w, term.d_lm_head_fp8_s, term.d_logits, 1, Config::kVocabSize, Config::kDim, term.stream);
    } else {
      kern::launch_linear_f16_to_f32_sm70(term.d_x, term.d_lm_head, term.d_logits, 1, Config::kVocabSize, Config::kDim, term.stream);
    }
    if (samp.temperature <= 0.0f && out_last_logits == nullptr) {
      kern::launch_argmax_f32(term.d_logits, term.d_router_idx, Config::kVocabSize, term.stream);
      if (!check_ce(cudaMemcpyAsync(&next_tok, term.d_router_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, term.stream), "super argmax D2H") ||
          !check_ce(cudaStreamSynchronize(term.stream), "super argmax sync")) {
        return false;
      }
    } else {
      bool sup_sampled_gpu = false;
      if (samp.temperature > 0.0f && out_last_logits == nullptr) {
        if (!gpu_sampler_) gpu_sampler_ = std::make_unique<kern::GpuSamplerWorkspace>();
        kern::GpuSampleParams gp{};
        gp.temperature = samp.temperature;
        gp.top_p = (samp.top_p > 0.0f && samp.top_p <= 1.0f) ? samp.top_p : 1.0f;
        gp.base_seed = samp.seed;
        gp.start_pos = chunk_end - 1;
        gp.is_tree = false;
        bool any_fb = true;
        uint32_t fb_mask = 1u;
        const bool ok = gpu_sampler_->sample_single(term.dev, term.stream, term.d_logits, 1, Config::kVocabSize,
                                                    gp, &next_tok, &any_fb, &fb_mask);
        cudaSetDevice(term.dev);
        if (!check_ce(cudaGetLastError(), "super single gpu_sampler CUDA check")) return false;
        if (ok && !any_fb && fb_mask == 0u) sup_sampled_gpu = true;
      }
      if (!sup_sampled_gpu) {
        std::vector<float> logits(Config::kVocabSize);
        if (!check_ce(cudaMemcpyAsync(logits.data(), term.d_logits, Config::kVocabSize * sizeof(float), cudaMemcpyDeviceToHost, term.stream), "super logits D2H") ||
            !check_ce(cudaStreamSynchronize(term.stream), "super logits sync")) {
          return false;
        }
        if (samp.temperature <= 0.0f) {
          next_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        } else {
          next_tok = sample_row_spec_exact_f32(logits.data(), Config::kVocabSize, samp.temperature, samp.top_p,
                                               samp.seed, chunk_end - 1, 0);
        }
        if (out_last_logits) *out_last_logits = std::move(logits);
      }
    }
  }

  *out_n_accepted = 1;
  out_accepted[0] = next_tok;
  last_prefill_seqlen_ = cur_len;
  last_prefill_dspark_rows_ = (take_dspark > 0) ? take_dspark : std::min(cur_len, Config::kSlidingWindow);
  if (out_next_tree) out_next_tree->init_linear(&next_tok, 1);

  const auto sup_ds0 = do_mprof_sup ? std::chrono::steady_clock::now() : sup_wall_t0;
  if (dspark_ && dspark_->is_loaded() && last_prefill_dspark_rows_ > 0) {
    const int dspark_b = std::clamp((samp.dspark_block > 0) ? samp.dspark_block : Config::kDsparkBlockSize,
                                    1, Config::kMaxDsparkBlock);
    const int pf_seed_len = last_prefill_dspark_rows_;
    const int pf_seed_start = chunk_end - pf_seed_len;
    if (dspark_->is_tpep4() && term_is_tpep4_) {
      const __half* mh4[4] = {tpep_stages_[0]->d_main_hiddens, tpep_stages_[1]->d_main_hiddens,
                              tpep_stages_[2]->d_main_hiddens, tpep_stages_[3]->d_main_hiddens};
      std::string ps_err;
      if (!dspark_->prefill_seed_tpep4(mh4, pf_seed_len, pf_seed_start,
                                       /*sync_streams=*/!(run_dspark && out_next_tree != nullptr), &ps_err)) {
        return fail_super(ps_err.empty() ? "super DSpark prefill_seed_tpep4 failed" : ps_err);
      }
      if (run_dspark && out_next_tree != nullptr) {
        uint2* const ds_ll8[4] = {tpep_stages_[0]->d_ll8_buf, tpep_stages_[1]->d_ll8_buf,
                                  tpep_stages_[2]->d_ll8_buf, tpep_stages_[3]->d_ll8_buf};
        uint2* const* ds_ll8_ptr = (ll8_enabled_ && ds_ll8[0] && ds_ll8[1] && ds_ll8[2] && ds_ll8[3]) ? ds_ll8 : nullptr;
        if (ds_ll8_ptr != nullptr) {
          const cudaError_t hce = ensure_ll8_headroom(2u * static_cast<uint32_t>(Config::kNumMtpLayers));
          if (hce != cudaSuccess) {
            return fail_super(std::string("super DSpark LL16/LL8 headroom wrap reset failed: ") + cudaGetErrorString(hce));
          }
        }
        uint32_t* ds_ll8_flag = ds_ll8_ptr ? &ll8_flag_ : nullptr;
        const size_t off_last = static_cast<size_t>(pf_seed_len - 1) * (3 * Config::kDim);
        const __half* last_mh4[4] = {mh4[0] + off_last, mh4[1] + off_last, mh4[2] + off_last, mh4[3] + off_last};
        std::string ds_err;
        if (dspark_->draft_tree_tpep4(next_tok, last_mh4, 1, chunk_end - 1, samp,
                                      dspark_b, out_next_tree, out_draft_conf,
                                      ds_ll8_ptr, ds_ll8_flag, kLl8Slots, &ds_err) < 0) {
          return fail_super(ds_err.empty() ? "super DSpark draft_tree_tpep4 failed" : ds_err);
        }
      }
    } else {
      StageGpu& term = !post_stages_.empty() ? *post_stages_.back() : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
      cudaSetDevice(term.dev);
      std::string ps_err;
      if (!dspark_->prefill_seed(term.d_main_hiddens, pf_seed_len, pf_seed_start, term.stream,
                                 /*sync_stream=*/!(run_dspark && out_next_tree != nullptr), &ps_err)) {
        return fail_super(ps_err.empty() ? "super DSpark prefill_seed failed" : ps_err);
      }
      if (run_dspark && out_next_tree != nullptr) {
        const __half* last_mh = term.d_main_hiddens + static_cast<size_t>(pf_seed_len - 1) * (3 * Config::kDim);
        std::string ds_err;
        if (dspark_->draft_tree(next_tok, last_mh, 1, chunk_end - 1, samp,
                                dspark_b, out_next_tree, out_draft_conf, term.stream, &ds_err) < 0) {
          return fail_super(ds_err.empty() ? "super DSpark draft_tree failed" : ds_err);
        }
      }
    }
  }
  // Codex R3 P1-2: Explicitly verify final stream/DSpark drain BEFORE returning true!
  if (!drain_super_in_flight()) {
    return fail_super("run_super_chunk_prefill: final stream/DSpark drain failed", /*already_drained=*/true);
  }
  super_guard.armed = false;
  if (do_mprof_sup) {
    const auto sup_wall_t1 = std::chrono::steady_clock::now();
    ++micro_prof_.prefill.steps;
    micro_prof_.prefill.tokens += static_cast<uint64_t>(M_tot);
    micro_prof_.prefill.accepted_tokens += 1ULL;
    micro_prof_.prefill.dspark_treespark_us += sup_us(sup_ds0, sup_wall_t1);
    micro_prof_.prefill.wall_us += sup_us(sup_wall_t0, sup_wall_t1);
  }
  return true;
}

bool Ds41StagePipeline::forward_single_node(const int32_t* token_ids, int seqlen, int start_pos,
                                            const uint8_t* image_mask, const uint16_t* vision_override_f16,
                                            bool is_prefill, bool run_dspark, const SamplingParams& samp,
                                            const SpecTree* in_tree,
                                            int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                                            SpecTree* out_next_tree, float out_draft_conf[Config::kMaxSpecWindow],
                                            std::string* err, SingleNodeStepProfile* out_prof,
                                            std::vector<float>* out_last_logits,
                                            const HostVerifyCallback* host_verify_cb,
                                            int prompt_total_end_pos,
                                            const GpuVerifyCallback* gpu_verify_cb) {
  if (pipeline_poisoned_) {
    if (out_n_accepted) *out_n_accepted = 0;
    if (out_last_logits) out_last_logits->clear();
    if (out_next_tree) out_next_tree->M = 0;
    if (err) *err = "forward_single_node: pipeline poisoned after unrecoverable GPU/stream error (re-init required)";
    return false;
  }
  if ((stages_.empty() && pre_tpep_stages_.empty() && tpep_stages_.empty() && post_stages_.empty()) || !embed_host_f16_) {
    if (err) *err = "Single-node pipeline not initialized or missing embed.weight";
    return false;
  }

  // Wave G.2: Layer-First Super-Chunk Prefill (`VXDS_PF_SUPER_CHUNK`, default 2048 when T >= 1024):
  // Transparently coalesces sequential prefill chunks (e.g. 512-tok chunks from vx-prefill / serve) OR handles
  // direct large prefill calls, keeping Attention/CSA2 sub-chunked at <=512 while running ONE layer-wide MoE FFN!
  if (!in_super_flush_) {
    const bool super_eligible =
        (pf_super_chunk_ > cfg_.max_chunk) && is_prefill &&
        (image_mask == nullptr) && (vision_override_f16 == nullptr) &&
        !cfg_.collect_imatrix && (out_prof == nullptr) && (in_tree == nullptr) &&
        (host_verify_cb == nullptr) && (gpu_verify_cb == nullptr) &&
        (prompt_total_end_pos >= 1024) && (start_pos >= 0) &&
        (seqlen > 0) && (start_pos + seqlen <= prompt_total_end_pos) &&
        (prompt_total_end_pos <= cfg_.max_ctx) &&
        (token_ids != nullptr) && (out_n_accepted != nullptr) && (out_accepted != nullptr);

    if (!pf_pending_toks_.empty()) {
      const bool contiguous =
          super_eligible &&
          (start_pos == pf_pending_start_pos_ + static_cast<int>(pf_pending_toks_.size())) &&
          (prompt_total_end_pos == pf_pending_end_pos_);
      if (!contiguous) {
        if (!flush_pending_prefill(err)) return false;
      } else {
        if (static_cast<int>(pf_pending_toks_.size()) + seqlen > pf_super_chunk_) {
          if (!flush_pending_prefill(err)) return false;
          pf_pending_start_pos_ = start_pos;
          pf_pending_end_pos_ = prompt_total_end_pos;
        }
        pf_pending_toks_.insert(pf_pending_toks_.end(), token_ids, token_ids + seqlen);
        const bool is_final = (start_pos + seqlen >= prompt_total_end_pos) || (out_last_logits != nullptr) || run_dspark;
        const bool at_cap = (static_cast<int>(pf_pending_toks_.size()) >= pf_super_chunk_);
        if (!is_final && !at_cap) {
          *out_n_accepted = 1;
          out_accepted[0] = 0;
          return true;
        }
        std::vector<int32_t> batch = std::move(pf_pending_toks_);
        const int b_start = pf_pending_start_pos_;
        const int b_end = pf_pending_end_pos_;
        pf_pending_toks_.clear();
        pf_pending_start_pos_ = -1;
        pf_pending_end_pos_ = -1;
        return run_super_chunk_prefill(batch.data(), static_cast<int>(batch.size()), b_start, b_end,
                                       is_final, run_dspark, samp, out_n_accepted, out_accepted,
                                       out_next_tree, out_draft_conf, out_last_logits, err);
      }
    }
    if (super_eligible && (prompt_total_end_pos - start_pos) >= 1024) {
      const bool is_final = (start_pos + seqlen >= prompt_total_end_pos) || (out_last_logits != nullptr) || run_dspark;
      if (seqlen >= 1024) {
        return run_super_chunk_prefill(token_ids, seqlen, start_pos, prompt_total_end_pos,
                                       is_final, run_dspark, samp, out_n_accepted, out_accepted,
                                       out_next_tree, out_draft_conf, out_last_logits, err);
      }
      if (!is_final) {
        pf_pending_start_pos_ = start_pos;
        pf_pending_end_pos_ = prompt_total_end_pos;
        pf_pending_toks_.assign(token_ids, token_ids + seqlen);
        *out_n_accepted = 1;
        out_accepted[0] = 0;
        return true;
      }
    }
  }
  struct DecProfGuard {
    bool& flag;
    DecProfGuard(bool& f, bool v) : flag(f) { flag = v; }
    ~DecProfGuard() { flag = false; }
  };
  [[maybe_unused]] DecProfGuard dec_prof_guard(dec_prof_active_step_, dec_prof_enabled_ && !is_prefill);
  const bool is_tree = (!is_prefill && in_tree != nullptr && in_tree->is_tree);
  const int32_t* ids = is_tree ? in_tree->tok : token_ids;
  if (is_tree) seqlen = in_tree->M;
  if (!ids || !out_n_accepted || !out_accepted ||
      seqlen <= 0 || seqlen > cfg_.max_chunk || start_pos < 0 ||
      (is_tree && (seqlen > Config::kMaxSpecWindow ||
                   start_pos + in_tree->max_depth() >= cfg_.max_ctx ||
                   start_pos + seqlen > cfg_.max_ctx + Config::kMaxSpecWindow)) ||
      (!is_tree && start_pos + seqlen > cfg_.max_ctx)) {
    if (err) {
      *err = "forward_single_node: invalid args or context overflow (seqlen=" + std::to_string(seqlen) +
             ", start_pos=" + std::to_string(start_pos) +
             ", max_chunk=" + std::to_string(cfg_.max_chunk) +
             ", max_ctx=" + std::to_string(cfg_.max_ctx) + ")";
    }
    return false;
  }
  if (is_prefill) {
    last_prefill_seqlen_ = seqlen;
    last_prefill_dspark_rows_ = 0;
  }

  auto fail_step = [&](const std::string& msg) -> bool {
    if (engram_prefetched_ && engram_pool_) {
      engram_pool_->wait_layer(1);
      engram_prefetched_ = false;
    }
    if (out_n_accepted) *out_n_accepted = 0;
    if (out_last_logits) out_last_logits->clear();
    if (out_next_tree) out_next_tree->M = 0;
    if (err) *err = msg;
    if (dspark_ && dspark_->unrecoverable_error()) pipeline_poisoned_ = true;
    if (coll_launch_aborted_ || (dspark_ && dspark_->needs_recovery())) {
      recover_after_partial_launch_failure();
    } else if (!pipeline_poisoned_) {
      reset_kv();
    }
    return false;
  };
  auto check_ce = [&](cudaError_t ce, const char* what) -> bool {
    if (ce != cudaSuccess) {
      return fail_step(std::string("forward_single_node: ") + what + ": " + cudaGetErrorString(ce));
    }
    return true;
  };

  auto t_start = std::chrono::steady_clock::now();
  static const bool step_prof = (std::getenv("VXDS_STEP_PROFILE") != nullptr);

  // 1. Engram hashes (tree-aware without mutating seq_cache if is_tree) + async 4-thread prefetch pool
  std::vector<uint8_t> engram_mask;
  const uint8_t* emask_ptr = nullptr;
  if (image_mask != nullptr) {
    engram_mask.resize(static_cast<size_t>(seqlen));
    for (int i = 0; i < seqlen; ++i) engram_mask[static_cast<size_t>(i)] = image_mask[i] ? 0 : 1;
    emask_ptr = engram_mask.data();
  }
  engram_prefetched_ = false;
  if (has_engram_) {
    const auto mp_eh0 = micro_prof_enabled_ ? std::chrono::steady_clock::now() : t_start;
    h_engram_hashes_.resize(static_cast<size_t>(seqlen) * EngramHostRuntime::kNumLayers * EngramHostRuntime::kHashCols);
    if (is_tree) {
      engram_host_.compute_hashes_tree(ids, in_tree->parent, seqlen, start_pos, h_engram_hashes_.data());
    } else {
      engram_host_.compute_hashes(ids, seqlen, start_pos, emask_ptr, h_engram_hashes_.data());
    }
    if (engram_pool_ && h_engram_pin_[0] != nullptr && h_engram_pin_[1] != nullptr && seqlen <= h_engram_pin_cap_) {
      engram_pool_->start(&engram_host_, h_engram_hashes_.data(), seqlen, h_engram_pin_[0], h_engram_pin_[1]);
      engram_prefetched_ = true;
    }
    if (micro_prof_enabled_) {
      auto& mc = is_prefill ? micro_prof_.prefill : micro_prof_.decode;
      mc.engram_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - mp_eh0).count();
    }
  }

  // 2. Gather token embeddings into pinned host buffer
  std::vector<uint16_t> h_emb_fallback;
  uint16_t* h_emb = nullptr;
  if (h_emb_pin_ && seqlen <= h_emb_pin_cap_) {
    h_emb = h_emb_pin_;
  } else {
    h_emb_fallback.resize(static_cast<size_t>(seqlen) * Config::kDim);
    h_emb = h_emb_fallback.data();
  }
  for (int i = 0; i < seqlen; ++i) {
    const int32_t tid = ids[i];
    if (image_mask && image_mask[i] && vision_override_f16) {
      std::memcpy(h_emb + static_cast<size_t>(i) * Config::kDim,
                  vision_override_f16 + static_cast<size_t>(i) * Config::kDim,
                  Config::kDim * sizeof(uint16_t));
    } else {
      if (tid < 0 || tid >= Config::kVocabSize) {
        return fail_step("forward_single_node: token_id out of range: " + std::to_string(tid));
      }
      std::memcpy(h_emb + static_cast<size_t>(i) * Config::kDim,
                  embed_host_f16_ + static_cast<size_t>(tid) * Config::kDim,
                  Config::kDim * sizeof(uint16_t));
    }
  }

  int active_kv_slot = -1, active_comp_len = 0, active_topk_k = 0;
  const int chunk_end = start_pos + seqlen;
  int cur_start = start_pos;
  int cur_len = seqlen;
  CedLayerCtx ced {};
  // CED-min computes every decoder layer's required tail relative to `eff_prompt_end` (>= `chunk_end`),
  // skipping irrelevant middle chunks cleanly while disabling skipping if a caller asks for mid-chunk logits/DSpark.
  const int eff_prompt_end = (prompt_total_end_pos > 0) ? std::max(prompt_total_end_pos, chunk_end) : chunk_end;
  ced.prompt_end_pos = is_prefill ? eff_prompt_end : -1;
  const bool need_chunk_outputs = (out_last_logits != nullptr) || run_dspark;
  ced.active = is_prefill && cfg_.ced_min && (ced.prompt_end_pos > 0) &&
               (!need_chunk_outputs || chunk_end >= eff_prompt_end) &&
               !cfg_.collect_imatrix && (image_mask == nullptr);
  ced.clamp_dspark_tail = ced.active;
  bool ced_skipped_tail = false;

  auto shift_stage_rows = [&](StageGpu& st, int drop, int new_len) -> bool {
    cudaSetDevice(st.dev);
    if (!check_ce(cudaMemcpyAsync(st.d_h4_alt,
                                  st.d_h4 + static_cast<size_t>(drop) * 4 * Config::kDim,
                                  static_cast<size_t>(new_len) * 4 * Config::kDim * sizeof(__half),
                                  cudaMemcpyDeviceToDevice, st.stream),
                  "shift_stage_rows d_h4") ||
        !check_ce(cudaMemcpyAsync(st.d_next_pre,
                                  st.d_pre_mix + static_cast<size_t>(drop) * 4,
                                  static_cast<size_t>(new_len) * 4 * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st.stream),
                  "shift_stage_rows d_pre_mix")) {
      return false;
    }
    std::swap(st.d_h4, st.d_h4_alt);
    std::swap(st.d_pre_mix, st.d_next_pre);
    return true;
  };

  auto handoff_kv_only = [&](StageGpu& src, StageGpu& dst) -> bool {
    const int next_slot = Config::kv_source_of(dst.l_begin) >= 0
                              ? Config::kv_source_slot(Config::kv_source_of(dst.l_begin))
                              : -1;
    if (next_slot < 0 || next_slot != active_kv_slot || !src.compress_kv[next_slot] || !dst.compress_kv[next_slot]) return true;
    const int ratio = (next_slot < 3) ? 2 : 1;
    const int prev_rows = start_pos / ratio;
    const int new_rows = active_comp_len - prev_rows;
    if (new_rows <= 0) return true;
    int can_p2p = (dst.dev == src.dev) ? 1 : 0;
    if (!can_p2p) cudaDeviceCanAccessPeer(&can_p2p, dst.dev, src.dev);
    if (can_p2p == 1) {
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaStreamWaitEvent(dst.stream, src.stage_done_ev, 0), "handoff_kv_only P2P wait") ||
          !check_ce(cudaMemcpyPeerAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, dst.dev,
                                        src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, src.dev,
                                        static_cast<size_t>(new_rows) * Config::kHeadDim * sizeof(uint16_t), dst.stream),
                    "handoff_kv_only P2P compress_kv") ||
          !check_ce(cudaMemcpyPeerAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, dst.dev,
                                        src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, src.dev,
                                        static_cast<size_t>(new_rows) * Config::kIndexHeadDim * sizeof(uint16_t), dst.stream),
                    "handoff_kv_only P2P index_k")) {
        return false;
      }
    } else {
      cudaSetDevice(src.dev);
      h_comp_kv_xfer_.resize(static_cast<size_t>(new_rows) * Config::kHeadDim);
      h_idx_k_xfer_.resize(static_cast<size_t>(new_rows) * Config::kIndexHeadDim);
      if (!check_ce(cudaMemcpyAsync(h_comp_kv_xfer_.data(), src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                    h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, src.stream),
                    "handoff_kv_only D2H compress_kv") ||
          !check_ce(cudaMemcpyAsync(h_idx_k_xfer_.data(), src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                    h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, src.stream),
                    "handoff_kv_only D2H index_k") ||
          !check_ce(cudaStreamSynchronize(src.stream), "handoff_kv_only sync")) {
        return false;
      }
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaMemcpyAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                    h_comp_kv_xfer_.data(), h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                    "handoff_kv_only H2D compress_kv") ||
          !check_ce(cudaMemcpyAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                    h_idx_k_xfer_.data(), h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                    "handoff_kv_only H2D index_k")) {
        return false;
      }
    }
    return true;
  };

  if (!stages_.empty()) {
    auto& st0 = *stages_[0];
    cudaSetDevice(st0.dev);
    if (!check_ce(cudaMemcpyAsync(st0.d_x, h_emb, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, st0.stream),
                  "H2D embedding copy")) {
      return false;
    }
    kern::launch_mhc_expand_init(st0.d_x, st0.d_h4, st0.d_pre_mix, seqlen, Config::kDim, st0.stream);
  } else if (pre_tpep_enabled_) {
    const size_t emb_b = static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t);
    cudaError_t pre_ce[2] = {cudaSuccess, cudaSuccess};
    auto init_pre = [&](int r) {
      auto& st = *pre_tpep_stages_[static_cast<size_t>(r)];
      pre_ce[r] = cudaMemcpyAsync(st.d_x, h_emb, emb_b, cudaMemcpyHostToDevice, st.stream);
      if (pre_ce[r] == cudaSuccess) {
        kern::launch_mhc_expand_init(st.d_x, st.d_h4, st.d_pre_mix, seqlen, Config::kDim, st.stream);
      }
      const cudaError_t lce = cudaGetLastError();
      if (pre_ce[r] == cudaSuccess && lce != cudaSuccess) pre_ce[r] = lce;
    };
    if (pre_tpep_pool_) pre_tpep_pool_->run_parallel(init_pre);
    else for (int r = 0; r < 2; ++r) { cudaSetDevice(pre_tpep_stages_[static_cast<size_t>(r)]->dev); init_pre(r); }
    for (int r = 0; r < 2; ++r) {
      if (!check_ce(pre_ce[r], "H2D embedding copy (TP2)")) return false;
    }
  } else if (tpep_enabled_) {
    for (int r = 0; r < 4; ++r) {
      auto& st = *tpep_stages_[static_cast<size_t>(r)];
      cudaSetDevice(st.dev);
      if (!check_ce(cudaMemcpyAsync(st.d_x, h_emb, static_cast<size_t>(seqlen) * Config::kDim * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D embedding copy (TP4)")) {
        return false;
      }
      kern::launch_mhc_expand_init(st.d_x, st.d_h4, st.d_pre_mix, seqlen, Config::kDim, st.stream);
    }
  }

  auto handoff_stage_to_dst = [&](StageGpu& src, StageGpu& dst, bool xfer_cand) -> bool {
    const size_t x_bytes = static_cast<size_t>(cur_len) * 4 * Config::kDim * sizeof(__half);
    const size_t p_bytes = static_cast<size_t>(cur_len) * 4 * sizeof(float);
    const int next_slot = Config::kv_source_of(dst.l_begin) >= 0
                              ? Config::kv_source_slot(Config::kv_source_of(dst.l_begin))
                              : -1;
    const bool xfer_kv = (next_slot >= 0 && next_slot == active_kv_slot &&
                          src.compress_kv[next_slot] && dst.compress_kv[next_slot]);
    int prev_rows = 0, new_rows = 0;
    if (xfer_kv) {
      const int ratio = (next_slot < 3) ? 2 : 1;
      prev_rows = start_pos / ratio;
      new_rows = active_comp_len - prev_rows;
    }
    int can_p2p = 0;
    if (dst.dev == src.dev) can_p2p = 1;
    else cudaDeviceCanAccessPeer(&can_p2p, dst.dev, src.dev);

    const size_t topk_src_off = static_cast<size_t>(ced.topk_row_offset) * active_topk_k;
    const size_t cand_src_off = static_cast<size_t>(ced.cand_row_offset) * active_comp_len;
    if (can_p2p == 1) {
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaStreamWaitEvent(dst.stream, src.stage_done_ev, 0), "handoff P2P wait") ||
          !check_ce(cudaMemcpyPeerAsync(dst.d_h4, dst.dev, src.d_h4, src.dev, x_bytes, dst.stream), "handoff P2P d_h4") ||
          !check_ce(cudaMemcpyPeerAsync(dst.d_pre_mix, dst.dev, src.d_pre_mix, src.dev, p_bytes, dst.stream), "handoff P2P d_pre_mix")) {
        return false;
      }
      if (xfer_kv && new_rows > 0) {
        if (!check_ce(cudaMemcpyPeerAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, dst.dev,
                                          src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim, src.dev,
                                          static_cast<size_t>(new_rows) * Config::kHeadDim * sizeof(uint16_t), dst.stream),
                      "handoff P2P compress_kv") ||
            !check_ce(cudaMemcpyPeerAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, dst.dev,
                                          src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim, src.dev,
                                          static_cast<size_t>(new_rows) * Config::kIndexHeadDim * sizeof(uint16_t), dst.stream),
                      "handoff P2P index_k")) {
          return false;
        }
      }
      if (xfer_kv && active_topk_k > 0) {
        if (!check_ce(cudaMemcpyPeerAsync(dst.shared_topk_idxs, dst.dev, src.shared_topk_idxs + topk_src_off, src.dev,
                                          static_cast<size_t>(cur_len) * active_topk_k * sizeof(int32_t), dst.stream),
                      "handoff P2P shared_topk_idxs")) {
          return false;
        }
      }
      if (xfer_cand && src.candidate_mask && dst.candidate_mask &&
          active_comp_len > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize) {
        if (!check_ce(cudaMemcpyPeerAsync(dst.candidate_mask, dst.dev, src.candidate_mask + cand_src_off, src.dev,
                                          static_cast<size_t>(cur_len) * active_comp_len, dst.stream),
                      "handoff P2P candidate_mask")) {
          return false;
        }
      }
    } else {
      cudaSetDevice(src.dev);
      h_x_stage_.resize(static_cast<size_t>(cur_len) * 4 * Config::kDim);
      h_pre_stage_.resize(static_cast<size_t>(cur_len) * 4);
      if (!check_ce(cudaMemcpyAsync(h_x_stage_.data(), src.d_h4, x_bytes, cudaMemcpyDeviceToHost, src.stream), "handoff D2H d_h4") ||
          !check_ce(cudaMemcpyAsync(h_pre_stage_.data(), src.d_pre_mix, p_bytes, cudaMemcpyDeviceToHost, src.stream), "handoff D2H d_pre_mix")) {
        return false;
      }
      if (xfer_kv && new_rows > 0) {
        h_comp_kv_xfer_.resize(static_cast<size_t>(new_rows) * Config::kHeadDim);
        h_idx_k_xfer_.resize(static_cast<size_t>(new_rows) * Config::kIndexHeadDim);
        if (!check_ce(cudaMemcpyAsync(h_comp_kv_xfer_.data(), src.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                      h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, src.stream),
                      "handoff D2H compress_kv") ||
            !check_ce(cudaMemcpyAsync(h_idx_k_xfer_.data(), src.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                      h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, src.stream),
                      "handoff D2H index_k")) {
          return false;
        }
      }
      if (xfer_kv && active_topk_k > 0) {
        h_topk_xfer_.resize(static_cast<size_t>(cur_len) * active_topk_k);
        if (!check_ce(cudaMemcpyAsync(h_topk_xfer_.data(), src.shared_topk_idxs + topk_src_off, h_topk_xfer_.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, src.stream),
                      "handoff D2H shared_topk_idxs")) {
          return false;
        }
      }
      if (xfer_cand && src.candidate_mask && dst.candidate_mask &&
          active_comp_len > Config::kCandidateTopKBlocks * Config::kCandidateBlockSize) {
        h_cand_xfer_.resize(static_cast<size_t>(cur_len) * active_comp_len);
        if (!check_ce(cudaMemcpyAsync(h_cand_xfer_.data(), src.candidate_mask + cand_src_off, h_cand_xfer_.size(),
                                      cudaMemcpyDeviceToHost, src.stream),
                      "handoff D2H candidate_mask")) {
          return false;
        }
      }
      if (!check_ce(cudaStreamSynchronize(src.stream), "handoff sync")) return false;
      cudaSetDevice(dst.dev);
      if (!check_ce(cudaMemcpyAsync(dst.d_h4, h_x_stage_.data(), x_bytes, cudaMemcpyHostToDevice, dst.stream), "handoff H2D d_h4") ||
          !check_ce(cudaMemcpyAsync(dst.d_pre_mix, h_pre_stage_.data(), p_bytes, cudaMemcpyHostToDevice, dst.stream), "handoff H2D d_pre_mix")) {
        return false;
      }
      if (xfer_kv && new_rows > 0) {
        if (!check_ce(cudaMemcpyAsync(dst.compress_kv[next_slot] + static_cast<size_t>(prev_rows) * Config::kHeadDim,
                                      h_comp_kv_xfer_.data(), h_comp_kv_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                      "handoff H2D compress_kv") ||
            !check_ce(cudaMemcpyAsync(dst.index_k[next_slot] + static_cast<size_t>(prev_rows) * Config::kIndexHeadDim,
                                      h_idx_k_xfer_.data(), h_idx_k_xfer_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, dst.stream),
                      "handoff H2D index_k")) {
          return false;
        }
      }
      if (xfer_kv && active_topk_k > 0) {
        if (!check_ce(cudaMemcpyAsync(dst.shared_topk_idxs, h_topk_xfer_.data(), h_topk_xfer_.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, dst.stream),
                      "handoff H2D shared_topk_idxs")) {
          return false;
        }
      }
      if (xfer_cand && src.candidate_mask && dst.candidate_mask && !h_cand_xfer_.empty()) {
        if (!check_ce(cudaMemcpyAsync(dst.candidate_mask, h_cand_xfer_.data(), h_cand_xfer_.size(),
                                      cudaMemcpyHostToDevice, dst.stream),
                      "handoff H2D candidate_mask")) {
          return false;
        }
      }
    }
    return true;
  };

  std::string layer_err;

  // 3. Pre-stages: PIX P2P TP+EP-2 OR serial pre-stages
  if (pre_tpep_enabled_) {
    if (image_mask) {
      for (int r = 0; r < 2; ++r) {
        auto& st = *pre_tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D img_mask (TP2)") ||
            !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D eng_mask (TP2)")) {
          return false;
        }
      }
    }
    const int n_pre_layers = static_cast<int>(pre_tpep_stages_[0]->layers.size());
    for (int li = 0; li < n_pre_layers; ++li) {
      const int l = pre_tpep_stages_[0]->layers[static_cast<size_t>(li)].layer_id;
      if (ced.active && l == Config::kCandidateSourceLayer) {
        if (!run_l20_kv_only_tpep<2>(pre_tpep_stages_, pre_tpep_pool_.get(), li, cur_len, cur_start, &layer_err)) {
          return fail_step(layer_err.empty() ? "forward_single_node: run_l20_kv_only_tpep<2> failed" : layer_err);
        }
        active_kv_slot = Config::kv_source_slot(l);
        active_comp_len = chunk_end;
        ced.full_comp_len = chunk_end;
        ced.skip_kv_source = true;
      }
      if (ced.active && l >= Config::kCandidateSourceLayer) {
        const int k_dec = l - Config::kCandidateSourceLayer;
        const int need_begin = std::max(cur_start, ced.prompt_end_pos - Config::kSlidingWindow * (20 - k_dec));
        if (need_begin >= chunk_end) {
          kv_ced_pruned_ = true;
          kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
          ced_skipped_tail = true;
          break;
        }
        if (need_begin > cur_start) {
          kv_ced_pruned_ = true;
          kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
          const int drop = need_begin - cur_start;
          const int new_len = chunk_end - need_begin;
          for (int r = 0; r < 2; ++r) {
            if (!shift_stage_rows(*pre_tpep_stages_[static_cast<size_t>(r)], drop, new_len)) return false;
          }
          cur_start = need_begin;
          cur_len = new_len;
          if (l > Config::kCandidateSourceLayer) ced.cand_row_offset += drop;
          if (!Config::is_index_source(l)) ced.topk_row_offset += drop;
        }
        if (l == Config::kCandidateSourceLayer) ced.cand_row_offset = 0;
        if (Config::is_index_source(l)) ced.topk_row_offset = 0;
      }
      if (!run_layer_tpep<2>(pre_tpep_stages_, pre_tpep_pool_.get(), pre_ar_attn_in_flight_, pre_ar_ffn_in_flight_,
                             li, cur_len, cur_start, image_mask,
                             has_engram_ ? h_engram_hashes_.data() : nullptr,
                             &active_kv_slot, &active_comp_len, &active_topk_k, is_tree ? in_tree : nullptr, &ced,
                             &layer_err, is_prefill)) {
        return fail_step(layer_err.empty() ? "forward_single_node: run_layer_tpep<2> failed" : layer_err);
      }
      if (l == Config::kCandidateSourceLayer) ced.skip_kv_source = false;
    }
    if (tpep_enabled_) {
      for (int p = 0; p < 2; ++p) {
        auto& src = *pre_tpep_stages_[static_cast<size_t>(p)];
        cudaSetDevice(src.dev);
        if (!check_ce(cudaEventRecord(src.stage_done_ev, src.stream), "pre_tpep stage_done_ev record")) return false;
      }
      if (ced_skipped_tail) {
        for (int r = 0; r < 4; ++r) {
          if (!handoff_kv_only(*pre_tpep_stages_[static_cast<size_t>(r >> 1)], *tpep_stages_[static_cast<size_t>(r)])) {
            return false;
          }
        }
      } else {
        for (int r = 0; r < 4; ++r) {
          if (!handoff_stage_to_dst(*pre_tpep_stages_[static_cast<size_t>(r >> 1)], *tpep_stages_[static_cast<size_t>(r)], true)) {
            return false;
          }
        }
        ced.cand_row_offset = 0;
        ced.topk_row_offset = 0;
      }
    }
  } else {
    for (size_t si = 0; si < stages_.size(); ++si) {
      auto& st = *stages_[si];
      cudaSetDevice(st.dev);
      if (image_mask) {
        if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D img_mask") ||
            !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D eng_mask")) {
          return false;
        }
      }
      if (!ced_skipped_tail) {
        for (auto& ly : st.layers) {
          const int l = ly.layer_id;
          if (ced.active && l == Config::kCandidateSourceLayer) {
            if (!check_ce(run_l20_kv_only_on_stage(st, ly, cur_len, cur_start), "L20 KV precompute (stage)")) {
              return false;
            }
            active_kv_slot = Config::kv_source_slot(l);
            active_comp_len = chunk_end;
            ced.full_comp_len = chunk_end;
            ced.skip_kv_source = true;
          }
          if (ced.active && l >= Config::kCandidateSourceLayer) {
            const int k_dec = l - Config::kCandidateSourceLayer;
            const int need_begin = std::max(cur_start, ced.prompt_end_pos - Config::kSlidingWindow * (20 - k_dec));
            if (need_begin >= chunk_end) {
              kv_ced_pruned_ = true;
              kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
              ced_skipped_tail = true;
              break;
            }
            if (need_begin > cur_start) {
              kv_ced_pruned_ = true;
              kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
              const int drop = need_begin - cur_start;
              const int new_len = chunk_end - need_begin;
              if (!shift_stage_rows(st, drop, new_len)) return false;
              cur_start = need_begin;
              cur_len = new_len;
              if (l > Config::kCandidateSourceLayer) ced.cand_row_offset += drop;
              if (!Config::is_index_source(l)) ced.topk_row_offset += drop;
            }
            if (l == Config::kCandidateSourceLayer) ced.cand_row_offset = 0;
            if (Config::is_index_source(l)) ced.topk_row_offset = 0;
          }
          if (!run_layer_on_stage(st, ly, cur_len, cur_start, image_mask,
                                  has_engram_ ? h_engram_hashes_.data() : nullptr,
                                  &active_kv_slot, &active_comp_len, &active_topk_k, is_tree ? in_tree : nullptr, &ced,
                                  &layer_err)) {
            return fail_step(layer_err.empty() ? "forward_single_node: run_layer_on_stage failed" : layer_err);
          }
          if (l == Config::kCandidateSourceLayer) ced.skip_kv_source = false;
        }
      }
      const bool has_next_serial = (si + 1 < stages_.size());
      const bool handoff_to_tpep = (!has_next_serial && tpep_enabled_);
      if (has_next_serial || handoff_to_tpep) {
        cudaSetDevice(st.dev);
        if (!check_ce(cudaEventRecord(st.stage_done_ev, st.stream), "stage_done_ev record")) return false;
        if (ced_skipped_tail) {
          if (has_next_serial) {
            if (!handoff_kv_only(st, *stages_[si + 1])) return false;
          } else {
            for (int r = 0; r < 4; ++r) {
              if (!handoff_kv_only(st, *tpep_stages_[static_cast<size_t>(r)])) return false;
            }
          }
        } else {
          if (has_next_serial) {
            if (!handoff_stage_to_dst(st, *stages_[si + 1], true)) return false;
          } else {
            for (int r = 0; r < 4; ++r) {
              if (!handoff_stage_to_dst(st, *tpep_stages_[static_cast<size_t>(r)], true)) return false;
            }
          }
          ced.cand_row_offset = 0;
          ced.topk_row_offset = 0;
        }
      }
    }
  }
  auto t_pre_done = std::chrono::steady_clock::now();
  if (step_prof && out_prof) {
    if (pre_tpep_enabled_) {
      cudaSetDevice(pre_tpep_stages_[0]->dev);
      if (!check_ce(cudaStreamSynchronize(pre_tpep_stages_[0]->stream), "step_prof pre_tpep sync")) return false;
      t_pre_done = std::chrono::steady_clock::now();
    } else if (!stages_.empty()) {
      cudaSetDevice(stages_.back()->dev);
      if (!check_ce(cudaStreamSynchronize(stages_.back()->stream), "step_prof pre_stage sync")) return false;
      t_pre_done = std::chrono::steady_clock::now();
    }
  }

  // 4. Middle NVLink 2.0 4-GPU TP+EP-4 group
  if (tpep_enabled_) {
    if (image_mask) {
      for (int r = 0; r < 4; ++r) {
        auto& st = *tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D img_mask (TP4)") ||
            !check_ce(cudaMemcpyAsync(st.d_eng_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                      cudaMemcpyHostToDevice, st.stream),
                      "H2D eng_mask (TP4)")) {
          return false;
        }
      }
    }
    if (!ced_skipped_tail) {
      const int n_tp_layers = static_cast<int>(tpep_stages_[0]->layers.size());
      for (int li = 0; li < n_tp_layers; ++li) {
        const int l = tpep_stages_[0]->layers[static_cast<size_t>(li)].layer_id;
        if (ced.active && l == Config::kCandidateSourceLayer) {
          if (!run_l20_kv_only_tpep<4>(tpep_stages_, tpep_pool_.get(), li, cur_len, cur_start, &layer_err)) {
            return fail_step(layer_err.empty() ? "forward_single_node: run_l20_kv_only_tpep<4> failed" : layer_err);
          }
          active_kv_slot = Config::kv_source_slot(l);
          active_comp_len = chunk_end;
          ced.full_comp_len = chunk_end;
          ced.skip_kv_source = true;
        }
        if (ced.active && l >= Config::kCandidateSourceLayer) {
          const int k_dec = l - Config::kCandidateSourceLayer;
          const int need_begin = std::max(cur_start, ced.prompt_end_pos - Config::kSlidingWindow * (20 - k_dec));
          if (need_begin >= chunk_end) {
            kv_ced_pruned_ = true;
            kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
            ced_skipped_tail = true;
            break;
          }
          if (need_begin > cur_start) {
            kv_ced_pruned_ = true;
            kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
            const int drop = need_begin - cur_start;
            const int new_len = chunk_end - need_begin;
            for (int r = 0; r < 4; ++r) {
              if (!shift_stage_rows(*tpep_stages_[static_cast<size_t>(r)], drop, new_len)) return false;
            }
            cur_start = need_begin;
            cur_len = new_len;
            if (l > Config::kCandidateSourceLayer) ced.cand_row_offset += drop;
            if (!Config::is_index_source(l)) ced.topk_row_offset += drop;
          }
          if (l == Config::kCandidateSourceLayer) ced.cand_row_offset = 0;
          if (Config::is_index_source(l)) ced.topk_row_offset = 0;
        }
        if (!run_layer_tpep4(li, cur_len, cur_start, image_mask,
                             has_engram_ ? h_engram_hashes_.data() : nullptr,
                             &active_kv_slot, &active_comp_len, &active_topk_k, is_tree ? in_tree : nullptr, &ced,
                             &layer_err, is_prefill)) {
          return fail_step(layer_err.empty() ? "forward_single_node: run_layer_tpep4 failed" : layer_err);
        }
        if (l == Config::kCandidateSourceLayer) ced.skip_kv_source = false;
      }
    }
    if (!post_stages_.empty()) {
      auto& src = *tpep_stages_[0];
      cudaSetDevice(src.dev);
      if (!check_ce(cudaEventRecord(src.stage_done_ev, src.stream), "tpep stage_done_ev record")) return false;
      if (ced_skipped_tail) {
        if (!handoff_kv_only(src, *post_stages_[0])) return false;
      } else {
        if (!handoff_stage_to_dst(src, *post_stages_[0], true)) return false;
        ced.cand_row_offset = 0;
        ced.topk_row_offset = 0;
      }
    }
  }
  auto t_tpep_done = std::chrono::steady_clock::now();
  if (step_prof && out_prof && tpep_enabled_) {
    cudaSetDevice(tpep_stages_[0]->dev);
    if (!check_ce(cudaStreamSynchronize(tpep_stages_[0]->stream), "step_prof tpep sync")) return false;
    t_tpep_done = std::chrono::steady_clock::now();
  }

  // 5. Post-stages (if not terminal TP+EP-4)
  for (size_t pi = 0; pi < post_stages_.size(); ++pi) {
    auto& st = *post_stages_[pi];
    cudaSetDevice(st.dev);
    if (image_mask) {
      if (!check_ce(cudaMemcpyAsync(st.d_img_mask, image_mask, static_cast<size_t>(seqlen),
                                    cudaMemcpyHostToDevice, st.stream),
                    "H2D img_mask (post)")) {
        return false;
      }
    }
    if (!ced_skipped_tail) {
      for (auto& ly : st.layers) {
        const int l = ly.layer_id;
        if (ced.active && l == Config::kCandidateSourceLayer) {
          if (!check_ce(run_l20_kv_only_on_stage(st, ly, cur_len, cur_start), "L20 KV precompute (post)")) {
            return false;
          }
          active_kv_slot = Config::kv_source_slot(l);
          active_comp_len = chunk_end;
          ced.full_comp_len = chunk_end;
          ced.skip_kv_source = true;
        }
        if (ced.active && l >= Config::kCandidateSourceLayer) {
          const int k_dec = l - Config::kCandidateSourceLayer;
          const int need_begin = std::max(cur_start, ced.prompt_end_pos - Config::kSlidingWindow * (20 - k_dec));
          if (need_begin >= chunk_end) {
            kv_ced_pruned_ = true;
            kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
            ced_skipped_tail = true;
            break;
          }
          if (need_begin > cur_start) {
            kv_ced_pruned_ = true;
            kv_ced_target_end_pos_ = std::max(kv_ced_target_end_pos_, ced.prompt_end_pos);
            const int drop = need_begin - cur_start;
            const int new_len = chunk_end - need_begin;
            if (!shift_stage_rows(st, drop, new_len)) return false;
            cur_start = need_begin;
            cur_len = new_len;
            if (l > Config::kCandidateSourceLayer) ced.cand_row_offset += drop;
            if (!Config::is_index_source(l)) ced.topk_row_offset += drop;
          }
          if (l == Config::kCandidateSourceLayer) ced.cand_row_offset = 0;
          if (Config::is_index_source(l)) ced.topk_row_offset = 0;
        }
        if (!run_layer_on_stage(st, ly, cur_len, cur_start, image_mask, nullptr,
                                &active_kv_slot, &active_comp_len, &active_topk_k, is_tree ? in_tree : nullptr, &ced,
                                &layer_err)) {
          return fail_step(layer_err.empty() ? "forward_single_node: post run_layer_on_stage failed" : layer_err);
        }
        if (l == Config::kCandidateSourceLayer) ced.skip_kv_source = false;
      }
    }
    if (pi + 1 < post_stages_.size()) {
      cudaSetDevice(st.dev);
      if (!check_ce(cudaEventRecord(st.stage_done_ev, st.stream), "post stage_done_ev record")) return false;
      if (ced_skipped_tail) {
        if (!handoff_kv_only(st, *post_stages_[pi + 1])) return false;
      } else {
        if (!handoff_stage_to_dst(st, *post_stages_[pi + 1], true)) return false;
        ced.cand_row_offset = 0;
        ced.topk_row_offset = 0;
      }
    }
  }

  // Non-terminal prefill chunk skipped cleanly under exact CED-min (all encoder KV & L20 global KV committed)
  if (ced_skipped_tail) {
    if (engram_prefetched_ && engram_pool_) {
      engram_pool_->wait_layer(1);
      engram_prefetched_ = false;
    }
    auto check_stage_err = [&](const std::vector<std::unique_ptr<StageGpu>>& group) -> bool {
      for (const auto& s : group) {
        cudaSetDevice(s->dev);
        if (!check_ce(cudaGetLastError(), "CED skipped-tail CUDA error check")) return false;
      }
      return true;
    };
    if (!check_stage_err(stages_) || !check_stage_err(pre_tpep_stages_) ||
        !check_stage_err(tpep_stages_) || !check_stage_err(post_stages_)) {
      return false;
    }
    *out_n_accepted = 1;
    out_accepted[0] = 0;
    return true;
  }

  auto t_post_done = std::chrono::steady_clock::now();
  const int n_eval = is_prefill ? 1 : std::min(seqlen, Config::kMaxSpecWindow);
  int32_t target_toks[Config::kMaxSpecWindow] = {};
  const bool need_host_eval_logits = (host_verify_cb != nullptr) || (samp.temperature > 0.0f);
  const bool try_gpu_verify_cb = (gpu_verify_cb != nullptr) && !is_prefill && (out_last_logits == nullptr);
  bool gpu_verified_by_cb = false;
  int gpu_cb_n_acc = 0;
  int8_t gpu_cb_acc_nodes[Config::kMaxSpecWindow] = {};
  float* h_eval_logits_ptr = nullptr;
  std::vector<float> h_eval_logits_fb;
  auto alloc_eval_logits_buf = [&](StageGpu& pin_owner) -> float* {
    if (n_eval <= Config::kMaxSpecWindow) {
      if (pin_owner.h_eval_logits_pin == nullptr) {
        cudaSetDevice(pin_owner.dev);
        const size_t pin_bytes = static_cast<size_t>(Config::kMaxSpecWindow) * Config::kVocabSize * sizeof(float);
        if (cudaMallocHost(&pin_owner.h_eval_logits_pin, pin_bytes) != cudaSuccess) {
          cudaGetLastError();
          pin_owner.h_eval_logits_pin = nullptr;
        }
      }
      if (pin_owner.h_eval_logits_pin != nullptr) return pin_owner.h_eval_logits_pin;
    }
    h_eval_logits_fb.resize(static_cast<size_t>(n_eval) * Config::kVocabSize);
    return h_eval_logits_fb.data();
  };

  if (term_is_tpep4_) {
    auto run_tp4 = [&](auto&& fn) {
      if (tpep_pool_) tpep_pool_->run_parallel(fn);
      else for (int r = 0; r < 4; ++r) { cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev); fn(r); }
    };
    constexpr int V_LOC = Config::kVocabSize / 4;  // 32320
    cudaError_t lm_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
    bool lm_allow_cb = true;
    bool lm_cb_fail[4] = {false, false, false, false};
    auto run_tp4_lm = [&](bool first_pass) {
      for (int r = 0; r < 4; ++r) {
        lm_ce[r] = cudaSuccess;
        lm_cb_fail[r] = false;
      }
      run_tp4([&](int r) {
        auto& st = *tpep_stages_[static_cast<size_t>(r)];
        cudaStream_t sm = st.stream;
        if (first_pass) {
          kern::launch_mhc_pre_rmsnorm_f16(st.d_h4, st.d_pre_mix, st.d_final_norm, st.d_x,
                                           cur_len, Config::kDim, Config::kRmsNormEps, sm);
        }
        const __half* eval_x = is_prefill ? (st.d_x + static_cast<size_t>(cur_len - 1) * Config::kDim) : st.d_x;
        if (first_pass && r == 0 && capture_final_hidden_) {
          last_final_hidden_f16_.resize(Config::kDim);
          const __half* hid_src = st.d_x + static_cast<size_t>(cur_len - 1) * Config::kDim;
          const cudaError_t hce = cudaMemcpyAsync(last_final_hidden_f16_.data(), hid_src,
                                                  Config::kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost, sm);
          if (hce != cudaSuccess) lm_ce[r] = hce;
        }
        if (st.d_lm_head_fp8_w != nullptr) {
          kern::launch_linear_fp8_to_f32_sm70(eval_x, st.d_lm_head_fp8_w, st.d_lm_head_fp8_s, st.d_logits,
                                              n_eval, V_LOC, Config::kDim, sm, lm_allow_cb,
                                              lm_allow_cb ? &lm_cb_fail[r] : nullptr);
        } else {
          kern::launch_linear_f16_to_f32_sm70(eval_x, st.d_lm_head, st.d_logits, n_eval, V_LOC, Config::kDim, sm);
        }
        const cudaError_t ece = cudaEventRecord(st.lm_head_ready_ev, sm);
        if (lm_ce[r] == cudaSuccess && ece != cudaSuccess) lm_ce[r] = ece;
        const cudaError_t lce = cudaGetLastError();
        if (lm_ce[r] == cudaSuccess && lce != cudaSuccess) lm_ce[r] = lce;
      });
    };
    run_tp4_lm(true);
    for (int r = 0; r < 4; ++r) {
      if (!check_ce(lm_ce[r], "TP4 lm_head launch")) return false;
    }
    {
      const Ds41CublasRuntimeAction lm_act =
          ds41_resolve_tp4_cublas_runtime_failure(lm_cb_fail, 4, cfg_.strict_lossless);
      if (lm_act == Ds41CublasRuntimeAction::FailStrict) {
        if (err) *err = "CUDA TP4 strict_lossless lm_head cuBLAS runtime failure";
        return false;
      }
      if (lm_act == Ds41CublasRuntimeAction::RetryAllNative) {
        for (int r = 0; r < 4; ++r) {
          cudaError_t sce = cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
          if (sce == cudaSuccess && tpep_stages_[static_cast<size_t>(r)]->stream) {
            sce = cudaStreamSynchronize(tpep_stages_[static_cast<size_t>(r)]->stream);
          }
          const cudaError_t lce = cudaGetLastError();
          if (sce == cudaSuccess) sce = lce;
          if (!check_ce(sce, "TP4 lm_head native retry sync")) return false;
        }
        lm_allow_cb = false;
        run_tp4_lm(false);
        for (int r = 0; r < 4; ++r) {
          if (!check_ce(lm_ce[r], "TP4 lm_head native retry launch")) return false;
        }
      }
    }

    if (try_gpu_verify_cb) {
      const int devs4[4] = {tpep_stages_[0]->dev, tpep_stages_[1]->dev,
                            tpep_stages_[2]->dev, tpep_stages_[3]->dev};
      const cudaStream_t streams4[4] = {tpep_stages_[0]->stream, tpep_stages_[1]->stream,
                                        tpep_stages_[2]->stream, tpep_stages_[3]->stream};
      const float* const d_lg4[4] = {tpep_stages_[0]->d_logits, tpep_stages_[1]->d_logits,
                                     tpep_stages_[2]->d_logits, tpep_stages_[3]->d_logits};
      bool need_host_fallback = false;
      gpu_cb_n_acc = (*gpu_verify_cb)(
          true, devs4, streams4, d_lg4, V_LOC, n_eval,
          is_tree ? in_tree : nullptr, ids,
          out_accepted, gpu_cb_acc_nodes, &need_host_fallback);
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(devs4[r]);
        if (!check_ce(cudaGetLastError(), "TP4 gpu_verify_cb CUDA check")) return false;
      }
      if (!need_host_fallback && gpu_cb_n_acc > 0) {
        gpu_verified_by_cb = true;
      }
    }

    if (!gpu_verified_by_cb) {
      if (!need_host_eval_logits) {
        kern::TreeChildrenMeta chm {};
        float eff_relax = 0.0f;
        if (is_tree) {
          for (int u = 0; u < n_eval; ++u) chm.n_child[u] = 0;
          for (int u = 1; u < n_eval; ++u) {
            const int p = static_cast<int>(in_tree->parent[u]);
            if (p >= 0 && p < n_eval && chm.n_child[p] < Config::kMaxSpecWindow) {
              chm.child[p][chm.n_child[p]++] = in_tree->tok[u];
            }
          }
          eff_relax = samp.relax_r;
        } else if (!is_prefill && n_eval > 1 && samp.relax_r > 0.0f) {
          for (int i = 0; i < n_eval; ++i) {
            if (i + 1 < n_eval) {
              chm.n_child[i] = 1;
              chm.child[i][0] = ids[i + 1];
            } else {
              chm.n_child[i] = 0;
            }
          }
          eff_relax = samp.relax_r;
        }
        const float* lg0 = tpep_stages_[0]->d_logits;
        const float* lg1 = tpep_stages_[1]->d_logits;
        const float* lg2 = tpep_stages_[2]->d_logits;
        const float* lg3 = tpep_stages_[3]->d_logits;
        cudaError_t v_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
        run_tp4([&](int r) {
          auto& st = *tpep_stages_[static_cast<size_t>(r)];
          cudaStream_t sm = st.stream;
          if (eff_relax > 0.0f) {
            for (int k = 0; k < 4; ++k) {
              if (k != r && v_ce[r] == cudaSuccess) {
                const cudaError_t wce = cudaStreamWaitEvent(sm, tpep_stages_[static_cast<size_t>(k)]->lm_head_ready_ev, 0);
                if (wce != cudaSuccess) v_ce[r] = wce;
              }
            }
          }
          if (v_ce[r] == cudaSuccess) {
            if (!kern::launch_verify_tree_relaxed_shard_sm70(lg0, lg1, lg2, lg3, r, V_LOC, Config::kVocabSize,
                                                             chm, st.d_verify_part, n_eval, eff_relax,
                                                             Config::kPadTokenId, 128000, sm)) {
              const cudaError_t lce = cudaGetLastError();
              v_ce[r] = (lce != cudaSuccess) ? lce : cudaErrorMemoryAllocation;
            } else if (r != 0) {
              const cudaError_t ece = cudaEventRecord(st.verify_part_ready_ev, sm);
              if (ece != cudaSuccess) v_ce[r] = ece;
            }
          }
          const cudaError_t kce = cudaGetLastError();
          if (kce != cudaSuccess && v_ce[r] == cudaSuccess) v_ce[r] = kce;
        });
        for (int r = 0; r < 4; ++r) {
          if (!check_ce(v_ce[r], "TP4 verify shard")) return false;
        }
        auto& st0 = *tpep_stages_[0];
        cudaSetDevice(st0.dev);
        for (int k = 1; k < 4; ++k) {
          if (!check_ce(cudaStreamWaitEvent(st0.stream, tpep_stages_[static_cast<size_t>(k)]->verify_part_ready_ev, 0),
                        "TP4 wait verify_part_ready_ev")) {
            return false;
          }
        }
        int32_t* d_am = st0.d_router_idx;
        kern::launch_verify_tree_relaxed_p2p4_merge_sm70(
            tpep_stages_[0]->d_verify_part, tpep_stages_[1]->d_verify_part,
            tpep_stages_[2]->d_verify_part, tpep_stages_[3]->d_verify_part,
            chm, d_am, n_eval, Config::kVocabSize, eff_relax, Config::kPadTokenId, 128000, st0.stream);
        int32_t* h_tt = st0.h_target_toks_pin ? st0.h_target_toks_pin : target_toks;
        if (!check_ce(cudaMemcpyAsync(h_tt, d_am, static_cast<size_t>(n_eval) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, st0.stream),
                      "TP4 D2H target_toks") ||
            !check_ce(cudaStreamSynchronize(st0.stream), "TP4 target_toks sync")) {
          return false;
        }
        for (int r = 0; r < 4; ++r) {
          cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
          if (!check_ce(cudaGetLastError(), "TP4 target_toks CUDA check")) return false;
        }
        if (h_tt != target_toks) std::memcpy(target_toks, h_tt, static_cast<size_t>(n_eval) * sizeof(int32_t));
      } else {
        // Extreme Squeeze Pillar 3: Direct-CLI / vx-bench / prefill-final T > 0 GPU sampler (eliminates 8.27 MB D2H
        // + 129K CPU std::sort; falls back ONLY per-row 517 KB for rows marked in `row_fb_mask`!).
        bool sampled_on_gpu = false;
        if (host_verify_cb == nullptr && out_last_logits == nullptr && samp.temperature > 0.0f &&
            n_eval <= Config::kMaxSpecWindow) {
          if (!gpu_sampler_) gpu_sampler_ = std::make_unique<kern::GpuSamplerWorkspace>();
          kern::GpuSampleParams gp{};
          gp.temperature = samp.temperature;
          gp.top_p = (samp.top_p > 0.0f && samp.top_p <= 1.0f) ? samp.top_p : 1.0f;
          gp.base_seed = samp.seed;
          gp.start_pos = is_prefill ? (start_pos + seqlen - 1) : start_pos;
          gp.is_tree = (!is_prefill) && is_tree;
          if (gp.is_tree && in_tree != nullptr) {
            for (int i = 0; i < n_eval; ++i) gp.tree_depth[i] = in_tree->depth[i];
          }
          const int devs4[4] = {tpep_stages_[0]->dev, tpep_stages_[1]->dev,
                                tpep_stages_[2]->dev, tpep_stages_[3]->dev};
          const cudaStream_t streams4[4] = {tpep_stages_[0]->stream, tpep_stages_[1]->stream,
                                            tpep_stages_[2]->stream, tpep_stages_[3]->stream};
          const float* const d_lg4[4] = {tpep_stages_[0]->d_logits, tpep_stages_[1]->d_logits,
                                         tpep_stages_[2]->d_logits, tpep_stages_[3]->d_logits};
          bool any_fb = true;
          uint32_t row_fb_mask = 0u;
          const bool ok = gpu_sampler_->sample_tp4(devs4, streams4, d_lg4, n_eval, V_LOC, Config::kVocabSize,
                                                   gp, target_toks, &any_fb, &row_fb_mask);
          for (int r = 0; r < 4; ++r) {
            cudaSetDevice(devs4[r]);
            if (!check_ce(cudaGetLastError(), "TP4 CLI gpu_sampler CUDA check")) return false;
          }
          if (ok) {
            if (any_fb && row_fb_mask != 0u) {
              h_eval_logits_ptr = alloc_eval_logits_buf(*tpep_stages_[0]);
              for (int i = 0; i < n_eval; ++i) {
                if (((row_fb_mask >> i) & 1u) == 0u) continue;
                cudaError_t row_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
                run_tp4([&](int r) {
                  auto& st = *tpep_stages_[static_cast<size_t>(r)];
                  row_ce[r] = cudaMemcpyAsync(h_eval_logits_ptr + static_cast<size_t>(r) * V_LOC,
                                              st.d_logits + static_cast<size_t>(i) * V_LOC,
                                              static_cast<size_t>(V_LOC) * sizeof(float),
                                              cudaMemcpyDeviceToHost, st.stream);
                  const cudaError_t lce = cudaGetLastError();
                  if (row_ce[r] == cudaSuccess && lce != cudaSuccess) row_ce[r] = lce;
                });
                for (int r = 0; r < 4; ++r) {
                  if (!check_ce(row_ce[r], "TP4 per-row fallback D2H")) return false;
                }
                for (int r = 0; r < 4; ++r) {
                  cudaSetDevice(devs4[r]);
                  if (!check_ce(cudaStreamSynchronize(streams4[r]), "TP4 per-row fallback sync") ||
                      !check_ce(cudaGetLastError(), "TP4 per-row fallback CUDA check")) {
                    return false;
                  }
                }
                const int pos_i = is_prefill ? (start_pos + seqlen - 1)
                                             : (start_pos + (is_tree ? static_cast<int>(in_tree->depth[i]) : i));
                target_toks[i] = sample_row_spec_exact_f32(h_eval_logits_ptr, Config::kVocabSize,
                                                           samp.temperature, samp.top_p, samp.seed, pos_i, i);
              }
            }
            sampled_on_gpu = true;
          }
        }
        if (!sampled_on_gpu) {
          h_eval_logits_ptr = alloc_eval_logits_buf(*tpep_stages_[0]);
          cudaError_t d2h_ce[4] = {cudaSuccess, cudaSuccess, cudaSuccess, cudaSuccess};
          run_tp4([&](int r) {
            auto& st = *tpep_stages_[static_cast<size_t>(r)];
            d2h_ce[r] = cudaMemcpy2DAsync(h_eval_logits_ptr + static_cast<size_t>(r) * V_LOC,
                                          static_cast<size_t>(Config::kVocabSize) * sizeof(float),
                                          st.d_logits, static_cast<size_t>(V_LOC) * sizeof(float),
                                          static_cast<size_t>(V_LOC) * sizeof(float), n_eval, cudaMemcpyDeviceToHost, st.stream);
            const cudaError_t lce = cudaGetLastError();
            if (d2h_ce[r] == cudaSuccess && lce != cudaSuccess) d2h_ce[r] = lce;
          });
          for (int r = 0; r < 4; ++r) {
            if (!check_ce(d2h_ce[r], "TP4 D2H eval logits")) return false;
          }
          for (int r = 0; r < 4; ++r) {
            cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
            if (!check_ce(cudaStreamSynchronize(tpep_stages_[static_cast<size_t>(r)]->stream), "TP4 eval logits sync") ||
                !check_ce(cudaGetLastError(), "TP4 eval logits CUDA check")) {
              return false;
            }
          }
          if (host_verify_cb == nullptr) {
            for (int i = 0; i < n_eval; ++i) {
              const int pos_i = is_prefill ? (start_pos + seqlen - 1)
                                           : (start_pos + (is_tree ? static_cast<int>(in_tree->depth[i]) : i));
              target_toks[i] = sample_row_spec_exact_f32(h_eval_logits_ptr + static_cast<size_t>(i) * Config::kVocabSize,
                                                         Config::kVocabSize, samp.temperature, samp.top_p,
                                                         samp.seed, pos_i, i);
            }
          }
        }
      }
    }
  } else {
    StageGpu& term = !post_stages_.empty() ? *post_stages_.back() : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
    cudaSetDevice(term.dev);
    if ((step_prof && out_prof) || dec_prof_active_step_) {
      if (!check_ce(cudaStreamSynchronize(term.stream), "step_prof term sync")) return false;
    }
    t_post_done = std::chrono::steady_clock::now();

    kern::launch_mhc_pre_rmsnorm_f16(term.d_h4, term.d_pre_mix, term.d_final_norm, term.d_x,
                                     cur_len, Config::kDim, Config::kRmsNormEps, term.stream);
    const __half* eval_x = is_prefill ? (term.d_x + static_cast<size_t>(cur_len - 1) * Config::kDim) : term.d_x;
    if (capture_final_hidden_) {
      last_final_hidden_f16_.resize(Config::kDim);
      const __half* hid_src = term.d_x + static_cast<size_t>(cur_len - 1) * Config::kDim;
      if (!check_ce(cudaMemcpyAsync(last_final_hidden_f16_.data(), hid_src,
                                    Config::kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost, term.stream),
                    "final hidden D2H")) {
        return false;
      }
    }
    if (term.d_lm_head_fp8_w != nullptr) {
      kern::launch_linear_fp8_to_f32_sm70(eval_x, term.d_lm_head_fp8_w, term.d_lm_head_fp8_s, term.d_logits,
                                          n_eval, Config::kVocabSize, Config::kDim, term.stream);
    } else {
      kern::launch_linear_f16_to_f32_sm70(eval_x, term.d_lm_head, term.d_logits, n_eval, Config::kVocabSize, Config::kDim, term.stream);
    }
    if (!check_ce(cudaGetLastError(), "lm_head launch")) return false;

    if (try_gpu_verify_cb) {
      const int devs4[4] = {term.dev, term.dev, term.dev, term.dev};
      const cudaStream_t streams4[4] = {term.stream, term.stream, term.stream, term.stream};
      const float* const d_lg4[4] = {term.d_logits, nullptr, nullptr, nullptr};
      bool need_host_fallback = false;
      gpu_cb_n_acc = (*gpu_verify_cb)(
          false, devs4, streams4, d_lg4, Config::kVocabSize, n_eval,
          is_tree ? in_tree : nullptr, ids,
          out_accepted, gpu_cb_acc_nodes, &need_host_fallback);
      cudaSetDevice(term.dev);
      if (!check_ce(cudaGetLastError(), "gpu_verify_cb CUDA check")) return false;
      if (!need_host_fallback && gpu_cb_n_acc > 0) {
        gpu_verified_by_cb = true;
      }
    }

    if (!gpu_verified_by_cb) {
      if (!need_host_eval_logits) {
        int32_t* d_am = term.d_router_idx;
        if (is_tree) {
          kern::TreeChildrenMeta chm {};
          for (int u = 0; u < n_eval; ++u) chm.n_child[u] = 0;
          for (int u = 1; u < n_eval; ++u) {
            const int p = static_cast<int>(in_tree->parent[u]);
            if (p >= 0 && p < n_eval && chm.n_child[p] < Config::kMaxSpecWindow) {
              chm.child[p][chm.n_child[p]++] = in_tree->tok[u];
            }
          }
          if (!kern::launch_verify_tree_relaxed_sm70(term.d_logits, chm, d_am, n_eval, Config::kVocabSize,
                                                     samp.relax_r, Config::kPadTokenId, 128000, term.stream)) {
            const cudaError_t lce = cudaGetLastError();
            return check_ce(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation, "verify_tree_relaxed scratch alloc");
          }
        } else if (!is_prefill && n_eval > 1 && samp.relax_r > 0.0f) {
          int32_t* h_dn = term.h_draft_next_pin ? term.h_draft_next_pin : target_toks;
          for (int i = 0; i < n_eval; ++i) {
            h_dn[i] = (i + 1 < n_eval) ? ids[i + 1] : -1;
          }
          int32_t* d_draft_next = term.d_router_idx + Config::kMaxSpecWindow;
          if (!check_ce(cudaMemcpyAsync(d_draft_next, h_dn, static_cast<size_t>(n_eval) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, term.stream),
                        "H2D draft_next")) {
            return false;
          }
          if (!kern::launch_verify_relaxed_sm70(term.d_logits, d_draft_next, d_am, n_eval, Config::kVocabSize,
                                                samp.relax_r, Config::kPadTokenId, 128000, term.stream)) {
            const cudaError_t lce = cudaGetLastError();
            return check_ce(lce != cudaSuccess ? lce : cudaErrorMemoryAllocation, "verify_relaxed scratch alloc");
          }
        } else {
          for (int i = 0; i < n_eval; ++i) {
            kern::launch_argmax_f32(term.d_logits + static_cast<size_t>(i) * Config::kVocabSize, d_am + i,
                                    Config::kVocabSize, term.stream);
          }
        }
        int32_t* h_tt = term.h_target_toks_pin ? term.h_target_toks_pin : target_toks;
        if (!check_ce(cudaMemcpyAsync(h_tt, d_am, static_cast<size_t>(n_eval) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, term.stream),
                      "D2H target_toks") ||
            !check_ce(cudaStreamSynchronize(term.stream), "target_toks sync") ||
            !check_ce(cudaGetLastError(), "target_toks CUDA check")) {
          return false;
        }
        if (h_tt != target_toks) std::memcpy(target_toks, h_tt, static_cast<size_t>(n_eval) * sizeof(int32_t));
      } else {
        bool sampled_on_gpu = false;
        if (host_verify_cb == nullptr && out_last_logits == nullptr && samp.temperature > 0.0f &&
            n_eval <= Config::kMaxSpecWindow) {
          if (!gpu_sampler_) gpu_sampler_ = std::make_unique<kern::GpuSamplerWorkspace>();
          kern::GpuSampleParams gp{};
          gp.temperature = samp.temperature;
          gp.top_p = (samp.top_p > 0.0f && samp.top_p <= 1.0f) ? samp.top_p : 1.0f;
          gp.base_seed = samp.seed;
          gp.start_pos = is_prefill ? (start_pos + seqlen - 1) : start_pos;
          gp.is_tree = (!is_prefill) && is_tree;
          if (gp.is_tree && in_tree != nullptr) {
            for (int i = 0; i < n_eval; ++i) gp.tree_depth[i] = in_tree->depth[i];
          }
          bool any_fb = true;
          uint32_t row_fb_mask = 0u;
          const bool ok = gpu_sampler_->sample_single(term.dev, term.stream, term.d_logits, n_eval, Config::kVocabSize,
                                                      gp, target_toks, &any_fb, &row_fb_mask);
          cudaSetDevice(term.dev);
          if (!check_ce(cudaGetLastError(), "single CLI gpu_sampler CUDA check")) return false;
          if (ok) {
            if (any_fb && row_fb_mask != 0u) {
              h_eval_logits_ptr = alloc_eval_logits_buf(term);
              for (int i = 0; i < n_eval; ++i) {
                if (((row_fb_mask >> i) & 1u) == 0u) continue;
                if (!check_ce(cudaMemcpyAsync(h_eval_logits_ptr,
                                              term.d_logits + static_cast<size_t>(i) * Config::kVocabSize,
                                              static_cast<size_t>(Config::kVocabSize) * sizeof(float),
                                              cudaMemcpyDeviceToHost, term.stream),
                              "single per-row fallback D2H") ||
                    !check_ce(cudaStreamSynchronize(term.stream), "single per-row fallback sync") ||
                    !check_ce(cudaGetLastError(), "single per-row fallback CUDA check")) {
                  return false;
                }
                const int pos_i = is_prefill ? (start_pos + seqlen - 1)
                                             : (start_pos + (is_tree ? static_cast<int>(in_tree->depth[i]) : i));
                target_toks[i] = sample_row_spec_exact_f32(h_eval_logits_ptr, Config::kVocabSize,
                                                           samp.temperature, samp.top_p, samp.seed, pos_i, i);
              }
            }
            sampled_on_gpu = true;
          }
        }
        if (!sampled_on_gpu) {
          h_eval_logits_ptr = alloc_eval_logits_buf(term);
          if (!check_ce(cudaMemcpyAsync(h_eval_logits_ptr, term.d_logits,
                                        static_cast<size_t>(n_eval) * Config::kVocabSize * sizeof(float),
                                        cudaMemcpyDeviceToHost, term.stream),
                        "D2H eval logits") ||
              !check_ce(cudaStreamSynchronize(term.stream), "eval logits sync") ||
              !check_ce(cudaGetLastError(), "eval logits CUDA check")) {
            return false;
          }
          if (host_verify_cb == nullptr) {
            for (int i = 0; i < n_eval; ++i) {
              const int pos_i = is_prefill ? (start_pos + seqlen - 1)
                                           : (start_pos + (is_tree ? static_cast<int>(in_tree->depth[i]) : i));
              target_toks[i] = sample_row_spec_exact_f32(h_eval_logits_ptr + static_cast<size_t>(i) * Config::kVocabSize,
                                                         Config::kVocabSize, samp.temperature, samp.top_p,
                                                         samp.seed, pos_i, i);
            }
          }
        }
      }
    }
  }
  auto t_head_done = std::chrono::steady_clock::now();

  if (engram_prefetched_ && engram_pool_) {
    engram_pool_->wait_layer(1);
    engram_prefetched_ = false;
  }

  // 7. Extract accepted path & commit KV caches + compact d_main_hiddens for DSpark
  int n_acc = 0;
  int8_t acc_nodes[Config::kMaxSpecWindow] = {};
  if (gpu_verified_by_cb || host_verify_cb != nullptr) {
    if (gpu_verified_by_cb) {
      n_acc = std::clamp(gpu_cb_n_acc, 1, Config::kMaxSpecWindow);
      std::memcpy(acc_nodes, gpu_cb_acc_nodes, sizeof(acc_nodes));
    } else {
      n_acc = (*host_verify_cb)(h_eval_logits_ptr, n_eval, is_tree ? in_tree : nullptr, ids, out_accepted, acc_nodes);
      n_acc = std::clamp(n_acc, 1, Config::kMaxSpecWindow);
    }
    for (int i = 0; i < n_acc; ++i) {
      if (acc_nodes[i] < 0 || acc_nodes[i] >= n_eval) {
        return fail_step("forward_single_node: verify callback returned out-of-range node index");
      }
    }
    if (is_tree) {
      int32_t acc_input_ids[Config::kMaxSpecWindow] = {};
      for (int i = 0; i < n_acc; ++i) acc_input_ids[i] = in_tree->tok[acc_nodes[i]];
      commit_spec_tree(start_pos, *in_tree, acc_nodes, acc_input_ids, n_acc);
      bool need_compact = false;
      kern::TreeCommitMeta hm {};
      hm.count = n_acc;
      for (int i = 0; i < n_acc; ++i) {
        hm.src_idx[i] = acc_nodes[i];
        if (acc_nodes[i] != i) need_compact = true;
      }
      if (need_compact) {
        if (term_is_tpep4_) {
          for (int r = 0; r < 4; ++r) {
            auto& st = *tpep_stages_[static_cast<size_t>(r)];
            if (st.d_main_hiddens != nullptr) {
              cudaSetDevice(st.dev);
              kern::launch_compact_rows_f16(st.d_main_hiddens, hm, 3 * Config::kDim, st.stream);
            }
          }
        } else {
          StageGpu& term = !post_stages_.empty() ? *post_stages_.back()
                                                 : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
          if (term.d_main_hiddens != nullptr) {
            cudaSetDevice(term.dev);
            kern::launch_compact_rows_f16(term.d_main_hiddens, hm, 3 * Config::kDim, term.stream);
          }
        }
      }
    } else if (!is_prefill && n_acc < seqlen) {
      commit_spec_window(start_pos, seqlen, n_acc);
    }
  } else if (is_prefill || n_eval == 1) {
    acc_nodes[0] = 0;
    out_accepted[0] = target_toks[0];
    n_acc = 1;
  } else if (is_tree) {
    int cur = 0;
    while (cur >= 0 && cur < n_eval && n_acc < Config::kMaxSpecWindow) {
      const int32_t tgt = target_toks[cur];
      acc_nodes[n_acc] = static_cast<int8_t>(cur);
      out_accepted[n_acc] = tgt;
      ++n_acc;
      int next_child = -1;
      for (int j = cur + 1; j < n_eval; ++j) {
        if (in_tree->parent[j] == cur && in_tree->tok[j] == tgt) {
          next_child = j;
          break;
        }
      }
      cur = next_child;
    }
    static const bool ts_dbg_v = (std::getenv("VXDS_TREE_DEBUG") != nullptr && std::atoi(std::getenv("VXDS_TREE_DEBUG")) != 0);
    if (ts_dbg_v) {
      std::fprintf(stderr, "[ts-verify] pos=%d M=%d acc=%d:", start_pos, n_eval, n_acc);
      for (int i = 0; i < n_eval; ++i) {
        std::fprintf(stderr, " %d(p=%d,in=%d,tgt=%d)", i, static_cast<int>(in_tree->parent[i]), in_tree->tok[i], target_toks[i]);
      }
      std::fprintf(stderr, "\n");
    }
    int32_t acc_input_ids[Config::kMaxSpecWindow] = {};
    for (int i = 0; i < n_acc; ++i) acc_input_ids[i] = in_tree->tok[acc_nodes[i]];
    commit_spec_tree(start_pos, *in_tree, acc_nodes, acc_input_ids, n_acc);
    bool need_compact = false;
    kern::TreeCommitMeta hm {};
    hm.count = n_acc;
    for (int i = 0; i < n_acc; ++i) {
      hm.src_idx[i] = acc_nodes[i];
      if (acc_nodes[i] != i) need_compact = true;
    }
    if (need_compact) {
      if (term_is_tpep4_) {
        for (int r = 0; r < 4; ++r) {
          auto& st = *tpep_stages_[static_cast<size_t>(r)];
          if (st.d_main_hiddens != nullptr) {
            cudaSetDevice(st.dev);
            kern::launch_compact_rows_f16(st.d_main_hiddens, hm, 3 * Config::kDim, st.stream);
          }
        }
      } else {
        StageGpu& term = !post_stages_.empty() ? *post_stages_.back()
                                               : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
        if (term.d_main_hiddens != nullptr) {
          cudaSetDevice(term.dev);
          kern::launch_compact_rows_f16(term.d_main_hiddens, hm, 3 * Config::kDim, term.stream);
        }
      }
    }
  } else {
    for (int i = 0; i < n_eval; ++i) {
      acc_nodes[n_acc] = static_cast<int8_t>(i);
      out_accepted[n_acc++] = target_toks[i];
      if (i + 1 < n_eval && target_toks[i] != ids[i + 1]) break;
    }
    if (n_acc < seqlen) {
      commit_spec_window(start_pos, seqlen, n_acc);
    }
  }
  *out_n_accepted = n_acc;

  if (out_last_logits != nullptr) {
    out_last_logits->resize(Config::kVocabSize);
    const int last_row = is_prefill ? 0 : static_cast<int>(acc_nodes[n_acc - 1]);
    if (h_eval_logits_ptr != nullptr) {
      std::memcpy(out_last_logits->data(),
                  h_eval_logits_ptr + static_cast<size_t>(last_row) * Config::kVocabSize,
                  Config::kVocabSize * sizeof(float));
    } else if (term_is_tpep4_) {
      constexpr int V_LOC = Config::kVocabSize / 4;
      for (int r = 0; r < 4; ++r) {
        auto& st = *tpep_stages_[static_cast<size_t>(r)];
        cudaSetDevice(st.dev);
        if (!check_ce(cudaMemcpyAsync(out_last_logits->data() + static_cast<size_t>(r) * V_LOC,
                                      st.d_logits + static_cast<size_t>(last_row) * V_LOC,
                                      static_cast<size_t>(V_LOC) * sizeof(float), cudaMemcpyDeviceToHost, st.stream),
                      "TP4 D2H out_last_logits")) {
          return false;
        }
      }
      for (int r = 0; r < 4; ++r) {
        cudaSetDevice(tpep_stages_[static_cast<size_t>(r)]->dev);
        if (!check_ce(cudaStreamSynchronize(tpep_stages_[static_cast<size_t>(r)]->stream), "TP4 out_last_logits sync") ||
            !check_ce(cudaGetLastError(), "TP4 out_last_logits CUDA check")) {
          return false;
        }
      }
    } else {
      StageGpu& term = !post_stages_.empty() ? *post_stages_.back()
                                             : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
      cudaSetDevice(term.dev);
      if (!check_ce(cudaMemcpyAsync(out_last_logits->data(),
                                    term.d_logits + static_cast<size_t>(last_row) * Config::kVocabSize,
                                    Config::kVocabSize * sizeof(float), cudaMemcpyDeviceToHost, term.stream),
                    "D2H out_last_logits") ||
          !check_ce(cudaStreamSynchronize(term.stream), "out_last_logits sync") ||
          !check_ce(cudaGetLastError(), "out_last_logits CUDA check")) {
        return false;
      }
    }
  }

  // 8. DSpark 3L adaptive hybrid chain / Top-2 Tree draft (4-GPU NVLink TP+EP-4 OR 1-GPU)
  const int pf_seed_len = (ced.active && ced.clamp_dspark_tail && ced.dspark_seed_len > 0)
                              ? ced.dspark_seed_len
                              : cur_len;
  if (is_prefill) {
    last_prefill_dspark_rows_ = pf_seed_len;
  }
  if (out_next_tree) out_next_tree->init_linear(&out_accepted[n_acc - 1], 1);
  if (!is_prefill && dspark_ && dspark_->is_loaded() && run_dspark && out_next_tree != nullptr) {
    ++decode_acc_steps_;
    decode_acc_ema_ = (decode_acc_steps_ == 1ULL)
                          ? static_cast<double>(n_acc)
                          : (0.80 * decode_acc_ema_ + 0.20 * static_cast<double>(n_acc));
    static const bool explicit_tree_m = (std::getenv("VXDS_TREE_MAX_M") != nullptr &&
                                         *std::getenv("VXDS_TREE_MAX_M") != '\0');
    const int eff_m = ds41_adaptive_tree_max_m(base_tree_max_m_, decode_acc_ema_, decode_acc_steps_,
                                               adaptive_tree_enabled_, explicit_tree_m);
    dspark_->set_default_tree_max_m(eff_m);
  }
  auto t_ds0 = std::chrono::steady_clock::now();
  if (dspark_ && dspark_->is_loaded()) {
    const int dspark_b = std::clamp((samp.dspark_block > 0) ? samp.dspark_block : Config::kDsparkBlockSize,
                                    1, Config::kMaxDsparkBlock);
    if (dspark_->is_tpep4() && term_is_tpep4_) {
      const __half* mh4[4] = {tpep_stages_[0]->d_main_hiddens, tpep_stages_[1]->d_main_hiddens,
                              tpep_stages_[2]->d_main_hiddens, tpep_stages_[3]->d_main_hiddens};
      const int pf_seed_start = chunk_end - pf_seed_len;
      if (is_prefill) {
        std::string ps_err;
        if (!dspark_->prefill_seed_tpep4(mh4, pf_seed_len, pf_seed_start,
                                         /*sync_streams=*/!(run_dspark && out_next_tree != nullptr), &ps_err)) {
          return fail_step(ps_err.empty() ? "forward_single_node: DSpark prefill_seed_tpep4 failed" : ps_err);
        }
      }
      if (run_dspark && out_next_tree != nullptr) {
        uint2* const ds_ll8[4] = {tpep_stages_[0]->d_ll8_buf, tpep_stages_[1]->d_ll8_buf,
                                  tpep_stages_[2]->d_ll8_buf, tpep_stages_[3]->d_ll8_buf};
        uint2* const* ds_ll8_ptr = (ll8_enabled_ && ds_ll8[0] && ds_ll8[1] && ds_ll8[2] && ds_ll8[3]) ? ds_ll8 : nullptr;
        if (ds_ll8_ptr != nullptr) {
          const cudaError_t hce = ensure_ll8_headroom(2u * static_cast<uint32_t>(Config::kNumMtpLayers));
          if (hce != cudaSuccess) {
            return fail_step(std::string("forward_single_node: DSpark LL16/LL8 headroom wrap reset failed: ") + cudaGetErrorString(hce));
          }
        }
        uint32_t* ds_ll8_flag = ds_ll8_ptr ? &ll8_flag_ : nullptr;
        std::string ds_err;
        int nd = 0;
        if (is_prefill) {
          const size_t off = static_cast<size_t>(pf_seed_len - 1) * (3 * Config::kDim);
          const __half* last_mh4[4] = {mh4[0] + off, mh4[1] + off, mh4[2] + off, mh4[3] + off};
          nd = dspark_->draft_tree_tpep4(out_accepted[0], last_mh4, 1, chunk_end - 1, samp,
                                         dspark_b, out_next_tree, out_draft_conf,
                                         ds_ll8_ptr, ds_ll8_flag, kLl8Slots, &ds_err);
        } else {
          nd = dspark_->draft_tree_tpep4(out_accepted[n_acc - 1], mh4, n_acc, start_pos, samp,
                                         dspark_b, out_next_tree, out_draft_conf,
                                         ds_ll8_ptr, ds_ll8_flag, kLl8Slots, &ds_err);
        }
        if (nd < 0) {
          return fail_step(ds_err.empty() ? "forward_single_node: DSpark draft_tree_tpep4 failed" : ds_err);
        }
      }
    } else {
      StageGpu& term = !post_stages_.empty() ? *post_stages_.back()
                                             : (pre_tpep_enabled_ ? *pre_tpep_stages_[0] : *stages_.back());
      cudaSetDevice(term.dev);
      const int pf_seed_start = chunk_end - pf_seed_len;
      if (is_prefill) {
        std::string ps_err;
        if (!dspark_->prefill_seed(term.d_main_hiddens, pf_seed_len, pf_seed_start, term.stream,
                                   /*sync_stream=*/!(run_dspark && out_next_tree != nullptr), &ps_err)) {
          return fail_step(ps_err.empty() ? "forward_single_node: DSpark prefill_seed failed" : ps_err);
        }
      }
      if (run_dspark && out_next_tree != nullptr) {
        std::string ds_err;
        int nd = 0;
        if (is_prefill) {
          const __half* last_mh = term.d_main_hiddens + static_cast<size_t>(pf_seed_len - 1) * (3 * Config::kDim);
          nd = dspark_->draft_tree(out_accepted[0], last_mh, 1, chunk_end - 1, samp,
                                   dspark_b, out_next_tree, out_draft_conf, term.stream, &ds_err);
        } else {
          nd = dspark_->draft_tree(out_accepted[n_acc - 1], term.d_main_hiddens, n_acc, start_pos, samp,
                                   dspark_b, out_next_tree, out_draft_conf, term.stream, &ds_err);
        }
        if (nd < 0) {
          return fail_step(ds_err.empty() ? "forward_single_node: DSpark draft_tree failed" : ds_err);
        }
      }
    }
  }
  auto t_ds1 = std::chrono::steady_clock::now();

  if (dec_prof_active_step_) {
    dec_prof_.head_ms += std::chrono::duration<double, std::milli>(t_head_done - t_post_done).count();
    dec_prof_.dspark_ms += std::chrono::duration<double, std::milli>(t_ds1 - t_ds0).count();
    ++dec_prof_.steps;
    dec_prof_.total_tokens += static_cast<uint64_t>(seqlen);
    dec_prof_.accepted_tokens += static_cast<uint64_t>(n_acc);
  }
  if (micro_prof_enabled_) {
    auto& mc = is_prefill ? micro_prof_.prefill : micro_prof_.decode;
    ++mc.steps;
    mc.tokens += static_cast<uint64_t>(seqlen);
    mc.accepted_tokens += static_cast<uint64_t>(n_acc);
    mc.dspark_treespark_us += std::chrono::duration<double, std::micro>(t_ds1 - t_ds0).count();
    mc.dense_mhc_us += std::chrono::duration<double, std::micro>(t_head_done - t_post_done).count();
    mc.wall_us += std::chrono::duration<double, std::micro>(t_ds1 - t_start).count();
  }

  if (out_prof) {
    out_prof->pre_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_pre_done - t_start).count());
    out_prof->tpep_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_tpep_done - t_pre_done).count());
    out_prof->post_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_post_done - t_tpep_done).count());
    out_prof->head_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_head_done - t_post_done).count());
    out_prof->dspark_ms = static_cast<float>(std::chrono::duration<double, std::milli>(t_ds1 - t_ds0).count());
  }
  return true;
}

ExpertCacheStats Ds41StagePipeline::aggregate_cache_stats() const {
  ExpertCacheStats tot {};
  auto add_pool = [&](const GpuExpertPool& pool) {
    const auto s = pool.stats();
    tot.lookups += s.lookups;
    tot.vram_hits += s.vram_hits;
    tot.ram_h2d_misses += s.ram_h2d_misses;
    tot.ram_cpu_misses += s.ram_cpu_misses;
    tot.h2d_bytes += s.h2d_bytes;
    tot.s3_promotions += s.s3_promotions;
  };
  for (const auto& st : stages_) add_pool(st->expert_pool);
  for (const auto& st : pre_tpep_stages_) add_pool(st->expert_pool);
  for (const auto& st : tpep_stages_) add_pool(st->expert_pool);
  for (const auto& st : post_stages_) add_pool(st->expert_pool);
  for (const auto& aux : local_aux_gpus_) add_pool(aux->expert_pool);
  if (remote_aux_ && remote_aux_->is_ready()) {
    const auto rs = remote_aux_->stats();
    tot.lookups += rs.lookups;
    tot.vram_hits += rs.lookups;
  }
  return tot;
}

double Ds41StagePipeline::vram_residency_ratio() const {
  int vram_tot = 0;
  for (const auto& st : stages_) vram_tot += st->expert_pool.vram_slots();
  for (const auto& st : pre_tpep_stages_) vram_tot += st->expert_pool.vram_slots();
  for (const auto& st : tpep_stages_) vram_tot += st->expert_pool.vram_slots();
  for (const auto& st : post_stages_) vram_tot += st->expert_pool.vram_slots();
  for (const auto& aux : local_aux_gpus_) vram_tot += aux->expert_pool.vram_slots();
  if (remote_aux_ && remote_aux_->is_ready()) vram_tot += remote_aux_->loaded_experts();
  const int exp_tot = std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts);
  return std::clamp(static_cast<double>(vram_tot) / static_cast<double>(exp_tot), 0.0, 1.0);
}

std::string Ds41StagePipeline::topology_summary() const {
  bool any_mixed = false;
  bool any_vtq = false;
  bool any_s3 = false;
  auto check_pool = [&](const GpuExpertPool& p) {
    any_mixed = any_mixed || p.is_mixed_dtype();
    any_vtq = any_vtq || (p.vram_vtq_slots() > 0) || is_vtq_dtype(p.expert_dtype());
    any_s3 = any_s3 || p.s3_promo_enabled();
  };
  for (const auto& st : stages_) check_pool(st->expert_pool);
  for (const auto& st : pre_tpep_stages_) check_pool(st->expert_pool);
  for (const auto& st : tpep_stages_) check_pool(st->expert_pool);
  for (const auto& st : post_stages_) check_pool(st->expert_pool);
  for (const auto& aux : local_aux_gpus_) check_pool(aux->expert_pool);
  const char* dt_label = any_mixed ? (any_vtq ? "TIERED(VTQ)" : "TIERED(MX4+NV3)") : VxdsShard::dtype_name(expert_dtype_);
  const char* src_label = VxdsShard::source_format_name(shard_.source_format());
  const char* head_label = "";
  const StageGpu* term_st = term_is_tpep4_
                                ? (!tpep_stages_.empty() ? tpep_stages_[0].get() : nullptr)
                                : (!post_stages_.empty() ? post_stages_.back().get()
                                                         : (pre_tpep_enabled_ && !pre_tpep_stages_.empty()
                                                                ? pre_tpep_stages_[0].get()
                                                                : (!stages_.empty() ? stages_.back().get() : nullptr)));
  if (term_st && term_st->l_end == Config::kNumLayers) {
    if (term_is_tpep4_) head_label = term_st->d_lm_head_fp8_w ? ", lm_head=FP8(TP-4)" : ", lm_head=FP16(TP-4)";
    else head_label = term_st->d_lm_head_fp8_w ? ", lm_head=FP8" : ", lm_head=FP16";
  }

  std::ostringstream oss;
  oss << "Ds41StagePipeline [src=" << src_label
      << ", L" << cfg_.l_begin << "..L" << (cfg_.l_end - 1)
      << ", dtype=" << dt_label
      << head_label
      << ", engram=" << (has_engram_ ? "PINNED_RAM" : "off")
      << ", vision=" << (vision_ && vision_->is_loaded() ? "VRAM" : "off")
      << ", dspark=" << (dspark_ && dspark_->is_loaded() ? (dspark_->is_tpep4() ? "VRAM(NV2-TP4)" : "VRAM") : "off")
      << (pre_tpep_enabled_ ? ", pre=PIX-TP2" : "")
      << (tpep_enabled_ ? ", nvlink=TP+EP-4" : "");
  if (ep_aux_mode_) {
    oss << ", ep_aux=4";
    if (!local_aux_gpus_.empty()) oss << "+" << local_aux_gpus_.size();
    if (remote_aux_ && remote_aux_->is_ready()) oss << "+" << remote_aux_->caps().n_gpus << "R";
    oss << ", waterfill=" << (balanced_waterfill_used_ ? "balanced" : (tier_waterfill_used_ ? "tier" : "prop"));
    bool any_aux_p2p = false;
    for (const auto& aux : local_aux_gpus_) {
      if (aux && aux->p2p_to_st0) { any_aux_p2p = true; break; }
    }
    if (any_aux_p2p && aux_p2p_enabled_) oss << ", aux_p2p=ON";
  }
  if (tpep_enabled_ && ll8_enabled_) {
    if (ll128_enabled_) oss << ", ll128=BF16";
    else if (ll16_enabled_) oss << ", ll16=0ULP";
    else oss << ", ll8=ON";
  }
  if (tpep_enabled_ && cuda_graph_enabled_) oss << ", graph=ON";
  if (pf_super_chunk_ > 0) oss << ", pf_super=" << pf_super_chunk_;
  oss << ", s3_fifo=" << (any_s3 ? "ON" : "off")
      << (cfg_.collect_imatrix ? ", imatrix=ON" : "") << "]:\n";
  auto format_mixed_counts = [](int mx4, int nv3, int vtq, std::ostringstream& out) {
    bool first = true;
    auto emit = [&](int cnt, const char* tag) {
      if (cnt <= 0) return;
      out << (first ? ": " : " + ") << cnt << " " << tag;
      first = false;
    };
    emit(vtq, "VTQ");
    emit(mx4, "MX4");
    emit(nv3, "NV3");
  };
  auto print_stage = [&](const StageGpu& st) {
    const double pct = 100.0 * static_cast<double>(st.expert_pool.vram_slots()) /
                       std::max(1, st.expert_pool.total_experts());
    oss << "  GPU " << st.dev << ": L" << st.l_begin << "..L" << (st.l_end - 1)
        << " | VRAM experts " << st.expert_pool.vram_slots() << "/" << st.expert_pool.total_experts()
        << " (" << static_cast<int>(pct) << "% resident";
    if (st.expert_pool.is_mixed_dtype()) {
      format_mixed_counts(st.expert_pool.vram_mx4_slots(), st.expert_pool.vram_nv3_slots(),
                          st.expert_pool.vram_vtq_slots(), oss);
    }
    oss << ")\n";
  };
  for (const auto& st : stages_) print_stage(*st);
  if (pre_tpep_enabled_ && !pre_tpep_stages_.empty()) {
    int sum_slots = 0, sum_tot = 0, sum_mx4 = 0, sum_nv3 = 0, sum_vtq = 0;
    bool tp_mixed = false;
    oss << "  PIX P2P TP+EP-2 GPUs {";
    for (size_t i = 0; i < pre_tpep_stages_.size(); ++i) {
      if (i) oss << ",";
      oss << pre_tpep_stages_[i]->dev;
      sum_slots += pre_tpep_stages_[i]->expert_pool.vram_slots();
      sum_tot += pre_tpep_stages_[i]->expert_pool.total_experts();
      sum_mx4 += pre_tpep_stages_[i]->expert_pool.vram_mx4_slots();
      sum_nv3 += pre_tpep_stages_[i]->expert_pool.vram_nv3_slots();
      sum_vtq += pre_tpep_stages_[i]->expert_pool.vram_vtq_slots();
      tp_mixed = tp_mixed || pre_tpep_stages_[i]->expert_pool.is_mixed_dtype();
    }
    const double pct = 100.0 * static_cast<double>(sum_slots) / std::max(1, sum_tot);
    oss << "}: L" << pre_tpep_stages_[0]->l_begin << "..L" << (pre_tpep_stages_[0]->l_end - 1)
        << " | VRAM experts " << sum_slots << "/" << sum_tot
        << " (" << static_cast<int>(pct) << "% resident, 2-way EP+TP";
    if (tp_mixed) format_mixed_counts(sum_mx4, sum_nv3, sum_vtq, oss);
    oss << ")\n";
  }
  if (tpep_enabled_ && !tpep_stages_.empty()) {
    int sum_slots = 0, sum_tot = 0, sum_mx4 = 0, sum_nv3 = 0, sum_vtq = 0;
    bool tp_mixed = false;
    oss << "  NVLink 2.0 TP+EP-4 GPUs {";
    for (size_t i = 0; i < tpep_stages_.size(); ++i) {
      if (i) oss << ",";
      oss << tpep_stages_[i]->dev;
      sum_slots += tpep_stages_[i]->expert_pool.vram_slots();
      sum_tot += tpep_stages_[i]->expert_pool.total_experts();
      sum_mx4 += tpep_stages_[i]->expert_pool.vram_mx4_slots();
      sum_nv3 += tpep_stages_[i]->expert_pool.vram_nv3_slots();
      sum_vtq += tpep_stages_[i]->expert_pool.vram_vtq_slots();
      tp_mixed = tp_mixed || tpep_stages_[i]->expert_pool.is_mixed_dtype();
    }
    const int denom = ep_aux_mode_ ? std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts)
                                   : std::max(1, sum_tot);
    const double pct = 100.0 * static_cast<double>(sum_slots) / static_cast<double>(denom);
    oss << "}: L" << tpep_stages_[0]->l_begin << "..L" << (tpep_stages_[0]->l_end - 1)
        << " | VRAM experts " << sum_slots << "/" << denom
        << " (" << static_cast<int>(pct) << "% resident, 4-way EP+TP";
    if (tp_mixed) format_mixed_counts(sum_mx4, sum_nv3, sum_vtq, oss);
    oss << ")\n";
  }
  if (!local_aux_gpus_.empty()) {
    int sum_aux = 0;
    oss << "  Local PCIe EP-Aux GPUs {";
    for (size_t i = 0; i < local_aux_gpus_.size(); ++i) {
      if (i) oss << ",";
      oss << local_aux_gpus_[i]->dev;
      sum_aux += local_aux_gpus_[i]->expert_pool.vram_slots();
    }
    const int tot_exp = std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts);
    const double pct = 100.0 * static_cast<double>(sum_aux) / static_cast<double>(tot_exp);
    oss << "}: L" << cfg_.l_begin << "..L" << (cfg_.l_end - 1)
        << " | VRAM experts " << sum_aux << "/" << tot_exp
        << " (+" << static_cast<int>(pct) << "% pure MoE HBM2)\n";
  }
  if (remote_aux_ && remote_aux_->is_ready()) {
    const int rem_cnt = remote_aux_->loaded_experts();
    const int tot_exp = std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts);
    const double pct = 100.0 * static_cast<double>(rem_cnt) / static_cast<double>(tot_exp);
    oss << "  Remote 40GbE EP-Aux (" << remote_aux_->peer_label() << ", " << remote_aux_->caps().n_gpus
        << " GPUs): L" << cfg_.l_begin << "..L" << (cfg_.l_end - 1)
        << " | VRAM experts " << rem_cnt << "/" << tot_exp
        << " (+" << static_cast<int>(pct) << "% remote HBM2)\n";
  }
  if (ep_aux_mode_) {
    const int tot_exp = std::max(1, (cfg_.l_end - cfg_.l_begin) * Config::kNumRoutedExperts);
    const double tot_pct = 100.0 * vram_residency_ratio();
    const int tot_vram = static_cast<int>(std::llround(vram_residency_ratio() * static_cast<double>(tot_exp)));
    oss << "  Total Global Waterfill VRAM Residency: " << tot_vram << "/" << tot_exp
        << " (" << static_cast<int>(std::llround(tot_pct)) << "% HBM2 resident)\n";
  }
  for (const auto& st : post_stages_) print_stage(*st);
  return oss.str();
}

}  // namespace vx::ds41
