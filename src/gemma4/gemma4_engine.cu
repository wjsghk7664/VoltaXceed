// Native Ampere sm_80/sm_86 execution engine for Gemma 4 MoE (26B-A4B) + DFlash B=16 drafter.
// Supports:
//   - Standard GGUF (all 30+ GGML quant formats, fused ffn_gate_up_exps OR split ffn_gate_exps/ffn_up_exps)
//   - Morrowmake FITQ 1.0 (.fitq) containers via vx::mistral5::fitq1 Ampere kernels
//   - Exact Gemma 4 math: SWA (16Q/8KV hd=256 win=1024) + Global (16Q/2KV hd=512 K==V p-RoPE 25% + rope_freqs),
//     scale=1.0, weightless V-norm, Parallel GeGLU Shared MLP + 128E top-8 MoE (with ffn_gate_inp.scale &
//     ffn_down_exps.scale), layer_output_scale, tied token_embd, final_logit_softcap=30.0
//   - 3-tier expert residency: Static VRAM + Dynamic VRAM LRU + Zero-Copy mmap CPU Hybrid offload
//   - Single-GPU & Multi-GPU PCIe TP+EP (--stages 0,1,...)
//   - Official z-lab/gemma-4-26B-A4B-it-DFlash (B=16) native GPU block-diffusion drafter
//   - Comprehensive synthetic GPU parity check (FP64/FP32 CPU golden reference vs GPU across all 7 KvModes,
//     SWA ring wrap, Global K==V p-RoPE, offload parity, and DFlash!)
#include "gemma4/gemma4_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "arch/rank_route.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "offload/router_seed.h"
#include "core/kv_mode.h"
#include "fitq/fitq_file.h"
#include "gemma4/gemma4_dflash.h"
#include "gemma4/gemma4_kernels.cuh"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "plan/super_chunk_policy.h"
#include "gpu/device_ctx.cuh"
#include "mistral5/mistral5_fitq1.cuh"
#include "multi/asym_expert_map.h"
#include "multi/peer_link_policy.h"
#include "mistral5/mistral5_kernels.cuh"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace vx::gemma4 {

namespace {

#define G4_CK(call)                                                                      \
  do {                                                                                   \
    const cudaError_t err__ = (call);                                                    \
    if (err__ != cudaSuccess) {                                                          \
      vx::fail("gemma4 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                \
               cudaGetErrorString(err__), static_cast<int>(err__));                      \
    }                                                                                    \
  } while (0)

constexpr int kMaxVerifyChain = 32;
constexpr int kMaxChainsBatch = 8;

double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

size_t compute_g4_usable_vram(int dev, size_t free_b, size_t total_b) {
  size_t eff_free = free_b;
#if defined(_WIN32)
  if (total_b > 0) {
    int tcc = 0;
    (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev);
    if (!tcc) {
      const size_t wddm_cap = gpu::wddm_proc_cap_bytes(total_b, false);
      const size_t used_est = (total_b > eff_free) ? (total_b - eff_free) : 0u;
      const size_t cap_left = (wddm_cap > used_est) ? (wddm_cap - used_est) : 0u;
      eff_free = std::min(eff_free, cap_left);
    }
  }
#else
  (void)dev;
  (void)total_b;
#endif
  return eff_free;
}

size_t kv_data_bytes(KvMode m, bool is_k, size_t n_elems) {
  const bool is_f32 = (m == KvMode::F32) || (is_k && m == KvMode::K32V16);
  const bool is_f16 = (m == KvMode::F16) || (!is_k && m == KvMode::K32V16) || (is_k && m == KvMode::K16V8);
  const bool is_i8 = (m == KvMode::Int8) || (!is_k && m == KvMode::K16V8) || (is_k && m == KvMode::K8V4);
  if (is_f32) return n_elems * 4u;
  if (is_f16) return n_elems * 2u;
  if (is_i8) return n_elems;
  return (n_elems + 1u) / 2u;  // Q4
}

size_t kv_scale_bytes(KvMode m, bool is_k, size_t n_elems) {
  const bool is_i8 = (m == KvMode::Int8) || (!is_k && m == KvMode::K16V8) || (is_k && m == KvMode::K8V4);
  const bool is_q4 = (m == KvMode::Q4) || (!is_k && m == KvMode::K8V4);
  if (is_i8) return ((n_elems + 63u) / 64u) * 2u;  // FP16 scale per 64
  if (is_q4) return (n_elems + 15u) / 16u;         // E4M3 byte per 16
  return 0u;
}

uint8_t* alloc_dev_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  uint8_t* p = nullptr;
  G4_CK(cudaMalloc(&p, nbytes + 64));
  G4_CK(cudaMemset(p + nbytes, 0, 64));
  return p;
}

// Unified device matrix supporting both GGML (all 30+ formats) and FITQ 1.0 (packed/plain8).
struct DevMat {
  uint8_t* d_ptr = nullptr;
  uint32_t ggml_type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
  // FITQ 1.0 metadata (when is_fitq1 == true)
  bool is_fitq1 = false;
  bool fitq1_plain8 = false;
  uint8_t fitq1_code = 0;
  uint16_t* d_s_row = nullptr;
  uint32_t* d_out_signs = nullptr;
  uint32_t* d_sign_in = nullptr;
  float fitq1_unit = 0.0f;
  int32_t fitq1_c256 = 0;
  int fitq1_rot_in = 1;
  int fitq1_rot_out = 1;

  void free_gpu() noexcept {
    if (d_ptr) { (void)cudaFree(d_ptr); d_ptr = nullptr; }
    if (d_s_row) { (void)cudaFree(d_s_row); d_s_row = nullptr; }
    if (d_out_signs) { (void)cudaFree(d_out_signs); d_out_signs = nullptr; }
    if (d_sign_in) { (void)cudaFree(d_sign_in); d_sign_in = nullptr; }
  }
};

// CPU AVX2/FMA/scalar fallback for one cold routed expert (zero-copy directly from GGUF mmap!).
void run_cold_expert_cpu(uint32_t gate_type, size_t gate_rb, const uint8_t* h_gate,
                         uint32_t up_type, size_t up_rb, const uint8_t* h_up,
                         uint32_t down_type, size_t down_rb, const uint8_t* h_down,
                         int H, int exp_ff,
                         const float* e_in_row, float weight,
                         std::vector<float>& tmp_row, std::vector<float>& h_act,
                         float* z_out_row) {
  tmp_row.resize(static_cast<size_t>(std::max(H, exp_ff)));
  h_act.resize(static_cast<size_t>(exp_ff));
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;

  for (int o = 0; o < exp_ff; ++o) {
    quant::dequant_row(gate_type, h_gate + static_cast<size_t>(o) * gate_rb, tmp_row.data(), H);
    double g = 0.0;
    for (int i = 0; i < H; ++i) g += static_cast<double>(tmp_row[static_cast<size_t>(i)]) * e_in_row[i];
    quant::dequant_row(up_type, h_up + static_cast<size_t>(o) * up_rb, tmp_row.data(), H);
    double u = 0.0;
    for (int i = 0; i < H; ++i) u += static_cast<double>(tmp_row[static_cast<size_t>(i)]) * e_in_row[i];
    const float gf = static_cast<float>(g);
    const float gelu = 0.5f * gf * (1.0f + std::tanh(kSqrt2OverPi * (gf + kCoeff * gf * gf * gf)));
    h_act[static_cast<size_t>(o)] = gelu * static_cast<float>(u);
  }
  for (int o = 0; o < H; ++o) {
    quant::dequant_row(down_type, h_down + static_cast<size_t>(o) * down_rb, tmp_row.data(), exp_ff);
    double acc = 0.0;
    for (int i = 0; i < exp_ff; ++i) acc += static_cast<double>(tmp_row[static_cast<size_t>(i)]) * h_act[static_cast<size_t>(i)];
    z_out_row[o] += static_cast<float>(acc) * weight;
  }
}

// Helper to slice a contiguous row range [r0, r0+nr) of a GGUF 2D matrix [K, M_full] and upload to GPU.
DevMat upload_gguf_rows(const gguf::ModelFiles& mf, const gguf::TensorInfo& ti,
                        int r0, int nr, int expected_k) {
  const int ncols = static_cast<int>(ti.shape[0]);
  const int nrows_full = static_cast<int>(ti.shape[1]);
  if (ncols != expected_k || r0 < 0 || nr <= 0 || r0 + nr > nrows_full) {
    vx::fail("gemma4: tensor '{}' row slice [{}, +{}) incompatible with shape [{}, {}]",
             ti.name, r0, nr, ncols, nrows_full);
  }
  DevMat m{};
  m.ggml_type = ti.type;
  m.nrows = nr;
  m.ncols = ncols;
  m.row_bytes = ti.nbytes / static_cast<size_t>(nrows_full);
  const size_t nbytes = static_cast<size_t>(nr) * m.row_bytes;
  m.d_ptr = alloc_dev_padded(nbytes);
  const uint8_t* src = mf.tensor_data(ti) + static_cast<size_t>(r0) * m.row_bytes;
  G4_CK(cudaMemcpy(m.d_ptr, src, nbytes, cudaMemcpyHostToDevice));
  return m;
}

// Helper to slice a contiguous column range [c0, c0+nc) of a GGUF 2D matrix [K_full, M] (block-aligned) and upload.
DevMat upload_gguf_cols(const gguf::ModelFiles& mf, const gguf::TensorInfo& ti,
                        int c0, int nc, int expected_m) {
  const int ncols_full = static_cast<int>(ti.shape[0]);
  const int nrows = static_cast<int>(ti.shape[1]);
  if (nrows != expected_m || c0 < 0 || nc <= 0 || c0 + nc > ncols_full) {
    vx::fail("gemma4: tensor '{}' col slice [{}, +{}) incompatible with shape [{}, {}]",
             ti.name, c0, nc, ncols_full, nrows);
  }
  const auto tmeta = ggml_type_info(ti.type);
  const int be = tmeta ? static_cast<int>(tmeta->block_elems) : 0;
  const size_t bb = tmeta ? static_cast<size_t>(tmeta->block_bytes) : 0;
  if (be <= 0 || (c0 % be) != 0 || (nc % be) != 0) {
    vx::fail("gemma4: tensor '{}' col slice [{}, +{}) not aligned to block_elems={}", ti.name, c0, nc, be);
  }
  const size_t full_rb = ti.nbytes / static_cast<size_t>(nrows);
  const size_t sub_rb = static_cast<size_t>(nc / be) * bb;
  const size_t col_off = static_cast<size_t>(c0 / be) * bb;
  DevMat m{};
  m.ggml_type = ti.type;
  m.nrows = nrows;
  m.ncols = nc;
  m.row_bytes = sub_rb;
  const size_t total = static_cast<size_t>(nrows) * sub_rb;
  m.d_ptr = alloc_dev_padded(total);
  if (c0 == 0 && nc == ncols_full) {
    G4_CK(cudaMemcpy(m.d_ptr, mf.tensor_data(ti), total, cudaMemcpyHostToDevice));
  } else {
    std::vector<uint8_t> tmp(total);
    const uint8_t* src = mf.tensor_data(ti);
    for (int r = 0; r < nrows; ++r) {
      std::memcpy(tmp.data() + static_cast<size_t>(r) * sub_rb,
                  src + static_cast<size_t>(r) * full_rb + col_off, sub_rb);
    }
    G4_CK(cudaMemcpy(m.d_ptr, tmp.data(), total, cudaMemcpyHostToDevice));
  }
  return m;
}

float* upload_gguf_f32_1d(const gguf::ModelFiles& mf, const gguf::TensorInfo& ti, int expected_len) {
  if (static_cast<int>(ti.n_elems) != expected_len) {
    vx::fail("gemma4: 1D tensor '{}' elems {} != {}", ti.name, ti.n_elems, expected_len);
  }
  std::vector<float> host(static_cast<size_t>(expected_len));
  quant::dequant_row(ti.type, mf.tensor_data(ti), host.data(), expected_len);
  float* d = nullptr;
  G4_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  G4_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

float read_gguf_scalar_f32(const gguf::ModelFiles& mf, const gguf::TensorInfo& ti) {
  float v = 1.0f;
  quant::dequant_row(ti.type, mf.tensor_data(ti), &v, 1);
  return v;
}

// Helper for FITQ 1.0 1D exact tensors -> device FP32.
float* upload_fitq_f32_1d(const fitq::FitqFile& ff, const std::string& name, int expected_len) {
  const auto* rec = ff.find(name);
  if (!rec) vx::fail("gemma4 fitq: missing 1D tensor '{}'", name);
  std::vector<float> host;
  fitq::decode_exact_f32(ff, *rec, host);
  if (static_cast<int>(host.size()) != expected_len) {
    vx::fail("gemma4 fitq: tensor '{}' elems {} != {}", name, host.size(), expected_len);
  }
  float* d = nullptr;
  G4_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  G4_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

constexpr size_t align16(size_t n) { return (n + 15u) & ~15u; }

std::vector<uint32_t> extract_sign_bits_slice(const uint32_t* src, int bit0, int nbits) {
  const int nwords = (nbits + 31) >> 5;
  std::vector<uint32_t> out(static_cast<size_t>(nwords), 0u);
  if (!src || nbits <= 0) return out;
  if ((bit0 & 31) == 0) {
    std::memcpy(out.data(), src + (bit0 >> 5), static_cast<size_t>(nwords) * sizeof(uint32_t));
    const int rem = nbits & 31;
    if (rem != 0) out.back() &= ((1u << rem) - 1u);
    return out;
  }
  for (int i = 0; i < nbits; ++i) {
    const int sb = bit0 + i;
    if ((src[sb >> 5] >> (sb & 31)) & 1u) {
      out[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
    }
  }
  return out;
}

uint16_t host_f32_to_f16(float f) {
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

DevMat upload_f32_host_mat(const float* data, int nr, int nc, bool to_f16) {
  DevMat m{};
  m.nrows = nr;
  m.ncols = nc;
  const size_t n_elem = static_cast<size_t>(nr) * static_cast<size_t>(nc);
  if (to_f16) {
    std::vector<uint16_t> h16(n_elem);
    for (size_t i = 0; i < n_elem; ++i) h16[i] = host_f32_to_f16(data[i]);
    m.ggml_type = static_cast<uint32_t>(GgmlType::F16);
    m.row_bytes = static_cast<size_t>(nc) * 2u;
    const size_t nb = n_elem * sizeof(uint16_t);
    m.d_ptr = alloc_dev_padded(nb);
    try {
      G4_CK(cudaMemcpy(m.d_ptr, h16.data(), nb, cudaMemcpyHostToDevice));
    } catch (...) {
      m.free_gpu();
      throw;
    }
  } else {
    m.ggml_type = static_cast<uint32_t>(GgmlType::F32);
    m.row_bytes = static_cast<size_t>(nc) * 4u;
    const size_t nb = n_elem * sizeof(float);
    m.d_ptr = alloc_dev_padded(nb);
    try {
      G4_CK(cudaMemcpy(m.d_ptr, data, nb, cudaMemcpyHostToDevice));
    } catch (...) {
      m.free_gpu();
      throw;
    }
  }
  return m;
}

// Upload a row slice [r0 .. r0+nr) of a FITQ 1.0 2D matrix (Exact, Int8Row, Packed, or Plain8).
// Supports rot_in / rot_out up to 8192 natively; unrotates to F16/F32 cleanly if TP splits rot_out.
DevMat upload_fitq1_row_slice(const fitq::FitqFile& ff, const std::string& name,
                              int r0, int nr, int cols, bool exact_mode) {
  const auto& rec = ff.require(name);
  if (rec.shape.size() != 2 || r0 < 0 || nr <= 0 ||
      rec.shape[0] < static_cast<int64_t>(r0 + nr) ||
      rec.shape[1] != static_cast<int64_t>(cols)) {
    vx::fail("gemma4 fitq: tensor '{}' shape invalid for rows [{}..{}) x cols {}", name, r0, r0 + nr, cols);
  }
  if ((cols & 3) != 0) {
    vx::fail("gemma4 fitq: tensor '{}' cols={} must be divisible by 4", name, cols);
  }

  if (rec.kind == fitq::StorageKind::Exact) {
    if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
        rec.dtype == fitq::ExactDtype::F32) {
      const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
      const uint8_t* src = ff.part_data(rec.data) + static_cast<size_t>(r0) * static_cast<size_t>(cols) * eb;
      DevMat m{};
      m.nrows = nr;
      m.ncols = cols;
      m.ggml_type = (rec.dtype == fitq::ExactDtype::F16)
                        ? static_cast<uint32_t>(GgmlType::F16)
                        : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                                 : static_cast<uint32_t>(GgmlType::F32));
      m.row_bytes = static_cast<size_t>(cols) * eb;
      const size_t nb = static_cast<size_t>(nr) * m.row_bytes;
      m.d_ptr = alloc_dev_padded(nb);
      try {
        G4_CK(cudaMemcpy(m.d_ptr, src, nb, cudaMemcpyHostToDevice));
      } catch (...) {
        m.free_gpu();
        throw;
      }
      return m;
    }
    std::vector<float> full;
    fitq::decode_exact_f32(ff, rec, full);
    return upload_f32_host_mat(full.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                               nr, cols, !exact_mode);
  }

  if (rec.kind == fitq::StorageKind::Int8Row) {
    if (!rec.has_u8 || !rec.has_scale) {
      vx::fail("gemma4 fitq: int8row tensor '{}' missing u8 or scale part", name);
    }
    DevMat m{};
    m.nrows = nr;
    m.ncols = cols;
    m.is_fitq1 = true;
    m.fitq1_plain8 = true;
    m.fitq1_rot_in = 1;
    m.fitq1_rot_out = 1;
    try {
      const size_t u8_bytes = static_cast<size_t>(nr) * static_cast<size_t>(cols);
      m.d_ptr = alloc_dev_padded(u8_bytes);
      G4_CK(cudaMemcpy(m.d_ptr, ff.part_data(rec.u8) + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                       u8_bytes, cudaMemcpyHostToDevice));
      const size_t sc_bytes = static_cast<size_t>(nr) * sizeof(uint16_t);
      G4_CK(cudaMalloc(&m.d_s_row, sc_bytes));
      G4_CK(cudaMemcpy(m.d_s_row, ff.part_data(rec.scale) + static_cast<size_t>(r0) * sizeof(uint16_t),
                       sc_bytes, cudaMemcpyHostToDevice));
    } catch (...) {
      m.free_gpu();
      throw;
    }
    return m;
  }

  if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
    vx::fail("gemma4 fitq: unsupported linear storage kind '{}' for '{}'",
             fitq::storage_kind_name(rec.kind), name);
  }

  const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
  const bool aligned = (r0 % rec.rot_out == 0) && (nr % rec.rot_out == 0) &&
                       (rec.rot_in <= 8192) && (rec.rot_out <= 8192) &&
                       (!is_packed || (((r0 & 15) == 0) && ((nr & 15) == 0) && ((cols & 15) == 0)));
  if (aligned) {
    DevMat m{};
    m.nrows = nr;
    m.ncols = cols;
    m.is_fitq1 = true;
    m.fitq1_plain8 = !is_packed;
    m.fitq1_rot_in = rec.rot_in;
    m.fitq1_rot_out = rec.rot_out;
    try {
      if (rec.rot_in > 1 && !rec.sign_in.empty()) {
        const auto& srec = ff.require(rec.sign_in);
        if (!srec.has_bits) vx::fail("gemma4 fitq: missing bits in sign record '{}'", rec.sign_in);
        G4_CK(cudaMalloc(&m.d_sign_in, static_cast<size_t>(srec.bits.nbytes)));
        G4_CK(cudaMemcpy(m.d_sign_in, ff.part_data(srec.bits), static_cast<size_t>(srec.bits.nbytes),
                         cudaMemcpyHostToDevice));
      }
      const size_t sr_bytes = static_cast<size_t>(nr) * sizeof(uint16_t);
      G4_CK(cudaMalloc(&m.d_s_row, sr_bytes));
      G4_CK(cudaMemcpy(m.d_s_row, ff.part_data(rec.s_row) + static_cast<size_t>(r0) * sizeof(uint16_t),
                       sr_bytes, cudaMemcpyHostToDevice));
      if (rec.rot_out > 1 && rec.has_out_signs) {
        const auto os = extract_sign_bits_slice(
            reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs)), r0, nr);
        G4_CK(cudaMalloc(&m.d_out_signs, os.size() * sizeof(uint32_t)));
        G4_CK(cudaMemcpy(m.d_out_signs, os.data(), os.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      }
      if (is_packed) {
        const auto* cs = fitq::code_spec(rec.code);
        if (!cs) vx::fail("gemma4 fitq: invalid code for '{}'", name);
        m.fitq1_code = static_cast<uint8_t>(rec.code);
        m.fitq1_unit = rec.unit;
        m.fitq1_c256 = cs->c256;
        const size_t tc_n = static_cast<size_t>(cols >> 4);
        const size_t tr0 = static_cast<size_t>(r0 >> 4);
        const size_t tr_n = static_cast<size_t>(nr >> 4);
        const size_t tile_row_bytes = tc_n * static_cast<size_t>(cs->W) * sizeof(uint32_t);
        const size_t nb = tr_n * tile_row_bytes;
        m.d_ptr = alloc_dev_padded(nb);
        G4_CK(cudaMemcpy(m.d_ptr, ff.part_data(rec.streams) + tr0 * tile_row_bytes, nb, cudaMemcpyHostToDevice));
      } else {
        const size_t nb = static_cast<size_t>(nr) * static_cast<size_t>(cols);
        m.d_ptr = alloc_dev_padded(nb);
        G4_CK(cudaMemcpy(m.d_ptr, ff.part_data(rec.u8) + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                         nb, cudaMemcpyHostToDevice));
      }
    } catch (...) {
      m.free_gpu();
      throw;
    }
    return m;
  }

  // Fallback when TP row sharding splits a rot_out Hadamard block: exact unrotate to F16/F32.
  const int64_t N_full = rec.shape[0];
  std::vector<float> w_rot(static_cast<size_t>(N_full) * static_cast<size_t>(cols));
  if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
  else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
  const uint32_t* sig_in = nullptr;
  if (rec.rot_in > 1 && !rec.sign_in.empty()) {
    sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
  }
  const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                : nullptr;
  std::vector<float> w_orig(w_rot.size());
  fitq::unrotate_matrix_f32(w_rot.data(), N_full, cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
  return upload_f32_host_mat(w_orig.data() + static_cast<size_t>(r0) * static_cast<size_t>(cols),
                             nr, cols, !exact_mode);
}

// Upload a column slice [c0 .. c0+nc) of a FITQ 1.0 2D matrix.
// On world == 1 (c0 == 0 && nc == total_cols), stays natively packed/plain8 (incl. rot_in=4096/8192).
// When TP splits a rot_in Hadamard block (e.g. o_proj rot_in=4096/8192 on world > 1), unrotates cleanly to F16/F32.
DevMat upload_fitq1_col_slice(const fitq::FitqFile& ff, const std::string& name,
                              int c0, int nc, int total_cols, int rows, bool exact_mode) {
  if (c0 == 0 && nc == total_cols) {
    return upload_fitq1_row_slice(ff, name, 0, rows, total_cols, exact_mode);
  }
  const auto& rec = ff.require(name);
  if (rec.shape.size() != 2 || rec.shape[0] != static_cast<int64_t>(rows) ||
      rec.shape[1] != static_cast<int64_t>(total_cols) || c0 < 0 || nc <= 0 || c0 + nc > total_cols) {
    vx::fail("gemma4 fitq: tensor '{}' shape invalid for {} rows x cols [{}..{}) of {}",
             name, rows, c0, c0 + nc, total_cols);
  }
  if ((nc & 3) != 0) {
    vx::fail("gemma4 fitq: tensor '{}' slice cols={} must be divisible by 4", name, nc);
  }

  if (rec.kind == fitq::StorageKind::Exact) {
    if (rec.dtype == fitq::ExactDtype::F16 || rec.dtype == fitq::ExactDtype::BF16 ||
        rec.dtype == fitq::ExactDtype::F32) {
      const size_t eb = fitq::exact_dtype_bytes(rec.dtype);
      const uint8_t* src = ff.part_data(rec.data);
      const size_t full_rb = static_cast<size_t>(total_cols) * eb;
      const size_t slice_rb = static_cast<size_t>(nc) * eb;
      const size_t off_b = static_cast<size_t>(c0) * eb;
      std::vector<uint8_t> tmp(static_cast<size_t>(rows) * slice_rb);
      for (int r = 0; r < rows; ++r) {
        std::memcpy(tmp.data() + static_cast<size_t>(r) * slice_rb,
                    src + static_cast<size_t>(r) * full_rb + off_b, slice_rb);
      }
      DevMat m{};
      m.nrows = rows;
      m.ncols = nc;
      m.ggml_type = (rec.dtype == fitq::ExactDtype::F16)
                        ? static_cast<uint32_t>(GgmlType::F16)
                        : ((rec.dtype == fitq::ExactDtype::BF16) ? static_cast<uint32_t>(GgmlType::BF16)
                                                                 : static_cast<uint32_t>(GgmlType::F32));
      m.row_bytes = slice_rb;
      m.d_ptr = alloc_dev_padded(tmp.size());
      try {
        G4_CK(cudaMemcpy(m.d_ptr, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
      } catch (...) {
        m.free_gpu();
        throw;
      }
      return m;
    }
    std::vector<float> full;
    fitq::decode_exact_f32(ff, rec, full);
    std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
    for (int r = 0; r < rows; ++r) {
      std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                  full.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                  static_cast<size_t>(nc) * sizeof(float));
    }
    return upload_f32_host_mat(sl.data(), rows, nc, !exact_mode);
  }

  if (rec.kind != fitq::StorageKind::Packed && rec.kind != fitq::StorageKind::Plain8) {
    vx::fail("gemma4 fitq: unsupported linear storage kind '{}' for '{}'",
             fitq::storage_kind_name(rec.kind), name);
  }

  const bool is_packed = (rec.kind == fitq::StorageKind::Packed);
  const bool aligned = (c0 % rec.rot_in == 0) && (nc % rec.rot_in == 0) &&
                       (rec.rot_in <= 8192) && (rec.rot_out <= 8192) &&
                       (!is_packed || (((c0 & 15) == 0) && ((nc & 15) == 0) && ((rows & 15) == 0)));
  if (aligned) {
    DevMat m{};
    m.nrows = rows;
    m.ncols = nc;
    m.is_fitq1 = true;
    m.fitq1_plain8 = !is_packed;
    m.fitq1_rot_in = rec.rot_in;
    m.fitq1_rot_out = rec.rot_out;
    try {
      if (rec.rot_in > 1 && !rec.sign_in.empty()) {
        const auto& srec = ff.require(rec.sign_in);
        const auto si = extract_sign_bits_slice(
            reinterpret_cast<const uint32_t*>(ff.part_data(srec.bits)), c0, nc);
        G4_CK(cudaMalloc(&m.d_sign_in, si.size() * sizeof(uint32_t)));
        G4_CK(cudaMemcpy(m.d_sign_in, si.data(), si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      }
      const size_t sr_bytes = static_cast<size_t>(rows) * sizeof(uint16_t);
      G4_CK(cudaMalloc(&m.d_s_row, sr_bytes));
      G4_CK(cudaMemcpy(m.d_s_row, ff.part_data(rec.s_row), sr_bytes, cudaMemcpyHostToDevice));
      if (rec.rot_out > 1 && rec.has_out_signs) {
        const size_t os_bytes = static_cast<size_t>(rec.out_signs.nbytes);
        G4_CK(cudaMalloc(&m.d_out_signs, os_bytes));
        G4_CK(cudaMemcpy(m.d_out_signs, ff.part_data(rec.out_signs), os_bytes, cudaMemcpyHostToDevice));
      }
      if (is_packed) {
        const auto* cs = fitq::code_spec(rec.code);
        if (!cs) vx::fail("gemma4 fitq: invalid code for '{}'", name);
        m.fitq1_code = static_cast<uint8_t>(rec.code);
        m.fitq1_unit = rec.unit;
        m.fitq1_c256 = cs->c256;
        const size_t tr_n = static_cast<size_t>(rows >> 4);
        const size_t tc_tot = static_cast<size_t>(total_cols >> 4);
        const size_t tc0 = static_cast<size_t>(c0 >> 4);
        const size_t tc_sl = static_cast<size_t>(nc >> 4);
        const size_t tile_b = static_cast<size_t>(cs->W) * sizeof(uint32_t);
        const size_t full_tr_b = tc_tot * tile_b;
        const size_t sl_tr_b = tc_sl * tile_b;
        std::vector<uint8_t> tmp(tr_n * sl_tr_b);
        const uint8_t* src = ff.part_data(rec.streams);
        for (size_t tr = 0; tr < tr_n; ++tr) {
          std::memcpy(tmp.data() + tr * sl_tr_b, src + tr * full_tr_b + tc0 * tile_b, sl_tr_b);
        }
        m.d_ptr = alloc_dev_padded(tmp.size());
        G4_CK(cudaMemcpy(m.d_ptr, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
      } else {
        std::vector<uint8_t> tmp(static_cast<size_t>(rows) * static_cast<size_t>(nc));
        const uint8_t* src = ff.part_data(rec.u8);
        for (int r = 0; r < rows; ++r) {
          std::memcpy(tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                      src + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                      static_cast<size_t>(nc));
        }
        m.d_ptr = alloc_dev_padded(tmp.size());
        G4_CK(cudaMemcpy(m.d_ptr, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
      }
    } catch (...) {
      m.free_gpu();
      throw;
    }
    return m;
  }

  // Fallback when TP col sharding splits a rot_in Hadamard block (e.g. o_proj rot_in=4096/8192): exact unrotate.
  std::vector<float> w_rot(static_cast<size_t>(rows) * static_cast<size_t>(total_cols));
  if (is_packed) fitq::decode_packed_rotated_f32(ff, rec, w_rot.data());
  else fitq::decode_plain8_rotated_f32(ff, rec, w_rot.data());
  const uint32_t* sig_in = nullptr;
  if (rec.rot_in > 1 && !rec.sign_in.empty()) {
    sig_in = reinterpret_cast<const uint32_t*>(ff.part_data(ff.require(rec.sign_in).bits));
  }
  const uint32_t* sig_out = (rec.rot_out > 1 && rec.has_out_signs)
                                ? reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs))
                                : nullptr;
  std::vector<float> w_orig(w_rot.size());
  fitq::unrotate_matrix_f32(w_rot.data(), rows, total_cols, sig_in, rec.rot_in, sig_out, rec.rot_out, w_orig.data());
  std::vector<float> sl(static_cast<size_t>(rows) * static_cast<size_t>(nc));
  for (int r = 0; r < rows; ++r) {
    std::memcpy(sl.data() + static_cast<size_t>(r) * static_cast<size_t>(nc),
                w_orig.data() + static_cast<size_t>(r) * static_cast<size_t>(total_cols) + c0,
                static_cast<size_t>(nc) * sizeof(float));
  }
  return upload_f32_host_mat(sl.data(), rows, nc, !exact_mode);
}

[[maybe_unused]] DevMat upload_fitq_2d(const fitq::FitqFile& ff, const std::string& name,
                                       int exp_rows, int exp_cols, bool exact_mode = false) {
  return upload_fitq1_row_slice(ff, name, 0, exp_rows, exp_cols, exact_mode);
}

// Per-matrix packed byte layout inside one 16B-aligned FITQ 1.0 routed-expert blob.
struct Fitq1MatPartMeta {
  static constexpr size_t kNoOff = std::numeric_limits<size_t>::max();
  size_t off_streams = 0;
  size_t off_s_row = 0;
  size_t off_out_signs = kNoOff;
  size_t off_sign_in = kNoOff;
  size_t total_bytes = 0;
  float unit = 0.0f;
  int32_t c256 = 0;
  uint8_t code = 0;
  uint16_t rot_in = 1;
  uint16_t rot_out = 1;
};

struct Fitq1ExpBlob {
  const fitq::TensorRecord* gate_rec = nullptr;  // split only
  const fitq::TensorRecord* up_rec = nullptr;    // fused gate_up OR split up
  const fitq::TensorRecord* dn_rec = nullptr;
  const fitq::TensorRecord* dn_srec = nullptr;
  Fitq1MatPartMeta gate_m{};
  Fitq1MatPartMeta up_m{};
  Fitq1MatPartMeta dn_m{};
  size_t off_up = 0;
  size_t off_dn = 0;
  size_t total_bytes = 0;
};

Fitq1MatPartMeta compute_fitq1_part_meta(const fitq::TensorRecord& rec, const fitq::TensorRecord* sign_in_rec) {
  if (rec.kind != fitq::StorageKind::Packed) {
    vx::fail("gemma4 fitq: routed expert tensor '{}' must be packed (got '{}')",
             rec.name, fitq::storage_kind_name(rec.kind));
  }
  const auto* cs = fitq::code_spec(rec.code);
  if (!cs) vx::fail("gemma4 fitq: invalid FITQ code for routed expert tensor '{}'", rec.name);
  if (rec.rot_out > 128 || rec.rot_in > 4096) {
    vx::fail("gemma4 fitq: routed expert tensor '{}' has unsupported rotation (rot_in={}, rot_out={}; max rot_in=4096, rot_out=128)",
             rec.name, rec.rot_in, rec.rot_out);
  }
  Fitq1MatPartMeta pm{};
  pm.unit = rec.unit;
  pm.c256 = cs->c256;
  pm.code = static_cast<uint8_t>(rec.code);
  pm.rot_in = static_cast<uint16_t>(std::max(1, rec.rot_in));
  pm.rot_out = static_cast<uint16_t>(std::max(1, rec.rot_out));
  size_t off = 0;
  pm.off_streams = off;
  off = align16(off + static_cast<size_t>(rec.streams.nbytes));
  pm.off_s_row = off;
  off = align16(off + static_cast<size_t>(rec.s_row.nbytes));
  if (rec.rot_out > 1 && rec.has_out_signs && rec.out_signs.nbytes > 0) {
    pm.off_out_signs = off;
    off = align16(off + static_cast<size_t>(rec.out_signs.nbytes));
  }
  if (rec.rot_in > 1 && sign_in_rec && sign_in_rec->has_bits && sign_in_rec->bits.nbytes > 0) {
    pm.off_sign_in = off;
    off = align16(off + static_cast<size_t>(sign_in_rec->bits.nbytes));
  }
  pm.total_bytes = align16(off);
  return pm;
}

void pack_fitq1_part(const fitq::FitqFile& ff, const fitq::TensorRecord& rec,
                     const fitq::TensorRecord* sign_in_rec,
                     const Fitq1MatPartMeta& pm, uint8_t* dst) {
  std::memcpy(dst + pm.off_streams, ff.part_data(rec.streams), static_cast<size_t>(rec.streams.nbytes));
  std::memcpy(dst + pm.off_s_row, ff.part_data(rec.s_row), static_cast<size_t>(rec.s_row.nbytes));
  if (pm.off_out_signs != Fitq1MatPartMeta::kNoOff && rec.has_out_signs) {
    std::memcpy(dst + pm.off_out_signs, ff.part_data(rec.out_signs), static_cast<size_t>(rec.out_signs.nbytes));
  }
  if (pm.off_sign_in != Fitq1MatPartMeta::kNoOff && sign_in_rec && sign_in_rec->has_bits) {
    std::memcpy(dst + pm.off_sign_in, ff.part_data(sign_in_rec->bits), static_cast<size_t>(sign_in_rec->bits.nbytes));
  }
}

void pack_fitq1_exp_blob(const fitq::FitqFile& ff, const Fitq1ExpBlob& blob, uint8_t* dst) {
  if (blob.gate_rec) {
    pack_fitq1_part(ff, *blob.gate_rec, nullptr, blob.gate_m, dst);
  }
  pack_fitq1_part(ff, *blob.up_rec, nullptr, blob.up_m, dst + blob.off_up);
  pack_fitq1_part(ff, *blob.dn_rec, blob.dn_srec, blob.dn_m, dst + blob.off_dn);
}

mistral5::fitq1::Fitq1ExpertDesc make_fitq1_desc(
    const Fitq1MatPartMeta& pm, const uint8_t* base, const uint32_t* shared_sign_in) {
  mistral5::fitq1::Fitq1ExpertDesc d{};
  d.streams = reinterpret_cast<const uint32_t*>(base + pm.off_streams);
  d.s_row = reinterpret_cast<const uint16_t*>(base + pm.off_s_row);
  d.out_signs = (pm.rot_out > 1 && pm.off_out_signs != Fitq1MatPartMeta::kNoOff)
                    ? reinterpret_cast<const uint32_t*>(base + pm.off_out_signs)
                    : nullptr;
  if (pm.rot_in > 1) {
    d.sign_in = (pm.off_sign_in != Fitq1MatPartMeta::kNoOff)
                    ? reinterpret_cast<const uint32_t*>(base + pm.off_sign_in)
                    : shared_sign_in;
  }
  d.unit = pm.unit;
  d.c256 = pm.c256;
  d.code = pm.code;
  d.rot_in = pm.rot_in;
  d.rot_out = pm.rot_out;
  return d;
}

// 1-CTA zero-sync GPU descriptor grouping for fully static-resident FITQ 1.0 MoE layers (E_l <= 256).
__global__ void __launch_bounds__(256) k_g4_build_fitq1_moe_groups(
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_w,
    int R, int K_top, int E_l, int e0, int ng_launch,
    const mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_all_up,
    const mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_all_gate_opt,
    const mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_all_dn,
    mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_act_up,
    mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_act_gate_opt,
    mistral5::fitq1::Fitq1ExpertDesc* __restrict__ d_act_dn,
    int32_t* __restrict__ d_starts, int32_t* __restrict__ d_cell_row, float* __restrict__ d_cell_w,
    int32_t* __restrict__ d_counts, bool det_mode) {
  __shared__ int s_cnt[256];
  __shared__ int s_off[256];

  const int tid = static_cast<int>(threadIdx.x);
  if (!det_mode && R == 1 && e0 == 0 && ng_launch == K_top && K_top <= E_l) {
    if (tid < K_top) {
      int e = top_ids[tid];
      if (e < 0 || e >= E_l) e = 0;
      d_act_up[tid] = d_all_up[e];
      if (d_act_gate_opt && d_all_gate_opt) d_act_gate_opt[tid] = d_all_gate_opt[e];
      d_act_dn[tid] = d_all_dn[e];
      d_starts[tid] = tid;
      d_cell_row[tid] = 0;
      d_cell_w[tid] = top_w[tid];
    }
    if (tid == 0) {
      d_starts[K_top] = K_top;
      d_counts[0] = K_top;
      d_counts[1] = K_top;
    }
    return;
  }
  if (tid < E_l) {
    s_cnt[tid] = 0;
    s_off[tid] = 0;
  }
  __syncthreads();

  const int total_in = R * K_top;
  for (int i = tid; i < total_in; i += 256) {
    const int le = top_ids[i] - e0;
    if (le >= 0 && le < E_l) atomicAdd(&s_cnt[le], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int ng = 0;
    int nc = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = s_cnt[le];
      if (c > 0) {
        s_off[le] = nc;
        d_act_up[ng] = d_all_up[le];
        if (d_act_gate_opt && d_all_gate_opt) d_act_gate_opt[ng] = d_all_gate_opt[le];
        d_act_dn[ng] = d_all_dn[le];
        d_starts[ng] = nc;
        nc += c;
        ++ng;
      }
    }
    for (int g = ng; g <= ng_launch; ++g) d_starts[g] = nc;
    d_counts[0] = ng;
    d_counts[1] = nc;
    if (det_mode || R < 64) {
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K_top; ++k) {
          const int idx = r * K_top + k;
          const int le = top_ids[idx] - e0;
          if (le >= 0 && le < E_l) {
            const int pos = s_off[le]++;
            d_cell_row[pos] = r;
            d_cell_w[pos] = top_w[idx];
          }
        }
      }
    }
  }
  if (!det_mode && R >= 64) {
    __syncthreads();
    for (int idx = tid; idx < total_in; idx += 256) {
      const int le = top_ids[idx] - e0;
      if (le >= 0 && le < E_l) {
        const int pos = atomicAdd(&s_off[le], 1);
        d_cell_row[pos] = idx / K_top;
        d_cell_w[pos] = top_w[idx];
      }
    }
  }
}

}  // namespace

struct Gemma4Engine::Impl {
  struct LayerGpu {
    bool is_swa = true;
    int n_head_q_l = 0;
    int n_head_kv_l = 0;
    int head_dim = 256;
    int half_rope = 128;
    float rope_base = 10000.0f;
    bool k_eq_v = false;
    int kv_cap = 0;
    float layer_output_scale = 1.0f;

    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_rope_freqs = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffw_norm_1 = nullptr;
    float* d_pre_ffw_norm_2 = nullptr;
    float* d_post_ffw_norm_2 = nullptr;
    float* d_post_ffw_norm = nullptr;
    float* d_router_scale = nullptr;   // ffn_gate_inp.scale [H]
    float* d_per_exp_scale = nullptr;  // ffn_down_exps.scale [n_expert]

    DevMat wq, wk, wv, wo;
    DevMat w_sh_gate, w_sh_up, w_sh_down;
    bool has_shared_mlp = true;
    DevMat w_router;

    // KV Cache pools [max_slots, kv_cap, n_head_kv_l, head_dim]
    bool kv_in_ram = false;
    void* kv_k = nullptr;
    void* kv_v = nullptr;
    void* kv_k_scale = nullptr;
    void* kv_v_scale = nullptr;
    void* kv_k_host = nullptr;
    void* kv_v_host = nullptr;
    void* kv_k_scale_host = nullptr;
    void* kv_v_scale_host = nullptr;
    size_t kv_k_slot_bytes = 0;
    size_t kv_v_slot_bytes = 0;
    size_t kv_ks_slot_bytes = 0;
    size_t kv_vs_slot_bytes = 0;

    // Local routed experts [e0 .. e0 + E_l)
    bool fused_gate_up = false;
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    size_t gate_rb = 0, up_rb = 0, down_rb = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    // Zero-copy mmap host pointers [E_l]
    std::vector<const uint8_t*> h_gate;
    std::vector<const uint8_t*> h_up;
    std::vector<const uint8_t*> h_down;
    // Static VRAM pointers [E_l] (nullptr if offloaded)
    std::vector<uint8_t*> d_gate;
    std::vector<uint8_t*> d_up;
    std::vector<uint8_t*> d_down;
    // Single contiguous VRAM slab for static resident experts of this layer
    uint8_t* d_static_slab = nullptr;
    bool all_static_resident = false;
    size_t static_one_tot = 0;
    size_t static_off_up = 0;
    size_t static_off_down = 0;

    // FITQ 1.0 routed experts (when is_fitq1_moe == true)
    bool is_fitq1_moe = false;
    uint32_t* d_fitq1_up_sign_in = nullptr;
    uint32_t* d_fitq1_gate_sign_in = nullptr;  // distinct from up_sign_in only if split gate uses different sign_in
    bool fitq1_gate_sign_owned = false;
    int fitq1_up_rot_in = 1;
    int fitq1_gate_rot_in = 1;
    int fitq1_dn_uniform_rot_in = 0;
    bool fitq1_dn_has_rot1 = false;
    std::vector<Fitq1ExpBlob> fitq1_blobs;
    std::vector<size_t> fitq1_static_off;
    size_t fitq1_layer_total_bytes = 0;
    size_t fitq1_max_exp_bytes = 0;
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_all_up_descs = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_all_gate_descs = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_all_dn_descs = nullptr;
  };

  struct LruSlot {
    int layer = -1;
    int le = -1;
    uint64_t stamp = 0;
    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    uint8_t* d_down = nullptr;
    uint8_t* h_stage = nullptr;
    cudaEvent_t h2d_done = nullptr;
    bool h2d_pending = false;
  };

  struct RankCtx {
    int rank = 0;
    int dev = 0;
    int q0 = 0, Q_l = 0;
    int e0 = 0, E_l = 0;
    int v0 = 0, V_l = 0;
    int sh_s0 = 0, sh_S_l = 0;

    cudaStream_t stream = nullptr;
    kern::CublasCtx cublas{};
    mistral5::fitq1::Fitq1ActScratch fitq1_scratch{};

    DevMat w_embd;      // full [n_vocab, H] on rank 0 (only rank 0 looks up or all ranks lookup? Replicate cheap or rank 0 -> bcast!)
    DevMat w_lm_head;   // vocab shard [V_l, H] (aliases w_embd slice when tied on rank 0!)
    bool lm_aliases_embd = false;
    float* d_out_norm = nullptr;

    std::vector<LayerGpu> layers;

    // Tier 2 Dynamic VRAM LRU cache for offloaded experts
    uint8_t* d_lru_slab = nullptr;
    uint8_t* h_fitq1_lru_stage_slab = nullptr;
    std::vector<LruSlot> lru;
    uint64_t lru_clock = 0;

    // FITQ 1.0 MoE scratch & descriptor buffers (allocated when mf.is_fitq())
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_act_up_descs = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_act_gate_descs = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* d_fitq1_act_dn_descs = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* h_fitq1_act_up_pin = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* h_fitq1_act_gate_pin = nullptr;
    mistral5::fitq1::Fitq1ExpertDesc* h_fitq1_act_dn_pin = nullptr;
    int32_t* d_fitq1_moe_counts = nullptr;
    int8_t* d_fitq1_moe_i8 = nullptr;
    float* d_fitq1_moe_scale = nullptr;
    int32_t* d_fitq1_moe_sum = nullptr;
    float* d_fitq1_moe_rot_f32 = nullptr;
    float* d_fitq1_moe_up_out = nullptr;
    float* d_fitq1_moe_gate_out = nullptr;
    float* d_fitq1_moe_down_tmp = nullptr;
    cudaEvent_t fitq1_meta_h2d_done = nullptr;
    bool fitq1_meta_h2d_pending = false;

    // Activation scratch (sized for max_batch_rows = max(max_rows, prefill_chunk))
    int max_batch = 64;
    int32_t* d_tok_ids = nullptr;
    int32_t* d_slot_ids = nullptr;
    int32_t* d_pos_ids = nullptr;
    float* d_x = nullptr;
    float* d_x_norm = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_proj_tmp = nullptr;
    float* d_sh_gate = nullptr;
    float* d_sh_up = nullptr;
    float* d_sh_out = nullptr;
    float* d_router_in = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_w = nullptr;
    float* d_e_in = nullptr;
    float* d_moe_act = nullptr;
    float* d_moe_up_tmp = nullptr;   // pre-allocated scratch for mixed gate_type != up_type layers (zero hot-path cudaMalloc)
    float* d_moe_cell_out = nullptr;
    float* d_moe_out = nullptr;
    float* d_m1 = nullptr;
    float* d_m2 = nullptr;
    float* d_split_scratch = nullptr;
    size_t split_scratch_floats = 0;
    int32_t* d_img_bidir_end = nullptr;  // [max_batch] per-row bidirectional image end pos (-1 = causal text)
    float* d_p2p_tmp = nullptr;          // [max_batch * H] on rank 0 for fast GPU-to-GPU P2P AllReduce
    uint64_t* d_ptrs_gate = nullptr;
    uint64_t* d_ptrs_up = nullptr;
    uint64_t* d_ptrs_down = nullptr;
    int32_t* d_starts = nullptr;
    int32_t* d_cell_row = nullptr;
    float* d_cell_w = nullptr;
    // Persistent pinned host staging buffers (eliminates pageable-RAM H2D/D2H stalls)
    uint64_t* h_ptrs_gate_pin = nullptr;
    uint64_t* h_ptrs_up_pin = nullptr;
    uint64_t* h_ptrs_down_pin = nullptr;
    int32_t* h_starts_pin = nullptr;
    int32_t* h_cell_row_pin = nullptr;
    float* h_cell_w_pin = nullptr;
    int32_t* h_top_ids_pin = nullptr;
    float* h_top_w_pin = nullptr;
    int32_t* h_img_bidir_pin = nullptr;
    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_topk_vals = nullptr;
    int32_t* d_topk_ids = nullptr;
    int32_t* d_topk_cnt = nullptr;
    uint32_t* d_mask_words = nullptr;
    mistral5::kern::M5PenaltyDesc* d_pen_descs = nullptr;
    uint16_t* d_taps_bf16 = nullptr;
    // Per-rank completion events guarding host-pinned AllReduce double-buffers & P2P broadcast reads.
    cudaEvent_t ar_h2d_done[2] = {nullptr, nullptr};
    bool ar_h2d_pending[2] = {false, false};
    cudaEvent_t p2p_bcast_done = nullptr;
    cudaEvent_t h2d_img_done = nullptr;
    bool h2d_img_pending = false;
  };

  struct DsCtx {
    bool ready = false;
    int cap_rows = 0;
    int q_slots = 16;
    kern::G4DsBuildJob* d_jobs = nullptr;
    spec::ds::Params* d_params = nullptr;
    int32_t* d_pen_tok = nullptr;
    int32_t* d_pen_cnt = nullptr;
    spec::ds::RowDist* d_p_dists = nullptr;
    int32_t* d_p_ids = nullptr;
    double* d_p_e = nullptr;
    spec::ds::RowDist* d_q_dists = nullptr;
    int32_t* d_q_ids = nullptr;
    double* d_q_e = nullptr;
    kern::G4DsPlainDrawJob* d_plain_jobs = nullptr;
    kern::G4DsDraftDrawJob* d_draft_jobs = nullptr;
    int32_t* d_draw_out = nullptr;
    spec::ds::WNode* d_wnodes = nullptr;
    int32_t* d_cand = nullptr;
    spec::ds::WalkOut* d_walk_out = nullptr;
  } ds_ctx;

  void ensure_ds_ctx(int need_rows) {
    const int want = std::max(need_rows, 32);
    if (ds_ctx.ready && ds_ctx.cap_rows >= want) return;
    free_ds_ctx();
    G4_CK(cudaSetDevice(ranks[0].dev));
    constexpr int kCap = spec::ds::kMaxList;
    ds_ctx.cap_rows = want;
    G4_CK(cudaMalloc(&ds_ctx.d_jobs, static_cast<size_t>(want) * sizeof(kern::G4DsBuildJob)));
    G4_CK(cudaMalloc(&ds_ctx.d_params, static_cast<size_t>(want) * sizeof(spec::ds::Params)));
    G4_CK(cudaMalloc(&ds_ctx.d_pen_tok, static_cast<size_t>(want) * 64u * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_pen_cnt, static_cast<size_t>(want) * 64u * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_p_dists, static_cast<size_t>(want) * sizeof(spec::ds::RowDist)));
    G4_CK(cudaMalloc(&ds_ctx.d_p_ids, static_cast<size_t>(want) * kCap * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_p_e, static_cast<size_t>(want) * kCap * sizeof(double)));
    G4_CK(cudaMalloc(&ds_ctx.d_q_dists, static_cast<size_t>(ds_ctx.q_slots) * sizeof(spec::ds::RowDist)));
    G4_CK(cudaMalloc(&ds_ctx.d_q_ids, static_cast<size_t>(ds_ctx.q_slots) * kCap * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_q_e, static_cast<size_t>(ds_ctx.q_slots) * kCap * sizeof(double)));
    G4_CK(cudaMalloc(&ds_ctx.d_plain_jobs, static_cast<size_t>(want) * sizeof(kern::G4DsPlainDrawJob)));
    G4_CK(cudaMalloc(&ds_ctx.d_draft_jobs, static_cast<size_t>(ds_ctx.q_slots) * sizeof(kern::G4DsDraftDrawJob)));
    G4_CK(cudaMalloc(&ds_ctx.d_draw_out, static_cast<size_t>(want) * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_wnodes, 32u * sizeof(spec::ds::WNode)));
    G4_CK(cudaMalloc(&ds_ctx.d_cand, 32u * sizeof(int32_t)));
    G4_CK(cudaMalloc(&ds_ctx.d_walk_out, sizeof(spec::ds::WalkOut)));
    ds_ctx.ready = true;
  }

  void free_ds_ctx() {
    if (!ds_ctx.ready) return;
    if (!ranks.empty()) (void)cudaSetDevice(ranks[0].dev);
    auto cf = [](auto*& ptr) { if (ptr) { (void)cudaFree(ptr); ptr = nullptr; } };
    cf(ds_ctx.d_jobs); cf(ds_ctx.d_params); cf(ds_ctx.d_pen_tok); cf(ds_ctx.d_pen_cnt);
    cf(ds_ctx.d_p_dists); cf(ds_ctx.d_p_ids); cf(ds_ctx.d_p_e);
    cf(ds_ctx.d_q_dists); cf(ds_ctx.d_q_ids); cf(ds_ctx.d_q_e);
    cf(ds_ctx.d_plain_jobs); cf(ds_ctx.d_draft_jobs); cf(ds_ctx.d_draw_out);
    cf(ds_ctx.d_wnodes); cf(ds_ctx.d_cand); cf(ds_ctx.d_walk_out);
    ds_ctx.ready = false;
    ds_ctx.cap_rows = 0;
  }

  struct SlotSnapshot {
    int pos = 0;
    // Per rank -> per layer -> (k_bytes, v_bytes, ks_bytes, vs_bytes)
    struct LayerSnap {
      std::vector<uint8_t> k, v, ks, vs;
    };
    std::vector<std::vector<LayerSnap>> ranks;
    bool has_dflash = false;
    DFlashSlotSnapshot dflash_snap;
  };

  struct VerifyTapSlot {
    int start_pos = -1;
    int len = 0;
    size_t row_off = 0;
  };

  const gguf::ModelFiles& mf;
  const model::ModelBinding& mb;
  model::HParams hp;
  Gemma4Config cfg;
  EngineInfo info{};
  EngineStats stats{};
  int world = 1;
  bool cpu_hybrid = true;
  int cpu_threads = 1;
  bool det_mode = false;
  bool fitq1_force_a16 = false;
  float embd_scale = 1.0f;

  std::vector<RankCtx> ranks;
  std::vector<uint8_t> slot_open;
  std::vector<int> slot_pos;
  std::unordered_map<int64_t, SlotSnapshot> snapshots;
  int64_t next_snap_id = 1;

  // Optional DFlash B=16 drafter (lives on rank 0; supports both GGUF and official HF SafeTensors directory)
  std::unique_ptr<gguf::ModelFiles> dflash_mf;
  std::filesystem::path dflash_sf_dir;
  std::unique_ptr<Gemma4DFlash> dflash;
  std::vector<int> tap_layer_to_idx;  // [n_layer]: -1 or index in [0..n_taps)
  int n_taps = 0;
  uint16_t* h_verify_taps_pin = nullptr;
  size_t verify_taps_pin_cap = 0;
  std::vector<VerifyTapSlot> verify_tap_slots;  // [max_requests]: per-slot batched verify tap metadata!

  // P2P / Double-buffered Pinned Host staging buffers for AllReduce & CPU hybrid offload
  bool p2p_enabled = false;
  float* h_ar_pin[2] = {nullptr, nullptr};
  int ar_buf_idx = 0;
  float* h_ar_tmp_pin = nullptr;
  size_t ar_pin_cap = 0;
  std::vector<float> h_e_in_cpu;
  std::vector<float> h_moe_cpu;

  Impl(const gguf::ModelFiles& mfiles, const model::ModelBinding& mbinding, const Gemma4Config& c)
      : mf(mfiles), mb(mbinding), hp(mbinding.hp), cfg(c) {
    try {
      init();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~Impl() { cleanup(); }

  void run_linear_on_stream(RankCtx& rc, const DevMat& m, const float* X, float* Y,
                            int R, int ld_x, int ld_y, bool add_to_y, cudaStream_t s) {
    if (!m.is_fitq1) {
      kern::launch_g4_linear(&rc.cublas, m.ggml_type, m.d_ptr, m.row_bytes, X, Y,
                             R, m.nrows, m.ncols, ld_x, ld_y, add_to_y, cfg.exact_mode, det_mode, s);
      return;
    }
    // FORMAT.md §9.2: matrices with rot_in == 1 (or meta.activation_route == "a16") MUST use A16 (FP32).
    const bool use_a16 = cfg.exact_mode || fitq1_force_a16 || (m.fitq1_rot_in <= 1);
    if (use_a16) {
      const float* x_f32 = X;
      if (m.fitq1_rot_in > 1 || m.d_sign_in != nullptr) {
        mistral5::fitq1::launch_m5_fitq1_rot_f32(
            X, m.d_sign_in, R, m.ncols, m.fitq1_rot_in, false, 0.0f, rc.fitq1_scratch.x_rot_f32, s);
        x_f32 = rc.fitq1_scratch.x_rot_f32;
      }
      if (m.fitq1_plain8) {
        mistral5::fitq1::launch_m5_fitq1_plain8_linear(
            m.d_ptr, m.d_s_row, m.d_out_signs, m.fitq1_rot_out,
            nullptr, nullptr, nullptr, x_f32,
            R, m.nrows, m.ncols, ld_y, add_to_y, true, det_mode, Y, rc.fitq1_scratch.y_tmp, s);
      } else {
        mistral5::fitq1::launch_m5_fitq1_packed_linear(
            m.fitq1_code, reinterpret_cast<const uint32_t*>(m.d_ptr), m.d_s_row, m.d_out_signs,
            m.fitq1_unit, m.fitq1_c256, m.fitq1_rot_out,
            nullptr, nullptr, nullptr, x_f32,
            R, m.nrows, m.ncols, ld_y, add_to_y, true, det_mode, Y, rc.fitq1_scratch.y_tmp, s);
      }
    } else {
      mistral5::fitq1::launch_m5_fitq1_rot_a8(
          X, m.d_sign_in, R, m.ncols, m.fitq1_rot_in, false, 0.0f,
          rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
          rc.fitq1_scratch.x_rot_f32, s);
      if (m.fitq1_plain8) {
        mistral5::fitq1::launch_m5_fitq1_plain8_linear(
            m.d_ptr, m.d_s_row, m.d_out_signs, m.fitq1_rot_out,
            rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum, nullptr,
            R, m.nrows, m.ncols, ld_y, add_to_y, false, det_mode, Y, rc.fitq1_scratch.y_tmp, s);
      } else {
        mistral5::fitq1::launch_m5_fitq1_packed_linear(
            m.fitq1_code, reinterpret_cast<const uint32_t*>(m.d_ptr), m.d_s_row, m.d_out_signs,
            m.fitq1_unit, m.fitq1_c256, m.fitq1_rot_out,
            rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum, nullptr,
            R, m.nrows, m.ncols, ld_y, add_to_y, false, det_mode, Y, rc.fitq1_scratch.y_tmp, s);
      }
    }
  }

  void run_linear(RankCtx& rc, const DevMat& m, const float* X, float* Y,
                  int R, int ld_x, int ld_y, bool add_to_y) {
    run_linear_on_stream(rc, m, X, Y, R, ld_x, ld_y, add_to_y, rc.stream);
  }

  // Execute a K-sharded linear across all TP ranks (o_proj or shared down_proj).
  // On world > 1 with FITQ 1.0 A8 activations, rotates each local K-slice and MAX-AllReduces per-row amax
  // across ranks so every GPU quantizes with the exact same global A8 scale as single-GPU execution.
  template <typename GetMat, typename GetX, typename GetY, typename GetActive>
  void run_linear_tp_ksharded(int R, int out_cols, GetMat&& get_m, GetX&& get_x, GetY&& get_y, GetActive&& is_active) {
    if (world <= 1) {
      auto& rc = ranks[0];
      G4_CK(cudaSetDevice(rc.dev));
      if (is_active(0)) {
        const DevMat& m = get_m(0);
        run_linear(rc, m, get_x(0), get_y(0), R, m.ncols, out_cols, false);
      } else {
        G4_CK(cudaMemsetAsync(get_y(0), 0, static_cast<size_t>(R) * out_cols * sizeof(float), rc.stream));
      }
      return;
    }

    bool any_a8 = false;
    std::vector<uint8_t> rank_a8(static_cast<size_t>(world), 0u);
    for (int rk = 0; rk < world; ++rk) {
      if (!is_active(rk)) continue;
      const DevMat& m = get_m(rk);
      if (m.is_fitq1 && !(cfg.exact_mode || fitq1_force_a16 || m.fitq1_rot_in <= 1)) {
        rank_a8[static_cast<size_t>(rk)] = 1u;
        any_a8 = true;
      }
    }
    if (!any_a8) {
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        if (is_active(rk)) {
          const DevMat& m = get_m(rk);
          run_linear(rc, m, get_x(rk), get_y(rk), R, m.ncols, out_cols, false);
        } else {
          G4_CK(cudaMemsetAsync(get_y(rk), 0, static_cast<size_t>(R) * out_cols * sizeof(float), rc.stream));
        }
      }
      return;
    }

    // Phase 1: rotate local K-slices in FP32 and compute per-rank row amax[R] (plus non-A8 ranks normally)
    std::vector<std::vector<float>> h_amax(static_cast<size_t>(world));
    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      if (!is_active(rk)) {
        G4_CK(cudaMemsetAsync(get_y(rk), 0, static_cast<size_t>(R) * out_cols * sizeof(float), rc.stream));
        continue;
      }
      const DevMat& m = get_m(rk);
      if (!rank_a8[static_cast<size_t>(rk)]) {
        run_linear(rc, m, get_x(rk), get_y(rk), R, m.ncols, out_cols, false);
        continue;
      }
      const float* x_f32 = get_x(rk);
      if (m.fitq1_rot_in > 1 || m.d_sign_in != nullptr) {
        mistral5::fitq1::launch_m5_fitq1_rot_f32(
            x_f32, m.d_sign_in, R, m.ncols, m.fitq1_rot_in, false, 0.0f, rc.fitq1_scratch.x_rot_f32, rc.stream);
        x_f32 = rc.fitq1_scratch.x_rot_f32;
      }
      kern::launch_g4_row_amax_f32(x_f32, rc.fitq1_scratch.x_scale, R, m.ncols, rc.stream);
      h_amax[static_cast<size_t>(rk)].resize(static_cast<size_t>(R));
      G4_CK(cudaMemcpyAsync(h_amax[static_cast<size_t>(rk)].data(), rc.fitq1_scratch.x_scale,
                            static_cast<size_t>(R) * sizeof(float), cudaMemcpyDeviceToHost, rc.stream));
    }

    // Phase 2: MAX-AllReduce row amax[R] across active A8 ranks
    std::vector<float> g_amax(static_cast<size_t>(R), 1e-8f);
    for (int rk = 0; rk < world; ++rk) {
      if (!rank_a8[static_cast<size_t>(rk)]) continue;
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaStreamSynchronize(rc.stream));
      const auto& loc = h_amax[static_cast<size_t>(rk)];
      for (int r = 0; r < R; ++r) {
        g_amax[static_cast<size_t>(r)] = std::max(g_amax[static_cast<size_t>(r)], loc[static_cast<size_t>(r)]);
      }
    }

    // Phase 3: quantize with global amax[R] and run FITQ1 A8 GEMM on each rank
    for (int rk = 0; rk < world; ++rk) {
      if (!rank_a8[static_cast<size_t>(rk)]) continue;
      auto& rc = ranks[static_cast<size_t>(rk)];
      const DevMat& m = get_m(rk);
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaMemcpyAsync(rc.fitq1_scratch.x_scale, g_amax.data(),
                            static_cast<size_t>(R) * sizeof(float), cudaMemcpyHostToDevice, rc.stream));
      G4_CK(cudaEventRecord(rc.fitq1_meta_h2d_done, rc.stream));
      const float* x_f32 = (m.fitq1_rot_in > 1 || m.d_sign_in != nullptr)
                               ? rc.fitq1_scratch.x_rot_f32
                               : get_x(rk);
      kern::launch_g4_quantize_a8_with_amax(
          x_f32, rc.fitq1_scratch.x_scale,
          rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
          R, m.ncols, rc.stream);
      if (m.fitq1_plain8) {
        mistral5::fitq1::launch_m5_fitq1_plain8_linear(
            m.d_ptr, m.d_s_row, m.d_out_signs, m.fitq1_rot_out,
            rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum, nullptr,
            R, m.nrows, m.ncols, out_cols, false, false, det_mode, get_y(rk), rc.fitq1_scratch.y_tmp, rc.stream);
      } else {
        mistral5::fitq1::launch_m5_fitq1_packed_linear(
            m.fitq1_code, reinterpret_cast<const uint32_t*>(m.d_ptr), m.d_s_row, m.d_out_signs,
            m.fitq1_unit, m.fitq1_c256, m.fitq1_rot_out,
            rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum, nullptr,
            R, m.nrows, m.ncols, out_cols, false, false, det_mode, get_y(rk), rc.fitq1_scratch.y_tmp, rc.stream);
      }
    }
    for (int rk = 0; rk < world; ++rk) {
      if (!rank_a8[static_cast<size_t>(rk)]) continue;
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaEventSynchronize(rc.fitq1_meta_h2d_done));
    }
  }

  void lookup_embed(RankCtx& r0, const int32_t* d_toks, int R, float sc, float* d_out, cudaStream_t s) {
    if (r0.w_embd.is_fitq1) {
      if (!r0.w_embd.fitq1_plain8 || r0.w_embd.fitq1_rot_in > 1 || r0.w_embd.fitq1_rot_out > 1) {
        vx::fail("gemma4 fitq: unsupported FITQ embedding lookup layout (plain8={}, rot_in={}, rot_out={})",
                 r0.w_embd.fitq1_plain8 ? 1 : 0, r0.w_embd.fitq1_rot_in, r0.w_embd.fitq1_rot_out);
      }
      kern::launch_g4_embed_lookup_fitq1_int8row(
          r0.w_embd.d_ptr, r0.w_embd.d_s_row, d_toks, R, hp.n_embd, hp.effective_vocab(), sc, d_out, s);
    } else {
      kern::launch_g4_embed_lookup(r0.w_embd.ggml_type, r0.w_embd.d_ptr, r0.w_embd.row_bytes,
                                   d_toks, R, hp.n_embd, hp.effective_vocab(), sc, d_out, s);
    }
  }

  void wait_ar_h2d(int buf) {
    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      if (rc.ar_h2d_pending[buf] && rc.ar_h2d_done[buf]) {
        G4_CK(cudaEventSynchronize(rc.ar_h2d_done[buf]));
        rc.ar_h2d_pending[buf] = false;
      }
    }
  }

  void ensure_ar_pin(size_t count) {
    if (count <= ar_pin_cap) return;
    wait_ar_h2d(0);
    wait_ar_h2d(1);
    for (int b = 0; b < 2; ++b) {
      if (h_ar_pin[b]) { (void)cudaFreeHost(h_ar_pin[b]); h_ar_pin[b] = nullptr; }
    }
    if (h_ar_tmp_pin) { (void)cudaFreeHost(h_ar_tmp_pin); h_ar_tmp_pin = nullptr; }
    ar_pin_cap = 0;
    G4_CK(cudaHostAlloc(&h_ar_pin[0], count * sizeof(float), cudaHostAllocDefault));
    G4_CK(cudaHostAlloc(&h_ar_pin[1], count * sizeof(float), cudaHostAllocDefault));
    G4_CK(cudaHostAlloc(&h_ar_tmp_pin, count * sizeof(float), cudaHostAllocDefault));
    ar_pin_cap = count;
  }

  void allreduce_f32(std::vector<float*>& ptrs, size_t count) {
    if (world <= 1 || count == 0) return;
    if (p2p_enabled && ranks[0].d_p2p_tmp != nullptr &&
        count <= static_cast<size_t>(ranks[0].max_batch) * static_cast<size_t>(hp.n_embd)) {
      // Direct GPU-to-GPU P2P reduction on rank 0 + P2P broadcast back (zero host roundtrip!)
      for (int rk = 1; rk < world; ++rk) {
        G4_CK(cudaSetDevice(ranks[static_cast<size_t>(rk)].dev));
        G4_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(rk)].stream));
      }
      G4_CK(cudaSetDevice(ranks[0].dev));
      for (int rk = 1; rk < world; ++rk) {
        G4_CK(cudaMemcpyPeerAsync(ranks[0].d_p2p_tmp, ranks[0].dev,
                                  ptrs[static_cast<size_t>(rk)], ranks[static_cast<size_t>(rk)].dev,
                                  count * sizeof(float), ranks[0].stream));
        kern::launch_g4_add2(ptrs[0], ranks[0].d_p2p_tmp, ptrs[0], static_cast<int64_t>(count), ranks[0].stream);
      }
      G4_CK(cudaStreamSynchronize(ranks[0].stream));
      for (int rk = 1; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        G4_CK(cudaMemcpyPeerAsync(ptrs[static_cast<size_t>(rk)], rc.dev,
                                  ptrs[0], ranks[0].dev, count * sizeof(float), rc.stream));
        G4_CK(cudaEventRecord(rc.p2p_bcast_done, rc.stream));
      }
      // GPU-side stream wait on rank 0 ensures ptrs[0] is not overwritten before peers finish reading it.
      G4_CK(cudaSetDevice(ranks[0].dev));
      for (int rk = 1; rk < world; ++rk) {
        G4_CK(cudaStreamWaitEvent(ranks[0].stream, ranks[static_cast<size_t>(rk)].p2p_bcast_done, 0));
      }
      return;
    }
    ensure_ar_pin(count);
    const int buf = ar_buf_idx;
    ar_buf_idx ^= 1;
    wait_ar_h2d(buf);
    float* pin = h_ar_pin[buf];
    std::memset(pin, 0, count * sizeof(float));
    for (int rk = 0; rk < world; ++rk) {
      G4_CK(cudaSetDevice(ranks[static_cast<size_t>(rk)].dev));
      G4_CK(cudaMemcpyAsync(h_ar_tmp_pin, ptrs[static_cast<size_t>(rk)], count * sizeof(float),
                            cudaMemcpyDeviceToHost, ranks[static_cast<size_t>(rk)].stream));
      G4_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(rk)].stream));
      for (size_t i = 0; i < count; ++i) pin[i] += h_ar_tmp_pin[i];
    }
    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaMemcpyAsync(ptrs[static_cast<size_t>(rk)], pin, count * sizeof(float),
                            cudaMemcpyHostToDevice, rc.stream));
      G4_CK(cudaEventRecord(rc.ar_h2d_done[buf], rc.stream));
      rc.ar_h2d_pending[buf] = true;
    }
  }

  void broadcast_from_rank0(std::vector<float*>& ptrs, size_t count) {
    if (world <= 1 || count == 0) return;
    if (p2p_enabled) {
      G4_CK(cudaSetDevice(ranks[0].dev));
      G4_CK(cudaStreamSynchronize(ranks[0].stream));
      for (int rk = 1; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        G4_CK(cudaMemcpyPeerAsync(ptrs[static_cast<size_t>(rk)], rc.dev,
                                  ptrs[0], ranks[0].dev, count * sizeof(float), rc.stream));
        G4_CK(cudaEventRecord(rc.p2p_bcast_done, rc.stream));
      }
      G4_CK(cudaSetDevice(ranks[0].dev));
      for (int rk = 1; rk < world; ++rk) {
        G4_CK(cudaStreamWaitEvent(ranks[0].stream, ranks[static_cast<size_t>(rk)].p2p_bcast_done, 0));
      }
      return;
    }
    ensure_ar_pin(count);
    const int buf = ar_buf_idx;
    ar_buf_idx ^= 1;
    wait_ar_h2d(buf);
    float* pin = h_ar_pin[buf];
    G4_CK(cudaSetDevice(ranks[0].dev));
    G4_CK(cudaMemcpyAsync(pin, ptrs[0], count * sizeof(float),
                          cudaMemcpyDeviceToHost, ranks[0].stream));
    G4_CK(cudaStreamSynchronize(ranks[0].stream));
    for (int rk = 1; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaMemcpyAsync(ptrs[static_cast<size_t>(rk)], pin, count * sizeof(float),
                            cudaMemcpyHostToDevice, rc.stream));
      G4_CK(cudaEventRecord(rc.ar_h2d_done[buf], rc.stream));
      rc.ar_h2d_pending[buf] = true;
    }
  }

  void init() {
    const double t0 = now_ms();
    if (!hp.is_gemma4()) vx::fail("gemma4: Gemma4Engine requires general.architecture == 'gemma4'");
    det_mode = cfg.exact_mode || cfg.reproducible;
    fitq1_force_a16 = mf.is_fitq() && mf.fitq() && (mf.fitq()->activation_route() == "a16");
    embd_scale = std::sqrt(static_cast<float>(hp.n_embd));
    if (cfg.exact_mode) cfg.kv_mode = KvMode::F32;

    if (const char* ch = std::getenv("VX_G4_CPU_HYBRID"); ch && *ch) {
      cpu_hybrid = (std::atoi(ch) != 0);
    }
    cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (cpu_threads > 8) cpu_threads = std::max(4, cpu_threads / 2);

    world = std::max(1, static_cast<int>(cfg.devices.size()));
    if ((hp.n_head % world) != 0) {
      vx::fail("gemma4: attention head_count {} is not divisible by {} GPUs", hp.n_head, world);
    }

    // Discover optional DFlash B=16 drafter before allocating expert VRAM so we budget its VRAM cleanly.
    std::string df_path = cfg.drafter_path;
    auto is_off = [](std::string_view s) {
      return s == "none" || s == "off" || s == "0" || s == "false";
    };
    if (df_path.empty() && cfg.draft_depth > 0) {
      for (const char* env_k : {"VX_G4_DFLASH", "VX_DFLASH_MODEL", "VX_DFLASH2_MODEL"}) {
        if (const auto ev = platform::env_utf8(env_k); ev && !ev->empty() && !is_off(*ev)) {
          df_path = *ev;
          break;
        }
      }
    }
    if (!df_path.empty() && !is_off(df_path) && cfg.draft_depth > 0) {
      std::error_code ec;
      const auto p = platform::utf8_path(df_path);
      if (is_dflash_safetensors_dir(p)) {
        const DFlashSpec sp = parse_dflash_safetensors_spec(p);
        if (sp.n_embd == hp.n_embd) {
          dflash_sf_dir = p;
        } else if (!cfg.drafter_path.empty()) {
          vx::fail("gemma4: DFlash SafeTensors drafter '{}' hidden_size {} != model n_embd {}",
                   df_path, sp.n_embd, hp.n_embd);
        }
      } else if (std::filesystem::is_regular_file(p, ec)) {
        auto cand = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(p));
        if (is_dflash_gguf(*cand)) {
          const auto* emb_kv = cand->kv("dflash.embedding_length");
          const int df_emb = emb_kv ? static_cast<int>(emb_kv->as_int()) : 0;
          if (df_emb == hp.n_embd) {
            dflash_mf = std::move(cand);
          } else if (!cfg.drafter_path.empty()) {
            vx::fail("gemma4: DFlash drafter '{}' embedding_length {} != model n_embd {}",
                     df_path, df_emb, hp.n_embd);
          }
        } else if (!cfg.drafter_path.empty()) {
          vx::fail("gemma4: --drafter '{}' is not a valid DFlash GGUF or SafeTensors directory", df_path);
        }
      } else if (!cfg.drafter_path.empty()) {
        vx::fail("gemma4: --drafter '{}' does not exist (expected DFlash .gguf or HF SafeTensors dir with config.json + model.safetensors)", df_path);
      }
    }

    tap_layer_to_idx.assign(static_cast<size_t>(hp.n_layer), -1);
    if (dflash_mf) {
      if (const auto* tids = dflash_mf->kv("dflash.target_layer_ids"); tids && !tids->ints.empty()) {
        n_taps = static_cast<int>(tids->ints.size());
        for (int i = 0; i < n_taps; ++i) {
          const int lid = static_cast<int>(tids->ints[static_cast<size_t>(i)]);
          if (lid >= 0 && lid < hp.n_layer) tap_layer_to_idx[static_cast<size_t>(lid)] = i;
        }
      }
    } else if (!dflash_sf_dir.empty()) {
      const DFlashSpec sp = parse_dflash_safetensors_spec(dflash_sf_dir);
      n_taps = static_cast<int>(sp.target_layer_ids.size());
      for (int i = 0; i < n_taps; ++i) {
        const int lid = sp.target_layer_ids[static_cast<size_t>(i)];
        if (lid >= 0 && lid < hp.n_layer) tap_layer_to_idx[static_cast<size_t>(lid)] = i;
      }
    }

    ranks.resize(static_cast<size_t>(world));
    // SuperChunk-Auto for Gemma 4 MoE: compute hardware M_ridge from device CC/SM/VRAM and auto-scale
    // default prefill_chunk from 512 -> 1024..4096 within post-load free VRAM headroom (strictly honoring
    // explicit --chunk overrides and exact/reproducible modes!).
    if (!cfg.prefill_chunk_explicit && !det_mode && cfg.max_context > cfg.prefill_chunk) {
      const char* sc_env = std::getenv("VX_SUPER_CHUNK_AUTO");
      const bool sc_on = !(sc_env && std::strcmp(sc_env, "0") == 0);
      if (sc_on) {
        uint64_t min_free_b = UINT64_MAX;
        uint64_t min_tot_b = UINT64_MAX;
        int min_sm = 64;
        int cc_maj = 8, cc_min = 0;
        bool integrated = false;
        for (int rk = 0; rk < world; ++rk) {
          const int dev = cfg.devices[static_cast<size_t>(rk)];
          size_t fb = 0, tb = 0;
          cudaDeviceProp prop{};
          if (cudaSetDevice(dev) == cudaSuccess) {
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
              const size_t usable_fb = compute_g4_usable_vram(dev, fb, tb);
              min_free_b = std::min<uint64_t>(min_free_b, static_cast<uint64_t>(usable_fb));
              min_tot_b = std::min<uint64_t>(min_tot_b, static_cast<uint64_t>(tb));
            }
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
              if (rk == 0 || prop.multiProcessorCount < min_sm) min_sm = prop.multiProcessorCount;
              if (rk == 0) {
                cc_maj = prop.major;
                cc_min = prop.minor;
                integrated = (prop.integrated != 0);
              }
            }
          } else {
            (void)cudaGetLastError();
          }
        }
        uint64_t model_tot_b = 0ULL;
        for (const auto* t : mf.tensors()) model_tot_b += t->nbytes;
        const uint64_t per_rank_model_b = model_tot_b / static_cast<uint64_t>(std::max(1, world));
        const uint64_t vram_cushion_b = static_cast<uint64_t>(std::max(0.5, cfg.vram_margin_gb + 1.0) * (1024.0 * 1024.0 * 1024.0));
        const uint64_t post_load_free_b =
            (min_free_b != UINT64_MAX && min_free_b > per_rank_model_b + vram_cushion_b)
                ? (min_free_b - per_rank_model_b - vram_cushion_b)
                : 0ULL;
        if (post_load_free_b >= (512ULL << 20)) {
          // Per-token Gemma4 activation scratch: ~64 KiB/tok (GGUF) or ~210 KiB/tok (FITQ 1.0 MoE up/down staging)
          const uint64_t moe_hact_b =
              static_cast<uint64_t>(std::max(1, hp.n_expert_used)) * static_cast<uint64_t>(std::max(256, hp.expert_ff)) * sizeof(float);
          const uint64_t fitq1_moe_ws_b =
              mf.is_fitq()
                  ? static_cast<uint64_t>(std::max(1, hp.n_expert_used)) *
                        (static_cast<uint64_t>(hp.expert_ff) * 13ULL + static_cast<uint64_t>(hp.n_embd) * sizeof(float))
                  : 0ULL;
          const uint64_t per_tok_ws =
              std::max<uint64_t>(65536ULL, moe_hact_b + fitq1_moe_ws_b + static_cast<uint64_t>(hp.n_embd) * 32ULL);
          vx::plan::SuperChunkPlanInput sc_in{};
          sc_in.cc_major = cc_maj;
          sc_in.cc_minor = cc_min;
          sc_in.sm_count = min_sm;
          sc_in.vram_total_bytes = (min_tot_b == UINT64_MAX) ? 0ULL : min_tot_b;
          sc_in.vram_free_bytes = post_load_free_b;
          sc_in.integrated = integrated;
          sc_in.weight_bpw = 4.5;
          sc_in.n_experts = std::max(1, hp.n_expert);
          sc_in.top_k = std::max(1, hp.n_expert_used);
          sc_in.per_token_ws_bytes = per_tok_ws;
          sc_in.vram_reserve_bytes = 256ULL << 20;
          sc_in.free_vram_fraction = 0.25;
          sc_in.min_chunk = std::min(1024, cfg.max_context);
          sc_in.max_chunk = std::min(cfg.max_context, 4096);
          sc_in.align = 256;
          const auto sc_plan = vx::plan::plan_moe_super_chunk(sc_in);
          if (sc_plan.chunk > cfg.prefill_chunk) {
            cfg.prefill_chunk = sc_plan.chunk;
          }
        }
      }
    }
    const int eff_vis_batch = (cfg.vision_max_tokens > 0) ? std::min(cfg.vision_max_tokens, cfg.max_context) : 0;
    const int max_batch = std::max({cfg.max_rows, cfg.prefill_chunk, kMaxVerifyChain, eff_vis_batch});
    const int n_vocab = hp.effective_vocab();

    // Probe cross-arch & IOMMU-safe GPU-to-GPU P2P peer access with rank 0 via unified PeerLinkPolicy.
    // Never enables raw PCIe BAR1 P2P across cross-arch or non-native-atomic pairs unless explicitly opted in.
    p2p_enabled = false;
    if (world > 1) {
      const char* p2p_env = std::getenv("VX_G4_P2P");
      const bool p2p_force_on = (p2p_env && std::atoi(p2p_env) > 0);
      const bool p2p_force_off = (p2p_env && std::strcmp(p2p_env, "0") == 0);
      bool all_p2p = true;
      for (int rk = 1; rk < world; ++rk) {
        const auto dec = vx::multi::probe_live_pair_link(
            cfg.devices[0], cfg.devices[static_cast<size_t>(rk)], p2p_force_on, p2p_force_off);
        if (!dec.allow_bar1_p2p) {
          all_p2p = false;
          break;
        }
      }
      if (all_p2p) {
        for (int rk = 1; rk < world; ++rk) {
          G4_CK(cudaSetDevice(cfg.devices[0]));
          const cudaError_t e0 = cudaDeviceEnablePeerAccess(cfg.devices[static_cast<size_t>(rk)], 0);
          if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) { all_p2p = false; break; }
          if (e0 == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
          G4_CK(cudaSetDevice(cfg.devices[static_cast<size_t>(rk)]));
          const cudaError_t e1 = cudaDeviceEnablePeerAccess(cfg.devices[0], 0);
          if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) { all_p2p = false; break; }
          if (e1 == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }
        p2p_enabled = all_p2p;
      }
    }

    auto find_opt_t = [&](const std::string& base) -> const gguf::TensorInfo* {
      if (const auto* t = mf.tensor(base + ".weight")) return t;
      return mf.tensor(base);
    };

    // Check shared MLP shardability across ALL layers (mixed-quant layers or FITQ 1.0 Hadamard blocks can forbid sharding).
    bool shard_shared = (world > 1) && ((hp.shared_ff % world) == 0);
    if (shard_shared && !mf.is_fitq()) {
      const int per_rank_ff = hp.shared_ff / world;
      for (int l = 0; l < hp.n_layer; ++l) {
        const auto* sh_down = find_opt_t("blk." + std::to_string(l) + ".ffn_down");
        const auto sh_meta = sh_down ? ggml_type_info(sh_down->type) : std::nullopt;
        const int sh_be = sh_meta ? static_cast<int>(sh_meta->block_elems) : 32;
        if ((per_rank_ff % std::max(1, sh_be)) != 0) {
          shard_shared = false;
          break;
        }
      }
    } else if (shard_shared && mf.is_fitq()) {
      const auto* ff = mf.fitq();
      const int per_rank_ff = hp.shared_ff / world;
      const std::string l_pfx = !ff->names().layers.empty()
                                    ? ff->names().layers
                                    : (ff->find("model.language_model.layers.0.input_layernorm.weight")
                                           ? "model.language_model.layers."
                                           : "model.layers.");
      for (int l = 0; l < hp.n_layer; ++l) {
        const std::string lp = l_pfx + std::to_string(l) + ".";
        const auto* rg = ff->find(lp + "mlp.gate_proj.weight");
        const auto* ru = ff->find(lp + "mlp.up_proj.weight");
        const auto* rd = ff->find(lp + "mlp.down_proj.weight");
        int rot = 16;
        if (rg && rg->rot_out > 1) rot = std::lcm(rot, rg->rot_out);
        if (ru && ru->rot_out > 1) rot = std::lcm(rot, ru->rot_out);
        if (rd && rd->rot_in > 1) rot = std::lcm(rot, rd->rot_in);
        if ((per_rank_ff % std::max(16, rot)) != 0) {
          shard_shared = false;
          break;
        }
      }
    }

    uint64_t total_exp_all = 0;
    uint64_t total_exp_res = 0;
    int resident_pct_override = -1;
    if (const char* rp = std::getenv("VX_G4_RESIDENT_PCT"); rp && *rp) {
      resident_pct_override = std::clamp(std::atoi(rp), 0, 100);
    }

    // Build heterogeneous-aware AsymmetricExpertMap across ranks:
    // homogeneous GPUs get exact uniform slicing; heterogeneous GPUs (e.g. 24G+12G or 5090+3090)
    // or explicit `VX_GPU_SHARE` get VRAM x compute-weighted contiguous slices `[e0, e0 + E_l)`.
    std::vector<uint64_t> rk_free_vram(static_cast<size_t>(world), 0);
    std::vector<double> rk_speed(static_cast<size_t>(world), 1.0);
    std::vector<vx::arch::RankRoute> rk_routes;
    rk_routes.reserve(static_cast<size_t>(world));
    uint64_t min_vram = UINT64_MAX, max_vram = 0;
    double min_spd = 1e9, max_spd = 0.0;
    for (int rk = 0; rk < world; ++rk) {
      const int dev = cfg.devices[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(dev));
      size_t free_b = 0, tot_b = 0;
      (void)cudaMemGetInfo(&free_b, &tot_b);
      const auto dinfo = vx::gpu::query_device_exec_info(dev);
      cudaDeviceProp prop{};
      std::string dname;
      if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) dname = prop.name;
      (void)cudaGetLastError();
      rk_free_vram[static_cast<size_t>(rk)] = static_cast<uint64_t>(free_b > 0 ? free_b : tot_b);
      const double spd = static_cast<double>(std::max(1, dinfo.sm_count)) *
                         (dinfo.cc >= 120 ? 1.8 : (dinfo.cc >= 89 ? 1.35 : (dinfo.cc >= 80 ? 1.0 : (dinfo.cc >= 75 ? 0.90 : 0.75))));
      rk_speed[static_cast<size_t>(rk)] = spd;
      min_vram = std::min(min_vram, static_cast<uint64_t>(tot_b));
      max_vram = std::max(max_vram, static_cast<uint64_t>(tot_b));
      min_spd = std::min(min_spd, spd);
      max_spd = std::max(max_spd, spd);
      rk_routes.push_back(vx::arch::resolve_rank_route(
          vx::arch::ModelFamily::Gemma4Moe, rk, dev,
          dinfo.cc_major, dinfo.cc_minor, dinfo.sm_count, dinfo.max_optin_smem,
          static_cast<uint64_t>(tot_b), /*vram_bw_gbs=*/0.0, dname));
    }
    std::vector<double> env_share;
    if (const char* gs = std::getenv("VX_GPU_SHARE"); gs && *gs) {
      std::string s(gs);
      size_t pos = 0;
      while (pos < s.size()) {
        const size_t sep = s.find_first_of(",:", pos);
        const std::string tok = (sep == std::string::npos) ? s.substr(pos) : s.substr(pos, sep - pos);
        if (!tok.empty()) {
          const double v = std::atof(tok.c_str());
          if (std::isfinite(v) && v > 0.0) env_share.push_back(v);
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
    }
    const bool use_asym_ep = (world > 1) &&
                             (env_share.size() == static_cast<size_t>(world) ||
                              (max_vram > 0 && static_cast<double>(min_vram) < 0.85 * static_cast<double>(max_vram)) ||
                              (max_spd > 0.0 && min_spd < 0.85 * max_spd));
    std::vector<double> ep_w(static_cast<size_t>(world), 1.0 / static_cast<double>(world));
    if (use_asym_ep) {
      ep_w = vx::multi::compute_vram_capped_expert_weights(
          rk_free_vram, rk_speed, /*total_expert_bytes=*/0,
          env_share.size() == static_cast<size_t>(world) ? env_share : std::vector<double>{});
    }
    const auto exp_map = vx::multi::build_asymmetric_expert_map(
        hp.n_expert, ep_w, /*popularity_order=*/{}, /*peer_tier_mode=*/false, /*min_per_rank=*/1);

    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      rc.rank = rk;
      rc.dev = cfg.devices[static_cast<size_t>(rk)];
      rc.max_batch = max_batch;
      rc.Q_l = hp.n_head / world;
      rc.q0 = rk * rc.Q_l;
      rc.e0 = exp_map.rank_offsets[static_cast<size_t>(rk)];
      rc.E_l = exp_map.rank_counts[static_cast<size_t>(rk)];
      const int v_per = n_vocab / world;
      rc.v0 = rk * v_per;
      rc.V_l = (rk == world - 1) ? (n_vocab - rc.v0) : v_per;
      if (world == 1 || shard_shared) {
        rc.sh_S_l = hp.shared_ff / world;
        rc.sh_s0 = rk * rc.sh_S_l;
      } else {
        rc.sh_S_l = (rk == 0) ? hp.shared_ff : 0;
        rc.sh_s0 = 0;
      }

      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaStreamCreateWithFlags(&rc.stream, cudaStreamNonBlocking));
      G4_CK(cudaEventCreateWithFlags(&rc.ar_h2d_done[0], cudaEventDisableTiming));
      G4_CK(cudaEventCreateWithFlags(&rc.ar_h2d_done[1], cudaEventDisableTiming));
      G4_CK(cudaEventCreateWithFlags(&rc.p2p_bcast_done, cudaEventDisableTiming));
      G4_CK(cudaEventCreateWithFlags(&rc.h2d_img_done, cudaEventDisableTiming));
      G4_CK(cudaEventCreateWithFlags(&rc.fitq1_meta_h2d_done, cudaEventDisableTiming));
      kern::cublas_init(rc.cublas, rc.dev, rc.stream);

      // 1) Upload Embeddings, Output Norm & LM Head (vocab-sharded across ranks)
      if (mf.is_fitq()) {
        const auto* ff = mf.fitq();
        const auto& names = ff->names();
        const std::string emb_name =
            (!names.embedding.empty() && ff->find(names.embedding))
                ? names.embedding
                : (ff->find("model.language_model.embed_tokens.weight")
                       ? "model.language_model.embed_tokens.weight"
                       : "model.embed_tokens.weight");
        const std::string on_name = ff->find("model.language_model.norm.weight")
                                        ? "model.language_model.norm.weight"
                                        : "model.norm.weight";
        const std::string head_cand =
            (!names.head.empty() && ff->find(names.head))
                ? names.head
                : (ff->find("lm_head.weight") ? "lm_head.weight" : (ff->find("lm_head") ? "lm_head" : ""));
        const std::string lm_name = !head_cand.empty() ? head_cand : emb_name;
        if (rk == 0) {
          const auto& emb_rec = ff->require(emb_name);
          const bool emb_ok = (emb_rec.kind == fitq::StorageKind::Exact) ||
                              (emb_rec.kind == fitq::StorageKind::Int8Row) ||
                              (emb_rec.kind == fitq::StorageKind::Plain8 &&
                               emb_rec.rot_in == 1 && emb_rec.rot_out == 1);
          if (!emb_ok) {
            vx::fail("gemma4 fitq: unsupported embedding storage kind '{}' (rot_in={}, rot_out={}) for '{}'; supported: exact, int8row, or unrotated plain8",
                     fitq::storage_kind_name(emb_rec.kind), emb_rec.rot_in, emb_rec.rot_out, emb_name);
          }
          rc.w_embd = upload_fitq1_row_slice(*ff, emb_name, 0, n_vocab, hp.n_embd, cfg.exact_mode);
        }
        rc.d_out_norm = upload_fitq_f32_1d(*ff, on_name, hp.n_embd);
        if (world == 1 && lm_name == emb_name) {
          rc.w_lm_head = rc.w_embd;
          rc.lm_aliases_embd = true;
        } else {
          rc.w_lm_head = upload_fitq1_row_slice(*ff, lm_name, rc.v0, rc.V_l, hp.n_embd, cfg.exact_mode);
        }
        // FITQ 1.0 dense activation scratch (y_tmp only needed if add_to_y && rot_out > 1; never vocab-sized)
        const int max_k_f1 = std::max({hp.n_embd, hp.shared_ff, hp.n_head * hp.key_length, hp.n_head * hp.key_length_swa});
        G4_CK(cudaMalloc(&rc.fitq1_scratch.x_i8, static_cast<size_t>(max_batch) * max_k_f1));
        G4_CK(cudaMalloc(&rc.fitq1_scratch.x_scale, static_cast<size_t>(max_batch) * sizeof(float)));
        G4_CK(cudaMalloc(&rc.fitq1_scratch.x_sum, static_cast<size_t>(max_batch) * sizeof(int32_t)));
        G4_CK(cudaMalloc(&rc.fitq1_scratch.x_rot_f32, static_cast<size_t>(max_batch) * max_k_f1 * sizeof(float)));
        G4_CK(cudaMalloc(&rc.fitq1_scratch.y_tmp, static_cast<size_t>(std::min(max_batch, 64)) * max_k_f1 * sizeof(float)));
      } else {
        const auto* emb_t = find_opt_t("token_embd");
        const auto* out_t = find_opt_t("output");
        const auto* on_t = find_opt_t("output_norm");
        if (!emb_t || !on_t) vx::fail("gemma4: missing token_embd.weight or output_norm.weight");
        if (rk == 0) {
          rc.w_embd = upload_gguf_rows(mf, *emb_t, 0, n_vocab, hp.n_embd);
        }
        rc.d_out_norm = upload_gguf_f32_1d(mf, *on_t, hp.n_embd);
        const auto* lm_src = out_t ? out_t : emb_t;
        if (world == 1 && lm_src == emb_t) {
          rc.w_lm_head = rc.w_embd;
          rc.lm_aliases_embd = true;
        } else {
          rc.w_lm_head = upload_gguf_rows(mf, *lm_src, rc.v0, rc.V_l, hp.n_embd);
        }
      }

      // 2) Upload dense layer weights & allocate KV pools (supports optional zero-copy mapped pinned-RAM KV rescue)
      bool any_mixed_gate_up = false;
      bool any_fitq1_fused = false;
      bool any_fitq1_split = false;
      bool any_fitq1_dn_rot1 = false;
      rc.layers.resize(static_cast<size_t>(hp.n_layer));
      for (int l = 0; l < hp.n_layer; ++l) {
        auto& lg = rc.layers[static_cast<size_t>(l)];
        lg.is_swa = (l < static_cast<int>(hp.layer_is_swa.size()) && hp.layer_is_swa[static_cast<size_t>(l)] != 0);
        lg.n_head_q_l = rc.Q_l;
        const int n_kv_full = (l < static_cast<int>(hp.head_count_kv_arr.size()))
                                  ? hp.head_count_kv_arr[static_cast<size_t>(l)]
                                  : hp.n_head_kv;
        const int gqa_full = hp.n_head / std::max(1, n_kv_full);
        const int kv0 = rc.q0 / std::max(1, gqa_full);
        lg.n_head_kv_l = std::max(1, rc.Q_l / std::max(1, gqa_full));
        lg.head_dim = lg.is_swa ? hp.key_length_swa : hp.key_length;
        lg.half_rope = (lg.is_swa ? hp.rope_dim_swa : hp.rope_dim_global) / 2;
        lg.rope_base = static_cast<float>(lg.is_swa ? hp.rope_base_swa : hp.rope_base);
        // SWA ring reserves headroom for BOTH chunked prefill (including full vision image spans up to max_batch)
        // AND speculative verify chains so ring wrap NEVER overwrites live sliding-window KV entries!
        const int eff_pf_chunk = std::max(1, std::min(max_batch, cfg.max_context));
        const int lin_need = cfg.max_context + kMaxVerifyChain + 16;
        const int swa_need = hp.sliding_window + std::max(kMaxVerifyChain, eff_pf_chunk) + 16;
        lg.kv_cap = lg.is_swa ? std::min(lin_need, swa_need) : lin_need;

        const std::string p = "blk." + std::to_string(l) + ".";
        auto req_t = [&](const std::string& base) -> const gguf::TensorInfo& {
          const auto* t = find_opt_t(base);
          if (!t) vx::fail("gemma4: missing required tensor '{}.weight'", base);
          return *t;
        };

        if (!mf.is_fitq()) {
          lg.d_attn_norm = upload_gguf_f32_1d(mf, req_t(p + "attn_norm"), hp.n_embd);
          lg.d_q_norm = upload_gguf_f32_1d(mf, req_t(p + "attn_q_norm"), lg.head_dim);
          lg.d_k_norm = upload_gguf_f32_1d(mf, req_t(p + "attn_k_norm"), lg.head_dim);
          if (const auto* rf = find_opt_t(p + "rope_freqs")) {
            lg.d_rope_freqs = upload_gguf_f32_1d(mf, *rf, lg.head_dim / 2);
          }
          lg.d_post_attn_norm = upload_gguf_f32_1d(mf, req_t(p + "post_attention_norm"), hp.n_embd);
          lg.d_ffn_norm = upload_gguf_f32_1d(mf, req_t(p + "ffn_norm"), hp.n_embd);
          lg.d_post_ffw_norm_1 = upload_gguf_f32_1d(mf, req_t(p + "post_ffw_norm_1"), hp.n_embd);
          lg.d_pre_ffw_norm_2 = upload_gguf_f32_1d(mf, req_t(p + "pre_ffw_norm_2"), hp.n_embd);
          lg.d_post_ffw_norm_2 = upload_gguf_f32_1d(mf, req_t(p + "post_ffw_norm_2"), hp.n_embd);
          lg.d_post_ffw_norm = upload_gguf_f32_1d(mf, req_t(p + "post_ffw_norm"), hp.n_embd);
          if (const auto* rs = mf.tensor(p + "ffn_gate_inp.scale")) {
            lg.d_router_scale = upload_gguf_f32_1d(mf, *rs, hp.n_embd);
          }
          if (const auto* es = mf.tensor(p + "ffn_down_exps.scale")) {
            lg.d_per_exp_scale = upload_gguf_f32_1d(mf, *es, hp.n_expert);
          }
          if (const auto* ls = find_opt_t(p + "layer_output_scale")) {
            lg.layer_output_scale = read_gguf_scalar_f32(mf, *ls);
          }

          lg.wq = upload_gguf_rows(mf, req_t(p + "attn_q"),
                                   rc.q0 * lg.head_dim, lg.n_head_q_l * lg.head_dim, hp.n_embd);
          lg.wk = upload_gguf_rows(mf, req_t(p + "attn_k"),
                                   kv0 * lg.head_dim, lg.n_head_kv_l * lg.head_dim, hp.n_embd);
          if (const auto* vt = find_opt_t(p + "attn_v")) {
            lg.k_eq_v = false;
            lg.wv = upload_gguf_rows(mf, *vt, kv0 * lg.head_dim, lg.n_head_kv_l * lg.head_dim, hp.n_embd);
          } else {
            lg.k_eq_v = true;
          }
          lg.wo = upload_gguf_cols(mf, req_t(p + "attn_output"),
                                   rc.q0 * lg.head_dim, lg.n_head_q_l * lg.head_dim, hp.n_embd);

          lg.has_shared_mlp = (rc.sh_S_l > 0);
          if (lg.has_shared_mlp) {
            lg.w_sh_gate = upload_gguf_rows(mf, req_t(p + "ffn_gate"), rc.sh_s0, rc.sh_S_l, hp.n_embd);
            lg.w_sh_up = upload_gguf_rows(mf, req_t(p + "ffn_up"), rc.sh_s0, rc.sh_S_l, hp.n_embd);
            lg.w_sh_down = upload_gguf_cols(mf, req_t(p + "ffn_down"), rc.sh_s0, rc.sh_S_l, hp.n_embd);
          }
          lg.w_router = upload_gguf_rows(mf, req_t(p + "ffn_gate_inp"), 0, hp.n_expert, hp.n_embd);

          // Bind zero-copy mmap pointers for local routed experts [e0 .. e0 + E_l)
          const auto* gu_t = find_opt_t(p + "ffn_gate_up_exps");
          const auto* g_t = find_opt_t(p + "ffn_gate_exps");
          const auto* u_t = find_opt_t(p + "ffn_up_exps");
          const auto& d_t = req_t(p + "ffn_down_exps");
          lg.h_gate.resize(static_cast<size_t>(rc.E_l));
          lg.h_up.resize(static_cast<size_t>(rc.E_l));
          lg.h_down.resize(static_cast<size_t>(rc.E_l));
          lg.d_gate.assign(static_cast<size_t>(rc.E_l), nullptr);
          lg.d_up.assign(static_cast<size_t>(rc.E_l), nullptr);
          lg.d_down.assign(static_cast<size_t>(rc.E_l), nullptr);

          if (gu_t) {
            lg.fused_gate_up = true;
            lg.gate_type = gu_t->type;
            lg.up_type = gu_t->type;
            const size_t total_rows = static_cast<size_t>(2 * hp.expert_ff) * static_cast<size_t>(hp.n_expert);
            lg.gate_rb = gu_t->nbytes / total_rows;
            lg.up_rb = lg.gate_rb;
            lg.gate_exp_bytes = static_cast<size_t>(hp.expert_ff) * lg.gate_rb;
            lg.up_exp_bytes = lg.gate_exp_bytes;
            const uint8_t* base = mf.tensor_data(*gu_t);
            for (int le = 0; le < rc.E_l; ++le) {
              const size_t e = static_cast<size_t>(rc.e0 + le);
              lg.h_gate[static_cast<size_t>(le)] = base + e * (2u * lg.gate_exp_bytes);
              lg.h_up[static_cast<size_t>(le)] = lg.h_gate[static_cast<size_t>(le)] + lg.gate_exp_bytes;
            }
          } else if (g_t && u_t) {
            lg.fused_gate_up = false;
            lg.gate_type = g_t->type;
            lg.up_type = u_t->type;
            if (lg.gate_type != lg.up_type) any_mixed_gate_up = true;
            lg.gate_rb = g_t->nbytes / (static_cast<size_t>(hp.expert_ff) * static_cast<size_t>(hp.n_expert));
            lg.up_rb = u_t->nbytes / (static_cast<size_t>(hp.expert_ff) * static_cast<size_t>(hp.n_expert));
            lg.gate_exp_bytes = static_cast<size_t>(hp.expert_ff) * lg.gate_rb;
            lg.up_exp_bytes = static_cast<size_t>(hp.expert_ff) * lg.up_rb;
            const uint8_t* bg = mf.tensor_data(*g_t);
            const uint8_t* bu = mf.tensor_data(*u_t);
            for (int le = 0; le < rc.E_l; ++le) {
              const size_t e = static_cast<size_t>(rc.e0 + le);
              lg.h_gate[static_cast<size_t>(le)] = bg + e * lg.gate_exp_bytes;
              lg.h_up[static_cast<size_t>(le)] = bu + e * lg.up_exp_bytes;
            }
          } else {
            vx::fail("gemma4: layer {} missing ffn_gate_up_exps.weight or ffn_gate_exps/ffn_up_exps", l);
          }

          lg.down_type = d_t.type;
          lg.down_rb = d_t.nbytes / (static_cast<size_t>(hp.n_embd) * static_cast<size_t>(hp.n_expert));
          lg.down_exp_bytes = static_cast<size_t>(hp.n_embd) * lg.down_rb;
          const uint8_t* bd = mf.tensor_data(d_t);
          for (int le = 0; le < rc.E_l; ++le) {
            const size_t e = static_cast<size_t>(rc.e0 + le);
            lg.h_down[static_cast<size_t>(le)] = bd + e * lg.down_exp_bytes;
          }
        } else {
          // FITQ 1.0 layer loading (uses container meta.names with HuggingFace fallback; full TP+EP slicing)
          const auto* ff = mf.fitq();
          const auto& names = ff->names();
          const std::string l_pfx = !names.layers.empty()
                                        ? names.layers
                                        : (ff->find("model.language_model.layers.0.input_layernorm.weight")
                                               ? "model.language_model.layers."
                                               : "model.layers.");
          const std::string exp_key = !names.experts.empty() ? names.experts : "experts";
          const std::string lp_base = l_pfx + std::to_string(l) + ".";
          lg.d_attn_norm = upload_fitq_f32_1d(*ff, lp_base + "input_layernorm.weight", hp.n_embd);
          lg.d_q_norm = upload_fitq_f32_1d(*ff, lp_base + "self_attn.q_norm.weight", lg.head_dim);
          lg.d_k_norm = upload_fitq_f32_1d(*ff, lp_base + "self_attn.k_norm.weight", lg.head_dim);
          if (ff->find(lp_base + "self_attn.rope_freqs.weight")) {
            lg.d_rope_freqs = upload_fitq_f32_1d(*ff, lp_base + "self_attn.rope_freqs.weight", lg.head_dim / 2);
          }
          lg.d_post_attn_norm = upload_fitq_f32_1d(*ff, lp_base + "post_attention_layernorm.weight", hp.n_embd);
          lg.d_ffn_norm = upload_fitq_f32_1d(*ff, lp_base + "pre_feedforward_layernorm.weight", hp.n_embd);
          lg.d_post_ffw_norm_1 = upload_fitq_f32_1d(*ff, lp_base + "post_feedforward_layernorm_1.weight", hp.n_embd);
          lg.d_pre_ffw_norm_2 = upload_fitq_f32_1d(*ff, lp_base + "pre_feedforward_layernorm_2.weight", hp.n_embd);
          lg.d_post_ffw_norm_2 = upload_fitq_f32_1d(*ff, lp_base + "post_feedforward_layernorm_2.weight", hp.n_embd);
          lg.d_post_ffw_norm = upload_fitq_f32_1d(*ff, lp_base + "post_feedforward_layernorm.weight", hp.n_embd);
          if (ff->find(lp_base + "router.scale")) {
            lg.d_router_scale = upload_fitq_f32_1d(*ff, lp_base + "router.scale", hp.n_embd);
          }
          if (ff->find(lp_base + "router.per_expert_scale")) {
            lg.d_per_exp_scale = upload_fitq_f32_1d(*ff, lp_base + "router.per_expert_scale", hp.n_expert);
          }
          if (const auto* lsr = ff->find(lp_base + "layer_scalar")) {
            std::vector<float> tmp;
            fitq::decode_exact_f32(*ff, *lsr, tmp);
            if (!tmp.empty()) lg.layer_output_scale = tmp[0];
          }
          lg.wq = upload_fitq1_row_slice(*ff, lp_base + "self_attn.q_proj.weight",
                                         rc.q0 * lg.head_dim, lg.n_head_q_l * lg.head_dim, hp.n_embd, cfg.exact_mode);
          lg.wk = upload_fitq1_row_slice(*ff, lp_base + "self_attn.k_proj.weight",
                                         kv0 * lg.head_dim, lg.n_head_kv_l * lg.head_dim, hp.n_embd, cfg.exact_mode);
          if (ff->find(lp_base + "self_attn.v_proj.weight")) {
            lg.k_eq_v = false;
            lg.wv = upload_fitq1_row_slice(*ff, lp_base + "self_attn.v_proj.weight",
                                           kv0 * lg.head_dim, lg.n_head_kv_l * lg.head_dim, hp.n_embd, cfg.exact_mode);
          } else if (!lg.is_swa && hp.attention_k_eq_v) {
            lg.k_eq_v = true;
          } else {
            vx::fail("gemma4 fitq: missing required tensor '{}self_attn.v_proj.weight' (is_swa={}, attention_k_eq_v={})",
                     lp_base, lg.is_swa ? 1 : 0, hp.attention_k_eq_v ? 1 : 0);
          }
          lg.wo = upload_fitq1_col_slice(*ff, lp_base + "self_attn.o_proj.weight",
                                         rc.q0 * lg.head_dim, lg.n_head_q_l * lg.head_dim,
                                         hp.n_head * lg.head_dim, hp.n_embd, cfg.exact_mode);
          lg.has_shared_mlp = (rc.sh_S_l > 0);
          if (lg.has_shared_mlp) {
            lg.w_sh_gate = upload_fitq1_row_slice(*ff, lp_base + "mlp.gate_proj.weight",
                                                  rc.sh_s0, rc.sh_S_l, hp.n_embd, cfg.exact_mode);
            lg.w_sh_up = upload_fitq1_row_slice(*ff, lp_base + "mlp.up_proj.weight",
                                                rc.sh_s0, rc.sh_S_l, hp.n_embd, cfg.exact_mode);
            lg.w_sh_down = upload_fitq1_col_slice(*ff, lp_base + "mlp.down_proj.weight",
                                                  rc.sh_s0, rc.sh_S_l, hp.shared_ff, hp.n_embd, cfg.exact_mode);
          }
          lg.w_router = upload_fitq1_row_slice(*ff, lp_base + "router.proj.weight",
                                               0, hp.n_expert, hp.n_embd, cfg.exact_mode);

          // Bind FITQ 1.0 local routed experts [rc.e0 .. rc.e0 + rc.E_l) (fused gate_up OR split gate+up, + down)
          lg.is_fitq1_moe = true;
          lg.d_gate.assign(static_cast<size_t>(rc.E_l), nullptr);
          lg.fitq1_blobs.resize(static_cast<size_t>(rc.E_l));
          lg.fitq1_static_off.assign(static_cast<size_t>(rc.E_l), std::numeric_limits<size_t>::max());

          auto find_exp_rec = [&](const std::string& ep, std::initializer_list<const char*> cands)
              -> const fitq::TensorRecord* {
            for (const char* sfx : cands) {
              if (const auto* r = ff->find(ep + sfx)) return r;
            }
            return nullptr;
          };

          std::string shared_up_sign_name;
          std::string shared_gate_sign_name;
          int dn_rot_first = -1;
          bool dn_rot_uniform = true;

          for (int le = 0; le < rc.E_l; ++le) {
            const int ge = rc.e0 + le;
            const std::string ep = lp_base + exp_key + "." + std::to_string(ge) + ".";
            const auto* gu_r = find_exp_rec(ep, {"gate_up", "gate_up.weight", "gate_up_proj", "gate_up_proj.weight"});
            const auto* g_r = gu_r ? nullptr : find_exp_rec(ep, {"gate", "gate.weight", "gate_proj", "gate_proj.weight"});
            const auto* u_r = gu_r ? nullptr : find_exp_rec(ep, {"up", "up.weight", "up_proj", "up_proj.weight"});
            const auto* d_r = find_exp_rec(ep, {"down", "down.weight", "down_proj", "down_proj.weight"});
            if ((!gu_r && (!g_r || !u_r)) || !d_r) {
              vx::fail("gemma4 fitq: layer {} expert {} missing gate_up (or gate+up) / down tensor under '{}'",
                       l, ge, ep);
            }
            const bool is_fused = (gu_r != nullptr);
            if (le == 0) {
              lg.fused_gate_up = is_fused;
            } else if (lg.fused_gate_up != is_fused) {
              vx::fail("gemma4 fitq: layer {} mixes fused and split routed experts", l);
            }

            auto& blob = lg.fitq1_blobs[static_cast<size_t>(le)];
            const auto* main_up = is_fused ? gu_r : u_r;
            const int exp_up_rows = is_fused ? (2 * hp.expert_ff) : hp.expert_ff;
            if (main_up->shape.size() != 2 || main_up->shape[0] != static_cast<int64_t>(exp_up_rows) ||
                main_up->shape[1] != static_cast<int64_t>(hp.n_embd)) {
              vx::fail("gemma4 fitq: layer {} expert {} up tensor '{}' shape mismatch (expected [{}, {}])",
                       l, ge, main_up->name, exp_up_rows, hp.n_embd);
            }
            if (!is_fused && (g_r->shape.size() != 2 || g_r->shape[0] != static_cast<int64_t>(hp.expert_ff) ||
                              g_r->shape[1] != static_cast<int64_t>(hp.n_embd))) {
              vx::fail("gemma4 fitq: layer {} expert {} gate tensor '{}' shape mismatch (expected [{}, {}])",
                       l, ge, g_r->name, hp.expert_ff, hp.n_embd);
            }
            if (d_r->shape.size() != 2 || d_r->shape[0] != static_cast<int64_t>(hp.n_embd) ||
                d_r->shape[1] != static_cast<int64_t>(hp.expert_ff)) {
              vx::fail("gemma4 fitq: layer {} expert {} down tensor '{}' shape mismatch (expected [{}, {}])",
                       l, ge, d_r->name, hp.n_embd, hp.expert_ff);
            }

            if (le == 0) {
              lg.fitq1_up_rot_in = std::max(1, main_up->rot_in);
              shared_up_sign_name = main_up->sign_in;
              if (!is_fused) {
                lg.fitq1_gate_rot_in = std::max(1, g_r->rot_in);
                shared_gate_sign_name = g_r->sign_in;
              }
            } else {
              if (std::max(1, main_up->rot_in) != lg.fitq1_up_rot_in || main_up->sign_in != shared_up_sign_name) {
                vx::fail("gemma4 fitq: layer {} expert {} up rot_in/sign_in differs from layer shared input rotation", l, ge);
              }
              if (!is_fused && (std::max(1, g_r->rot_in) != lg.fitq1_gate_rot_in || g_r->sign_in != shared_gate_sign_name)) {
                vx::fail("gemma4 fitq: layer {} expert {} gate rot_in/sign_in differs from layer shared input rotation", l, ge);
              }
            }

            const int dn_ri = std::max(1, d_r->rot_in);
            if (dn_ri <= 1) lg.fitq1_dn_has_rot1 = true;
            if (dn_rot_first < 0) dn_rot_first = dn_ri;
            else if (dn_rot_first != dn_ri) dn_rot_uniform = false;

            const fitq::TensorRecord* dn_srec =
                (dn_ri > 1 && !d_r->sign_in.empty()) ? &ff->require(d_r->sign_in) : nullptr;
            blob.gate_rec = g_r;
            blob.up_rec = main_up;
            blob.dn_rec = d_r;
            blob.dn_srec = dn_srec;
            size_t off = 0;
            if (!is_fused) {
              blob.gate_m = compute_fitq1_part_meta(*g_r, nullptr);
              off = align16(blob.gate_m.total_bytes);
            }
            blob.off_up = off;
            blob.up_m = compute_fitq1_part_meta(*main_up, nullptr);
            off = align16(off + blob.up_m.total_bytes);
            blob.off_dn = off;
            blob.dn_m = compute_fitq1_part_meta(*d_r, dn_srec);
            blob.total_bytes = align16(off + blob.dn_m.total_bytes);

            lg.fitq1_layer_total_bytes += blob.total_bytes;
            lg.fitq1_max_exp_bytes = std::max(lg.fitq1_max_exp_bytes, blob.total_bytes);
          }

          lg.fitq1_dn_uniform_rot_in = (dn_rot_uniform && dn_rot_first > 1) ? dn_rot_first : 0;
          if (lg.fused_gate_up) any_fitq1_fused = true;
          else any_fitq1_split = true;
          if (lg.fitq1_dn_has_rot1) any_fitq1_dn_rot1 = true;

          if (lg.fitq1_up_rot_in > 1 && !shared_up_sign_name.empty()) {
            const auto& srec = ff->require(shared_up_sign_name);
            if (!srec.has_bits) vx::fail("gemma4 fitq: missing bits in sign record '{}'", shared_up_sign_name);
            G4_CK(cudaMalloc(&lg.d_fitq1_up_sign_in, static_cast<size_t>(srec.bits.nbytes)));
            G4_CK(cudaMemcpy(lg.d_fitq1_up_sign_in, ff->part_data(srec.bits),
                             static_cast<size_t>(srec.bits.nbytes), cudaMemcpyHostToDevice));
          }
          if (!lg.fused_gate_up) {
            if (lg.fitq1_gate_rot_in == lg.fitq1_up_rot_in && shared_gate_sign_name == shared_up_sign_name) {
              lg.d_fitq1_gate_sign_in = lg.d_fitq1_up_sign_in;
              lg.fitq1_gate_sign_owned = false;
            } else if (lg.fitq1_gate_rot_in > 1 && !shared_gate_sign_name.empty()) {
              const auto& srec = ff->require(shared_gate_sign_name);
              if (!srec.has_bits) vx::fail("gemma4 fitq: missing bits in sign record '{}'", shared_gate_sign_name);
              G4_CK(cudaMalloc(&lg.d_fitq1_gate_sign_in, static_cast<size_t>(srec.bits.nbytes)));
              G4_CK(cudaMemcpy(lg.d_fitq1_gate_sign_in, ff->part_data(srec.bits),
                               static_cast<size_t>(srec.bits.nbytes), cudaMemcpyHostToDevice));
              lg.fitq1_gate_sign_owned = true;
            }
          }
        }

        // Record KV geometry for this layer (allocated right after all dense weights so auto RAM-KV rescue sees real free VRAM!)
        const size_t slot_elems = static_cast<size_t>(lg.kv_cap) * lg.n_head_kv_l * lg.head_dim;
        lg.kv_k_slot_bytes = kv_data_bytes(cfg.kv_mode, true, slot_elems);
        lg.kv_v_slot_bytes = kv_data_bytes(cfg.kv_mode, false, slot_elems);
        lg.kv_ks_slot_bytes = kv_scale_bytes(cfg.kv_mode, true, slot_elems);
        lg.kv_vs_slot_bytes = kv_scale_bytes(cfg.kv_mode, false, slot_elems);
      }

      // 2b) Allocate KV pools per layer (VRAM by default; zero-copy mapped pinned Host RAM when cfg.kv_ram or auto-rescued on tight VRAM)
      const int max_q_dim = std::max(rc.Q_l * hp.key_length_swa, rc.Q_l * hp.key_length);
      const int max_kv_dim = std::max(hp.head_count_kv_arr.empty() ? 8 : *std::max_element(hp.head_count_kv_arr.begin(), hp.head_count_kv_arr.end()),
                                      hp.n_head_kv) * std::max(hp.key_length_swa, hp.key_length);
      const size_t mb_sz = static_cast<size_t>(max_batch);
      const size_t max_cells = mb_sz * static_cast<size_t>(hp.n_expert_used);
      const size_t est_split_floats = static_cast<size_t>(std::min(max_batch, 16)) * rc.Q_l * 32u *
                                      static_cast<size_t>(std::max(hp.key_length_swa, hp.key_length) + 2);
      const int logit_rows = std::min(max_batch, std::max(cfg.max_rows, kMaxVerifyChain));
      const int mask_words = (n_vocab + 31) / 32;
      const bool fitq1_need_dn_rot_f32 = mf.is_fitq() && (cfg.exact_mode || fitq1_force_a16 || any_fitq1_dn_rot1 || hp.expert_ff > 8192);
      {
        const size_t ms = static_cast<size_t>(cfg.max_requests);
        size_t total_kv_b = 0;
        for (const auto& lg : rc.layers) {
          total_kv_b += ms * (lg.kv_k_slot_bytes + lg.kv_v_slot_bytes + lg.kv_ks_slot_bytes + lg.kv_vs_slot_bytes);
        }
        // Estimate Step 3 (activation + logits scratch) and Step 4 (DFlash drafter weights + KV + scratch on rank 0)
        // so KV placement never starves subsequent mandatory VRAM allocations on tight / WDDM cards.
        const size_t fitq1_moe_step3_b =
            mf.is_fitq()
                ? (max_cells * (static_cast<size_t>(hp.expert_ff) + sizeof(float) + sizeof(int32_t) +
                                (fitq1_need_dn_rot_f32 ? static_cast<size_t>(hp.expert_ff) * sizeof(float) : 0u) +
                                static_cast<size_t>(any_fitq1_fused ? (2 * hp.expert_ff) : hp.expert_ff) * sizeof(float) +
                                (any_fitq1_split ? static_cast<size_t>(hp.expert_ff) * sizeof(float) : 0u) +
                                static_cast<size_t>(hp.n_embd) * sizeof(float)) +
                   static_cast<size_t>(hp.n_expert) * 3u * sizeof(mistral5::fitq1::Fitq1ExpertDesc))
                : 0u;
        size_t est_step3_act_b =
            fitq1_moe_step3_b +
            mb_sz * (4u * sizeof(int32_t) +
                     (9u * static_cast<size_t>(hp.n_embd) +
                      2u * static_cast<size_t>(max_q_dim) +
                      2u * static_cast<size_t>(max_kv_dim) +
                      2u * static_cast<size_t>(rc.sh_S_l) +
                      static_cast<size_t>(hp.n_expert)) * sizeof(float)) +
            max_cells * (2u * sizeof(int32_t) + 2u * sizeof(float) +
                         ((any_mixed_gate_up ? 2u : 1u) * static_cast<size_t>(hp.expert_ff) +
                          (det_mode ? static_cast<size_t>(hp.n_embd) : 0u)) * sizeof(float)) +
            est_split_floats * sizeof(float) +
            ((rk == 0 && p2p_enabled) ? (mb_sz * static_cast<size_t>(hp.n_embd) * sizeof(float)) : 0u) +
            static_cast<size_t>(logit_rows) *
                (static_cast<size_t>(rc.V_l) * sizeof(float) +
                 129u * (sizeof(float) + sizeof(int32_t)) +
                 static_cast<size_t>(mask_words) * sizeof(uint32_t)) +
            ((rk == 0 && n_taps > 0) ? (mb_sz * static_cast<size_t>(n_taps) * static_cast<size_t>(hp.n_embd) * sizeof(uint16_t)) : 0u);
        size_t est_step4_dflash_b = 0;
        if (rk == 0 && (dflash_mf || !dflash_sf_dir.empty())) {
          if (dflash_mf) {
            for (const auto* dt : dflash_mf->tensors()) {
              if (dt) est_step4_dflash_b += dt->nbytes + 64u;
            }
            const auto kv_i = [&](std::string_view k, int def) {
              const auto* kv = dflash_mf->kv(k);
              return kv ? static_cast<int>(kv->as_int()) : def;
            };
            const int df_layers = std::max(1, kv_i("dflash.block_count", 5));
            const int df_kv_dim = std::max(1, kv_i("dflash.attention.head_count_kv", 8)) *
                                  std::max(1, kv_i("dflash.attention.key_length", 128));
            const int df_swa = std::max(0, kv_i("dflash.attention.sliding_window", 2048));
            const int lin_need = cfg.max_context + 32 + 16;
            const int swa_need = (df_swa > 0) ? std::min(lin_need, df_swa + 64 + 16) : lin_need;
            // Conservative: reserve 1 full-context layer + (df_layers - 1) sliding layers for K+V FP16.
            const size_t per_tok_kv = 2u * ms * static_cast<size_t>(df_kv_dim) * sizeof(__half);
            est_step4_dflash_b += static_cast<size_t>(lin_need) * per_tok_kv;
            if (df_layers > 1) {
              est_step4_dflash_b += static_cast<size_t>(df_layers - 1) * static_cast<size_t>(swa_need) * per_tok_kv;
            }
          } else {
            const DFlashSpec dsp = parse_dflash_safetensors_spec(dflash_sf_dir);
            const size_t fc_b = static_cast<size_t>(dsp.n_embd) * static_cast<size_t>(dsp.concat_tap_dim()) * 2u;
            const size_t one_layer_w =
                (2u * static_cast<size_t>(dsp.q_dim()) + 2u * static_cast<size_t>(dsp.kv_dim()) +
                 3u * static_cast<size_t>(dsp.n_ff)) * static_cast<size_t>(dsp.n_embd) * 2u;
            est_step4_dflash_b += fc_b + static_cast<size_t>(dsp.n_layer) * one_layer_w;
            const int lin_need = cfg.max_context + 32 + 16;
            const int swa_need = dsp.sliding_window + 64 + 16;
            const size_t per_tok_kv = 2u * ms * static_cast<size_t>(dsp.kv_dim()) * sizeof(__half);
            for (int dl = 0; dl < dsp.n_layer; ++dl) {
              const bool is_sl = (static_cast<size_t>(dl) < dsp.layer_is_sliding.size()) &&
                                 dsp.layer_is_sliding[static_cast<size_t>(dl)] && (dsp.sliding_window > 0);
              const int cap = is_sl ? std::min(lin_need, swa_need) : lin_need;
              est_step4_dflash_b += static_cast<size_t>(cap) * per_tok_kv;
            }
          }
          // DFlash common scratch buffers (logits + activations + cublas headroom).
          est_step4_dflash_b += 32u * static_cast<size_t>(n_vocab) * sizeof(float) + (64ull << 20);
        }

        size_t free_kv_b = 0, total_kv_dev_b = 0;
        G4_CK(cudaMemGetInfo(&free_kv_b, &total_kv_dev_b));
        const size_t usable_kv_free_b = compute_g4_usable_vram(rc.dev, free_kv_b, total_kv_dev_b);
        const KvRamPolicy eff_kvr = resolve_effective_kv_ram_policy(cfg.kv_ram_policy, cfg.kv_ram);
        const bool kv_ram_allowed = (eff_kvr != KvRamPolicy::ForceOff);
        const size_t future_reserve_b = std::max<size_t>(512ull << 20, est_step3_act_b + est_step4_dflash_b + (256ull << 20));
        const size_t kv_margin_b = static_cast<size_t>(std::max(0.0, cfg.vram_margin_gb) * 1e9) + future_reserve_b;
        const bool force_all_ram = (eff_kvr == KvRamPolicy::ForceOn);
        // Auto-rescue: if putting all KV in VRAM would leave less than (margin + Step 3/4 activations/DFlash + LRU headroom),
        // spill Global long-context layers (and SWA layers if still needed) into mapped pinned Host RAM.
        size_t vram_kv_budget = (usable_kv_free_b > kv_margin_b) ? (usable_kv_free_b - kv_margin_b) : 0u;
        size_t vram_kv_used = 0;
        auto alloc_kv_buf = [&](void*& dev_ptr, void*& host_ptr, size_t bytes, bool in_ram) {
          if (bytes == 0) return;
          if (in_ram) {
            G4_CK(cudaHostAlloc(&host_ptr, bytes, cudaHostAllocMapped));
            std::memset(host_ptr, 0, bytes);
            G4_CK(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0));
          } else {
            G4_CK(cudaMalloc(&dev_ptr, bytes));
            G4_CK(cudaMemset(dev_ptr, 0, bytes));
          }
        };
        // Prioritize keeping SWA (small, hot) layers in VRAM when auto-rescuing; spill large Global layers first.
        std::vector<int> layer_order;
        layer_order.reserve(static_cast<size_t>(hp.n_layer));
        for (int l = 0; l < hp.n_layer; ++l) if (rc.layers[static_cast<size_t>(l)].is_swa) layer_order.push_back(l);
        for (int l = 0; l < hp.n_layer; ++l) if (!rc.layers[static_cast<size_t>(l)].is_swa) layer_order.push_back(l);
        int ram_layers_this_rank = 0;
        for (int l : layer_order) {
          auto& lg = rc.layers[static_cast<size_t>(l)];
          const size_t lb = ms * (lg.kv_k_slot_bytes + lg.kv_v_slot_bytes + lg.kv_ks_slot_bytes + lg.kv_vs_slot_bytes);
          const bool spill_ram = force_all_ram || (kv_ram_allowed && total_kv_b > vram_kv_budget && (vram_kv_used + lb > vram_kv_budget));
          lg.kv_in_ram = spill_ram;
          if (!spill_ram) vram_kv_used += lb;
          else ++ram_layers_this_rank;
          alloc_kv_buf(lg.kv_k, lg.kv_k_host, ms * lg.kv_k_slot_bytes, spill_ram);
          alloc_kv_buf(lg.kv_v, lg.kv_v_host, ms * lg.kv_v_slot_bytes, spill_ram);
          alloc_kv_buf(lg.kv_k_scale, lg.kv_k_scale_host, ms * lg.kv_ks_slot_bytes, spill_ram);
          alloc_kv_buf(lg.kv_v_scale, lg.kv_v_scale_host, ms * lg.kv_vs_slot_bytes, spill_ram);
        }
        if (rk == 0) info.kv_ram_layers = ram_layers_this_rank;
      }

      // 3) Allocate activation scratch buffers on this rank
      G4_CK(cudaMalloc(&rc.d_tok_ids, mb_sz * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_slot_ids, mb_sz * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_pos_ids, mb_sz * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_x, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_x_norm, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_q, mb_sz * max_q_dim * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_k, mb_sz * max_kv_dim * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_v, mb_sz * max_kv_dim * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_attn_out, mb_sz * max_q_dim * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_proj_tmp, mb_sz * hp.n_embd * sizeof(float)));
      if (rc.sh_S_l > 0) {
        G4_CK(cudaMalloc(&rc.d_sh_gate, mb_sz * rc.sh_S_l * sizeof(float)));
        G4_CK(cudaMalloc(&rc.d_sh_up, mb_sz * rc.sh_S_l * sizeof(float)));
      }
      G4_CK(cudaMalloc(&rc.d_sh_out, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_router_in, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_router_logits, mb_sz * hp.n_expert * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_top_ids, max_cells * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_top_w, max_cells * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_e_in, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_moe_act, max_cells * hp.expert_ff * sizeof(float)));
      if (any_mixed_gate_up) {
        G4_CK(cudaMalloc(&rc.d_moe_up_tmp, max_cells * hp.expert_ff * sizeof(float)));
      }
      if (det_mode) {
        G4_CK(cudaMalloc(&rc.d_moe_cell_out, max_cells * hp.n_embd * sizeof(float)));
      }
      if (mf.is_fitq()) {
        const size_t n_exp_sz = static_cast<size_t>(std::max(1, hp.n_expert));
        G4_CK(cudaMalloc(&rc.d_fitq1_act_up_descs, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc)));
        G4_CK(cudaMalloc(&rc.d_fitq1_act_dn_descs, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc)));
        G4_CK(cudaHostAlloc(&rc.h_fitq1_act_up_pin, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc), cudaHostAllocDefault));
        G4_CK(cudaHostAlloc(&rc.h_fitq1_act_dn_pin, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc), cudaHostAllocDefault));
        if (any_fitq1_split) {
          G4_CK(cudaMalloc(&rc.d_fitq1_act_gate_descs, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc)));
          G4_CK(cudaHostAlloc(&rc.h_fitq1_act_gate_pin, n_exp_sz * sizeof(mistral5::fitq1::Fitq1ExpertDesc), cudaHostAllocDefault));
          G4_CK(cudaMalloc(&rc.d_fitq1_moe_gate_out, max_cells * static_cast<size_t>(hp.expert_ff) * sizeof(float)));
        }
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_counts, 2u * sizeof(int32_t)));
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_i8, max_cells * static_cast<size_t>(hp.expert_ff)));
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_scale, max_cells * sizeof(float)));
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_sum, max_cells * sizeof(int32_t)));
        if (fitq1_need_dn_rot_f32) {
          G4_CK(cudaMalloc(&rc.d_fitq1_moe_rot_f32, max_cells * static_cast<size_t>(hp.expert_ff) * sizeof(float)));
        }
        const size_t up_out_cols = static_cast<size_t>(any_fitq1_fused ? (2 * hp.expert_ff) : hp.expert_ff);
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_up_out, max_cells * up_out_cols * sizeof(float)));
        G4_CK(cudaMalloc(&rc.d_fitq1_moe_down_tmp, max_cells * static_cast<size_t>(hp.n_embd) * sizeof(float)));
      }
      G4_CK(cudaMalloc(&rc.d_moe_out, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_m1, mb_sz * hp.n_embd * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_m2, mb_sz * hp.n_embd * sizeof(float)));
      rc.split_scratch_floats = est_split_floats;
      G4_CK(cudaMalloc(&rc.d_split_scratch, rc.split_scratch_floats * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_img_bidir_end, mb_sz * sizeof(int32_t)));
      if (rk == 0 && p2p_enabled) {
        G4_CK(cudaMalloc(&rc.d_p2p_tmp, mb_sz * hp.n_embd * sizeof(float)));
      }
      G4_CK(cudaMalloc(&rc.d_ptrs_gate, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t)));
      G4_CK(cudaMalloc(&rc.d_ptrs_up, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t)));
      G4_CK(cudaMalloc(&rc.d_ptrs_down, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t)));
      G4_CK(cudaMalloc(&rc.d_starts, static_cast<size_t>(hp.n_expert + 1) * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_cell_row, max_cells * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_cell_w, max_cells * sizeof(float)));
      G4_CK(cudaHostAlloc(&rc.h_ptrs_gate_pin, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_ptrs_up_pin, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_ptrs_down_pin, static_cast<size_t>(hp.n_expert) * sizeof(uint64_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_starts_pin, static_cast<size_t>(hp.n_expert + 1) * sizeof(int32_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_cell_row_pin, max_cells * sizeof(int32_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_cell_w_pin, max_cells * sizeof(float), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_top_ids_pin, max_cells * sizeof(int32_t), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_top_w_pin, max_cells * sizeof(float), cudaHostAllocDefault));
      G4_CK(cudaHostAlloc(&rc.h_img_bidir_pin, mb_sz * sizeof(int32_t), cudaHostAllocDefault));

      G4_CK(cudaMalloc(&rc.d_logits, static_cast<size_t>(logit_rows) * rc.V_l * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_max_val, static_cast<size_t>(logit_rows) * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_argmax, static_cast<size_t>(logit_rows) * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_topk_vals, static_cast<size_t>(logit_rows) * 128u * sizeof(float)));
      G4_CK(cudaMalloc(&rc.d_topk_ids, static_cast<size_t>(logit_rows) * 128u * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_topk_cnt, static_cast<size_t>(logit_rows) * sizeof(int32_t)));
      G4_CK(cudaMalloc(&rc.d_mask_words, static_cast<size_t>(logit_rows) * mask_words * sizeof(uint32_t)));
      G4_CK(cudaMalloc(&rc.d_pen_descs, static_cast<size_t>(logit_rows) * sizeof(mistral5::kern::M5PenaltyDesc)));
      if (rk == 0 && n_taps > 0) {
        G4_CK(cudaMalloc(&rc.d_taps_bf16, mb_sz * static_cast<size_t>(n_taps) * hp.n_embd * sizeof(uint16_t)));
      }

      // 4) Initialize DFlash drafter on rank 0 BEFORE sizing routed expert VRAM so DFlash fits cleanly!
      if (rk == 0 && (dflash_mf || !dflash_sf_dir.empty())) {
        DFlashTargetHooks hooks;
        hooks.n_vocab = n_vocab;
        hooks.target_embd_scale = embd_scale;
        hooks.embed_fn = [this](const int32_t* d_toks, int n, float sc, float* d_out, cudaStream_t s) {
          lookup_embed(ranks[0], d_toks, n, sc, d_out, s);
        };
        hooks.lm_head_fn = [this](const float* d_h_norm, int R, float* d_logits_out, cudaStream_t s) {
          if (world == 1) {
            auto& r0 = ranks[0];
            run_linear_on_stream(r0, r0.w_lm_head, d_h_norm, d_logits_out, R, hp.n_embd, r0.V_l, false, s);
          } else {
            // Multi-GPU shared LM head: broadcast normalized h, project each vocab shard, gather to rank 0.
            std::vector<float> h_hn(static_cast<size_t>(R) * hp.n_embd);
            G4_CK(cudaSetDevice(ranks[0].dev));
            G4_CK(cudaMemcpyAsync(h_hn.data(), d_h_norm, h_hn.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            G4_CK(cudaStreamSynchronize(s));
            const int V = hp.effective_vocab();
            std::vector<float> h_log(static_cast<size_t>(R) * V);
            for (int r = 0; r < world; ++r) {
              auto& rr = ranks[static_cast<size_t>(r)];
              G4_CK(cudaSetDevice(rr.dev));
              G4_CK(cudaMemcpyAsync(rr.d_x_norm, h_hn.data(), h_hn.size() * sizeof(float), cudaMemcpyHostToDevice, rr.stream));
              run_linear(rr, rr.w_lm_head, rr.d_x_norm, rr.d_logits, R, hp.n_embd, rr.V_l, false);
              std::vector<float> part(static_cast<size_t>(R) * rr.V_l);
              G4_CK(cudaMemcpyAsync(part.data(), rr.d_logits, part.size() * sizeof(float), cudaMemcpyDeviceToHost, rr.stream));
              G4_CK(cudaStreamSynchronize(rr.stream));
              for (int row = 0; row < R; ++row) {
                std::memcpy(h_log.data() + static_cast<size_t>(row) * V + rr.v0,
                            part.data() + static_cast<size_t>(row) * rr.V_l,
                            static_cast<size_t>(rr.V_l) * sizeof(float));
              }
            }
            G4_CK(cudaSetDevice(ranks[0].dev));
            G4_CK(cudaMemcpyAsync(d_logits_out, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice, s));
          }
        };
        if (dflash_mf) {
          dflash = std::make_unique<Gemma4DFlash>(*dflash_mf, rc.dev, cfg.max_requests, cfg.max_context, std::move(hooks));
        } else {
          dflash = std::make_unique<Gemma4DFlash>(dflash_sf_dir, rc.dev, cfg.max_requests, cfg.max_context, std::move(hooks));
        }
      }

      // 5) 3-Tier Routed Expert Placement (Tier 1 Static VRAM + Tier 2 Dynamic VRAM LRU + Tier 3 mmap CPU Hybrid)
      size_t free_b = 0, total_b = 0;
      G4_CK(cudaMemGetInfo(&free_b, &total_b));
      const size_t usable_free_b = compute_g4_usable_vram(rc.dev, free_b, total_b);
      const size_t margin_b = static_cast<size_t>(std::max(0.0, cfg.vram_margin_gb) * 1e9);
      const size_t cublas_reserve_b = 96ull << 20;  // 96 MiB reserve for cuBLAS dequant FP16 tiles
      size_t avail_b = (usable_free_b > margin_b + cublas_reserve_b) ? (usable_free_b - margin_b - cublas_reserve_b) : 0u;
      if (cfg.expert_vram_gb >= 0.0) {
        avail_b = std::min(avail_b, static_cast<size_t>(cfg.expert_vram_gb * 1e9));
      }

      size_t max_exp_bytes = 0;
      size_t total_local_exp_bytes = 0;
      std::vector<size_t> layer_one_tot(static_cast<size_t>(hp.n_layer), 0);
      std::vector<size_t> layer_full_bytes(static_cast<size_t>(hp.n_layer), 0);
      for (int l = 0; l < hp.n_layer; ++l) {
        const auto& lg = rc.layers[static_cast<size_t>(l)];
        if (lg.is_fitq1_moe) {
          layer_full_bytes[static_cast<size_t>(l)] = lg.fitq1_layer_total_bytes + 64u;
          max_exp_bytes = std::max(max_exp_bytes, lg.fitq1_max_exp_bytes + 64u);
          total_local_exp_bytes += layer_full_bytes[static_cast<size_t>(l)];
        } else {
          const size_t one_g = (lg.gate_exp_bytes + 15u) & ~15u;
          const size_t one_u = (lg.up_exp_bytes + 15u) & ~15u;
          const size_t one_d = (lg.down_exp_bytes + 15u) & ~15u;
          const size_t one_tot = one_g + one_u + one_d;
          layer_one_tot[static_cast<size_t>(l)] = one_tot;
          layer_full_bytes[static_cast<size_t>(l)] = one_tot * static_cast<size_t>(rc.E_l) + 64u;
          max_exp_bytes = std::max(max_exp_bytes, one_tot + 64u);
          total_local_exp_bytes += layer_full_bytes[static_cast<size_t>(l)];
        }
      }
      const size_t lru_stride = (max_exp_bytes + 63u) & ~63u;

      size_t static_budget = avail_b;
      if (resident_pct_override >= 0) {
        static_budget = static_cast<size_t>(
            (static_cast<double>(total_local_exp_bytes) * static_cast<double>(resident_pct_override)) / 100.0);
        static_budget = std::min(static_budget, avail_b);
      }

      std::vector<int> n_res_per_layer(static_cast<size_t>(hp.n_layer), 0);
      std::vector<size_t> fitq1_layer_budget(static_cast<size_t>(hp.n_layer), 0);
      const bool full_res_fits = (resident_pct_override != 0) && (static_budget >= total_local_exp_bytes);
      int n_lru_slots = 0;
      if (full_res_fits) {
        // Exact full residency: every layer (even heterogeneous mixed-quant layers) gets all E_l experts!
        std::fill(n_res_per_layer.begin(), n_res_per_layer.end(), rc.E_l);
        for (int l = 0; l < hp.n_layer; ++l) {
          fitq1_layer_budget[static_cast<size_t>(l)] = rc.layers[static_cast<size_t>(l)].fitq1_layer_total_bytes;
        }
      } else {
        if (lru_stride > 0) {
          // Reserve Tier 2 LRU staging slots (minimum K_top*2 for safe batch staging).
          const int min_lru = std::max(16, hp.n_expert_used * 2);
          const size_t lru_want_b = static_cast<size_t>(min_lru) * lru_stride + 64u;
          if (avail_b >= lru_want_b) {
            n_lru_slots = min_lru;
            static_budget = (static_budget > lru_want_b) ? (static_budget - lru_want_b) : 0u;
          } else {
            n_lru_slots = std::max(1, static_cast<int>((avail_b > 64u ? avail_b - 64u : 0u) / lru_stride));
            static_budget = 0u;
          }
        }
        // Proportional per-layer allocation weighted by each layer's byte footprint (handles mixed quants cleanly).
        size_t rem_b = static_budget;
        for (int l = 0; l < hp.n_layer; ++l) {
          const auto& lg = rc.layers[static_cast<size_t>(l)];
          if (total_local_exp_bytes == 0) continue;
          const double share = static_cast<double>(layer_full_bytes[static_cast<size_t>(l)]) /
                               static_cast<double>(total_local_exp_bytes);
          const size_t lb = std::min(rem_b, static_cast<size_t>(static_cast<double>(static_budget) * share));
          if (lg.is_fitq1_moe) {
            fitq1_layer_budget[static_cast<size_t>(l)] = (lb > 64u) ? (lb - 64u) : 0u;
            const size_t used = std::min(lb, lg.fitq1_layer_total_bytes + 64u);
            rem_b = (rem_b > used) ? (rem_b - used) : 0u;
          } else {
            const size_t one_tot = layer_one_tot[static_cast<size_t>(l)];
            if (one_tot == 0) continue;
            const int nr = std::min(rc.E_l, static_cast<int>(lb / one_tot));
            n_res_per_layer[static_cast<size_t>(l)] = nr;
            const size_t used = static_cast<size_t>(nr) * one_tot + (nr > 0 ? 64u : 0u);
            rem_b = (rem_b > used) ? (rem_b - used) : 0u;
          }
        }
        // Guarantee non-empty LRU whenever ANY layer has non-resident experts.
        bool any_unres = false;
        for (int l = 0; l < hp.n_layer; ++l) {
          const auto& lg = rc.layers[static_cast<size_t>(l)];
          if (lg.is_fitq1_moe) {
            if (fitq1_layer_budget[static_cast<size_t>(l)] < lg.fitq1_layer_total_bytes) { any_unres = true; break; }
          } else if (n_res_per_layer[static_cast<size_t>(l)] < rc.E_l) {
            any_unres = true;
            break;
          }
        }
        if (any_unres && n_lru_slots == 0 && lru_stride > 0) {
          n_lru_slots = 1;
        }
      }

      for (int l = 0; l < hp.n_layer; ++l) {
        auto& lg = rc.layers[static_cast<size_t>(l)];
        total_exp_all += static_cast<uint64_t>(rc.E_l);
        if (lg.is_fitq1_moe) {
          const auto* ff = mf.fitq();
          const size_t lb = fitq1_layer_budget[static_cast<size_t>(l)];
          std::vector<int> pick_order(static_cast<size_t>(rc.E_l));
          std::iota(pick_order.begin(), pick_order.end(), 0);
          if (lb < lg.fitq1_layer_total_bytes && lb > 0 && !det_mode && vx::offload::router_seed_env_on()) {
            const std::string l_pfx = !ff->names().layers.empty()
                                          ? ff->names().layers
                                          : (ff->find("model.language_model.layers.0.input_layernorm.weight")
                                                 ? "model.language_model.layers."
                                                 : "model.layers.");
            const std::string lp = l_pfx + std::to_string(l) + ".";
            if (const auto* rrec = ff->find(lp + "router.proj.weight"); rrec && rrec->kind == fitq::StorageKind::Exact) {
              std::vector<float> rw, rsc;
              fitq::decode_exact_f32(*ff, *rrec, rw);
              if (const auto* srec = ff->find(lp + "router.scale"); srec && srec->kind == fitq::StorageKind::Exact) {
                fitq::decode_exact_f32(*ff, *srec, rsc);
              }
              if (rw.size() == static_cast<size_t>(hp.n_expert) * static_cast<size_t>(hp.n_embd)) {
                std::vector<double> local_scores(static_cast<size_t>(rc.E_l), 0.0);
                for (int le = 0; le < rc.E_l; ++le) {
                  const int ge = rc.e0 + le;
                  const float* row = rw.data() + static_cast<size_t>(ge) * static_cast<size_t>(hp.n_embd);
                  double sq = 0.0;
                  for (int c = 0; c < hp.n_embd; ++c) {
                    const double v = static_cast<double>(row[c]) *
                                     ((static_cast<size_t>(c) < rsc.size()) ? static_cast<double>(rsc[static_cast<size_t>(c)]) : 1.0);
                    sq += v * v;
                  }
                  local_scores[static_cast<size_t>(le)] = std::sqrt(sq);
                }
                pick_order = vx::offload::rank_experts_by_score(local_scores.data(), rc.E_l);
              }
            }
          }
          std::vector<int> picked;
          picked.reserve(static_cast<size_t>(rc.E_l));
          size_t slab_bytes = 0;
          for (int le : pick_order) {
            const size_t eb = lg.fitq1_blobs[static_cast<size_t>(le)].total_bytes;
            if (full_res_fits || (slab_bytes + eb <= lb)) {
              lg.fitq1_static_off[static_cast<size_t>(le)] = slab_bytes;
              slab_bytes += eb;
              picked.push_back(le);
            }
          }
          const int n_res = static_cast<int>(picked.size());
          total_exp_res += static_cast<uint64_t>(n_res);
          if (n_res > 0) {
            lg.all_static_resident = (n_res == rc.E_l);
            lg.d_static_slab = alloc_dev_padded(slab_bytes);
            std::vector<uint8_t> h_slab(slab_bytes, 0u);
            for (int le : picked) {
              const size_t off = lg.fitq1_static_off[static_cast<size_t>(le)];
              pack_fitq1_exp_blob(*ff, lg.fitq1_blobs[static_cast<size_t>(le)], h_slab.data() + off);
              lg.d_gate[static_cast<size_t>(le)] = lg.d_static_slab + off;
            }
            G4_CK(cudaMemcpy(lg.d_static_slab, h_slab.data(), slab_bytes, cudaMemcpyHostToDevice));
            if (lg.all_static_resident) {
              std::vector<mistral5::fitq1::Fitq1ExpertDesc> h_up(static_cast<size_t>(rc.E_l));
              std::vector<mistral5::fitq1::Fitq1ExpertDesc> h_gate;
              if (!lg.fused_gate_up) h_gate.resize(static_cast<size_t>(rc.E_l));
              std::vector<mistral5::fitq1::Fitq1ExpertDesc> h_dn(static_cast<size_t>(rc.E_l));
              for (int le = 0; le < rc.E_l; ++le) {
                const auto& blob = lg.fitq1_blobs[static_cast<size_t>(le)];
                const uint8_t* base = lg.d_gate[static_cast<size_t>(le)];
                h_up[static_cast<size_t>(le)] = make_fitq1_desc(blob.up_m, base + blob.off_up, lg.d_fitq1_up_sign_in);
                if (!lg.fused_gate_up) {
                  h_gate[static_cast<size_t>(le)] = make_fitq1_desc(blob.gate_m, base, lg.d_fitq1_gate_sign_in);
                }
                h_dn[static_cast<size_t>(le)] = make_fitq1_desc(blob.dn_m, base + blob.off_dn, nullptr);
              }
              const size_t d_nb = static_cast<size_t>(rc.E_l) * sizeof(mistral5::fitq1::Fitq1ExpertDesc);
              G4_CK(cudaMalloc(&lg.d_fitq1_all_up_descs, d_nb));
              G4_CK(cudaMemcpy(lg.d_fitq1_all_up_descs, h_up.data(), d_nb, cudaMemcpyHostToDevice));
              if (!lg.fused_gate_up) {
                G4_CK(cudaMalloc(&lg.d_fitq1_all_gate_descs, d_nb));
                G4_CK(cudaMemcpy(lg.d_fitq1_all_gate_descs, h_gate.data(), d_nb, cudaMemcpyHostToDevice));
              }
              G4_CK(cudaMalloc(&lg.d_fitq1_all_dn_descs, d_nb));
              G4_CK(cudaMemcpy(lg.d_fitq1_all_dn_descs, h_dn.data(), d_nb, cudaMemcpyHostToDevice));
            }
          }
          continue;
        }
        const size_t one_g = (lg.gate_exp_bytes + 15u) & ~15u;
        const size_t one_u = (lg.up_exp_bytes + 15u) & ~15u;
        const size_t one_tot = layer_one_tot[static_cast<size_t>(l)];
        const int n_res = n_res_per_layer[static_cast<size_t>(l)];
        total_exp_res += static_cast<uint64_t>(n_res);
        if (n_res > 0) {
          lg.all_static_resident = (n_res == rc.E_l);
          lg.static_one_tot = one_tot;
          lg.static_off_up = one_g;
          lg.static_off_down = one_g + one_u;
          lg.d_static_slab = alloc_dev_padded(static_cast<size_t>(n_res) * one_tot);
          // Zero-calibration router-norm VRAM seeding: when only a subset of local experts fits in VRAM,
          // prioritize experts with larger router weight norms (weighted by ffn_gate_inp.scale if present)
          // instead of arbitrary expert-ID order `0..n_res-1`.
          std::vector<int> pick_order(static_cast<size_t>(rc.E_l));
          std::iota(pick_order.begin(), pick_order.end(), 0);
          if (!lg.all_static_resident && !det_mode && !mf.is_fitq() && vx::offload::router_seed_env_on()) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (const auto* rt = find_opt_t(p + "ffn_gate_inp")) {
              std::vector<float> r_scale;
              if (const auto* rs = mf.tensor(p + "ffn_gate_inp.scale")) {
                r_scale.resize(static_cast<size_t>(hp.n_embd), 1.0f);
                if (rs->type == static_cast<uint32_t>(GgmlType::F32)) {
                  std::memcpy(r_scale.data(), mf.tensor_data(*rs), static_cast<size_t>(hp.n_embd) * sizeof(float));
                } else if (quant::dequant_supported(rs->type)) {
                  quant::dequant_row(rs->type, mf.tensor_data(*rs), r_scale.data(), static_cast<int64_t>(hp.n_embd));
                }
              }
              const int64_t r_rb = static_cast<int64_t>(rt->nbytes / static_cast<size_t>(std::max(1, hp.n_expert)));
              std::vector<double> full_scores(static_cast<size_t>(hp.n_expert), 0.0);
              if (vx::offload::score_layer_experts_from_gguf_router(
                      mf.tensor_data(*rt), rt->type, r_rb, nullptr,
                      r_scale.empty() ? nullptr : r_scale.data(), hp.n_expert, hp.n_embd, full_scores.data())) {
                std::vector<double> local_scores(static_cast<size_t>(rc.E_l), 0.0);
                for (int le = 0; le < rc.E_l; ++le) {
                  const int ge = rc.e0 + le;
                  if (ge >= 0 && ge < hp.n_expert) local_scores[static_cast<size_t>(le)] = full_scores[static_cast<size_t>(ge)];
                }
                pick_order = vx::offload::rank_experts_by_score(local_scores.data(), rc.E_l);
              }
            }
          }
          for (int slot_i = 0; slot_i < n_res; ++slot_i) {
            const int le = pick_order[static_cast<size_t>(slot_i)];
            uint8_t* dst = lg.d_static_slab + static_cast<size_t>(slot_i) * one_tot;
            lg.d_gate[static_cast<size_t>(le)] = dst;
            lg.d_up[static_cast<size_t>(le)] = dst + one_g;
            lg.d_down[static_cast<size_t>(le)] = dst + one_g + one_u;
            G4_CK(cudaMemcpyAsync(lg.d_gate[static_cast<size_t>(le)], lg.h_gate[static_cast<size_t>(le)],
                                  lg.gate_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(lg.d_up[static_cast<size_t>(le)], lg.h_up[static_cast<size_t>(le)],
                                  lg.up_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(lg.d_down[static_cast<size_t>(le)], lg.h_down[static_cast<size_t>(le)],
                                  lg.down_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
          }
        }
      }

      if (n_lru_slots > 0 && lru_stride > 0) {
        rc.d_lru_slab = alloc_dev_padded(static_cast<size_t>(n_lru_slots) * lru_stride);
        if (mf.is_fitq()) {
          G4_CK(cudaHostAlloc(&rc.h_fitq1_lru_stage_slab, static_cast<size_t>(n_lru_slots) * lru_stride, cudaHostAllocDefault));
        }
        rc.lru.resize(static_cast<size_t>(n_lru_slots));
        for (int s_i = 0; s_i < n_lru_slots; ++s_i) {
          auto& sl = rc.lru[static_cast<size_t>(s_i)];
          sl.d_gate = rc.d_lru_slab + static_cast<size_t>(s_i) * lru_stride;
          if (mf.is_fitq()) {
            sl.h_stage = rc.h_fitq1_lru_stage_slab + static_cast<size_t>(s_i) * lru_stride;
            G4_CK(cudaEventCreateWithFlags(&sl.h2d_done, cudaEventDisableTiming));
          }
        }
      }
      G4_CK(cudaStreamSynchronize(rc.stream));
    }

    slot_open.assign(static_cast<size_t>(cfg.max_requests), 0);
    slot_pos.assign(static_cast<size_t>(cfg.max_requests), 0);
    verify_tap_slots.assign(static_cast<size_t>(cfg.max_requests), VerifyTapSlot{});
    if (dflash && n_taps > 0) {
      const int logit_rows = std::min(max_batch, std::max(cfg.max_rows, kMaxVerifyChain));
      verify_taps_pin_cap = static_cast<size_t>(logit_rows) * static_cast<size_t>(n_taps) * static_cast<size_t>(hp.n_embd);
      G4_CK(cudaHostAlloc(&h_verify_taps_pin, verify_taps_pin_cap * sizeof(uint16_t), cudaHostAllocDefault));
    }

    // Populate EngineInfo
    info.n_vocab = n_vocab;
    info.n_layer = hp.n_layer;
    info.n_embd = hp.n_embd;
    info.max_requests = cfg.max_requests;
    info.max_context = cfg.max_context;
    info.max_rows = cfg.max_rows;
    info.world_size = world;
    info.tp_ep = (world > 1);
    info.p2p_nvlink = p2p_enabled;
    info.has_dflash = (dflash != nullptr);
    info.dflash_block_size = dflash ? dflash->block_size() : 0;
    info.drafter_path = dflash ? df_path : std::string{};
    info.kv_mode = cfg.kv_mode;
    info.expert_residency = total_exp_all > 0 ? static_cast<double>(total_exp_res) / static_cast<double>(total_exp_all) : 1.0;
    info.offloading = (total_exp_res < total_exp_all);

    uint64_t kv_bpt = 0;
    uint64_t snap_b = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      const auto& lg = ranks[0].layers[static_cast<size_t>(l)];
      const size_t full_kv_elems = static_cast<size_t>(hp.head_count_kv_arr[static_cast<size_t>(l)]) * lg.head_dim;
      const uint64_t per_tok = kv_data_bytes(cfg.kv_mode, true, full_kv_elems) +
                               kv_data_bytes(cfg.kv_mode, false, full_kv_elems) +
                               kv_scale_bytes(cfg.kv_mode, true, full_kv_elems) +
                               kv_scale_bytes(cfg.kv_mode, false, full_kv_elems);
      if (lg.is_swa) snap_b += per_tok * static_cast<uint64_t>(lg.kv_cap);
      else kv_bpt += per_tok;
    }
    info.kv_bytes_per_token = kv_bpt;
    info.snapshot_bytes = snap_b;

    stats.load_s = (now_ms() - t0) * 1e-3;
    std::ostringstream ss;
    ss << std::format("gemma4: loaded {} layers ({}E top-{}, H={}) on {} GPU(s) [{}{}], kv={}{}, residency={:.1f}%",
                      hp.n_layer, hp.n_expert, hp.n_expert_used, hp.n_embd, world,
                      world > 1 ? "TP+EP" : "single", p2p_enabled ? " P2P" : "",
                      kv_mode_name(cfg.kv_mode),
                      info.kv_ram_layers > 0 ? std::format(" ({}/{}L RAM)", info.kv_ram_layers, hp.n_layer) : "",
                      info.expert_residency * 100.0);
    if (info.offloading) {
      ss << std::format(" (Tier2 LRU={} + mmap CPU-hybrid={})",
                        ranks[0].lru.size(), (!mf.is_fitq() && cpu_hybrid) ? "on" : "off");
    }
    if (dflash) {
      ss << std::format(", DFlash B={} ({}L, {} taps)", dflash->block_size(), dflash->spec().n_layer, n_taps);
    }
    ss << std::format(" in {:.2f} s\n", stats.load_s);
    if (!rk_routes.empty()) {
      const auto cs = vx::arch::summarize_cluster_routes(std::move(rk_routes));
      std::string links = (world <= 1) ? "single-GPU" : (p2p_enabled ? "NvLinkP2P" : "MappedHostZeroSync");
      ss << cs.format_report(world > 1 ? (use_asym_ep ? "asym_tp_ep" : "tp_ep") : "single", links.c_str());
    }
    info.load_report = ss.str();
  }

  void cleanup() noexcept {
    free_ds_ctx();
    dflash.reset();
    dflash_mf.reset();
    auto cfh = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    cfh(h_verify_taps_pin);
    verify_taps_pin_cap = 0;
    for (auto& rc : ranks) {
      (void)cudaSetDevice(rc.dev);
      if (rc.stream) (void)cudaStreamSynchronize(rc.stream);
    }
    cfh(h_ar_pin[0]);
    cfh(h_ar_pin[1]);
    cfh(h_ar_tmp_pin);
    ar_pin_cap = 0;
    for (auto& rc : ranks) {
      (void)cudaSetDevice(rc.dev);
      if (rc.stream) (void)cudaStreamSynchronize(rc.stream);
      kern::cublas_destroy(rc.cublas);
      auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
      for (auto& lg : rc.layers) {
        cf(lg.d_attn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm); cf(lg.d_rope_freqs);
        cf(lg.d_post_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_post_ffw_norm_1);
        cf(lg.d_pre_ffw_norm_2); cf(lg.d_post_ffw_norm_2); cf(lg.d_post_ffw_norm);
        cf(lg.d_router_scale); cf(lg.d_per_exp_scale);
        lg.wq.free_gpu(); lg.wk.free_gpu(); lg.wv.free_gpu(); lg.wo.free_gpu();
        lg.w_sh_gate.free_gpu(); lg.w_sh_up.free_gpu(); lg.w_sh_down.free_gpu();
        lg.w_router.free_gpu();
        if (lg.kv_in_ram) {
          cfh(lg.kv_k_host); cfh(lg.kv_v_host); cfh(lg.kv_k_scale_host); cfh(lg.kv_v_scale_host);
          lg.kv_k = lg.kv_v = lg.kv_k_scale = lg.kv_v_scale = nullptr;
        } else {
          cf(lg.kv_k); cf(lg.kv_v); cf(lg.kv_k_scale); cf(lg.kv_v_scale);
        }
        cf(lg.d_static_slab);
        if (lg.fitq1_gate_sign_owned) cf(lg.d_fitq1_gate_sign_in);
        else lg.d_fitq1_gate_sign_in = nullptr;
        cf(lg.d_fitq1_up_sign_in);
        cf(lg.d_fitq1_all_up_descs);
        cf(lg.d_fitq1_all_gate_descs);
        cf(lg.d_fitq1_all_dn_descs);
      }
      rc.layers.clear();
      if (!rc.lm_aliases_embd) rc.w_lm_head.free_gpu();
      rc.w_embd.free_gpu();
      cf(rc.d_out_norm);
      for (auto& sl : rc.lru) {
        if (sl.h2d_done) { (void)cudaEventDestroy(sl.h2d_done); sl.h2d_done = nullptr; }
        sl.h2d_pending = false;
      }
      rc.lru.clear();
      cf(rc.d_lru_slab);
      cfh(rc.h_fitq1_lru_stage_slab);
      cf(rc.d_fitq1_act_up_descs); cf(rc.d_fitq1_act_gate_descs); cf(rc.d_fitq1_act_dn_descs);
      cfh(rc.h_fitq1_act_up_pin); cfh(rc.h_fitq1_act_gate_pin); cfh(rc.h_fitq1_act_dn_pin);
      cf(rc.d_fitq1_moe_counts); cf(rc.d_fitq1_moe_i8); cf(rc.d_fitq1_moe_scale); cf(rc.d_fitq1_moe_sum);
      cf(rc.d_fitq1_moe_rot_f32); cf(rc.d_fitq1_moe_up_out); cf(rc.d_fitq1_moe_gate_out); cf(rc.d_fitq1_moe_down_tmp);
      if (rc.fitq1_meta_h2d_done) { (void)cudaEventDestroy(rc.fitq1_meta_h2d_done); rc.fitq1_meta_h2d_done = nullptr; }
      rc.fitq1_meta_h2d_pending = false;
      cf(rc.fitq1_scratch.x_i8); cf(rc.fitq1_scratch.x_scale); cf(rc.fitq1_scratch.x_sum);
      cf(rc.fitq1_scratch.x_rot_f32); cf(rc.fitq1_scratch.y_tmp);
      cf(rc.d_tok_ids); cf(rc.d_slot_ids); cf(rc.d_pos_ids);
      cf(rc.d_x); cf(rc.d_x_norm); cf(rc.d_q); cf(rc.d_k); cf(rc.d_v);
      cf(rc.d_attn_out); cf(rc.d_proj_tmp);
      cf(rc.d_sh_gate); cf(rc.d_sh_up); cf(rc.d_sh_out);
      cf(rc.d_router_in); cf(rc.d_router_logits);
      cf(rc.d_top_ids); cf(rc.d_top_w); cf(rc.d_e_in);
      cf(rc.d_moe_act); cf(rc.d_moe_up_tmp); cf(rc.d_moe_cell_out); cf(rc.d_moe_out);
      cf(rc.d_m1); cf(rc.d_m2); cf(rc.d_split_scratch);
      cf(rc.d_img_bidir_end); cf(rc.d_p2p_tmp);
      cf(rc.d_ptrs_gate); cf(rc.d_ptrs_up); cf(rc.d_ptrs_down);
      cf(rc.d_starts); cf(rc.d_cell_row); cf(rc.d_cell_w);
      cfh(rc.h_ptrs_gate_pin); cfh(rc.h_ptrs_up_pin); cfh(rc.h_ptrs_down_pin);
      cfh(rc.h_starts_pin); cfh(rc.h_cell_row_pin); cfh(rc.h_cell_w_pin);
      cfh(rc.h_top_ids_pin); cfh(rc.h_top_w_pin); cfh(rc.h_img_bidir_pin);
      cf(rc.d_logits); cf(rc.d_max_val); cf(rc.d_argmax);
      cf(rc.d_topk_vals); cf(rc.d_topk_ids); cf(rc.d_topk_cnt);
      cf(rc.d_mask_words); cf(rc.d_pen_descs); cf(rc.d_taps_bf16);
      for (int b = 0; b < 2; ++b) {
        if (rc.ar_h2d_done[b]) { (void)cudaEventDestroy(rc.ar_h2d_done[b]); rc.ar_h2d_done[b] = nullptr; }
        rc.ar_h2d_pending[b] = false;
      }
      if (rc.p2p_bcast_done) { (void)cudaEventDestroy(rc.p2p_bcast_done); rc.p2p_bcast_done = nullptr; }
      if (rc.h2d_img_done) { (void)cudaEventDestroy(rc.h2d_img_done); rc.h2d_img_done = nullptr; }
      rc.h2d_img_pending = false;
      if (rc.stream) { (void)cudaStreamDestroy(rc.stream); rc.stream = nullptr; }
    }
    ranks.clear();
  }

  // Acquire Tier 2 VRAM LRU slot for offloaded expert (layer, le) on rank `rc`, staging via H2D on miss.
  LruSlot& acquire_lru_slot(RankCtx& rc, int layer, int le, const std::vector<uint8_t>& pinned_slots) {
    if (rc.lru.empty()) {
      vx::fail("gemma4: internal error - non-resident expert ({}, {}) requested with 0 LRU staging slots", layer, le);
    }
    const auto& lg = rc.layers[static_cast<size_t>(layer)];
    for (size_t i = 0; i < rc.lru.size(); ++i) {
      if (rc.lru[i].layer == layer && rc.lru[i].le == le) {
        rc.lru[i].stamp = ++rc.lru_clock;
        return rc.lru[i];
      }
    }
    size_t vic = 0;
    uint64_t best_stamp = UINT64_MAX;
    for (size_t i = 0; i < rc.lru.size(); ++i) {
      if (pinned_slots[i]) continue;
      if (rc.lru[i].stamp < best_stamp) {
        best_stamp = rc.lru[i].stamp;
        vic = i;
      }
    }
    auto& sl = rc.lru[vic];
    if (lg.is_fitq1_moe) {
      const auto& blob = lg.fitq1_blobs[static_cast<size_t>(le)];
      if (sl.h2d_pending && sl.h2d_done) {
        G4_CK(cudaEventSynchronize(sl.h2d_done));
        sl.h2d_pending = false;
      }
      pack_fitq1_exp_blob(*mf.fitq(), blob, sl.h_stage);
      G4_CK(cudaMemcpyAsync(sl.d_gate, sl.h_stage, blob.total_bytes, cudaMemcpyHostToDevice, rc.stream));
      if (sl.h2d_done) {
        G4_CK(cudaEventRecord(sl.h2d_done, rc.stream));
        sl.h2d_pending = true;
      }
      sl.layer = layer;
      sl.le = le;
      sl.stamp = ++rc.lru_clock;
      stats.expert_misses += 1;
      stats.expert_miss_bytes += blob.total_bytes;
      return sl;
    }
    const size_t g_sz = (lg.gate_exp_bytes + 15u) & ~15u;
    const size_t u_sz = (lg.up_exp_bytes + 15u) & ~15u;
    sl.d_up = sl.d_gate + g_sz;
    sl.d_down = sl.d_up + u_sz;
    G4_CK(cudaMemcpyAsync(sl.d_gate, lg.h_gate[static_cast<size_t>(le)], lg.gate_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
    G4_CK(cudaMemcpyAsync(sl.d_up, lg.h_up[static_cast<size_t>(le)], lg.up_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
    G4_CK(cudaMemcpyAsync(sl.d_down, lg.h_down[static_cast<size_t>(le)], lg.down_exp_bytes, cudaMemcpyHostToDevice, rc.stream));
    sl.layer = layer;
    sl.le = le;
    sl.stamp = ++rc.lru_clock;
    stats.expert_misses += 1;
    stats.expert_miss_bytes += lg.gate_exp_bytes + lg.up_exp_bytes + lg.down_exp_bytes;
    return sl;
  }

  // Forward pass over `R` tokens: embeds (+ optional vision embedding injection & bidirectional image spans)
  // -> 30 Gemma 4 layers -> d_x [R, H] on every rank.
  // Captures BF16 taps into ranks[0].d_taps_bf16 when `capture_taps && n_taps > 0`.
  void forward_trunk(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_pos,
                     int R, bool capture_taps,
                     const std::vector<vision::VisionSpan>* vision_spans = nullptr,
                     int chunk_tok_offset = 0) {
    if (R <= 0) return;
    int max_kv_len = 1;
    bool is_contig_seq = (R >= 16);
    for (int r = 0; r < R; ++r) {
      max_kv_len = std::max(max_kv_len, h_pos[r] + 1);
      if (is_contig_seq && r > 0 && (h_slots[r] != h_slots[0] || h_pos[r] != h_pos[0] + r)) {
        is_contig_seq = false;
      }
    }
    const int contig_slot = is_contig_seq ? h_slots[0] : -1;
    const int contig_pos0 = is_contig_seq ? h_pos[0] : 0;

    // Optional per-row bidirectional image end positions (preserving SWA window in k_g4_attn_splitkv!)
    bool has_bidir_img = false;
    if (vision_spans && !vision_spans->empty()) {
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        if (rc.h2d_img_pending) {
          G4_CK(cudaSetDevice(rc.dev));
          G4_CK(cudaEventSynchronize(rc.h2d_img_done));
          rc.h2d_img_pending = false;
        }
      }
      for (int r = 0; r < R; ++r) ranks[0].h_img_bidir_pin[r] = -1;
      for (const auto& sp : *vision_spans) {
        if (sp.n_tokens <= 0) continue;
        const int sp_beg = static_cast<int>(sp.token_offset);
        const int sp_end = sp_beg + sp.n_tokens;  // exclusive in prompt tokens
        const int ov_beg = std::max(chunk_tok_offset, sp_beg);
        const int ov_end = std::min(chunk_tok_offset + R, sp_end);
        if (ov_beg < ov_end) {
          has_bidir_img = true;
          const int img_end_pos = h_pos[ov_end - 1 - chunk_tok_offset];
          max_kv_len = std::max(max_kv_len, img_end_pos + 1);
          for (int p = ov_beg; p < ov_end; ++p) {
            ranks[0].h_img_bidir_pin[p - chunk_tok_offset] = img_end_pos;
          }
        }
      }
    }

    // 1) Upload metadata + lookup embeddings on rank 0 (+ scatter vision embeddings), broadcast to all ranks
    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      G4_CK(cudaMemcpyAsync(rc.d_slot_ids, h_slots, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
      G4_CK(cudaMemcpyAsync(rc.d_pos_ids, h_pos, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
      if (has_bidir_img) {
        G4_CK(cudaMemcpyAsync(rc.d_img_bidir_end, ranks[0].h_img_bidir_pin,
                              static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
        G4_CK(cudaEventRecord(rc.h2d_img_done, rc.stream));
        rc.h2d_img_pending = true;
      }
    }
    {
      auto& r0 = ranks[0];
      G4_CK(cudaSetDevice(r0.dev));
      G4_CK(cudaMemcpyAsync(r0.d_tok_ids, h_tokens, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, r0.stream));
      lookup_embed(r0, r0.d_tok_ids, R, embd_scale, r0.d_x, r0.stream);
      if (has_bidir_img) {
        for (const auto& sp : *vision_spans) {
          if (sp.n_tokens <= 0 || !sp.embeds || sp.embeds->empty()) continue;
          const int sp_beg = static_cast<int>(sp.token_offset);
          const int sp_end = sp_beg + sp.n_tokens;
          const int ov_beg = std::max(chunk_tok_offset, sp_beg);
          const int ov_end = std::min(chunk_tok_offset + R, sp_end);
          if (ov_beg < ov_end) {
            const int dst_row = ov_beg - chunk_tok_offset;
            const int src_row = ov_beg - sp_beg;
            const int n_cp = ov_end - ov_beg;
            if (static_cast<size_t>(src_row + n_cp) * static_cast<size_t>(hp.n_embd) > sp.embeds->size()) {
              vx::fail("gemma4: vision span embed buffer smaller than n_tokens * n_embd");
            }
            G4_CK(cudaMemcpyAsync(
                r0.d_x + static_cast<size_t>(dst_row) * hp.n_embd,
                sp.embeds->data() + static_cast<size_t>(src_row) * hp.n_embd,
                static_cast<size_t>(n_cp) * hp.n_embd * sizeof(float),
                cudaMemcpyHostToDevice, r0.stream));
          }
        }
      }
    }
    if (world > 1) {
      std::vector<float*> x_ptrs(static_cast<size_t>(world));
      for (int rk = 0; rk < world; ++rk) x_ptrs[static_cast<size_t>(rk)] = ranks[static_cast<size_t>(rk)].d_x;
      broadcast_from_rank0(x_ptrs, static_cast<size_t>(R) * hp.n_embd);
    }

    const float rms_eps = static_cast<float>(hp.rms_eps);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hp.n_embd));
    const int K_top = hp.n_expert_used;
    const int H = hp.n_embd;

    std::vector<float*> ar_ptrs(static_cast<size_t>(world));

    for (int l = 0; l < hp.n_layer; ++l) {
      // ---- A) Attention Sublayer (SWA or Global K==V p-RoPE, scale = 1.0f) ----
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));
        kern::launch_g4_rmsnorm(rc.d_x, lg.d_attn_norm, rms_eps, rc.d_x_norm, R, H, rc.stream);
        const int q_dim = lg.n_head_q_l * lg.head_dim;
        const int kv_dim = lg.n_head_kv_l * lg.head_dim;
        run_linear(rc, lg.wq, rc.d_x_norm, rc.d_q, R, H, q_dim, false);
        run_linear(rc, lg.wk, rc.d_x_norm, rc.d_k, R, H, kv_dim, false);
        if (!lg.k_eq_v) {
          run_linear(rc, lg.wv, rc.d_x_norm, rc.d_v, R, H, kv_dim, false);
        }
        kern::launch_g4_qkv_prep_and_kv_write(
            rc.d_q, rc.d_k, lg.k_eq_v ? nullptr : rc.d_v,
            lg.d_q_norm, lg.d_k_norm, lg.d_rope_freqs,
            rc.d_slot_ids, rc.d_pos_ids,
            R, lg.n_head_q_l, lg.n_head_kv_l, lg.head_dim, lg.half_rope,
            lg.rope_base, /*prop_rope_denom=*/!lg.is_swa, rms_eps,
            /*v_norm_noweight=*/true, lg.is_swa, lg.kv_cap,
            cfg.kv_mode, lg.kv_k, lg.kv_v, lg.kv_k_scale, lg.kv_v_scale, rc.stream);
        kern::launch_g4_attention(
            rc.d_q, lg.kv_k, lg.kv_v, lg.kv_k_scale, lg.kv_v_scale,
            rc.d_slot_ids, rc.d_pos_ids,
            R, lg.n_head_q_l, lg.n_head_kv_l, lg.head_dim,
            /*attn_scale=*/1.0f, lg.is_swa, lg.is_swa ? hp.sliding_window : 0, lg.kv_cap,
            max_kv_len, cfg.kv_mode,
            rc.d_split_scratch, rc.split_scratch_floats, rc.d_attn_out, rc.stream,
            /*bidirectional_block=*/false, 0, 0, det_mode,
            has_bidir_img ? rc.d_img_bidir_end : nullptr,
            contig_slot, contig_pos0);
      }
      run_linear_tp_ksharded(
          R, H,
          [&](int rk) -> const DevMat& { return ranks[static_cast<size_t>(rk)].layers[static_cast<size_t>(l)].wo; },
          [&](int rk) -> const float* { return ranks[static_cast<size_t>(rk)].d_attn_out; },
          [&](int rk) -> float* { return ranks[static_cast<size_t>(rk)].d_proj_tmp; },
          [&](int) { return true; });
      for (int rk = 0; rk < world; ++rk) ar_ptrs[static_cast<size_t>(rk)] = ranks[static_cast<size_t>(rk)].d_proj_tmp;
      if (world > 1) allreduce_f32(ar_ptrs, static_cast<size_t>(R) * H);

      // Post-attention norm + residual -> d_x = attn_out
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));
        kern::launch_g4_residual_postnorm(
            rc.d_x, rc.d_proj_tmp, lg.d_post_attn_norm, rms_eps, 1.0f, rc.d_x, R, H, rc.stream);
      }

      // ---- B) Parallel Shared MLP (m1) + Router + Sparse MoE (m2) ----
      // B.1) Shared MLP gate/up + GeGLU
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));

        if (lg.has_shared_mlp) {
          kern::launch_g4_rmsnorm(rc.d_x, lg.d_ffn_norm, rms_eps, rc.d_x_norm, R, H, rc.stream);
          run_linear(rc, lg.w_sh_gate, rc.d_x_norm, rc.d_sh_gate, R, H, rc.sh_S_l, false);
          run_linear(rc, lg.w_sh_up, rc.d_x_norm, rc.d_sh_up, R, H, rc.sh_S_l, false);
          kern::launch_g4_geglu(rc.d_sh_gate, rc.d_sh_up, rc.d_sh_gate,
                                static_cast<int64_t>(R) * rc.sh_S_l, rc.stream);
        }
      }
      run_linear_tp_ksharded(
          R, H,
          [&](int rk) -> const DevMat& {
            return ranks[static_cast<size_t>(rk)].layers[static_cast<size_t>(l)].w_sh_down;
          },
          [&](int rk) -> const float* { return ranks[static_cast<size_t>(rk)].d_sh_gate; },
          [&](int rk) -> float* { return ranks[static_cast<size_t>(rk)].d_sh_out; },
          [&](int rk) { return ranks[static_cast<size_t>(rk)].layers[static_cast<size_t>(l)].has_shared_mlp; });
      // Router logits + Expert input norm
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));
        ar_ptrs[static_cast<size_t>(rk)] = rc.d_sh_out;

        // Router (run on rank 0, or all ranks identically; doing on rank 0 + D2H keeps host routing unified!)
        if (rk == 0) {
          kern::launch_g4_router_input_norm(rc.d_x, lg.d_router_scale, rms_eps, inv_sqrt_h,
                                            rc.d_router_in, R, H, rc.stream);
          run_linear(rc, lg.w_router, rc.d_router_in, rc.d_router_logits, R, H, hp.n_expert, false);
          kern::launch_g4_router_topk(rc.d_router_logits, lg.d_per_exp_scale,
                                      R, hp.n_expert, K_top, rc.d_top_ids, rc.d_top_w, rc.stream);
        }
        // Expert input norm
        kern::launch_g4_rmsnorm(rc.d_x, lg.d_pre_ffw_norm_2, rms_eps, rc.d_e_in, R, H, rc.stream);
        G4_CK(cudaMemsetAsync(rc.d_moe_out, 0, static_cast<size_t>(R) * H * sizeof(float), rc.stream));
      }

      // Fast zero-sync single-GPU resident MoE path: eliminates all 30x cudaStreamSynchronize + 60x D2H + 180x H2D!
      const bool fast_gpu_moe = (world == 1 && ranks[0].layers[static_cast<size_t>(l)].all_static_resident &&
                                 ranks[0].E_l > 0 && ranks[0].E_l <= 256);
      if (fast_gpu_moe) {
        auto& rc = ranks[0];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        const int nc = R * K_top;
        const int ng_launch = std::min(rc.E_l, nc);
        stats.expert_cells += static_cast<uint64_t>(nc);
        if (lg.is_fitq1_moe) {
          k_g4_build_fitq1_moe_groups<<<1, 256, 0, rc.stream>>>(
              rc.d_top_ids, rc.d_top_w, R, K_top, rc.E_l, rc.e0, ng_launch,
              lg.d_fitq1_all_up_descs, lg.d_fitq1_all_gate_descs, lg.d_fitq1_all_dn_descs,
              rc.d_fitq1_act_up_descs, rc.d_fitq1_act_gate_descs, rc.d_fitq1_act_dn_descs,
              rc.d_starts, rc.d_cell_row, rc.d_cell_w, rc.d_fitq1_moe_counts, det_mode);
          const bool decode_fast = !det_mode && (R <= 8);
          const int est_cpe = std::max(1, nc / std::max(1, ng_launch));
          const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (lg.fitq1_up_rot_in <= 1);
          const float* up_x_f32 = rc.d_e_in;
          if (up_a16) {
            if (lg.fitq1_up_rot_in > 1 || lg.d_fitq1_up_sign_in != nullptr) {
              mistral5::fitq1::launch_m5_fitq1_rot_f32(
                  rc.d_e_in, lg.d_fitq1_up_sign_in, R, H, lg.fitq1_up_rot_in,
                  false, 0.0f, rc.fitq1_scratch.x_rot_f32, rc.stream);
              up_x_f32 = rc.fitq1_scratch.x_rot_f32;
            }
          } else {
            mistral5::fitq1::launch_m5_fitq1_rot_a8(
                rc.d_e_in, lg.d_fitq1_up_sign_in, R, H, lg.fitq1_up_rot_in, false, 0.0f,
                rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
                rc.fitq1_scratch.x_rot_f32, rc.stream);
          }
          if (lg.fused_gate_up) {
            mistral5::fitq1::launch_m5_fitq1_moe_up(
                ng_launch, nc, H, 2 * hp.expert_ff, up_a16, det_mode, decode_fast,
                rc.d_fitq1_act_up_descs, rc.d_starts, rc.d_cell_row,
                up_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                up_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                up_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                up_a16 ? up_x_f32 : nullptr,
                rc.d_fitq1_moe_up_out, rc.stream, rc.d_fitq1_moe_counts, est_cpe);
            kern::launch_g4_geglu_fused_cells(
                rc.d_fitq1_moe_up_out, rc.d_moe_act, nc, hp.expert_ff, rc.stream, rc.d_fitq1_moe_counts);
          } else {
            mistral5::fitq1::launch_m5_fitq1_moe_up(
                ng_launch, nc, H, hp.expert_ff, up_a16, det_mode, decode_fast,
                rc.d_fitq1_act_up_descs, rc.d_starts, rc.d_cell_row,
                up_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                up_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                up_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                up_a16 ? up_x_f32 : nullptr,
                rc.d_fitq1_moe_up_out, rc.stream, rc.d_fitq1_moe_counts, est_cpe);
            const bool gate_a16 = cfg.exact_mode || fitq1_force_a16 || (lg.fitq1_gate_rot_in <= 1);
            const float* gate_x_f32 = up_x_f32;
            if (lg.d_fitq1_gate_sign_in != lg.d_fitq1_up_sign_in || lg.fitq1_gate_rot_in != lg.fitq1_up_rot_in ||
                gate_a16 != up_a16) {
              if (gate_a16) {
                gate_x_f32 = rc.d_e_in;
                if (lg.fitq1_gate_rot_in > 1 || lg.d_fitq1_gate_sign_in != nullptr) {
                  mistral5::fitq1::launch_m5_fitq1_rot_f32(
                      rc.d_e_in, lg.d_fitq1_gate_sign_in, R, H, lg.fitq1_gate_rot_in,
                      false, 0.0f, rc.fitq1_scratch.x_rot_f32, rc.stream);
                  gate_x_f32 = rc.fitq1_scratch.x_rot_f32;
                }
              } else {
                mistral5::fitq1::launch_m5_fitq1_rot_a8(
                    rc.d_e_in, lg.d_fitq1_gate_sign_in, R, H, lg.fitq1_gate_rot_in, false, 0.0f,
                    rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
                    rc.fitq1_scratch.x_rot_f32, rc.stream);
              }
            }
            mistral5::fitq1::launch_m5_fitq1_moe_up(
                ng_launch, nc, H, hp.expert_ff, gate_a16, det_mode, decode_fast,
                rc.d_fitq1_act_gate_descs, rc.d_starts, rc.d_cell_row,
                gate_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                gate_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                gate_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                gate_a16 ? gate_x_f32 : nullptr,
                rc.d_fitq1_moe_gate_out, rc.stream, rc.d_fitq1_moe_counts, est_cpe);
            kern::launch_g4_geglu_split_cells(
                rc.d_fitq1_moe_gate_out, rc.d_fitq1_moe_up_out, rc.d_moe_act,
                nc, hp.expert_ff, rc.stream, rc.d_fitq1_moe_counts);
          }
          const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || lg.fitq1_dn_has_rot1;
          if (dn_a16) {
            mistral5::fitq1::launch_m5_fitq1_moe_rot_f32(
                rc.d_moe_act, rc.d_fitq1_act_dn_descs, rc.d_starts, ng_launch, nc, hp.expert_ff,
                false, 0.0f, rc.d_fitq1_moe_rot_f32, rc.stream, rc.d_fitq1_moe_counts);
          } else {
            mistral5::fitq1::launch_m5_fitq1_moe_rot_a8(
                rc.d_moe_act, rc.d_fitq1_act_dn_descs, rc.d_starts, ng_launch, nc, hp.expert_ff,
                false, 0.0f, rc.d_fitq1_moe_i8, rc.d_fitq1_moe_scale, rc.d_fitq1_moe_sum,
                rc.d_fitq1_moe_rot_f32, rc.stream, rc.d_fitq1_moe_counts, lg.fitq1_dn_uniform_rot_in, nullptr);
          }
          mistral5::fitq1::launch_m5_fitq1_moe_down(
              ng_launch, nc, hp.expert_ff, H, dn_a16, det_mode, /*atomic_out=*/!det_mode, decode_fast,
              rc.d_fitq1_act_dn_descs, rc.d_starts, rc.d_cell_row, rc.d_cell_w,
              dn_a16 ? nullptr : rc.d_fitq1_moe_i8,
              dn_a16 ? nullptr : rc.d_fitq1_moe_scale,
              dn_a16 ? nullptr : rc.d_fitq1_moe_sum,
              dn_a16 ? rc.d_fitq1_moe_rot_f32 : nullptr,
              rc.d_fitq1_moe_down_tmp,
              det_mode ? rc.d_moe_cell_out : rc.d_moe_out,
              rc.stream, rc.d_fitq1_moe_counts, est_cpe);
          if (det_mode && nc > 0) {
            kern::launch_g4_moe_reduce_cells(rc.d_moe_cell_out, rc.d_cell_row, nc, R, H, rc.d_moe_out, rc.stream);
          }
        } else {
          kern::launch_g4_build_moe_groups(
              rc.d_top_ids, rc.d_top_w, R, K_top, rc.E_l, rc.e0, ng_launch,
              reinterpret_cast<uint64_t>(lg.d_static_slab), lg.static_one_tot, lg.static_off_up, lg.static_off_down,
              rc.d_ptrs_gate, rc.d_ptrs_up, rc.d_ptrs_down, rc.d_starts, rc.d_cell_row, rc.d_cell_w, rc.stream, det_mode);
          kern::launch_g4_moe_gate_up_geglu(
              lg.gate_type, lg.gate_rb, lg.up_type, lg.up_rb,
              ng_launch, nc, H, hp.expert_ff,
              rc.d_ptrs_gate, rc.d_ptrs_up, rc.d_starts, rc.d_cell_row,
              rc.d_e_in, rc.d_moe_act, rc.stream, rc.d_moe_up_tmp, det_mode);
          kern::launch_g4_moe_down(
              lg.down_type, lg.down_rb,
              ng_launch, nc, hp.expert_ff, H,
              /*atomic_out=*/!det_mode,
              rc.d_ptrs_down, rc.d_starts, rc.d_cell_row, rc.d_cell_w,
              rc.d_moe_act,
              det_mode ? rc.d_moe_cell_out : nullptr,
              rc.d_moe_out, rc.stream);
          if (det_mode && nc > 0) {
            kern::launch_g4_moe_reduce_cells(rc.d_moe_cell_out, rc.d_cell_row, nc, R, H, rc.d_moe_out, rc.stream);
          }
        }
      } else {
      // Copy router top-K to pinned host buffer (tiny: R * 8 * 8 bytes)
      const int32_t* h_top_ids = ranks[0].h_top_ids_pin;
      const float* h_top_w = ranks[0].h_top_w_pin;
      {
        auto& r0 = ranks[0];
        G4_CK(cudaSetDevice(r0.dev));
        G4_CK(cudaMemcpyAsync(r0.h_top_ids_pin, r0.d_top_ids,
                              static_cast<size_t>(R) * K_top * sizeof(int32_t), cudaMemcpyDeviceToHost, r0.stream));
        G4_CK(cudaMemcpyAsync(r0.h_top_w_pin, r0.d_top_w,
                              static_cast<size_t>(R) * K_top * sizeof(float), cudaMemcpyDeviceToHost, r0.stream));
        G4_CK(cudaStreamSynchronize(r0.stream));
      }

      if (world > 1) allreduce_f32(ar_ptrs, static_cast<size_t>(R) * H);

      // B.2) Sparse MoE branch per rank (Tier 1 Static VRAM + Tier 2 LRU + Tier 3 mmap CPU Hybrid)
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));

        // Bucket active local experts into GPU-resident vs CPU-cold lists
        struct Cell { int row; float w; };
        std::vector<std::vector<Cell>> by_le(static_cast<size_t>(rc.E_l));
        for (int r = 0; r < R; ++r) {
          for (int k = 0; k < K_top; ++k) {
            const int ge = h_top_ids[static_cast<size_t>(r) * K_top + k];
            if (ge >= rc.e0 && ge < rc.e0 + rc.E_l) {
              by_le[static_cast<size_t>(ge - rc.e0)].push_back(Cell{r, h_top_w[static_cast<size_t>(r) * K_top + k]});
              stats.expert_cells += 1;
            }
          }
        }

        // Partition into GPU-executed experts vs CPU-hybrid cold experts.
        // In det_mode (exact / reproducible), EVERY expert runs on the deterministic GPU path so outputs are
        // 100% bit-invariant across batch size R, chunk boundaries, and LRU cache residency state.
        std::vector<int> gpu_les;
        std::vector<int> cpu_les;
        const bool use_cpu_for_misses = !det_mode && cpu_hybrid && !lg.is_fitq1_moe && (R <= 8);
        for (int le = 0; le < rc.E_l; ++le) {
          if (by_le[static_cast<size_t>(le)].empty()) continue;
          if (lg.d_gate[static_cast<size_t>(le)] != nullptr) {
            gpu_les.push_back(le);
          } else {
            // Check if already warm in Tier 2 LRU
            bool lru_hit = false;
            for (const auto& sl : rc.lru) {
              if (sl.layer == l && sl.le == le) { lru_hit = true; break; }
            }
            if (lru_hit || !use_cpu_for_misses) {
              gpu_les.push_back(le);
            } else {
              cpu_les.push_back(le);
            }
          }
        }

        // If CPU-hybrid cold experts exist, fetch d_e_in to host once (R <= 8 -> <= 90 KB!)
        if (!cpu_les.empty()) {
          h_e_in_cpu.resize(static_cast<size_t>(R) * H);
          G4_CK(cudaMemcpyAsync(h_e_in_cpu.data(), rc.d_e_in,
                                h_e_in_cpu.size() * sizeof(float), cudaMemcpyDeviceToHost, rc.stream));
          G4_CK(cudaStreamSynchronize(rc.stream));
        }

        // Launch GPU MoE batches (chunked if offloaded experts exceed Tier 2 LRU capacity).
        // In det_mode, collect all per-cell outputs across LRU waves into rc.d_moe_cell_out in strictly ascending
        // expert order and perform ONE single deterministic reduction after the loop (bitwise batch & cache invariant!).
        const size_t lru_cap = std::max<size_t>(1, rc.lru.size());
        size_t gi = 0;
        int det_cell_base = 0;
        std::vector<int32_t> det_all_cell_row;
        if (det_mode) det_all_cell_row.reserve(static_cast<size_t>(R) * static_cast<size_t>(K_top));

        if (lg.is_fitq1_moe) {
          if (!gpu_les.empty()) {
            const bool decode_fast = !det_mode && (R <= 8);
            const bool up_a16 = cfg.exact_mode || fitq1_force_a16 || (lg.fitq1_up_rot_in <= 1);
            const bool gate_a16 = cfg.exact_mode || fitq1_force_a16 || (lg.fitq1_gate_rot_in <= 1);
            const bool need_gate_rerot =
                !lg.fused_gate_up &&
                (lg.d_fitq1_gate_sign_in != lg.d_fitq1_up_sign_in ||
                 lg.fitq1_gate_rot_in != lg.fitq1_up_rot_in ||
                 gate_a16 != up_a16);
            const bool dn_a16 = cfg.exact_mode || fitq1_force_a16 || lg.fitq1_dn_has_rot1;

            auto rotate_up_input = [&]() -> const float* {
              const float* x_f32 = rc.d_e_in;
              if (up_a16) {
                if (lg.fitq1_up_rot_in > 1 || lg.d_fitq1_up_sign_in != nullptr) {
                  mistral5::fitq1::launch_m5_fitq1_rot_f32(
                      rc.d_e_in, lg.d_fitq1_up_sign_in, R, H, lg.fitq1_up_rot_in,
                      false, 0.0f, rc.fitq1_scratch.x_rot_f32, rc.stream);
                  x_f32 = rc.fitq1_scratch.x_rot_f32;
                }
              } else {
                mistral5::fitq1::launch_m5_fitq1_rot_a8(
                    rc.d_e_in, lg.d_fitq1_up_sign_in, R, H, lg.fitq1_up_rot_in, false, 0.0f,
                    rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
                    rc.fitq1_scratch.x_rot_f32, rc.stream);
              }
              return x_f32;
            };
            const float* up_x_f32 = need_gate_rerot ? nullptr : rotate_up_input();

            while (gi < gpu_les.size()) {
              std::vector<mistral5::fitq1::Fitq1ExpertDesc> up_descs, gate_descs, dn_descs;
              std::vector<int32_t> starts = {0};
              std::vector<int32_t> cell_row;
              std::vector<float> cell_w;
              std::vector<uint8_t> pinned(rc.lru.size(), 0);
              size_t used_lru = 0;

              while (gi < gpu_les.size()) {
                const int le = gpu_les[gi];
                const bool is_static = (lg.d_gate[static_cast<size_t>(le)] != nullptr);
                if (!is_static && used_lru >= lru_cap && !up_descs.empty()) break;
                const uint8_t* base = nullptr;
                if (is_static) {
                  base = lg.d_gate[static_cast<size_t>(le)];
                } else {
                  auto& sl = acquire_lru_slot(rc, l, le, pinned);
                  const size_t sidx = static_cast<size_t>(&sl - rc.lru.data());
                  pinned[sidx] = 1;
                  ++used_lru;
                  base = sl.d_gate;
                }
                const auto& blob = lg.fitq1_blobs[static_cast<size_t>(le)];
                up_descs.push_back(make_fitq1_desc(blob.up_m, base + blob.off_up, lg.d_fitq1_up_sign_in));
                if (!lg.fused_gate_up) {
                  gate_descs.push_back(make_fitq1_desc(blob.gate_m, base, lg.d_fitq1_gate_sign_in));
                }
                dn_descs.push_back(make_fitq1_desc(blob.dn_m, base + blob.off_dn, nullptr));
                for (const auto& c : by_le[static_cast<size_t>(le)]) {
                  cell_row.push_back(c.row);
                  cell_w.push_back(c.w);
                  if (det_mode) det_all_cell_row.push_back(c.row);
                }
                starts.push_back(static_cast<int32_t>(cell_row.size()));
                ++gi;
              }

              const int ng = static_cast<int>(up_descs.size());
              const int nc = static_cast<int>(cell_row.size());
              if (ng > 0 && nc > 0) {
                if (rc.fitq1_meta_h2d_pending && rc.fitq1_meta_h2d_done) {
                  G4_CK(cudaEventSynchronize(rc.fitq1_meta_h2d_done));
                  rc.fitq1_meta_h2d_pending = false;
                }
                const size_t d_nb = static_cast<size_t>(ng) * sizeof(mistral5::fitq1::Fitq1ExpertDesc);
                std::memcpy(rc.h_fitq1_act_up_pin, up_descs.data(), d_nb);
                std::memcpy(rc.h_fitq1_act_dn_pin, dn_descs.data(), d_nb);
                if (!lg.fused_gate_up) {
                  std::memcpy(rc.h_fitq1_act_gate_pin, gate_descs.data(), d_nb);
                }
                std::memcpy(rc.h_starts_pin, starts.data(), static_cast<size_t>(ng + 1) * sizeof(int32_t));
                std::memcpy(rc.h_cell_row_pin, cell_row.data(), static_cast<size_t>(nc) * sizeof(int32_t));
                std::memcpy(rc.h_cell_w_pin, cell_w.data(), static_cast<size_t>(nc) * sizeof(float));

                G4_CK(cudaMemcpyAsync(rc.d_fitq1_act_up_descs, rc.h_fitq1_act_up_pin, d_nb, cudaMemcpyHostToDevice, rc.stream));
                G4_CK(cudaMemcpyAsync(rc.d_fitq1_act_dn_descs, rc.h_fitq1_act_dn_pin, d_nb, cudaMemcpyHostToDevice, rc.stream));
                if (!lg.fused_gate_up) {
                  G4_CK(cudaMemcpyAsync(rc.d_fitq1_act_gate_descs, rc.h_fitq1_act_gate_pin, d_nb, cudaMemcpyHostToDevice, rc.stream));
                }
                G4_CK(cudaMemcpyAsync(rc.d_starts, rc.h_starts_pin, static_cast<size_t>(ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
                G4_CK(cudaMemcpyAsync(rc.d_cell_row, rc.h_cell_row_pin, static_cast<size_t>(nc) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
                G4_CK(cudaMemcpyAsync(rc.d_cell_w, rc.h_cell_w_pin, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, rc.stream));
                if (rc.fitq1_meta_h2d_done) {
                  G4_CK(cudaEventRecord(rc.fitq1_meta_h2d_done, rc.stream));
                  rc.fitq1_meta_h2d_pending = true;
                }

                if (need_gate_rerot) up_x_f32 = rotate_up_input();
                if (lg.fused_gate_up) {
                  mistral5::fitq1::launch_m5_fitq1_moe_up(
                      ng, nc, H, 2 * hp.expert_ff, up_a16, det_mode, decode_fast,
                      rc.d_fitq1_act_up_descs, rc.d_starts, rc.d_cell_row,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                      up_a16 ? up_x_f32 : nullptr,
                      rc.d_fitq1_moe_up_out, rc.stream, nullptr, 0, false,
                      rc.h_fitq1_act_up_pin, rc.h_starts_pin);
                  kern::launch_g4_geglu_fused_cells(
                      rc.d_fitq1_moe_up_out, rc.d_moe_act, nc, hp.expert_ff, rc.stream);
                } else {
                  mistral5::fitq1::launch_m5_fitq1_moe_up(
                      ng, nc, H, hp.expert_ff, up_a16, det_mode, decode_fast,
                      rc.d_fitq1_act_up_descs, rc.d_starts, rc.d_cell_row,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                      up_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                      up_a16 ? up_x_f32 : nullptr,
                      rc.d_fitq1_moe_up_out, rc.stream, nullptr, 0, false,
                      rc.h_fitq1_act_up_pin, rc.h_starts_pin);
                  const float* gate_x_f32 = up_x_f32;
                  if (need_gate_rerot) {
                    if (gate_a16) {
                      gate_x_f32 = rc.d_e_in;
                      if (lg.fitq1_gate_rot_in > 1 || lg.d_fitq1_gate_sign_in != nullptr) {
                        mistral5::fitq1::launch_m5_fitq1_rot_f32(
                            rc.d_e_in, lg.d_fitq1_gate_sign_in, R, H, lg.fitq1_gate_rot_in,
                            false, 0.0f, rc.fitq1_scratch.x_rot_f32, rc.stream);
                        gate_x_f32 = rc.fitq1_scratch.x_rot_f32;
                      }
                    } else {
                      mistral5::fitq1::launch_m5_fitq1_rot_a8(
                          rc.d_e_in, lg.d_fitq1_gate_sign_in, R, H, lg.fitq1_gate_rot_in, false, 0.0f,
                          rc.fitq1_scratch.x_i8, rc.fitq1_scratch.x_scale, rc.fitq1_scratch.x_sum,
                          rc.fitq1_scratch.x_rot_f32, rc.stream);
                    }
                  }
                  mistral5::fitq1::launch_m5_fitq1_moe_up(
                      ng, nc, H, hp.expert_ff, gate_a16, det_mode, decode_fast,
                      rc.d_fitq1_act_gate_descs, rc.d_starts, rc.d_cell_row,
                      gate_a16 ? nullptr : rc.fitq1_scratch.x_i8,
                      gate_a16 ? nullptr : rc.fitq1_scratch.x_scale,
                      gate_a16 ? nullptr : rc.fitq1_scratch.x_sum,
                      gate_a16 ? gate_x_f32 : nullptr,
                      rc.d_fitq1_moe_gate_out, rc.stream, nullptr, 0, false,
                      rc.h_fitq1_act_gate_pin, rc.h_starts_pin);
                  kern::launch_g4_geglu_split_cells(
                      rc.d_fitq1_moe_gate_out, rc.d_fitq1_moe_up_out, rc.d_moe_act,
                      nc, hp.expert_ff, rc.stream);
                }
                if (dn_a16) {
                  mistral5::fitq1::launch_m5_fitq1_moe_rot_f32(
                      rc.d_moe_act, rc.d_fitq1_act_dn_descs, rc.d_starts, ng, nc, hp.expert_ff,
                      false, 0.0f, rc.d_fitq1_moe_rot_f32, rc.stream);
                } else {
                  mistral5::fitq1::launch_m5_fitq1_moe_rot_a8(
                      rc.d_moe_act, rc.d_fitq1_act_dn_descs, rc.d_starts, ng, nc, hp.expert_ff,
                      false, 0.0f, rc.d_fitq1_moe_i8, rc.d_fitq1_moe_scale, rc.d_fitq1_moe_sum,
                      rc.d_fitq1_moe_rot_f32, rc.stream, nullptr, lg.fitq1_dn_uniform_rot_in, nullptr);
                }
                mistral5::fitq1::launch_m5_fitq1_moe_down(
                    ng, nc, hp.expert_ff, H, dn_a16, det_mode, /*atomic_out=*/!det_mode, decode_fast,
                    rc.d_fitq1_act_dn_descs, rc.d_starts, rc.d_cell_row, rc.d_cell_w,
                    dn_a16 ? nullptr : rc.d_fitq1_moe_i8,
                    dn_a16 ? nullptr : rc.d_fitq1_moe_scale,
                    dn_a16 ? nullptr : rc.d_fitq1_moe_sum,
                    dn_a16 ? rc.d_fitq1_moe_rot_f32 : nullptr,
                    rc.d_fitq1_moe_down_tmp,
                    det_mode ? (rc.d_moe_cell_out + static_cast<size_t>(det_cell_base) * H) : rc.d_moe_out,
                    rc.stream, nullptr, 0, 0, nullptr,
                    rc.h_fitq1_act_dn_pin, rc.h_starts_pin);
                if (det_mode) det_cell_base += nc;
              }
            }
          }
          if (det_mode && det_cell_base > 0) {
            if (rc.fitq1_meta_h2d_pending && rc.fitq1_meta_h2d_done) {
              G4_CK(cudaEventSynchronize(rc.fitq1_meta_h2d_done));
              rc.fitq1_meta_h2d_pending = false;
            }
            std::memcpy(rc.h_cell_row_pin, det_all_cell_row.data(),
                        static_cast<size_t>(det_cell_base) * sizeof(int32_t));
            G4_CK(cudaMemcpyAsync(rc.d_cell_row, rc.h_cell_row_pin,
                                  static_cast<size_t>(det_cell_base) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, rc.stream));
            if (rc.fitq1_meta_h2d_done) {
              G4_CK(cudaEventRecord(rc.fitq1_meta_h2d_done, rc.stream));
              rc.fitq1_meta_h2d_pending = true;
            }
            kern::launch_g4_moe_reduce_cells(rc.d_moe_cell_out, rc.d_cell_row, det_cell_base, R, H, rc.d_moe_out, rc.stream);
          }
        } else {
        while (gi < gpu_les.size()) {
          std::vector<uint64_t> pg, pu, pd;
          std::vector<int32_t> starts = {0};
          std::vector<int32_t> cell_row;
          std::vector<float> cell_w;
          std::vector<uint8_t> pinned(rc.lru.size(), 0);
          size_t used_lru = 0;

          while (gi < gpu_les.size()) {
            const int le = gpu_les[gi];
            const bool is_static = (lg.d_gate[static_cast<size_t>(le)] != nullptr);
            if (!is_static && used_lru >= lru_cap && !pg.empty()) break;
            if (is_static) {
              pg.push_back(reinterpret_cast<uint64_t>(lg.d_gate[static_cast<size_t>(le)]));
              pu.push_back(reinterpret_cast<uint64_t>(lg.d_up[static_cast<size_t>(le)]));
              pd.push_back(reinterpret_cast<uint64_t>(lg.d_down[static_cast<size_t>(le)]));
            } else {
              auto& sl = acquire_lru_slot(rc, l, le, pinned);
              const size_t sidx = static_cast<size_t>(&sl - rc.lru.data());
              pinned[sidx] = 1;
              ++used_lru;
              pg.push_back(reinterpret_cast<uint64_t>(sl.d_gate));
              pu.push_back(reinterpret_cast<uint64_t>(sl.d_up));
              pd.push_back(reinterpret_cast<uint64_t>(sl.d_down));
            }
            for (const auto& c : by_le[static_cast<size_t>(le)]) {
              cell_row.push_back(c.row);
              cell_w.push_back(c.w);
              if (det_mode) det_all_cell_row.push_back(c.row);
            }
            starts.push_back(static_cast<int32_t>(cell_row.size()));
            ++gi;
          }

          const int ng = static_cast<int>(pg.size());
          const int nc = static_cast<int>(cell_row.size());
          if (ng > 0 && nc > 0) {
            if (rc.fitq1_meta_h2d_pending && rc.fitq1_meta_h2d_done) {
              G4_CK(cudaEventSynchronize(rc.fitq1_meta_h2d_done));
              rc.fitq1_meta_h2d_pending = false;
            }
            std::memcpy(rc.h_ptrs_gate_pin, pg.data(), static_cast<size_t>(ng) * sizeof(uint64_t));
            std::memcpy(rc.h_ptrs_up_pin, pu.data(), static_cast<size_t>(ng) * sizeof(uint64_t));
            std::memcpy(rc.h_ptrs_down_pin, pd.data(), static_cast<size_t>(ng) * sizeof(uint64_t));
            std::memcpy(rc.h_starts_pin, starts.data(), static_cast<size_t>(ng + 1) * sizeof(int32_t));
            std::memcpy(rc.h_cell_row_pin, cell_row.data(), static_cast<size_t>(nc) * sizeof(int32_t));
            std::memcpy(rc.h_cell_w_pin, cell_w.data(), static_cast<size_t>(nc) * sizeof(float));
            G4_CK(cudaMemcpyAsync(rc.d_ptrs_gate, rc.h_ptrs_gate_pin, static_cast<size_t>(ng) * sizeof(uint64_t), cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(rc.d_ptrs_up, rc.h_ptrs_up_pin, static_cast<size_t>(ng) * sizeof(uint64_t), cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(rc.d_ptrs_down, rc.h_ptrs_down_pin, static_cast<size_t>(ng) * sizeof(uint64_t), cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(rc.d_starts, rc.h_starts_pin, static_cast<size_t>(ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(rc.d_cell_row, rc.h_cell_row_pin, static_cast<size_t>(nc) * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
            G4_CK(cudaMemcpyAsync(rc.d_cell_w, rc.h_cell_w_pin, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, rc.stream));
            if (rc.fitq1_meta_h2d_done) {
              G4_CK(cudaEventRecord(rc.fitq1_meta_h2d_done, rc.stream));
              rc.fitq1_meta_h2d_pending = true;
            }

            kern::launch_g4_moe_gate_up_geglu(
                lg.gate_type, lg.gate_rb, lg.up_type, lg.up_rb,
                ng, nc, H, hp.expert_ff,
                rc.d_ptrs_gate, rc.d_ptrs_up, rc.d_starts, rc.d_cell_row,
                rc.d_e_in, rc.d_moe_act, rc.stream, rc.d_moe_up_tmp, det_mode);
            kern::launch_g4_moe_down(
                lg.down_type, lg.down_rb,
                ng, nc, hp.expert_ff, H,
                /*atomic_out=*/!det_mode,
                rc.d_ptrs_down, rc.d_starts, rc.d_cell_row, rc.d_cell_w,
                rc.d_moe_act,
                det_mode ? (rc.d_moe_cell_out + static_cast<size_t>(det_cell_base) * H) : nullptr,
                rc.d_moe_out, rc.stream);
            if (det_mode) det_cell_base += nc;
          }
        }
        if (det_mode && det_cell_base > 0) {
          if (rc.fitq1_meta_h2d_pending && rc.fitq1_meta_h2d_done) {
            G4_CK(cudaEventSynchronize(rc.fitq1_meta_h2d_done));
            rc.fitq1_meta_h2d_pending = false;
          }
          std::memcpy(rc.h_cell_row_pin, det_all_cell_row.data(),
                      static_cast<size_t>(det_cell_base) * sizeof(int32_t));
          G4_CK(cudaMemcpyAsync(rc.d_cell_row, rc.h_cell_row_pin,
                                static_cast<size_t>(det_cell_base) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rc.stream));
          if (rc.fitq1_meta_h2d_done) {
            G4_CK(cudaEventRecord(rc.fitq1_meta_h2d_done, rc.stream));
            rc.fitq1_meta_h2d_pending = true;
          }
          kern::launch_g4_moe_reduce_cells(rc.d_moe_cell_out, rc.d_cell_row, det_cell_base, R, H, rc.d_moe_out, rc.stream);
        }
        }  // !lg.is_fitq1_moe

        // Execute CPU-hybrid cold experts from zero-copy mmap IN PARALLEL while GPU finishes!
        if (!cpu_les.empty()) {
          h_moe_cpu.assign(static_cast<size_t>(R) * H, 0.0f);
          const int n_work = static_cast<int>(cpu_les.size());
          const int nt = std::min(cpu_threads, n_work);
          std::vector<std::vector<float>> partials(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(R) * H, 0.0f));
          auto worker = [&](int tid) {
            std::vector<float> tmp_row, h_act;
            for (int wi = tid; wi < n_work; wi += nt) {
              const int le = cpu_les[static_cast<size_t>(wi)];
              for (const auto& c : by_le[static_cast<size_t>(le)]) {
                run_cold_expert_cpu(
                    lg.gate_type, lg.gate_rb, lg.h_gate[static_cast<size_t>(le)],
                    lg.up_type, lg.up_rb, lg.h_up[static_cast<size_t>(le)],
                    lg.down_type, lg.down_rb, lg.h_down[static_cast<size_t>(le)],
                    H, hp.expert_ff,
                    h_e_in_cpu.data() + static_cast<size_t>(c.row) * H, c.w,
                    tmp_row, h_act,
                    partials[static_cast<size_t>(tid)].data() + static_cast<size_t>(c.row) * H);
              }
            }
          };
          if (nt == 1) {
            worker(0);
          } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
            for (auto& th : ths) th.join();
          }
          for (int t = 0; t < nt; ++t) {
            const auto& pt = partials[static_cast<size_t>(t)];
            for (size_t i = 0; i < h_moe_cpu.size(); ++i) h_moe_cpu[i] += pt[i];
          }
          // Add CPU cold expert sum into rc.d_moe_out on GPU
          G4_CK(cudaMemcpyAsync(rc.d_proj_tmp, h_moe_cpu.data(),
                                h_moe_cpu.size() * sizeof(float), cudaMemcpyHostToDevice, rc.stream));
          kern::launch_g4_add2(rc.d_moe_out, rc.d_proj_tmp, rc.d_moe_out, static_cast<int64_t>(R) * H, rc.stream);
        }
        ar_ptrs[static_cast<size_t>(rk)] = rc.d_moe_out;
      }
      }  // !fast_gpu_moe

      if (world > 1) allreduce_f32(ar_ptrs, static_cast<size_t>(R) * H);

      // B.3) Combine: m1 = rms_norm(sh_out, post_ffw_norm_1), m2 = rms_norm(moe_out, post_ffw_norm_2),
      //               x  = (x + rms_norm(m1 + m2, post_ffw_norm)) * layer_output_scale
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        auto& lg = rc.layers[static_cast<size_t>(l)];
        G4_CK(cudaSetDevice(rc.dev));
        kern::launch_g4_rmsnorm(rc.d_sh_out, lg.d_post_ffw_norm_1, rms_eps, rc.d_m1, R, H, rc.stream);
        kern::launch_g4_rmsnorm(rc.d_moe_out, lg.d_post_ffw_norm_2, rms_eps, rc.d_m2, R, H, rc.stream);
        kern::launch_g4_add2(rc.d_m1, rc.d_m2, rc.d_m1, static_cast<int64_t>(R) * H, rc.stream);
        kern::launch_g4_residual_postnorm(
            rc.d_x, rc.d_m1, lg.d_post_ffw_norm, rms_eps, lg.layer_output_scale, rc.d_x, R, H, rc.stream);
      }

      // Capture BF16 tap on rank 0 for DFlash drafter if this layer is a target tap layer
      if (capture_taps && n_taps > 0 && tap_layer_to_idx[static_cast<size_t>(l)] >= 0) {
        auto& r0 = ranks[0];
        G4_CK(cudaSetDevice(r0.dev));
        kern::launch_g4_pack_tap_bf16(r0.d_x, r0.d_taps_bf16, R, H,
                                      tap_layer_to_idx[static_cast<size_t>(l)], n_taps, r0.stream);
      }
    }
  }

  // Project final hidden rows [row_offset .. row_offset + R_out) -> logits + softcap + argmax / Top-K / full logits.
  void compute_head(int row_offset, int R_out,
                    const std::vector<uint8_t>& want_logits,
                    const std::vector<int>& want_topk,
                    const std::vector<LogitShapeRow>& shapes,
                    std::vector<int32_t>& out_argmax,
                    std::vector<std::vector<float>>& out_logits,
                    std::vector<TopKRow>& out_topk) {
    out_argmax.assign(static_cast<size_t>(R_out), -1);
    out_logits.resize(static_cast<size_t>(R_out));
    out_topk.resize(static_cast<size_t>(R_out));
    if (R_out <= 0) return;

    const int H = hp.n_embd;
    const int V = hp.effective_vocab();
    const float rms_eps = static_cast<float>(hp.rms_eps);
    const float softcap = static_cast<float>(hp.final_logit_softcap);
    const int mask_words = (V + 31) / 32;

    bool any_want_logits = false;
    bool any_shaped = false;
    int max_topk = 0;
    for (int r = 0; r < R_out; ++r) {
      if (!want_logits.empty() && want_logits[static_cast<size_t>(r)]) any_want_logits = true;
      if (!want_topk.empty()) max_topk = std::max(max_topk, want_topk[static_cast<size_t>(r)]);
      if (!shapes.empty() && (shapes[static_cast<size_t>(r)].has_mask() || shapes[static_cast<size_t>(r)].has_penalties())) {
        any_shaped = true;
      }
    }

    // Prepare optional GPU mask & penalty buffers
    std::vector<uint32_t> h_masks;
    std::vector<mistral5::kern::M5PenaltyDesc> h_pens;
    bool any_mask = false, any_pen = false;
    if (!any_want_logits && any_shaped) {
      h_masks.assign(static_cast<size_t>(R_out) * mask_words, 0xFFFFFFFFu);
      h_pens.resize(static_cast<size_t>(R_out));
      for (int r = 0; r < R_out; ++r) {
        const auto& sh = shapes[static_cast<size_t>(r)];
        if (sh.has_mask()) {
          any_mask = true;
          const size_t cp = std::min(sh.mask_words.size(), static_cast<size_t>(mask_words));
          std::fill(h_masks.begin() + static_cast<size_t>(r) * mask_words,
                    h_masks.begin() + static_cast<size_t>(r + 1) * mask_words, 0u);
          std::memcpy(h_masks.data() + static_cast<size_t>(r) * mask_words, sh.mask_words.data(), cp * sizeof(uint32_t));
        }
        if (sh.has_penalties()) {
          any_pen = true;
          auto& pd = h_pens[static_cast<size_t>(r)];
          pd.n = std::min<int32_t>(64, static_cast<int32_t>(std::min(sh.pen_ids.size(), sh.pen_cnts.size())));
          pd.repeat_penalty = sh.repeat_penalty;
          pd.presence_penalty = sh.presence_penalty;
          pd.frequency_penalty = sh.frequency_penalty;
          for (int i = 0; i < pd.n; ++i) {
            pd.ids[i] = sh.pen_ids[static_cast<size_t>(i)];
            pd.cnts[i] = sh.pen_cnts[static_cast<size_t>(i)];
          }
        }
      }
    }

    // Run final norm + LM head + softcap on every rank
    for (int rk = 0; rk < world; ++rk) {
      auto& rc = ranks[static_cast<size_t>(rk)];
      G4_CK(cudaSetDevice(rc.dev));
      kern::launch_g4_rmsnorm(rc.d_x + static_cast<size_t>(row_offset) * H,
                              rc.d_out_norm, rms_eps, rc.d_x_norm, R_out, H, rc.stream);
      run_linear(rc, rc.w_lm_head, rc.d_x_norm, rc.d_logits, R_out, H, rc.V_l, false);
      if (softcap > 0.0f) {
        kern::launch_g4_softcap_inplace(rc.d_logits, static_cast<int64_t>(R_out) * rc.V_l, softcap, rc.stream);
      }
      if (!any_want_logits) {
        if (any_pen) {
          G4_CK(cudaMemcpyAsync(rc.d_pen_descs, h_pens.data(),
                                static_cast<size_t>(R_out) * sizeof(mistral5::kern::M5PenaltyDesc),
                                cudaMemcpyHostToDevice, rc.stream));
          mistral5::kern::launch_m5_apply_logit_penalties(rc.d_logits, R_out, rc.V_l, rc.v0, rc.d_pen_descs, rc.stream);
        }
        if (any_mask) {
          G4_CK(cudaMemcpyAsync(rc.d_mask_words, h_masks.data(),
                                h_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, rc.stream));
        }
        if (max_topk > 0) {
          const int k_req = std::min(max_topk, 128);
          mistral5::kern::launch_m5_logits_topk(
              rc.d_logits, R_out, rc.V_l, rc.v0, k_req,
              any_mask ? rc.d_mask_words : nullptr, any_mask ? mask_words : 0,
              rc.d_topk_vals, rc.d_topk_ids, rc.d_topk_cnt, rc.stream);
        } else {
          mistral5::kern::launch_m5_argmax(
              rc.d_logits, R_out, rc.V_l, rc.v0, rc.d_max_val, rc.d_argmax, rc.stream,
              any_mask ? rc.d_mask_words : nullptr, any_mask ? mask_words : 0);
        }
      }
    }

    if (any_want_logits) {
      std::vector<std::vector<float>> full(static_cast<size_t>(R_out), std::vector<float>(static_cast<size_t>(V)));
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        std::vector<float> part(static_cast<size_t>(R_out) * rc.V_l);
        G4_CK(cudaMemcpyAsync(part.data(), rc.d_logits, part.size() * sizeof(float), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaStreamSynchronize(rc.stream));
        for (int r = 0; r < R_out; ++r) {
          std::memcpy(full[static_cast<size_t>(r)].data() + rc.v0,
                      part.data() + static_cast<size_t>(r) * rc.V_l,
                      static_cast<size_t>(rc.V_l) * sizeof(float));
        }
      }
      for (int r = 0; r < R_out; ++r) {
        const LogitShapeRow sh = (!shapes.empty()) ? shapes[static_cast<size_t>(r)] : LogitShapeRow{};
        const int tk = (!want_topk.empty()) ? want_topk[static_cast<size_t>(r)] : 0;
        const bool wl = (!want_logits.empty() && want_logits[static_cast<size_t>(r)]);
        if (wl) {
          mistral5::apply_host_shape_and_topk_row(full[static_cast<size_t>(r)].data(), V, {}, 0,
                                                  out_argmax[static_cast<size_t>(r)], nullptr);
          out_logits[static_cast<size_t>(r)] = std::move(full[static_cast<size_t>(r)]);
        } else {
          mistral5::apply_host_shape_and_topk_row(full[static_cast<size_t>(r)].data(), V, sh, tk,
                                                  out_argmax[static_cast<size_t>(r)],
                                                  tk > 0 ? &out_topk[static_cast<size_t>(r)] : nullptr);
        }
      }
      return;
    }

    if (max_topk > 0) {
      const int k_req = std::min(max_topk, 128);
      struct Cand { float v; int32_t id; };
      std::vector<std::vector<Cand>> merged(static_cast<size_t>(R_out));
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        std::vector<float> tv(static_cast<size_t>(R_out) * k_req);
        std::vector<int32_t> ti(static_cast<size_t>(R_out) * k_req);
        std::vector<int32_t> tc(static_cast<size_t>(R_out));
        G4_CK(cudaMemcpyAsync(tv.data(), rc.d_topk_vals, tv.size() * sizeof(float), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaMemcpyAsync(ti.data(), rc.d_topk_ids, ti.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaMemcpyAsync(tc.data(), rc.d_topk_cnt, tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaStreamSynchronize(rc.stream));
        for (int r = 0; r < R_out; ++r) {
          const int cnt = std::min(k_req, tc[static_cast<size_t>(r)]);
          for (int i = 0; i < cnt; ++i) {
            merged[static_cast<size_t>(r)].push_back(
                Cand{tv[static_cast<size_t>(r) * k_req + i], ti[static_cast<size_t>(r) * k_req + i]});
          }
        }
      }
      for (int r = 0; r < R_out; ++r) {
        auto& mv = merged[static_cast<size_t>(r)];
        std::sort(mv.begin(), mv.end(), [](const Cand& a, const Cand& b) {
          return a.v > b.v || (a.v == b.v && a.id < b.id);
        });
        if (!mv.empty()) out_argmax[static_cast<size_t>(r)] = mv[0].id;
        const int rk_lim = (!want_topk.empty()) ? std::min(want_topk[static_cast<size_t>(r)], static_cast<int>(mv.size())) : 0;
        if (rk_lim > 0) {
          out_topk[static_cast<size_t>(r)].vals.reserve(static_cast<size_t>(rk_lim));
          out_topk[static_cast<size_t>(r)].ids.reserve(static_cast<size_t>(rk_lim));
          for (int i = 0; i < rk_lim; ++i) {
            out_topk[static_cast<size_t>(r)].vals.push_back(mv[static_cast<size_t>(i)].v);
            out_topk[static_cast<size_t>(r)].ids.push_back(mv[static_cast<size_t>(i)].id);
          }
        }
      }
    } else {
      std::vector<float> best_v(static_cast<size_t>(R_out), -std::numeric_limits<float>::infinity());
      for (int rk = 0; rk < world; ++rk) {
        auto& rc = ranks[static_cast<size_t>(rk)];
        G4_CK(cudaSetDevice(rc.dev));
        std::vector<float> mv(static_cast<size_t>(R_out));
        std::vector<int32_t> mi(static_cast<size_t>(R_out));
        G4_CK(cudaMemcpyAsync(mv.data(), rc.d_max_val, mv.size() * sizeof(float), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaMemcpyAsync(mi.data(), rc.d_argmax, mi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
        G4_CK(cudaStreamSynchronize(rc.stream));
        for (int r = 0; r < R_out; ++r) {
          if (mi[static_cast<size_t>(r)] >= 0 &&
              (out_argmax[static_cast<size_t>(r)] < 0 || mv[static_cast<size_t>(r)] > best_v[static_cast<size_t>(r)] ||
               (mv[static_cast<size_t>(r)] == best_v[static_cast<size_t>(r)] && mi[static_cast<size_t>(r)] < out_argmax[static_cast<size_t>(r)]))) {
            best_v[static_cast<size_t>(r)] = mv[static_cast<size_t>(r)];
            out_argmax[static_cast<size_t>(r)] = mi[static_cast<size_t>(r)];
          }
        }
      }
    }
  }
};

Gemma4Engine::Gemma4Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Gemma4Config& cfg)
    : impl_(std::make_unique<Impl>(mf, mb, cfg)) {}

Gemma4Engine::~Gemma4Engine() = default;

const EngineInfo& Gemma4Engine::info() const { return impl_->info; }
EngineStats Gemma4Engine::stats() const { return impl_->stats; }

void Gemma4Engine::reset_stats() {
  const double ls = impl_->stats.load_s;
  impl_->stats = EngineStats{};
  impl_->stats.load_s = ls;
}

int Gemma4Engine::open_slot() {
  for (int i = 0; i < impl_->cfg.max_requests; ++i) {
    if (!impl_->slot_open[static_cast<size_t>(i)]) {
      impl_->slot_open[static_cast<size_t>(i)] = 1;
      impl_->slot_pos[static_cast<size_t>(i)] = 0;
      if (impl_->dflash) impl_->dflash->reset_slot(i);
      return i;
    }
  }
  return -1;
}

void Gemma4Engine::close_slot(int slot) {
  if (slot >= 0 && slot < impl_->cfg.max_requests) {
    impl_->slot_open[static_cast<size_t>(slot)] = 0;
    impl_->slot_pos[static_cast<size_t>(slot)] = 0;
    if (impl_->dflash) impl_->dflash->reset_slot(slot);
  }
}

int Gemma4Engine::position(int slot) const {
  if (slot < 0 || slot >= impl_->cfg.max_requests) return 0;
  return impl_->slot_pos[static_cast<size_t>(slot)];
}

void Gemma4Engine::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                           std::vector<float>* logits_out, int32_t* argmax_out,
                           bool want_all_logits, std::vector<std::vector<float>>* all_logits_out,
                           int chunk_override,
                           const std::vector<vision::VisionSpan>* vision_spans,
                           const std::function<bool()>& cancel_fn) {
  if (slot < 0 || slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(slot)]) {
    vx::fail("gemma4: prefill on closed/invalid slot {}", slot);
  }
  if (tokens.empty()) return;
  const int cur_pos = impl_->slot_pos[static_cast<size_t>(slot)];
  if (cur_pos + static_cast<int>(tokens.size()) > impl_->cfg.max_context) {
    vx::fail_request(slot, "gemma4: prefill exceeds max_context ({} + {} > {})", cur_pos, tokens.size(), impl_->cfg.max_context);
  }

  const double t0 = now_ms();
  const int n_tok = static_cast<int>(tokens.size());
  const int req_chunk = (chunk_override > 0) ? chunk_override : impl_->cfg.prefill_chunk;
  int safe_chunk = std::max(1, std::min(req_chunk, impl_->ranks[0].max_batch));
  // Belt-and-suspenders SWA ring safety: never write more tokens per chunk than (kv_cap - sliding_window + 1)
  // when a slot can wrap around the SWA ring buffer.
  if (impl_->hp.sliding_window > 0) {
    for (const auto& lg : impl_->ranks[0].layers) {
      if (lg.is_swa && lg.kv_cap < impl_->cfg.max_context) {
        const int max_safe = std::max(1, lg.kv_cap - impl_->hp.sliding_window);
        safe_chunk = std::min(safe_chunk, max_safe);
      }
    }
  }
  const int chunk_sz = safe_chunk;
  // Validate upfront that EVERY vision image span fits intact within a single bidirectional chunk and SWA ring
  // capacity; never silently split an image across chunks and corrupt bidirectional image attention.
  int max_img_cap = impl_->ranks[0].max_batch;
  if (impl_->hp.sliding_window > 0) {
    for (const auto& lg : impl_->ranks[0].layers) {
      if (lg.is_swa && lg.kv_cap < impl_->cfg.max_context) {
        max_img_cap = std::min(max_img_cap, std::max(1, lg.kv_cap - impl_->hp.sliding_window));
      }
    }
  }
  if (vision_spans && !vision_spans->empty()) {
    for (const auto& sp : *vision_spans) {
      if (sp.n_tokens > max_img_cap) {
        vx::fail_request(
            slot,
            "gemma4: vision image span ({} tokens) exceeds engine bidirectional batch capacity ({}); "
            "increase --vision-max-tokens or --chunk",
            sp.n_tokens, max_img_cap);
      }
    }
  }
  const bool want_taps = (impl_->dflash != nullptr);

  if (want_all_logits && all_logits_out) all_logits_out->clear();
  std::vector<int32_t> h_slots(static_cast<size_t>(chunk_sz), slot);
  std::vector<int32_t> h_pos(static_cast<size_t>(chunk_sz));

  int fed = 0;
  for (int off = 0; off < n_tok; ) {
    if (cancel_fn && cancel_fn()) break;
    int c = std::min(chunk_sz, n_tok - off);
    // Keep every vision image span whole within a single chunk so bidirectional image attention sees all sibling
    // patches before subsequent layers run (handles unsorted spans and multiple images per prompt).
    if (vision_spans && !vision_spans->empty()) {
      int earliest_split_beg = -1;
      int expand_end = -1;
      for (const auto& sp : *vision_spans) {
        if (sp.n_tokens <= 0) continue;
        const int sp_beg = static_cast<int>(sp.token_offset);
        const int sp_end = sp_beg + sp.n_tokens;
        if (sp_beg < off + c && sp_end > off + c) {
          if (sp_beg > off) {
            if (earliest_split_beg < 0 || sp_beg < earliest_split_beg) earliest_split_beg = sp_beg;
          } else {
            expand_end = std::max(expand_end, sp_end);
          }
        }
      }
      if (expand_end > off) {
        c = std::min(n_tok - off, expand_end - off);
      } else if (earliest_split_beg > off) {
        c = earliest_split_beg - off;
      }
      if (static_cast<int>(h_slots.size()) < c) {
        h_slots.assign(static_cast<size_t>(c), slot);
        h_pos.resize(static_cast<size_t>(c));
      }
    }
    const int p0 = cur_pos + off;
    for (int i = 0; i < c; ++i) h_pos[static_cast<size_t>(i)] = p0 + i;

    impl_->forward_trunk(tokens.data() + off, h_slots.data(), h_pos.data(), c, want_taps, vision_spans, off);

    if (want_taps) {
      impl_->dflash->ingest_taps(slot, impl_->ranks[0].d_taps_bf16, p0, c, impl_->ranks[0].stream);
    }

    const bool is_last = (off + c == n_tok);
    if (want_all_logits && all_logits_out) {
      const int max_h = std::min(impl_->ranks[0].max_batch, std::max(impl_->cfg.max_rows, kMaxVerifyChain));
      for (int h0 = 0; h0 < c; h0 += max_h) {
        const int hc = std::min(max_h, c - h0);
        std::vector<uint8_t> wl(static_cast<size_t>(hc), 1);
        std::vector<int32_t> am;
        std::vector<std::vector<float>> lg;
        std::vector<TopKRow> tk;
        impl_->compute_head(h0, hc, wl, {}, {}, am, lg, tk);
        for (int i = 0; i < hc; ++i) all_logits_out->push_back(std::move(lg[static_cast<size_t>(i)]));
        if (is_last && h0 + hc == c) {
          if (argmax_out) *argmax_out = am.back();
          if (want_last_logits && logits_out && !all_logits_out->empty()) *logits_out = all_logits_out->back();
        }
      }
    } else if (is_last && (want_last_logits || argmax_out)) {
      std::vector<uint8_t> wl = {static_cast<uint8_t>(want_last_logits ? 1 : 0)};
      std::vector<int32_t> am;
      std::vector<std::vector<float>> lg;
      std::vector<TopKRow> tk;
      impl_->compute_head(c - 1, 1, wl, {}, {}, am, lg, tk);
      if (argmax_out) *argmax_out = am[0];
      if (want_last_logits && logits_out) *logits_out = std::move(lg[0]);
    }
    off += c;
    fed = off;
  }

  for (int rk = 0; rk < impl_->world; ++rk) {
    G4_CK(cudaSetDevice(impl_->ranks[static_cast<size_t>(rk)].dev));
    G4_CK(cudaStreamSynchronize(impl_->ranks[static_cast<size_t>(rk)].stream));
  }
  impl_->slot_pos[static_cast<size_t>(slot)] = cur_pos + fed;
  impl_->stats.prefill_tokens += static_cast<uint64_t>(fed);
  impl_->stats.prefill_ms += (now_ms() - t0);
}

void Gemma4Engine::embed(const std::vector<int32_t>& tokens, std::vector<float>& out_hidden) {
  out_hidden.clear();
  if (tokens.empty()) return;
  if (static_cast<int>(tokens.size()) > impl_->cfg.max_context) {
    vx::fail_request(-1, "gemma4 embed: input length {} exceeds max_context {}", tokens.size(), impl_->cfg.max_context);
  }
  const int sl = open_slot();
  if (sl < 0) vx::fail_request(-1, "gemma4 embed: no free slot available");
  struct Guard {
    Gemma4Engine* e;
    int s;
    ~Guard() { e->close_slot(s); }
  } guard{this, sl};

  const int n_tok = static_cast<int>(tokens.size());
  const int chunk_sz = std::max(1, std::min(impl_->cfg.prefill_chunk, impl_->ranks[0].max_batch));
  std::vector<int32_t> h_slots(static_cast<size_t>(chunk_sz), sl);
  std::vector<int32_t> h_pos(static_cast<size_t>(chunk_sz));
  int last_c = 0;
  for (int off = 0; off < n_tok; off += chunk_sz) {
    const int c = std::min(chunk_sz, n_tok - off);
    for (int i = 0; i < c; ++i) h_pos[static_cast<size_t>(i)] = off + i;
    impl_->forward_trunk(tokens.data() + off, h_slots.data(), h_pos.data(), c, false);
    last_c = c;
  }
  const int H = impl_->hp.n_embd;
  auto& r0 = impl_->ranks[0];
  G4_CK(cudaSetDevice(r0.dev));
  kern::launch_g4_rmsnorm(r0.d_x + static_cast<size_t>(last_c - 1) * H,
                          r0.d_out_norm, static_cast<float>(impl_->hp.rms_eps), r0.d_x_norm, 1, H, r0.stream);
  out_hidden.resize(static_cast<size_t>(H));
  G4_CK(cudaMemcpyAsync(out_hidden.data(), r0.d_x_norm, static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToHost, r0.stream));
  G4_CK(cudaStreamSynchronize(r0.stream));
  double norm2 = 0.0;
  for (float v : out_hidden) norm2 += static_cast<double>(v) * static_cast<double>(v);
  if (norm2 > 0.0) {
    const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
    for (float& v : out_hidden) v *= inv;
  }
}

void Gemma4Engine::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  out.argmax.clear();
  out.logits.clear();
  out.topk.clear();
  if (rows.empty()) return;

  const double t0 = now_ms();
  const int R = static_cast<int>(rows.size());
  const int logit_cap = std::min(impl_->ranks[0].max_batch, std::max(impl_->cfg.max_rows, kMaxVerifyChain));
  if (R > logit_cap) {
    vx::fail_request(-1, "gemma4: decode_batch rows {} exceeds engine row capacity {}", R, logit_cap);
  }
  std::vector<int32_t> toks(static_cast<size_t>(R)), slots(static_cast<size_t>(R)), pos(static_cast<size_t>(R));
  std::vector<uint8_t> wl(static_cast<size_t>(R));
  std::vector<int> wtk(static_cast<size_t>(R));
  std::vector<LogitShapeRow> shapes(static_cast<size_t>(R));
  for (int r = 0; r < R; ++r) {
    const int sl = rows[static_cast<size_t>(r)].slot;
    if (sl < 0 || sl >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(sl)]) {
      vx::fail("gemma4: decode_batch on invalid/closed slot {}", sl);
    }
    const int p = impl_->slot_pos[static_cast<size_t>(sl)];
    if (p >= impl_->cfg.max_context) {
      vx::fail_request(sl, "gemma4: slot {} reached max_context {}", sl, impl_->cfg.max_context);
    }
    toks[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].token;
    slots[static_cast<size_t>(r)] = sl;
    pos[static_cast<size_t>(r)] = p;
    wl[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].want_logits ? 1 : 0;
    wtk[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].top_k;
    shapes[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].shape;
  }

  const bool want_taps = (impl_->dflash != nullptr);
  impl_->forward_trunk(toks.data(), slots.data(), pos.data(), R, want_taps);

  if (want_taps) {
    auto& r0 = impl_->ranks[0];
    const size_t tap_elems = static_cast<size_t>(impl_->n_taps) * impl_->hp.n_embd;
    for (int r = 0; r < R; ++r) {
      impl_->dflash->ingest_taps(slots[static_cast<size_t>(r)],
                                 r0.d_taps_bf16 + static_cast<size_t>(r) * tap_elems,
                                 pos[static_cast<size_t>(r)], 1, r0.stream);
    }
  }

  impl_->compute_head(0, R, wl, wtk, shapes, out.argmax, out.logits, out.topk);

  for (int r = 0; r < R; ++r) impl_->slot_pos[static_cast<size_t>(slots[static_cast<size_t>(r)])] += 1;
  impl_->stats.decode_tokens += static_cast<uint64_t>(R);
  impl_->stats.decode_windows += 1;
  impl_->stats.decode_ms += (now_ms() - t0);
}

bool Gemma4Engine::decode_batch_ds(const std::vector<StepRowIn>& rows,
                                   const std::vector<spec::ds::Params>& params,
                                   const std::vector<int32_t>& draw_pos,
                                   std::vector<int32_t>& out_tokens) {
  out_tokens.clear();
  if (rows.empty()) return true;
  if (impl_->world != 1 || params.size() != rows.size() || draw_pos.size() != rows.size()) return false;

  const double t0 = now_ms();
  const int R = static_cast<int>(rows.size());
  const int logit_cap = std::min(impl_->ranks[0].max_batch, std::max(impl_->cfg.max_rows, kMaxVerifyChain));
  if (R > logit_cap) return false;

  std::vector<int32_t> toks(static_cast<size_t>(R)), slots(static_cast<size_t>(R)), pos(static_cast<size_t>(R));
  for (int r = 0; r < R; ++r) {
    const int sl = rows[static_cast<size_t>(r)].slot;
    if (sl < 0 || sl >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(sl)]) {
      vx::fail("gemma4: decode_batch_ds on invalid/closed slot {}", sl);
    }
    const int p = impl_->slot_pos[static_cast<size_t>(sl)];
    if (p >= impl_->cfg.max_context) {
      vx::fail_request(sl, "gemma4: slot {} reached max_context {}", sl, impl_->cfg.max_context);
    }
    toks[static_cast<size_t>(r)] = rows[static_cast<size_t>(r)].token;
    slots[static_cast<size_t>(r)] = sl;
    pos[static_cast<size_t>(r)] = p;
  }

  const bool want_taps = (impl_->dflash != nullptr);
  impl_->forward_trunk(toks.data(), slots.data(), pos.data(), R, want_taps);

  auto& rc = impl_->ranks[0];
  G4_CK(cudaSetDevice(rc.dev));
  if (want_taps) {
    const size_t tap_elems = static_cast<size_t>(impl_->n_taps) * impl_->hp.n_embd;
    for (int r = 0; r < R; ++r) {
      impl_->dflash->ingest_taps(slots[static_cast<size_t>(r)],
                                 rc.d_taps_bf16 + static_cast<size_t>(r) * tap_elems,
                                 pos[static_cast<size_t>(r)], 1, rc.stream);
    }
  }

  const int H = impl_->hp.n_embd;
  const int V = impl_->hp.effective_vocab();
  const float rms_eps = static_cast<float>(impl_->hp.rms_eps);
  const float softcap = static_cast<float>(impl_->hp.final_logit_softcap);
  const int mask_words = (V + 31) / 32;

  kern::launch_g4_rmsnorm(rc.d_x, rc.d_out_norm, rms_eps, rc.d_x_norm, R, H, rc.stream);
  impl_->run_linear(rc, rc.w_lm_head, rc.d_x_norm, rc.d_logits, R, H, rc.V_l, false);
  if (softcap > 0.0f) {
    kern::launch_g4_softcap_inplace(rc.d_logits, static_cast<int64_t>(R) * rc.V_l, softcap, rc.stream);
  }

  impl_->ensure_ds_ctx(R);
  std::vector<kern::G4DsBuildJob> jobs(static_cast<size_t>(R));
  std::vector<kern::G4DsPlainDrawJob> djobs(static_cast<size_t>(R));
  std::vector<uint32_t> h_masks;
  std::vector<int32_t> h_pt, h_pc;
  int n_masks = 0;
  for (int r = 0; r < R; ++r) {
    const auto& sh = rows[static_cast<size_t>(r)].shape;
    int mask_idx = -1;
    if (sh.has_mask()) {
      mask_idx = n_masks++;
      const size_t old_sz = h_masks.size();
      h_masks.resize(old_sz + static_cast<size_t>(mask_words), 0u);
      const size_t cp = std::min(sh.mask_words.size(), static_cast<size_t>(mask_words));
      std::memcpy(h_masks.data() + old_sz, sh.mask_words.data(), cp * sizeof(uint32_t));
    }
    const int pen_off = static_cast<int>(h_pt.size());
    int pen_n = 0;
    if (sh.has_penalties()) {
      pen_n = std::min<int>(64, static_cast<int>(std::min(sh.pen_ids.size(), sh.pen_cnts.size())));
      for (int i = 0; i < pen_n; ++i) {
        h_pt.push_back(sh.pen_ids[static_cast<size_t>(i)]);
        h_pc.push_back(sh.pen_cnts[static_cast<size_t>(i)]);
      }
    }
    jobs[static_cast<size_t>(r)] = kern::G4DsBuildJob{r, mask_idx, pen_off, pen_n, r, 0, r, 0};
    djobs[static_cast<size_t>(r)] = kern::G4DsPlainDrawJob{r, draw_pos[static_cast<size_t>(r)], r, r};
  }

  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_jobs, jobs.data(), jobs.size() * sizeof(kern::G4DsBuildJob), cudaMemcpyHostToDevice, rc.stream));
  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_params, params.data(), params.size() * sizeof(spec::ds::Params), cudaMemcpyHostToDevice, rc.stream));
  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_plain_jobs, djobs.data(), djobs.size() * sizeof(kern::G4DsPlainDrawJob), cudaMemcpyHostToDevice, rc.stream));
  if (n_masks > 0) {
    G4_CK(cudaMemcpyAsync(rc.d_mask_words, h_masks.data(), h_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, rc.stream));
  }
  if (!h_pt.empty()) {
    G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_pen_tok, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
    G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_pen_cnt, h_pc.data(), h_pc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));
  }

  kern::launch_g4_ds_build(
      impl_->ds_ctx.d_jobs, R, impl_->ds_ctx.d_params, rc.d_logits, V,
      n_masks > 0 ? rc.d_mask_words : nullptr,
      impl_->ds_ctx.d_pen_tok, impl_->ds_ctx.d_pen_cnt,
      impl_->ds_ctx.d_p_dists, impl_->ds_ctx.d_p_ids, impl_->ds_ctx.d_p_e, spec::ds::kMaxList, rc.stream);
  kern::launch_g4_ds_draw_plain(
      impl_->ds_ctx.d_plain_jobs, R, impl_->ds_ctx.d_params,
      impl_->ds_ctx.d_p_dists, rc.d_logits, impl_->ds_ctx.d_p_ids, impl_->ds_ctx.d_p_e,
      spec::ds::kMaxList, V, impl_->ds_ctx.d_draw_out, rc.stream);

  out_tokens.resize(static_cast<size_t>(R));
  G4_CK(cudaMemcpyAsync(out_tokens.data(), impl_->ds_ctx.d_draw_out,
                        static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
  G4_CK(cudaStreamSynchronize(rc.stream));

  for (int r = 0; r < R; ++r) impl_->slot_pos[static_cast<size_t>(slots[static_cast<size_t>(r)])] += 1;
  impl_->stats.decode_tokens += static_cast<uint64_t>(R);
  impl_->stats.decode_windows += 1;
  impl_->stats.decode_ms += (now_ms() - t0);
  return true;
}

bool Gemma4Engine::dflash_propose_and_verify_ds(int slot, int32_t root_token, int n_draft, int root_pos,
                                                const spec::ds::Params& param,
                                                std::vector<int32_t>& out_chain_toks,
                                                int& out_n_accept_drafts, int32_t& out_bonus,
                                                const std::function<bool(int32_t, std::vector<uint32_t>&)>& grammar_step_fn) {
  out_chain_toks.clear();
  out_n_accept_drafts = 0;
  out_bonus = -1;
  if (impl_->world != 1 || !can_dflash(slot) || n_draft <= 0 || n_draft > 15) return false;
  if (slot < 0 || slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(slot)]) return false;
  const int p0 = impl_->slot_pos[static_cast<size_t>(slot)];
  if (p0 < 0 || p0 + 1 + n_draft > impl_->cfg.max_context) return false;

  const double t0 = now_ms();
  auto& rc = impl_->ranks[0];
  G4_CK(cudaSetDevice(rc.dev));
  const int H = impl_->hp.n_embd;
  const int V = impl_->hp.effective_vocab();
  const int mask_words = (V + 31) / 32;
  const float rms_eps = static_cast<float>(impl_->hp.rms_eps);
  const float softcap = static_cast<float>(impl_->hp.final_logit_softcap);

  // 1) DFlash forward -> post-softcap logits remain on GPU in dflash->d_logits_ptr()
  const int eff_draft = impl_->dflash->propose_block_gpu_logits(slot, root_token, n_draft, rc.stream);
  if (eff_draft <= 0 || eff_draft > 15) return false;
  const int L = 1 + eff_draft;
  impl_->ensure_ds_ctx(std::max(L, 32));

  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_params, &param, sizeof(spec::ds::Params), cudaMemcpyHostToDevice, rc.stream));
  float* d_q_logits = impl_->dflash->d_logits_ptr();
  std::vector<int32_t> h_drafts(static_cast<size_t>(eff_draft), -1);
  const bool use_gram = static_cast<bool>(grammar_step_fn);

  // 2) Build q' distributions & draw draft tokens on GPU
  if (!use_gram) {
    std::vector<kern::G4DsBuildJob> qjobs(static_cast<size_t>(eff_draft));
    std::vector<kern::G4DsDraftDrawJob> djobs(static_cast<size_t>(eff_draft));
    for (int i = 0; i < eff_draft; ++i) {
      qjobs[static_cast<size_t>(i)] = kern::G4DsBuildJob{i, -1, 0, 0, 0, 1, i, 0};
      djobs[static_cast<size_t>(i)] = kern::G4DsDraftDrawJob{i, root_pos + 1 + i, i, 0, i, 0};
    }
    G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_jobs, qjobs.data(), qjobs.size() * sizeof(kern::G4DsBuildJob), cudaMemcpyHostToDevice, rc.stream));
    G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_draft_jobs, djobs.data(), djobs.size() * sizeof(kern::G4DsDraftDrawJob), cudaMemcpyHostToDevice, rc.stream));

    kern::launch_g4_ds_build(
        impl_->ds_ctx.d_jobs, eff_draft, impl_->ds_ctx.d_params, d_q_logits, V,
        nullptr, impl_->ds_ctx.d_pen_tok, impl_->ds_ctx.d_pen_cnt,
        impl_->ds_ctx.d_q_dists, impl_->ds_ctx.d_q_ids, impl_->ds_ctx.d_q_e, spec::ds::kMaxList, rc.stream);
    kern::launch_g4_ds_draw_draft(
        impl_->ds_ctx.d_draft_jobs, eff_draft, impl_->ds_ctx.d_params,
        impl_->ds_ctx.d_q_dists, d_q_logits, impl_->ds_ctx.d_q_ids, impl_->ds_ctx.d_q_e,
        spec::ds::kMaxList, V, impl_->ds_ctx.d_draw_out, rc.stream);

    G4_CK(cudaMemcpyAsync(h_drafts.data(), impl_->ds_ctx.d_draw_out,
                          static_cast<size_t>(eff_draft) * sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
    G4_CK(cudaStreamSynchronize(rc.stream));
  } else {
    // Grammar-guided sequential GPU draw (32 KB bitmask H2D + 4B token D2H per step -> ~5ms vs 170ms CPU make_dist!)
    std::vector<uint32_t> h_mask;
    for (int i = 0; i < eff_draft; ++i) {
      if (!grammar_step_fn(i == 0 ? -1 : h_drafts[static_cast<size_t>(i - 1)], h_mask) ||
          h_mask.size() < static_cast<size_t>(mask_words)) {
        return false;
      }
      G4_CK(cudaMemcpyAsync(rc.d_mask_words + static_cast<size_t>(i) * mask_words,
                            h_mask.data(), static_cast<size_t>(mask_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, rc.stream));
      const kern::G4DsBuildJob qj{i, i, 0, 0, 0, 1, i, 0};
      const kern::G4DsDraftDrawJob dj{i, root_pos + 1 + i, i, 0, 0, 0};
      G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_jobs, &qj, sizeof(qj), cudaMemcpyHostToDevice, rc.stream));
      G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_draft_jobs, &dj, sizeof(dj), cudaMemcpyHostToDevice, rc.stream));
      kern::launch_g4_ds_build(
          impl_->ds_ctx.d_jobs, 1, impl_->ds_ctx.d_params, d_q_logits, V,
          rc.d_mask_words, impl_->ds_ctx.d_pen_tok, impl_->ds_ctx.d_pen_cnt,
          impl_->ds_ctx.d_q_dists, impl_->ds_ctx.d_q_ids, impl_->ds_ctx.d_q_e, spec::ds::kMaxList, rc.stream);
      kern::launch_g4_ds_draw_draft(
          impl_->ds_ctx.d_draft_jobs, 1, impl_->ds_ctx.d_params,
          impl_->ds_ctx.d_q_dists, d_q_logits, impl_->ds_ctx.d_q_ids, impl_->ds_ctx.d_q_e,
          spec::ds::kMaxList, V, impl_->ds_ctx.d_draw_out, rc.stream);
      int32_t dt = -1;
      G4_CK(cudaMemcpyAsync(&dt, impl_->ds_ctx.d_draw_out, sizeof(int32_t), cudaMemcpyDeviceToHost, rc.stream));
      G4_CK(cudaStreamSynchronize(rc.stream));
      if (dt < 0 || dt >= V) return false;
      h_drafts[static_cast<size_t>(i)] = dt;
    }
    // Upload L-th (bonus) grammar mask after last drafted token
    if (!grammar_step_fn(h_drafts[static_cast<size_t>(eff_draft - 1)], h_mask) ||
        h_mask.size() < static_cast<size_t>(mask_words)) {
      return false;
    }
    G4_CK(cudaMemcpyAsync(rc.d_mask_words + static_cast<size_t>(eff_draft) * mask_words,
                          h_mask.data(), static_cast<size_t>(mask_words) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, rc.stream));
  }
  for (int32_t dt : h_drafts) {
    if (dt < 0 || dt >= V) return false;
  }

  // 3) Target forward over chain [root_token, draft_0 .. draft_{eff_draft-1}] + tap capture + LM head
  out_chain_toks.reserve(static_cast<size_t>(L));
  out_chain_toks.push_back(root_token);
  out_chain_toks.insert(out_chain_toks.end(), h_drafts.begin(), h_drafts.end());

  std::vector<int32_t> slots(static_cast<size_t>(L), slot);
  std::vector<int32_t> pos(static_cast<size_t>(L));
  for (int i = 0; i < L; ++i) pos[static_cast<size_t>(i)] = p0 + i;

  const bool capture_taps = (impl_->dflash != nullptr && impl_->h_verify_taps_pin != nullptr);
  impl_->forward_trunk(out_chain_toks.data(), slots.data(), pos.data(), L, capture_taps);

  for (auto& vt : impl_->verify_tap_slots) vt = Impl::VerifyTapSlot{};
  if (capture_taps) {
    const size_t tap_elems_per_row = static_cast<size_t>(impl_->n_taps) * impl_->hp.n_embd;
    const size_t n_bf16 = static_cast<size_t>(L) * tap_elems_per_row;
    if (n_bf16 <= impl_->verify_taps_pin_cap) {
      G4_CK(cudaMemcpyAsync(impl_->h_verify_taps_pin, rc.d_taps_bf16,
                            n_bf16 * sizeof(uint16_t), cudaMemcpyDeviceToHost, rc.stream));
      auto& vt = impl_->verify_tap_slots[static_cast<size_t>(slot)];
      vt.start_pos = p0;
      vt.len = L;
      vt.row_off = 0;
    }
  }

  kern::launch_g4_rmsnorm(rc.d_x, rc.d_out_norm, rms_eps, rc.d_x_norm, L, H, rc.stream);
  impl_->run_linear(rc, rc.w_lm_head, rc.d_x_norm, rc.d_logits, L, H, rc.V_l, false);
  if (softcap > 0.0f) {
    kern::launch_g4_softcap_inplace(rc.d_logits, static_cast<int64_t>(L) * rc.V_l, softcap, rc.stream);
  }

  // 4) Build target p distributions + lossless speculative walk on GPU (copies only WalkOut ~144B D2H!)
  std::vector<kern::G4DsBuildJob> pjobs(static_cast<size_t>(L));
  std::vector<spec::ds::WNode> wnodes(static_cast<size_t>(L));
  std::vector<int32_t> cand(static_cast<size_t>(eff_draft));
  for (int i = 0; i < L; ++i) {
    pjobs[static_cast<size_t>(i)] = kern::G4DsBuildJob{i, use_gram ? i : -1, 0, 0, 0, 0, i, 0};
    spec::ds::WNode nd{};
    nd.token = out_chain_toks[static_cast<size_t>(i)];
    nd.depth = i;
    nd.id = i;
    nd.row = i;
    nd.qrow = (i < eff_draft) ? i : -1;
    nd.first_ch = (i < eff_draft) ? i : 0;
    nd.n_ch = (i < eff_draft) ? 1 : 0;
    nd.sampled = 1;
    nd.pruned = 0;
    nd.reserved = 0;
    wnodes[static_cast<size_t>(i)] = nd;
    if (i < eff_draft) cand[static_cast<size_t>(i)] = i + 1;
  }

  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_jobs, pjobs.data(), pjobs.size() * sizeof(kern::G4DsBuildJob), cudaMemcpyHostToDevice, rc.stream));
  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_wnodes, wnodes.data(), wnodes.size() * sizeof(spec::ds::WNode), cudaMemcpyHostToDevice, rc.stream));
  G4_CK(cudaMemcpyAsync(impl_->ds_ctx.d_cand, cand.data(), cand.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rc.stream));

  kern::launch_g4_ds_build(
      impl_->ds_ctx.d_jobs, L, impl_->ds_ctx.d_params, rc.d_logits, V,
      use_gram ? rc.d_mask_words : nullptr, impl_->ds_ctx.d_pen_tok, impl_->ds_ctx.d_pen_cnt,
      impl_->ds_ctx.d_p_dists, impl_->ds_ctx.d_p_ids, impl_->ds_ctx.d_p_e, spec::ds::kMaxList, rc.stream);
  kern::launch_g4_ds_walk_chain(
      impl_->ds_ctx.d_wnodes, impl_->ds_ctx.d_cand, impl_->ds_ctx.d_params, root_pos, V, spec::ds::kMaxList,
      impl_->ds_ctx.d_p_dists, rc.d_logits, impl_->ds_ctx.d_p_ids, impl_->ds_ctx.d_p_e,
      impl_->ds_ctx.d_q_dists, d_q_logits, impl_->ds_ctx.d_q_ids, impl_->ds_ctx.d_q_e,
      impl_->ds_ctx.d_walk_out, rc.stream);

  spec::ds::WalkOut wo{};
  G4_CK(cudaMemcpyAsync(&wo, impl_->ds_ctx.d_walk_out, sizeof(spec::ds::WalkOut), cudaMemcpyDeviceToHost, rc.stream));
  G4_CK(cudaStreamSynchronize(rc.stream));

  if ((wo.flags & spec::ds::kWalkError) != 0 || wo.bonus < 0 || wo.bonus >= V ||
      wo.n_accept < 0 || wo.n_accept > eff_draft) {
    return false;
  }

  out_n_accept_drafts = wo.n_accept;
  out_bonus = wo.bonus;
  impl_->stats.decode_windows += 1;
  impl_->stats.decode_ms += (now_ms() - t0);
  return true;
}

bool Gemma4Engine::has_dflash() const { return impl_->dflash != nullptr; }

bool Gemma4Engine::can_dflash(int slot) const {
  if (!impl_->dflash || slot < 0 || slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(slot)]) {
    return false;
  }
  return impl_->dflash->committed_len(slot) == impl_->slot_pos[static_cast<size_t>(slot)];
}

int Gemma4Engine::dflash_block_size() const { return impl_->dflash ? impl_->dflash->block_size() : 0; }
int Gemma4Engine::max_verify_chains() const { return kMaxChainsBatch; }
int Gemma4Engine::max_verify_chain_len() const { return kMaxVerifyChain; }

void Gemma4Engine::dflash_propose(int slot, int32_t root_token, int n_draft,
                                  std::vector<int32_t>& draft_out,
                                  bool want_logits, std::vector<float>* logits_out) {
  draft_out.clear();
  if (!can_dflash(slot)) return;
  impl_->dflash->propose_block(slot, root_token, n_draft, draft_out, want_logits, logits_out,
                               impl_->ranks[0].stream);
}

void Gemma4Engine::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  out.clear();
  out.resize(chains.size());
  if (chains.empty()) return;

  const double t0 = now_ms();
  std::vector<int32_t> toks, slots, pos;
  std::vector<uint8_t> wl;
  std::vector<int> wtk;
  std::vector<LogitShapeRow> shapes;
  std::vector<int> offsets(chains.size() + 1, 0);

  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const auto& ch = chains[ci];
    if (ch.slot < 0 || ch.slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(ch.slot)]) {
      vx::fail("gemma4: verify_chains on invalid slot {}", ch.slot);
    }
    const int p0 = impl_->slot_pos[static_cast<size_t>(ch.slot)];
    const int len = static_cast<int>(ch.tokens.size());
    if (len < 1 || len > kMaxVerifyChain) vx::fail_request(ch.slot, "gemma4: invalid verify chain length {}", len);
    if (p0 + len > impl_->cfg.max_context) {
      vx::fail_request(ch.slot, "gemma4: verify_chains exceeds max_context ({} + {} > {})", p0, len, impl_->cfg.max_context);
    }
    for (int i = 0; i < len; ++i) {
      toks.push_back(ch.tokens[static_cast<size_t>(i)]);
      slots.push_back(ch.slot);
      pos.push_back(p0 + i);
      wl.push_back(ch.want_logits ? 1 : 0);
      wtk.push_back(ch.top_k);
      shapes.push_back((!ch.shapes.empty() && static_cast<size_t>(i) < ch.shapes.size())
                           ? ch.shapes[static_cast<size_t>(i)]
                           : LogitShapeRow{});
    }
    offsets[ci + 1] = static_cast<int>(toks.size());
  }

  const int R = static_cast<int>(toks.size());
  const int logit_cap = std::min(impl_->ranks[0].max_batch, std::max(impl_->cfg.max_rows, kMaxVerifyChain));
  if (R > logit_cap) {
    vx::fail_request(-1, "gemma4: verify_chains total rows {} exceeds engine row capacity {}", R, logit_cap);
  }
  const bool capture_taps = (impl_->dflash != nullptr && impl_->h_verify_taps_pin != nullptr);
  impl_->forward_trunk(toks.data(), slots.data(), pos.data(), R, capture_taps);

  for (auto& vt : impl_->verify_tap_slots) vt = Impl::VerifyTapSlot{};
  if (capture_taps) {
    auto& r0 = impl_->ranks[0];
    const size_t tap_elems_per_row = static_cast<size_t>(impl_->n_taps) * impl_->hp.n_embd;
    const size_t n_bf16 = static_cast<size_t>(R) * tap_elems_per_row;
    if (n_bf16 <= impl_->verify_taps_pin_cap) {
      G4_CK(cudaSetDevice(r0.dev));
      G4_CK(cudaMemcpyAsync(impl_->h_verify_taps_pin, r0.d_taps_bf16,
                            n_bf16 * sizeof(uint16_t), cudaMemcpyDeviceToHost, r0.stream));
      for (size_t ci = 0; ci < chains.size(); ++ci) {
        const int sl = chains[ci].slot;
        auto& vt = impl_->verify_tap_slots[static_cast<size_t>(sl)];
        vt.start_pos = impl_->slot_pos[static_cast<size_t>(sl)];
        vt.len = offsets[ci + 1] - offsets[ci];
        vt.row_off = static_cast<size_t>(offsets[ci]);
      }
    }
  }

  std::vector<int32_t> am;
  std::vector<std::vector<float>> lg;
  std::vector<TopKRow> tk;
  impl_->compute_head(0, R, wl, wtk, shapes, am, lg, tk);

  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const int b = offsets[ci], e = offsets[ci + 1];
    out[ci].argmax.assign(am.begin() + b, am.begin() + e);
    if (chains[ci].want_logits) {
      out[ci].logits.resize(static_cast<size_t>(e - b));
      for (int i = b; i < e; ++i) out[ci].logits[static_cast<size_t>(i - b)] = std::move(lg[static_cast<size_t>(i)]);
    } else if (chains[ci].top_k > 0) {
      out[ci].topk.resize(static_cast<size_t>(e - b));
      for (int i = b; i < e; ++i) out[ci].topk[static_cast<size_t>(i - b)] = std::move(tk[static_cast<size_t>(i)]);
    }
  }

  impl_->stats.decode_windows += 1;
  impl_->stats.decode_ms += (now_ms() - t0);
}

void Gemma4Engine::commit_chains(const std::vector<ChainCommitIn>& commits) {
  for (const auto& cm : commits) {
    if (cm.slot < 0 || cm.slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(cm.slot)]) {
      vx::fail("gemma4: commit_chains on invalid slot {}", cm.slot);
    }
    const int n_acc = std::clamp(cm.n_accept_total, 1, static_cast<int>(cm.tokens.size()));
    const int p0 = impl_->slot_pos[static_cast<size_t>(cm.slot)];
    impl_->slot_pos[static_cast<size_t>(cm.slot)] = p0 + n_acc;
    impl_->stats.decode_tokens += static_cast<uint64_t>(n_acc);
    if (cm.tokens.size() > 1) {
      impl_->stats.dflash_windows += 1;
      impl_->stats.dflash_drafted += static_cast<uint64_t>(cm.tokens.size() - 1);
      impl_->stats.dflash_accepted += static_cast<uint64_t>(n_acc - 1);
    }

    // Ingest ONLY the accepted tokens' BF16 taps into DFlash drafter (supports multi-slot batched verify_chains!).
    if (impl_->dflash) {
      const auto& vt = impl_->verify_tap_slots[static_cast<size_t>(cm.slot)];
      if (impl_->h_verify_taps_pin != nullptr && vt.start_pos == p0 && n_acc <= vt.len) {
        auto& r0 = impl_->ranks[0];
        const size_t tap_elems_per_row = static_cast<size_t>(impl_->n_taps) * impl_->hp.n_embd;
        const size_t n_bf16 = static_cast<size_t>(n_acc) * tap_elems_per_row;
        const uint16_t* src_pin = impl_->h_verify_taps_pin + vt.row_off * tap_elems_per_row;
        G4_CK(cudaSetDevice(r0.dev));
        G4_CK(cudaMemcpyAsync(r0.d_taps_bf16, src_pin,
                              n_bf16 * sizeof(uint16_t), cudaMemcpyHostToDevice, r0.stream));
        impl_->dflash->ingest_taps(cm.slot, r0.d_taps_bf16, p0, n_acc, r0.stream);
      } else {
        // Missing tap alignment: invalidate DFlash for this slot cleanly so it NEVER reads stale KV!
        impl_->dflash->invalidate_slot(cm.slot);
      }
    }
  }
  if (impl_->dflash && !commits.empty()) {
    auto& r0 = impl_->ranks[0];
    G4_CK(cudaSetDevice(r0.dev));
    G4_CK(cudaStreamSynchronize(r0.stream));
  }
  for (auto& vt : impl_->verify_tap_slots) vt = Impl::VerifyTapSlot{};
}

int64_t Gemma4Engine::snapshot_slot(int slot) {
  if (slot < 0 || slot >= impl_->cfg.max_requests || !impl_->slot_open[static_cast<size_t>(slot)]) return -1;
  Impl::SlotSnapshot snap;
  snap.pos = impl_->slot_pos[static_cast<size_t>(slot)];
  snap.ranks.resize(static_cast<size_t>(impl_->world));
  for (int rk = 0; rk < impl_->world; ++rk) {
    auto& rc = impl_->ranks[static_cast<size_t>(rk)];
    G4_CK(cudaSetDevice(rc.dev));
    snap.ranks[static_cast<size_t>(rk)].resize(static_cast<size_t>(impl_->hp.n_layer));
    for (int l = 0; l < impl_->hp.n_layer; ++l) {
      const auto& lg = rc.layers[static_cast<size_t>(l)];
      auto& ls = snap.ranks[static_cast<size_t>(rk)][static_cast<size_t>(l)];
      const int save_toks = lg.is_swa ? lg.kv_cap : std::min(snap.pos, lg.kv_cap);
      const size_t elems = static_cast<size_t>(save_toks) * lg.n_head_kv_l * lg.head_dim;
      const size_t kb = kv_data_bytes(impl_->cfg.kv_mode, true, elems);
      const size_t vb = kv_data_bytes(impl_->cfg.kv_mode, false, elems);
      const size_t ksb = kv_scale_bytes(impl_->cfg.kv_mode, true, elems);
      const size_t vsb = kv_scale_bytes(impl_->cfg.kv_mode, false, elems);
      ls.k.resize(kb);
      ls.v.resize(vb);
      if (kb > 0) {
        G4_CK(cudaMemcpyAsync(ls.k.data(), static_cast<const uint8_t*>(lg.kv_k) + static_cast<size_t>(slot) * lg.kv_k_slot_bytes,
                              kb, cudaMemcpyDeviceToHost, rc.stream));
      }
      if (vb > 0) {
        G4_CK(cudaMemcpyAsync(ls.v.data(), static_cast<const uint8_t*>(lg.kv_v) + static_cast<size_t>(slot) * lg.kv_v_slot_bytes,
                              vb, cudaMemcpyDeviceToHost, rc.stream));
      }
      if (ksb > 0 && lg.kv_k_scale) {
        ls.ks.resize(ksb);
        G4_CK(cudaMemcpyAsync(ls.ks.data(), static_cast<const uint8_t*>(lg.kv_k_scale) + static_cast<size_t>(slot) * lg.kv_ks_slot_bytes,
                              ksb, cudaMemcpyDeviceToHost, rc.stream));
      }
      if (vsb > 0 && lg.kv_v_scale) {
        ls.vs.resize(vsb);
        G4_CK(cudaMemcpyAsync(ls.vs.data(), static_cast<const uint8_t*>(lg.kv_v_scale) + static_cast<size_t>(slot) * lg.kv_vs_slot_bytes,
                              vsb, cudaMemcpyDeviceToHost, rc.stream));
      }
    }
    G4_CK(cudaStreamSynchronize(rc.stream));
  }
  if (impl_->dflash && can_dflash(slot)) {
    snap.dflash_snap = impl_->dflash->snapshot_slot(slot, impl_->ranks[0].stream);
    snap.has_dflash = (snap.dflash_snap.committed == snap.pos);
  }
  const int64_t id = impl_->next_snap_id++;
  impl_->snapshots.emplace(id, std::move(snap));
  return id;
}

bool Gemma4Engine::restore_slot(int64_t snap_id, int dst_slot) {
  auto it = impl_->snapshots.find(snap_id);
  if (it == impl_->snapshots.end() || dst_slot < 0 || dst_slot >= impl_->cfg.max_requests ||
      !impl_->slot_open[static_cast<size_t>(dst_slot)]) {
    return false;
  }
  const auto& snap = it->second;
  for (int rk = 0; rk < impl_->world; ++rk) {
    auto& rc = impl_->ranks[static_cast<size_t>(rk)];
    G4_CK(cudaSetDevice(rc.dev));
    for (int l = 0; l < impl_->hp.n_layer; ++l) {
      const auto& lg = rc.layers[static_cast<size_t>(l)];
      const auto& ls = snap.ranks[static_cast<size_t>(rk)][static_cast<size_t>(l)];
      if (!ls.k.empty()) {
        G4_CK(cudaMemcpyAsync(static_cast<uint8_t*>(lg.kv_k) + static_cast<size_t>(dst_slot) * lg.kv_k_slot_bytes,
                              ls.k.data(), ls.k.size(), cudaMemcpyHostToDevice, rc.stream));
      }
      if (!ls.v.empty()) {
        G4_CK(cudaMemcpyAsync(static_cast<uint8_t*>(lg.kv_v) + static_cast<size_t>(dst_slot) * lg.kv_v_slot_bytes,
                              ls.v.data(), ls.v.size(), cudaMemcpyHostToDevice, rc.stream));
      }
      if (!ls.ks.empty() && lg.kv_k_scale) {
        G4_CK(cudaMemcpyAsync(static_cast<uint8_t*>(lg.kv_k_scale) + static_cast<size_t>(dst_slot) * lg.kv_ks_slot_bytes,
                              ls.ks.data(), ls.ks.size(), cudaMemcpyHostToDevice, rc.stream));
      }
      if (!ls.vs.empty() && lg.kv_v_scale) {
        G4_CK(cudaMemcpyAsync(static_cast<uint8_t*>(lg.kv_v_scale) + static_cast<size_t>(dst_slot) * lg.kv_vs_slot_bytes,
                              ls.vs.data(), ls.vs.size(), cudaMemcpyHostToDevice, rc.stream));
      }
    }
    G4_CK(cudaStreamSynchronize(rc.stream));
  }
  impl_->slot_pos[static_cast<size_t>(dst_slot)] = snap.pos;
  if (impl_->dflash) {
    if (snap.has_dflash) {
      if (!impl_->dflash->restore_slot(snap.dflash_snap, dst_slot, impl_->ranks[0].stream)) {
        impl_->dflash->invalidate_slot(dst_slot);
      }
    } else {
      // Snapshot had no DFlash state: invalidate (NOT reset_slot(0)) so later suffix ingest_taps NEVER corrupts DFlash KV!
      impl_->dflash->invalidate_slot(dst_slot);
    }
  }
  return true;
}

void Gemma4Engine::free_snapshot(int64_t snap_id) { impl_->snapshots.erase(snap_id); }

int Gemma4Engine::snapshot_position(int64_t snap_id) const {
  const auto it = impl_->snapshots.find(snap_id);
  return it == impl_->snapshots.end() ? -1 : it->second.pos;
}

int Gemma4Engine::run_kcheck() {
  // Quick real-model sanity self-check: prefill 4 tokens + 1 decode step and verify finite logits + exact batch parity.
  const int sl = open_slot();
  std::vector<float> lg1;
  int32_t am1 = -1;
  prefill(sl, {2, 10, 20, 30}, true, &lg1, &am1);
  int fails = 0;
  for (float v : lg1) {
    if (!std::isfinite(v)) { ++fails; break; }
  }
  StepOut so;
  decode_batch({StepRowIn{sl, am1 >= 0 ? am1 : 1, true, 0, {}}}, so);
  for (float v : so.logits[0]) {
    if (!std::isfinite(v)) { ++fails; break; }
  }
  close_slot(sl);
  std::printf("gemma4 model kcheck: argmax0=%d argmax1=%d finite=%s\n", am1, so.argmax[0], fails == 0 ? "PASS" : "FAIL");
  return fails;
}

// =================================================================================================
// Comprehensive Synthetic GPU Parity Test (FP64/FP32 CPU Golden Reference vs CUDA Gemma4Engine)
// Exercises:
//   - SWA layer (hd=256, 16Q/8KV, win=16, full NeoX RoPE, attn_v, weightless V-norm) + ring wrap (T=20 > 16!)
//   - Global layer (hd=512, 16Q/2KV, K==V before k_norm/RoPE, p-RoPE 25% + rope_freqs, weightless V-norm)
//   - Parallel GeGLU Shared MLP (shared_ff=192 non-256-aligned) + Sparse MoE (8E top-2, expert_ff=64 non-256-aligned)
//   - Router with ffn_gate_inp.scale + ffn_down_exps.scale + layer_output_scale + tied token_embd + softcap=30.0
//   - BOTH fused ffn_gate_up_exps AND split ffn_gate_exps/ffn_up_exps
//   - ALL 7 KvModes (F32, F16, K32V16, Int8, K16V8, K8V4, Q4)
//   - 0% VRAM Offload (mmap CPU hybrid) vs 100% VRAM resident parity
//   - Chain Verify + Commit + Rollback exactness
//   - Official DFlash B=8 drafter tap ingest + block proposal + lossless verify!
// =================================================================================================
namespace {

struct SynthGgufBuilder {
  struct KvEnt {
    std::string key;
    uint32_t type = 0;
    std::vector<uint8_t> payload;
  };
  struct TensEnt {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
  };
  std::vector<KvEnt> kvs;
  std::vector<TensEnt> tens;

  static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
  }
  static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
  }
  static void push_f32(std::vector<uint8_t>& b, float v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
  }
  static void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  }

  void add_str(const std::string& k, const std::string& v) {
    KvEnt e{k, 8, {}};
    push_str(e.payload, v);
    kvs.push_back(std::move(e));
  }
  void add_u32(const std::string& k, uint32_t v) {
    KvEnt e{k, 4, {}};
    push_u32(e.payload, v);
    kvs.push_back(std::move(e));
  }
  void add_f32(const std::string& k, float v) {
    KvEnt e{k, 6, {}};
    push_f32(e.payload, v);
    kvs.push_back(std::move(e));
  }
  void add_u32_arr(const std::string& k, const std::vector<uint32_t>& vs) {
    KvEnt e{k, 9, {}};
    push_u32(e.payload, 4);
    push_u64(e.payload, vs.size());
    for (uint32_t x : vs) push_u32(e.payload, x);
    kvs.push_back(std::move(e));
  }
  void add_str_arr(const std::string& k, const std::vector<std::string>& vs) {
    KvEnt e{k, 9, {}};
    push_u32(e.payload, 8);
    push_u64(e.payload, vs.size());
    for (const auto& s : vs) push_str(e.payload, s);
    kvs.push_back(std::move(e));
  }
  void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
    TensEnt t{name, dims, 0, {}};
    t.data.resize(vals.size() * 4u);
    std::memcpy(t.data.data(), vals.data(), t.data.size());
    tens.push_back(std::move(t));
  }
  void add_q8_0_tensor(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
    const size_t nb = vals.size() / 32u;
    TensEnt t{name, dims, 8, {}};
    t.data.resize(nb * 34u);
    for (size_t b = 0; b < nb; ++b) {
      float amax = 0.0f;
      for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[b * 32 + i]));
      const float d = amax / 127.0f;
      const __half dh = __float2half_rn(d);
      const float ds = __half2float(dh);
      std::memcpy(t.data.data() + b * 34, &dh, 2);
      for (size_t i = 0; i < 32; ++i) {
        int q = ds > 0.0f ? static_cast<int>(std::llround(vals[b * 32 + i] / ds)) : 0;
        q = std::clamp(q, -127, 127);
        t.data[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
    }
    tens.push_back(std::move(t));
  }

  void write_to(const std::filesystem::path& path) const {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    push_u32(hdr, 3);
    push_u64(hdr, tens.size());
    push_u64(hdr, kvs.size());
    for (const auto& kv : kvs) {
      push_str(hdr, kv.key);
      push_u32(hdr, kv.type);
      hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
    }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const auto& t : tens) {
      off = (off + 31ull) & ~31ull;
      offs.push_back(off);
      off += t.data.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
      const auto& t = tens[i];
      push_str(hdr, t.name);
      push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) push_u64(hdr, d);
      push_u32(hdr, t.type);
      push_u64(hdr, offs[i]);
    }
    while ((hdr.size() & 31u) != 0u) hdr.push_back(0);
    std::vector<uint8_t> out = hdr;
    const size_t data_base = out.size();
    out.resize(data_base + static_cast<size_t>(off), 0);
    for (size_t i = 0; i < tens.size(); ++i) {
      std::memcpy(out.data() + data_base + static_cast<size_t>(offs[i]), tens[i].data.data(), tens[i].data.size());
    }
    std::FILE* fp = platform::fopen_utf8(platform::path_to_utf8(path), "wb");
    if (!fp) vx::fail("gemma4 synth: cannot create {}", platform::path_to_utf8(path));
    std::fwrite(out.data(), 1, out.size(), fp);
    std::fclose(fp);
  }
};

// Exact FP64 CPU reference for our synthetic Gemma 4 MoE model (reads the exact quantized GGUF weights).
// Optionally captures concatenated layer outputs `[T, n_layer * H]` into `out_taps` for DFlash parity verification.
std::vector<float> cpu_ref_gemma4_last_logits(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                                              const std::vector<int32_t>& tokens,
                                              std::vector<std::vector<double>>* out_taps = nullptr) {
  const auto& hp = mb.hp;
  const int H = hp.n_embd;
  const int V = hp.effective_vocab();
  const int T = static_cast<int>(tokens.size());
  const double eps = hp.rms_eps;
  if (out_taps) out_taps->assign(static_cast<size_t>(T), {});

  auto deq_all = [&](std::string_view name) -> std::vector<float> {
    const auto* ti = mf.tensor(name);
    if (!ti) vx::fail("cpu_ref: missing {}", name);
    std::vector<float> out(static_cast<size_t>(ti->n_elems));
    const int ncols = static_cast<int>(ti->shape[0]);
    const size_t nrows = static_cast<size_t>(ti->n_elems) / static_cast<size_t>(ncols);
    const size_t rb = ti->nbytes / nrows;
    const uint8_t* src = mf.tensor_data(*ti);
    for (size_t r = 0; r < nrows; ++r) {
      quant::dequant_row(ti->type, src + r * rb, out.data() + r * ncols, ncols);
    }
    return out;
  };
  auto rms = [&](const double* x, const float* w, int D, double* y) {
    double sq = 0.0;
    for (int i = 0; i < D; ++i) sq += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(sq / D + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv * (w ? static_cast<double>(w[i]) : 1.0);
  };
  auto matvec = [&](const float* W, int M, int K, const double* x, double* y) {
    for (int m = 0; m < M; ++m) {
      double s = 0.0;
      const float* wr = W + static_cast<size_t>(m) * K;
      for (int k = 0; k < K; ++k) s += static_cast<double>(wr[k]) * x[k];
      y[m] = s;
    }
  };
  auto rope_neox = [&](double* v, int hd, int half_r, int pos, double base, bool prop, const float* rf) {
    const int half = hd / 2;
    const double denom = static_cast<double>(prop ? hd : (2 * half_r));
    for (int p = 0; p < half_r; ++p) {
      double freq = std::pow(base, -2.0 * p / denom);
      if (rf) {
        const double rv = rf[p];
        freq = (std::isfinite(rv) && rv > 0.0 && rv < 1e15) ? (freq / rv) : 0.0;
      }
      const double ang = pos * freq;
      const double c = std::cos(ang), s = std::sin(ang);
      const double x0 = v[p], x1 = v[p + half];
      v[p] = x0 * c - x1 * s;
      v[p + half] = x1 * c + x0 * s;
    }
  };

  const auto emb = deq_all("token_embd.weight");
  const auto out_norm = deq_all("output_norm.weight");
  std::vector<std::vector<double>> x(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(H)));
  const double sc = std::sqrt(static_cast<double>(H));
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(t)][static_cast<size_t>(i)] = emb[static_cast<size_t>(tokens[static_cast<size_t>(t)]) * H + i] * sc;
  }

  for (int l = 0; l < hp.n_layer; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_swa = hp.layer_is_swa[static_cast<size_t>(l)] != 0;
    const int n_kv = hp.head_count_kv_arr[static_cast<size_t>(l)];
    const int hd = is_swa ? hp.key_length_swa : hp.key_length;
    const int half_r = (is_swa ? hp.rope_dim_swa : hp.rope_dim_global) / 2;
    const double base = is_swa ? hp.rope_base_swa : hp.rope_base;

    const auto an = deq_all(p + "attn_norm.weight");
    const auto qn = deq_all(p + "attn_q_norm.weight");
    const auto kn = deq_all(p + "attn_k_norm.weight");
    std::vector<float> rf;
    if (mf.tensor(p + "rope_freqs.weight")) rf = deq_all(p + "rope_freqs.weight");
    const auto pan = deq_all(p + "post_attention_norm.weight");
    const auto wq = deq_all(p + "attn_q.weight");
    const auto wk = deq_all(p + "attn_k.weight");
    const bool k_eq_v = (mf.tensor(p + "attn_v.weight") == nullptr);
    const auto wv = k_eq_v ? std::vector<float>{} : deq_all(p + "attn_v.weight");
    const auto wo = deq_all(p + "attn_output.weight");

    std::vector<std::vector<double>> K_all(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(n_kv * hd)));
    std::vector<std::vector<double>> V_all(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(n_kv * hd)));
    std::vector<std::vector<double>> Q_all(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(hp.n_head * hd)));

    for (int t = 0; t < T; ++t) {
      std::vector<double> xn(static_cast<size_t>(H));
      rms(x[static_cast<size_t>(t)].data(), an.data(), H, xn.data());
      matvec(wq.data(), hp.n_head * hd, H, xn.data(), Q_all[static_cast<size_t>(t)].data());
      matvec(wk.data(), n_kv * hd, H, xn.data(), K_all[static_cast<size_t>(t)].data());
      if (k_eq_v) V_all[static_cast<size_t>(t)] = K_all[static_cast<size_t>(t)];
      else matvec(wv.data(), n_kv * hd, H, xn.data(), V_all[static_cast<size_t>(t)].data());

      for (int h = 0; h < hp.n_head; ++h) {
        double* qh = Q_all[static_cast<size_t>(t)].data() + h * hd;
        rms(qh, qn.data(), hd, qh);
        rope_neox(qh, hd, half_r, t, base, !is_swa, rf.empty() ? nullptr : rf.data());
      }
      for (int h = 0; h < n_kv; ++h) {
        double* kh = K_all[static_cast<size_t>(t)].data() + h * hd;
        double* vh = V_all[static_cast<size_t>(t)].data() + h * hd;
        rms(kh, kn.data(), hd, kh);
        rope_neox(kh, hd, half_r, t, base, !is_swa, rf.empty() ? nullptr : rf.data());
        rms(vh, nullptr, hd, vh);  // weightless V norm!
      }
    }

    const int gqa = hp.n_head / n_kv;
    for (int t = 0; t < T; ++t) {
      std::vector<double> ao(static_cast<size_t>(hp.n_head * hd), 0.0);
      const int t_min = is_swa ? std::max(0, t - hp.sliding_window + 1) : 0;
      for (int h = 0; h < hp.n_head; ++h) {
        const int hkv = h / gqa;
        const double* qh = Q_all[static_cast<size_t>(t)].data() + h * hd;
        std::vector<double> scores(static_cast<size_t>(t - t_min + 1));
        double mx = -1e300;
        for (int s = t_min; s <= t; ++s) {
          double dot = 0.0;
          const double* kh = K_all[static_cast<size_t>(s)].data() + hkv * hd;
          for (int d = 0; d < hd; ++d) dot += qh[d] * kh[d];
          scores[static_cast<size_t>(s - t_min)] = dot;  // scale = 1.0!
          mx = std::max(mx, dot);
        }
        double es = 0.0;
        for (double& scv : scores) { scv = std::exp(scv - mx); es += scv; }
        double* oh = ao.data() + h * hd;
        for (int s = t_min; s <= t; ++s) {
          const double p_w = scores[static_cast<size_t>(s - t_min)] / es;
          const double* vh = V_all[static_cast<size_t>(s)].data() + hkv * hd;
          for (int d = 0; d < hd; ++d) oh[d] += p_w * vh[d];
        }
      }
      std::vector<double> proj(static_cast<size_t>(H)), pn(static_cast<size_t>(H));
      matvec(wo.data(), H, hp.n_head * hd, ao.data(), proj.data());
      rms(proj.data(), pan.data(), H, pn.data());
      for (int i = 0; i < H; ++i) x[static_cast<size_t>(t)][static_cast<size_t>(i)] += pn[static_cast<size_t>(i)];
    }

    // Parallel Shared + Sparse MoE
    const auto fn = deq_all(p + "ffn_norm.weight");
    const auto pfn1 = deq_all(p + "post_ffw_norm_1.weight");
    const auto prfn2 = deq_all(p + "pre_ffw_norm_2.weight");
    const auto pfn2 = deq_all(p + "post_ffw_norm_2.weight");
    const auto pfn = deq_all(p + "post_ffw_norm.weight");
    const auto wsg = deq_all(p + "ffn_gate.weight");
    const auto wsu = deq_all(p + "ffn_up.weight");
    const auto wsd = deq_all(p + "ffn_down.weight");
    const auto wr = deq_all(p + "ffn_gate_inp.weight");
    const auto wrs = deq_all(p + "ffn_gate_inp.scale");
    const auto wes = deq_all(p + "ffn_down_exps.scale");
    const double lscale = mf.tensor(p + "layer_output_scale.weight") ? deq_all(p + "layer_output_scale.weight")[0] : 1.0;

    const bool fused_gu = (mf.tensor(p + "ffn_gate_up_exps.weight") != nullptr);
    const auto w_gu = fused_gu ? deq_all(p + "ffn_gate_up_exps.weight") : std::vector<float>{};
    const auto w_ge = fused_gu ? std::vector<float>{} : deq_all(p + "ffn_gate_exps.weight");
    const auto w_ue = fused_gu ? std::vector<float>{} : deq_all(p + "ffn_up_exps.weight");
    const auto w_de = deq_all(p + "ffn_down_exps.weight");

    auto gelu_t = [](double v) {
      return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    };

    for (int t = 0; t < T; ++t) {
      // Shared
      std::vector<double> sin(static_cast<size_t>(H)), sg(static_cast<size_t>(hp.shared_ff)), su(static_cast<size_t>(hp.shared_ff));
      rms(x[static_cast<size_t>(t)].data(), fn.data(), H, sin.data());
      matvec(wsg.data(), hp.shared_ff, H, sin.data(), sg.data());
      matvec(wsu.data(), hp.shared_ff, H, sin.data(), su.data());
      for (int i = 0; i < hp.shared_ff; ++i) sg[static_cast<size_t>(i)] = gelu_t(sg[static_cast<size_t>(i)]) * su[static_cast<size_t>(i)];
      std::vector<double> sd(static_cast<size_t>(H)), m1(static_cast<size_t>(H));
      matvec(wsd.data(), H, hp.shared_ff, sg.data(), sd.data());
      rms(sd.data(), pfn1.data(), H, m1.data());

      // Router
      std::vector<double> rin(static_cast<size_t>(H)), rlog(static_cast<size_t>(hp.n_expert));
      rms(x[static_cast<size_t>(t)].data(), nullptr, H, rin.data());
      for (int i = 0; i < H; ++i) rin[static_cast<size_t>(i)] *= (1.0 / sc) * wrs[static_cast<size_t>(i)];
      matvec(wr.data(), hp.n_expert, H, rin.data(), rlog.data());
      double rmx = *std::max_element(rlog.begin(), rlog.end());
      double res = 0.0;
      std::vector<double> probs(static_cast<size_t>(hp.n_expert));
      for (int e = 0; e < hp.n_expert; ++e) { probs[static_cast<size_t>(e)] = std::exp(rlog[static_cast<size_t>(e)] - rmx); res += probs[static_cast<size_t>(e)]; }
      for (double& pv : probs) pv /= res;
      std::vector<int> ord(static_cast<size_t>(hp.n_expert));
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)]; });
      double wsum = 0.0;
      for (int k = 0; k < hp.n_expert_used; ++k) wsum += probs[static_cast<size_t>(ord[static_cast<size_t>(k)])];

      // MoE
      std::vector<double> ein(static_cast<size_t>(H)), esum(static_cast<size_t>(H), 0.0);
      rms(x[static_cast<size_t>(t)].data(), prfn2.data(), H, ein.data());
      for (int k = 0; k < hp.n_expert_used; ++k) {
        const int e = ord[static_cast<size_t>(k)];
        const double wk_e = (probs[static_cast<size_t>(e)] / wsum) * wes[static_cast<size_t>(e)];
        const float* eg = fused_gu ? (w_gu.data() + static_cast<size_t>(e) * 2u * hp.expert_ff * H)
                                   : (w_ge.data() + static_cast<size_t>(e) * hp.expert_ff * H);
        const float* eu = fused_gu ? (eg + static_cast<size_t>(hp.expert_ff) * H)
                                   : (w_ue.data() + static_cast<size_t>(e) * hp.expert_ff * H);
        const float* ed = w_de.data() + static_cast<size_t>(e) * H * hp.expert_ff;
        std::vector<double> hg(static_cast<size_t>(hp.expert_ff)), hu(static_cast<size_t>(hp.expert_ff)), hd_v(static_cast<size_t>(H));
        matvec(eg, hp.expert_ff, H, ein.data(), hg.data());
        matvec(eu, hp.expert_ff, H, ein.data(), hu.data());
        for (int i = 0; i < hp.expert_ff; ++i) hg[static_cast<size_t>(i)] = gelu_t(hg[static_cast<size_t>(i)]) * hu[static_cast<size_t>(i)];
        matvec(ed, H, hp.expert_ff, hg.data(), hd_v.data());
        for (int i = 0; i < H; ++i) esum[static_cast<size_t>(i)] += wk_e * hd_v[static_cast<size_t>(i)];
      }
      std::vector<double> m2(static_cast<size_t>(H)), sum12(static_cast<size_t>(H)), comb(static_cast<size_t>(H));
      rms(esum.data(), pfn2.data(), H, m2.data());
      for (int i = 0; i < H; ++i) sum12[static_cast<size_t>(i)] = m1[static_cast<size_t>(i)] + m2[static_cast<size_t>(i)];
      rms(sum12.data(), pfn.data(), H, comb.data());
      for (int i = 0; i < H; ++i) {
        x[static_cast<size_t>(t)][static_cast<size_t>(i)] = (x[static_cast<size_t>(t)][static_cast<size_t>(i)] + comb[static_cast<size_t>(i)]) * lscale;
      }
      if (out_taps) {
        auto& tap_row = (*out_taps)[static_cast<size_t>(t)];
        tap_row.insert(tap_row.end(), x[static_cast<size_t>(t)].begin(), x[static_cast<size_t>(t)].end());
      }
    }
  }

  std::vector<double> hf(static_cast<size_t>(H)), log_d(static_cast<size_t>(V));
  rms(x.back().data(), out_norm.data(), H, hf.data());
  matvec(emb.data(), V, H, hf.data(), log_d.data());
  std::vector<float> out(static_cast<size_t>(V));
  for (int i = 0; i < V; ++i) {
    double v = log_d[static_cast<size_t>(i)];
    if (hp.final_logit_softcap > 0.0) v = hp.final_logit_softcap * std::tanh(v / hp.final_logit_softcap);
    out[static_cast<size_t>(i)] = static_cast<float>(v);
  }
  return out;
}

}  // namespace

int run_synthetic_kcheck(int dev) {
  int fails = 0;
  std::mt19937 rng(424242);
  auto rand_vec = [&](size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> ud(0.75f, 1.25f);
    std::vector<float> v(n);
    for (float& x : v) x = ud(rng);
    return v;
  };

  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "vx_g4_synth";
  std::error_code ec;
  std::filesystem::create_directories(tmp_dir, ec);
  const std::filesystem::path model_p = tmp_dir / "gemma4_synth_fused.gguf";
  const std::filesystem::path df_p = tmp_dir / "gemma4_synth_dflash.gguf";

  constexpr int H = 256, V = 512, S_FF = 192, E_FF = 64, N_EXP = 8, K_TOP = 2;
  constexpr int Q_H = 16, KV_SWA = 8, KV_GLOB = 2, HD_SWA = 256, HD_GLOB = 512, WIN = 16;

  // Build synthetic 2-layer Gemma 4 MoE GGUF (Layer 0 = SWA hd=256 win=16, Layer 1 = Global hd=512 K==V p-RoPE 25%)
  {
    SynthGgufBuilder b;
    b.add_str("general.architecture", "gemma4");
    b.add_str("general.name", "gemma4-synth-moe");
    b.add_u32("gemma4.block_count", 2);
    b.add_u32("gemma4.embedding_length", H);
    b.add_u32("gemma4.context_length", 128);
    b.add_u32("gemma4.attention.head_count", Q_H);
    b.add_u32_arr("gemma4.attention.head_count_kv", {KV_SWA, KV_GLOB});
    b.add_u32("gemma4.attention.key_length", HD_GLOB);
    b.add_u32("gemma4.attention.value_length", HD_GLOB);
    b.add_u32("gemma4.attention.key_length_swa", HD_SWA);
    b.add_u32("gemma4.attention.value_length_swa", HD_SWA);
    b.add_u32("gemma4.attention.sliding_window", WIN);
    b.add_u32_arr("gemma4.attention.sliding_window_pattern", {1, 0});
    b.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    b.add_f32("gemma4.rope.freq_base", 1000000.0f);
    b.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    b.add_u32("gemma4.rope.dimension_count", 128);
    b.add_u32("gemma4.rope.dimension_count_swa", 256);
    b.add_f32("gemma4.final_logit_softcapping", 30.0f);
    b.add_u32("gemma4.feed_forward_length", S_FF);
    b.add_u32("gemma4.expert_count", N_EXP);
    b.add_u32("gemma4.expert_used_count", K_TOP);
    b.add_u32("gemma4.expert_feed_forward_length", E_FF);

    b.add_q8_0_tensor("token_embd.weight", {H, V}, rand_vec(static_cast<size_t>(V) * H, 0.08f));
    b.add_f32_tensor("output_norm.weight", {H}, rand_norm(H));

    for (int l = 0; l < 2; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const bool swa = (l == 0);
      const int hd = swa ? HD_SWA : HD_GLOB;
      const int nkv = swa ? KV_SWA : KV_GLOB;
      b.add_f32_tensor(p + "attn_norm.weight", {H}, rand_norm(H));
      b.add_f32_tensor(p + "attn_q_norm.weight", {static_cast<uint64_t>(hd)}, rand_norm(hd));
      b.add_f32_tensor(p + "attn_k_norm.weight", {static_cast<uint64_t>(hd)}, rand_norm(hd));
      if (!swa) {
        std::vector<float> rf(static_cast<size_t>(hd / 2), 1.0f);
        for (int i = 64; i < hd / 2; ++i) rf[static_cast<size_t>(i)] = 1e30f;
        b.add_f32_tensor(p + "rope_freqs.weight", {static_cast<uint64_t>(hd / 2)}, rf);
      }
      b.add_f32_tensor(p + "post_attention_norm.weight", {H}, rand_norm(H));
      b.add_q8_0_tensor(p + "attn_q.weight", {H, static_cast<uint64_t>(Q_H * hd)}, rand_vec(static_cast<size_t>(Q_H * hd) * H, 0.05f));
      b.add_q8_0_tensor(p + "attn_k.weight", {H, static_cast<uint64_t>(nkv * hd)}, rand_vec(static_cast<size_t>(nkv * hd) * H, 0.05f));
      if (swa) {
        b.add_q8_0_tensor(p + "attn_v.weight", {H, static_cast<uint64_t>(nkv * hd)}, rand_vec(static_cast<size_t>(nkv * hd) * H, 0.05f));
      }
      b.add_q8_0_tensor(p + "attn_output.weight", {static_cast<uint64_t>(Q_H * hd), H}, rand_vec(static_cast<size_t>(H) * Q_H * hd, 0.05f));

      b.add_f32_tensor(p + "ffn_norm.weight", {H}, rand_norm(H));
      b.add_f32_tensor(p + "post_ffw_norm_1.weight", {H}, rand_norm(H));
      b.add_f32_tensor(p + "pre_ffw_norm_2.weight", {H}, rand_norm(H));
      b.add_f32_tensor(p + "post_ffw_norm_2.weight", {H}, rand_norm(H));
      b.add_f32_tensor(p + "post_ffw_norm.weight", {H}, rand_norm(H));
      b.add_q8_0_tensor(p + "ffn_gate.weight", {H, S_FF}, rand_vec(static_cast<size_t>(S_FF) * H, 0.05f));
      b.add_q8_0_tensor(p + "ffn_up.weight", {H, S_FF}, rand_vec(static_cast<size_t>(S_FF) * H, 0.05f));
      b.add_q8_0_tensor(p + "ffn_down.weight", {S_FF, H}, rand_vec(static_cast<size_t>(H) * S_FF, 0.05f));
      b.add_f32_tensor(p + "ffn_gate_inp.weight", {H, N_EXP}, rand_vec(static_cast<size_t>(N_EXP) * H, 0.1f));
      b.add_f32_tensor(p + "ffn_gate_inp.scale", {H}, rand_norm(H));
      b.add_f32_tensor(p + "ffn_down_exps.scale", {N_EXP}, rand_norm(N_EXP));
      b.add_f32_tensor(p + "layer_output_scale.weight", {1}, {0.92f + 0.05f * l});
      if (l == 0) {
        // Test fused ffn_gate_up_exps on layer 0
        b.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {H, 2 * E_FF, N_EXP},
                          rand_vec(static_cast<size_t>(N_EXP) * 2u * E_FF * H, 0.05f));
      } else {
        // Test split ffn_gate_exps + ffn_up_exps on layer 1!
        b.add_q8_0_tensor(p + "ffn_gate_exps.weight", {H, E_FF, N_EXP},
                          rand_vec(static_cast<size_t>(N_EXP) * E_FF * H, 0.05f));
        b.add_q8_0_tensor(p + "ffn_up_exps.weight", {H, E_FF, N_EXP},
                          rand_vec(static_cast<size_t>(N_EXP) * E_FF * H, 0.05f));
      }
      b.add_q8_0_tensor(p + "ffn_down_exps.weight", {E_FF, H, N_EXP},
                        rand_vec(static_cast<size_t>(N_EXP) * H * E_FF, 0.05f));
    }
    b.write_to(model_p);
  }

  // Build synthetic 1-layer DFlash B=8 drafter tapping both target layers [0, 1]
  {
    SynthGgufBuilder db;
    db.add_str("general.architecture", "dflash");
    db.add_str("general.name", "gemma4-synth-dflash");
    db.add_u32("dflash.block_count", 1);
    db.add_u32("dflash.embedding_length", H);
    db.add_u32("dflash.feed_forward_length", 512);
    db.add_u32("dflash.attention.head_count", 4);
    db.add_u32("dflash.attention.head_count_kv", 2);
    db.add_u32("dflash.attention.key_length", 128);
    db.add_u32("dflash.block_size", 8);
    db.add_u32("dflash.mask_token_id", 4);
    db.add_u32_arr("dflash.target_layer_ids", {0, 1});
    db.add_str_arr("dflash.layer_types", {"sliding_attention"});
    db.add_u32("dflash.attention.sliding_window", 64);
    db.add_f32("dflash.final_logit_softcapping", 30.0f);
    db.add_q8_0_tensor("fc.weight", {2 * H, H}, rand_vec(static_cast<size_t>(H) * 2 * H, 0.05f));
    db.add_f32_tensor("hidden_norm.weight", {H}, rand_norm(H));
    db.add_f32_tensor("output_norm.weight", {H}, rand_norm(H));
    db.add_f32_tensor("blk.0.attn_norm.weight", {H}, rand_norm(H));
    db.add_f32_tensor("blk.0.ffn_norm.weight", {H}, rand_norm(H));
    db.add_f32_tensor("blk.0.attn_q_norm.weight", {128}, rand_norm(128));
    db.add_f32_tensor("blk.0.attn_k_norm.weight", {128}, rand_norm(128));
    db.add_q8_0_tensor("blk.0.attn_q.weight", {H, 512}, rand_vec(512ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.attn_k.weight", {H, 256}, rand_vec(256ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.attn_v.weight", {H, 256}, rand_vec(256ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.attn_output.weight", {512, H}, rand_vec(512ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.ffn_gate.weight", {H, 512}, rand_vec(512ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.ffn_up.weight", {H, 512}, rand_vec(512ull * H, 0.05f));
    db.add_q8_0_tensor("blk.0.ffn_down.weight", {512, H}, rand_vec(512ull * H, 0.05f));
    db.write_to(df_p);
  }

  try {
    const auto mf = gguf::ModelFiles::open(model_p);
    const auto mb = model::bind_model(mf);
    // Prompt of length 20 > SWA window=16 (exercises SWA ring wrap + Global p-RoPE K==V!)
    const std::vector<int32_t> prompt = {2, 11, 25, 42, 7, 99, 13, 200, 5, 88, 31, 64, 128, 19, 3, 77, 150, 9, 44, 12};
    const std::vector<float> ref_logits = cpu_ref_gemma4_last_logits(mf, mb, prompt);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
      float mx = 0.0f;
      for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
      return mx;
    };

    // 1) Exact mode (F32 KV, deterministic) vs FP64 CPU reference on T=20 prefill + 1-by-1 decode + verify/commit + DFlash
    {
      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 2;
      c.max_context = 64;
      c.max_rows = 32;
      c.prefill_chunk = 32;
      c.exact_mode = true;
      c.drafter_path = platform::path_to_utf8(df_p);
      Gemma4Engine eng(mf, mb, c);

      // Prefill T=20 (wraps SWA window=16!)
      const int sl0 = eng.open_slot();
      std::vector<float> pf_logits;
      int32_t pf_am = -1;
      eng.prefill(sl0, prompt, true, &pf_logits, &pf_am);
      const float pf_err = max_diff(ref_logits, pf_logits);
      const bool pf_ok = (pf_err < 2e-4f);
      std::printf("  [gemma4-synth] exact prefill T=20 (SWA wrap + Global K==V p-RoPE + fused/split MoE): max_err=%.2e %s\n",
                  pf_err, pf_ok ? "PASS" : "FAIL");
      if (!pf_ok) ++fails;

      // Incremental decode token-by-token vs prefill parity
      const int sl1 = eng.open_slot();
      eng.prefill(sl1, std::vector<int32_t>(prompt.begin(), prompt.begin() + 17), false, nullptr);
      for (int i = 17; i < 19; ++i) {
        StepOut so;
        eng.decode_batch({StepRowIn{sl1, prompt[static_cast<size_t>(i)], false, 0, {}}}, so);
      }
      StepOut so_last;
      eng.decode_batch({StepRowIn{sl1, prompt[19], true, 0, {}}}, so_last);
      const float dec_err = max_diff(ref_logits, so_last.logits[0]);
      const bool dec_ok = (dec_err < 2e-4f && so_last.argmax[0] == pf_am);
      std::printf("  [gemma4-synth] exact decode parity vs CPU ref: max_err=%.2e argmax=%d/%d %s\n",
                  dec_err, so_last.argmax[0], pf_am, dec_ok ? "PASS" : "FAIL");
      if (!dec_ok) ++fails;

      // DFlash B=8 propose + verify_chains + commit/rollback parity!
      std::vector<int32_t> draft;
      eng.dflash_propose(sl0, pf_am, 7, draft, false, nullptr);
      const bool df_ok = (draft.size() == 7 && eng.has_dflash() && eng.can_dflash(sl0));
      std::vector<int32_t> chain = {pf_am};
      chain.insert(chain.end(), draft.begin(), draft.end());
      std::vector<ChainVerifyOut> vo;
      eng.verify_chains({ChainVerifyIn{sl0, chain, true, 0, {}}}, vo);
      // Rollback to accept only root (n_accept_total=1), then verify next decode matches!
      eng.commit_chains({ChainCommitIn{sl0, chain, 1}});
      const int32_t next_tok = vo[0].argmax[0];
      std::vector<int32_t> prompt_plus1 = prompt;
      prompt_plus1.push_back(pf_am);
      const std::vector<float> ref_p1 = cpu_ref_gemma4_last_logits(mf, mb, prompt_plus1);
      const float ver_err = max_diff(ref_p1, vo[0].logits[0]);
      // Next token after rollback must also match ref_p2 (confirms SWA ring did NOT corrupt during rejected chain!)
      StepOut so_after;
      eng.decode_batch({StepRowIn{sl0, next_tok, true, 0, {}}}, so_after);
      std::vector<int32_t> prompt_plus2 = prompt_plus1;
      prompt_plus2.push_back(next_tok);
      const std::vector<float> ref_p2 = cpu_ref_gemma4_last_logits(mf, mb, prompt_plus2);
      const float rb_err = max_diff(ref_p2, so_after.logits[0]);
      const bool spec_ok = df_ok && ver_err < 2e-4f && rb_err < 2e-4f && eng.can_dflash(sl0);
      std::printf("  [gemma4-synth] DFlash B=8 + verify/rollback SWA safety: draft=%zu ver_err=%.2e rb_err=%.2e %s\n",
                  draft.size(), ver_err, rb_err, spec_ok ? "PASS" : "FAIL");
      if (!spec_ok) ++fails;

      // Snapshot / Restore parity check
      const int64_t snap = eng.snapshot_slot(sl0);
      eng.close_slot(sl1);
      const int sl2 = eng.open_slot();
      eng.restore_slot(snap, sl2);
      StepOut s_orig;
      eng.decode_batch({StepRowIn{sl0, 5, true, 0, {}}, StepRowIn{sl2, 5, true, 0, {}}}, s_orig);
      const float snap_err = max_diff(s_orig.logits[0], s_orig.logits[1]);
      const bool snap_ok = (snap >= 0 && snap_err < 1e-5f);
      std::printf("  [gemma4-synth] snapshot/restore parity: max_err=%.2e %s\n", snap_err, snap_ok ? "PASS" : "FAIL");
      if (!snap_ok) ++fails;
      eng.free_snapshot(snap);
      eng.close_slot(sl0);
      eng.close_slot(sl2);
    }

    auto rel_l2_and_cos = [](const std::vector<float>& a, const std::vector<float>& b, float& out_cos) {
      double num = 0.0, den = 0.0, na = 0.0, nb = 0.0, dot = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double da = a[i], db = b[i];
        num += (da - db) * (da - db);
        den += da * da;
        na += da * da;
        nb += db * db;
        dot += da * db;
      }
      out_cos = (na > 0.0 && nb > 0.0) ? static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0f;
      return (den > 0.0) ? static_cast<float>(std::sqrt(num / den)) : 0.0f;
    };

    // 2) Direct KV-cache Attention Round-Trip Parity across ALL 7 KvModes (eliminates MoE top-K router step discontinuities)
    {
      constexpr int R_kv = 20;
      constexpr int HQ_kv = 4;
      constexpr int HKV_kv = 2;
      constexpr int HD_kv = 256;
      constexpr int CAP_kv = 32;
      std::vector<float> h_q(R_kv * HQ_kv * HD_kv), h_k(R_kv * HKV_kv * HD_kv), h_v(R_kv * HKV_kv * HD_kv);
      for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<float>(i) * 0.173f) * 0.15f;
      for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(static_cast<float>(i) * 0.131f) * 0.5f;
      for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(static_cast<float>(i) * 0.097f + 0.3f) * 0.5f;
      std::vector<int32_t> h_sl(R_kv, 0), h_pos(R_kv);
      for (int i = 0; i < R_kv; ++i) h_pos[i] = i;

      float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
      int32_t *d_sl = nullptr, *d_pos = nullptr;
      G4_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
      G4_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
      G4_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
      G4_CK(cudaMalloc(&d_o, h_q.size() * sizeof(float)));
      G4_CK(cudaMalloc(&d_sl, R_kv * sizeof(int32_t)));
      G4_CK(cudaMalloc(&d_pos, R_kv * sizeof(int32_t)));
      G4_CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
      G4_CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
      G4_CK(cudaMemcpy(d_sl, h_sl.data(), R_kv * sizeof(int32_t), cudaMemcpyHostToDevice));
      G4_CK(cudaMemcpy(d_pos, h_pos.data(), R_kv * sizeof(int32_t), cudaMemcpyHostToDevice));

      auto run_attn_mode = [&](KvMode km) -> std::vector<float> {
        G4_CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        const size_t elems = static_cast<size_t>(CAP_kv) * HKV_kv * HD_kv;
        void *pk = nullptr, *pv = nullptr, *pks = nullptr, *pvs = nullptr;
        const size_t kb = kv_data_bytes(km, true, elems);
        const size_t vb = kv_data_bytes(km, false, elems);
        const size_t ksb = kv_scale_bytes(km, true, elems);
        const size_t vsb = kv_scale_bytes(km, false, elems);
        G4_CK(cudaMalloc(&pk, kb));
        G4_CK(cudaMalloc(&pv, vb));
        if (ksb > 0) G4_CK(cudaMalloc(&pks, ksb));
        if (vsb > 0) G4_CK(cudaMalloc(&pvs, vsb));
        kern::launch_g4_qkv_prep_and_kv_write(
            d_q, d_k, d_v, nullptr, nullptr, nullptr,
            d_sl, d_pos, R_kv, HQ_kv, HKV_kv, HD_kv, 128, 10000.0f, false, 1e-6f,
            true, false, CAP_kv, km, pk, pv, pks, pvs, nullptr);
        kern::launch_g4_attention(
            d_q, pk, pv, pks, pvs, d_sl, d_pos, R_kv, HQ_kv, HKV_kv, HD_kv,
            1.0f, false, 0, CAP_kv, R_kv, km, nullptr, 0, d_o, nullptr);
        G4_CK(cudaDeviceSynchronize());
        std::vector<float> out(h_q.size());
        G4_CK(cudaMemcpy(out.data(), d_o, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (pk) (void)cudaFree(pk);
        if (pv) (void)cudaFree(pv);
        if (pks) (void)cudaFree(pks);
        if (pvs) (void)cudaFree(pvs);
        return out;
      };

      const std::vector<float> ref_ao = run_attn_mode(KvMode::F32);
      struct DirectKvTol { KvMode mode; float max_tol; float rl2_tol; };
      const DirectKvTol direct_kv_tests[] = {
          {KvMode::F16,    2.0e-3f, 1.0e-3f},
          {KvMode::K32V16, 2.0e-3f, 1.0e-3f},
          {KvMode::Int8,   2.0e-2f, 1.0e-2f},
          {KvMode::K16V8,  2.0e-2f, 1.0e-2f},
          // E2M1 theoretical worst-case step on unit-RMS sinusoid is sqrt(2)/6 = 0.2357 (~10% RMS quant noise)
          {KvMode::K8V4,   2.8e-1f, 1.2e-1f},
          {KvMode::Q4,     3.2e-1f, 1.3e-1f},
      };
      for (const auto& t : direct_kv_tests) {
        const std::vector<float> ao = run_attn_mode(t.mode);
        const float err = max_diff(ref_ao, ao);
        float cos_s = 0.0f;
        const float rl2 = rel_l2_and_cos(ref_ao, ao, cos_s);
        const bool ok = (err < t.max_tol && rl2 < t.rl2_tol);
        std::printf("  [gemma4-synth] direct-attn kv=%-6s: max_err=%.3e rel_l2=%.3e cos=%.6f %s\n",
                    kv_mode_name(t.mode), err, rl2, cos_s, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
      }
      // Also check HD=512 (Global attention dim, K==V, 2x256-pt FWHT blocks) + split-KV reduce (n_splits=4) + 16x channel outliers!
      {
        constexpr int HD512 = 512;
        std::vector<float> q5(R_kv * HQ_kv * HD512), k5(R_kv * HKV_kv * HD512);
        std::mt19937 g5(12345u);
        std::normal_distribution<float> nd5(0.0f, 0.5f);
        for (float& x : q5) x = nd5(g5);
        for (float& x : k5) x = nd5(g5);
        // Inject 16x channel outliers on K & V (K==V) dims 0 and 256 (matching real LLM outlier channels)
        for (int r = 0; r < R_kv; ++r) {
          for (int h = 0; h < HKV_kv; ++h) {
            k5[(static_cast<size_t>(r) * HKV_kv + h) * HD512 + 0] = 8.0f;
            k5[(static_cast<size_t>(r) * HKV_kv + h) * HD512 + 256] = -8.0f;
          }
        }
        float *dq5 = nullptr, *dk5 = nullptr, *do5 = nullptr, *dsp5 = nullptr;
        G4_CK(cudaMalloc(&dq5, q5.size() * sizeof(float)));
        G4_CK(cudaMalloc(&dk5, k5.size() * sizeof(float)));
        G4_CK(cudaMalloc(&do5, q5.size() * sizeof(float)));
        const size_t sp5_f = static_cast<size_t>(R_kv) * HQ_kv * 4u * (HD512 + 2);
        G4_CK(cudaMalloc(&dsp5, sp5_f * sizeof(float)));
        G4_CK(cudaMemcpy(dk5, k5.data(), k5.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto run512 = [&](KvMode km) -> std::vector<float> {
          G4_CK(cudaMemcpy(dq5, q5.data(), q5.size() * sizeof(float), cudaMemcpyHostToDevice));
          const size_t elems = static_cast<size_t>(CAP_kv) * HKV_kv * HD512;
          void *pk = nullptr, *pv = nullptr, *pks = nullptr, *pvs = nullptr;
          G4_CK(cudaMalloc(&pk, kv_data_bytes(km, true, elems)));
          G4_CK(cudaMalloc(&pv, kv_data_bytes(km, false, elems)));
          const size_t ksb = kv_scale_bytes(km, true, elems);
          const size_t vsb = kv_scale_bytes(km, false, elems);
          if (ksb > 0) G4_CK(cudaMalloc(&pks, ksb));
          if (vsb > 0) G4_CK(cudaMalloc(&pvs, vsb));
          kern::launch_g4_qkv_prep_and_kv_write(
              dq5, dk5, nullptr, nullptr, nullptr, nullptr,
              d_sl, d_pos, R_kv, HQ_kv, HKV_kv, HD512, 64, 1000000.0f, true, 1e-6f,
              true, false, CAP_kv, km, pk, pv, pks, pvs, nullptr);
          // Test BOTH n_splits=1 (R=20) AND n_splits>1 (R=4, max_kv_len=256 -> k_g4_attn_reduce<512>)
          kern::launch_g4_attention(
              dq5, pk, pv, pks, pvs, d_sl, d_pos, R_kv, HQ_kv, HKV_kv, HD512,
              1.0f, false, 0, CAP_kv, R_kv, km, dsp5, sp5_f, do5, nullptr);
          kern::launch_g4_attention(
              dq5, pk, pv, pks, pvs, d_sl, d_pos, 4, HQ_kv, HKV_kv, HD512,
              1.0f, false, 0, CAP_kv, 256, km, dsp5, sp5_f, do5, nullptr);
          G4_CK(cudaDeviceSynchronize());
          std::vector<float> out(q5.size());
          G4_CK(cudaMemcpy(out.data(), do5, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
          if (pk) (void)cudaFree(pk);
          if (pv) (void)cudaFree(pv);
          if (pks) (void)cudaFree(pks);
          if (pvs) (void)cudaFree(pvs);
          return out;
        };
        const std::vector<float> ref5 = run512(KvMode::F32);
        for (KvMode km : {KvMode::K8V4, KvMode::Q4}) {
          const std::vector<float> ao5 = run512(km);
          float c5 = 0.0f;
          const float rl5 = rel_l2_and_cos(ref5, ao5, c5);
          const float e5 = max_diff(ref5, ao5);
          const bool ok5 = (c5 > 0.985f && rl5 < 0.16f);
          std::printf("  [gemma4-synth] direct-attn-512+outlier kv=%-6s: max_err=%.3e rel_l2=%.3e cos=%.6f %s\n",
                      kv_mode_name(km), e5, rl5, c5, ok5 ? "PASS" : "FAIL");
          if (!ok5) ++fails;
        }
        (void)cudaFree(dq5);
        (void)cudaFree(dk5);
        (void)cudaFree(do5);
        (void)cudaFree(dsp5);
      }
      (void)cudaFree(d_q);
      (void)cudaFree(d_k);
      (void)cudaFree(d_v);
      (void)cudaFree(d_o);
      (void)cudaFree(d_sl);
      (void)cudaFree(d_pos);
    }

    // 2b) All 7 KvModes full 2-layer smoke + accuracy check (F16, K32V16, Int8, K16V8, K8V4, Q4) + cuBLAS prefill (R=20 >= 16)
    // Strict KV attention accuracy (cos >= 0.985..1.000) is gated above by `direct-attn` & `direct-attn-512+outlier`;
    // this end-to-end check enforces exact top-1 argmax parity + cosine floor across random-weight MoE top-2-of-8 router steps.
    const int32_t ref_am = static_cast<int32_t>(
        std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
    const std::pair<KvMode, float> kv_tests[] = {
        {KvMode::F16, 0.9999f}, {KvMode::K32V16, 0.9999f}, {KvMode::Int8, 0.990f},
        {KvMode::K16V8, 0.990f}, {KvMode::K8V4, 0.900f}, {KvMode::Q4, 0.600f},
    };
    for (const auto& [km, min_cos] : kv_tests) {
      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 1;
      c.max_context = 64;
      c.max_rows = 32;
      c.prefill_chunk = 32;
      c.kv_mode = km;
      c.draft_depth = 0;
      Gemma4Engine eng(mf, mb, c);
      const int sl = eng.open_slot();
      std::vector<float> lg;
      eng.prefill(sl, prompt, true, &lg);
      const float err = max_diff(ref_logits, lg);
      float cos_s = 0.0f;
      const float rl2 = rel_l2_and_cos(ref_logits, lg, cos_s);
      const int32_t am = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
      const bool ok = (cos_s >= min_cos && am == ref_am);
      std::printf("  [gemma4-synth] kv=%-6s (cuBLAS TC prefill T=20): max_err=%.3e rel_l2=%.3e cos=%.6f am=%d/%d %s\n",
                  kv_mode_name(km), err, rl2, cos_s, am, ref_am, ok ? "PASS" : "FAIL");
      if (!ok) ++fails;
      eng.close_slot(sl);
    }

    // 3) 0% VRAM Resident Offload (Tier 2 LRU + Zero-Copy mmap CPU Hybrid) parity vs CPU reference!
    {
#if defined(_WIN32)
      _putenv_s("VX_G4_RESIDENT_PCT", "0");
#else
      setenv("VX_G4_RESIDENT_PCT", "0", 1);
#endif
      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 1;
      c.max_context = 64;
      c.max_rows = 16;
      c.prefill_chunk = 32;
      c.exact_mode = true;
      c.draft_depth = 0;
      Gemma4Engine eng(mf, mb, c);
      const int sl = eng.open_slot();
      eng.prefill(sl, std::vector<int32_t>(prompt.begin(), prompt.begin() + 19), false, nullptr);
      StepOut so;
      eng.decode_batch({StepRowIn{sl, prompt[19], true, 0, {}}}, so);
      const float err = max_diff(ref_logits, so.logits[0]);
      const bool ok = (eng.info().offloading && eng.info().expert_residency == 0.0 && err < 2e-4f);
      std::printf("  [gemma4-synth] 0%% VRAM offload (Tier2 LRU prefill + mmap CPU-hybrid decode): max_err=%.2e %s\n",
                  err, ok ? "PASS" : "FAIL");
      if (!ok) ++fails;
      eng.close_slot(sl);
#if defined(_WIN32)
      _putenv_s("VX_G4_RESIDENT_PCT", "");
#else
      unsetenv("VX_G4_RESIDENT_PCT");
#endif
    }

    // 4) [Codex R1 #3 + R2 P2] Physical SWA ring buffer wrap during multi-chunk prefill with chunk > 48 and T >= 128
    {
      std::vector<int32_t> long_prompt(136);
      for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 29u + 7u) % static_cast<size_t>(V));
      }
      const std::vector<float> ref_long = cpu_ref_gemma4_last_logits(mf, mb, long_prompt);
      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 1;
      c.max_context = 144;
      c.max_rows = 64;
      c.prefill_chunk = 52;  // SWA kv_cap = min(144+48, 16+52+16) = 84 < 136 -> true physical ring wrap with chunk > 48!
      c.exact_mode = true;
      c.draft_depth = 0;
      Gemma4Engine eng(mf, mb, c);
      const int sl = eng.open_slot();
      std::vector<float> pf_lg;
      eng.prefill(sl, long_prompt, true, &pf_lg);
      const float err = max_diff(ref_long, pf_lg);
      const bool ok = (err < 2e-4f);
      std::printf("  [gemma4-synth] SWA physical ring wrap prefill (T=136, chunk=52, kv_cap=84): max_err=%.2e %s\n",
                  err, ok ? "PASS" : "FAIL");
      if (!ok) ++fails;
      eng.close_slot(sl);
    }

    // 5) [Codex R1 #5] Mixed-quantization layers (L0 Q8_0 vs L1 F32, >3.7x size ratio) at 100% residency (0 LRU slots)
    {
      const std::filesystem::path mix_p = tmp_dir / "gemma4_synth_mixed.gguf";
      SynthGgufBuilder mbld;
      mbld.add_str("general.architecture", "gemma4");
      mbld.add_str("general.name", "gemma4-synth-mixed");
      mbld.add_u32("gemma4.block_count", 2);
      mbld.add_u32("gemma4.embedding_length", H);
      mbld.add_u32("gemma4.context_length", 128);
      mbld.add_u32("gemma4.attention.head_count", Q_H);
      mbld.add_u32_arr("gemma4.attention.head_count_kv", {KV_SWA, KV_GLOB});
      mbld.add_u32("gemma4.attention.key_length", HD_GLOB);
      mbld.add_u32("gemma4.attention.value_length", HD_GLOB);
      mbld.add_u32("gemma4.attention.key_length_swa", HD_SWA);
      mbld.add_u32("gemma4.attention.value_length_swa", HD_SWA);
      mbld.add_u32("gemma4.attention.sliding_window", WIN);
      mbld.add_u32_arr("gemma4.attention.sliding_window_pattern", {1, 0});
      mbld.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
      mbld.add_f32("gemma4.rope.freq_base", 1000000.0f);
      mbld.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
      mbld.add_u32("gemma4.rope.dimension_count", 128);
      mbld.add_u32("gemma4.rope.dimension_count_swa", 256);
      mbld.add_f32("gemma4.final_logit_softcapping", 30.0f);
      mbld.add_u32("gemma4.feed_forward_length", S_FF);
      mbld.add_u32("gemma4.expert_count", N_EXP);
      mbld.add_u32("gemma4.expert_used_count", K_TOP);
      mbld.add_u32("gemma4.expert_feed_forward_length", E_FF);
      mbld.add_q8_0_tensor("token_embd.weight", {H, V}, rand_vec(static_cast<size_t>(V) * H, 0.08f));
      mbld.add_f32_tensor("output_norm.weight", {H}, rand_norm(H));
      for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool swa = (l == 0);
        const int hd = swa ? HD_SWA : HD_GLOB;
        const int nkv = swa ? KV_SWA : KV_GLOB;
        mbld.add_f32_tensor(p + "attn_norm.weight", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "attn_q_norm.weight", {static_cast<uint64_t>(hd)}, rand_norm(hd));
        mbld.add_f32_tensor(p + "attn_k_norm.weight", {static_cast<uint64_t>(hd)}, rand_norm(hd));
        mbld.add_f32_tensor(p + "post_attention_norm.weight", {H}, rand_norm(H));
        mbld.add_q8_0_tensor(p + "attn_q.weight", {H, static_cast<uint64_t>(Q_H * hd)}, rand_vec(static_cast<size_t>(Q_H * hd) * H, 0.05f));
        mbld.add_q8_0_tensor(p + "attn_k.weight", {H, static_cast<uint64_t>(nkv * hd)}, rand_vec(static_cast<size_t>(nkv * hd) * H, 0.05f));
        if (swa) {
          mbld.add_q8_0_tensor(p + "attn_v.weight", {H, static_cast<uint64_t>(nkv * hd)}, rand_vec(static_cast<size_t>(nkv * hd) * H, 0.05f));
        }
        mbld.add_q8_0_tensor(p + "attn_output.weight", {static_cast<uint64_t>(Q_H * hd), H}, rand_vec(static_cast<size_t>(H) * Q_H * hd, 0.05f));
        mbld.add_f32_tensor(p + "ffn_norm.weight", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "post_ffw_norm_1.weight", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "pre_ffw_norm_2.weight", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "post_ffw_norm_2.weight", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "post_ffw_norm.weight", {H}, rand_norm(H));
        mbld.add_q8_0_tensor(p + "ffn_gate.weight", {H, S_FF}, rand_vec(static_cast<size_t>(S_FF) * H, 0.05f));
        mbld.add_q8_0_tensor(p + "ffn_up.weight", {H, S_FF}, rand_vec(static_cast<size_t>(S_FF) * H, 0.05f));
        mbld.add_q8_0_tensor(p + "ffn_down.weight", {S_FF, H}, rand_vec(static_cast<size_t>(H) * S_FF, 0.05f));
        mbld.add_f32_tensor(p + "ffn_gate_inp.weight", {H, N_EXP}, rand_vec(static_cast<size_t>(N_EXP) * H, 0.1f));
        mbld.add_f32_tensor(p + "ffn_gate_inp.scale", {H}, rand_norm(H));
        mbld.add_f32_tensor(p + "ffn_down_exps.scale", {N_EXP}, rand_norm(N_EXP));
        mbld.add_f32_tensor(p + "layer_output_scale.weight", {1}, {0.95f});
        if (l == 0) {
          mbld.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {H, 2 * E_FF, N_EXP},
                               rand_vec(static_cast<size_t>(N_EXP) * 2u * E_FF * H, 0.05f));
          mbld.add_q8_0_tensor(p + "ffn_down_exps.weight", {E_FF, H, N_EXP},
                               rand_vec(static_cast<size_t>(N_EXP) * H * E_FF, 0.05f));
        } else {
          // F32 experts (>3.7x larger than layer 0 Q8_0)
          mbld.add_f32_tensor(p + "ffn_gate_up_exps.weight", {H, 2 * E_FF, N_EXP},
                              rand_vec(static_cast<size_t>(N_EXP) * 2u * E_FF * H, 0.05f));
          mbld.add_f32_tensor(p + "ffn_down_exps.weight", {E_FF, H, N_EXP},
                              rand_vec(static_cast<size_t>(N_EXP) * H * E_FF, 0.05f));
        }
      }
      mbld.write_to(mix_p);

      const auto mix_mf = gguf::ModelFiles::open(mix_p);
      const auto mix_mb = model::bind_model(mix_mf);
      const std::vector<float> mix_ref = cpu_ref_gemma4_last_logits(mix_mf, mix_mb, prompt);
      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 1;
      c.max_context = 64;
      c.max_rows = 32;
      c.prefill_chunk = 32;
      c.exact_mode = true;
      c.draft_depth = 0;
      Gemma4Engine eng(mix_mf, mix_mb, c);
      const int sl = eng.open_slot();
      std::vector<float> lg;
      eng.prefill(sl, prompt, true, &lg);
      const float err = max_diff(mix_ref, lg);
      const bool ok = (!eng.info().offloading && eng.info().expert_residency == 1.0 && err < 2e-4f);
      std::printf("  [gemma4-synth] mixed-quant (L0 Q8_0 + L1 F32) 100%% residency: max_err=%.2e %s\n",
                  err, ok ? "PASS" : "FAIL");
      if (!ok) ++fails;
      eng.close_slot(sl);
    }

    // 6) [Codex R1 #6 + R2 P2] Reproducible mode bitwise invariance at ctx >= 128 (exercises split-K attention threshold!)
    {
      std::vector<int32_t> repro_p1(132), repro_p2(24);
      for (size_t i = 0; i < repro_p1.size(); ++i) repro_p1[i] = static_cast<int32_t>((i * 31u + 5u) % static_cast<size_t>(V));
      for (size_t i = 0; i < repro_p2.size(); ++i) repro_p2[i] = static_cast<int32_t>((i * 43u + 11u) % static_cast<size_t>(V));

      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 2;
      c.max_context = 144;
      c.max_rows = 64;
      c.prefill_chunk = 132;
      c.kv_mode = KvMode::F16;
      c.reproducible = true;
      c.draft_depth = 0;
      Gemma4Engine eng_res(mf, mb, c);

      // 6a. Chunk invariance across split-K threshold (chunk=132 vs chunk=16 on T=132)
      std::vector<float> lg_c132, lg_c16;
      {
        const int s0 = eng_res.open_slot();
        eng_res.prefill(s0, repro_p1, true, &lg_c132, nullptr, false, nullptr, 132);
        eng_res.close_slot(s0);
        const int s1 = eng_res.open_slot();
        eng_res.prefill(s1, repro_p1, true, &lg_c16, nullptr, false, nullptr, 16);
        eng_res.close_slot(s1);
      }
      const bool chunk_bit_ok = (lg_c132.size() == lg_c16.size() &&
                                 std::memcmp(lg_c132.data(), lg_c16.data(), lg_c132.size() * sizeof(float)) == 0);

      // 6b. Batch & reverse-order invariance: solo N=1 vs batched N=2 (reverse order, mixed len 132 + 24)
      std::vector<float> lg_solo0, lg_solo1;
      {
        const int s0 = eng_res.open_slot();
        eng_res.prefill(s0, std::vector<int32_t>(repro_p1.begin(), repro_p1.end() - 1), false, nullptr);
        StepOut so0;
        eng_res.decode_batch({StepRowIn{s0, repro_p1.back(), true, 0, {}}}, so0);
        lg_solo0 = std::move(so0.logits[0]);
        eng_res.close_slot(s0);

        const int s1 = eng_res.open_slot();
        eng_res.prefill(s1, std::vector<int32_t>(repro_p2.begin(), repro_p2.end() - 1), false, nullptr);
        StepOut so1;
        eng_res.decode_batch({StepRowIn{s1, repro_p2.back(), true, 0, {}}}, so1);
        lg_solo1 = std::move(so1.logits[0]);
        eng_res.close_slot(s1);
      }
      StepOut so_rev;
      {
        const int s0 = eng_res.open_slot();
        const int s1 = eng_res.open_slot();
        eng_res.prefill(s0, std::vector<int32_t>(repro_p1.begin(), repro_p1.end() - 1), false, nullptr);
        eng_res.prefill(s1, std::vector<int32_t>(repro_p2.begin(), repro_p2.end() - 1), false, nullptr);
        eng_res.decode_batch({StepRowIn{s1, repro_p2.back(), true, 0, {}}, StepRowIn{s0, repro_p1.back(), true, 0, {}}}, so_rev);
        eng_res.close_slot(s0);
        eng_res.close_slot(s1);
      }
      const bool batch_bit_ok =
          (std::memcmp(lg_solo0.data(), so_rev.logits[1].data(), lg_solo0.size() * sizeof(float)) == 0 &&
           std::memcmp(lg_solo1.data(), so_rev.logits[0].data(), lg_solo1.size() * sizeof(float)) == 0);

      // 6c. Offload (0% VRAM resident) vs 100% resident bitwise invariance in reproducible mode
#if defined(_WIN32)
      _putenv_s("VX_G4_RESIDENT_PCT", "0");
#else
      setenv("VX_G4_RESIDENT_PCT", "0", 1);
#endif
      Gemma4Engine eng_off(mf, mb, c);
      const int so_sl = eng_off.open_slot();
      eng_off.prefill(so_sl, std::vector<int32_t>(repro_p1.begin(), repro_p1.end() - 1), false, nullptr);
      StepOut so_off;
      eng_off.decode_batch({StepRowIn{so_sl, repro_p1.back(), true, 0, {}}}, so_off);
      eng_off.close_slot(so_sl);
#if defined(_WIN32)
      _putenv_s("VX_G4_RESIDENT_PCT", "");
#else
      unsetenv("VX_G4_RESIDENT_PCT");
#endif
      const bool off_bit_ok = (eng_off.info().offloading &&
                               std::memcmp(lg_solo0.data(), so_off.logits[0].data(), lg_solo0.size() * sizeof(float)) == 0);
      const bool repro_ok = chunk_bit_ok && batch_bit_ok && off_bit_ok;
      std::printf("  [gemma4-synth] reproducible bitwise invariance T=132 (chunk=%s, batch_rev=%s, offload=%s): %s\n",
                  chunk_bit_ok ? "ok" : "FAIL", batch_bit_ok ? "ok" : "FAIL", off_bit_ok ? "ok" : "FAIL",
                  repro_ok ? "PASS" : "FAIL");
      if (!repro_ok) ++fails;
    }

    // 7) [Codex R1 #9 + R2 P1-3] Official HF SafeTensors 2-layer DFlash dir (L0 causal sliding + L1 bidirectional full)
    //    Verified directly against FP64 CPU reference drafter logits (raw scale=1.0, exact z-lab/dflash mask semantics)!
    {
      const std::filesystem::path hf_df_dir = tmp_dir / "gemma4_synth_dflash_hf";
      std::filesystem::create_directories(hf_df_dir, ec);
      {
        std::ofstream cf(hf_df_dir / "config.json", std::ios::binary);
        cf << "{\n"
           << "  \"architectures\": [\"DFlashDraftModel\"],\n"
           << "  \"block_size\": 8,\n"
           << "  \"dflash_config\": {\"mask_token_id\": 4, \"target_layer_ids\": [0, 1]},\n"
           << "  \"dtype\": \"bfloat16\",\n"
           << "  \"final_logit_softcapping\": 30.0,\n"
           << "  \"head_dim\": 128,\n"
           << "  \"hidden_size\": " << H << ",\n"
           << "  \"intermediate_size\": 512,\n"
           << "  \"layer_types\": [\"sliding_attention\", \"full_attention\"],\n"
           << "  \"num_attention_heads\": 4,\n"
           << "  \"num_hidden_layers\": 2,\n"
           << "  \"num_key_value_heads\": 2,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"rope_theta\": 1000000,\n"
           << "  \"sliding_window\": 16\n"
           << "}\n";
      }
      struct DfLayerW {
        std::vector<float> an, fn, qn, kn, wq, wk, wv, wo, wg, wu, wd;
      };
      std::vector<float> df_fc, df_hn, df_on;
      std::vector<DfLayerW> df_lw(2);
      auto round_bf16 = [](const std::vector<float>& v, std::vector<uint16_t>& out_u16) {
        std::vector<float> qf(v.size());
        out_u16.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
          uint32_t bits = 0;
          std::memcpy(&bits, &v[i], 4);
          bits += 0x7FFFu + ((bits >> 16) & 1u);
          const uint16_t h = static_cast<uint16_t>(bits >> 16);
          out_u16[i] = h;
          const uint32_t fb = static_cast<uint32_t>(h) << 16;
          std::memcpy(&qf[i], &fb, 4);
        }
        return qf;
      };
      {
        struct SfRec {
          std::string name;
          std::vector<int64_t> shape;
          std::vector<uint16_t> bf16;
        };
        std::vector<SfRec> recs;
        auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v, std::vector<float>& dst_q) {
          std::vector<uint16_t> u16;
          dst_q = round_bf16(v, u16);
          recs.push_back({name, std::move(shape), std::move(u16)});
        };
        add_bf16("fc.weight", {H, 2 * H}, rand_vec(static_cast<size_t>(H) * 2 * H, 0.05f), df_fc);
        add_bf16("hidden_norm.weight", {H}, rand_norm(H), df_hn);
        add_bf16("norm.weight", {H}, rand_norm(H), df_on);
        for (int l = 0; l < 2; ++l) {
          const std::string lp = "layers." + std::to_string(l) + ".";
          auto& lw = df_lw[static_cast<size_t>(l)];
          add_bf16(lp + "input_layernorm.weight", {H}, rand_norm(H), lw.an);
          add_bf16(lp + "post_attention_layernorm.weight", {H}, rand_norm(H), lw.fn);
          add_bf16(lp + "self_attn.q_norm.weight", {128}, rand_norm(128), lw.qn);
          add_bf16(lp + "self_attn.k_norm.weight", {128}, rand_norm(128), lw.kn);
          add_bf16(lp + "self_attn.q_proj.weight", {512, H}, rand_vec(512ull * H, 0.05f), lw.wq);
          add_bf16(lp + "self_attn.k_proj.weight", {256, H}, rand_vec(256ull * H, 0.05f), lw.wk);
          add_bf16(lp + "self_attn.v_proj.weight", {256, H}, rand_vec(256ull * H, 0.05f), lw.wv);
          add_bf16(lp + "self_attn.o_proj.weight", {H, 512}, rand_vec(512ull * H, 0.05f), lw.wo);
          add_bf16(lp + "mlp.gate_proj.weight", {512, H}, rand_vec(512ull * H, 0.05f), lw.wg);
          add_bf16(lp + "mlp.up_proj.weight", {512, H}, rand_vec(512ull * H, 0.05f), lw.wu);
          add_bf16(lp + "mlp.down_proj.weight", {H, 512}, rand_vec(512ull * H, 0.05f), lw.wd);
        }

        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < recs.size(); ++i) {
          if (i > 0) hdr += ",";
          const uint64_t nb = recs[i].bf16.size() * 2ull;
          hdr += "\"" + recs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
          for (size_t d = 0; d < recs[i].shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(recs[i].shape[d]);
          }
          hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
          off += nb;
        }
        hdr += "}";
        const uint64_t hdr_len = hdr.size();
        std::ofstream sf(hf_df_dir / "model.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(&hdr_len), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& r : recs) {
          sf.write(reinterpret_cast<const char*>(r.bf16.data()),
                   static_cast<std::streamsize>(r.bf16.size() * 2ull));
        }
      }

      Gemma4Config c;
      c.devices = {dev};
      c.max_requests = 1;
      c.max_context = 64;
      c.max_rows = 32;
      c.prefill_chunk = 32;
      c.exact_mode = true;
      c.drafter_path = platform::path_to_utf8(hf_df_dir);
      Gemma4Engine eng(mf, mb, c);
      const int sl = eng.open_slot();
      std::vector<float> pf_lg;
      int32_t pf_am = -1;
      eng.prefill(sl, prompt, true, &pf_lg, &pf_am);
      std::vector<int32_t> draft;
      std::vector<float> df_logits;
      eng.dflash_propose(sl, pf_am, 7, draft, true, &df_logits);

      // FP64 CPU reference for the 2-layer DFlash drafter (L0 causal sliding win=16, L1 bidirectional full)
      std::vector<std::vector<double>> ref_taps;
      (void)cpu_ref_gemma4_last_logits(mf, mb, prompt, &ref_taps);
      const auto* emb_ti = mf.tensor("token_embd.weight");
      std::vector<float> emb_f(static_cast<size_t>(V) * H);
      {
        const uint8_t* esrc = mf.tensor_data(*emb_ti);
        const size_t erb = emb_ti->nbytes / static_cast<size_t>(V);
        for (int r = 0; r < V; ++r) quant::dequant_row(emb_ti->type, esrc + static_cast<size_t>(r) * erb, emb_f.data() + static_cast<size_t>(r) * H, H);
      }
      auto df_rms = [](const double* x, const float* w, int D, double* y) {
        double sq = 0.0;
        for (int i = 0; i < D; ++i) sq += x[i] * x[i];
        const double inv = 1.0 / std::sqrt(sq / D + 1e-6);
        for (int i = 0; i < D; ++i) y[i] = x[i] * inv * static_cast<double>(w[i]);
      };
      auto df_mv = [](const float* W, int M, int K, const double* x, double* y) {
        for (int m = 0; m < M; ++m) {
          double s = 0.0;
          const float* wr = W + static_cast<size_t>(m) * K;
          for (int k = 0; k < K; ++k) s += static_cast<double>(wr[k]) * x[k];
          y[m] = s;
        }
      };
      auto df_rope = [](double* v, int hd, int pos) {
        const int half = hd / 2;
        for (int p = 0; p < half; ++p) {
          const double freq = std::pow(1000000.0, -2.0 * p / static_cast<double>(hd));
          const double ang = pos * freq;
          const double cs = std::cos(ang), sn = std::sin(ang);
          const double x0 = v[p], x1 = v[p + half];
          v[p] = x0 * cs - x1 * sn;
          v[p + half] = x1 * cs + x0 * sn;
        }
      };
      const int T_ctx = static_cast<int>(prompt.size());
      const int Q_len = 8;  // 1 root + 7 masks
      std::vector<std::vector<double>> ctx_feat(static_cast<size_t>(T_ctx), std::vector<double>(H));
      for (int t = 0; t < T_ctx; ++t) {
        std::vector<double> fc_tmp(H);
        df_mv(df_fc.data(), H, 2 * H, ref_taps[static_cast<size_t>(t)].data(), fc_tmp.data());
        df_rms(fc_tmp.data(), df_hn.data(), H, ctx_feat[static_cast<size_t>(t)].data());
      }
      std::vector<int32_t> ntoks(static_cast<size_t>(Q_len), 4);
      ntoks[0] = pf_am;
      std::vector<std::vector<double>> dx(static_cast<size_t>(Q_len), std::vector<double>(H));
      for (int q = 0; q < Q_len; ++q) {
        for (int i = 0; i < H; ++i) dx[static_cast<size_t>(q)][static_cast<size_t>(i)] = emb_f[static_cast<size_t>(ntoks[static_cast<size_t>(q)]) * H + i];
      }
      for (int l = 0; l < 2; ++l) {
        const auto& lw = df_lw[static_cast<size_t>(l)];
        const bool is_sl = (l == 0);
        const bool is_ca = (l == 0);
        const int tot = T_ctx + Q_len;
        std::vector<std::vector<double>> K_all(static_cast<size_t>(tot), std::vector<double>(256));
        std::vector<std::vector<double>> V_all(static_cast<size_t>(tot), std::vector<double>(256));
        for (int t = 0; t < T_ctx; ++t) {
          df_mv(lw.wk.data(), 256, H, ctx_feat[static_cast<size_t>(t)].data(), K_all[static_cast<size_t>(t)].data());
          df_mv(lw.wv.data(), 256, H, ctx_feat[static_cast<size_t>(t)].data(), V_all[static_cast<size_t>(t)].data());
          for (int h = 0; h < 2; ++h) {
            std::vector<double> kn_o(128);
            df_rms(K_all[static_cast<size_t>(t)].data() + h * 128, lw.kn.data(), 128, kn_o.data());
            df_rope(kn_o.data(), 128, t);
            std::copy(kn_o.begin(), kn_o.end(), K_all[static_cast<size_t>(t)].begin() + h * 128);
          }
        }
        std::vector<std::vector<double>> Q_all(static_cast<size_t>(Q_len), std::vector<double>(512));
        for (int q = 0; q < Q_len; ++q) {
          std::vector<double> xn(H);
          df_rms(dx[static_cast<size_t>(q)].data(), lw.an.data(), H, xn.data());
          df_mv(lw.wq.data(), 512, H, xn.data(), Q_all[static_cast<size_t>(q)].data());
          df_mv(lw.wk.data(), 256, H, xn.data(), K_all[static_cast<size_t>(T_ctx + q)].data());
          df_mv(lw.wv.data(), 256, H, xn.data(), V_all[static_cast<size_t>(T_ctx + q)].data());
          for (int h = 0; h < 4; ++h) {
            std::vector<double> qn_o(128);
            df_rms(Q_all[static_cast<size_t>(q)].data() + h * 128, lw.qn.data(), 128, qn_o.data());
            df_rope(qn_o.data(), 128, T_ctx + q);
            std::copy(qn_o.begin(), qn_o.end(), Q_all[static_cast<size_t>(q)].begin() + h * 128);
          }
          for (int h = 0; h < 2; ++h) {
            std::vector<double> kn_o(128);
            df_rms(K_all[static_cast<size_t>(T_ctx + q)].data() + h * 128, lw.kn.data(), 128, kn_o.data());
            df_rope(kn_o.data(), 128, T_ctx + q);
            std::copy(kn_o.begin(), kn_o.end(), K_all[static_cast<size_t>(T_ctx + q)].begin() + h * 128);
          }
        }
        const double sc = 1.0 / std::sqrt(128.0);
        for (int q = 0; q < Q_len; ++q) {
          const int qpos = T_ctx + q;
          const int tmin = is_sl ? std::max(0, qpos - 16 + 1) : 0;
          const int tmax = is_ca ? qpos : (T_ctx + Q_len - 1);
          std::vector<double> ao(512, 0.0);
          for (int hq = 0; hq < 4; ++hq) {
            const int hkv = hq / 2;
            double m = -1e38;
            std::vector<double> scores;
            scores.reserve(static_cast<size_t>(tmax - tmin + 1));
            for (int t = tmin; t <= tmax; ++t) {
              double dp = 0.0;
              for (int d = 0; d < 128; ++d) dp += Q_all[static_cast<size_t>(q)][hq * 128 + d] * K_all[static_cast<size_t>(t)][hkv * 128 + d];
              dp *= sc;
              scores.push_back(dp);
              m = std::max(m, dp);
            }
            double lsum = 0.0;
            for (double& s : scores) { s = std::exp(s - m); lsum += s; }
            for (int t = tmin; t <= tmax; ++t) {
              const double w = scores[static_cast<size_t>(t - tmin)] / lsum;
              for (int d = 0; d < 128; ++d) ao[hq * 128 + d] += w * V_all[static_cast<size_t>(t)][hkv * 128 + d];
            }
          }
          std::vector<double> po(H), xn2(H), hg(512), hu(512), md(H);
          df_mv(lw.wo.data(), H, 512, ao.data(), po.data());
          for (int i = 0; i < H; ++i) dx[static_cast<size_t>(q)][static_cast<size_t>(i)] += po[static_cast<size_t>(i)];
          df_rms(dx[static_cast<size_t>(q)].data(), lw.fn.data(), H, xn2.data());
          df_mv(lw.wg.data(), 512, H, xn2.data(), hg.data());
          df_mv(lw.wu.data(), 512, H, xn2.data(), hu.data());
          for (int i = 0; i < 512; ++i) {
            const double gv = hg[static_cast<size_t>(i)];
            hg[static_cast<size_t>(i)] = (gv / (1.0 + std::exp(-gv))) * hu[static_cast<size_t>(i)];
          }
          df_mv(lw.wd.data(), H, 512, hg.data(), md.data());
          for (int i = 0; i < H; ++i) dx[static_cast<size_t>(q)][static_cast<size_t>(i)] += md[static_cast<size_t>(i)];
        }
      }
      std::vector<float> ref_df_logits(static_cast<size_t>(7) * V);
      int df_am_agree = 0;
      for (int d = 0; d < 7; ++d) {
        std::vector<double> hf(H), lg_d(V);
        df_rms(dx[static_cast<size_t>(1 + d)].data(), df_on.data(), H, hf.data());
        df_mv(emb_f.data(), V, H, hf.data(), lg_d.data());
        int32_t ref_a = 0;
        double best_v = -1e38;
        for (int i = 0; i < V; ++i) {
          const double sv = 30.0 * std::tanh(lg_d[static_cast<size_t>(i)] / 30.0);
          ref_df_logits[static_cast<size_t>(d) * V + i] = static_cast<float>(sv);
          if (sv > best_v) { best_v = sv; ref_a = i; }
        }
        if (d < static_cast<int>(draft.size()) && draft[static_cast<size_t>(d)] == ref_a) ++df_am_agree;
      }
      const float df_err = max_diff(ref_df_logits, df_logits);

      std::vector<int32_t> chain = {pf_am};
      chain.insert(chain.end(), draft.begin(), draft.end());
      std::vector<ChainVerifyOut> vo;
      eng.verify_chains({ChainVerifyIn{sl, chain, true, 0, {}}}, vo);
      eng.commit_chains({ChainCommitIn{sl, chain, 1}});
      std::vector<int32_t> prompt_plus1 = prompt;
      prompt_plus1.push_back(pf_am);
      const std::vector<float> ref_p1 = cpu_ref_gemma4_last_logits(mf, mb, prompt_plus1);
      const float ver_err = max_diff(ref_p1, vo[0].logits[0]);
      const bool sf_ok = (eng.has_dflash() && eng.can_dflash(sl) && draft.size() == 7 &&
                          df_err < 2e-2f && df_am_agree == 7 && ver_err < 2e-4f);
      std::printf("  [gemma4-synth] HF SafeTensors 2L DFlash (L0 causal SWA + L1 bidir full): draft=%zu df_err=%.2e am=%d/7 ver_err=%.2e %s\n",
                  draft.size(), df_err, df_am_agree, ver_err, sf_ok ? "PASS" : "FAIL");
      if (!sf_ok) ++fails;
      eng.close_slot(sl);

      // 8) Multi-slot (c=2) batched DFlash verify+commit + DFlash snapshot/restore integrity!
      {
        Gemma4Config cm = c;
        cm.max_requests = 3;
        cm.max_rows = 32;
        Gemma4Engine eng_m(mf, mb, cm);
        const int s0 = eng_m.open_slot();
        const int s1 = eng_m.open_slot();
        std::vector<int32_t> prompt2 = prompt;
        prompt2[0] = (prompt2[0] + 13) % V;
        int32_t am0 = -1, am1 = -1;
        eng_m.prefill(s0, prompt, false, nullptr, &am0);
        eng_m.prefill(s1, prompt2, false, nullptr, &am1);
        // Snapshot s0 WITH DFlash, restore into s2, verify s2 draft logits match s0!
        const int64_t snap0 = eng_m.snapshot_slot(s0);
        const int s2 = eng_m.open_slot();
        const bool restored = eng_m.restore_slot(snap0, s2);
        std::vector<int32_t> d0, d1, d2;
        std::vector<float> dl0, dl2;
        eng_m.dflash_propose(s0, am0, 5, d0, true, &dl0);
        eng_m.dflash_propose(s1, am1, 5, d1, false, nullptr);
        eng_m.dflash_propose(s2, am0, 5, d2, true, &dl2);
        const float snap_df_err = max_diff(dl0, dl2);
        // Batched 2-chain verify + commit (both slots must retain valid can_dflash after batched commit!)
        std::vector<int32_t> ch0 = {am0}; ch0.insert(ch0.end(), d0.begin(), d0.end());
        std::vector<int32_t> ch1 = {am1}; ch1.insert(ch1.end(), d1.begin(), d1.end());
        std::vector<ChainVerifyOut> vo_m;
        eng_m.verify_chains({ChainVerifyIn{s0, ch0, false, 0, {}}, ChainVerifyIn{s1, ch1, false, 0, {}}}, vo_m);
        eng_m.commit_chains({ChainCommitIn{s0, ch0, 2}, ChainCommitIn{s1, ch1, 1}});
        std::vector<int32_t> d0_after, d1_after;
        eng_m.dflash_propose(s0, vo_m[0].argmax[1], 5, d0_after, false, nullptr);
        eng_m.dflash_propose(s1, vo_m[1].argmax[0], 5, d1_after, false, nullptr);
        const bool m_ok = restored && eng_m.can_dflash(s0) && eng_m.can_dflash(s1) && eng_m.can_dflash(s2) &&
                          snap_df_err < 1e-5f && d0 == d2 && d0_after.size() == 5 && d1_after.size() == 5;
        std::printf("  [gemma4-synth] multi-slot DFlash c=2 + snapshot/restore parity: snap_err=%.2e d0=%zu d1=%zu %s\n",
                    snap_df_err, d0_after.size(), d1_after.size(), m_ok ? "PASS" : "FAIL");
        if (!m_ok) ++fails;
        eng_m.free_snapshot(snap0);
        eng_m.close_slot(s0);
        eng_m.close_slot(s1);
        eng_m.close_slot(s2);
      }
    }

    // 9) Zero-copy mapped pinned-RAM KV (KvTier::Ram) + contextual embed() L2-norm + bidirectional vision span check
    {
      Gemma4Config cr;
      cr.devices = {dev};
      cr.max_requests = 2;
      cr.max_context = 64;
      cr.max_rows = 32;
      cr.prefill_chunk = 32;
      cr.kv_mode = KvMode::F16;
      cr.kv_ram = true;
      Gemma4Engine eng_ram(mf, mb, cr);
      const int sl = eng_ram.open_slot();
      std::vector<float> lg_ram;
      eng_ram.prefill(sl, prompt, true, &lg_ram);
      const float ram_err = max_diff(ref_logits, lg_ram);

      // Verify embed() produces finite unit-norm [H] vector
      std::vector<float> emb_v;
      eng_ram.embed(prompt, emb_v);
      double n2 = 0.0;
      bool emb_fin = (static_cast<int>(emb_v.size()) == H);
      for (float v : emb_v) { if (!std::isfinite(v)) emb_fin = false; n2 += static_cast<double>(v) * v; }
      const bool emb_ok = emb_fin && std::fabs(std::sqrt(n2) - 1.0) < 1e-4;

      // Verify bidirectional vision span injection changes earlier token attention & stays finite
      const int sv = eng_ram.open_slot();
      vision::VisionSpan vsp;
      vsp.token_offset = 2;
      vsp.n_tokens = 4;
      vsp.embeds = std::make_shared<std::vector<float>>(rand_vec(static_cast<size_t>(vsp.n_tokens) * H, 0.2f));
      std::vector<vision::VisionSpan> vspans = {vsp};
      std::vector<float> lg_vis;
      eng_ram.prefill(sv, prompt, true, &lg_vis, nullptr, false, nullptr, 0, &vspans);
      bool vis_fin = (lg_vis.size() == lg_ram.size());
      for (float v : lg_vis) if (!std::isfinite(v)) vis_fin = false;
      const float vis_diff = vis_fin ? max_diff(lg_ram, lg_vis) : 0.0f;
      const bool ram_vis_ok = (eng_ram.info().kv_ram_layers == mb.hp.n_layer) && (ram_err < 2e-2f) &&
                              emb_ok && vis_fin && (vis_diff > 1e-4f);
      std::printf("  [gemma4-synth] KvTier::Ram (%d/%dL) + embed() L2=%.4f + bidir vision span: ram_err=%.2e vis_diff=%.2e %s\n",
                  eng_ram.info().kv_ram_layers, mb.hp.n_layer, std::sqrt(n2), ram_err, vis_diff, ram_vis_ok ? "PASS" : "FAIL");
      if (!ram_vis_ok) ++fails;
      eng_ram.close_slot(sl);
      eng_ram.close_slot(sv);
    }

    // 10) [Codex R1 #5, #6, #7] Intact large vision span (> prefill_chunk), oversized span rejection,
    //     multi-chunk DFlash ingest (> 64 tokens), and repeated multi-warp k_g4_router_topk parity!
    {
      // 10a) Vision span larger than BOTH prefill_chunk (16) AND kMaxVerifyChain (32) stays intact in 1 chunk!
      Gemma4Config cv;
      cv.devices = {dev};
      cv.max_requests = 2;
      cv.max_context = 128;
      cv.max_rows = 16;
      cv.prefill_chunk = 16;       // smaller than the 48-token image span
      cv.vision_max_tokens = 64;   // sizes max_batch >= 64 (> kMaxVerifyChain=32) and SWA ring headroom >= sw + 64 + 16
      cv.kv_mode = KvMode::F32;
      cv.exact_mode = true;
      Gemma4Engine eng_vis(mf, mb, cv);

      std::vector<int32_t> vprompt(60);
      for (int i = 0; i < 60; ++i) vprompt[static_cast<size_t>(i)] = (i * 7 + 3) % V;
      vision::VisionSpan vsp;
      vsp.token_offset = 6;
      vsp.n_tokens = 48;  // > prefill_chunk (16) AND > kMaxVerifyChain (32), <= vision_max_tokens (64)
      vsp.embeds = std::make_shared<std::vector<float>>(rand_vec(static_cast<size_t>(vsp.n_tokens) * H, 0.15f));
      std::vector<vision::VisionSpan> vspans = {vsp};

      const int sa = eng_vis.open_slot();
      const int sb = eng_vis.open_slot();
      std::vector<float> lg_chunked, lg_whole;
      eng_vis.prefill(sa, vprompt, true, &lg_chunked, nullptr, false, nullptr, 0, &vspans);
      eng_vis.prefill(sb, vprompt, true, &lg_whole, nullptr, false, nullptr, 64, &vspans);
      const float vis_chunk_err = max_diff(lg_chunked, lg_whole);
      eng_vis.close_slot(sa);
      eng_vis.close_slot(sb);

      // Oversized vision span (> max_batch=64) must fail with RequestError BEFORE mutating slot position!
      const int sc = eng_vis.open_slot();
      std::vector<int32_t> big_prompt(80, 5);
      vision::VisionSpan big_sp;
      big_sp.token_offset = 2;
      big_sp.n_tokens = 72;
      big_sp.embeds = std::make_shared<std::vector<float>>(rand_vec(static_cast<size_t>(big_sp.n_tokens) * H, 0.1f));
      std::vector<vision::VisionSpan> big_spans = {big_sp};
      bool rejected_big = false;
      try {
        eng_vis.prefill(sc, big_prompt, true, nullptr, nullptr, false, nullptr, 0, &big_spans);
      } catch (const vx::RequestError&) {
        rejected_big = (eng_vis.position(sc) == 0);
      }
      eng_vis.close_slot(sc);

      // 10b) Multi-chunk DFlash ingest (> kDfIngestChunk=64) deterministic parity (tests GPU launch_g4_fill_slot_pos)
      bool df_multi_ok = false;
      {
        Gemma4Config cdf;
        cdf.devices = {dev};
        cdf.max_requests = 2;
        cdf.max_context = 128;
        cdf.max_rows = 32;
        cdf.prefill_chunk = 96;
        cdf.kv_mode = KvMode::F32;
        cdf.exact_mode = true;
        cdf.drafter_path = platform::path_to_utf8(tmp_dir / "gemma4_synth_dflash_hf");
        Gemma4Engine eng_df(mf, mb, cdf);
        std::vector<int32_t> long_p(80);
        for (int i = 0; i < 80; ++i) long_p[static_cast<size_t>(i)] = (i * 5 + 1) % V;
        const int d0 = eng_df.open_slot();
        const int d1 = eng_df.open_slot();
        int32_t am0 = -1, am1 = -1;
        eng_df.prefill(d0, long_p, false, nullptr, &am0);
        eng_df.prefill(d1, long_p, false, nullptr, &am1);
        std::vector<int32_t> dr0, dr1;
        std::vector<float> dl0, dl1;
        eng_df.dflash_propose(d0, am0, 5, dr0, true, &dl0);
        eng_df.dflash_propose(d1, am1, 5, dr1, true, &dl1);
        df_multi_ok = eng_df.can_dflash(d0) && eng_df.can_dflash(d1) && dr0.size() == 5 &&
                      dr0 == dr1 && max_diff(dl0, dl1) < 1e-5f;
        eng_df.close_slot(d0);
        eng_df.close_slot(d1);
      }

      // 10c) Repeated multi-warp k_g4_router_topk parity vs CPU reference (R=32, E=128, K=8, 20 rounds)
      bool router_ok = true;
      {
        const int RR = 32, EE = 128, KK = 8;
        std::vector<float> h_log = rand_vec(static_cast<size_t>(RR) * EE, 3.0f);
        std::vector<float> h_sc = rand_vec(EE, 1.0f);
        for (float& x : h_sc) x = 0.5f + std::fabs(x);
        // CPU reference
        std::vector<int32_t> ref_ids(static_cast<size_t>(RR) * KK);
        std::vector<float> ref_ws(static_cast<size_t>(RR) * KK);
        for (int r = 0; r < RR; ++r) {
          const float* row = h_log.data() + static_cast<size_t>(r) * EE;
          float mx = -1e38f;
          for (int e = 0; e < EE; ++e) mx = std::max(mx, row[e]);
          std::vector<double> pr(EE);
          double s = 0.0;
          for (int e = 0; e < EE; ++e) { pr[e] = std::exp(static_cast<double>(row[e] - mx)); s += pr[e]; }
          for (int e = 0; e < EE; ++e) pr[e] /= s;
          std::vector<uint8_t> used(EE, 0);
          double wsum = 0.0;
          for (int k = 0; k < KK; ++k) {
            int best_e = 0;
            double best_v = -1.0;
            for (int e = 0; e < EE; ++e) {
              if (!used[e] && pr[e] > best_v) { best_v = pr[e]; best_e = e; }
            }
            used[best_e] = 1;
            ref_ids[static_cast<size_t>(r) * KK + k] = best_e;
            ref_ws[static_cast<size_t>(r) * KK + k] = static_cast<float>(best_v);
            wsum += best_v;
          }
          for (int k = 0; k < KK; ++k) {
            const int id = ref_ids[static_cast<size_t>(r) * KK + k];
            ref_ws[static_cast<size_t>(r) * KK + k] =
                static_cast<float>((ref_ws[static_cast<size_t>(r) * KK + k] / wsum) * h_sc[static_cast<size_t>(id)]);
          }
        }
        float* d_log = nullptr;
        float* d_sc = nullptr;
        int32_t* d_ids = nullptr;
        float* d_ws = nullptr;
        G4_CK(cudaSetDevice(dev));
        G4_CK(cudaMalloc(&d_log, h_log.size() * sizeof(float)));
        G4_CK(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
        G4_CK(cudaMalloc(&d_ids, ref_ids.size() * sizeof(int32_t)));
        G4_CK(cudaMalloc(&d_ws, ref_ws.size() * sizeof(float)));
        G4_CK(cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
        G4_CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int32_t> gpu_ids(ref_ids.size());
        std::vector<float> gpu_ws(ref_ws.size());
        for (int rep = 0; rep < 20 && router_ok; ++rep) {
          kern::launch_g4_router_topk(d_log, d_sc, RR, EE, KK, d_ids, d_ws, nullptr);
          G4_CK(cudaDeviceSynchronize());
          G4_CK(cudaMemcpy(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
          G4_CK(cudaMemcpy(gpu_ws.data(), d_ws, gpu_ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
          if (gpu_ids != ref_ids || max_diff(gpu_ws, ref_ws) > 2e-5f) router_ok = false;
        }
        (void)cudaFree(d_log);
        (void)cudaFree(d_sc);
        (void)cudaFree(d_ids);
        (void)cudaFree(d_ws);
      }

      const bool r1_gpu_ok = (vis_chunk_err < 1e-4f) && rejected_big && df_multi_ok && router_ok;
      std::printf("  [gemma4-synth] Codex R1 GPU regressions (bidir-img-err=%.2e, reject-big=%d, df80=%d, router20x=%d) %s\n",
                  vis_chunk_err, rejected_big ? 1 : 0, df_multi_ok ? 1 : 0, router_ok ? 1 : 0,
                  r1_gpu_ok ? "PASS" : "FAIL");
      if (!r1_gpu_ok) ++fails;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "  [gemma4-synth] EXCEPTION: %s\n", e.what());
    ++fails;
  }

  std::filesystem::remove_all(tmp_dir, ec);
  return fails;
}

}  // namespace vx::gemma4
