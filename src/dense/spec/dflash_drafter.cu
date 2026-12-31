#include "spec/dflash_drafter.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "engine/tp2_executor.h"
#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "fitq/fitq_dense_model.h"
#include "platform/platform.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq2.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#include "spec/dflash_act_state.h"
#include "spec/dflash_policy.h"

namespace axd::spec {

namespace {

__host__ __device__ static __forceinline__ int df_ring_wrap(int pos, int ring) {
  return ((ring & (ring - 1)) == 0) ? (pos & (ring - 1)) : (pos % ring);
}

#define AXD_DF_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                        \
               cudaGetErrorString(err__), static_cast<int>(err__));                              \
    }                                                                                            \
  } while (0)

constexpr int kIngestChunk = 64;
constexpr int kTopKChunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in <= 16 reg/thread!
constexpr int kMaxSelTopK = 32;

void* df_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_DF_CK(cudaMalloc(&p, nbytes + 64));
  AXD_DF_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* df_upload_f32_tensor(const vx::gguf::ModelFiles& mf, std::string_view name, int expected_len) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required float tensor '{}'", name);
  if (static_cast<int>(ti->n_elems) != expected_len) {
    vx::fail("DFlash tensor '{}' elems {} != expected {}", name, ti->n_elems, expected_len);
  }
  std::vector<float> host(static_cast<size_t>(expected_len));
  const int ncols = static_cast<int>(ti->shape[0]);
  const int nrows = static_cast<int>(expected_len / std::max(1, ncols));
  const size_t rb = vx::quant::row_bytes(ti->type, ncols);
  const uint8_t* src = mf.tensor_data(*ti);
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row(ti->type, src + static_cast<size_t>(r) * rb, ncols,
                           host.data() + static_cast<size_t>(r) * ncols);
  }
  float* d = nullptr;
  AXD_DF_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  AXD_DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

struct DeviceWeight2D {
  uint8_t* d_ptr = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
  bool fitq_sp = false;
  bool split_q8_256 = false;
  float scale2 = 1.0f;
  float scale2_seg1 = 1.0f;

  // Native FITQ 2.0 weight descriptors (`d_ptr` holds `streams` or `u8` when `is_fitq2 == true`).
  bool is_fitq2 = false;
  bool fitq2_is_plain8 = false;
  uint8_t fitq2_code = 0;
  int fitq2_rot_in = 1;
  int fitq2_rot_out = 1;
  int fitq2_a8_block_size = 128;
  float fitq2_unit = 0.0f;
  float* d_fitq2_s_row = nullptr;         // [nrows] FP32 (owned)
  uint32_t* d_fitq2_sign_in = nullptr;    // non-owning pointer into Impl::fitq2_sign_cache
  uint32_t* d_fitq2_out_signs = nullptr;  // optional bit-packed output signs (owned)
};

static uint16_t df_f32_to_f16_bits(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  v = std::clamp(v, -65504.0f, 65504.0f);
  const __half h = __float2half_rn(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float df_load_scale2(const vx::gguf::ModelFiles& mf, std::string_view name) {
  const std::string key = std::string(name) + ".scale2";
  const auto* ti = mf.tensor(key);
  if (!ti || ti->n_elems == 0) return 1.0f;
  float val = 1.0f;
  vx::quant::dequant_row(ti->type, mf.tensor_data(*ti), 1, &val);
  return val;
}

inline constexpr bool df_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool df_is_trellis128(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) ||
         vx::quant::vtq::is_vtq(static_cast<int>(t)) ||
         vx::ggml_is_xq_v22(t);
}

DeviceWeight2D df_upload_2d_tensor(const vx::gguf::ModelFiles& mf,
                                   std::string_view name,
                                   int expected_rows,
                                   int expected_cols,
                                   bool allow_fitq_sp = true,
                                   bool allow_split_q8_256 = false) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required weight tensor '{}'", name);
  if (ti->shape.size() != 2 ||
      static_cast<int>(ti->shape[0]) != expected_cols ||
      static_cast<int>(ti->shape[1]) != expected_rows) {
    vx::fail("DFlash tensor '{}' shape mismatch (expected [{}, {}])", name, expected_cols, expected_rows);
  }
  DeviceWeight2D w;
  w.type = ti->type;
  w.nrows = expected_rows;
  w.ncols = expected_cols;
  w.row_bytes = vx::quant::row_bytes(w.type, w.ncols);
  w.scale2 = df_load_scale2(mf, name);
  const size_t total_b = static_cast<size_t>(w.nrows) * w.row_bytes;
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  const uint8_t* src = mf.tensor_data(*ti);

  if (allow_fitq_sp && vx::quant::fitq::is_fitq(static_cast<int>(w.type)) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::fitq_sp::pack_fitq_matrix_sp(w.type, src, w.row_bytes, sp_buf.data(), w.nrows, w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && df_is_vtq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    if (vx::arch::ada::device_uses_adapair_s8()) {
      const std::pair<const uint8_t*, int> one{src, w.nrows};
      vx::arch::ada::pack_vtq_concat_adapair(
          w.type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), w.row_bytes, qp_buf.data(), w.ncols / 128);
    } else {
      kern::vtq_gpu::pack_vtq_qp(w.type, src, w.nrows, w.row_bytes, qp_buf.data(), w.ncols / 128);
    }
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && vx::ggml_is_vxq2(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    const std::pair<const uint8_t*, int> one{src, w.nrows};
    kern::xq_gpu::pack_vxq2_concat_qp(
        w.type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), w.row_bytes, qp_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && vx::ggml_is_atxq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> al_buf(total_b);
    const std::pair<const uint8_t*, int> one{src, w.nrows};
    kern::xq_gpu::pack_atxq_concat_aligned(
        w.type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), w.row_bytes, al_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, al_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && vx::quant::nvfp4::is_nvfp4(static_cast<int>(w.type)) && (w.ncols % 64 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::nvfp4_gpu::pack_nvfp4_sp(src, w.nrows, w.row_bytes, sp_buf.data(), w.ncols / 64);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_split_q8_256 &&
             w.type == static_cast<uint32_t>(vx::GgmlType::Q8_0) &&
             w.ncols == 256 &&
             w.row_bytes == 272) {
    // Repack each 272-byte Q8_0 row (8 x [2B fp16 scale + 32B int8]) in-place into 16B-aligned
    // [256B int8 qs][16B 8x fp16 scales] (`0` extra VRAM, 64-bit coalesced warp reads in CandidateSelector!).
    std::vector<uint8_t> q8_buf(total_b);
    for (int r = 0; r < w.nrows; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * 272;
      uint8_t* drow = q8_buf.data() + static_cast<size_t>(r) * 272;
      uint8_t* dst_qs = drow;
      uint8_t* dst_d = drow + 256;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * 34;
        std::memcpy(dst_d + static_cast<size_t>(b) * 2, sb, 2);
        std::memcpy(dst_qs + static_cast<size_t>(b) * 32, sb + 2, 32);
      }
    }
    AXD_DF_CK(cudaMemcpy(w.d_ptr, q8_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.split_q8_256 = true;
  } else {
    AXD_DF_CK(cudaMemcpy(w.d_ptr, src, total_b, cudaMemcpyHostToDevice));
  }
  return w;
}

// Tiny FP32<->FP16 P2P partial-sum helpers for TP=2 DFlash-2 FFN (saves 50% PCIe traffic per layer).
static __global__ void k_df_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

static __global__ void k_df_add_f16_to_f32(float* __restrict__ dst, const __half* __restrict__ src, int n) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) dst[i] += __half2float(src[i]);
}

static __global__ void k_df_add_f32_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) dst[i] += src[i];
}

bool df_try_upload_concat2_fitq_sp(const vx::gguf::ModelFiles& mf,
                                   std::string_view name0, int rows0,
                                   std::string_view name1, int rows1,
                                   int ncols,
                                   DeviceWeight2D& out_w) {
  const auto* t0 = mf.tensor(name0);
  const auto* t1 = mf.tensor(name1);
  if (!t0 || !t1) return false;
  const bool is_nvfp4 = vx::quant::nvfp4::is_nvfp4(static_cast<int>(t0->type));
  if (t0->type != t1->type ||
      (!df_is_trellis128(t0->type) && !is_nvfp4) ||
      (is_nvfp4 ? (ncols % 64 != 0) : (ncols % 128 != 0))) {
    return false;
  }
  if (t0->shape.size() != 2 || t1->shape.size() != 2 ||
      static_cast<int>(t0->shape[0]) != ncols || static_cast<int>(t0->shape[1]) != rows0 ||
      static_cast<int>(t1->shape[0]) != ncols || static_cast<int>(t1->shape[1]) != rows1) {
    return false;
  }
  out_w.type = t0->type;
  out_w.nrows = rows0 + rows1;
  out_w.ncols = ncols;
  out_w.row_bytes = vx::quant::row_bytes(out_w.type, ncols);
  out_w.scale2 = df_load_scale2(mf, name0);
  out_w.scale2_seg1 = df_load_scale2(mf, name1);
  out_w.fitq_sp = true;
  const size_t total_b = static_cast<size_t>(out_w.nrows) * out_w.row_bytes;
  std::vector<uint8_t> sp_buf(total_b);
  const std::array<std::pair<const uint8_t*, int>, 2> segs = {{
      {mf.tensor_data(*t0), rows0},
      {mf.tensor_data(*t1), rows1},
  }};
  if (is_nvfp4) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, out_w.row_bytes, sp_buf.data(), ncols / 64);
  } else if (df_is_vtq(out_w.type)) {
    if (vx::arch::ada::device_uses_adapair_s8()) {
      vx::arch::ada::pack_vtq_concat_adapair(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
    } else {
      kern::vtq_gpu::pack_vtq_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
    }
  } else if (vx::ggml_is_vxq2(out_w.type)) {
    kern::xq_gpu::pack_vxq2_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else if (vx::ggml_is_atxq(out_w.type)) {
    kern::xq_gpu::pack_atxq_concat_aligned(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else if (vx::ggml_is_txq(out_w.type)) {
    return false;
  } else {
    kern::fitq_sp::pack_fitq_concat_sp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  }
  out_w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(out_w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
  return true;
}

bool df_can_shard_vtq_ffn_tp2_layer(const vx::gguf::ModelFiles& mf,
                                    const std::string& p, int n_ff, int n_embd) {
  if ((n_ff % 256) != 0 || (n_embd % 128) != 0 || n_ff <= 0 || n_embd <= 0) return false;
  const auto* tg = mf.tensor(p + "ffn_gate.weight");
  const auto* tu = mf.tensor(p + "ffn_up.weight");
  const auto* td = mf.tensor(p + "ffn_down.weight");
  if (!tg || !tu || !td) return false;
  if (tg->type != tu->type || !df_is_vtq(tg->type) || !df_is_vtq(td->type)) return false;
  if (tg->shape.size() != 2 || tu->shape.size() != 2 || td->shape.size() != 2) return false;
  if (static_cast<int>(tg->shape[0]) != n_embd || static_cast<int>(tg->shape[1]) != n_ff ||
      static_cast<int>(tu->shape[0]) != n_embd || static_cast<int>(tu->shape[1]) != n_ff ||
      static_cast<int>(td->shape[0]) != n_ff   || static_cast<int>(td->shape[1]) != n_embd) {
    return false;
  }
  const size_t dn_full_rb = vx::quant::row_bytes(td->type, n_ff);
  const size_t dn_half_rb = vx::quant::row_bytes(td->type, n_ff / 2);
  return dn_half_rb * 2 == dn_full_rb;
}

bool df_try_upload_vtq_ffn_tp2_shards(const vx::gguf::ModelFiles& mf,
                                      const std::string& p, int n_ff, int n_embd,
                                      int dev0, int dev1,
                                      DeviceWeight2D& out_gu0, DeviceWeight2D& out_dn0,
                                      DeviceWeight2D& out_gu1, DeviceWeight2D& out_dn1) {
  if (!df_can_shard_vtq_ffn_tp2_layer(mf, p, n_ff, n_embd)) return false;
  const auto* tg = mf.tensor(p + "ffn_gate.weight");
  const auto* tu = mf.tensor(p + "ffn_up.weight");
  const auto* td = mf.tensor(p + "ffn_down.weight");

  const int half_ff = n_ff / 2;
  const size_t gu_rb = vx::quant::row_bytes(tg->type, n_embd);
  const size_t gu_shard_rows = static_cast<size_t>(n_ff);  // half_ff gate + half_ff up
  const size_t gu_shard_b = gu_shard_rows * gu_rb;
  const int gu_nb = n_embd / 128;

  const size_t dn_full_rb = vx::quant::row_bytes(td->type, n_ff);
  const size_t dn_half_rb = vx::quant::row_bytes(td->type, half_ff);
  const int dn_half_nb = half_ff / 128;
  const size_t dn_shard_b = static_cast<size_t>(n_embd) * dn_half_rb;

  std::vector<uint8_t> sp_gu(gu_shard_b);
  std::vector<uint8_t> raw_dn(dn_shard_b);
  std::vector<uint8_t> sp_dn(dn_shard_b);
  const uint8_t* g_src = mf.tensor_data(*tg);
  const uint8_t* u_src = mf.tensor_data(*tu);
  const uint8_t* d_src = mf.tensor_data(*td);

  auto upload_rank = [&](int rank, int dev, DeviceWeight2D& ogu, DeviceWeight2D& odn) {
    const size_t gu_off = static_cast<size_t>(rank) * static_cast<size_t>(half_ff) * gu_rb;
    const std::array<std::pair<const uint8_t*, int>, 2> gu_segs = {{
        {g_src + gu_off, half_ff},
        {u_src + gu_off, half_ff},
    }};
    kern::vtq_gpu::pack_vtq_concat_qp(tg->type, gu_segs, gu_rb, sp_gu.data(), gu_nb);

    const size_t dn_col_off = static_cast<size_t>(rank) * dn_half_rb;
    for (int r = 0; r < n_embd; ++r) {
      std::memcpy(raw_dn.data() + static_cast<size_t>(r) * dn_half_rb,
                  d_src + static_cast<size_t>(r) * dn_full_rb + dn_col_off,
                  dn_half_rb);
    }
    const std::array<std::pair<const uint8_t*, int>, 1> dn_segs = {{
        {raw_dn.data(), n_embd},
    }};
    kern::vtq_gpu::pack_vtq_concat_qp(td->type, dn_segs, dn_half_rb, sp_dn.data(), dn_half_nb);

    AXD_DF_CK(cudaSetDevice(dev));
    ogu.type = tg->type; ogu.nrows = n_ff; ogu.ncols = n_embd; ogu.row_bytes = gu_rb;
    ogu.scale2 = df_load_scale2(mf, p + "ffn_gate.weight");
    ogu.scale2_seg1 = df_load_scale2(mf, p + "ffn_up.weight");
    ogu.fitq_sp = true;
    ogu.d_ptr = static_cast<uint8_t*>(df_alloc_padded(gu_shard_b));
    AXD_DF_CK(cudaMemcpy(ogu.d_ptr, sp_gu.data(), gu_shard_b, cudaMemcpyHostToDevice));

    odn.type = td->type; odn.nrows = n_embd; odn.ncols = half_ff; odn.row_bytes = dn_half_rb;
    odn.scale2 = df_load_scale2(mf, p + "ffn_down.weight");
    odn.fitq_sp = true;
    odn.d_ptr = static_cast<uint8_t*>(df_alloc_padded(dn_shard_b));
    AXD_DF_CK(cudaMemcpy(odn.d_ptr, sp_dn.data(), dn_shard_b, cudaMemcpyHostToDevice));
  };

  upload_rank(0, dev0, out_gu0, out_dn0);
  upload_rank(1, dev1, out_gu1, out_dn1);
  AXD_DF_CK(cudaSetDevice(dev0));
  return true;
}

DFlashSpec parse_dflash_spec(const vx::gguf::ModelFiles& mf) {
  DFlashSpec s;
  auto u32_or = [&](std::string_view k, int def) -> int {
    const auto* v = mf.kv(k);
    return v ? static_cast<int>(v->as_int()) : def;
  };
  auto f32_or = [&](std::string_view k, float def) -> float {
    const auto* v = mf.kv(k);
    return v ? static_cast<float>(v->as_float()) : def;
  };

  if (const auto* nm = mf.kv("general.name")) s.name = nm->s;
  s.n_layer = u32_or("dflash.block_count", 5);
  s.n_embd = u32_or("dflash.embedding_length", 6656);
  s.n_ff = u32_or("dflash.feed_forward_length", 19968);
  s.n_head = u32_or("dflash.attention.head_count", 32);
  s.n_head_kv = u32_or("dflash.attention.head_count_kv", 8);
  s.head_dim = u32_or("dflash.attention.key_length", s.n_embd / std::max(1, s.n_head));
  s.block_size = std::clamp(u32_or("dflash.block_size", 16), 2, engine::kMaxSpecWindow);
  if (const auto* mk = mf.kv("dflash.mask_token_id")) {
    s.mask_token_id = static_cast<int32_t>(mk->as_int());
  } else if (const auto* mk_tok = mf.kv("tokenizer.ggml.mask_token_id")) {
    s.mask_token_id = static_cast<int32_t>(mk_tok->as_int());
  } else {
    s.mask_token_id = -1;
    if (const auto* toks = mf.kv("tokenizer.ggml.tokens"); toks && !toks->strings.empty()) {
      for (size_t idx = 0; idx < toks->strings.size(); ++idx) {
        const auto& tok = toks->strings[idx];
        if (tok == "<mask>" || tok == "<|mask|>" || tok == "[MASK]") {
          s.mask_token_id = static_cast<int32_t>(idx);
          break;
        }
      }
    }
  }
  s.rms_eps = f32_or("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  s.rope_base = f32_or("dflash.rope.freq_base", 1000000.0f);
  s.sliding_window = u32_or("dflash.attention.sliding_window", 2048);
  s.final_logit_softcap = f32_or("dflash.final_logit_softcapping", 0.0f);
  s.input_embedding_scale = f32_or("dflash.input_embedding_scale", 0.0f);
  s.output_multiplier = f32_or("dflash.output_multiplier", 1.0f);

  s.conv_kernel_size = u32_or("dflash.conv_kernel_size", 0);
  s.conv_group_size = u32_or("dflash.conv_group_size", 0);
  s.selector_rank = u32_or("dflash.selector_rank", 0);
  s.selector_top_k = u32_or("dflash.selector_top_k", 0);
  s.is_dflash2 = (s.conv_kernel_size > 0 && s.conv_group_size > 0) ||
                 (s.selector_rank > 0 && s.selector_top_k > 0) ||
                 (mf.tensor("selector_hidden.weight") != nullptr);

  const auto* tids = mf.kv("dflash.target_layer_ids");
  if (!tids || tids->ints.empty()) tids = mf.kv("dflash.target_layers");
  if (!tids || tids->ints.empty()) {
    vx::fail("DFlash GGUF missing 'dflash.target_layer_ids' (or 'dflash.target_layers')");
  }
  for (int64_t id : tids->ints) s.target_layer_ids.push_back(static_cast<int32_t>(id));

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (const auto* lt = mf.kv("dflash.layer_types"); lt && !lt->strings.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt->strings.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (lt->strings[static_cast<size_t>(l)] == "sliding_attention");
    }
  } else if (const auto* swp = mf.kv("dflash.attention.sliding_window_pattern"); swp && !swp->ints.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < swp->ints.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (swp->ints[static_cast<size_t>(l)] != 0);
    }
  }

  const auto* causal_kv = mf.kv("dflash.attention.causal");
  if (!causal_kv) causal_kv = mf.kv("dflash.is_causal");
  s.layer_is_causal.resize(static_cast<size_t>(s.n_layer));
  for (int l = 0; l < s.n_layer; ++l) {
    if (causal_kv) {
      s.layer_is_causal[static_cast<size_t>(l)] = (causal_kv->as_int() != 0);
    } else {
      s.layer_is_causal[static_cast<size_t>(l)] = s.layer_is_sliding[static_cast<size_t>(l)];
    }
  }
  return s;
}

int32_t infer_default_mask_token_id(const model::DenseModelSpec& ts) {
  int32_t id = -1;
  switch (ts.family) {
    case model::Family::Gemma4:
    case model::Family::Gemma3:
    case model::Family::Gemma2:
      id = 4;  // Gemma SentencePiece `<mask>`
      break;
    case model::Family::MuseGlimmer:
      id = 201818;
      break;
    case model::Family::Qwen:
      if (ts.n_vocab >= 248071) id = 248070;
      else if (ts.n_vocab >= 151670) id = 151669;
      else if (ts.n_vocab >= 151644) id = 151643;
      break;
    case model::Family::Llama:
      if (ts.n_vocab >= 128003) id = 128002;
      break;
    default:
      break;
  }
  if (id < 0 || id >= ts.n_vocab) {
    if (!ts.extra_eos_token_ids.empty() && ts.extra_eos_token_ids.front() >= 0 &&
        ts.extra_eos_token_ids.front() < ts.n_vocab) {
      id = ts.extra_eos_token_ids.front();
    } else {
      id = 0;
    }
    std::fprintf(stderr,
                 "[DFLASH] WARNING: mask_token_id omitted in drafter metadata for arch '%s'; "
                 "defaulting to token id %d\n",
                 ts.arch_str.c_str(), id);
  }
  return id;
}

// ---- HuggingFace SafeTensors (`z-lab/*-DFlash`) Directory Loader ----
struct DfSfTensorEntry {
  std::filesystem::path file_path;
  uint32_t ggml_type = 0;  // 0=F32, 1=F16, 30=BF16
  size_t elem_bytes = 2;
  std::vector<int64_t> shape;
  uint64_t abs_begin = 0;
  uint64_t abs_end = 0;
};

struct DfSfArchive {
  std::filesystem::path config_path;
  std::vector<std::filesystem::path> shard_paths;
  std::unordered_map<std::string, DfSfTensorEntry> tensors;
};

bool resolve_df_sf_paths(const std::filesystem::path& p,
                         std::filesystem::path& cfg_out,
                         std::vector<std::filesystem::path>& shards_out) {
  shards_out.clear();
  std::error_code ec;
  std::filesystem::path dir;
  if (std::filesystem::is_directory(p, ec) && !ec) {
    dir = p;
    cfg_out = dir / "config.json";
    if (!std::filesystem::is_regular_file(cfg_out, ec) || ec) return false;
    const auto single = dir / "model.safetensors";
    if (std::filesystem::is_regular_file(single, ec) && !ec) {
      shards_out.push_back(single);
      return true;
    }
    const auto idx_p = dir / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(idx_p, ec) && !ec) {
      try {
        std::ifstream f(idx_p, std::ios::binary);
        if (!f) return false;
        const nlohmann::json j = nlohmann::json::parse(f);
        if (!j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object()) return false;
        std::vector<std::string> seen;
        for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
          if (!it.value().is_string()) continue;
          const std::string rel = it.value().get<std::string>();
          if (std::find(seen.begin(), seen.end(), rel) == seen.end()) {
            const auto sp = dir / vx::platform::utf8_path(rel);
            if (!std::filesystem::is_regular_file(sp, ec) || ec) return false;
            seen.push_back(rel);
            shards_out.push_back(sp);
          }
        }
        return !shards_out.empty();
      } catch (...) {
        return false;
      }
    }
    return false;
  }
  if (std::filesystem::is_regular_file(p, ec) && !ec && p.extension() == ".safetensors") {
    cfg_out = p.parent_path() / "config.json";
    if (!std::filesystem::is_regular_file(cfg_out, ec) || ec) return false;
    shards_out.push_back(p);
    return true;
  }
  return false;
}

DFlashSpec parse_df_spec_json(const nlohmann::json& j, const std::string& default_name) {
  if (!j.is_object()) vx::fail("DFlash config: expected a JSON object");

  const nlohmann::json* df_cfg = (j.contains("dflash_config") && j["dflash_config"].is_object())
                                     ? &j["dflash_config"]
                                     : nullptr;
  auto get_i = [&](const char* k, int def) -> int {
    if (df_cfg && df_cfg->contains(k) && (*df_cfg)[k].is_number_integer()) return (*df_cfg)[k].get<int>();
    if (j.contains(k) && j[k].is_number_integer()) return j[k].get<int>();
    return def;
  };
  auto get_f = [&](const char* k, float def) -> float {
    if (df_cfg && df_cfg->contains(k) && (*df_cfg)[k].is_number()) return (*df_cfg)[k].get<float>();
    if (j.contains(k) && j[k].is_number()) return j[k].get<float>();
    return def;
  };

  DFlashSpec s{};
  s.name = default_name.empty() ? "dflash-safetensors" : default_name;
  s.n_layer = get_i("num_hidden_layers", 5);
  s.n_embd = get_i("hidden_size", 4096);
  s.n_ff = get_i("intermediate_size", s.n_embd * 3);
  s.n_head = get_i("num_attention_heads", 32);
  s.n_head_kv = get_i("num_key_value_heads", s.n_head);
  s.head_dim = get_i("head_dim", s.n_embd / std::max(1, s.n_head));
  s.block_size = std::clamp(get_i("block_size", 16), 2, engine::kMaxSpecWindow);
  if (df_cfg && df_cfg->contains("mask_token_id") && (*df_cfg)["mask_token_id"].is_number_integer()) {
    s.mask_token_id = (*df_cfg)["mask_token_id"].get<int32_t>();
  } else if (j.contains("mask_token_id") && j["mask_token_id"].is_number_integer()) {
    s.mask_token_id = j["mask_token_id"].get<int32_t>();
  } else {
    s.mask_token_id = -1;
  }
  s.rms_eps = get_f("rms_norm_eps", 1e-6f);
  s.rope_base = get_f("rope_theta", 1000000.0f);
  s.sliding_window = get_i("sliding_window", 2048);
  s.final_logit_softcap = get_f("final_logit_softcapping", 0.0f);
  s.input_embedding_scale = get_f("input_embedding_scale", 0.0f);
  s.output_multiplier = get_f("output_multiplier", 1.0f);

  s.conv_kernel_size = get_i("conv_kernel_size", 0);
  s.conv_group_size = get_i("conv_group_size", 0);
  s.selector_rank = get_i("selector_rank", 0);
  s.selector_top_k = get_i("selector_top_k", 0);
  s.is_dflash2 = (s.conv_kernel_size > 0 && s.conv_group_size > 0) ||
                 (s.selector_rank > 0 && s.selector_top_k > 0);

  const nlohmann::json* tids = nullptr;
  if (df_cfg && df_cfg->contains("target_layer_ids") && (*df_cfg)["target_layer_ids"].is_array()) {
    tids = &(*df_cfg)["target_layer_ids"];
  } else if (df_cfg && df_cfg->contains("target_layers") && (*df_cfg)["target_layers"].is_array()) {
    tids = &(*df_cfg)["target_layers"];
  } else if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
    tids = &j["target_layer_ids"];
  } else if (j.contains("target_layers") && j["target_layers"].is_array()) {
    tids = &j["target_layers"];
  }
  if (!tids || tids->empty()) {
    vx::fail("DFlash config missing dflash_config.target_layer_ids (or target_layers)");
  }
  for (const auto& v : *tids) {
    if (!v.is_number_integer()) vx::fail("DFlash config: non-integer target_layer_ids entry");
    s.target_layer_ids.push_back(v.get<int32_t>());
  }

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (j.contains("layer_types") && j["layer_types"].is_array()) {
    const auto& lt = j["layer_types"];
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt.size(); ++l) {
      if (lt[static_cast<size_t>(l)].is_string()) {
        s.layer_is_sliding[static_cast<size_t>(l)] =
            (lt[static_cast<size_t>(l)].get<std::string>() == "sliding_attention");
      }
    }
  }

  s.layer_is_causal.assign(static_cast<size_t>(s.n_layer), false);
  bool has_explicit_causal = false;
  bool explicit_causal = false;
  auto read_bool_opt = [&](const nlohmann::json* obj, const char* key) {
    if (!obj || has_explicit_causal || !obj->contains(key)) return;
    if ((*obj)[key].is_boolean()) {
      has_explicit_causal = true;
      explicit_causal = (*obj)[key].get<bool>();
    } else if ((*obj)[key].is_number_integer()) {
      has_explicit_causal = true;
      explicit_causal = ((*obj)[key].get<int>() != 0);
    }
  };
  read_bool_opt(df_cfg, "is_causal");
  read_bool_opt(df_cfg, "attention_causal");
  read_bool_opt(&j, "is_causal");
  read_bool_opt(&j, "attention_causal");
  for (int l = 0; l < s.n_layer; ++l) {
    s.layer_is_causal[static_cast<size_t>(l)] =
        has_explicit_causal ? explicit_causal : s.layer_is_sliding[static_cast<size_t>(l)];
  }
  return s;
}

DFlashSpec parse_df_sf_spec_file(const std::filesystem::path& cfg_path) {
  std::ifstream f(cfg_path, std::ios::binary);
  if (!f) vx::fail("DFlash SafeTensors: cannot open '{}'", vx::platform::path_to_utf8(cfg_path));
  const nlohmann::json j = nlohmann::json::parse(f);
  return parse_df_spec_json(j, vx::platform::path_to_utf8(cfg_path.parent_path().filename()));
}

DfSfArchive open_df_safetensors(const std::filesystem::path& cfg_path,
                                const std::vector<std::filesystem::path>& shard_paths) {
  DfSfArchive ar{};
  ar.config_path = cfg_path;
  ar.shard_paths = shard_paths;
  for (const auto& st_path : shard_paths) {
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(st_path, ec);
    if (ec || fsz < 16) {
      vx::fail("DFlash SafeTensors: invalid file '{}'", vx::platform::path_to_utf8(st_path));
    }
    std::ifstream f(st_path, std::ios::binary);
    if (!f) vx::fail("DFlash SafeTensors: cannot open '{}'", vx::platform::path_to_utf8(st_path));
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > fsz) {
      vx::fail("DFlash SafeTensors: corrupt header length {} in '{}'", hdr_len, vx::platform::path_to_utf8(st_path));
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) vx::fail("DFlash SafeTensors: truncated header in '{}'", vx::platform::path_to_utf8(st_path));
    const uint64_t data_base = 8ULL + hdr_len;

    const nlohmann::json j = nlohmann::json::parse(hdr_str);
    if (!j.is_object()) vx::fail("DFlash SafeTensors: header is not a JSON object");
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.key() == "__metadata__" || !it.value().is_object()) continue;
      const auto& obj = it.value();
      const std::string dt = obj.value("dtype", std::string());
      DfSfTensorEntry e{};
      e.file_path = st_path;
      if (dt == "BF16") { e.ggml_type = static_cast<uint32_t>(vx::GgmlType::BF16); e.elem_bytes = 2u; }
      else if (dt == "F16") { e.ggml_type = static_cast<uint32_t>(vx::GgmlType::F16); e.elem_bytes = 2u; }
      else if (dt == "F32") { e.ggml_type = static_cast<uint32_t>(vx::GgmlType::F32); e.elem_bytes = 4u; }
      else continue;
      if (!obj.contains("shape") || !obj["shape"].is_array() ||
          !obj.contains("data_offsets") || !obj["data_offsets"].is_array() || obj["data_offsets"].size() != 2) {
        continue;
      }
      for (const auto& d : obj["shape"]) e.shape.push_back(d.get<int64_t>());
      const uint64_t b0 = obj["data_offsets"][0].get<uint64_t>();
      const uint64_t b1 = obj["data_offsets"][1].get<uint64_t>();
      if (b1 < b0 || data_base + b1 > fsz) {
        vx::fail("DFlash SafeTensors: tensor '{}' offsets out of bounds", it.key());
      }
      e.abs_begin = data_base + b0;
      e.abs_end = data_base + b1;
      ar.tensors.emplace(it.key(), std::move(e));
    }
  }
  return ar;
}

const DfSfTensorEntry* try_find_df_sf_tensor(const DfSfArchive& ar, const std::vector<std::string>& names) {
  for (const auto& nm : names) {
    auto it = ar.tensors.find(nm);
    if (it != ar.tensors.end()) return &it->second;
  }
  return nullptr;
}

const DfSfTensorEntry& find_df_sf_tensor(const DfSfArchive& ar, const std::vector<std::string>& names) {
  if (const auto* e = try_find_df_sf_tensor(ar, names)) return *e;
  vx::fail("DFlash SafeTensors: missing required tensor '{}'", names.empty() ? "" : names[0]);
}

std::vector<uint8_t> read_df_sf_bytes(const DfSfTensorEntry& e, std::string_view label) {
  const size_t nbytes = static_cast<size_t>(e.abs_end - e.abs_begin);
  std::ifstream f(e.file_path, std::ios::binary);
  if (!f) vx::fail("DFlash SafeTensors: cannot open '{}' for '{}'", vx::platform::path_to_utf8(e.file_path), label);
  std::vector<uint8_t> raw(nbytes);
  f.seekg(static_cast<std::streamoff>(e.abs_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
  if (!f) vx::fail("DFlash SafeTensors: short read for '{}'", label);
  return raw;
}

float* df_upload_sf_f32_tensor(const DfSfArchive& ar, const std::vector<std::string>& names, int expected_len,
                               bool required = true) {
  const auto* e = try_find_df_sf_tensor(ar, names);
  if (!e) {
    if (!required) return nullptr;
    vx::fail("DFlash SafeTensors: missing required tensor '{}'", names.empty() ? "" : names[0]);
  }
  int64_t elems = 1;
  for (int64_t d : e->shape) elems *= d;
  if (elems != expected_len) {
    vx::fail("DFlash SafeTensors: tensor '{}' elems {} != expected {}", names[0], elems, expected_len);
  }
  const size_t expect_b = static_cast<size_t>(expected_len) * e->elem_bytes;
  if (static_cast<size_t>(e->abs_end - e->abs_begin) != expect_b) {
    vx::fail("DFlash SafeTensors: tensor '{}' byte size mismatch", names[0]);
  }
  const std::vector<uint8_t> raw = read_df_sf_bytes(*e, names[0]);
  std::vector<float> host(static_cast<size_t>(expected_len));
  vx::quant::dequant_row(e->ggml_type, raw.data(), expected_len, host.data());
  float* d = nullptr;
  AXD_DF_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  AXD_DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

DeviceWeight2D df_upload_sf_2d_tensor(const DfSfArchive& ar, const std::vector<std::string>& names,
                                      int expected_rows, int expected_cols) {
  const auto& e = find_df_sf_tensor(ar, names);
  if (e.shape.size() != 2 || e.shape[0] != expected_rows || e.shape[1] != expected_cols) {
    vx::fail("DFlash SafeTensors: tensor '{}' shape mismatch (expected [{}, {}])",
             names[0], expected_rows, expected_cols);
  }
  const size_t expect_b = static_cast<size_t>(expected_rows) * static_cast<size_t>(expected_cols) * e.elem_bytes;
  if (static_cast<size_t>(e.abs_end - e.abs_begin) != expect_b) {
    vx::fail("DFlash SafeTensors: tensor '{}' byte size mismatch", names[0]);
  }
  const std::vector<uint8_t> raw = read_df_sf_bytes(e, names[0]);
  DeviceWeight2D w{};
  w.type = e.ggml_type;
  w.nrows = expected_rows;
  w.ncols = expected_cols;
  w.row_bytes = static_cast<size_t>(expected_cols) * e.elem_bytes;
  w.scale2 = 1.0f;
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(expect_b));
  AXD_DF_CK(cudaMemcpy(w.d_ptr, raw.data(), expect_b, cudaMemcpyHostToDevice));
  return w;
}

uint64_t estimate_dflash_vram_from_spec(const DFlashSpec& s, uint64_t weight_b, int max_context, int max_slots) {
  const int slots = std::clamp(max_slots, 1, engine::kMaxBatchSlots);
  const int spec_win = std::max(engine::kMaxSpecWindow, s.block_size);
  uint64_t kv_b = 0;
  for (int l = 0; l < s.n_layer; ++l) {
    const bool swa = s.layer_is_sliding[static_cast<size_t>(l)] && s.sliding_window > 0;
    const int cap = swa ? dflash2::kv_ring_capacity(max_context + spec_win, s.sliding_window)
                        : (max_context + spec_win + 8);
    kv_b += static_cast<uint64_t>(cap) * static_cast<uint64_t>(slots) * 2ull * s.kv_dim() * sizeof(__half);
  }
  const uint64_t ic = (slots > 1) ? static_cast<uint64_t>(std::max(engine::kMaxBatchTokens, 256))
                                  : static_cast<uint64_t>(kIngestChunk);
  const uint64_t mw = (slots > 1) ? static_cast<uint64_t>(engine::kMaxBatchTokens)
                                  : static_cast<uint64_t>(engine::kMaxSpecWindow);
  const uint64_t act_cap = std::max(ic, mw);
  const uint64_t act_b =
      (ic * static_cast<uint64_t>(s.concat_tap_dim()) +
       2ull * ic * static_cast<uint64_t>(s.n_embd) +
       3ull * mw * static_cast<uint64_t>(s.n_embd) +
       2ull * mw * static_cast<uint64_t>(s.q_dim()) +
       2ull * act_cap * static_cast<uint64_t>(s.kv_dim()) +
       2ull * mw * static_cast<uint64_t>(s.n_ff)) * sizeof(float) +
      mw * static_cast<uint64_t>(kern::gpu::kFitqLmArgmaxMaxChunks) * (sizeof(float) + sizeof(int32_t));
  const uint64_t logits_min_b = 32ull * 1024 * 1024;
  const uint64_t tap_b = static_cast<uint64_t>(engine::kPrefillChunkSize) * s.concat_tap_dim() * sizeof(uint16_t);
  const int max_k = std::max({s.concat_tap_dim(), s.n_embd, s.q_dim(), s.n_ff});
  const uint64_t unpack_b = 128ull * static_cast<uint64_t>(max_k) * sizeof(__half);
  const uint64_t safety_b = (slots > 1) ? (64ull * 1024 * 1024) : (48ull * 1024 * 1024);
  return weight_b + kv_b + tap_b + act_b + logits_min_b + unpack_b + safety_b;
}

static __global__ void __launch_bounds__(256) k_unpack_bf16_taps(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ row_indices,
    int row_offset, int count, int D,
    float* __restrict__ dst_f32) {
  const int total = count * D;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / D;
    const int c = idx - r * D;
    const int src_row = row_indices ? row_indices[r] : (row_offset + r);
    const uint32_t bits = static_cast<uint32_t>(src_bf16[static_cast<size_t>(src_row) * D + c]) << 16;
    dst_f32[idx] = __uint_as_float(bits);
  }
}

static __global__ void __launch_bounds__(256) k_fill_mask_embeddings(
    const float* __restrict__ d_mask_embd, int n_embd, int num_mask_rows,
    float* __restrict__ d_x_after_root) {
  const int total = num_mask_rows * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x_after_root[idx] = d_mask_embd[idx % n_embd];
  }
}

static __global__ void __launch_bounds__(256) k_scatter_batch_root_and_mask(
    const float* __restrict__ d_roots,       // [C, H]
    const float* __restrict__ d_mask_embd,   // [H]
    const int32_t* __restrict__ d_tok_seq,   // [Q_tot]
    const int32_t* __restrict__ d_tok_start, // [Q_tot]
    int Q_tot, int H,
    float* __restrict__ d_x_out) {
  const int total = Q_tot * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  if (t == d_tok_start[t]) {
    const int s = d_tok_seq[t];
    d_x_out[idx] = d_roots[static_cast<size_t>(s) * H + c];
  } else {
    d_x_out[idx] = d_mask_embd[c];
  }
}

static __global__ void __launch_bounds__(256) k_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    int count, int H,
    float* __restrict__ dst) {
  const int total = count * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int r = idx / H;
  const int c = idx - r * H;
  dst[idx] = src[static_cast<size_t>(row_idx[r]) * H + c];
}

// Exact `GroupedDynamicCausalConv` (`_grouped_dynamic_convolve`, out-of-place `x_in -> x_out`, optional residual add!):
// Optional `tok_seq_start[t]` gives each token's sequence start index in a multi-seq batch (isolates sequences!).
static __global__ void __launch_bounds__(256) k_grouped_dynamic_causal_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    int q_len, int H, int kernel_size, int group_size, int stage,
    float* __restrict__ x_out, bool add_to_out = false,
    const int32_t* __restrict__ tok_seq_start = nullptr) {
  const int total = q_len * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  const int groups = H / group_size;
  const int g = c / group_size;

  const int t_local = tok_seq_start ? (t - tok_seq_start[t]) : t;
  float acc = 0.0f;
  const int lim = (kernel_size < (t_local + 1)) ? kernel_size : (t_local + 1);
  for (int off = 0; off < lim; ++off) {
    const float val = x_in[static_cast<size_t>(t - off) * H + c];
    const float bk = base_kernel[static_cast<size_t>(stage * kernel_size + off) * H + c];
    const float dk = dynamic[static_cast<size_t>((t * 2 + stage) * kernel_size + off) * groups + g];
    acc = __fmaf_rn(bk + dk, val, acc);
  }
  x_out[idx] = add_to_out ? (x_out[idx] + acc) : acc;
}

// Two-stage exact Top-K (`top_k <= 32`) + Full-Vocab Log-Sum-Exp (`stage1_lse -> out_row_mass = Z_topK / Z_full`)
// over `[n_draft, n_vocab]` logits in VRAM: fuses `output_multiplier` + `final_logit_softcap` directly into the
// single register load pass (eliminates separate `k_scale_and_softcap_inplace` DRAM round-trip when `!write_scaled`).
template <int MAX_S>
static __global__ void __launch_bounds__(256) k_topk_stage1(
    float* __restrict__ logits, int n_vocab, int top_k,
    float mult, float softcap, bool write_scaled,
    float* __restrict__ stage1_val, int32_t* __restrict__ stage1_idx,
    float* __restrict__ stage1_lse) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int pos = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(pos) * n_vocab;
  float my_v[MAX_S];
  uint32_t valid_mask = 0u;
  float loc_max = -1e38f;
  const int stride = kTopKChunks * 256;
  const int i_base = chunk_id * 256 + tid;
#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    const int i = i_base + s * stride;
    if (i < n_vocab) {
      float v = row[i];
      if (mult != 1.0f) v *= mult;
      if (softcap > 0.0f) v = softcap * kern::gpu::fast_tanhf(v / softcap);
      if (write_scaled) row[i] = v;
      my_v[s] = v;
      valid_mask |= (1u << s);
      if (v > loc_max) loc_max = v;
    } else {
      my_v[s] = -1e38f;
    }
  }

  // Compute chunk-level log-sum-exp from the registers we just loaded (`0` extra HBM2 reads!):
  float wmax = loc_max;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
  if (lane == 0) s_val[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
    if (lane == 0) s_val[0] = gmax;
  }
  __syncthreads();
  const float cmax = s_val[0];
  float esum = 0.0f;
  if (cmax > -1e30f) {
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if ((valid_mask & (1u << s)) != 0u) esum += __expf(my_v[s] - cmax);
    }
  }
  esum = kern::gpu::warp_reduce_sum(esum);
  if (lane == 0) s_val[warp] = esum;
  __syncthreads();
  if (warp == 0) {
    float tot_e = (lane < 8) ? s_val[lane] : 0.0f;
    tot_e = kern::gpu::warp_reduce_sum(tot_e);
    if (lane == 0 && stage1_lse) {
      stage1_lse[static_cast<size_t>(pos) * kTopKChunks + chunk_id] =
          (cmax > -1e30f && tot_e > 0.0f) ? (cmax + __logf(tot_e)) : -1e38f;
    }
  }
  __syncthreads();

  const size_t out_base = (static_cast<size_t>(pos) * kTopKChunks + chunk_id) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if ((valid_mask & (1u << s)) != 0u) {
        const float v = my_v[s];
        const int32_t idx = i_base + s * stride;
        if (v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
          best_slot = s;
        }
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        stage1_val[out_base + pick] = gv;
        stage1_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    // No 3rd `__syncthreads()` needed: warp 0 finished reading `s_val/s_idx` before the sync above,
    // and `s_win_idx` cannot be overwritten until warp 0 passes the next iteration's first `__syncthreads()`.
    if (best_slot >= 0 && best_i == s_win_idx) {
      valid_mask &= ~(1u << best_slot);
    }
  }
}

template <int MAX_S>
static __global__ void __launch_bounds__(256) k_topk_stage2(
    const float* __restrict__ stage1_val, const int32_t* __restrict__ stage1_idx,
    const float* __restrict__ stage1_lse,
    int top_k, float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_row_mass, bool write_lse = false) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int pos = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_cands = kTopKChunks * top_k;
  const size_t in_base = static_cast<size_t>(pos) * total_cands;
  float my_v[MAX_S];
  int32_t my_i[MAX_S];
  uint32_t valid_mask = 0u;
#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    const int c = tid + s * 256;
    if (c < total_cands) {
      my_v[s] = stage1_val[in_base + c];
      my_i[s] = stage1_idx[in_base + c];
      valid_mask |= (1u << s);
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  const size_t out_base = static_cast<size_t>(pos) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if ((valid_mask & (1u << s)) != 0u) {
        const float v = my_v[s];
        const int32_t idx = my_i[s];
        if (v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
          best_slot = s;
        }
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      valid_mask &= ~(1u << best_slot);
    }
  }

  if (out_row_mass && stage1_lse) {
    const float cl = (tid < kTopKChunks) ? stage1_lse[static_cast<size_t>(pos) * kTopKChunks + tid] : -1e38f;
    float wmax = cl;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
    if (lane == 0) s_val[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
      float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
      if (lane == 0) s_val[0] = gmax;
    }
    __syncthreads();
    const float lmax = s_val[0];
    float psum = (tid < kTopKChunks && cl > -1e30f && lmax > -1e30f) ? __expf(cl - lmax) : 0.0f;
    psum = kern::gpu::warp_reduce_sum(psum);
    if (lane == 0) s_val[warp] = psum;
    __syncthreads();
    if (warp == 0) {
      float tot_p = (lane < 8) ? s_val[lane] : 0.0f;
      tot_p = kern::gpu::warp_reduce_sum(tot_p);
      const float l_full = (lmax > -1e30f && tot_p > 0.0f) ? (lmax + __logf(tot_p)) : -1e38f;
      const float top0 = out_val[out_base];
      float top_e = (lane < top_k && top0 > -1e30f) ? __expf(out_val[out_base + lane] - top0) : 0.0f;
      top_e = kern::gpu::warp_reduce_sum(top_e);
      if (lane == 0) {
        if (write_lse) {
          out_row_mass[pos] = l_full;
        } else {
          const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
          const float mass = (l_full > -1e30f && l_top > -1e30f)
                                 ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                                 : 1.0f;
          out_row_mass[pos] = mass;
        }
      }
    }
  }
}

// Exact 1-warp/row merge of two TP=2 vocabulary shards' Top-K (`top_k <= 16`) + exact `row_mass` from `lse0, lse1`.
static __global__ void __launch_bounds__(32) k_merge_tp2_topk(
    const float* __restrict__ v0, const int32_t* __restrict__ i0, const float* __restrict__ lse0,
    const float* __restrict__ v1, const int32_t* __restrict__ i1, const float* __restrict__ lse1,
    int v1_off, int top_k,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx, float* __restrict__ out_row_mass) {
  const int pos = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const size_t base = static_cast<size_t>(pos) * top_k;
  float mv = -1e38f;
  int32_t mi = 0x7FFFFFFF;
  if (lane < top_k) {
    mv = v0[base + lane];
    mi = i0[base + lane];
  } else if (lane < 2 * top_k) {
    const int k = lane - top_k;
    mv = v1[base + k];
    mi = i1[base + k] + v1_off;
  }

  float top0 = -1e38f;
  float my_top_v = -1e38f;
  for (int pick = 0; pick < top_k; ++pick) {
    float bv = mv;
    int32_t bi = mi;
    int bl = lane;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
      const int ol = __shfl_xor_sync(0xFFFFFFFFu, bl, mask);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bl = ol;
      }
    }
    if (pick == 0) top0 = bv;
    if (lane == pick) my_top_v = bv;
    if (lane == 0) {
      out_val[base + pick] = bv;
      out_idx[base + pick] = (bi == 0x7FFFFFFF) ? 0 : bi;
    }
    if (lane == bl) {
      mv = -1e38f;
      mi = 0x7FFFFFFF;
    }
  }

  const float l0 = lse0[pos];
  const float l1 = lse1[pos];
  const float lm = fmaxf(l0, l1);
  const float l_full = (lm > -1e30f)
                           ? (lm + __logf(((l0 > -1e30f) ? __expf(l0 - lm) : 0.0f) +
                                          ((l1 > -1e30f) ? __expf(l1 - lm) : 0.0f)))
                           : -1e38f;
  float top_e = (lane < top_k && top0 > -1e30f) ? __expf(my_top_v - top0) : 0.0f;
  top_e = kern::gpu::warp_reduce_sum(top_e);
  if (lane == 0) {
    const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
    const float mass = (l_full > -1e30f && l_top > -1e30f)
                           ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                           : 1.0f;
    out_row_mass[pos] = mass;
  }
}

__device__ __forceinline__ float dequant_cb_elem(const uint8_t* cb_base, uint32_t cb_type, size_t cb_rb,
                                                 bool split_q8_256, int32_t tok_id, int r) {
  const uint8_t* row = cb_base + static_cast<size_t>(tok_id) * cb_rb;
  if (split_q8_256) {
    const int8_t q = reinterpret_cast<const int8_t*>(row)[r];
    const float d = vx::quant::fitq::f16_to_f32(reinterpret_cast<const uint16_t*>(row + 256)[r >> 5]);
    return static_cast<float>(q) * d;
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
    const uint8_t* blk = row + static_cast<size_t>(r >> 5) * 34;
    const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[r & 31];
    return static_cast<float>(q) * d;
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::F16)) {
    return __half2float(reinterpret_cast<const __half*>(row)[r]);
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(row)[r];
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
  }
  return reinterpret_cast<const float*>(row)[r];
}

__device__ __forceinline__ double splitmix64_u01(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31);
  return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

struct alignas(16) DFlashStepMeta {
  int32_t prefix_len = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  int32_t pad0 = 0;
  uint64_t rng_seed = 0;
  int32_t positions[engine::kMaxSpecWindow]{};
  int32_t attn_positions[engine::kMaxSpecWindow]{};
  int32_t slots_swa[engine::kMaxSpecWindow]{};
  uint32_t bidir_mask[engine::kMaxSpecWindow]{};
};

struct DFlashGraphKey {
  int q_len = 0;
  int k_pfx = 1;
  int n_draft_head = 0;
  uint8_t stochastic = 0;
  uint8_t want_proposal = 0;
  uint8_t want_logits = 0;
  uint8_t want_sparse = 0;
  uint8_t want_ddtree = 0;
  bool operator==(const DFlashGraphKey& o) const {
    return q_len == o.q_len && k_pfx == o.k_pfx && n_draft_head == o.n_draft_head &&
           stochastic == o.stochastic && want_proposal == o.want_proposal &&
           want_logits == o.want_logits && want_sparse == o.want_sparse &&
           want_ddtree == o.want_ddtree;
  }
};

struct DFlashGraphEntry {
  DFlashGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct DFlashBatchGraphKey {
  int C = 0;
  int Q_tot = 0;
  int N_draft_tot = 0;
  int max_seq_q = 0;
  int n_splits_swa = 1;
  int n_splits_glob = 1;
  uint8_t any_stochastic = 0;
  uint8_t want_proposals = 0;
  bool operator==(const DFlashBatchGraphKey& o) const {
    return C == o.C && Q_tot == o.Q_tot && N_draft_tot == o.N_draft_tot &&
           max_seq_q == o.max_seq_q && n_splits_swa == o.n_splits_swa &&
           n_splits_glob == o.n_splits_glob && any_stochastic == o.any_stochastic &&
           want_proposals == o.want_proposals;
  }
};

struct DFlashBatchGraphEntry {
  DFlashBatchGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

// Full Pairwise DFlash-2 `CandidateSelector` compatibility kernel (`grid = dim3(n_draft, top_k + 1)`, `block = 256`):
// Writes `out_compat[((d * (top_k + 1) + p) * top_k) + c] = sum_r pred[parent(d, p)][r] * sel_hidden[d][r] * succ[child(d, c)][r]`.
// For `d == 0` or `p == top_k`, `parent` is `root_token` (loaded from `meta_ptr` when non-null for CUDA Graph safety).
// Uses 64-bit coalesced Split-Q8 vector loads (`uint2` + `float4`) when `rank == 256` (~15 us total on sm_86).
static __global__ void __launch_bounds__(256) k_dflash2_selector_compat(
    const int32_t* __restrict__ cand_ids,    // [n_draft, top_k]
    const float* __restrict__ sel_hidden,    // [n_draft, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int n_draft, int rank, int top_k,
    int32_t root_token,
    float* __restrict__ out_compat,          // [n_draft, top_k + 1, top_k]
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  const int d = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int parent_stride = top_k + 1;
  if (d < 0 || d >= n_draft || p < 0 || p >= parent_stride || top_k <= 0 || rank <= 0) return;

  if (meta_ptr != nullptr) {
    root_token = meta_ptr->root_token;
  }
  const int32_t raw_parent =
      (d == 0 || p >= top_k) ? root_token : cand_ids[static_cast<size_t>(d - 1) * top_k + p];
  const bool parent_ok = (raw_parent >= 0 && raw_parent < n_vocab);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kWarps = 8;

  if (rank <= 512) {
    __shared__ alignas(16) float s_ph[512];
    if (parent_ok) {
      for (int r = tid; r < rank; r += 256) {
        s_ph[r] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, raw_parent, r) *
                  sel_hidden[static_cast<size_t>(d) * rank + r];
      }
    } else {
      for (int r = tid; r < rank; r += 256) s_ph[r] = 0.0f;
    }
    __syncthreads();

    for (int c = warp; c < top_k; c += kWarps) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(d) * top_k + c];
      float acc = 0.0f;
      if (parent_ok && raw_cid >= 0 && raw_cid < n_vocab) {
        if (succ_split_q8 && rank == 256) {
          const uint8_t* srow = succ_cb + static_cast<size_t>(raw_cid) * 272;
          const int r0 = lane * 8;
          const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
          const float d_s = vx::quant::fitq::f16_to_f32(
              reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
          const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
          const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
          const float dot8 =
              ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
              ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
              ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
              ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
              ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
              ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
              ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
              ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
          acc = dot8 * d_s;
        } else {
          for (int r = lane; r < rank; r += 32) {
            acc = __fmaf_rn(s_ph[r],
                            dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, raw_cid, r),
                            acc);
          }
        }
        acc = kern::gpu::warp_reduce_sum(acc);
      }
      if (lane == 0) {
        out_compat[(static_cast<size_t>(d) * parent_stride + p) * top_k + c] = acc;
      }
    }
    return;
  }

  // Generic fallback for hypothetical `rank > 512`:
  for (int c = warp; c < top_k; c += kWarps) {
    const int32_t raw_cid = cand_ids[static_cast<size_t>(d) * top_k + c];
    float acc = 0.0f;
    if (parent_ok && raw_cid >= 0 && raw_cid < n_vocab) {
      for (int r = lane; r < rank; r += 32) {
        const float ph = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, raw_parent, r) *
                         sel_hidden[static_cast<size_t>(d) * rank + r];
        acc = __fmaf_rn(ph, dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, raw_cid, r), acc);
      }
      acc = kern::gpu::warp_reduce_sum(acc);
    }
    if (lane == 0) {
      out_compat[(static_cast<size_t>(d) * parent_stride + p) * top_k + c] = acc;
    }
  }
}

// Ultra-light 1-warp (`~2 us`) greedy path + root-rank diagnostic summary reusing `d_dd_compat`
// (avoids redundant pred/succ codebook dot products when `DDTree` is active!).
static __global__ void __launch_bounds__(32) k_dflash2_path_from_compat(
    const float* __restrict__ cand_unary,    // [n_draft, top_k]
    const int32_t* __restrict__ cand_ids,    // [n_draft, top_k]
    const float* __restrict__ row_mass,      // [n_draft]
    const float* __restrict__ compat,        // [n_draft, top_k + 1, top_k]
    int n_vocab, int n_draft, int top_k,
    int32_t* __restrict__ draft_tokens_out,  // [n_draft]
    DFlashProposal* __restrict__ prop_out) {
  const int lane = static_cast<int>(threadIdx.x);
  if (n_draft <= 0 || top_k <= 0 || top_k > 32) return;

  if (lane == 0 && prop_out != nullptr) {
    prop_out->n_draft = n_draft;
    for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
      prop_out->root_rank_tok[i] = -1;
      prop_out->root_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
      prop_out->step1_rank_tok[i] = -1;
      prop_out->step1_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
      prop_out->toks[i] = 0;
      prop_out->probs[i] = 0.0f;
      prop_out->alt_tok[i] = -1;
      prop_out->alt_prob[i] = 0.0f;
    }
  }
  __syncwarp();

  const int parent_stride = top_k + 1;
  int prev_k = top_k;
  for (int pos = 0; pos < n_draft; ++pos) {
    const bool ok = lane < top_k;
    const int32_t cid = ok ? cand_ids[static_cast<size_t>(pos) * top_k + lane] : -1;
    const float u = ok ? cand_unary[static_cast<size_t>(pos) * top_k + lane] : -1e38f;
    const float dot = ok ? compat[(static_cast<size_t>(pos) * parent_stride + prev_k) * top_k + lane] : 0.0f;
    const float s = (ok && cid >= 0 && cid < n_vocab && isfinite(u) && isfinite(dot)) ? (u + dot) : -1e38f;

    float bv = s;
    int bk = (s > -1e30f) ? lane : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bk, o);
      if (ov > bv || (ov == bv && oi < bk)) {
        bv = ov;
        bk = oi;
      }
    }
    const float best_s = __shfl_sync(0xffffffffu, bv, 0);
    const int best_k = __shfl_sync(0xffffffffu, bk, 0);

    float esum = (ok && s > -1e30f && best_s > -1e30f) ? __expf(s - best_s) : 0.0f;
    esum = kern::gpu::warp_reduce_sum(esum);

    float max_u = ok ? u : -1e38f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) max_u = fmaxf(max_u, __shfl_xor_sync(0xffffffffu, max_u, o));
    float eu = (ok && u > -1e30f && max_u > -1e30f) ? __expf(u - max_u) : 0.0f;
    eu = kern::gpu::warp_reduce_sum(eu);

    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    float p_best = (esum > 0.0f) ? (mass / esum) : 0.0f;
    if (eu > 0.0f) {
      const float p1_u = mass / eu;
      p_best = fminf(p_best, fminf(mass, p1_u * 1.35f));
    }

    if (lane == 0) {
      const int32_t chosen_tok = (best_k < top_k) ? cand_ids[static_cast<size_t>(pos) * top_k + best_k] : 0;
      const int32_t safe_tok = (chosen_tok >= 0 && chosen_tok < n_vocab) ? chosen_tok : 0;
      if (draft_tokens_out) draft_tokens_out[pos] = safe_tok;
      if (prop_out) {
        prop_out->toks[pos] = safe_tok;
        prop_out->probs[pos] = p_best;
      }
    }
    if (prop_out && pos <= 1) {
      float scores_all[16];
      int32_t ids_all[16];
      const int lim = (top_k < 16) ? top_k : 16;
      for (int k = 0; k < lim; ++k) {
        scores_all[k] = __shfl_sync(0xffffffffu, s, k);
        ids_all[k] = __shfl_sync(0xffffffffu, cid, k);
      }
      if (lane == 0) {
        int ord[16];
        for (int k = 0; k < lim; ++k) ord[k] = k;
        for (int i = 1; i < lim; ++i) {
          const int cur = ord[i];
          int j = i;
          while (j > 0 && scores_all[cur] > scores_all[ord[j - 1]]) {
            ord[j] = ord[j - 1];
            --j;
          }
          ord[j] = cur;
        }
        const int out_lim = (pos == 0) ? ((lim < DFlashProposal::kRootTopK) ? lim : DFlashProposal::kRootTopK)
                                       : ((lim < DFlashProposal::kStep1TopK) ? lim : DFlashProposal::kStep1TopK);
        for (int j = 0; j < out_lim; ++j) {
          const int kk = ord[j];
          const int32_t tk = (ids_all[kk] >= 0 && ids_all[kk] < n_vocab) ? ids_all[kk] : -1;
          const float pr = (best_s > -1e30f && scores_all[kk] > -1e30f) ? (p_best * __expf(scores_all[kk] - best_s)) : 0.0f;
          if (pos == 0) {
            prop_out->root_rank_tok[j] = tk;
            prop_out->root_rank_prob[j] = pr;
          } else {
            prop_out->step1_rank_tok[j] = tk;
            prop_out->step1_rank_prob[j] = pr;
          }
        }
      }
    }
    prev_k = (best_k < top_k) ? best_k : 0;
  }
}

// ---- Hybrid Core-Exact + Tail-SVD Shortlist Draft LM-Head Kernels (`DS86SVD2`, 100% Lossless!) ----
static constexpr int kSvdTailChunks = 48;
static constexpr int kSvdCandPerChunk = 16;
static constexpr int kSvdShortlistCand = kSvdTailChunks * kSvdCandPerChunk;  // 768
static constexpr int kSvdCoreChunks = 8;                                     // 8 * 16 = 128 exact core cands
static constexpr int kSvdPartStride = 34;                                    // [0..15]=val, [16..31]=id, [32]=cmax, [33]=csum

__device__ __forceinline__ bool svd_better(float av, int32_t ai, float bv, int32_t bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ float svd_scale_logit(float v, float out_mult, float softcap) {
  v *= out_mult;
  if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
  return v;
}

static __global__ void __launch_bounds__(256) k_svd_tail_screen(
    const float* __restrict__ approx_tail,
    int32_t rows,
    int32_t ld,
    int32_t tail_len,
    int32_t id_offset,
    int32_t* __restrict__ cand_ids) {
  __shared__ float red_v[8];
  __shared__ int32_t red_i[8];
  __shared__ float bv_arr[256];
  __shared__ int32_t bi_arr[256];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t nchunk = static_cast<int32_t>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= rows || tail_len <= 0) return;

  const float* src = approx_tail + static_cast<size_t>(row) * ld;
  const float neg_inf = -INFINITY;
  float v0 = neg_inf, v1 = neg_inf;
  int32_t i0 = 0x7fffffff, i1 = 0x7fffffff;

  const int32_t n4 = tail_len >> 2;
  const int32_t step4 = nchunk * 256;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int32_t g4 = (warp * nchunk + chunk) * 32 + lane; g4 < n4; g4 += step4) {
    const int32_t base = g4 << 2;
    const float4 f = *reinterpret_cast<const float4*>(src + base);
    const float vals[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float vv = isfinite(vals[q]) ? vals[q] : neg_inf;
      const int32_t ii = base + q;
      if (svd_better(vv, ii, v0, i0)) {
        v1 = v0; i1 = i0; v0 = vv; i0 = ii;
      } else if (svd_better(vv, ii, v1, i1)) {
        v1 = vv; i1 = ii;
      }
    }
  }
  if (chunk == 0) {
    for (int32_t i = (n4 << 2) + tid; i < tail_len; i += 256) {
      const float vv = isfinite(src[i]) ? src[i] : neg_inf;
      if (svd_better(vv, i, v0, i0)) {
        v1 = v0; i1 = i0; v0 = vv; i0 = i;
      } else if (svd_better(vv, i, v1, i1)) {
        v1 = vv; i1 = i;
      }
    }
  }
  bv_arr[tid] = v0;
  bi_arr[tid] = i0;
  __syncthreads();

  int32_t* out = cand_ids + (static_cast<size_t>(row) * nchunk + chunk) * kSvdCandPerChunk;
  for (int j = 0; j < kSvdCandPerChunk; ++j) {
    float bv = bv_arr[tid];
    int32_t bi = bi_arr[tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (svd_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
    __syncthreads();
    float wbv = (lane < 8) ? red_v[lane] : neg_inf;
    int32_t wbi = (lane < 8) ? red_i[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wbi, o);
      if (svd_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; }
    }
    wbi = __shfl_sync(0xffffffffu, wbi, 0);
    if (tid == 0) out[j] = (wbi < tail_len) ? (wbi + id_offset) : -1;
    if (bi_arr[tid] == wbi && wbi != 0x7fffffff) {
      if (i1 != 0x7fffffff) {
        bv_arr[tid] = v1; bi_arr[tid] = i1;
        v1 = neg_inf; i1 = 0x7fffffff;
      } else {
        bv_arr[tid] = neg_inf; bi_arr[tid] = 0x7fffffff;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_svd_shortlist_plain8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ lm_u8,
    const uint16_t* __restrict__ lm_srow,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_logits,
    int32_t rows,
    int32_t k,
    int32_t vocab,
    int32_t n_cand,
    float out_mult,
    float softcap) {
  __shared__ uint4 s_a[512];  // up to K = 8192 bytes (8 KiB)
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t cidx = static_cast<int32_t>(blockIdx.y) * 8 + warp;
  if (row >= rows || k <= 0 || k > 8192 || (k & 15) != 0) return;

  const int k16 = k >> 4;
  const uint4* a4 = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(row) * k);
  for (int i = tid; i < k16; i += 256) s_a[i] = a4[i];
  __syncthreads();

  if (cidx >= n_cand) return;
  const int32_t tok = cand_ids[static_cast<size_t>(row) * n_cand + cidx];
  if (tok < 0 || tok >= vocab) {
    if (lane == 0) cand_logits[static_cast<size_t>(row) * n_cand + cidx] = -INFINITY;
    return;
  }
  const uint4* w4 = reinterpret_cast<const uint4*>(lm_u8 + static_cast<size_t>(tok) * k);
  int32_t acc = 0;
  for (int i = lane; i < k16; i += 32) {
    const uint4 av = s_a[i];
    const uint4 wv = __ldg(w4 + i);
    acc = __dp4a(static_cast<int>(av.x), static_cast<int>(wv.x ^ 0x80808080u), acc);
    acc = __dp4a(static_cast<int>(av.y), static_cast<int>(wv.y ^ 0x80808080u), acc);
    acc = __dp4a(static_cast<int>(av.z), static_cast<int>(wv.z ^ 0x80808080u), acc);
    acc = __dp4a(static_cast<int>(av.w), static_cast<int>(wv.w ^ 0x80808080u), acc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    const float sr = vx::quant::fitq::f16_to_f32(__ldg(lm_srow + tok));
    const float raw_v = __ldg(x_scale + row) * sr * static_cast<float>(acc);
    cand_logits[static_cast<size_t>(row) * n_cand + cidx] = svd_scale_logit(raw_v, out_mult, softcap);
  }
}

static __global__ void __launch_bounds__(256) k_svd_exact_chunk_topk(
    const float* __restrict__ logits,
    int32_t rows,
    int32_t ld,
    int32_t len,
    int32_t id_offset,
    float out_mult,
    float softcap,
    float* __restrict__ out_partial) {
  __shared__ float red_v[8];
  __shared__ int32_t red_i[8];
  __shared__ float cand_v[16 * 256];
  __shared__ int32_t cand_i[16 * 256];

  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t n_chunks = static_cast<int32_t>(gridDim.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (row >= rows || len <= 0) return;

  const int32_t chunk_len = (len + n_chunks - 1) / n_chunks;
  const int32_t c0 = chunk * chunk_len;
  const int32_t c1 = min(len, c0 + chunk_len);
  const float neg_inf = -INFINITY;
  const float* src = logits + static_cast<size_t>(row) * ld;

#pragma unroll
  for (int k = 0; k < 16; ++k) {
    cand_v[k * 256 + tid] = neg_inf;
    cand_i[k * 256 + tid] = 0x7fffffff;
  }
  float lmax = neg_inf;
  for (int32_t i = c0 + tid; i < c1; i += 256) {
    const float raw_v = src[i];
    const float vv = isfinite(raw_v) ? svd_scale_logit(raw_v, out_mult, softcap) : neg_inf;
    const int32_t ii = i + id_offset;
    lmax = fmaxf(lmax, vv);
    if (svd_better(vv, ii, cand_v[15 * 256 + tid], cand_i[15 * 256 + tid])) {
      int p = 15;
      while (p > 0 && svd_better(vv, ii, cand_v[(p - 1) * 256 + tid], cand_i[(p - 1) * 256 + tid])) {
        cand_v[p * 256 + tid] = cand_v[(p - 1) * 256 + tid];
        cand_i[p * 256 + tid] = cand_i[(p - 1) * 256 + tid];
        --p;
      }
      cand_v[p * 256 + tid] = vv;
      cand_i[p * 256 + tid] = ii;
    }
  }

  float wmax = lmax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) red_v[warp] = wmax;
  __syncthreads();
  float gmax = (lane < 8) ? red_v[lane] : neg_inf;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
  if (tid == 0) red_v[0] = gmax;
  __syncthreads();
  const float cmax = red_v[0];

  float sum = 0.0f;
  if (isfinite(cmax)) {
    for (int32_t i = c0 + tid; i < c1; i += 256) {
      const float raw_v = src[i];
      if (isfinite(raw_v)) {
        const float vv = svd_scale_logit(raw_v, out_mult, softcap);
        sum += __expf(vv - cmax);
      }
    }
  }
  sum = kern::gpu::warp_reduce_sum(sum);
  if (lane == 0) red_v[warp] = sum;
  __syncthreads();
  float gsum = (lane < 8) ? red_v[lane] : 0.0f;
  gsum = kern::gpu::warp_reduce_sum(gsum);
  if (tid == 0) red_v[0] = gsum;
  __syncthreads();
  const float csum = red_v[0];

  float* out = out_partial + (static_cast<size_t>(row) * n_chunks + chunk) * kSvdPartStride;
  int32_t* out_i = reinterpret_cast<int32_t*>(out);
  int head_k = 0;
  for (int j = 0; j < 16; ++j) {
    float hv = neg_inf;
    int32_t hi = 0x7fffffff;
    if (head_k < 16) {
      hv = cand_v[head_k * 256 + tid];
      hi = cand_i[head_k * 256 + tid];
      if (hi == 0x7fffffff || !(hv > neg_inf)) { hv = neg_inf; hi = 0x7fffffff; }
    }
    float bv = hv;
    int32_t bi = hi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (svd_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
    __syncthreads();
    float wbv = (lane < 8) ? red_v[lane] : neg_inf;
    int32_t wbi = (lane < 8) ? red_i[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wbi, o);
      if (svd_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; }
    }
    if (tid == 0) { red_v[0] = wbv; red_i[0] = wbi; }
    __syncthreads();
    const float win_v = red_v[0];
    const int32_t win_i = red_i[0];
    if (win_i != 0x7fffffff && hi == win_i) ++head_k;
    if (tid == 0) {
      out[j] = win_v;
      out_i[16 + j] = win_i;
    }
  }
  if (tid == 0) {
    out[32] = cmax;
    out[33] = csum;
  }
}

static __global__ void __launch_bounds__(256) k_svd_merge_topk(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const float* __restrict__ core_partial,
    int32_t core_chunks,
    const float* __restrict__ spec_partial,
    int32_t rows,
    int32_t n_cand,
    int32_t vocab,
    int32_t top_k,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_row_mass) {
  __shared__ float sv[1024];
  __shared__ int32_t si[1024];
  __shared__ float red_v[8];
  __shared__ int32_t red_i[8];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t n_core = (core_partial != nullptr && core_chunks > 0) ? (core_chunks * 16) : 0;
  const int32_t n_spec = (spec_partial != nullptr) ? 16 : 0;
  const int32_t n_exact = n_core + n_spec;
  const int32_t total = n_exact + n_cand;
  if (row >= rows || n_cand <= 0 || total > 1024 || top_k <= 0) return;
  if (top_k > 16) top_k = 16;

  const float neg_inf = -INFINITY;
  const int32_t* rids = cand_ids + static_cast<size_t>(row) * n_cand;
  const float* rlog = cand_logits + static_cast<size_t>(row) * n_cand;
  const float* cp_base = (n_core > 0) ? (core_partial + static_cast<size_t>(row) * core_chunks * kSvdPartStride) : nullptr;
  const float* sp_base = (n_spec > 0) ? (spec_partial + static_cast<size_t>(row) * kSvdPartStride) : nullptr;

  float lmax = neg_inf;
  if (cp_base != nullptr && tid < core_chunks) {
    const float cm = cp_base[tid * kSvdPartStride + 32];
    if (isfinite(cm)) lmax = fmaxf(lmax, cm);
  }
  if (sp_base != nullptr && tid == 0) {
    const float sm = sp_base[32];
    if (isfinite(sm)) lmax = fmaxf(lmax, sm);
  }
  for (int i = tid; i < 1024; i += 256) {
    if (i < n_core) {
      const int c = i >> 4;
      const int j = i & 15;
      const float* mp = cp_base + c * kSvdPartStride;
      const int32_t* mi = reinterpret_cast<const int32_t*>(mp);
      const int32_t id = mi[16 + j];
      const float lg = (id >= 0 && id < vocab && isfinite(mp[j])) ? mp[j] : neg_inf;
      sv[i] = lg;
      si[i] = (lg > neg_inf) ? id : 0x7fffffff;
    } else if (i < n_exact) {
      const int j = i - n_core;
      const int32_t* mi = reinterpret_cast<const int32_t*>(sp_base);
      const int32_t id = mi[16 + j];
      const float lg = (id >= 0 && id < vocab && isfinite(sp_base[j])) ? sp_base[j] : neg_inf;
      sv[i] = lg;
      si[i] = (lg > neg_inf) ? id : 0x7fffffff;
    } else if (i < total) {
      const int j = i - n_exact;
      const int32_t id = rids[j];
      const float lg = (id >= 0 && id < vocab && isfinite(rlog[j])) ? rlog[j] : neg_inf;
      sv[i] = lg;
      si[i] = (lg > neg_inf) ? id : 0x7fffffff;
      if (lg > lmax) lmax = lg;
    } else {
      sv[i] = neg_inf;
      si[i] = 0x7fffffff;
    }
  }
  __syncthreads();

  float wmax = lmax;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) red_v[warp] = wmax;
  __syncthreads();
  float gmax_w = (lane < 8) ? red_v[lane] : neg_inf;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) gmax_w = fmaxf(gmax_w, __shfl_xor_sync(0xffffffffu, gmax_w, o));
  if (tid == 0) red_v[0] = gmax_w;
  __syncthreads();
  const float gmax = red_v[0];

  float lsum = 0.0f;
  if (isfinite(gmax)) {
    if (cp_base != nullptr && tid < core_chunks) {
      const float cm = cp_base[tid * kSvdPartStride + 32];
      const float cs = cp_base[tid * kSvdPartStride + 33];
      if (isfinite(cm) && isfinite(cs) && cs > 0.0f) lsum += cs * __expf(cm - gmax);
    }
    if (sp_base != nullptr && tid == 0) {
      const float sm = sp_base[32];
      const float ss = sp_base[33];
      if (isfinite(sm) && isfinite(ss) && ss > 0.0f) lsum += ss * __expf(sm - gmax);
    }
    for (int i = n_exact + tid; i < total; i += 256) {
      if (sv[i] > neg_inf) lsum += __expf(sv[i] - gmax);
    }
  }
  lsum = kern::gpu::warp_reduce_sum(lsum);
  if (lane == 0) red_v[warp] = lsum;
  __syncthreads();
  float z_full = (lane < 8) ? red_v[lane] : 0.0f;
  z_full = kern::gpu::warp_reduce_sum(z_full);
  if (tid == 0) red_v[0] = z_full;
  __syncthreads();
  const float z_tot = red_v[0];

  const size_t out_base = static_cast<size_t>(row) * top_k;
  float z_topk = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float bv = neg_inf;
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < total; i += 256) {
      if (svd_better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (svd_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
    __syncthreads();
    float wbv = (lane < 8) ? red_v[lane] : neg_inf;
    int32_t wbi = (lane < 8) ? red_i[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wbi, o);
      if (svd_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; }
    }
    if (tid == 0) { red_v[0] = wbv; red_i[0] = wbi; }
    __syncthreads();
    const float win_v = red_v[0];
    const int32_t win_i = red_i[0];
    if (tid == 0) {
      out_val[out_base + k] = (win_i < vocab) ? win_v : -1e38f;
      out_idx[out_base + k] = (win_i < vocab) ? win_i : 0;
      if (win_i < vocab && isfinite(gmax) && win_v > neg_inf) z_topk += __expf(win_v - gmax);
    }
    if (win_i < vocab) {
      for (int i = tid; i < total; i += 256) {
        if (si[i] == win_i) { sv[i] = neg_inf; si[i] = 0x7fffffff; }
      }
    }
    __syncthreads();
  }
  if (tid == 0 && out_row_mass != nullptr) {
    out_row_mass[row] = (z_tot > 0.0f && z_topk > 0.0f) ? fminf(1.0f, fmaxf(0.0f, z_topk / z_tot)) : 1.0f;
  }
}

// 512-thread (`16`-warp = 1 warp/candidate) Parallel DFlash-2 `CandidateSelector`:
//   - Scores all `top_k` (`16`) candidates at each position simultaneously in ONE barrier (`16x` fewer barriers!)
//   - Uses 64-bit coalesced Split-Q8 vector loads (`uint2` + `float4`) when `rank == 256`
//   - Computes `Z_full`-calibrated probabilities (`row_mass` + `sel_pcap = 1.35f`)
//   - Walks Rank-2 continuations (`alt_cont1`, `alt_cont2`) & Root Rank-3 continuation (`root_r3_cont1`)
static __global__ void __launch_bounds__(512) k_dflash2_selector_parallel(
    const float* __restrict__ cand_unary,      // [n_draft, top_k]
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft]
    const float* __restrict__ sel_hidden,      // [n_draft, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int n_draft, int rank, int top_k,
    int32_t root_token, float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_branch_pred;
  __shared__ float s_branch_prob;

  if (meta_ptr != nullptr) {
    root_token = meta_ptr->root_token;
    temperature = meta_ptr->temperature;
    rng_seed = meta_ptr->rng_seed;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..15
  const int lane = tid & 31;   // 0..31

  if (tid == 0) {
    s_pred = (root_token >= 0 && root_token < n_vocab) ? root_token : 0;
    if (prop_out) {
      prop_out->n_draft = n_draft;
      for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
        prop_out->root_rank_tok[i] = -1;
        prop_out->root_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < 12; ++i) {
        prop_out->root_rank_cont1[i] = -1;
        prop_out->root_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < 8; ++i) {
        prop_out->root_rank_cont2[i] = -1;
        prop_out->root_rank_cont2_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
        prop_out->step1_rank_tok[i] = -1;
        prop_out->step1_rank_prob[i] = 0.0f;
        prop_out->step1_rank_cont1[i] = -1;
        prop_out->step1_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
        prop_out->step2_rank_tok[i] = -1;
        prop_out->step2_rank_prob[i] = 0.0f;
        prop_out->step2_rank_cont1[i] = -1;
        prop_out->step2_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep3TopK; ++i) {
        prop_out->step3_rank_tok[i] = -1;
        prop_out->step3_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < 12; ++i) {
        prop_out->alt2_cont1[i] = -1;
        prop_out->alt2_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
        prop_out->toks[i] = 0;
        prop_out->probs[i] = 0.0f;
        prop_out->alt_tok[i] = -1;
        prop_out->alt_prob[i] = 0.0f;
        prop_out->alt_cont1[i] = -1;
        prop_out->alt_cont1_prob[i] = 0.0f;
        prop_out->alt_cont2[i] = -1;
        prop_out->alt_cont2_prob[i] = 0.0f;
        prop_out->alt2_tok[i] = -1;
        prop_out->alt2_prob[i] = 0.0f;
        prop_out->alt3_tok[i] = -1;
        prop_out->alt3_prob[i] = 0.0f;
      }
    }
  }
  __syncthreads();

  auto eval_step_16warps = [&](int pos, int32_t pred_tok) {
    const int32_t pred = (pred_tok >= 0 && pred_tok < n_vocab) ? pred_tok : 0;
    if (tid < rank) {
      s_ph[tid] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, pred, tid) *
                  sel_hidden[static_cast<size_t>(pos) * rank + tid];
    }
    __syncthreads();

    for (int k = warp; k < top_k; k += 16) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(pos) * top_k + k];
      const float u_val = cand_unary[static_cast<size_t>(pos) * top_k + k];
      const int32_t cid = (raw_cid >= 0 && raw_cid < n_vocab) ? raw_cid : 0;
      float acc = 0.0f;
      if (succ_split_q8 && rank == 256) {
        const uint8_t* srow = succ_cb + static_cast<size_t>(cid) * 272;
        const int r0 = lane * 8;
        const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
        const float d_s = vx::quant::fitq::f16_to_f32(
            reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
        const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
        const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
        const float dot8 =
            ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
            ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
            ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
            ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
            ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
            ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
            ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
            ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
        acc = dot8 * d_s;
      } else {
        for (int r = lane; r < rank; r += 32) {
          acc = __fmaf_rn(s_ph[r], dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, cid, r), acc);
        }
      }
      acc = kern::gpu::warp_reduce_sum(acc);
      if (lane == 0) s_scores[k] = u_val + acc;
    }
    __syncthreads();
  };

  auto pick_greedy_best_and_prob = [&](int pos, int32_t& out_tok, float& out_prob) {
    int best_k = 0;
    float best_s = s_scores[0];
    for (int k = 1; k < top_k; ++k) {
      if (s_scores[k] > best_s) {
        best_s = s_scores[k];
        best_k = k;
      }
    }
    float esum = 0.0f;
    float max_u = -1e38f;
    for (int k = 0; k < top_k; ++k) {
      esum += __expf(s_scores[k] - best_s);
      const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
      if (uv > max_u) max_u = uv;
    }
    float eu = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
    }
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    float p1 = (esum > 0.0f) ? (mass / esum) : 0.0f;
    if (eu > 0.0f) {
      const float p1_u = mass / eu;
      p1 = fminf(p1, fminf(mass, p1_u * 1.35f));
    }
    const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + best_k];
    out_tok = (cid >= 0 && cid < n_vocab) ? cid : 0;
    out_prob = p1;
  };

  // 1) Primary sequential trilinear walk (`pos = 0 .. n_draft - 1`):
  for (int pos = 0; pos < n_draft; ++pos) {
    eval_step_16warps(pos, s_pred);

    if (tid == 0) {
      int best_g_k = 0;
      float best_g_s = s_scores[0];
      for (int k = 1; k < top_k; ++k) {
        if (s_scores[k] > best_g_s) {
          best_g_s = s_scores[k];
          best_g_k = k;
        }
      }
      float esum = 0.0f;
      float max_u = -1e38f;
      for (int k = 0; k < top_k; ++k) {
        esum += __expf(s_scores[k] - best_g_s);
        const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
        if (uv > max_u) max_u = uv;
      }
      float eu = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
      }
      const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
      float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;
      if (eu > 0.0f) {
        const float p1_u = mass / eu;
        p_best_cal = fminf(p_best_cal, fminf(mass, p1_u * 1.35f));
      }

      int chosen_k = best_g_k;
      float chosen_cal_prob = p_best_cal;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          s_qloc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k] * inv_q;
          s_qloc[k] = qv;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(pos) * top_k + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
        // At T > 0, acceptance probability across Top-16 is bounded by `mass` (not penalized to a single point mass!)
        chosen_cal_prob = fmaxf(p_best_cal * __expf(s_scores[chosen_k] - best_g_s), fminf(mass, 0.85f * mass));
      }

      const int32_t next_pred = cand_ids[static_cast<size_t>(pos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      draft_tokens_out[pos] = s_pred;

      if (prop_out) {
        prop_out->toks[pos] = s_pred;
        prop_out->probs[pos] = chosen_cal_prob;

        int sec_k = -1, thd_k = -1, fth_k = -1;
        float sec_s = -1e38f, thd_s = -1e38f, fth_s = -1e38f;
        for (int k = 0; k < top_k; ++k) {
          if (k == chosen_k) continue;
          const float sv = s_scores[k];
          if (sv > sec_s) {
            fth_s = thd_s; fth_k = thd_k;
            thd_s = sec_s; thd_k = sec_k;
            sec_s = sv;    sec_k = k;
          } else if (sv > thd_s) {
            fth_s = thd_s; fth_k = thd_k;
            thd_s = sv;    thd_k = k;
          } else if (sv > fth_s) {
            fth_s = sv;    fth_k = k;
          }
        }
        if (sec_k >= 0) {
          const int32_t alt_id = cand_ids[static_cast<size_t>(pos) * top_k + sec_k];
          if (alt_id >= 0 && alt_id < n_vocab && alt_id != s_pred) {
            prop_out->alt_tok[pos] = alt_id;
            prop_out->alt_prob[pos] = p_best_cal * __expf(sec_s - best_g_s);
          }
        }
        if (thd_k >= 0) {
          const int32_t alt2_id = cand_ids[static_cast<size_t>(pos) * top_k + thd_k];
          if (alt2_id >= 0 && alt2_id < n_vocab && alt2_id != s_pred && alt2_id != prop_out->alt_tok[pos]) {
            prop_out->alt2_tok[pos] = alt2_id;
            prop_out->alt2_prob[pos] = p_best_cal * __expf(thd_s - best_g_s);
          }
        }
        if (fth_k >= 0) {
          const int32_t alt3_id = cand_ids[static_cast<size_t>(pos) * top_k + fth_k];
          if (alt3_id >= 0 && alt3_id < n_vocab && alt3_id != s_pred &&
              alt3_id != prop_out->alt_tok[pos] && alt3_id != prop_out->alt2_tok[pos]) {
            prop_out->alt3_tok[pos] = alt3_id;
            prop_out->alt3_prob[pos] = p_best_cal * __expf(fth_s - best_g_s);
          }
        }
        if (pos <= 3) {
          // Sort all `top_k` candidates by trilinear score descending (`chosen_k` pinned at rank 0).
          int ord[kMaxSelTopK];
          ord[0] = chosen_k;
          int n_ord = 1;
          for (int k = 0; k < top_k; ++k) {
            if (k == chosen_k) continue;
            int ins = n_ord;
            while (ins > 1 && s_scores[k] > s_scores[ord[ins - 1]]) {
              ord[ins] = ord[ins - 1];
              --ins;
            }
            ord[ins] = k;
            ++n_ord;
          }
          const int lim = (pos == 0) ? ((n_ord < DFlashProposal::kRootTopK) ? n_ord : DFlashProposal::kRootTopK)
                        : (pos == 1) ? ((n_ord < DFlashProposal::kStep1TopK) ? n_ord : DFlashProposal::kStep1TopK)
                        : (pos == 2) ? ((n_ord < DFlashProposal::kStep2TopK) ? n_ord : DFlashProposal::kStep2TopK)
                                     : ((n_ord < DFlashProposal::kStep3TopK) ? n_ord : DFlashProposal::kStep3TopK);
          int out_idx = 0;
          for (int j = 0; j < n_ord && out_idx < lim; ++j) {
            const int kk = ord[j];
            const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + kk];
            if (cid < 0 || cid >= n_vocab) continue;
            bool dup = false;
            for (int u = 0; u < out_idx; ++u) {
              const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                    : (pos == 1) ? prop_out->step1_rank_tok[u]
                                    : (pos == 2) ? prop_out->step2_rank_tok[u]
                                                 : prop_out->step3_rank_tok[u];
              if (prev_id == cid) { dup = true; break; }
            }
            if (dup) continue;
            const float pr = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(s_scores[kk] - best_g_s));
            if (pos == 0) {
              prop_out->root_rank_tok[out_idx] = cid;
              prop_out->root_rank_prob[out_idx] = pr;
            } else if (pos == 1) {
              prop_out->step1_rank_tok[out_idx] = cid;
              prop_out->step1_rank_prob[out_idx] = pr;
            } else if (pos == 2) {
              prop_out->step2_rank_tok[out_idx] = cid;
              prop_out->step2_rank_prob[out_idx] = pr;
            } else {
              prop_out->step3_rank_tok[out_idx] = cid;
              prop_out->step3_rank_prob[out_idx] = pr;
            }
            ++out_idx;
          }
        }
      }
    }
    __syncthreads();
  }

  // 2) Parallel trilinear continuations for Rank-2 (`pos = 0..13`), Root Rank-3..11 (+ depth-3 for Rank-2..7),
  //    & Step-1 Rank-3..7 (unlocking wide `M = 32` single-read SpecTree verification!).
  //    Snapshots shared `s_branch_pred`/`s_branch_prob` into per-thread registers + unconditional CTA-wide `__syncthreads()`
  //    each iteration so `tid == 0` can never overwrite shared state while lagging warps check the previous condition.
  if (prop_out) {
    const int fork_lim = (n_draft - 1 < 14) ? (n_draft - 1) : 14;
    for (int f = 0; f < fork_lim; ++f) {
      if (tid == 0) s_branch_pred = prop_out->alt_tok[f];
      __syncthreads();
      const int32_t pred1 = s_branch_pred;
      if (pred1 >= 0) {
        eval_step_16warps(f + 1, pred1);
        if (tid == 0) {
          int32_t c1_tok = 0;
          float c1_prob = 0.0f;
          pick_greedy_best_and_prob(f + 1, c1_tok, c1_prob);
          prop_out->alt_cont1[f] = c1_tok;
          prop_out->alt_cont1_prob[f] = c1_prob;
          if (f == 0) {
            prop_out->root_rank_cont1[1] = c1_tok;
            prop_out->root_rank_cont1_prob[1] = c1_prob;
          } else if (f == 1) {
            prop_out->step1_rank_cont1[1] = c1_tok;
            prop_out->step1_rank_cont1_prob[1] = c1_prob;
          } else if (f == 2) {
            prop_out->step2_rank_cont1[1] = c1_tok;
            prop_out->step2_rank_cont1_prob[1] = c1_prob;
          }
          s_branch_pred = (f < 8 && (f + 2) < n_draft) ? c1_tok : -1;
          s_branch_prob = c1_prob;
        }
        __syncthreads();
        const int32_t pred2 = s_branch_pred;
        const float prob2 = s_branch_prob;
        if (pred2 >= 0 && prob2 > 0.03f) {
          eval_step_16warps(f + 2, pred2);
          if (tid == 0) {
            int32_t c2_tok = 0;
            float c2_prob = 0.0f;
            pick_greedy_best_and_prob(f + 2, c2_tok, c2_prob);
            prop_out->alt_cont2[f] = c2_tok;
            prop_out->alt_cont2_prob[f] = c2_prob;
            if (f == 0) {
              prop_out->root_rank_cont2[1] = c2_tok;
              prop_out->root_rank_cont2_prob[1] = c2_prob;
            }
          }
        }
      }
      __syncthreads();
    }

    if (n_draft >= 2) {
      for (int rk = 2; rk < 12; ++rk) {
        if (tid == 0) s_branch_pred = prop_out->root_rank_tok[rk];
        __syncthreads();
        const int32_t pred1 = s_branch_pred;
        if (pred1 >= 0) {
          eval_step_16warps(1, pred1);
          if (tid == 0) {
            int32_t rc1 = 0;
            float rp1 = 0.0f;
            pick_greedy_best_and_prob(1, rc1, rp1);
            prop_out->root_rank_cont1[rk] = rc1;
            prop_out->root_rank_cont1_prob[rk] = rp1;
            s_branch_pred = (rk < 8 && n_draft >= 3) ? rc1 : -1;
            s_branch_prob = rp1;
          }
          __syncthreads();
          const int32_t pred2 = s_branch_pred;
          const float prob2 = s_branch_prob;
          if (pred2 >= 0 && prob2 > 0.03f) {
            eval_step_16warps(2, pred2);
            if (tid == 0) {
              int32_t rc2 = 0;
              float rp2 = 0.0f;
              pick_greedy_best_and_prob(2, rc2, rp2);
              prop_out->root_rank_cont2[rk] = rc2;
              prop_out->root_rank_cont2_prob[rk] = rp2;
            }
          }
        }
        __syncthreads();
      }
    }

    if (n_draft >= 3) {
      for (int rk = 2; rk < DFlashProposal::kStep1TopK; ++rk) {
        if (tid == 0) s_branch_pred = prop_out->step1_rank_tok[rk];
        __syncthreads();
        const int32_t pred1 = s_branch_pred;
        if (pred1 >= 0) {
          eval_step_16warps(2, pred1);
          if (tid == 0) {
            int32_t sc1 = 0;
            float sp1 = 0.0f;
            pick_greedy_best_and_prob(2, sc1, sp1);
            prop_out->step1_rank_cont1[rk] = sc1;
            prop_out->step1_rank_cont1_prob[rk] = sp1;
          }
        }
        __syncthreads();
      }
    }
  }
}

// Lightweight DFlash-1 Top-K Calibrated Proposal Builder (`1` CTA, `< 3 us`!):
// Unlocks multi-branch Tree Speculation, Z_full-calibrated EV tree pruning, Top-16 grammar rescue, and
// zero-full-vocab-D2H lossless SpecInfer sampling at T > 0 for `z-lab/gemma-4-31B-it-DFlash`!
static __global__ void __launch_bounds__(32) k_dflash1_build_proposal(
    const float* __restrict__ cand_unary,      // [n_draft, top_k] (sorted descending)
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft]
    int n_vocab, int n_draft, int top_k,
    float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  if (threadIdx.x != 0) return;
  if (meta_ptr != nullptr) {
    temperature = meta_ptr->temperature;
    rng_seed = meta_ptr->rng_seed;
  }
  if (prop_out) {
    prop_out->n_draft = n_draft;
    for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
      prop_out->root_rank_tok[i] = -1;
      prop_out->root_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < 12; ++i) {
      prop_out->root_rank_cont1[i] = -1;
      prop_out->root_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < 8; ++i) {
      prop_out->root_rank_cont2[i] = -1;
      prop_out->root_rank_cont2_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
      prop_out->step1_rank_tok[i] = -1;
      prop_out->step1_rank_prob[i] = 0.0f;
      prop_out->step1_rank_cont1[i] = -1;
      prop_out->step1_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
      prop_out->step2_rank_tok[i] = -1;
      prop_out->step2_rank_prob[i] = 0.0f;
      prop_out->step2_rank_cont1[i] = -1;
      prop_out->step2_rank_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kStep3TopK; ++i) {
      prop_out->step3_rank_tok[i] = -1;
      prop_out->step3_rank_prob[i] = 0.0f;
    }
    for (int i = 0; i < 12; ++i) {
      prop_out->alt2_cont1[i] = -1;
      prop_out->alt2_cont1_prob[i] = 0.0f;
    }
    for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
      prop_out->toks[i] = 0;
      prop_out->probs[i] = 0.0f;
      prop_out->alt_tok[i] = -1;
      prop_out->alt_prob[i] = 0.0f;
      prop_out->alt_cont1[i] = -1;
      prop_out->alt_cont1_prob[i] = 0.0f;
      prop_out->alt_cont2[i] = -1;
      prop_out->alt_cont2_prob[i] = 0.0f;
      prop_out->alt2_tok[i] = -1;
      prop_out->alt2_prob[i] = 0.0f;
      prop_out->alt3_tok[i] = -1;
      prop_out->alt3_prob[i] = 0.0f;
    }
  }

  float qloc[kMaxSelTopK];
  for (int pos = 0; pos < n_draft; ++pos) {
    const size_t base = static_cast<size_t>(pos) * top_k;
    const float u0 = cand_unary[base];
    float esum = 0.0f;
    for (int k = 0; k < top_k; ++k) esum += __expf(cand_unary[base + k] - u0);
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    const float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;

    int chosen_k = 0;
    float chosen_cal_prob = p_best_cal;
    if (temperature > 0.0f) {
      const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
      const float mx = u0 * inv_t;
      double qsum = 0.0;
      for (int k = 0; k < top_k; ++k) {
        const float e = expf(cand_unary[base + k] * inv_t - mx);
        qloc[k] = e;
        qsum += static_cast<double>(e);
      }
      const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
      for (int k = 0; k < top_k; ++k) {
        const float qv = qloc[k] * inv_q;
        qloc[k] = qv;
        if (cand_probs_out) cand_probs_out[base + k] = qv;
      }
      double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
      int last_nz = 0;
      chosen_k = -1;
      for (int k = 0; k < top_k; ++k) {
        const float qv = qloc[k];
        if (qv > 0.0f) last_nz = k;
        r_u -= static_cast<double>(qv);
        if (r_u <= 0.0 && qv > 0.0f) {
          chosen_k = k;
          break;
        }
      }
      if (chosen_k < 0) chosen_k = last_nz;
      chosen_cal_prob = fmaxf(p_best_cal * __expf(cand_unary[base + chosen_k] - u0), fminf(mass, 0.85f * mass));
    }

    const int32_t raw_tok = cand_ids[base + chosen_k];
    const int32_t chosen_tok = (raw_tok >= 0 && raw_tok < n_vocab) ? raw_tok : 0;
    if (draft_tokens_out) draft_tokens_out[pos] = chosen_tok;

    if (prop_out) {
      prop_out->toks[pos] = chosen_tok;
      prop_out->probs[pos] = chosen_cal_prob;
      const int sec_k = (chosen_k == 0) ? ((top_k > 1) ? 1 : -1) : 0;
      if (sec_k >= 0) {
        const int32_t alt_id = cand_ids[base + sec_k];
        if (alt_id >= 0 && alt_id < n_vocab && alt_id != chosen_tok) {
          prop_out->alt_tok[pos] = alt_id;
          prop_out->alt_prob[pos] = p_best_cal * __expf(cand_unary[base + sec_k] - u0);
        }
      }
      if (pos <= 3) {
        const int lim = (pos == 0) ? ((top_k < DFlashProposal::kRootTopK) ? top_k : DFlashProposal::kRootTopK)
                      : (pos == 1) ? ((top_k < DFlashProposal::kStep1TopK) ? top_k : DFlashProposal::kStep1TopK)
                      : (pos == 2) ? ((top_k < DFlashProposal::kStep2TopK) ? top_k : DFlashProposal::kStep2TopK)
                                   : ((top_k < DFlashProposal::kStep3TopK) ? top_k : DFlashProposal::kStep3TopK);
        int out_idx = 0;
        for (int j = 0; j < top_k && out_idx < lim; ++j) {
          const int kk = (j == 0) ? chosen_k : ((j <= chosen_k) ? (j - 1) : j);
          const int32_t cid = cand_ids[base + kk];
          if (cid < 0 || cid >= n_vocab) continue;
          bool dup = false;
          for (int u = 0; u < out_idx; ++u) {
            const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                  : (pos == 1) ? prop_out->step1_rank_tok[u]
                                  : (pos == 2) ? prop_out->step2_rank_tok[u]
                                               : prop_out->step3_rank_tok[u];
            if (prev_id == cid) { dup = true; break; }
          }
          if (dup) continue;
          const float pr = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(cand_unary[base + kk] - u0));
          if (pos == 0) {
            prop_out->root_rank_tok[out_idx] = cid;
            prop_out->root_rank_prob[out_idx] = pr;
          } else if (pos == 1) {
            prop_out->step1_rank_tok[out_idx] = cid;
            prop_out->step1_rank_prob[out_idx] = pr;
          } else if (pos == 2) {
            prop_out->step2_rank_tok[out_idx] = cid;
            prop_out->step2_rank_prob[out_idx] = pr;
          } else {
            prop_out->step3_rank_tok[out_idx] = cid;
            prop_out->step3_rank_prob[out_idx] = pr;
          }
          ++out_idx;
        }
      }
    }
  }
}

struct alignas(16) DFlashBatchSelDesc {
  int32_t draft_offset = 0;
  int32_t n_draft = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
};

// Single contiguous pinned->device metadata block for `propose_batch` (replaces 10 pageable H2D syncs with 1 async copy!).
struct alignas(16) DFlashBatchMeta {
  int32_t pos[engine::kMaxBatchTokens];
  int32_t attn_pos[engine::kMaxBatchTokens];
  int32_t slots_swa[engine::kMaxBatchTokens];
  int32_t slots_glob[engine::kMaxBatchTokens];
  uint32_t bidir_mask[engine::kMaxBatchTokens];
  int32_t tok_seq[engine::kMaxBatchTokens];
  int32_t tok_start[engine::kMaxBatchTokens];
  int32_t draft_rows[engine::kMaxBatchTokens];
  kern::gpu::BatchSeqDesc seqs_swa[engine::kMaxBatchSlots];
  kern::gpu::BatchSeqDesc seqs_glob[engine::kMaxBatchSlots];
  DFlashBatchSelDesc sel_descs[engine::kMaxBatchSlots];
};

// Single contiguous pinned->device metadata block for `ingest_batch_chunk_internal` (1 async copy, 0 pageable syncs!).
struct alignas(16) DFlashIngestMeta {
  int32_t row_idx[engine::kPrefillChunkSize];
  int32_t pos[engine::kPrefillChunkSize];
  int32_t sid[engine::kPrefillChunkSize];
};

static __global__ void __launch_bounds__(512) k_dflash2_selector_parallel_batch(
    const DFlashBatchSelDesc* __restrict__ descs,
    const float* __restrict__ cand_unary_all,   // [N_tot, top_k]
    const int32_t* __restrict__ cand_ids_all,   // [N_tot, top_k]
    const float* __restrict__ row_mass_all,     // [N_tot]
    const float* __restrict__ sel_hidden_all,   // [N_tot, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int rank, int top_k,
    int32_t* __restrict__ draft_tokens_all,     // [N_tot]
    float* __restrict__ cand_probs_all,         // [N_tot, top_k] (optional)
    DFlashProposal* __restrict__ prop_all) {    // [C] (optional)
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_branch_pred;

  const int seq = static_cast<int>(blockIdx.x);
  const DFlashBatchSelDesc desc = descs[seq];
  const int n_draft = desc.n_draft;
  if (n_draft <= 0) return;

  const float* cand_unary = cand_unary_all + static_cast<size_t>(desc.draft_offset) * top_k;
  const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(desc.draft_offset) * top_k;
  const float* row_mass = row_mass_all ? (row_mass_all + desc.draft_offset) : nullptr;
  const float* sel_hidden = sel_hidden_all + static_cast<size_t>(desc.draft_offset) * rank;
  int32_t* draft_tokens_out = draft_tokens_all + desc.draft_offset;
  float* cand_probs_out = cand_probs_all ? (cand_probs_all + static_cast<size_t>(desc.draft_offset) * top_k) : nullptr;
  DFlashProposal* prop_out = prop_all ? (prop_all + seq) : nullptr;
  const int32_t root_token = desc.root_token;
  const float temperature = desc.temperature;
  const uint64_t rng_seed = desc.rng_seed;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    s_pred = (root_token >= 0 && root_token < n_vocab) ? root_token : 0;
    if (prop_out) {
      prop_out->n_draft = n_draft;
      for (int i = 0; i < DFlashProposal::kRootTopK; ++i) { prop_out->root_rank_tok[i] = -1; prop_out->root_rank_prob[i] = 0.0f; }
      for (int i = 0; i < 12; ++i) { prop_out->root_rank_cont1[i] = -1; prop_out->root_rank_cont1_prob[i] = 0.0f; }
      for (int i = 0; i < 8; ++i) { prop_out->root_rank_cont2[i] = -1; prop_out->root_rank_cont2_prob[i] = 0.0f; }
      for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
        prop_out->step1_rank_tok[i] = -1; prop_out->step1_rank_prob[i] = 0.0f;
        prop_out->step1_rank_cont1[i] = -1; prop_out->step1_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
        prop_out->step2_rank_tok[i] = -1; prop_out->step2_rank_prob[i] = 0.0f;
        prop_out->step2_rank_cont1[i] = -1; prop_out->step2_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep3TopK; ++i) { prop_out->step3_rank_tok[i] = -1; prop_out->step3_rank_prob[i] = 0.0f; }
      for (int i = 0; i < 12; ++i) { prop_out->alt2_cont1[i] = -1; prop_out->alt2_cont1_prob[i] = 0.0f; }
      for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
        prop_out->toks[i] = 0; prop_out->probs[i] = 0.0f;
        prop_out->alt_tok[i] = -1; prop_out->alt_prob[i] = 0.0f;
        prop_out->alt_cont1[i] = -1; prop_out->alt_cont1_prob[i] = 0.0f;
        prop_out->alt_cont2[i] = -1; prop_out->alt_cont2_prob[i] = 0.0f;
        prop_out->alt2_tok[i] = -1; prop_out->alt2_prob[i] = 0.0f;
        prop_out->alt3_tok[i] = -1; prop_out->alt3_prob[i] = 0.0f;
      }
    }
  }
  __syncthreads();

  auto eval_step_16warps = [&](int pos, int32_t pred_tok) {
    const int32_t pred = (pred_tok >= 0 && pred_tok < n_vocab) ? pred_tok : 0;
    if (tid < rank) {
      s_ph[tid] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, pred, tid) *
                  sel_hidden[static_cast<size_t>(pos) * rank + tid];
    }
    __syncthreads();
    for (int k = warp; k < top_k; k += 16) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(pos) * top_k + k];
      const float u_val = cand_unary[static_cast<size_t>(pos) * top_k + k];
      const int32_t cid = (raw_cid >= 0 && raw_cid < n_vocab) ? raw_cid : 0;
      float acc = 0.0f;
      if (succ_split_q8 && rank == 256) {
        const uint8_t* srow = succ_cb + static_cast<size_t>(cid) * 272;
        const int r0 = lane * 8;
        const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
        const float d_s = vx::quant::fitq::f16_to_f32(
            reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
        const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
        const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
        const float dot8 =
            ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
            ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
            ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
            ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
            ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
            ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
            ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
            ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
        acc = dot8 * d_s;
      } else {
        for (int r = lane; r < rank; r += 32) {
          acc = __fmaf_rn(s_ph[r], dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, cid, r), acc);
        }
      }
      acc = kern::gpu::warp_reduce_sum(acc);
      if (lane == 0) s_scores[k] = u_val + acc;
    }
    __syncthreads();
  };

  auto pick_greedy_best_and_prob = [&](int pos, int32_t& out_tok, float& out_prob) {
    int best_k = 0;
    float best_s = s_scores[0];
    for (int k = 1; k < top_k; ++k) {
      if (s_scores[k] > best_s) { best_s = s_scores[k]; best_k = k; }
    }
    float esum = 0.0f, max_u = -1e38f;
    for (int k = 0; k < top_k; ++k) {
      esum += __expf(s_scores[k] - best_s);
      const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
      if (uv > max_u) max_u = uv;
    }
    float eu = 0.0f;
    for (int k = 0; k < top_k; ++k) eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    float p1 = (esum > 0.0f) ? (mass / esum) : 0.0f;
    if (eu > 0.0f) p1 = fminf(p1, fminf(mass, (mass / eu) * 1.35f));
    const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + best_k];
    out_tok = (cid >= 0 && cid < n_vocab) ? cid : 0;
    out_prob = p1;
  };

  for (int pos = 0; pos < n_draft; ++pos) {
    eval_step_16warps(pos, s_pred);
    if (tid == 0) {
      int best_g_k = 0;
      float best_g_s = s_scores[0];
      for (int k = 1; k < top_k; ++k) {
        if (s_scores[k] > best_g_s) { best_g_s = s_scores[k]; best_g_k = k; }
      }
      float esum = 0.0f, max_u = -1e38f;
      for (int k = 0; k < top_k; ++k) {
        esum += __expf(s_scores[k] - best_g_s);
        const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
        if (uv > max_u) max_u = uv;
      }
      float eu = 0.0f;
      for (int k = 0; k < top_k; ++k) eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
      const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
      float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;
      if (eu > 0.0f) p_best_cal = fminf(p_best_cal, fminf(mass, (mass / eu) * 1.35f));

      int chosen_k = best_g_k;
      float chosen_cal_prob = p_best_cal;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          s_qloc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k] * inv_q;
          s_qloc[k] = qv;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(pos) * top_k + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) { chosen_k = k; break; }
        }
        if (chosen_k < 0) chosen_k = last_nz;
        chosen_cal_prob = fmaxf(p_best_cal * __expf(s_scores[chosen_k] - best_g_s), fminf(mass, 0.85f * mass));
      }

      const int32_t next_pred = cand_ids[static_cast<size_t>(pos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      draft_tokens_out[pos] = s_pred;
      if (prop_out) {
        prop_out->toks[pos] = s_pred;
        prop_out->probs[pos] = chosen_cal_prob;
        int sec_k = -1;
        float sec_s = -1e38f;
        for (int k = 0; k < top_k; ++k) {
          if (k == chosen_k) continue;
          if (s_scores[k] > sec_s) { sec_s = s_scores[k]; sec_k = k; }
        }
        if (sec_k >= 0) {
          const int32_t alt_id = cand_ids[static_cast<size_t>(pos) * top_k + sec_k];
          if (alt_id >= 0 && alt_id < n_vocab && alt_id != s_pred) {
            prop_out->alt_tok[pos] = alt_id;
            prop_out->alt_prob[pos] = p_best_cal * __expf(sec_s - best_g_s);
          }
        }
        if (pos == 0) {
          int ord[kMaxSelTopK];
          ord[0] = chosen_k;
          int n_ord = 1;
          for (int k = 0; k < top_k; ++k) {
            if (k == chosen_k) continue;
            int ins = n_ord;
            while (ins > 1 && s_scores[k] > s_scores[ord[ins - 1]]) { ord[ins] = ord[ins - 1]; --ins; }
            ord[ins] = k; ++n_ord;
          }
          const int lim = (n_ord < DFlashProposal::kRootTopK) ? n_ord : DFlashProposal::kRootTopK;
          int out_idx = 0;
          for (int j = 0; j < n_ord && out_idx < lim; ++j) {
            const int kk = ord[j];
            const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + kk];
            if (cid < 0 || cid >= n_vocab) continue;
            bool dup = false;
            for (int u = 0; u < out_idx; ++u) if (prop_out->root_rank_tok[u] == cid) { dup = true; break; }
            if (dup) continue;
            prop_out->root_rank_tok[out_idx] = cid;
            prop_out->root_rank_prob[out_idx] = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(s_scores[kk] - best_g_s));
            ++out_idx;
          }
        }
      }
    }
    __syncthreads();
  }
  if (prop_out) {
    const int fork_lim = (n_draft - 1 < 4) ? (n_draft - 1) : 4;
    for (int f = 0; f < fork_lim; ++f) {
      if (tid == 0) s_branch_pred = prop_out->alt_tok[f];
      __syncthreads();
      const int32_t pred1 = s_branch_pred;
      if (pred1 >= 0) {
        eval_step_16warps(f + 1, pred1);
        if (tid == 0) {
          int32_t c1_tok = 0;
          float c1_prob = 0.0f;
          pick_greedy_best_and_prob(f + 1, c1_tok, c1_prob);
          prop_out->alt_cont1[f] = c1_tok;
          prop_out->alt_cont1_prob[f] = c1_prob;
        }
      }
      __syncthreads();
    }
  }
}

static __global__ void __launch_bounds__(256) k_ctx_kv_prep_and_cache_write_batch(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int M, int n_head_kv, int head_dim,
    float rope_base, float rms_eps,
    bool is_sliding, int ring_or_cap, int kv_slot_stride,
    const int32_t* __restrict__ d_pos_list,
    const int32_t* __restrict__ d_slot_id_list,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache) {
  __shared__ float k_smem[8][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head_kv;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = d_pos_list[m];
    const int sid = d_slot_id_list[m];
    const int local_slot = is_sliding ? df_ring_wrap(pos, ring_or_cap) : pos;
    const int phys_slot = sid * kv_slot_stride + local_slot;
    const size_t elem_off = (static_cast<size_t>(phys_slot) * n_head_kv + hkv) * head_dim;

    const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    __half* kh_dst = k_cache + elem_off;
    __half* vh_dst = v_cache + elem_off;

    const int n_per_lane = head_dim >> 5;
    float sq = 0.0f;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      const float kv = kh_in[d];
      k_smem[warp][d] = kv;
      sq += kv * kv;
      vh_dst[d] = __float2half_rn(vh_in[d]);
    }
    if (k_norm_w != nullptr) {
      sq = kern::gpu::warp_reduce_sum(sq);
      const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        k_smem[warp][d] *= (inv_rms * k_norm_w[d]);
      }
    }
    __syncwarp();

    const int half_dim = head_dim >> 1;
    const float neg_log2_base = -log2f(rope_base) / static_cast<float>(head_dim);
    for (int pair = lane; pair < half_dim; pair += 32) {
      const float freq = exp2f(neg_log2_base * static_cast<float>(2 * pair));
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      const float x0 = k_smem[warp][pair];
      const float x1 = k_smem[warp][pair + half_dim];
      k_smem[warp][pair] = x0 * c - x1 * s;
      k_smem[warp][pair + half_dim] = x1 * c + x0 * s;
    }
    __syncwarp();

    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      kh_dst[d] = __float2half_rn(k_smem[warp][d]);
    }
  }
}

static __global__ void __launch_bounds__(256) k_ctx_kv_prep_and_cache_write(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int M, int n_head_kv, int head_dim,
    float rope_base, float rms_eps,
    bool is_sliding, int kv_cap_tokens, int start_pos,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache) {
  __shared__ float k_smem[8][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head_kv;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = start_pos + m;
    const int slot = is_sliding ? df_ring_wrap(pos, kv_cap_tokens) : pos;
    const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * head_dim;

    const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    __half* kh_dst = k_cache + elem_off;
    __half* vh_dst = v_cache + elem_off;

    const int n_per_lane = head_dim >> 5;
    float sq = 0.0f;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      const float kv = kh_in[d];
      k_smem[warp][d] = kv;
      sq += kv * kv;
      vh_dst[d] = __float2half_rn(vh_in[d]);
    }
    if (k_norm_w != nullptr) {
      sq = kern::gpu::warp_reduce_sum(sq);
      const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        k_smem[warp][d] *= (inv_rms * k_norm_w[d]);
      }
    }
    __syncwarp();

    const int half_dim = head_dim >> 1;
    const float neg_log2_base = -log2f(rope_base) / static_cast<float>(head_dim);
    for (int pair = lane; pair < half_dim; pair += 32) {
      const float freq = exp2f(neg_log2_base * static_cast<float>(2 * pair));
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      const float x0 = k_smem[warp][pair];
      const float x1 = k_smem[warp][pair + half_dim];
      k_smem[warp][pair] = x0 * c - x1 * s;
      k_smem[warp][pair + half_dim] = x1 * c + x0 * s;
    }
    __syncwarp();

    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      kh_dst[d] = __float2half_rn(k_smem[warp][d]);
    }
  }
}

}  // namespace

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  return arch != nullptr && (arch->s == "dflash" || arch->s == "dflash2");
}

bool is_dflash_safetensors_dir(const std::filesystem::path& path) {
  if (axd::fitq::is_fitq2_path(path)) return false;
  std::filesystem::path cfg_p;
  std::vector<std::filesystem::path> shards;
  if (!resolve_df_sf_paths(path, cfg_p, shards)) return false;
  try {
    std::ifstream f(cfg_p, std::ios::binary);
    if (!f) return false;
    const nlohmann::json j = nlohmann::json::parse(f);
    if (!j.is_object()) return false;
    if (j.contains("dflash_config") && j["dflash_config"].is_object() &&
        (j["dflash_config"].contains("target_layer_ids") || j["dflash_config"].contains("target_layers"))) {
      return true;
    }
    if (j.contains("architectures") && j["architectures"].is_array()) {
      for (const auto& a : j["architectures"]) {
        if (a.is_string() && a.get<std::string>().find("DFlash") != std::string::npos) return true;
      }
    }
  } catch (...) {
  }
  return false;
}

bool is_dflash_fitq2_dir(const std::filesystem::path& path) {
  return axd::fitq::is_fitq2_drafter_path(path);
}

DFlashSpec parse_dflash_fitq2_spec(const std::filesystem::path& path) {
  std::error_code ec;
  const std::filesystem::path dir =
      (std::filesystem::is_directory(path, ec) && !ec) ? path : path.parent_path();
  const std::filesystem::path cfg_p = dir / "config.json";
  if (std::filesystem::is_regular_file(cfg_p, ec) && !ec) {
    return parse_df_sf_spec_file(cfg_p);
  }
  const auto fm = vx::fitq2::Fitq2Model::open(path);
  const std::string& raw = !fm.meta_drafter_json().empty() ? fm.meta_drafter_json() : fm.meta_model_json();
  if (raw.empty()) {
    vx::fail("DFlash FITQ 2.0: '{}' missing config.json and meta.drafter", vx::platform::path_to_utf8(path));
  }
  const nlohmann::json j = nlohmann::json::parse(raw);
  std::string name = vx::platform::path_to_utf8(fm.folder().filename());
  if (name.empty()) name = "dflash-fitq2";
  return parse_df_spec_json(j, name);
}

uint64_t estimate_dflash_fitq2_vram_bytes(const std::filesystem::path& path, int max_context, int max_slots) {
  const auto s = parse_dflash_fitq2_spec(path);
  const auto fm = vx::fitq2::Fitq2Model::open(path);
  uint64_t weight_b = 0;
  for (const auto& sh : fm.shards()) weight_b += sh.bytes;
  weight_b += 8ull * 1024 * 1024;  // FP32 norm/s_row & A8 scratch cushion
  return estimate_dflash_vram_from_spec(s, weight_b, max_context, max_slots);
}

DFlashSpec parse_dflash_safetensors_spec(const std::filesystem::path& path) {
  std::filesystem::path cfg_p;
  std::vector<std::filesystem::path> shards;
  if (!resolve_df_sf_paths(path, cfg_p, shards)) {
    vx::fail("DFlash SafeTensors: '{}' does not contain config.json + model.safetensors",
             vx::platform::path_to_utf8(path));
  }
  return parse_df_sf_spec_file(cfg_p);
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, int max_slots) {
  const auto s = parse_dflash_spec(mf);
  uint64_t weight_b = 0;
  for (const auto* ti : mf.tensors()) {
    // 1D norms & conv_base tensors are promoted to FP32 on device by df_upload_f32_tensor.
    const bool promoted_f32 =
        ti->name.ends_with("norm.weight") || ti->name.ends_with("conv_base.weight");
    const uint64_t dev_bytes =
        promoted_f32 ? std::max<uint64_t>(ti->nbytes, ti->n_elems * sizeof(float)) : ti->nbytes;
    weight_b += dev_bytes + 64;
  }
  return estimate_dflash_vram_from_spec(s, weight_b, max_context, max_slots);
}

uint64_t estimate_dflash_safetensors_vram_bytes(const std::filesystem::path& path, int max_context, int max_slots) {
  std::filesystem::path cfg_p;
  std::vector<std::filesystem::path> shards;
  if (!resolve_df_sf_paths(path, cfg_p, shards)) {
    vx::fail("DFlash SafeTensors: '{}' does not contain config.json + model.safetensors",
             vx::platform::path_to_utf8(path));
  }
  const auto s = parse_df_sf_spec_file(cfg_p);
  uint64_t weight_b = 0;
  std::error_code ec;
  for (const auto& sp : shards) {
    const uint64_t sz = std::filesystem::file_size(sp, ec);
    if (!ec) weight_b += sz;
  }
  weight_b += 4ull * 1024 * 1024;  // FP32 norm promotion & 64B padding cushion
  return estimate_dflash_vram_from_spec(s, weight_b, max_context, max_slots);
}

struct DFlashDrafter::Impl {
  struct LayerGpu {
    bool is_sliding = false;
    bool is_causal = true;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;

    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;

    DeviceWeight2D wq;
    DeviceWeight2D wkv;       // Concatenated `[wk; wv]` in FITQ-SP (`0` extra VRAM!)
    DeviceWeight2D wk;        // Non-FITQ fallback
    DeviceWeight2D wv;        // Non-FITQ fallback
    DeviceWeight2D wo;
    DeviceWeight2D w_gate_up; // Concatenated `[ffn_gate; ffn_up]` in FITQ-SP (`0` extra VRAM!)
    DeviceWeight2D ffn_gate;  // Non-FITQ fallback
    DeviceWeight2D ffn_up;    // Non-FITQ fallback
    DeviceWeight2D ffn_down;

    // Optional DFlash-2 `GroupedDynamicCausalConv`
    bool has_attn_conv = false;
    float* d_attn_conv_base = nullptr;      // [2 * kernel_size * n_embd]
    DeviceWeight2D w_attn_conv_proj;        // [2 * kernel_size * groups, n_embd]
    bool has_ffn_conv = false;
    float* d_ffn_conv_base = nullptr;       // [2 * kernel_size * n_embd]
    DeviceWeight2D w_ffn_conv_proj;         // [2 * kernel_size * groups, n_embd]

    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
  };

  DFlashSpec spec;
  engine::HybridDenseEngine& target;
  int device = 0;
  int tp_rank = 0;
  int max_context = 4096;
  int max_slots = 1;
  int committed_len = 0;
  int max_committed_since_reset = 0;
  int min_valid_pos = 0;
  int max_written_end_since_reset = 0;
  std::vector<int> slot_committed;
  std::vector<int> slot_max_committed;
  std::vector<int> slot_min_valid_pos;
  std::vector<int> slot_max_written_end;  // Exclusive max KV position written per slot (incl. rejected proposals!)

  void note_slot_ingest_gap(int slot_id, int start_pos) {
    const size_t sid = static_cast<size_t>(slot_id);
    if (start_pos > slot_committed[sid]) {
      slot_min_valid_pos[sid] = std::max(slot_min_valid_pos[sid], start_pos);
      if (slot_id == 0) min_valid_pos = slot_min_valid_pos[0];
    }
  }
  int proposal_top_k_val = 16;
  int ingest_cap = kIngestChunk;
  int min_swa_ring_cap = 0;
  int max_draft_q = engine::kMaxSpecWindow;
  int df_logit_row_cap = engine::kMaxSpecWindow;
  int uniform_swa_ring_cap = 0;
  int uniform_swa_slot_stride = 0;
  int uniform_glob_slot_stride = 0;
  float eff_embd_scale = 1.0f;
  bool use_wmma_fp16 = false;
  bool fitq_uses_wmma = false;
  bool async_ingest_pending = false;

  double total_ms = 0.0;
  double last_prop_ms = 0.0;
  uint64_t calls = 0;
  uint64_t reset_gen = 0;

  cudaStream_t stream = nullptr;

  DeviceWeight2D w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<LayerGpu> layers;

  // Optional DFlash-2 `CandidateSelector`
  bool has_selector = false;
  DeviceWeight2D w_sel_hidden;  // [selector_rank, n_embd] (FITQ-SP)
  DeviceWeight2D w_sel_pred;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)
  DeviceWeight2D w_sel_succ;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)

  float* d_mask_embd = nullptr;
  float* h_root_embd_pin = nullptr;

  // Scratch workspace
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_conv_tmp = nullptr;     // [kMaxSpecWindow, n_embd]
  float* d_conv_dyn = nullptr;     // [kMaxSpecWindow, conv_proj_dim]
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_logits = nullptr;
  kern::gpu::GpuSpecSamplerState gpu_sampler{};
  bool gpu_sampler_ready = false;
  int32_t* d_argmax = nullptr;
  float* d_lm_part_val = nullptr;
  int32_t* d_lm_part_idx = nullptr;
  int32_t* d_row_idx = nullptr;
  int32_t* d_positions = nullptr;
  int32_t* d_attn_positions = nullptr;
  int32_t* d_slots_swa = nullptr;
  uint32_t* d_bidir_mask = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  float* d_x_rot = nullptr;
  __half* d_x_rot_f16 = nullptr;
  bool any_xq_v22 = false;
  bool need_xq_fp32_fallback = false;
  void* d_w_unpack_scratch = nullptr;
  size_t unpack_scratch_bytes = 0;

  // Optional FITQ 1.0 (`.fitq`) shared LM head activation scratch (< 1.1 MiB)
  int8_t* d_fitq1_i8 = nullptr;
  float* d_fitq1_scale = nullptr;
  int32_t* d_fitq1_sum = nullptr;
  float* d_fitq1_rot_tmp = nullptr;

  // Optional FITQ 2.0 drafter / shared LM head Block-128 A8 activation scratch + shared sign table
  int8_t* d_fitq2_i8 = nullptr;
  float* d_fitq2_scale = nullptr;
  int32_t* d_fitq2_sum = nullptr;
  float* d_fitq2_wsum = nullptr;
  float* d_fitq2_rot_tmp = nullptr;
  float* d_fitq2_out_tmp = nullptr;
  std::unordered_map<std::string, uint32_t*> fitq2_sign_cache;

  // DFlash-2 `CandidateSelector` scratch
  float* d_topk_s1_val = nullptr;   // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  int32_t* d_topk_s1_idx = nullptr; // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  float* d_topk_s1_lse = nullptr;   // [kMaxSpecWindow * kTopKChunks]
  float* d_cand_unary = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  int32_t* d_cand_ids = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_row_mass = nullptr;      // [kMaxSpecWindow]
  float* d_cand_probs = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_sel_hidden = nullptr;    // [kMaxSpecWindow * selector_rank]
  DFlashProposal* d_proposal = nullptr;
  DFlashProposal* h_proposal_pin = nullptr;
  int32_t* h_cand_ids_pin = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* h_cand_unary_pin = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* h_row_mass_pin = nullptr;      // [kMaxSpecWindow]
  float* h_cand_probs_pin = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_dd_compat = nullptr;         // [DFlashDdTreeCandidates::kMaxDepth * kParentStride * kMaxTopK]
  float* h_dd_compat_pin = nullptr;     // [DFlashDdTreeCandidates::kMaxDepth * kParentStride * kMaxTopK]
  int32_t* h_argmax_pin = nullptr;      // [max_draft_q]

  // Multi-slot batched DFlash-2 device/pinned staging (allocated when max_slots > 1)
  float* h_batch_roots_pin = nullptr;           // [max_slots * n_embd]
  float* d_batch_roots = nullptr;               // [max_slots * n_embd]
  DFlashBatchMeta* h_batch_meta_pin = nullptr;
  DFlashBatchMeta* d_batch_meta = nullptr;
  DFlashIngestMeta* h_ingest_meta_pin = nullptr;
  DFlashIngestMeta* d_ingest_meta = nullptr;
  int32_t* d_batch_pos = nullptr;               // Alias into d_batch_meta
  int32_t* d_batch_attn_pos = nullptr;          // Alias into d_batch_meta
  int32_t* d_batch_slots_swa = nullptr;         // Alias into d_batch_meta
  int32_t* d_batch_slots_glob = nullptr;        // Alias into d_batch_meta
  uint32_t* d_batch_bidir_mask = nullptr;       // Alias into d_batch_meta
  int32_t* d_batch_tok_seq = nullptr;           // Alias into d_batch_meta
  int32_t* d_batch_tok_start = nullptr;         // Alias into d_batch_meta
  int32_t* d_batch_draft_rows = nullptr;        // Alias into d_batch_meta
  int32_t* d_batch_ingest_pos = nullptr;        // Alias into d_ingest_meta
  int32_t* d_batch_ingest_sid = nullptr;        // Alias into d_ingest_meta
  kern::gpu::BatchSeqDesc* d_batch_seqs_swa = nullptr;   // Alias into d_batch_meta
  kern::gpu::BatchSeqDesc* d_batch_seqs_glob = nullptr;  // Alias into d_batch_meta
  DFlashBatchSelDesc* d_batch_sel_descs = nullptr;       // Alias into d_batch_meta
  DFlashProposal* d_proposal_batch = nullptr;            // [max_slots]
  DFlashProposal* h_proposal_batch_pin = nullptr;        // [max_slots]

  // Optional Hybrid Core-Exact + Tail-SVD Shortlist Draft LM-Head (`DS86SVD2`, ~93 MiB VRAM, 100% Lossless!)
  struct SvdDraftHead {
    bool valid = false;
    int vocab = 0;
    int padded_tail = 0;
    int tail_len = 0;
    int k = 0;
    int rank = 0;
    int core_vocab = 0;
    int spec_start = 0;
    int spec_len = 0;
    int max_rows = 0;
    uint8_t* d_vt_u8 = nullptr;
    uint16_t* d_vt_srow = nullptr;
    uint8_t* d_u_u8 = nullptr;
    uint16_t* d_u_srow = nullptr;
    float* d_z_f32 = nullptr;
    int8_t* d_z_i8 = nullptr;
    float* d_z_scale = nullptr;
    int32_t* d_z_sum = nullptr;
    int32_t* d_cand_ids = nullptr;
    float* d_cand_logits = nullptr;
    float* d_core_part = nullptr;
    float* d_spec_part = nullptr;
  } svd_head;

  // Optional TP=2 Sharded Draft LM-Head (reuses GPU1's existing `head_shard[1]` VRAM, 100% lossless!)
  struct Tp2ShardedHead {
    bool valid = false;
    int dev1 = -1;
    int v1_off = 0;
    int n_vocab0 = 0;
    int n_vocab1 = 0;
    cudaStream_t r1_stream = nullptr;
    cudaEvent_t ev_x_ready = nullptr;
    cudaEvent_t ev_r1_done = nullptr;
    // GPU0 scratch
    float* r0_val = nullptr;
    int32_t* r0_idx = nullptr;
    float* r0_lse = nullptr;
    float* r0_recv_val = nullptr;
    int32_t* r0_recv_idx = nullptr;
    float* r0_recv_lse = nullptr;
    // GPU1 scratch
    __half* r1_x_f16 = nullptr;
    float* r1_logits = nullptr;
    float* r1_s1_val = nullptr;
    int32_t* r1_s1_idx = nullptr;
    float* r1_s1_lse = nullptr;
    float* r1_val = nullptr;
    int32_t* r1_idx = nullptr;
    float* r1_lse = nullptr;
  } tp2_head;

  // Optional TP=2 Sharded DFlash-2 5L FFN (splits gate/up/down 50/50 across GPU0+GPU1, frees ~514 MiB on GPU0!)
  struct Tp2ShardedFfn {
    bool valid = false;
    bool use_f16_reduce = true;
    int dev1 = -1;
    int half_ff = 0;
    cudaStream_t r1_stream = nullptr;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_out = nullptr;
    // GPU0 scratch (keeps `d_x_rot_f16` immutable while GPU1 reads it via P2P!)
    __half* r0_glu_f16 = nullptr;
    __half* r0_recv_f16 = nullptr;
    float* r0_recv_f32 = nullptr;
    // GPU1 weights & scratch
    std::vector<DeviceWeight2D> r1_w_gate_up;
    std::vector<DeviceWeight2D> r1_ffn_down;
    __half* r1_x_f16 = nullptr;
    float* r1_gate_buf = nullptr;
    float* r1_up_buf = nullptr;
    __half* r1_glu_f16 = nullptr;
    float* r1_proj_tmp = nullptr;
    __half* r1_proj_f16 = nullptr;
  } tp2_ffn;

  // CUDA Graph step metadata & pinned staging for zero-overhead async propose_block & ingest_indexed_taps
  DFlashStepMeta* h_step_meta_pin = nullptr;
  DFlashStepMeta* d_step_meta = nullptr;
  int32_t* h_row_idx_pin = nullptr;
  cudaEvent_t ev_row_idx_done = nullptr;
  bool row_idx_event_pending = false;
  bool cuda_graph_disabled = false;
  bool profile_dflash = false;
  bool profile_dflash_printed = false;
  int batch_prof_printed_mask = 0;
  std::vector<DFlashGraphEntry> propose_graphs;
  std::vector<DFlashBatchGraphEntry> propose_batch_graphs;

  void clear_propose_graphs() {
    for (auto& g : propose_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
    propose_graphs.clear();
    for (auto& g : propose_batch_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
    propose_batch_graphs.clear();
  }

  Impl(const vx::gguf::ModelFiles& mf,
       engine::HybridDenseEngine& tgt,
       int dev,
       int rank_arg,
       int max_ctx,
       int slots_arg,
       const std::string& svd_head_path)
      : spec(parse_dflash_spec(mf)),
        target(tgt),
        device(dev),
        tp_rank(rank_arg),
        max_context(max_ctx),
        max_slots(std::clamp(slots_arg, 1, engine::kMaxBatchSlots)) {
    slot_committed.assign(static_cast<size_t>(max_slots), 0);
    slot_max_committed.assign(static_cast<size_t>(max_slots), 0);
    slot_min_valid_pos.assign(static_cast<size_t>(max_slots), 0);
    slot_max_written_end.assign(static_cast<size_t>(max_slots), 0);
    try {
      init(mf, svd_head_path);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  Impl(const std::filesystem::path& sf_path,
       engine::HybridDenseEngine& tgt,
       int dev,
       int rank_arg,
       int max_ctx,
       int slots_arg,
       const std::string& svd_head_path)
      : spec(is_dflash_fitq2_dir(sf_path) ? parse_dflash_fitq2_spec(sf_path)
                                          : parse_dflash_safetensors_spec(sf_path)),
        target(tgt),
        device(dev),
        tp_rank(rank_arg),
        max_context(max_ctx),
        max_slots(std::clamp(slots_arg, 1, engine::kMaxBatchSlots)) {
    slot_committed.assign(static_cast<size_t>(max_slots), 0);
    slot_max_committed.assign(static_cast<size_t>(max_slots), 0);
    slot_min_valid_pos.assign(static_cast<size_t>(max_slots), 0);
    slot_max_written_end.assign(static_cast<size_t>(max_slots), 0);
    try {
      if (is_dflash_fitq2_dir(sf_path)) {
        init_fitq2(sf_path, svd_head_path);
      } else {
        init_safetensors(sf_path, svd_head_path);
      }
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init_common_setup() {
    if (!target.supports_dflash()) {
      vx::fail(
          "DFlashDrafter: target engine backend does not support DFlash target-layer taps "
          "(multi-GPU Pipeline Parallelism is incompatible with DFlash; use single-GPU, "
          "2-GPU --parallel tp with Full-VRAM .fitq, or Pure AR without --drafter)");
    }
    const int expected_dev = target.tp_device(tp_rank);
    if (expected_dev >= 0 && device != expected_dev) {
      vx::fail("DFlashDrafter: drafter device {} != target rank {} device {}", device, tp_rank, expected_dev);
    }
    const auto init_head = target.shared_output_head_rank(tp_rank);
    if (!init_head.d_weight || init_head.n_vocab != target.spec().n_vocab) {
      vx::fail("DFlashDrafter: target rank {} does not expose a full shared LM head ({} != {})",
               tp_rank, init_head.n_vocab, target.spec().n_vocab);
    }
    if (spec.n_embd != target.spec().n_embd) {
      vx::fail("DFlash n_embd ({}) != target n_embd ({})", spec.n_embd, target.spec().n_embd);
    }
    if (spec.head_dim > 256 || (spec.head_dim % 32) != 0) {
      vx::fail("DFlash head_dim {} unsupported (expected multiple of 32 <= 256)", spec.head_dim);
    }
    if (spec.mask_token_id < 0) {
      spec.mask_token_id = infer_default_mask_token_id(target.spec());
    }
    if (spec.mask_token_id < 0 || spec.mask_token_id >= target.spec().n_vocab) {
      vx::fail("DFlashDrafter: mask_token_id {} out of target vocab range [0, {})",
               spec.mask_token_id, target.spec().n_vocab);
    }

    AXD_DF_CK(cudaSetDevice(device));
    AXD_DF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    fitq_uses_wmma = kern::gpu::device_prefers_wmma_fp16();
    use_wmma_fp16 = fitq_uses_wmma;

    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;
    if (const char* env_sc = std::getenv("AXD_DFLASH_EMBD_SCALE"); env_sc && env_sc[0] != '\0') {
      if (std::strcmp(env_sc, "target") == 0) {
        eff_embd_scale = target.spec().embd_scale;
      } else {
        eff_embd_scale = std::strtof(env_sc, nullptr);
      }
    }
  }

  void alloc_layer_kv_caches(LayerGpu& lg) {
    const size_t kv_bytes =
        static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(max_slots) * spec.kv_dim() * sizeof(__half);
    if (lg.is_sliding) {
      if (uniform_swa_ring_cap == 0) {
        uniform_swa_ring_cap = lg.swa_ring_cap;
        uniform_swa_slot_stride = lg.kv_cap_tokens;
      }
      if (lg.swa_ring_cap > 0) {
        min_swa_ring_cap = (min_swa_ring_cap == 0) ? lg.swa_ring_cap : std::min(min_swa_ring_cap, lg.swa_ring_cap);
      }
    } else {
      if (uniform_glob_slot_stride == 0) {
        uniform_glob_slot_stride = lg.kv_cap_tokens;
      }
    }
    AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
    AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
    AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
    AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
  }

  void init(const vx::gguf::ModelFiles& mf, const std::string& svd_head_path) {
    init_common_setup();

    w_fc = df_upload_2d_tensor(mf, "fc.weight", spec.n_embd, spec.concat_tap_dim());
    const char* hnorm_key = (mf.tensor("hidden_norm.weight") != nullptr)
                                ? "hidden_norm.weight"
                                : "enc.output_norm.weight";
    d_hidden_norm = df_upload_f32_tensor(mf, hnorm_key, spec.n_embd);
    d_output_norm = df_upload_f32_tensor(mf, "output_norm.weight", spec.n_embd);

    const int n_vocab = target.spec().n_vocab;
    if (mf.tensor("selector_hidden.weight") != nullptr) {
      if (spec.selector_rank <= 0) spec.selector_rank = static_cast<int>(mf.tensor("selector_hidden.weight")->shape[1]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      w_sel_hidden = df_upload_2d_tensor(mf, "selector_hidden.weight", spec.selector_rank, spec.n_embd);
      w_sel_pred = df_upload_2d_tensor(mf, "selector_predecessor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      w_sel_succ = df_upload_2d_tensor(mf, "selector_successor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      has_selector = true;
      spec.is_dflash2 = true;
      proposal_top_k_val = std::clamp(spec.selector_top_k, 1, kMaxSelTopK);
    } else {
      proposal_top_k_val = 16;
    }

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    bool try_tp2_ffn = false;
    int tp2_ffn_dev1 = -1;
    {
      const char* ef = std::getenv("VXD_DFLASH_TP2_FFN");
      const bool env_on = !ef || std::atoi(ef) != 0;
      const auto env_chain2_on = []() -> bool {
        for (const char* k : {"AXD_DFLASH2_CHAIN2", "BXD_DFLASH2_CHAIN2", "VXD_DFLASH2_CHAIN2"}) {
          const char* v = std::getenv(k);
          if (v && v[0] != '\0') return std::atoi(v) != 0;
        }
        return false;
      };
      if (env_on && !env_chain2_on() && target.tp_world() == 2 && tp_rank == 0 && max_slots == 1 &&
          fitq_uses_wmma && use_wmma_fp16 &&
          !vx::arch::ada::device_uses_adapair_s8() &&
          (spec.n_ff % 256 == 0) && (spec.n_embd % 128 == 0)) {
        const int d1 = target.tp_device(1);
        int can01 = 0, can10 = 0;
        if (d1 >= 0 && d1 != device &&
            cudaDeviceCanAccessPeer(&can01, d1, device) == cudaSuccess && can01 != 0 &&
            cudaDeviceCanAccessPeer(&can10, device, d1) == cudaSuccess && can10 != 0) {
          bool all_vtq_ok = (spec.n_layer > 0);
          for (int l = 0; l < spec.n_layer; ++l) {
            const std::string pl = "blk." + std::to_string(l) + ".";
            if (!df_can_shard_vtq_ffn_tp2_layer(mf, pl, spec.n_ff, spec.n_embd)) {
              all_vtq_ok = false;
              break;
            }
          }
          if (all_vtq_ok) {
            try_tp2_ffn = true;
            tp2_ffn_dev1 = d1;
          }
        }
      }
    }
    if (try_tp2_ffn) {
      tp2_ffn.r1_w_gate_up.resize(static_cast<size_t>(spec.n_layer));
      tp2_ffn.r1_ffn_down.resize(static_cast<size_t>(spec.n_layer));
      tp2_ffn.dev1 = tp2_ffn_dev1;
      tp2_ffn.half_ff = spec.n_ff / 2;
      const char* ef16 = std::getenv("VXD_DFLASH_TP2_FFN_FP32");
      tp2_ffn.use_f16_reduce = (!ef16 || std::atoi(ef16) == 0);
      const size_t lc = static_cast<size_t>(max_draft_q);
      AXD_DF_CK(cudaEventCreateWithFlags(&tp2_ffn.ev_in, cudaEventDisableTiming));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r0_glu_f16, lc * static_cast<size_t>(tp2_ffn.half_ff) * sizeof(__half)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r0_recv_f16, lc * static_cast<size_t>(spec.n_embd) * sizeof(__half)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r0_recv_f32, lc * static_cast<size_t>(spec.n_embd) * sizeof(float)));
      AXD_DF_CK(cudaSetDevice(tp2_ffn_dev1));
      AXD_DF_CK(cudaStreamCreateWithFlags(&tp2_ffn.r1_stream, cudaStreamNonBlocking));
      AXD_DF_CK(cudaEventCreateWithFlags(&tp2_ffn.ev_out, cudaEventDisableTiming));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_x_f16, lc * static_cast<size_t>(spec.n_embd) * sizeof(__half)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_gate_buf, lc * static_cast<size_t>(tp2_ffn.half_ff) * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_up_buf, lc * static_cast<size_t>(tp2_ffn.half_ff) * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_glu_f16, lc * static_cast<size_t>(tp2_ffn.half_ff) * sizeof(__half)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_proj_tmp, lc * static_cast<size_t>(spec.n_embd) * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&tp2_ffn.r1_proj_f16, lc * static_cast<size_t>(spec.n_embd) * sizeof(__half)));
      AXD_DF_CK(cudaSetDevice(device));
    }
    int n_tp2_ffn_layers = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding
                            ? dflash2::kv_ring_capacity(max_context + engine::kMaxSpecWindow, spec.sliding_window)
                            : 0;
      lg.kv_cap_tokens = lg.is_sliding ? lg.swa_ring_cap
                                       : (max_context + engine::kMaxSpecWindow + 8);

      lg.d_attn_norm = df_upload_f32_tensor(mf, p + "attn_norm.weight", spec.n_embd);
      lg.d_ffn_norm = df_upload_f32_tensor(mf, p + "ffn_norm.weight", spec.n_embd);
      if (mf.tensor(p + "attn_q_norm.weight") != nullptr) {
        lg.d_q_norm = df_upload_f32_tensor(mf, p + "attn_q_norm.weight", spec.head_dim);
      }
      if (mf.tensor(p + "attn_k_norm.weight") != nullptr) {
        lg.d_k_norm = df_upload_f32_tensor(mf, p + "attn_k_norm.weight", spec.head_dim);
      }

      lg.wq = df_upload_2d_tensor(mf, p + "attn_q.weight", spec.q_dim(), spec.n_embd);
      if (!df_try_upload_concat2_fitq_sp(mf, p + "attn_k.weight", spec.kv_dim(),
                                         p + "attn_v.weight", spec.kv_dim(),
                                         spec.n_embd, lg.wkv)) {
        lg.wk = df_upload_2d_tensor(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
        lg.wv = df_upload_2d_tensor(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
      }
      lg.wo = df_upload_2d_tensor(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      if (try_tp2_ffn &&
          df_try_upload_vtq_ffn_tp2_shards(mf, p, spec.n_ff, spec.n_embd, device, tp2_ffn_dev1,
                                           lg.w_gate_up, lg.ffn_down,
                                           tp2_ffn.r1_w_gate_up[static_cast<size_t>(l)],
                                           tp2_ffn.r1_ffn_down[static_cast<size_t>(l)])) {
        ++n_tp2_ffn_layers;
      } else {
        if (!df_try_upload_concat2_fitq_sp(mf, p + "ffn_gate.weight", spec.n_ff,
                                           p + "ffn_up.weight", spec.n_ff,
                                           spec.n_embd, lg.w_gate_up)) {
          lg.ffn_gate = df_upload_2d_tensor(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
          lg.ffn_up = df_upload_2d_tensor(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
        }
        lg.ffn_down = df_upload_2d_tensor(mf, p + "ffn_down.weight", spec.n_embd, spec.n_ff);
      }

      const std::string acb_key = (mf.tensor(p + "attn_conv_base.weight") != nullptr)
                                      ? (p + "attn_conv_base.weight")
                                      : (p + "attn_conv_base");
      if (mf.tensor(acb_key) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_attn_conv_base = df_upload_f32_tensor(mf, acb_key, base_elems);
        lg.w_attn_conv_proj = df_upload_2d_tensor(mf, p + "attn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_attn_conv = true;
        any_conv = true;
      }
      const std::string fcb_key = (mf.tensor(p + "ffn_conv_base.weight") != nullptr)
                                      ? (p + "ffn_conv_base.weight")
                                      : (p + "ffn_conv_base");
      if (mf.tensor(fcb_key) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_ffn_conv_base = df_upload_f32_tensor(mf, fcb_key, base_elems);
        lg.w_ffn_conv_proj = df_upload_2d_tensor(mf, p + "ffn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_ffn_conv = true;
        any_conv = true;
      }
      alloc_layer_kv_caches(lg);
    }
    if (try_tp2_ffn && n_tp2_ffn_layers == spec.n_layer && spec.n_layer > 0) {
      tp2_ffn.valid = true;
    }
    init_common_tail(any_conv, svd_head_path);
    if (tp2_ffn.valid) {
      std::fprintf(stderr, "[DFLASH-TP2FFN] Sharded VTQ 5L FFN active: GPU%d=[0,%d) + GPU%d=[%d,%d) (reduce=%s)\n",
                   device, tp2_ffn.half_ff, tp2_ffn.dev1, tp2_ffn.half_ff, spec.n_ff,
                   tp2_ffn.use_f16_reduce ? "fp16" : "fp32");
    }
  }

  void init_safetensors(const std::filesystem::path& sf_path, const std::string& svd_head_path) {
    std::filesystem::path cfg_p;
    std::vector<std::filesystem::path> shards;
    if (!resolve_df_sf_paths(sf_path, cfg_p, shards)) {
      vx::fail("DFlash SafeTensors: '{}' missing config.json or model.safetensors",
               vx::platform::path_to_utf8(sf_path));
    }
    const DfSfArchive ar = open_df_safetensors(cfg_p, shards);
    init_common_setup();

    w_fc = df_upload_sf_2d_tensor(ar, {"fc.weight", "model.fc.weight"}, spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = df_upload_sf_f32_tensor(
        ar, {"hidden_norm.weight", "model.hidden_norm.weight", "enc.output_norm.weight"}, spec.n_embd);
    d_output_norm = df_upload_sf_f32_tensor(
        ar, {"norm.weight", "output_norm.weight", "model.norm.weight"}, spec.n_embd);

    const int n_vocab = target.spec().n_vocab;
    const std::vector<std::string> sel_h_names = {
        "selector_hidden.weight", "selector.hidden.weight", "candidate_selector.hidden.weight",
        "model.selector_hidden.weight"};
    if (const auto* sh_e = try_find_df_sf_tensor(ar, sel_h_names)) {
      if (spec.selector_rank <= 0 && !sh_e->shape.empty()) spec.selector_rank = static_cast<int>(sh_e->shape[0]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      w_sel_hidden = df_upload_sf_2d_tensor(ar, sel_h_names, spec.selector_rank, spec.n_embd);
      w_sel_pred = df_upload_sf_2d_tensor(
          ar, {"selector_predecessor.weight", "selector.predecessor.weight", "candidate_selector.predecessor.weight",
               "model.selector_predecessor.weight"},
          n_vocab, spec.selector_rank);
      w_sel_succ = df_upload_sf_2d_tensor(
          ar, {"selector_successor.weight", "selector.successor.weight", "candidate_selector.successor.weight",
               "model.selector_successor.weight"},
          n_vocab, spec.selector_rank);
      has_selector = true;
      spec.is_dflash2 = true;
      proposal_top_k_val = std::clamp(spec.selector_top_k, 1, kMaxSelTopK);
    } else {
      proposal_top_k_val = 16;
    }

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p1 = "layers." + std::to_string(l) + ".";
      const std::string p2 = "model.layers." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding
                            ? dflash2::kv_ring_capacity(max_context + engine::kMaxSpecWindow, spec.sliding_window)
                            : 0;
      lg.kv_cap_tokens = lg.is_sliding ? lg.swa_ring_cap
                                       : (max_context + engine::kMaxSpecWindow + 8);

      lg.d_attn_norm = df_upload_sf_f32_tensor(
          ar, {p1 + "input_layernorm.weight", p2 + "input_layernorm.weight"}, spec.n_embd);
      lg.d_ffn_norm = df_upload_sf_f32_tensor(
          ar, {p1 + "post_attention_layernorm.weight", p2 + "post_attention_layernorm.weight"}, spec.n_embd);
      lg.d_q_norm = df_upload_sf_f32_tensor(
          ar, {p1 + "self_attn.q_norm.weight", p2 + "self_attn.q_norm.weight"}, spec.head_dim, /*required=*/false);
      lg.d_k_norm = df_upload_sf_f32_tensor(
          ar, {p1 + "self_attn.k_norm.weight", p2 + "self_attn.k_norm.weight"}, spec.head_dim, /*required=*/false);

      lg.wq = df_upload_sf_2d_tensor(
          ar, {p1 + "self_attn.q_proj.weight", p2 + "self_attn.q_proj.weight"}, spec.q_dim(), spec.n_embd);
      lg.wk = df_upload_sf_2d_tensor(
          ar, {p1 + "self_attn.k_proj.weight", p2 + "self_attn.k_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wv = df_upload_sf_2d_tensor(
          ar, {p1 + "self_attn.v_proj.weight", p2 + "self_attn.v_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wo = df_upload_sf_2d_tensor(
          ar, {p1 + "self_attn.o_proj.weight", p2 + "self_attn.o_proj.weight"}, spec.n_embd, spec.q_dim());
      lg.ffn_gate = df_upload_sf_2d_tensor(
          ar, {p1 + "mlp.gate_proj.weight", p2 + "mlp.gate_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.ffn_up = df_upload_sf_2d_tensor(
          ar, {p1 + "mlp.up_proj.weight", p2 + "mlp.up_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.ffn_down = df_upload_sf_2d_tensor(
          ar, {p1 + "mlp.down_proj.weight", p2 + "mlp.down_proj.weight"}, spec.n_embd, spec.n_ff);

      const std::vector<std::string> acb_names = {
          p1 + "attn_conv.base_kernel", p2 + "attn_conv.base_kernel",
          p1 + "attn_conv_base.weight", p2 + "attn_conv_base.weight"};
      if (try_find_df_sf_tensor(ar, acb_names) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_attn_conv_base = df_upload_sf_f32_tensor(ar, acb_names, base_elems);
        lg.w_attn_conv_proj = df_upload_sf_2d_tensor(
            ar, {p1 + "attn_conv.kernel_proj.weight", p2 + "attn_conv.kernel_proj.weight",
                 p1 + "attn_conv_proj.weight", p2 + "attn_conv_proj.weight"},
            spec.conv_proj_dim(), spec.n_embd);
        lg.has_attn_conv = true;
        any_conv = true;
      }
      const std::vector<std::string> fcb_names = {
          p1 + "ffn_conv.base_kernel", p2 + "ffn_conv.base_kernel",
          p1 + "ffn_conv_base.weight", p2 + "ffn_conv_base.weight"};
      if (try_find_df_sf_tensor(ar, fcb_names) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_ffn_conv_base = df_upload_sf_f32_tensor(ar, fcb_names, base_elems);
        lg.w_ffn_conv_proj = df_upload_sf_2d_tensor(
            ar, {p1 + "ffn_conv.kernel_proj.weight", p2 + "ffn_conv.kernel_proj.weight",
                 p1 + "ffn_conv_proj.weight", p2 + "ffn_conv_proj.weight"},
            spec.conv_proj_dim(), spec.n_embd);
        lg.has_ffn_conv = true;
        any_conv = true;
      }
      alloc_layer_kv_caches(lg);
    }
    init_common_tail(any_conv, svd_head_path);
  }

  void init_fitq2(const std::filesystem::path& f2_path, const std::string& svd_head_path) {
    const auto fm = vx::fitq2::Fitq2Model::open(f2_path);
    const int a8_blk = fm.a8_block_size().value_or(128);
    init_common_setup();

    auto find_rec = [&](const std::vector<std::string>& names) -> const vx::fitq2::TensorRecord* {
      for (const auto& nm : names) {
        if (const auto* r = fm.find(nm)) return r;
      }
      return nullptr;
    };
    auto get_sign_dev = [&](const std::string& sign_name) -> uint32_t* {
      if (sign_name.empty()) return nullptr;
      if (auto it = fitq2_sign_cache.find(sign_name); it != fitq2_sign_cache.end()) return it->second;
      const auto& srec = fm.require(sign_name);
      const uint64_t nb = srec.bits.nbytes;
      const size_t alloc_b = static_cast<size_t>((nb + 3u) & ~uint64_t(3u));
      uint32_t* d_ptr = nullptr;
      AXD_DF_CK(cudaMalloc(&d_ptr, std::max<size_t>(alloc_b, 4u)));
      AXD_DF_CK(cudaMemset(d_ptr, 0, std::max<size_t>(alloc_b, 4u)));
      if (nb > 0) {
        AXD_DF_CK(cudaMemcpy(d_ptr, fm.signs_bits_bytes(srec), static_cast<size_t>(nb), cudaMemcpyHostToDevice));
      }
      fitq2_sign_cache.emplace(sign_name, d_ptr);
      return d_ptr;
    };
    auto upload_f32 = [&](const std::vector<std::string>& names, int expected_len, bool required = true) -> float* {
      const auto* rec = find_rec(names);
      if (!rec) {
        if (!required) return nullptr;
        vx::fail("DFlash FITQ 2.0: missing required tensor '{}'", names.empty() ? "" : names[0]);
      }
      std::vector<float> host;
      fm.decode_tensor_to_fp32(*rec, host, /*unrotate=*/true);
      if (static_cast<int>(host.size()) != expected_len) {
        vx::fail("DFlash FITQ 2.0: tensor '{}' elems {} != expected {}", rec->name, host.size(), expected_len);
      }
      float* d = nullptr;
      AXD_DF_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
      AXD_DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
      return d;
    };
    auto upload_2d = [&](const std::vector<std::string>& names,
                         int expected_rows,
                         int expected_cols,
                         bool force_dense_f16 = false) -> DeviceWeight2D {
      const auto* rec = find_rec(names);
      if (!rec) {
        vx::fail("DFlash FITQ 2.0: missing required 2D tensor '{}'", names.empty() ? "" : names[0]);
      }
      if (rec->shape.size() != 2 || rec->shape[0] != expected_rows || rec->shape[1] != expected_cols) {
        vx::fail("DFlash FITQ 2.0: tensor '{}' shape mismatch (expected [{}, {}])",
                 rec->name, expected_rows, expected_cols);
      }
      DeviceWeight2D w{};
      w.nrows = expected_rows;
      w.ncols = expected_cols;
      w.scale2 = 1.0f;
      if (rec->kind == vx::fitq2::StorageKind::Exact &&
          (rec->dtype == vx::fitq2::ExactDtype::F16 ||
           rec->dtype == vx::fitq2::ExactDtype::BF16 ||
           rec->dtype == vx::fitq2::ExactDtype::F32)) {
        if (rec->dtype == vx::fitq2::ExactDtype::F16) w.type = static_cast<uint32_t>(vx::GgmlType::F16);
        else if (rec->dtype == vx::fitq2::ExactDtype::BF16) w.type = static_cast<uint32_t>(vx::GgmlType::BF16);
        else w.type = static_cast<uint32_t>(vx::GgmlType::F32);
        const size_t elem_b = vx::fitq2::exact_dtype_bytes(rec->dtype);
        w.row_bytes = static_cast<size_t>(expected_cols) * elem_b;
        const size_t total_b = static_cast<size_t>(expected_rows) * w.row_bytes;
        w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
        AXD_DF_CK(cudaMemcpy(w.d_ptr, fm.data_ptr(*rec), total_b, cudaMemcpyHostToDevice));
        return w;
      }
      if (!force_dense_f16 &&
          (rec->kind == vx::fitq2::StorageKind::Packed || rec->kind == vx::fitq2::StorageKind::Plain8)) {
        w.is_fitq2 = true;
        w.fitq2_is_plain8 = (rec->kind == vx::fitq2::StorageKind::Plain8);
        w.fitq2_code = static_cast<uint8_t>(rec->code);
        w.fitq2_rot_in = rec->rot_in;
        w.fitq2_rot_out = rec->rot_out;
        w.fitq2_a8_block_size = a8_blk;
        w.fitq2_unit = rec->unit;
        w.d_fitq2_sign_in = get_sign_dev(rec->sign_in);
        if (w.fitq2_is_plain8) {
          const size_t nb = static_cast<size_t>(rec->u8.nbytes);
          w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(nb));
          AXD_DF_CK(cudaMemcpy(w.d_ptr, fm.u8_ptr(*rec), nb, cudaMemcpyHostToDevice));
        } else {
          const size_t nb = static_cast<size_t>(rec->streams.nbytes);
          w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(nb));
          AXD_DF_CK(cudaMemcpy(w.d_ptr, fm.streams_ptr(*rec), nb, cudaMemcpyHostToDevice));
        }
        AXD_DF_CK(cudaMalloc(&w.d_fitq2_s_row, static_cast<size_t>(expected_rows) * sizeof(float)));
        AXD_DF_CK(cudaMemcpy(w.d_fitq2_s_row, fm.s_row_ptr(*rec),
                             static_cast<size_t>(expected_rows) * sizeof(float), cudaMemcpyHostToDevice));
        if (rec->has_out_signs && rec->out_signs.nbytes > 0) {
          const size_t nb = static_cast<size_t>(rec->out_signs.nbytes);
          const size_t ab = (nb + 3u) & ~size_t(3u);
          AXD_DF_CK(cudaMalloc(&w.d_fitq2_out_signs, ab));
          AXD_DF_CK(cudaMemset(w.d_fitq2_out_signs, 0, ab));
          AXD_DF_CK(cudaMemcpy(w.d_fitq2_out_signs, fm.out_signs_bytes(*rec), nb, cudaMemcpyHostToDevice));
        }
        return w;
      }
      // Decode `int8row`, `packedrow`, other exact dtypes, or selector lookup tables to dense F16.
      std::vector<float> f32;
      fm.decode_tensor_to_fp32(*rec, f32, /*unrotate=*/true);
      std::vector<uint16_t> f16(f32.size());
      for (size_t i = 0; i < f32.size(); ++i) f16[i] = df_f32_to_f16_bits(f32[i]);
      w.type = static_cast<uint32_t>(vx::GgmlType::F16);
      w.row_bytes = static_cast<size_t>(expected_cols) * sizeof(uint16_t);
      const size_t total_b = f16.size() * sizeof(uint16_t);
      w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
      AXD_DF_CK(cudaMemcpy(w.d_ptr, f16.data(), total_b, cudaMemcpyHostToDevice));
      return w;
    };

    w_fc = upload_2d({"fc.weight", "model.fc.weight"}, spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = upload_f32(
        {"hidden_norm.weight", "model.hidden_norm.weight", "enc.output_norm.weight"}, spec.n_embd);
    d_output_norm = upload_f32(
        {"norm.weight", "output_norm.weight", "model.norm.weight"}, spec.n_embd);

    const int n_vocab = target.spec().n_vocab;
    const std::vector<std::string> sel_h_names = {
        "selector_hidden.weight", "selector.hidden.weight", "candidate_selector.hidden.weight",
        "model.selector_hidden.weight"};
    if (const auto* sh_r = find_rec(sel_h_names)) {
      if (spec.selector_rank <= 0 && !sh_r->shape.empty()) spec.selector_rank = static_cast<int>(sh_r->shape[0]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      w_sel_hidden = upload_2d(sel_h_names, spec.selector_rank, spec.n_embd);
      w_sel_pred = upload_2d(
          {"selector_predecessor.weight", "selector.predecessor.weight", "candidate_selector.predecessor.weight",
           "model.selector_predecessor.weight"},
          n_vocab, spec.selector_rank, /*force_dense_f16=*/true);
      w_sel_succ = upload_2d(
          {"selector_successor.weight", "selector.successor.weight", "candidate_selector.successor.weight",
           "model.selector_successor.weight"},
          n_vocab, spec.selector_rank, /*force_dense_f16=*/true);
      has_selector = true;
      spec.is_dflash2 = true;
      proposal_top_k_val = std::clamp(spec.selector_top_k, 1, kMaxSelTopK);
    } else {
      proposal_top_k_val = 16;
    }

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p1 = "layers." + std::to_string(l) + ".";
      const std::string p2 = "model.layers." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding
                            ? dflash2::kv_ring_capacity(max_context + engine::kMaxSpecWindow, spec.sliding_window)
                            : 0;
      lg.kv_cap_tokens = lg.is_sliding ? lg.swa_ring_cap
                                       : (max_context + engine::kMaxSpecWindow + 8);

      lg.d_attn_norm = upload_f32({p1 + "input_layernorm.weight", p2 + "input_layernorm.weight"}, spec.n_embd);
      lg.d_ffn_norm = upload_f32(
          {p1 + "post_attention_layernorm.weight", p2 + "post_attention_layernorm.weight"}, spec.n_embd);
      lg.d_q_norm = upload_f32(
          {p1 + "self_attn.q_norm.weight", p2 + "self_attn.q_norm.weight"}, spec.head_dim, /*required=*/false);
      lg.d_k_norm = upload_f32(
          {p1 + "self_attn.k_norm.weight", p2 + "self_attn.k_norm.weight"}, spec.head_dim, /*required=*/false);

      lg.wq = upload_2d({p1 + "self_attn.q_proj.weight", p2 + "self_attn.q_proj.weight"}, spec.q_dim(), spec.n_embd);
      lg.wk = upload_2d({p1 + "self_attn.k_proj.weight", p2 + "self_attn.k_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wv = upload_2d({p1 + "self_attn.v_proj.weight", p2 + "self_attn.v_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wo = upload_2d({p1 + "self_attn.o_proj.weight", p2 + "self_attn.o_proj.weight"}, spec.n_embd, spec.q_dim());
      lg.ffn_gate = upload_2d({p1 + "mlp.gate_proj.weight", p2 + "mlp.gate_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.ffn_up = upload_2d({p1 + "mlp.up_proj.weight", p2 + "mlp.up_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.ffn_down = upload_2d({p1 + "mlp.down_proj.weight", p2 + "mlp.down_proj.weight"}, spec.n_embd, spec.n_ff);

      const std::vector<std::string> acb_names = {
          p1 + "attn_conv.base_kernel", p2 + "attn_conv.base_kernel",
          p1 + "attn_conv_base.weight", p2 + "attn_conv_base.weight"};
      if (find_rec(acb_names) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_attn_conv_base = upload_f32(acb_names, base_elems);
        lg.w_attn_conv_proj = upload_2d(
            {p1 + "attn_conv.kernel_proj.weight", p2 + "attn_conv.kernel_proj.weight",
             p1 + "attn_conv_proj.weight", p2 + "attn_conv_proj.weight"},
            spec.conv_proj_dim(), spec.n_embd);
        lg.has_attn_conv = true;
        any_conv = true;
      }
      const std::vector<std::string> fcb_names = {
          p1 + "ffn_conv.base_kernel", p2 + "ffn_conv.base_kernel",
          p1 + "ffn_conv_base.weight", p2 + "ffn_conv_base.weight"};
      if (find_rec(fcb_names) != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_ffn_conv_base = upload_f32(fcb_names, base_elems);
        lg.w_ffn_conv_proj = upload_2d(
            {p1 + "ffn_conv.kernel_proj.weight", p2 + "ffn_conv.kernel_proj.weight",
             p1 + "ffn_conv_proj.weight", p2 + "ffn_conv_proj.weight"},
            spec.conv_proj_dim(), spec.n_embd);
        lg.has_ffn_conv = true;
        any_conv = true;
      }
      alloc_layer_kv_caches(lg);
    }
    init_common_tail(any_conv, svd_head_path);
  }

  void init_common_tail(bool any_conv, const std::string& svd_head_path) {
    const int n_vocab = target.spec().n_vocab;

    AXD_DF_CK(cudaMallocHost(&h_root_embd_pin, static_cast<size_t>(engine::kMaxSpecWindow) * spec.n_embd * sizeof(float)));
    target.dequant_token_embedding(spec.mask_token_id, h_root_embd_pin, eff_embd_scale);
    AXD_DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    AXD_DF_CK(cudaMemcpy(d_mask_embd, h_root_embd_pin,
                         static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));

    ingest_cap = (max_slots > 1) ? std::max(engine::kMaxBatchTokens, 256) : kIngestChunk;
    max_draft_q = (max_slots > 1) ? engine::kMaxBatchTokens : engine::kMaxSpecWindow;
    const size_t ic = static_cast<size_t>(ingest_cap);
    const size_t mw = static_cast<size_t>(max_draft_q);
    const size_t act_cap = std::max(ic, mw);

    AXD_DF_CK(cudaMalloc(&d_tap_f32, ic * spec.concat_tap_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_fc_out, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_ctx_feat, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x_norm, mw * spec.n_embd * sizeof(float)));
    if (any_conv) {
      AXD_DF_CK(cudaMalloc(&d_conv_tmp, mw * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_conv_dyn, mw * spec.conv_proj_dim() * sizeof(float)));
    }
    AXD_DF_CK(cudaMalloc(&d_q, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_k_raw, act_cap * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_v_raw, act_cap * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_attn_out, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_proj_tmp, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_gate_buf, mw * spec.n_ff * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_up_buf, mw * spec.n_ff * sizeof(float)));
    df_logit_row_cap = engine::kMaxSpecWindow;
    if (max_slots > 1) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const int cands[4] = {engine::kMaxBatchTokens, 128, 64, engine::kMaxSpecWindow};
        for (int c : cands) {
          const size_t need = static_cast<size_t>(c) * static_cast<size_t>(n_vocab) * sizeof(float);
          if (free_b > need + (384ull << 20)) {
            df_logit_row_cap = c;
            break;
          }
        }
      }
    }
    const size_t lc = static_cast<size_t>(df_logit_row_cap);
    AXD_DF_CK(cudaMalloc(&d_logits, lc * n_vocab * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_argmax, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_lm_part_val, mw * static_cast<size_t>(kern::gpu::kFitqLmArgmaxMaxChunks) * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_lm_part_idx, mw * static_cast<size_t>(kern::gpu::kFitqLmArgmaxMaxChunks) * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_idx, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_step_meta, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DFlashStepMeta)));
    d_positions = d_step_meta->positions;
    d_attn_positions = d_step_meta->attn_positions;
    d_slots_swa = d_step_meta->slots_swa;
    d_bidir_mask = d_step_meta->bidir_mask;
    AXD_DF_CK(cudaMallocHost(&h_row_idx_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_argmax_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaEventCreateWithFlags(&ev_row_idx_done, cudaEventDisableTiming));
    if (max_slots > 1) {
      AXD_DF_CK(cudaMallocHost(&h_batch_roots_pin, static_cast<size_t>(max_slots) * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_batch_roots, static_cast<size_t>(max_slots) * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMallocHost(&h_batch_meta_pin, sizeof(DFlashBatchMeta)));
      AXD_DF_CK(cudaMalloc(&d_batch_meta, sizeof(DFlashBatchMeta)));
      AXD_DF_CK(cudaMallocHost(&h_ingest_meta_pin, sizeof(DFlashIngestMeta)));
      AXD_DF_CK(cudaMalloc(&d_ingest_meta, sizeof(DFlashIngestMeta)));
      d_batch_pos = d_batch_meta->pos;
      d_batch_attn_pos = d_batch_meta->attn_pos;
      d_batch_slots_swa = d_batch_meta->slots_swa;
      d_batch_slots_glob = d_batch_meta->slots_glob;
      d_batch_bidir_mask = d_batch_meta->bidir_mask;
      d_batch_tok_seq = d_batch_meta->tok_seq;
      d_batch_tok_start = d_batch_meta->tok_start;
      d_batch_draft_rows = d_batch_meta->draft_rows;
      d_batch_seqs_swa = d_batch_meta->seqs_swa;
      d_batch_seqs_glob = d_batch_meta->seqs_glob;
      d_batch_sel_descs = d_batch_meta->sel_descs;
      d_batch_ingest_pos = d_ingest_meta->pos;
      d_batch_ingest_sid = d_ingest_meta->sid;
      AXD_DF_CK(cudaMalloc(&d_proposal_batch, static_cast<size_t>(max_slots) * sizeof(DFlashProposal)));
      AXD_DF_CK(cudaMallocHost(&h_proposal_batch_pin, static_cast<size_t>(max_slots) * sizeof(DFlashProposal)));
    }
    if (const char* cg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); cg && *cg && std::atoi(cg) != 0) {
      cuda_graph_disabled = true;
    }
    if (const char* cg2 = std::getenv("AXD_DISABLE_CUDA_GRAPH"); cg2 && *cg2 && std::atoi(cg2) != 0) {
      cuda_graph_disabled = true;
    }
    if (const char* pf = std::getenv("VXD_PROFILE_DFLASH"); pf && *pf && std::atoi(pf) != 0) {
      profile_dflash = true;
    }
    if (const char* pf2 = std::getenv("AXD_PROFILE_DFLASH"); pf2 && *pf2 && std::atoi(pf2) != 0) {
      profile_dflash = true;
    }
    if (const char* pb = std::getenv("AXD_PROFILE_BATCH"); pb && *pb && std::atoi(pb) != 0) {
      profile_dflash = true;
    }

    // Allocate Top-K + DFlashProposal buffers for BOTH DFlash-2 and DFlash-1 (< 2.5 MiB total!)
    {
      const size_t s1_elems = lc * kTopKChunks * kMaxSelTopK;
      const size_t ck_elems = mw * kMaxSelTopK;
      AXD_DF_CK(cudaMalloc(&d_topk_s1_val, s1_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_idx, s1_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_lse, lc * kTopKChunks * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_unary, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_ids, ck_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_row_mass, mw * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_probs, ck_elems * sizeof(float)));
      if (has_selector) {
        AXD_DF_CK(cudaMalloc(&d_sel_hidden, mw * spec.selector_rank * sizeof(float)));
      }
      AXD_DF_CK(cudaMalloc(&d_proposal, sizeof(DFlashProposal)));
      AXD_DF_CK(cudaMallocHost(&h_proposal_pin, sizeof(DFlashProposal)));
      AXD_DF_CK(cudaMallocHost(&h_cand_ids_pin, ck_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&h_cand_unary_pin, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMallocHost(&h_row_mass_pin, mw * sizeof(float)));
      AXD_DF_CK(cudaMallocHost(&h_cand_probs_pin, ck_elems * sizeof(float)));
      if (has_selector) {
        constexpr size_t kDdCompatElems =
            static_cast<size_t>(DFlashDdTreeCandidates::kMaxDepth) *
            DFlashDdTreeCandidates::kParentStride * DFlashDdTreeCandidates::kMaxTopK;
        AXD_DF_CK(cudaMalloc(&d_dd_compat, kDdCompatElems * sizeof(float)));
        AXD_DF_CK(cudaMallocHost(&h_dd_compat_pin, kDdCompatElems * sizeof(float)));
      }
    }

    const int max_k = std::max({spec.concat_tap_dim(), spec.n_embd, spec.q_dim(), spec.n_ff});
    const int max_nb128 = (max_k + 127) / 128;
    const auto head_view = target.shared_output_head_rank(tp_rank);
    if (head_view.device >= 0 && head_view.device != device) {
      vx::fail("DFlashDrafter: target shared LM head resides on CUDA device {} but drafter was initialized on device {} "
               "(cross-device shared head is unsupported; place drafter on the target head device)",
               head_view.device, device);
    }
    const bool head_is_fitq_any = head_view.is_fitq1 || head_view.is_fitq2;
    if (!head_is_fitq_any && head_view.adapair_s8 &&
        !vx::arch::ada::device_uses_adapair_s8(device, stream)) {
      vx::fail("DFlashDrafter: target shared LM head uses AdaPair-S8 layout, which is not enabled on drafter device {}",
               device);
    }
    auto note_xq_w = [&](uint32_t t, int nrows, bool is_sp) {
      if (vx::ggml_is_xq_v22(t)) any_xq_v22 = true;
      if (vx::ggml_is_vxq2(t) || vx::ggml_is_atxq(t)) {
        if (!is_sp || (nrows & 7) != 0) need_xq_fp32_fallback = true;
      } else if (vx::ggml_is_txq(t)) {
        if (!is_sp || (nrows & 15) != 0) need_xq_fp32_fallback = true;
      }
    };
    if (!head_is_fitq_any) note_xq_w(head_view.type, head_view.n_vocab, head_view.fitq_sp);
    if (!w_fc.is_fitq2) note_xq_w(w_fc.type, w_fc.nrows, w_fc.fitq_sp);
    if (has_selector && !w_sel_hidden.is_fitq2) {
      note_xq_w(w_sel_hidden.type, w_sel_hidden.nrows, w_sel_hidden.fitq_sp);
    }
    bool any_fitq = (!head_is_fitq_any && df_type_is_fitq(head_view.type)) ||
                    (!w_fc.is_fitq2 && df_type_is_fitq(w_fc.type)) ||
                    (has_selector && !w_sel_hidden.is_fitq2 && df_type_is_fitq(w_sel_hidden.type));
    bool any_vtq = (!head_is_fitq_any && df_type_is_vtq(head_view.type)) ||
                   (!w_fc.is_fitq2 && df_type_is_vtq(w_fc.type)) ||
                   (has_selector && !w_sel_hidden.is_fitq2 && df_type_is_vtq(w_sel_hidden.type));
    auto is_raw_f16_fp = [](uint32_t t) -> bool {
      return vx::quant::nvfp4::is_nvfp4(static_cast<int>(t)) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP4) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP8);
    };
    bool any_raw_f16 = (!head_is_fitq_any && is_raw_f16_fp(head_view.type)) ||
                       (!w_fc.is_fitq2 && is_raw_f16_fp(w_fc.type)) ||
                       (has_selector && !w_sel_hidden.is_fitq2 && is_raw_f16_fp(w_sel_hidden.type));
    bool any_std_ggml = (!head_is_fitq_any && kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(head_view.type)) ||
                        (!w_fc.is_fitq2 && kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(w_fc.type)) ||
                        (has_selector && !w_sel_hidden.is_fitq2 &&
                         kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(w_sel_hidden.type));
    bool any_iq = (!head_is_fitq_any && kern::gpu::ggml_gpu::needs_iq_tables(head_view.type)) ||
                  (!w_fc.is_fitq2 && kern::gpu::ggml_gpu::needs_iq_tables(w_fc.type)) ||
                  (has_selector && !w_sel_hidden.is_fitq2 && kern::gpu::ggml_gpu::needs_iq_tables(w_sel_hidden.type));
    bool any_fitq2 = head_view.is_fitq2 || w_fc.is_fitq2 || (has_selector && w_sel_hidden.is_fitq2);
    for (const auto& lg : layers) {
      auto check_w = [&](const DeviceWeight2D& w) {
        if (!w.d_ptr) return;
        if (w.is_fitq2) {
          any_fitq2 = true;
          return;
        }
        note_xq_w(w.type, w.nrows, w.fitq_sp);
        if (df_type_is_fitq(w.type)) any_fitq = true;
        if (df_type_is_vtq(w.type)) any_vtq = true;
        if (is_raw_f16_fp(w.type)) any_raw_f16 = true;
        if (kern::gpu::ggml_gpu::is_standard_ggml_gpu_type(w.type)) any_std_ggml = true;
        if (kern::gpu::ggml_gpu::needs_iq_tables(w.type)) any_iq = true;
      };
      check_w(lg.wq); check_w(lg.wkv); check_w(lg.wk); check_w(lg.wv); check_w(lg.wo);
      check_w(lg.w_gate_up); check_w(lg.ffn_gate); check_w(lg.ffn_up); check_w(lg.ffn_down);
      if (lg.has_attn_conv) check_w(lg.w_attn_conv_proj);
      if (lg.has_ffn_conv) check_w(lg.w_ffn_conv_proj);
    }
    if (any_iq) {
      if (!kern::gpu::ggml_gpu::ensure_ggml_tables_uploaded(device)) {
        vx::fail("DFlashDrafter: failed to upload GGML IQ LUTs to GPU {}", device);
      }
    }
    fitq_uses_wmma = kern::gpu::device_prefers_wmma_fp16();
    use_wmma_fp16 = fitq_uses_wmma || any_vtq || any_raw_f16;
    if (((any_fitq || any_vtq) && !fitq_uses_wmma) || any_xq_v22) {
      AXD_DF_CK(cudaMalloc(&d_xq, act_cap * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (need_xq_fp32_fallback) {
      AXD_DF_CK(cudaMalloc(&d_x_rot, act_cap * max_nb128 * 128 * sizeof(float)));
    }
    if (use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_x_rot_f16, act_cap * max_nb128 * 128 * sizeof(__half)));
    }
    if (use_wmma_fp16 || any_std_ggml || any_xq_v22) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        size_t min_ada = 0;
        if (any_raw_f16 || any_vtq) {
          min_ada = (free_b > (256ull << 20)) ? (size_t(48) << 20) : (size_t(16) << 20);
        }
        const size_t want_rows = std::max<size_t>(256ull, static_cast<size_t>(act_cap) + 64ull);
        const size_t want_b = std::max<size_t>(min_ada, want_rows * static_cast<size_t>(max_k) * sizeof(__half));
        if (free_b > want_b + (64ull << 20)) {
          if (cudaMalloc(&d_w_unpack_scratch, want_b) == cudaSuccess) {
            unpack_scratch_bytes = want_b;
          } else {
            (void)cudaGetLastError();
          }
        }
      }
    }
    if (head_view.is_fitq1) {
      AXD_DF_CK(cudaMalloc(&d_fitq1_i8, lc * spec.n_embd * sizeof(int8_t)));
      AXD_DF_CK(cudaMalloc(&d_fitq1_scale, lc * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_fitq1_sum, lc * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_fitq1_rot_tmp, lc * spec.n_embd * sizeof(float)));
      vx::dense_fitq1::prealloc_m5_fitq1_imma4_scratch(0, 0, stream, /*alloc_imma4=*/false, /*large_splitk=*/false);
    }
    if (any_fitq2) {
      const size_t f2_rows = std::max<size_t>({act_cap, lc});
      const size_t f2_k = static_cast<size_t>(std::max(max_k, spec.n_embd));
      const size_t f2_nb = (f2_k + 15u) / 16u;
      const size_t f2_n = static_cast<size_t>(
          std::max({spec.n_embd, spec.q_dim(), spec.n_ff, spec.conv_proj_dim(), spec.selector_rank, 1}));
      AXD_DF_CK(cudaMalloc(&d_fitq2_i8, f2_rows * f2_k * sizeof(int8_t)));
      AXD_DF_CK(cudaMalloc(&d_fitq2_scale, f2_rows * f2_nb * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_fitq2_sum, f2_rows * f2_nb * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_fitq2_wsum, f2_rows * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_fitq2_rot_tmp, f2_rows * f2_k * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_fitq2_out_tmp, f2_rows * f2_n * sizeof(float)));
    }
    if (!svd_head_path.empty() && head_view.is_fitq1 && head_view.fitq1_is_plain8 &&
        !head_view.fitq1_force_a16 && head_view.fitq1_rot_in > 1 &&
        head_view.fitq1_rot_out == 1 && spec.n_embd <= 8192 && ((spec.n_embd & 15) == 0)) {
      load_svd_draft_head(svd_head_path, head_view.n_vocab, spec.n_embd, static_cast<int>(lc));
    }
    if (any_fitq || any_vtq) {
      kern::gpu::prealloc_fitq_sp_imma4_scratch(0, 0, stream, /*alloc_imma4=*/false, /*large_splitk=*/false);
    }
    const bool allow_tp2_head = []() {
      const char* e = std::getenv("VXD_DFLASH_TP2_HEAD");
      return !e || std::atoi(e) != 0;
    }();
    if (allow_tp2_head && target.tp_world() == 2 && tp_rank == 0 && max_slots == 1 &&
        fitq_uses_wmma && use_wmma_fp16 && !vx::arch::ada::device_uses_adapair_s8() &&
        !head_is_fitq_any &&
        df_type_is_vtq(head_view.type) && head_view.fitq_sp &&
        (spec.n_embd % 128 == 0) && (proposal_top_k_val <= 16) &&
        (head_view.n_vocab <= kTopKChunks * 256 * 8 * 2)) {
      int v0_off = 0, v1_off = 0;
      const auto h0 = target.shared_output_head_shard(0, &v0_off);
      const auto h1 = target.shared_output_head_shard(1, &v1_off);
      int can_p2p = 0;
      if (h0.d_weight != nullptr && h1.d_weight != nullptr &&
          h0.d_weight == head_view.d_weight && h0.type == head_view.type &&
          h1.type == head_view.type && h1.fitq_sp &&
          h0.device == device && h1.device >= 0 && h1.device != device &&
          v0_off == 0 && v1_off == h0.n_vocab && (v1_off & 7) == 0 &&
          h0.n_vocab + h1.n_vocab == head_view.n_vocab &&
          h0.n_vocab <= kTopKChunks * 256 * 8 && h1.n_vocab <= kTopKChunks * 256 * 8 &&
          cudaDeviceCanAccessPeer(&can_p2p, h1.device, device) == cudaSuccess && can_p2p != 0) {
        int can_back = 0;
        if (cudaDeviceCanAccessPeer(&can_back, device, h1.device) == cudaSuccess && can_back != 0) {
          const size_t ck_elems = mw * kMaxSelTopK;
          const size_t s1_elems = lc * kTopKChunks * kMaxSelTopK;
          tp2_head.dev1 = h1.device;
          AXD_DF_CK(cudaEventCreateWithFlags(&tp2_head.ev_x_ready, cudaEventDisableTiming));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_val, ck_elems * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_idx, ck_elems * sizeof(int32_t)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_lse, mw * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_recv_val, ck_elems * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_recv_idx, ck_elems * sizeof(int32_t)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r0_recv_lse, mw * sizeof(float)));

          AXD_DF_CK(cudaSetDevice(h1.device));
          AXD_DF_CK(cudaStreamCreateWithFlags(&tp2_head.r1_stream, cudaStreamNonBlocking));
          AXD_DF_CK(cudaEventCreateWithFlags(&tp2_head.ev_r1_done, cudaEventDisableTiming));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_x_f16, lc * spec.n_embd * sizeof(__half)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_logits, lc * static_cast<size_t>(h1.n_vocab) * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_s1_val, s1_elems * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_s1_idx, s1_elems * sizeof(int32_t)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_s1_lse, lc * kTopKChunks * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_val, ck_elems * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_idx, ck_elems * sizeof(int32_t)));
          AXD_DF_CK(cudaMalloc(&tp2_head.r1_lse, mw * sizeof(float)));
          AXD_DF_CK(cudaSetDevice(device));

          tp2_head.v1_off = v1_off;
          tp2_head.n_vocab0 = h0.n_vocab;
          tp2_head.n_vocab1 = h1.n_vocab;
          tp2_head.valid = true;
          std::fprintf(stderr, "[DFLASH-TP2HEAD] Sharded VTQ draft LM head active: GPU%d=[0,%d) + GPU%d=[%d,%d)\n",
                       device, h0.n_vocab, h1.device, v1_off, v1_off + h1.n_vocab);
        }
      }
    }
  }

  void load_svd_draft_head(const std::string& path, int expected_v, int expected_k, int max_rows) {
    std::ifstream f(vx::platform::utf8_path(path), std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: could not open '%s'; using full plain8 draft LM head\n", path.c_str());
      return;
    }
    uint8_t hdr[64] = {};
    if (!f.read(reinterpret_cast<char*>(hdr), 64)) return;
    if (std::memcmp(hdr, "DS86SVD2", 8) != 0) {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: invalid magic in '%s'\n", path.c_str());
      return;
    }
    auto rd_u32 = [&](size_t off) -> uint32_t {
      uint32_t v = 0;
      std::memcpy(&v, hdr + off, 4);
      return v;
    };
    const int v = static_cast<int>(rd_u32(8));
    const int padded_tail = static_cast<int>(rd_u32(12));
    const int k = static_cast<int>(rd_u32(16));
    const int rank = static_cast<int>(rd_u32(20));
    const int core_vocab = static_cast<int>(rd_u32(56));
    const int spec_start = static_cast<int>(rd_u32(60));
    if (v != expected_v || k != expected_k || rank <= 0 || (rank % 128) != 0 ||
        core_vocab < 0 || (core_vocab % 128) != 0 || core_vocab >= v ||
        (spec_start != 0 && (spec_start <= core_vocab || spec_start >= v || (spec_start % 128) != 0))) {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: incompatible header in '%s' (V=%d/%d K=%d/%d R=%d core=%d spec=%d)\n",
                   path.c_str(), v, expected_v, k, expected_k, rank, core_vocab, spec_start);
      return;
    }
    const int tail_end = (spec_start > 0) ? spec_start : v;
    const int tail_len = tail_end - core_vocab;
    if (tail_len <= 0 || padded_tail < tail_len || padded_tail > v || (padded_tail % 128) != 0) return;

    auto align64 = [](size_t n) -> size_t { return (n + 63ull) & ~63ull; };
    const size_t vt_u8_b = static_cast<size_t>(rank) * k;
    const size_t vt_sr_b = static_cast<size_t>(rank) * sizeof(uint16_t);
    const size_t u_u8_b = static_cast<size_t>(padded_tail) * rank;
    const size_t u_sr_b = static_cast<size_t>(padded_tail) * sizeof(uint16_t);
    const size_t total_need_vram = vt_u8_b + vt_sr_b + u_u8_b + u_sr_b + (16ull << 20);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < total_need_vram + (96ull << 20)) {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: insufficient free VRAM (%.1f MiB) for '%s' (need %.1f MiB); skipping\n",
                   free_b / 1048576.0, path.c_str(), total_need_vram / 1048576.0);
      return;
    }

    auto read_sec = [&](size_t bytes, std::vector<uint8_t>& buf) -> bool {
      buf.resize(bytes);
      if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes))) return false;
      const size_t pad = align64(bytes) - bytes;
      if (pad > 0) f.seekg(static_cast<std::streamoff>(pad), std::ios::cur);
      return !f.fail();
    };
    std::vector<uint8_t> h_vt_u8, h_vt_sr, h_u_u8, h_u_sr;
    if (!read_sec(vt_u8_b, h_vt_u8) || !read_sec(vt_sr_b, h_vt_sr) ||
        !read_sec(u_u8_b, h_u_u8) || !read_sec(u_sr_b, h_u_sr)) {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: truncated SVD file '%s'\n", path.c_str());
      return;
    }

    AXD_DF_CK(cudaMalloc(&svd_head.d_vt_u8, vt_u8_b));
    AXD_DF_CK(cudaMalloc(&svd_head.d_vt_srow, vt_sr_b));
    AXD_DF_CK(cudaMalloc(&svd_head.d_u_u8, u_u8_b));
    AXD_DF_CK(cudaMalloc(&svd_head.d_u_srow, u_sr_b));
    AXD_DF_CK(cudaMemcpy(svd_head.d_vt_u8, h_vt_u8.data(), vt_u8_b, cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(svd_head.d_vt_srow, h_vt_sr.data(), vt_sr_b, cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(svd_head.d_u_u8, h_u_u8.data(), u_u8_b, cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(svd_head.d_u_srow, h_u_sr.data(), u_sr_b, cudaMemcpyHostToDevice));

    const size_t mr = static_cast<size_t>(std::max(max_rows, 16));
    AXD_DF_CK(cudaMalloc(&svd_head.d_z_f32, mr * rank * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_z_i8, mr * rank * sizeof(int8_t)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_z_scale, mr * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_z_sum, mr * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_cand_ids, mr * kSvdShortlistCand * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_cand_logits, mr * kSvdShortlistCand * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_core_part, mr * kSvdCoreChunks * kSvdPartStride * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&svd_head.d_spec_part, mr * kSvdPartStride * sizeof(float)));

    svd_head.vocab = v;
    svd_head.padded_tail = padded_tail;
    svd_head.tail_len = tail_len;
    svd_head.k = k;
    svd_head.rank = rank;
    svd_head.core_vocab = core_vocab;
    svd_head.spec_start = spec_start;
    svd_head.spec_len = (spec_start > 0) ? (v - spec_start) : 0;
    svd_head.max_rows = static_cast<int>(mr);
    svd_head.valid = true;
    std::printf("[DFLASH-SVD] Loaded Hybrid Core(%d)+Spec(%d)+Tail-SVD(rank=%d) Draft LM-Head (%.1f MiB, 100%% lossless)\n",
                svd_head.core_vocab, svd_head.spec_len, svd_head.rank,
                (vt_u8_b + vt_sr_b + u_u8_b + u_sr_b) / 1048576.0);
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(device);
    if (stream) (void)cudaStreamSynchronize(stream);
    clear_propose_graphs();
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    auto free_w2d = [&](DeviceWeight2D& w) {
      cf(w.d_ptr);
      cf(w.d_fitq2_s_row);
      cf(w.d_fitq2_out_signs);
      w.d_fitq2_sign_in = nullptr;
    };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      free_w2d(lg.wq); free_w2d(lg.wkv); free_w2d(lg.wk); free_w2d(lg.wv); free_w2d(lg.wo);
      free_w2d(lg.w_gate_up); free_w2d(lg.ffn_gate); free_w2d(lg.ffn_up); free_w2d(lg.ffn_down);
      cf(lg.d_attn_conv_base); free_w2d(lg.w_attn_conv_proj);
      cf(lg.d_ffn_conv_base); free_w2d(lg.w_ffn_conv_proj);
      cf(lg.d_k_cache); cf(lg.d_v_cache);
    }
    layers.clear();
    free_w2d(w_fc); cf(d_hidden_norm); cf(d_output_norm);
    free_w2d(w_sel_hidden); free_w2d(w_sel_pred); free_w2d(w_sel_succ);
    for (auto& kv : fitq2_sign_cache) cf(kv.second);
    fitq2_sign_cache.clear();
    cf(d_mask_embd);
    chf(h_root_embd_pin);
    chf(h_proposal_pin);
    chf(h_cand_ids_pin);
    chf(h_cand_unary_pin);
    chf(h_row_mass_pin);
    chf(h_cand_probs_pin);
    cf(d_dd_compat);
    chf(h_dd_compat_pin);
    chf(h_argmax_pin);
    chf(h_step_meta_pin);
    chf(h_row_idx_pin);
    if (ev_row_idx_done) { (void)cudaEventDestroy(ev_row_idx_done); ev_row_idx_done = nullptr; }
    d_positions = nullptr;
    d_attn_positions = nullptr;
    d_slots_swa = nullptr;
    d_bidir_mask = nullptr;
    cf(d_step_meta);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_conv_tmp); cf(d_conv_dyn);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax);
    if (gpu_sampler_ready) {
      gpu_sampler.free_all();
      gpu_sampler_ready = false;
    }
    cf(d_lm_part_val); cf(d_lm_part_idx);
    cf(d_row_idx);
    cf(d_topk_s1_val); cf(d_topk_s1_idx); cf(d_topk_s1_lse);
    cf(d_cand_unary); cf(d_cand_ids); cf(d_row_mass);
    cf(d_cand_probs); cf(d_sel_hidden); cf(d_proposal);
    cf(d_xq); cf(d_x_rot); cf(d_x_rot_f16); cf(d_w_unpack_scratch);
    cf(d_fitq1_i8); cf(d_fitq1_scale); cf(d_fitq1_sum); cf(d_fitq1_rot_tmp);
    cf(d_fitq2_i8); cf(d_fitq2_scale); cf(d_fitq2_sum); cf(d_fitq2_wsum);
    cf(d_fitq2_rot_tmp); cf(d_fitq2_out_tmp);
    cf(svd_head.d_vt_u8); cf(svd_head.d_vt_srow); cf(svd_head.d_u_u8); cf(svd_head.d_u_srow);
    cf(svd_head.d_z_f32); cf(svd_head.d_z_i8); cf(svd_head.d_z_scale); cf(svd_head.d_z_sum);
    cf(svd_head.d_cand_ids); cf(svd_head.d_cand_logits);
    cf(svd_head.d_core_part); cf(svd_head.d_spec_part);
    svd_head.valid = false;
    chf(h_batch_roots_pin); cf(d_batch_roots);
    chf(h_batch_meta_pin); cf(d_batch_meta);
    chf(h_ingest_meta_pin); cf(d_ingest_meta);
    d_batch_pos = nullptr; d_batch_attn_pos = nullptr; d_batch_slots_swa = nullptr; d_batch_slots_glob = nullptr;
    d_batch_bidir_mask = nullptr; d_batch_tok_seq = nullptr; d_batch_tok_start = nullptr; d_batch_draft_rows = nullptr;
    d_batch_ingest_pos = nullptr; d_batch_ingest_sid = nullptr;
    d_batch_seqs_swa = nullptr; d_batch_seqs_glob = nullptr; d_batch_sel_descs = nullptr;
    if (tp2_ffn.valid || tp2_ffn.dev1 >= 0) {
      if (tp2_ffn.ev_in) (void)cudaEventDestroy(tp2_ffn.ev_in);
      cf(tp2_ffn.r0_glu_f16); cf(tp2_ffn.r0_recv_f16); cf(tp2_ffn.r0_recv_f32);
      if (tp2_ffn.dev1 >= 0 && cudaSetDevice(tp2_ffn.dev1) == cudaSuccess) {
        if (tp2_ffn.r1_stream) {
          (void)cudaStreamSynchronize(tp2_ffn.r1_stream);
          kern::gpu::release_volta_splitk_scratch(tp2_ffn.dev1, tp2_ffn.r1_stream);
          kern::gpu::release_fitq_sp_scratch(tp2_ffn.r1_stream);
          (void)cudaStreamDestroy(tp2_ffn.r1_stream);
        }
        if (tp2_ffn.ev_out) (void)cudaEventDestroy(tp2_ffn.ev_out);
        for (auto& w : tp2_ffn.r1_w_gate_up) free_w2d(w);
        for (auto& w : tp2_ffn.r1_ffn_down) free_w2d(w);
        (void)cudaFree(tp2_ffn.r1_x_f16);
        (void)cudaFree(tp2_ffn.r1_gate_buf);
        (void)cudaFree(tp2_ffn.r1_up_buf);
        (void)cudaFree(tp2_ffn.r1_glu_f16);
        (void)cudaFree(tp2_ffn.r1_proj_tmp);
        (void)cudaFree(tp2_ffn.r1_proj_f16);
        (void)cudaSetDevice(device);
      }
      tp2_ffn = Tp2ShardedFfn{};
    }
    if (tp2_head.valid || tp2_head.dev1 >= 0) {
      if (tp2_head.ev_x_ready) (void)cudaEventDestroy(tp2_head.ev_x_ready);
      cf(tp2_head.r0_val); cf(tp2_head.r0_idx); cf(tp2_head.r0_lse);
      cf(tp2_head.r0_recv_val); cf(tp2_head.r0_recv_idx); cf(tp2_head.r0_recv_lse);
      if (tp2_head.dev1 >= 0 && cudaSetDevice(tp2_head.dev1) == cudaSuccess) {
        if (tp2_head.r1_stream) {
          (void)cudaStreamSynchronize(tp2_head.r1_stream);
          kern::gpu::release_volta_splitk_scratch(tp2_head.dev1, tp2_head.r1_stream);
          kern::gpu::release_fitq_sp_scratch(tp2_head.r1_stream);
          (void)cudaStreamDestroy(tp2_head.r1_stream);
        }
        if (tp2_head.ev_r1_done) (void)cudaEventDestroy(tp2_head.ev_r1_done);
        (void)cudaFree(tp2_head.r1_x_f16);
        (void)cudaFree(tp2_head.r1_logits);
        (void)cudaFree(tp2_head.r1_s1_val);
        (void)cudaFree(tp2_head.r1_s1_idx);
        (void)cudaFree(tp2_head.r1_s1_lse);
        (void)cudaFree(tp2_head.r1_val);
        (void)cudaFree(tp2_head.r1_idx);
        (void)cudaFree(tp2_head.r1_lse);
        (void)cudaSetDevice(device);
      }
      tp2_head = Tp2ShardedHead{};
    }
    cf(d_proposal_batch); chf(h_proposal_batch_pin);
    if (stream) {
      kern::gpu::release_volta_splitk_scratch(device, stream);
      kern::gpu::release_fitq_sp_scratch(stream);
      vx::dense_fitq1::release_m5_fitq1_scratch(stream);
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  ~Impl() { cleanup(); }

  void run_svd_shortlist_topk(const engine::SharedHeadView& head,
                              const float* d_in_f32,
                              int rows,
                              int top_k,
                              float* d_out_unary,
                              int32_t* d_out_ids,
                              float* d_out_mass) {
    const auto& sh = svd_head;
    vx::dense_fitq1::launch_m5_fitq1_rot_a8(
        d_in_f32, head.d_fitq1_sign_in, rows, spec.n_embd, head.fitq1_rot_in,
        false, 0.0f, d_fitq1_i8, d_fitq1_scale, d_fitq1_sum, d_fitq1_rot_tmp, stream);

    if (sh.core_vocab > 0) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
          head.d_weight, head.d_fitq1_s_row, nullptr, 1,
          d_fitq1_i8, d_fitq1_scale, d_fitq1_sum, nullptr,
          rows, sh.core_vocab, spec.n_embd, sh.core_vocab, false, false, false,
          d_logits, nullptr, stream);
      const dim3 cg(static_cast<unsigned>(kSvdCoreChunks), static_cast<unsigned>(rows));
      k_svd_exact_chunk_topk<<<cg, 256, 0, stream>>>(
          d_logits, rows, sh.core_vocab, sh.core_vocab, 0,
          spec.output_multiplier, spec.final_logit_softcap, sh.d_core_part);
    }
    if (sh.spec_len > 0) {
      vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
          head.d_weight + static_cast<size_t>(sh.spec_start) * spec.n_embd,
          head.d_fitq1_s_row + sh.spec_start, nullptr, 1,
          d_fitq1_i8, d_fitq1_scale, d_fitq1_sum, nullptr,
          rows, sh.spec_len, spec.n_embd, sh.spec_len, false, false, false,
          d_logits, nullptr, stream);
      const dim3 sg(1u, static_cast<unsigned>(rows));
      k_svd_exact_chunk_topk<<<sg, 256, 0, stream>>>(
          d_logits, rows, sh.spec_len, sh.spec_len, sh.spec_start,
          spec.output_multiplier, spec.final_logit_softcap, sh.d_spec_part);
    }

    vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
        sh.d_vt_u8, sh.d_vt_srow, nullptr, 1,
        d_fitq1_i8, d_fitq1_scale, d_fitq1_sum, nullptr,
        rows, sh.rank, spec.n_embd, sh.rank, false, false, false,
        sh.d_z_f32, nullptr, stream);
    vx::dense_fitq1::launch_m5_fitq1_rot_a8(
        sh.d_z_f32, nullptr, rows, sh.rank, /*rot_in=*/1,
        false, 0.0f, sh.d_z_i8, sh.d_z_scale, sh.d_z_sum, d_fitq1_rot_tmp, stream);
    vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
        sh.d_u_u8, sh.d_u_srow, nullptr, 1,
        sh.d_z_i8, sh.d_z_scale, sh.d_z_sum, nullptr,
        rows, sh.padded_tail, sh.rank, sh.padded_tail, false, false, false,
        d_logits, nullptr, stream);

    const dim3 scg(static_cast<unsigned>(rows), static_cast<unsigned>(kSvdTailChunks));
    k_svd_tail_screen<<<scg, 256, 0, stream>>>(
        d_logits, rows, sh.padded_tail, sh.tail_len, sh.core_vocab, sh.d_cand_ids);

    const dim3 rsg(static_cast<unsigned>(rows), static_cast<unsigned>((kSvdShortlistCand + 7) / 8));
    k_svd_shortlist_plain8<<<rsg, 256, 0, stream>>>(
        d_fitq1_i8, d_fitq1_scale, head.d_weight, head.d_fitq1_s_row,
        sh.d_cand_ids, sh.d_cand_logits, rows, spec.n_embd, head.n_vocab, kSvdShortlistCand,
        spec.output_multiplier, spec.final_logit_softcap);
    k_svd_merge_topk<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        sh.d_cand_ids, sh.d_cand_logits,
        (sh.core_vocab > 0) ? sh.d_core_part : nullptr, (sh.core_vocab > 0) ? kSvdCoreChunks : 0,
        (sh.spec_len > 0) ? sh.d_spec_part : nullptr,
        rows, kSvdShortlistCand, head.n_vocab, top_k,
        d_out_unary, d_out_ids, d_out_mass);
  }

  kern::gpu::FitqAct128* fitq_xq_dst(bool vtq_r64, int M = 16, bool allow_adapair = true, bool is_sp = true) const {
    if (d_xq == nullptr) return nullptr;
    if (fitq_uses_wmma) return (!vtq_r64 && any_xq_v22) ? d_xq : nullptr;
    if (!vtq_r64) return d_xq;
    if (!is_sp) return d_xq;  // Canonical (non-SP/non-QP) VTQ falls back to DP4A which requires d_xq even at M=1.
    if (allow_adapair && vx::arch::ada::device_uses_adapair_s8(-1, stream)) return d_xq;
    return (M >= 2) ? d_xq : nullptr;
  }

  __half* fitq_f16_dst(bool vtq_r64, int M = 16, bool allow_adapair = true) const {
    if (!use_wmma_fp16) return nullptr;
    if (vtq_r64 && !fitq_uses_wmma && d_xq != nullptr &&
        (M >= 2 || (allow_adapair && vx::arch::ada::device_uses_adapair_s8(-1, stream)))) {
      return nullptr;
    }
    return (vtq_r64 || fitq_uses_wmma) ? d_x_rot_f16 : nullptr;
  }

  void quant_act(const float* d_in, int ncols, int M, bool vtq_r64 = false, bool allow_adapair = true, bool is_sp = true) {
    kern::gpu::launch_quantize_fitq_act(stream, d_in, ncols, M, ncols,
                                        fitq_xq_dst(vtq_r64, M, allow_adapair, is_sp),
                                        d_x_rot, nullptr,
                                        fitq_f16_dst(vtq_r64, M, allow_adapair),
                                        vtq_r64, allow_adapair);
  }

  void rmsnorm_and_quant(const float* d_in, const float* d_norm_w, int D, int M, float* d_out,
                         bool need_fitq_act, bool vtq_r64 = false, bool allow_adapair = true, bool is_sp = true) {
    if (need_fitq_act && (D % 128 == 0)) {
      kern::gpu::launch_rmsnorm_and_fitq_act(stream, d_in, D, d_norm_w, D, M, spec.rms_eps,
                                             /*add_unit_offset=*/false, d_out, D, nullptr, 0,
                                             fitq_xq_dst(vtq_r64, M, allow_adapair, is_sp),
                                             d_x_rot, nullptr,
                                             fitq_f16_dst(vtq_r64, M, allow_adapair),
                                             vtq_r64, nullptr, nullptr, nullptr, 0, allow_adapair);
    } else {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stream>>>(
          d_in, D, d_norm_w, D, spec.rms_eps, /*add_unit_offset=*/false, d_out, D);
      if (need_fitq_act) quant_act(d_out, D, M, vtq_r64, allow_adapair, is_sp);
    }
  }

  void ensure_shared_act(uint32_t weight_type, const float* d_in, int ncols, int M,
                         DFlashSharedActState& st, bool allow_adapair = true, bool is_sp = true) {
    const bool eff_ada = allow_adapair && vx::arch::ada::device_uses_adapair_s8(-1, stream);
    const auto plan = plan_dflash_shared_act(weight_type, use_wmma_fp16, fitq_uses_wmma, d_xq != nullptr, st, eff_ada, M, any_xq_v22);
    const bool force_canon_xq = (!is_sp && df_type_is_vtq(weight_type) && !fitq_uses_wmma && d_xq != nullptr && st.xq != DFlashActXqKind::VtqQp);
    if ((plan.run_quant_act || force_canon_xq) && (ncols % 128 == 0)) {
      quant_act(d_in, ncols, M, df_type_is_vtq(weight_type), allow_adapair, is_sp);
      if (force_canon_xq) st.xq = DFlashActXqKind::VtqQp;
    }
  }

  void seed_shared_act_state(uint32_t weight_type, int M, bool allow_adapair, DFlashSharedActState& st) const {
    st = {};
    if (!df_type_is_trellis128(weight_type)) return;
    const bool eff_ada = allow_adapair && vx::arch::ada::device_uses_adapair_s8(-1, stream);
    (void)plan_dflash_shared_act(weight_type, use_wmma_fp16, fitq_uses_wmma, d_xq != nullptr, st, eff_ada, M, any_xq_v22);
  }

  const __half* prepare_act_f16(uint32_t wtype, const float* d_in, int ncols, int M, bool allow_adapair = true) const {
    const bool is_vtq = df_type_is_vtq(wtype);
    const bool is_nvfp4_t = vx::quant::nvfp4::is_nvfp4(static_cast<int>(wtype));
    const bool is_mxfp8_t = (wtype == static_cast<uint32_t>(vx::GgmlType::MXFP8));
    if (is_nvfp4_t || is_mxfp8_t || wtype == static_cast<uint32_t>(vx::GgmlType::MXFP4)) {
      if (d_x_rot_f16 != nullptr) {
        bool direct_ada_fp8 = false;
#if defined(CX_ARCH_PACK_ADA)
        if ((ncols & 127) == 0 &&
            d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0 &&
            (is_nvfp4_t
                 ? vx::arch::ada::device_uses_ada_nvfp4_fp8_for_m(M, -1, stream)
                 : (is_mxfp8_t && M >= 16 && vx::arch::ada::device_uses_ada_fp8_gemm(-1, stream)))) {
          direct_ada_fp8 = true;
        }
#endif
        if (!direct_ada_fp8) {
          kern::nvfp4_gpu::launch_cast_f32_to_f16_rows(stream, d_in, ncols, M, ncols, d_x_rot_f16);
          return d_x_rot_f16;
        }
      }
      return nullptr;
    }
    return fitq_f16_dst(is_vtq, M, allow_adapair);
  }

  void run_fitq2_linear(const DeviceWeight2D& w, const float* d_in, int M, float* d_out, bool accumulate) {
    const bool use_a16 = (w.fitq2_rot_in <= 1);
    const float* x_f32 = nullptr;
    if (use_a16) {
      if (w.fitq2_rot_in > 1 || w.d_fitq2_sign_in != nullptr) {
        vx::dense_fitq2::launch_fitq2_rot_f32(
            d_in, w.d_fitq2_sign_in, M, w.ncols, w.fitq2_rot_in, d_fitq2_rot_tmp, stream);
        x_f32 = d_fitq2_rot_tmp;
      } else {
        x_f32 = d_in;
      }
    } else {
      vx::dense_fitq2::launch_fitq2_rot_a8(
          d_in, w.d_fitq2_sign_in, M, w.ncols, w.fitq2_rot_in, w.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, d_fitq2_sum, d_fitq2_wsum, d_fitq2_rot_tmp, stream);
    }
    if (w.fitq2_is_plain8) {
      vx::dense_fitq2::launch_fitq2_plain8_linear(
          w.d_ptr, w.d_fitq2_s_row, w.d_fitq2_out_signs, w.fitq2_rot_out, w.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, x_f32, M, w.nrows, w.ncols, w.nrows,
          accumulate, use_a16, /*det_mode=*/false, d_out, d_fitq2_out_tmp, stream);
    } else {
      vx::dense_fitq2::launch_fitq2_packed_linear(
          w.fitq2_code, reinterpret_cast<const uint32_t*>(w.d_ptr), w.d_fitq2_s_row,
          w.d_fitq2_out_signs, w.fitq2_unit, w.fitq2_rot_out, w.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, d_fitq2_sum, d_fitq2_wsum, x_f32, M, w.nrows, w.ncols, w.nrows,
          accumulate, use_a16, /*det_mode=*/false, d_out, d_fitq2_out_tmp, stream);
    }
  }

  void run_shared_head_fitq2(const engine::SharedHeadView& head, const float* d_in_f32, int rows, float* d_logits_out) {
    const bool head_a16 = head.fitq1_force_a16 || (head.fitq1_rot_in <= 1);
    const float* head_x_f32 = nullptr;
    if (head_a16) {
      if (head.fitq1_rot_in > 1 || head.d_fitq1_sign_in != nullptr) {
        vx::dense_fitq2::launch_fitq2_rot_f32(
            d_in_f32, head.d_fitq1_sign_in, rows, spec.n_embd, head.fitq1_rot_in, d_fitq2_rot_tmp, stream);
        head_x_f32 = d_fitq2_rot_tmp;
      } else {
        head_x_f32 = d_in_f32;
      }
    } else {
      vx::dense_fitq2::launch_fitq2_rot_a8(
          d_in_f32, head.d_fitq1_sign_in, rows, spec.n_embd, head.fitq1_rot_in, head.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, d_fitq2_sum, d_fitq2_wsum, d_fitq2_rot_tmp, stream);
    }
    if (head.fitq1_is_plain8) {
      vx::dense_fitq2::launch_fitq2_plain8_linear(
          head.d_weight, head.d_fitq2_s_row, head.d_fitq1_out_signs,
          head.fitq1_rot_out, head.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, head_x_f32,
          rows, head.n_vocab, spec.n_embd, head.n_vocab, /*add_to_y=*/false,
          /*exact_mode=*/head_a16, /*det_mode=*/false, d_logits_out, nullptr, stream);
    } else {
      vx::dense_fitq2::launch_fitq2_packed_linear(
          head.fitq1_code, reinterpret_cast<const uint32_t*>(head.d_weight),
          head.d_fitq2_s_row, head.d_fitq1_out_signs, head.fitq1_unit,
          head.fitq1_rot_out, head.fitq2_a8_block_size,
          d_fitq2_i8, d_fitq2_scale, d_fitq2_sum, d_fitq2_wsum, head_x_f32,
          rows, head.n_vocab, spec.n_embd, head.n_vocab, /*add_to_y=*/false,
          /*exact_mode=*/head_a16, /*det_mode=*/false, d_logits_out, nullptr, stream);
    }
  }

  void linear_prequant(const DeviceWeight2D& w, const float* d_in, int M, float* d_out, bool accumulate = false) {
    if (w.is_fitq2) {
      run_fitq2_linear(w, d_in, M, d_out, accumulate);
      return;
    }
    const bool is_vtq = df_type_is_vtq(w.type);
    const bool w_ada = w.fitq_sp;
    const __half* act_f16 = prepare_act_f16(w.type, d_in, w.ncols, M, w_ada);
    kern::gpu::launch_dense_linear_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                        d_in, w.ncols,
                                        fitq_xq_dst(is_vtq, M, w_ada, w.fitq_sp),
                                        d_x_rot, nullptr, M, d_out, w.nrows,
                                        accumulate, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        act_f16, /*force_wmma_fp16=*/false,
                                        d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp,
                                        w_ada, w.scale2, /*allow_imma4=*/false,
                                        axd::spec::dflash2::volta_q4k_draft_tc());
  }

  void linear_prequant_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1) {
    const bool is_vtq = df_type_is_vtq(w.type);
    const bool w_ada = w.fitq_sp;
    const __half* act_f16 = prepare_act_f16(w.type, d_in, w.ncols, M, w_ada);
    kern::gpu::OutSeg4 segs;
    segs.y[0] = d_out0; segs.end_row[0] = rows0;         segs.ldy[0] = rows0; segs.scale[0] = w.scale2;
    segs.y[1] = d_out1; segs.end_row[1] = rows0 + rows1; segs.ldy[1] = rows1; segs.scale[1] = w.scale2_seg1;
    segs.nseg = 2;
    kern::gpu::launch_dense_linear_segs_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                             d_in, w.ncols,
                                             fitq_xq_dst(is_vtq, M, w_ada),
                                             nullptr, nullptr, M, segs,
                                             /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                             act_f16, /*force_wmma_fp16=*/false,
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp,
                                             false, false, w_ada, /*allow_imma4=*/false,
                                             /*pre_quant_ada_fp8=*/false, axd::spec::dflash2::volta_q4k_draft_tc());
  }

  void linear_proj(const DeviceWeight2D& w, const float* d_in, int M, float* d_out, bool accumulate = false) {
    if (w.is_fitq2) {
      run_fitq2_linear(w, d_in, M, d_out, accumulate);
      return;
    }
    if (df_is_trellis128(w.type)) {
      quant_act(d_in, w.ncols, M, df_is_vtq(w.type), w.fitq_sp);
    }
    linear_prequant(w, d_in, M, d_out, accumulate);
  }

  void ingest_chunk_internal(const uint16_t* d_taps_bf16,
                             const int32_t* h_indices_or_null,
                             int row_offset,
                             int start_pos,
                             int chunk,
                             int slot_id = 0) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (h_indices_or_null) {
      if (row_idx_event_pending) {
        AXD_DF_CK(cudaEventSynchronize(ev_row_idx_done));
        row_idx_event_pending = false;
      }
      std::memcpy(h_row_idx_pin, h_indices_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
      AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_row_idx_pin,
                                static_cast<size_t>(chunk) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
      AXD_DF_CK(cudaEventRecord(ev_row_idx_done, stream));
      row_idx_event_pending = true;
    }
    const int tot = chunk * concat_d;
    k_unpack_bf16_taps<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_taps_bf16, h_indices_or_null ? d_row_idx : nullptr, row_offset, chunk, concat_d, d_tap_f32);

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out);

    const uint32_t kv_t = layers[0].wkv.d_ptr ? layers[0].wkv.type : layers[0].wk.type;
    const bool kv_ada = layers[0].wkv.d_ptr ? layers[0].wkv.fitq_sp : layers[0].wk.fitq_sp;
    const bool kv_is_tr = df_is_trellis128(kv_t);
    rmsnorm_and_quant(d_fc_out, d_hidden_norm, spec.n_embd, chunk, d_ctx_feat, kv_is_tr, df_is_vtq(kv_t), kv_ada);
    DFlashSharedActState ctx_st;
    seed_shared_act_state(kv_t, chunk, kv_ada, ctx_st);

    const int kv_items = chunk * spec.n_head_kv;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      if (start_pos + chunk > (lg.is_sliding ? (max_context + 65536) : lg.kv_cap_tokens)) {
        vx::fail("DFlashDrafter: context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
      }
      if (lg.wkv.d_ptr != nullptr) {
        ensure_shared_act(lg.wkv.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wkv.fitq_sp);
        linear_prequant_2seg(lg.wkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim());
      } else {
        ensure_shared_act(lg.wk.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wk.fitq_sp);
        linear_prequant(lg.wk, d_ctx_feat, chunk, d_k_raw);
        ensure_shared_act(lg.wv.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wv.fitq_sp);
        linear_prequant(lg.wv, d_ctx_feat, chunk, d_v_raw);
      }

      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const size_t slot_elem_off =
          static_cast<size_t>(slot_id) * static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(spec.kv_dim());
      k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, stream>>>(
          d_k_raw, d_v_raw, lg.d_k_norm,
          chunk, spec.n_head_kv, spec.head_dim,
          spec.rope_base, spec.rms_eps,
          lg.is_sliding, ring_or_cap, start_pos,
          lg.d_k_cache + slot_elem_off, lg.d_v_cache + slot_elem_off);
    }
  }

  void ingest_batch_chunk_internal(const uint16_t* d_taps_bf16,
                                   const int32_t* h_row_idx,
                                   const int32_t* h_pos_list,
                                   const int32_t* h_sid_list,
                                   int chunk) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (row_idx_event_pending) {
      AXD_DF_CK(cudaEventSynchronize(ev_row_idx_done));
      row_idx_event_pending = false;
    }
    const size_t cb = static_cast<size_t>(chunk) * sizeof(int32_t);
    std::memcpy(h_ingest_meta_pin->row_idx, h_row_idx, cb);
    std::memcpy(h_ingest_meta_pin->pos, h_pos_list, cb);
    std::memcpy(h_ingest_meta_pin->sid, h_sid_list, cb);
    AXD_DF_CK(cudaMemcpyAsync(d_ingest_meta->row_idx, h_ingest_meta_pin->row_idx, cb, cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_ingest_meta->pos, h_ingest_meta_pin->pos, cb, cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_ingest_meta->sid, h_ingest_meta_pin->sid, cb, cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaEventRecord(ev_row_idx_done, stream));
    row_idx_event_pending = true;

    const int tot = chunk * concat_d;
    k_unpack_bf16_taps<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_taps_bf16, d_ingest_meta->row_idx, 0, chunk, concat_d, d_tap_f32);

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out);

    const uint32_t kv_t = layers[0].wkv.d_ptr ? layers[0].wkv.type : layers[0].wk.type;
    const bool kv_ada = layers[0].wkv.d_ptr ? layers[0].wkv.fitq_sp : layers[0].wk.fitq_sp;
    const bool kv_is_tr = df_is_trellis128(kv_t);
    rmsnorm_and_quant(d_fc_out, d_hidden_norm, spec.n_embd, chunk, d_ctx_feat, kv_is_tr, df_is_vtq(kv_t), kv_ada);
    DFlashSharedActState ctx_st;
    seed_shared_act_state(kv_t, chunk, kv_ada, ctx_st);

    const int kv_items = chunk * spec.n_head_kv;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      if (lg.wkv.d_ptr != nullptr) {
        ensure_shared_act(lg.wkv.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wkv.fitq_sp);
        linear_prequant_2seg(lg.wkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim());
      } else {
        ensure_shared_act(lg.wk.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wk.fitq_sp);
        linear_prequant(lg.wk, d_ctx_feat, chunk, d_k_raw);
        ensure_shared_act(lg.wv.type, d_ctx_feat, spec.n_embd, chunk, ctx_st, lg.wv.fitq_sp);
        linear_prequant(lg.wv, d_ctx_feat, chunk, d_v_raw);
      }
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      k_ctx_kv_prep_and_cache_write_batch<<<kv_grid, 256, 0, stream>>>(
          d_k_raw, d_v_raw, lg.d_k_norm,
          chunk, spec.n_head_kv, spec.head_dim,
          spec.rope_base, spec.rms_eps,
          lg.is_sliding, ring_or_cap, lg.kv_cap_tokens,
          d_batch_ingest_pos, d_batch_ingest_sid,
          lg.d_k_cache, lg.d_v_cache);
    }
  }
};

DFlashDrafter::DFlashDrafter(SingleRankTag,
                             const vx::gguf::ModelFiles& mf,
                             engine::HybridDenseEngine& target,
                             int device,
                             int tp_rank,
                             int max_context,
                             int max_slots,
                             std::string svd_head_path)
    : impl_(std::make_unique<Impl>(mf, target, device, tp_rank, max_context, max_slots, svd_head_path)),
      total_max_slots_(std::clamp(max_slots, 1, engine::kMaxBatchSlots)) {}

DFlashDrafter::DFlashDrafter(SingleRankTag,
                             const std::filesystem::path& hf_safetensors_path,
                             engine::HybridDenseEngine& target,
                             int device,
                             int tp_rank,
                             int max_context,
                             int max_slots,
                             std::string svd_head_path)
    : impl_(std::make_unique<Impl>(hf_safetensors_path, target, device, tp_rank, max_context, max_slots, svd_head_path)),
      total_max_slots_(std::clamp(max_slots, 1, engine::kMaxBatchSlots)) {}

DFlashDrafter::DFlashDrafter(const vx::gguf::ModelFiles& mf,
                             engine::HybridDenseEngine& target,
                             int device,
                             int max_context,
                             int max_slots,
                             std::string svd_head_path)
    : total_max_slots_(std::clamp(max_slots, 1, engine::kMaxBatchSlots)) {
  if (!target.supports_dflash()) {
    vx::fail(
        "DFlashDrafter: target engine backend does not support DFlash target-layer taps "
        "(multi-GPU Pipeline Parallelism is incompatible with DFlash; use single-GPU, "
        "2-GPU --parallel tp with Full-VRAM .fitq, or Pure AR without --drafter)");
  }
  bool enable_dp2 = false;
  if (target.tp_world() == 2 && total_max_slots_ >= 2 &&
      target.tp2_executor() != nullptr &&
      target.tp_device(1) >= 0 &&
      std::getenv("AXD_DISABLE_DFLASH_DP2") == nullptr) {
    const auto h1 = target.shared_output_head_rank(1);
    if (h1.d_weight != nullptr && h1.n_vocab == target.spec().n_vocab) {
      size_t fb1 = 0, tb1 = 0;
      int prev_dev = 0;
      (void)cudaGetDevice(&prev_dev);
      if (cudaSetDevice(target.tp_device(1)) == cudaSuccess && cudaMemGetInfo(&fb1, &tb1) == cudaSuccess) {
        const uint64_t need1 = estimate_dflash_vram_bytes(mf, max_context, total_max_slots_ / 2) + (512ull << 20);
        if (fb1 >= need1) enable_dp2 = true;
      }
      (void)cudaSetDevice(prev_dev);
    }
  }

  if (enable_dp2) {
    const int slots_r0 = (total_max_slots_ + 1) / 2;
    const int slots_r1 = total_max_slots_ / 2;
    target.tp2_executor()->run_both([&](int r) {
      if (r == 0) {
        impl_ = std::make_unique<Impl>(mf, target, target.tp_device(0), 0, max_context, slots_r0, svd_head_path);
      } else {
        peer_r1_ = std::unique_ptr<DFlashDrafter>(
            new DFlashDrafter(SingleRankTag{}, mf, target, target.tp_device(1), 1, max_context, slots_r1, svd_head_path));
      }
    });
    std::printf("[DFLASH-DP2] Dual-GPU Data-Parallel DFlash-2 active on GPUs (%d, %d) (slots=%d+%d, even/odd split)\n",
                target.tp_device(0), target.tp_device(1), slots_r0, slots_r1);
  } else {
    impl_ = std::make_unique<Impl>(mf, target, device, 0, max_context, total_max_slots_, svd_head_path);
  }
}

DFlashDrafter::DFlashDrafter(const std::filesystem::path& hf_safetensors_path,
                             engine::HybridDenseEngine& target,
                             int device,
                             int max_context,
                             int max_slots,
                             std::string svd_head_path)
    : total_max_slots_(std::clamp(max_slots, 1, engine::kMaxBatchSlots)) {
  if (!target.supports_dflash()) {
    vx::fail(
        "DFlashDrafter: target engine backend does not support DFlash target-layer taps "
        "(multi-GPU Pipeline Parallelism is incompatible with DFlash; use single-GPU, "
        "2-GPU --parallel tp with Full-VRAM .fitq, or Pure AR without --drafter)");
  }
  bool enable_dp2 = false;
  if (target.tp_world() == 2 && total_max_slots_ >= 2 &&
      target.tp2_executor() != nullptr &&
      target.tp_device(1) >= 0 &&
      std::getenv("AXD_DISABLE_DFLASH_DP2") == nullptr) {
    const auto h1 = target.shared_output_head_rank(1);
    if (h1.d_weight != nullptr && h1.n_vocab == target.spec().n_vocab) {
      size_t fb1 = 0, tb1 = 0;
      int prev_dev = 0;
      (void)cudaGetDevice(&prev_dev);
      if (cudaSetDevice(target.tp_device(1)) == cudaSuccess && cudaMemGetInfo(&fb1, &tb1) == cudaSuccess) {
        const uint64_t need1 =
            (is_dflash_fitq2_dir(hf_safetensors_path)
                 ? estimate_dflash_fitq2_vram_bytes(hf_safetensors_path, max_context, total_max_slots_ / 2)
                 : estimate_dflash_safetensors_vram_bytes(hf_safetensors_path, max_context, total_max_slots_ / 2)) +
            (512ull << 20);
        if (fb1 >= need1) enable_dp2 = true;
      }
      (void)cudaSetDevice(prev_dev);
    }
  }

  if (enable_dp2) {
    const int slots_r0 = (total_max_slots_ + 1) / 2;
    const int slots_r1 = total_max_slots_ / 2;
    target.tp2_executor()->run_both([&](int r) {
      if (r == 0) {
        impl_ = std::make_unique<Impl>(
            hf_safetensors_path, target, target.tp_device(0), 0, max_context, slots_r0, svd_head_path);
      } else {
        peer_r1_ = std::unique_ptr<DFlashDrafter>(
            new DFlashDrafter(SingleRankTag{}, hf_safetensors_path, target, target.tp_device(1), 1, max_context,
                              slots_r1, svd_head_path));
      }
    });
    std::printf("[DFLASH-DP2] Dual-GPU Data-Parallel DFlash active on GPUs (%d, %d) (slots=%d+%d, even/odd split)\n",
                target.tp_device(0), target.tp_device(1), slots_r0, slots_r1);
  } else {
    impl_ = std::make_unique<Impl>(
        hf_safetensors_path, target, device, 0, max_context, total_max_slots_, svd_head_path);
  }
}

DFlashDrafter::~DFlashDrafter() = default;

const DFlashSpec& DFlashDrafter::spec() const { return impl_->spec; }
int DFlashDrafter::block_size() const { return impl_->spec.block_size; }
bool DFlashDrafter::has_candidate_selector() const { return impl_->has_selector; }
bool DFlashDrafter::has_svd_draft_head() const { return impl_->svd_head.valid; }
int DFlashDrafter::selector_top_k() const { return impl_->spec.selector_top_k; }
bool DFlashDrafter::supports_sparse_proposal() const { return true; }
int DFlashDrafter::proposal_top_k() const { return impl_->proposal_top_k_val; }
int DFlashDrafter::committed_len() const { return impl_->slot_committed[0]; }
int DFlashDrafter::max_slots() const { return total_max_slots_; }
int DFlashDrafter::slot_committed_len(int slot_id) const {
  if (slot_id < 0 || slot_id >= total_max_slots_) {
    vx::fail("DFlashDrafter::slot_committed_len: slot {} out of [0, {})", slot_id, total_max_slots_);
  }
  if (peer_r1_) {
    return (slot_id & 1) ? peer_r1_->slot_committed_len(slot_id >> 1)
                         : impl_->slot_committed[static_cast<size_t>(slot_id >> 1)];
  }
  return impl_->slot_committed[static_cast<size_t>(slot_id)];
}
double DFlashDrafter::total_draft_ms() const { return impl_->total_ms; }
double DFlashDrafter::last_propose_ms() const { return impl_->last_prop_ms; }
uint64_t DFlashDrafter::draft_calls() const { return impl_->calls; }
uint64_t DFlashDrafter::reset_generation() const { return impl_->reset_gen; }

void DFlashDrafter::reset_kv() {
  reset_slot_kv(0);
  ++impl_->reset_gen;
}

void DFlashDrafter::truncate_kv(int new_len) { truncate_slot_kv(0, new_len); }

bool DFlashDrafter::can_reuse_kv_prefix(int prefix_len, int first_draft_pos) const {
  return can_reuse_slot_kv_prefix(0, prefix_len, first_draft_pos);
}

bool DFlashDrafter::all_layers_swa() const {
  if (impl_->layers.empty()) return false;
  for (const auto& lg : impl_->layers) {
    if (!lg.is_sliding || lg.swa_ring_cap <= 0) return false;
  }
  return true;
}

int DFlashDrafter::swa_tail_keep_tokens() const {
  if (!all_layers_swa()) return 0;
  int cap = impl_->layers[0].swa_ring_cap;
  for (const auto& lg : impl_->layers) {
    cap = std::min(cap, lg.swa_ring_cap);
  }
  return std::max(cap, impl_->spec.sliding_window);
}

void DFlashDrafter::reset_slot_kv(int slot_id) {
  if (slot_id < 0 || slot_id >= total_max_slots_) {
    vx::fail("DFlashDrafter::reset_slot_kv: slot {} out of [0, {})", slot_id, total_max_slots_);
  }
  if (peer_r1_) {
    if (slot_id & 1) {
      peer_r1_->reset_slot_kv(slot_id >> 1);
      return;
    }
    slot_id >>= 1;
  }
  impl_->slot_committed[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_max_committed[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_min_valid_pos[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_max_written_end[static_cast<size_t>(slot_id)] = 0;
  if (slot_id == 0) {
    impl_->committed_len = 0;
    impl_->max_committed_since_reset = 0;
    impl_->min_valid_pos = 0;
    impl_->max_written_end_since_reset = 0;
  }
}

void DFlashDrafter::truncate_slot_kv(int slot_id, int new_len) {
  if (slot_id < 0 || slot_id >= total_max_slots_) {
    vx::fail("DFlashDrafter::truncate_slot_kv: slot {} out of [0, {})", slot_id, total_max_slots_);
  }
  if (new_len <= 0) {
    reset_slot_kv(slot_id);
    return;
  }
  if (peer_r1_) {
    if (slot_id & 1) {
      peer_r1_->truncate_slot_kv(slot_id >> 1, new_len);
      return;
    }
    slot_id >>= 1;
  }
  const size_t sid = static_cast<size_t>(slot_id);
  int& c = impl_->slot_committed[sid];
  c = std::clamp(new_len, 0, c);
  const int mw = std::max(impl_->slot_max_committed[sid], impl_->slot_max_written_end[sid]);
  int ring_lo = impl_->slot_min_valid_pos[sid];
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding && lg.swa_ring_cap > 0) {
      ring_lo = std::max(ring_lo, std::max(0, mw - lg.swa_ring_cap));
    }
  }
  impl_->slot_min_valid_pos[sid] = ring_lo;
  if (slot_id == 0) {
    impl_->committed_len = c;
    impl_->min_valid_pos = ring_lo;
  }
}

bool DFlashDrafter::can_reuse_slot_kv_prefix(int slot_id, int prefix_len, int first_draft_pos) const {
  if (slot_id < 0 || slot_id >= total_max_slots_) {
    vx::fail("DFlashDrafter::can_reuse_slot_kv_prefix: slot {} out of [0, {})", slot_id, total_max_slots_);
  }
  if (peer_r1_) {
    if (slot_id & 1) return peer_r1_->can_reuse_slot_kv_prefix(slot_id >> 1, prefix_len, first_draft_pos);
    slot_id >>= 1;
  }
  const int c = impl_->slot_committed[static_cast<size_t>(slot_id)];
  const int mw = std::max(impl_->slot_max_committed[static_cast<size_t>(slot_id)],
                          impl_->slot_max_written_end[static_cast<size_t>(slot_id)]);
  const int mvp = impl_->slot_min_valid_pos[static_cast<size_t>(slot_id)];
  if (prefix_len <= 0 || prefix_len > c || prefix_len >= impl_->max_context) {
    return false;
  }
  const bool all_swa = all_layers_swa();
  const int spec_margin = dflash2::kv_max_proposal_margin(
      impl_->spec.block_size, /*supports_chain2=*/false, engine::kMaxSpecWindow);
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding) {
      if (mvp > 0) return false;
      continue;
    }
    if (all_swa) {
      // Partial-ring SWA prefix retention: keep surviving intact `[ring_lo, prefix_len)` instead of wiping
      // all ~1,760 tokens when only the oldest wrapped slice `[0, ring_lo)` was overwritten!
      const int ring_lo = std::max(mvp, std::max(0, mw - lg.swa_ring_cap));
      if (ring_lo >= prefix_len) return false;
      if (first_draft_pos > prefix_len && (first_draft_pos - lg.swa_ring_cap >= prefix_len)) {
        return false;
      }
      continue;
    }
    const int eff_w = dflash2::kv_effective_sliding_window(
        impl_->spec.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow, spec_margin);
    if (!dflash2::kv_ring_covers_bounds(
            prefix_len, mw, eff_w, lg.swa_ring_cap, lg.swa_ring_cap - 1, first_draft_pos)) {
      return false;
    }
    const int oldest_needed = std::max(0, prefix_len - eff_w + 1);
    if (mvp > oldest_needed) return false;
  }
  return true;
}

bool DFlashDrafter::copy_slot_kv_prefix(int src_slot, int dst_slot, int n_tokens, int first_draft_pos) {
  if (src_slot < 0 || src_slot >= total_max_slots_ || dst_slot < 0 || dst_slot >= total_max_slots_) {
    vx::fail("DFlashDrafter::copy_slot_kv_prefix: slot out of [0, {}) (src={}, dst={})",
             total_max_slots_, src_slot, dst_slot);
  }
  if (n_tokens <= 0) {
    reset_slot_kv(dst_slot);
    return true;
  }
  const bool all_swa = all_layers_swa();
  if (peer_r1_) {
    const int sr = src_slot & 1;
    const int dr = dst_slot & 1;
    const int ls = src_slot >> 1;
    const int ld = dst_slot >> 1;
    if (sr == dr) {
      if (sr == 1) return peer_r1_->copy_slot_kv_prefix(ls, ld, n_tokens, first_draft_pos);
      src_slot = ls;
      dst_slot = ld;
    } else {
      Impl& sim = (sr == 0) ? *impl_ : *peer_r1_->impl_;
      Impl& dim = (dr == 0) ? *impl_ : *peer_r1_->impl_;
      const int src_mvp = sim.slot_min_valid_pos[static_cast<size_t>(ls)];
      if (!all_swa && src_mvp > 0) return false;
      if (!can_reuse_slot_kv_prefix(src_slot, n_tokens, first_draft_pos)) return false;
      const int src_written_end = std::max(sim.slot_max_committed[static_cast<size_t>(ls)],
                                           sim.slot_max_written_end[static_cast<size_t>(ls)]);
      const size_t kv_d = static_cast<size_t>(sim.spec.kv_dim());
      int dst_mvp = src_mvp;
      int dst_written_end = n_tokens;
      std::vector<uint8_t> tmp_k, tmp_v;
      for (int l = 0; l < sim.spec.n_layer; ++l) {
        auto& slg = sim.layers[static_cast<size_t>(l)];
        auto& dlg = dim.layers[static_cast<size_t>(l)];
        const size_t src_base = static_cast<size_t>(ls) * static_cast<size_t>(slg.kv_cap_tokens) * kv_d;
        const size_t dst_base = static_cast<size_t>(ld) * static_cast<size_t>(dlg.kv_cap_tokens) * kv_d;
        if (slg.is_sliding) {
          if (slg.swa_ring_cap != dlg.swa_ring_cap || slg.swa_ring_cap <= 0) return false;
          const int eff_src_end = std::max(n_tokens, src_written_end);
          const int copy_lo = std::max(src_mvp, std::max(0, eff_src_end - slg.swa_ring_cap));
          const int total_rows = n_tokens - copy_lo;
          if (total_rows <= 0) return false;
          dst_mvp = std::max(dst_mvp, copy_lo);
          dst_written_end = std::max(dst_written_end, (copy_lo > 0) ? (copy_lo + slg.swa_ring_cap) : n_tokens);
          const int start_phys = copy_lo % slg.swa_ring_cap;
          const int len0 = std::min(total_rows, slg.swa_ring_cap - start_phys);
          const int len1 = total_rows - len0;
          auto copy_cross_seg = [&](int phys_off, int rows) {
            if (rows <= 0) return;
            const size_t seg_off = static_cast<size_t>(phys_off) * kv_d;
            const size_t seg_bytes = static_cast<size_t>(rows) * kv_d * sizeof(__half);
            if (tmp_k.size() < seg_bytes) {
              tmp_k.resize(seg_bytes);
              tmp_v.resize(seg_bytes);
            }
            AXD_DF_CK(cudaSetDevice(sim.device));
            AXD_DF_CK(cudaMemcpyAsync(tmp_k.data(), slg.d_k_cache + src_base + seg_off, seg_bytes,
                                      cudaMemcpyDeviceToHost, sim.stream));
            AXD_DF_CK(cudaMemcpyAsync(tmp_v.data(), slg.d_v_cache + src_base + seg_off, seg_bytes,
                                      cudaMemcpyDeviceToHost, sim.stream));
            AXD_DF_CK(cudaStreamSynchronize(sim.stream));
            AXD_DF_CK(cudaSetDevice(dim.device));
            AXD_DF_CK(cudaMemcpyAsync(dlg.d_k_cache + dst_base + seg_off, tmp_k.data(), seg_bytes,
                                      cudaMemcpyHostToDevice, dim.stream));
            AXD_DF_CK(cudaMemcpyAsync(dlg.d_v_cache + dst_base + seg_off, tmp_v.data(), seg_bytes,
                                      cudaMemcpyHostToDevice, dim.stream));
            AXD_DF_CK(cudaStreamSynchronize(dim.stream));
          };
          copy_cross_seg(start_phys, len0);
          if (len1 > 0) copy_cross_seg(0, len1);
        } else {
          const size_t copy_bytes = static_cast<size_t>(n_tokens) * kv_d * sizeof(__half);
          if (tmp_k.size() < copy_bytes) {
            tmp_k.resize(copy_bytes);
            tmp_v.resize(copy_bytes);
          }
          AXD_DF_CK(cudaSetDevice(sim.device));
          AXD_DF_CK(cudaMemcpyAsync(tmp_k.data(), slg.d_k_cache + src_base, copy_bytes, cudaMemcpyDeviceToHost, sim.stream));
          AXD_DF_CK(cudaMemcpyAsync(tmp_v.data(), slg.d_v_cache + src_base, copy_bytes, cudaMemcpyDeviceToHost, sim.stream));
          AXD_DF_CK(cudaStreamSynchronize(sim.stream));
          AXD_DF_CK(cudaSetDevice(dim.device));
          AXD_DF_CK(cudaMemcpyAsync(dlg.d_k_cache + dst_base, tmp_k.data(), copy_bytes, cudaMemcpyHostToDevice, dim.stream));
          AXD_DF_CK(cudaMemcpyAsync(dlg.d_v_cache + dst_base, tmp_v.data(), copy_bytes, cudaMemcpyHostToDevice, dim.stream));
          AXD_DF_CK(cudaStreamSynchronize(dim.stream));
        }
      }
      dim.slot_committed[static_cast<size_t>(ld)] = n_tokens;
      dim.slot_max_committed[static_cast<size_t>(ld)] = n_tokens;
      dim.slot_min_valid_pos[static_cast<size_t>(ld)] = dst_mvp;
      dim.slot_max_written_end[static_cast<size_t>(ld)] = dst_written_end;
      if (ld == 0) {
        dim.committed_len = n_tokens;
        dim.max_committed_since_reset = n_tokens;
        dim.min_valid_pos = dst_mvp;
        dim.max_written_end_since_reset = dst_written_end;
      }
      return true;
    }
  }
  const int src_mvp = impl_->slot_min_valid_pos[static_cast<size_t>(src_slot)];
  if (!all_swa && src_mvp > 0) return false;
  if (!can_reuse_slot_kv_prefix(peer_r1_ ? (src_slot << 1) : src_slot, n_tokens, first_draft_pos)) return false;
  if (src_slot == dst_slot) {
    truncate_slot_kv(peer_r1_ ? (dst_slot << 1) : dst_slot, n_tokens);
    return true;
  }
  AXD_DF_CK(cudaSetDevice(impl_->device));
  const int src_written_end = std::max(impl_->slot_max_committed[static_cast<size_t>(src_slot)],
                                       impl_->slot_max_written_end[static_cast<size_t>(src_slot)]);
  const size_t kv_d = static_cast<size_t>(impl_->spec.kv_dim());
  int dst_mvp = src_mvp;
  int dst_written_end = n_tokens;
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    auto& lg = impl_->layers[static_cast<size_t>(l)];
    const size_t src_base = static_cast<size_t>(src_slot) * static_cast<size_t>(lg.kv_cap_tokens) * kv_d;
    const size_t dst_base = static_cast<size_t>(dst_slot) * static_cast<size_t>(lg.kv_cap_tokens) * kv_d;
    if (lg.is_sliding) {
      const int eff_src_end = std::max(n_tokens, src_written_end);
      const int copy_lo = std::max(src_mvp, std::max(0, eff_src_end - lg.swa_ring_cap));
      const int total_rows = n_tokens - copy_lo;
      if (total_rows <= 0) return false;
      dst_mvp = std::max(dst_mvp, copy_lo);
      dst_written_end = std::max(dst_written_end, (copy_lo > 0) ? (copy_lo + lg.swa_ring_cap) : n_tokens);
      const int start_phys = copy_lo % lg.swa_ring_cap;
      const int len0 = std::min(total_rows, lg.swa_ring_cap - start_phys);
      const int len1 = total_rows - len0;
      auto copy_seg = [&](int phys_off, int rows) {
        if (rows <= 0) return;
        const size_t seg_off = static_cast<size_t>(phys_off) * kv_d;
        const size_t seg_bytes = static_cast<size_t>(rows) * kv_d * sizeof(__half);
        AXD_DF_CK(cudaMemcpyAsync(lg.d_k_cache + dst_base + seg_off, lg.d_k_cache + src_base + seg_off, seg_bytes,
                                  cudaMemcpyDeviceToDevice, impl_->stream));
        AXD_DF_CK(cudaMemcpyAsync(lg.d_v_cache + dst_base + seg_off, lg.d_v_cache + src_base + seg_off, seg_bytes,
                                  cudaMemcpyDeviceToDevice, impl_->stream));
      };
      copy_seg(start_phys, len0);
      if (len1 > 0) copy_seg(0, len1);
    } else {
      const size_t copy_bytes = static_cast<size_t>(n_tokens) * kv_d * sizeof(__half);
      AXD_DF_CK(cudaMemcpyAsync(lg.d_k_cache + dst_base, lg.d_k_cache + src_base, copy_bytes,
                                cudaMemcpyDeviceToDevice, impl_->stream));
      AXD_DF_CK(cudaMemcpyAsync(lg.d_v_cache + dst_base, lg.d_v_cache + src_base, copy_bytes,
                                cudaMemcpyDeviceToDevice, impl_->stream));
    }
  }
  impl_->slot_committed[static_cast<size_t>(dst_slot)] = n_tokens;
  impl_->slot_max_committed[static_cast<size_t>(dst_slot)] = n_tokens;
  impl_->slot_min_valid_pos[static_cast<size_t>(dst_slot)] = dst_mvp;
  impl_->slot_max_written_end[static_cast<size_t>(dst_slot)] = dst_written_end;
  if (dst_slot == 0) {
    impl_->committed_len = n_tokens;
    impl_->max_committed_since_reset = n_tokens;
    impl_->min_valid_pos = dst_mvp;
    impl_->max_written_end_since_reset = dst_written_end;
  }
  return true;
}

void DFlashDrafter::ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  ingest_slot_contiguous_taps(0, d_taps_bf16, start_pos, num_tokens);
}

void DFlashDrafter::ingest_slot_contiguous_taps(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  if (slot_id < 0 || slot_id >= total_max_slots_) {
    vx::fail("DFlashDrafter::ingest_slot_contiguous_taps: slot {} out of [0, {})", slot_id, total_max_slots_);
  }
  if (!d_taps_bf16 || num_tokens <= 0) return;
  if (peer_r1_) {
    if (slot_id & 1) {
      const uint16_t* base0 = impl_->target.tap_buffer_bf16_rank(0);
      const uint16_t* base1 = impl_->target.tap_buffer_bf16_rank(1);
      if (!base1) vx::fail("DFlashDrafter(DP2): Rank 1 tap buffer not configured");
      const ptrdiff_t off = (base0 != nullptr) ? (d_taps_bf16 - base0) : 0;
      peer_r1_->ingest_slot_contiguous_taps(slot_id >> 1, base1 + off, start_pos, num_tokens);
      return;
    }
    slot_id >>= 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  impl_->note_slot_ingest_gap(slot_id, start_pos);
  const int safe_cap = (impl_->min_swa_ring_cap > 0)
                           ? std::min(impl_->ingest_cap, impl_->min_swa_ring_cap)
                           : impl_->ingest_cap;
  for (int off = 0; off < num_tokens; off += safe_cap) {
    const int chunk = std::min(safe_cap, num_tokens - off);
    impl_->ingest_chunk_internal(d_taps_bf16, nullptr, off, start_pos + off, chunk, slot_id);
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->slot_committed[static_cast<size_t>(slot_id)] = start_pos + num_tokens;
  impl_->slot_max_committed[static_cast<size_t>(slot_id)] =
      std::max(impl_->slot_max_committed[static_cast<size_t>(slot_id)],
               impl_->slot_committed[static_cast<size_t>(slot_id)]);
  impl_->slot_max_written_end[static_cast<size_t>(slot_id)] =
      std::max(impl_->slot_max_written_end[static_cast<size_t>(slot_id)], start_pos + num_tokens);
  if (slot_id == 0) {
    impl_->committed_len = impl_->slot_committed[0];
    impl_->max_committed_since_reset = impl_->slot_max_committed[0];
    impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_indexed_taps(const uint16_t* d_taps_bf16,
                                        std::span<const int32_t> row_indices,
                                        int start_pos,
                                        bool sync_after) {
  if (!d_taps_bf16 || row_indices.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const int total = static_cast<int>(row_indices.size());
  impl_->note_slot_ingest_gap(0, start_pos);
  const int safe_cap = (impl_->min_swa_ring_cap > 0)
                           ? std::min(impl_->ingest_cap, impl_->min_swa_ring_cap)
                           : impl_->ingest_cap;
  for (int off = 0; off < total; off += safe_cap) {
    const int chunk = std::min(safe_cap, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_indices.data() + off, 0, start_pos + off, chunk, 0);
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
    impl_->async_ingest_pending = false;
  } else {
    impl_->async_ingest_pending = true;
  }
  impl_->slot_committed[0] = start_pos + total;
  impl_->slot_max_committed[0] = std::max(impl_->slot_max_committed[0], impl_->slot_committed[0]);
  impl_->slot_max_written_end[0] = std::max(impl_->slot_max_written_end[0], start_pos + total);
  impl_->committed_len = impl_->slot_committed[0];
  impl_->max_committed_since_reset = impl_->slot_max_committed[0];
  impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_batch_indexed_taps(const uint16_t* d_taps_bf16,
                                              std::span<const BatchTapIngestItem> items,
                                              bool sync_after) {
  if (!d_taps_bf16 || items.empty()) return;
  if (!peer_r1_) {
    ingest_batch_indexed_taps_single(d_taps_bf16, items, sync_after);
    return;
  }
  std::vector<BatchTapIngestItem> items0, items1;
  items0.reserve(items.size());
  items1.reserve(items.size());
  for (const auto& it : items) {
    if (it.row_indices.empty()) continue;
    if (it.slot_id < 0 || it.slot_id >= total_max_slots_) {
      vx::fail("DFlashDrafter::ingest_batch_indexed_taps: slot {} out of [0, {})", it.slot_id, total_max_slots_);
    }
    BatchTapIngestItem remapped = it;
    remapped.slot_id = it.slot_id >> 1;
    if (it.slot_id & 1) items1.push_back(std::move(remapped));
    else items0.push_back(std::move(remapped));
  }
  if (items0.empty() && items1.empty()) return;
  const uint16_t* base0 = impl_->target.tap_buffer_bf16_rank(0);
  const uint16_t* base1 = impl_->target.tap_buffer_bf16_rank(1);
  if (!items1.empty() && !base1) vx::fail("DFlashDrafter(DP2): Rank 1 tap buffer not configured");
  const ptrdiff_t off = (base0 != nullptr) ? (d_taps_bf16 - base0) : 0;
  const uint16_t* tap1 = base1 ? (base1 + off) : nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  impl_->target.tp2_executor()->run_both([&](int r) {
    if (r == 0) {
      if (!items0.empty()) ingest_batch_indexed_taps_single(d_taps_bf16, items0, sync_after);
    } else {
      if (!items1.empty()) peer_r1_->ingest_batch_indexed_taps_single(tap1, items1, sync_after);
    }
  });
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_batch_indexed_taps_single(const uint16_t* d_taps_bf16,
                                                     std::span<const BatchTapIngestItem> items,
                                                     bool sync_after) {
  if (!d_taps_bf16 || items.empty()) return;
  if (items.size() == 1 && items[0].slot_id == 0) {
    ingest_indexed_taps(d_taps_bf16, items[0].row_indices, items[0].start_pos, sync_after);
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  std::vector<int32_t> flat_rows;
  std::vector<int32_t> flat_pos;
  std::vector<int32_t> flat_sid;
  for (const auto& it : items) {
    if (it.row_indices.empty()) continue;
    if (it.slot_id < 0 || it.slot_id >= impl_->max_slots) {
      vx::fail("DFlashDrafter::ingest_batch_indexed_taps: slot {} out of [0, {})", it.slot_id, impl_->max_slots);
    }
    const int n = static_cast<int>(it.row_indices.size());
    for (int i = 0; i < n; ++i) {
      flat_rows.push_back(it.row_indices[static_cast<size_t>(i)]);
      flat_pos.push_back(it.start_pos + i);
      flat_sid.push_back(it.slot_id);
    }
    impl_->note_slot_ingest_gap(it.slot_id, it.start_pos);
    impl_->slot_committed[static_cast<size_t>(it.slot_id)] = it.start_pos + n;
    impl_->slot_max_committed[static_cast<size_t>(it.slot_id)] =
        std::max(impl_->slot_max_committed[static_cast<size_t>(it.slot_id)], it.start_pos + n);
    impl_->slot_max_written_end[static_cast<size_t>(it.slot_id)] =
        std::max(impl_->slot_max_written_end[static_cast<size_t>(it.slot_id)], it.start_pos + n);
    if (it.slot_id == 0) {
      impl_->committed_len = impl_->slot_committed[0];
      impl_->max_committed_since_reset = impl_->slot_max_committed[0];
      impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];
    }
  }
  const auto safe_chunks = dflash2::plan_safe_batch_ingest_chunks(
      flat_sid, flat_pos, impl_->ingest_cap, impl_->min_swa_ring_cap);
  for (const auto& [beg, end] : safe_chunks) {
    const int chunk = end - beg;
    impl_->ingest_batch_chunk_internal(d_taps_bf16, flat_rows.data() + beg,
                                       flat_pos.data() + beg, flat_sid.data() + beg, chunk);
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
    impl_->async_ingest_pending = false;
  } else {
    impl_->async_ingest_pending = true;
  }
  if (!peer_r1_) {
    const auto t1 = std::chrono::steady_clock::now();
    impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
}

void DFlashDrafter::sync_stream() const {
  if (peer_r1_) {
    impl_->target.tp2_executor()->run_both([&](int r) {
      if (r == 0) {
        AXD_DF_CK(cudaSetDevice(impl_->device));
        AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
        impl_->row_idx_event_pending = false;
        impl_->async_ingest_pending = false;
      } else {
        peer_r1_->sync_stream();
      }
    });
    return;
  }
  AXD_DF_CK(cudaSetDevice(impl_->device));
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
  impl_->async_ingest_pending = false;
}

const float* DFlashDrafter::device_logits() const { return impl_->d_logits; }
int DFlashDrafter::device_ordinal() const { return impl_->device; }

void DFlashDrafter::sample_draft_rows_gpu(int row_offset, int n_rows, float temperature,
                                          const double* u_rands,
                                          int32_t* out_toks, float* out_probs,
                                          float* out_row_max, double* out_row_Z,
                                          const uint64_t* const* row_masks, int mask_words) {
  if (n_rows <= 0) return;
  if (row_offset < 0 || row_offset + n_rows > impl_->df_logit_row_cap) {
    vx::fail("DFlashDrafter::sample_draft_rows_gpu: invalid range [{}, {}) for cap={}",
             row_offset, row_offset + n_rows, impl_->df_logit_row_cap);
  }
  AXD_DF_CK(cudaSetDevice(impl_->device));
  if (!impl_->gpu_sampler_ready) {
    AXD_DF_CK(impl_->gpu_sampler.init());
    impl_->gpu_sampler_ready = true;
  }
  const int V = impl_->target.shared_output_head().n_vocab;
  const float* d_base = impl_->d_logits + static_cast<size_t>(row_offset) * static_cast<size_t>(V);
  AXD_DF_CK(kern::gpu::gpu_sample_multi_rows(
      impl_->stream, impl_->gpu_sampler, d_base, n_rows, V,
      impl_->spec.output_multiplier, impl_->spec.final_logit_softcap, temperature,
      u_rands, out_toks, out_probs, out_row_max, out_row_Z, row_masks, mask_words));
}

void DFlashDrafter::propose_block(int32_t root_token,
                                  int verify_size,
                                  int32_t* draft_tokens_out,
                                  float* logits_out,
                                  float temperature,
                                  uint64_t rng_seed,
                                  int32_t* sparse_cand_ids_out,
                                  float* sparse_cand_probs_out,
                                  DFlashProposal* proposal_out,
                                  int max_draft_out,
                                  DFlashDdTreeCandidates* ddtree_out) {
  if (verify_size <= 1) return;
  const int q_len = std::min(verify_size, impl_->spec.block_size);
  const int n_draft_body = q_len - 1;
  const int n_draft = (max_draft_out > 0 && max_draft_out < n_draft_body) ? max_draft_out : n_draft_body;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int spec_margin = dflash2::kv_max_proposal_margin(
      s.block_size, /*supports_chain2=*/false, engine::kMaxSpecWindow);
  if (q_len > spec_margin) {
    vx::fail("DFlashDrafter: propose_block q_len {} exceeds max_proposal_margin {}", q_len, spec_margin);
  }
  const int start = impl_->committed_len;
  int swa_ring = -1;
  const int mvp0 = impl_->slot_min_valid_pos[0];
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_ring < 0) swa_ring = lg.swa_ring_cap;
      if (lg.swa_ring_cap != swa_ring) {
        vx::fail("DFlashDrafter: inconsistent sliding ring cap at layer {} ({} vs {})", l, lg.swa_ring_cap, swa_ring);
      }
      if (lg.swa_ring_cap < q_len) {
        vx::fail("DFlashDrafter: sliding ring cap {} < q_len {} at layer {}",
                 lg.swa_ring_cap, q_len, l);
      }
    } else if (start < 0 || start + q_len > lg.kv_cap_tokens) {
      vx::fail("DFlashDrafter: propose_block context overflow at layer {} (start={} + q_len={} > kv_cap={})",
               l, start, q_len, lg.kv_cap_tokens);
    }
  }
  if (swa_ring < 0) swa_ring = std::max(s.sliding_window, 512);
  const int full_eff_swa_step = dflash2::kv_effective_sliding_window(
      s.sliding_window, swa_ring, impl_->max_context + engine::kMaxSpecWindow, spec_margin);
  const int min_attn_pos0 = (mvp0 > 0) ? (mvp0 + full_eff_swa_step - 1) : 0;

  // 1) Stage root token embedding & dynamic step metadata into pinned buffers BEFORE CUDA Graph launch:
  impl_->target.dequant_token_embedding(root_token, impl_->h_root_embd_pin, impl_->eff_embd_scale);
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                            static_cast<size_t>(s.n_embd) * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream));
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  impl_->h_step_meta_pin->prefix_len = start;
  impl_->h_step_meta_pin->root_token = root_token;
  impl_->h_step_meta_pin->temperature = temperature;
  impl_->h_step_meta_pin->rng_seed = rng_seed;
  // Record uncommitted speculative KV write upper bound `[0, start + q_len)` so rejected drafts
  // that wrap and overwrite older SWA ring entries can never be reused by a subsequent prefix match (P0-1)!
  impl_->slot_max_written_end[0] = std::max(impl_->slot_max_written_end[0], start + q_len);
  impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];

  for (int m = 0; m < q_len; ++m) {
    const int pm = start + m;
    impl_->h_step_meta_pin->positions[m] = pm;
    // Clamp SWA attention floor to `mvp0` without shrinking `sliding_window`: avoids off-by-`m` clipping
    // for draft rows `m >= 1` while keeping `eff_swa_win` constant and CUDA Graphs 100% active!
    impl_->h_step_meta_pin->attn_positions[m] = (mvp0 > 0) ? std::max(pm, min_attn_pos0) : pm;
    impl_->h_step_meta_pin->slots_swa[m] = df_ring_wrap(pm, swa_ring);
    impl_->h_step_meta_pin->bidir_mask[m] = full_mask;
  }

  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;
  const bool stochastic = (temperature > 0.0f);
  const bool want_prop = (proposal_out != nullptr);
  const bool want_logits = (logits_out != nullptr);
  const bool want_ddtree = (ddtree_out != nullptr) && (n_draft <= DFlashDdTreeCandidates::kMaxDepth) &&
                           (impl_->proposal_top_k_val <= DFlashDdTreeCandidates::kMaxTopK);
  const auto head = impl_->target.shared_output_head_rank(impl_->tp_rank);

  const bool do_prof = impl_->profile_dflash && !impl_->profile_dflash_printed && impl_->calls == 2;
  cudaEvent_t pev_start = nullptr, pev_end = nullptr;
  float prof_attn_ms = 0.0f, prof_ffn_ms = 0.0f, prof_head_ms = 0.0f, prof_sel_ms = 0.0f;
  if (do_prof) {
    AXD_DF_CK(cudaEventCreate(&pev_start));
    AXD_DF_CK(cudaEventCreate(&pev_end));
  }
  auto prof_begin = [&]() {
    if (do_prof) AXD_DF_CK(cudaEventRecord(pev_start, impl_->stream));
  };
  auto prof_add = [&](float& dst_ms) {
    if (do_prof) {
      AXD_DF_CK(cudaEventRecord(pev_end, impl_->stream));
      AXD_DF_CK(cudaEventSynchronize(pev_end));
      float dt = 0.0f;
      AXD_DF_CK(cudaEventElapsedTime(&dt, pev_start, pev_end));
      dst_ms += dt;
    }
  };

  const bool use_tp2_head =
      impl_->tp2_head.valid && !want_logits &&
      (impl_->d_x_rot_f16 != nullptr) &&
      (impl_->has_selector || want_prop || stochastic ||
       (sparse_cand_ids_out != nullptr) || (sparse_cand_probs_out != nullptr && stochastic) || want_ddtree) &&
      ((impl_->has_selector ? s.selector_top_k : impl_->proposal_top_k_val) <= 16);

  auto emit_propose_gpu = [&]() {
    const int mask_elems = n_draft_body * s.n_embd;
    k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_mask_embd, s.n_embd, n_draft_body, impl_->d_x + s.n_embd);

    // 2) Run 5 DFlash / DFlash-2 Decoder Layers
    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];

      // ---- Attention Sub-Layer (+ optional DFlash-2 `attention_conv` prepare/finish) ----
      prof_begin();
      const float* d_attn_in = impl_->d_x_norm;
      const bool q_is_tr = df_is_trellis128(lg.wq.type);
      const bool q_is_vtq = df_is_vtq(lg.wq.type);
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 cproj_tr, cproj_vtq, lg.w_attn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_tr) impl_->quant_act(d_attn_in, s.n_embd, q_len, q_is_vtq, lg.wq.fitq_sp);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 q_is_tr, q_is_vtq, lg.wq.fitq_sp);
      }
      DFlashSharedActState attn_st;
      impl_->seed_shared_act_state(lg.wq.type, q_len, lg.wq.fitq_sp, attn_st);
      impl_->ensure_shared_act(lg.wq.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wq.fitq_sp);
      impl_->linear_prequant(lg.wq, d_attn_in, q_len, impl_->d_q);
      if (lg.wkv.d_ptr != nullptr) {
        impl_->ensure_shared_act(lg.wkv.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wkv.fitq_sp);
        impl_->linear_prequant_2seg(lg.wkv, d_attn_in, q_len, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim());
      } else {
        impl_->ensure_shared_act(lg.wk.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wk.fitq_sp);
        impl_->linear_prequant(lg.wk, d_attn_in, q_len, impl_->d_k_raw);
        impl_->ensure_shared_act(lg.wv.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wv.fitq_sp);
        impl_->linear_prequant(lg.wv, d_attn_in, q_len, impl_->d_v_raw);
      }

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;

      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          impl_->stream, prep_grid,
          impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
          s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
          /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
          impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

      const int eff_swa_win = lg.is_sliding
                                  ? dflash2::kv_effective_sliding_window(
                                        s.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow,
                                        spec_margin)
                                  : 0;
      kern::gpu::launch_flash_attention<false>(
          impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache,
          q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, /*softcap=*/0.0f,
          lg.is_sliding, eff_swa_win, ring_or_cap,
          lg.is_sliding ? impl_->d_attn_positions : impl_->d_positions, d_slots,
          lg.is_causal ? nullptr : impl_->d_bidir_mask,
          impl_->d_attn_out,
          nullptr, nullptr,
          &impl_->d_step_meta->prefix_len);

      if (lg.has_attn_conv) {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true);
      } else {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_x, /*accumulate=*/true);
      }
      prof_add(prof_attn_ms);

      // ---- SwiGLU MLP Sub-Layer (+ optional DFlash-2 `mlp_conv` prepare/finish) ----
      prof_begin();
      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_ada = lg.w_gate_up.d_ptr ? lg.w_gate_up.fitq_sp : lg.ffn_gate.fitq_sp;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 fproj_tr, fproj_vtq, lg.w_ffn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_tr) impl_->quant_act(d_ffn_in, s.n_embd, q_len, gu_is_vtq, gu_ada);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 gu_is_tr, gu_is_vtq, gu_ada);
      }

      DFlashSharedActState ffn_st;
      impl_->seed_shared_act_state(gu_t, q_len, gu_ada, ffn_st);
      if (impl_->tp2_ffn.valid) {
        auto& tf = impl_->tp2_ffn;
        const int hf = tf.half_ff;
        const auto& gu1 = tf.r1_w_gate_up[static_cast<size_t>(l)];
        const auto& dn1 = tf.r1_ffn_down[static_cast<size_t>(l)];
        const int n_embd_elems = q_len * s.n_embd;
        const size_t x_b = static_cast<size_t>(n_embd_elems) * sizeof(__half);

        impl_->ensure_shared_act(lg.w_gate_up.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.w_gate_up.fitq_sp);
        const __half* ffn_x_f16 = impl_->prepare_act_f16(lg.w_gate_up.type, d_ffn_in, s.n_embd, q_len, lg.w_gate_up.fitq_sp);
        AXD_DF_CK(cudaEventRecord(tf.ev_in, impl_->stream));

        // GPU0 half FFN [0, half_ff) — writes GLU FP16 into dedicated `r0_glu_f16` so `d_x_rot_f16` stays intact for P2P!
        impl_->linear_prequant_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, hf, impl_->d_up_buf, hf);
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           q_len, hf, /*is_geglu=*/false, /*d_h_opt=*/nullptr,
                                           nullptr, nullptr, nullptr, tf.r0_glu_f16,
                                           /*is_vtq=*/true, lg.ffn_down.fitq_sp);
        kern::gpu::launch_dense_linear_cuda(
            impl_->stream, lg.ffn_down.type, lg.ffn_down.d_ptr, lg.ffn_down.row_bytes,
            lg.ffn_down.nrows, lg.ffn_down.ncols, nullptr, lg.ffn_down.ncols,
            nullptr, nullptr, nullptr, q_len, impl_->d_proj_tmp, lg.ffn_down.nrows,
            /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
            tf.r0_glu_f16, /*force_wmma_fp16=*/false, nullptr, 0,
            lg.ffn_down.fitq_sp, lg.ffn_down.fitq_sp, lg.ffn_down.scale2, /*allow_imma4=*/false,
            axd::spec::dflash2::volta_q4k_draft_tc());

        // GPU1 half FFN [half_ff, n_ff) in parallel
        AXD_DF_CK(cudaSetDevice(tf.dev1));
        AXD_DF_CK(cudaStreamWaitEvent(tf.r1_stream, tf.ev_in, 0));
        AXD_DF_CK(cudaMemcpyPeerAsync(tf.r1_x_f16, tf.dev1, ffn_x_f16, impl_->device, x_b, tf.r1_stream));
        kern::gpu::OutSeg4 segs1;
        segs1.y[0] = tf.r1_gate_buf; segs1.end_row[0] = hf;     segs1.ldy[0] = hf; segs1.scale[0] = gu1.scale2;
        segs1.y[1] = tf.r1_up_buf;   segs1.end_row[1] = 2 * hf; segs1.ldy[1] = hf; segs1.scale[1] = gu1.scale2_seg1;
        segs1.nseg = 2;
        kern::gpu::launch_dense_linear_segs_cuda(
            tf.r1_stream, gu1.type, gu1.d_ptr, gu1.row_bytes, gu1.nrows, gu1.ncols,
            nullptr, gu1.ncols, nullptr, nullptr, nullptr, q_len, segs1,
            /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
            tf.r1_x_f16, /*force_wmma_fp16=*/false, nullptr, 0, gu1.fitq_sp,
            false, false, gu1.fitq_sp, /*allow_imma4=*/false,
            /*pre_quant_ada_fp8=*/false, axd::spec::dflash2::volta_q4k_draft_tc());
        kern::gpu::launch_glu_and_fitq_act(tf.r1_stream, tf.r1_gate_buf, tf.r1_up_buf,
                                           q_len, hf, /*is_geglu=*/false, /*d_h_opt=*/nullptr,
                                           nullptr, nullptr, nullptr, tf.r1_glu_f16,
                                           /*is_vtq=*/true, dn1.fitq_sp);
        kern::gpu::launch_dense_linear_cuda(
            tf.r1_stream, dn1.type, dn1.d_ptr, dn1.row_bytes,
            dn1.nrows, dn1.ncols, nullptr, dn1.ncols,
            nullptr, nullptr, nullptr, q_len, tf.r1_proj_tmp, dn1.nrows,
            /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
            tf.r1_glu_f16, /*force_wmma_fp16=*/false, nullptr, 0,
            dn1.fitq_sp, dn1.fitq_sp, dn1.scale2, /*allow_imma4=*/false,
            axd::spec::dflash2::volta_q4k_draft_tc());
        if (tf.use_f16_reduce) {
          k_df_f32_to_f16<<<(n_embd_elems + 255) / 256, 256, 0, tf.r1_stream>>>(
              tf.r1_proj_tmp, tf.r1_proj_f16, n_embd_elems);
          AXD_DF_CK(cudaMemcpyPeerAsync(tf.r0_recv_f16, impl_->device, tf.r1_proj_f16, tf.dev1,
                                        x_b, tf.r1_stream));
        } else {
          AXD_DF_CK(cudaMemcpyPeerAsync(tf.r0_recv_f32, impl_->device, tf.r1_proj_tmp, tf.dev1,
                                        static_cast<size_t>(n_embd_elems) * sizeof(float), tf.r1_stream));
        }
        AXD_DF_CK(cudaEventRecord(tf.ev_out, tf.r1_stream));
        AXD_DF_CK(cudaSetDevice(impl_->device));

        AXD_DF_CK(cudaStreamWaitEvent(impl_->stream, tf.ev_out, 0));
        if (tf.use_f16_reduce) {
          k_df_add_f16_to_f32<<<(n_embd_elems + 255) / 256, 256, 0, impl_->stream>>>(
              impl_->d_proj_tmp, tf.r0_recv_f16, n_embd_elems);
        } else {
          k_df_add_f32_inplace<<<(n_embd_elems + 255) / 256, 256, 0, impl_->stream>>>(
              impl_->d_proj_tmp, tf.r0_recv_f32, n_embd_elems);
        }
        if (!lg.has_ffn_conv) {
          k_df_add_f32_inplace<<<(n_embd_elems + 255) / 256, 256, 0, impl_->stream>>>(
              impl_->d_x, impl_->d_proj_tmp, n_embd_elems);
        }
      } else {
        if (lg.w_gate_up.d_ptr != nullptr) {
          impl_->ensure_shared_act(lg.w_gate_up.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.w_gate_up.fitq_sp);
          impl_->linear_prequant_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff);
        } else {
          impl_->ensure_shared_act(lg.ffn_gate.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.ffn_gate.fitq_sp);
          impl_->linear_prequant(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf);
          impl_->ensure_shared_act(lg.ffn_up.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.ffn_up.fitq_sp);
          impl_->linear_prequant(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf);
        }

        const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
        const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
        if (down_is_tr && (s.n_ff % 128 == 0)) {
          kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                             q_len, s.n_ff, /*is_geglu=*/false,
                                             /*d_h_opt=*/nullptr,
                                             impl_->fitq_xq_dst(down_is_vtq, q_len, lg.ffn_down.fitq_sp),
                                             nullptr, nullptr,
                                             impl_->fitq_f16_dst(down_is_vtq, q_len, lg.ffn_down.fitq_sp),
                                             down_is_vtq, lg.ffn_down.fitq_sp);
          if (lg.has_ffn_conv) {
            impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
          } else {
            impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_x, /*accumulate=*/true);
          }
        } else {
          const int glu_tot = q_len * s.n_ff;
          kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
              impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false, impl_->d_gate_buf);
          if (lg.has_ffn_conv) {
            impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
          } else {
            impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_x, /*accumulate=*/true);
          }
        }
      }

      if (lg.has_ffn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true);
      }
      prof_add(prof_ffn_ms);
    }

    // 3) Final `dflash.norm` + `w_sel_hidden` (first, so raw-FP16 head staging never overwrites rotated selector acts) -> Shared Target LM Head
    prof_begin();
    const bool head_is_fitq_any = head.is_fitq1 || head.is_fitq2;
    const bool head_tr = (!head_is_fitq_any) && df_is_trellis128(head.type);
    const bool head_vtq = (!head_is_fitq_any) && df_is_vtq(head.type);
    const bool sel_tr = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_trellis128(impl_->w_sel_hidden.type);
    const bool sel_vtq = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_vtq(impl_->w_sel_hidden.type);
    const bool head_ada = head_vtq ? head.adapair_s8 : true;
    DFlashSharedActState head_st;
    if (impl_->has_selector) {
      impl_->rmsnorm_and_quant(impl_->d_x + s.n_embd, impl_->d_output_norm, s.n_embd, n_draft,
                               impl_->d_x_norm, sel_tr, sel_vtq, impl_->w_sel_hidden.fitq_sp);
      impl_->seed_shared_act_state(impl_->w_sel_hidden.type, n_draft, impl_->w_sel_hidden.fitq_sp, head_st);
      impl_->ensure_shared_act(impl_->w_sel_hidden.type, impl_->d_x_norm, s.n_embd, n_draft,
                               head_st, impl_->w_sel_hidden.fitq_sp);
      impl_->linear_prequant(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden);
    } else {
      impl_->rmsnorm_and_quant(impl_->d_x + s.n_embd, impl_->d_output_norm, s.n_embd, n_draft,
                               impl_->d_x_norm, head_tr, head_vtq, head_ada);
      if (!head_is_fitq_any) {
        impl_->seed_shared_act_state(head.type, n_draft, head_ada, head_st);
      }
    }

    const bool use_fused_sp8_lm_argmax =
        !impl_->has_selector && !want_prop && !stochastic && !want_logits && !want_ddtree &&
        !head_is_fitq_any && head.fitq_sp && vx::quant::fitq::is_fitq(static_cast<int>(head.type)) &&
        !impl_->fitq_uses_wmma && (s.output_multiplier > 0.0f) &&
        head.n_vocab >= 64 && ((head.n_vocab & 7) == 0) && ((s.n_embd & 127) == 0) &&
        (impl_->d_lm_part_val != nullptr) && (impl_->d_lm_part_idx != nullptr) &&
        (impl_->fitq_xq_dst(false, n_draft, false, true) != nullptr);

    const bool want_sparse_out = (sparse_cand_ids_out != nullptr) || (sparse_cand_probs_out != nullptr && stochastic);
    const bool use_svd_shortlist =
        impl_->svd_head.valid && head.is_fitq1 && head.fitq1_is_plain8 &&
        !head.fitq1_force_a16 && head.fitq1_rot_in > 1 && head.fitq1_rot_out == 1 &&
        !want_logits && (impl_->has_selector || want_prop || stochastic || want_sparse_out || want_ddtree) &&
        (impl_->proposal_top_k_val <= 16) && (n_draft <= impl_->svd_head.max_rows);

    bool fused_sp8_done = false;
    bool svd_topk_done = false;
    if (use_fused_sp8_lm_argmax) {
      fused_sp8_done = kern::gpu::launch_fitq_sp8_lm_argmax_sm86(
          impl_->stream, head.type, head.d_weight, head.n_vocab, s.n_embd,
          impl_->fitq_xq_dst(false, n_draft, false, true), n_draft,
          kern::gpu::kFitqLmArgmaxMaxChunks, impl_->d_lm_part_val, impl_->d_lm_part_idx, impl_->d_argmax);
    }

    if (!fused_sp8_done && use_svd_shortlist) {
      const int top_k = impl_->has_selector ? s.selector_top_k : impl_->proposal_top_k_val;
      impl_->run_svd_shortlist_topk(head, impl_->d_x_norm, n_draft, top_k,
                                    impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      svd_topk_done = true;
    } else if (!fused_sp8_done && use_tp2_head) {
      // Prepare rotated FP16 activations on GPU0 (captured inside graph); sharded head runs right after graph.
      impl_->ensure_shared_act(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_st, head_ada, head.fitq_sp);
      (void)impl_->prepare_act_f16(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_ada);
      return;
    } else if (!fused_sp8_done) {
      if (head.is_fitq2) {
        impl_->run_shared_head_fitq2(head, impl_->d_x_norm, n_draft, impl_->d_logits);
      } else if (head.is_fitq1) {
        const bool head_a16 = head.fitq1_force_a16 || (head.fitq1_rot_in <= 1);
        const float* head_x_f32 = nullptr;
        if (head_a16) {
          if (head.fitq1_rot_in > 1 || head.d_fitq1_sign_in != nullptr) {
            vx::dense_fitq1::launch_m5_fitq1_rot_f32(
                impl_->d_x_norm, head.d_fitq1_sign_in, n_draft, s.n_embd, head.fitq1_rot_in,
                false, 0.0f, impl_->d_fitq1_rot_tmp, impl_->stream);
            head_x_f32 = impl_->d_fitq1_rot_tmp;
          } else {
            head_x_f32 = impl_->d_x_norm;
          }
        } else {
          vx::dense_fitq1::launch_m5_fitq1_rot_a8(
              impl_->d_x_norm, head.d_fitq1_sign_in, n_draft, s.n_embd, head.fitq1_rot_in,
              false, 0.0f, impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum,
              impl_->d_fitq1_rot_tmp, impl_->stream);
        }
        if (head.fitq1_is_plain8) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
              head.d_weight, head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_rot_out,
              impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
              n_draft, head.n_vocab, s.n_embd, head.n_vocab, /*add_to_y=*/false,
              /*exact_mode=*/head_a16, /*det_mode=*/false, impl_->d_logits, nullptr, impl_->stream);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_packed_linear(
              head.fitq1_code, reinterpret_cast<const uint32_t*>(head.d_weight),
              head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_unit, head.fitq1_c256,
              head.fitq1_rot_out,
              impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
              n_draft, head.n_vocab, s.n_embd, head.n_vocab, /*add_to_y=*/false,
              /*exact_mode=*/head_a16, /*det_mode=*/false, impl_->d_logits, nullptr, impl_->stream);
        }
      } else {
        impl_->ensure_shared_act(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_st, head_ada, head.fitq_sp);
        const __half* head_f16 = impl_->prepare_act_f16(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_ada);
        kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                            head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                            impl_->fitq_xq_dst(head_vtq, n_draft, head_ada, head.fitq_sp),
                                            impl_->d_x_rot, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                            /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            head_f16,
                                            /*force_wmma_fp16=*/false,
                                            impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
                                            head.fitq_sp, head_ada, head.scale2, /*allow_imma4=*/false,
                                            axd::spec::dflash2::volta_q4k_draft_tc(), head.d_row_scales);
      }
    }
    prof_add(prof_head_ms);

    prof_begin();
    if (fused_sp8_done) {
      // Zero-d_logits fused FITQ-SP8 LM-Argmax already populated `d_argmax[0..n_draft-1]`!
    } else if (impl_->has_selector) {
      // Note: `w_sel_hidden` was already computed above before the LM head.
      const int top_k = s.selector_top_k;
      if (!svd_topk_done) {
        const bool write_scaled = want_logits && (s.output_multiplier != 1.0f || s.final_logit_softcap > 0.0f);
        const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
        if (head.n_vocab <= kTopKChunks * 256 * 8) {
          k_topk_stage1<8><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, write_scaled,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        } else {
          k_topk_stage1<16><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, write_scaled,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        }
        if (top_k <= 16) {
          k_topk_stage2<8><<<n_draft, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
              top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
        } else {
          k_topk_stage2<16><<<n_draft, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
              top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
        }
      }

      if (want_ddtree && impl_->d_dd_compat != nullptr) {
        const dim3 cgrid(static_cast<unsigned>(n_draft), static_cast<unsigned>(top_k + 1));
        k_dflash2_selector_compat<<<cgrid, 256, 0, impl_->stream>>>(
            impl_->d_cand_ids, impl_->d_sel_hidden,
            impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
            impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
            head.n_vocab, n_draft, s.selector_rank, top_k,
            0, impl_->d_dd_compat, impl_->d_step_meta);
      }

      if (want_ddtree && !stochastic && impl_->d_dd_compat != nullptr) {
        k_dflash2_path_from_compat<<<1, 32, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_dd_compat,
            head.n_vocab, n_draft, top_k, impl_->d_argmax, want_prop ? impl_->d_proposal : nullptr);
      } else {
        k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
            impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
            impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
            head.n_vocab, n_draft, s.selector_rank, top_k,
            0, 0.0f, 0ULL,
            impl_->d_argmax,
            stochastic ? impl_->d_cand_probs : nullptr,
            want_prop ? impl_->d_proposal : nullptr,
            impl_->d_step_meta);
      }
    } else if (want_prop || stochastic || want_sparse_out || want_ddtree) {
      const int top_k = impl_->proposal_top_k_val;
      if (!svd_topk_done) {
        const bool write_scaled = want_logits && (s.output_multiplier != 1.0f || s.final_logit_softcap > 0.0f);
        const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
        if (head.n_vocab <= kTopKChunks * 256 * 8) {
          k_topk_stage1<8><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, write_scaled,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        } else {
          k_topk_stage1<16><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, write_scaled,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        }
        if (top_k <= 16) {
          k_topk_stage2<8><<<n_draft, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
              top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
        } else {
          k_topk_stage2<16><<<n_draft, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
              top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
        }
      }
      k_dflash1_build_proposal<<<1, 32, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
          head.n_vocab, n_draft, top_k,
          0.0f, 0ULL,
          impl_->d_argmax,
          stochastic ? impl_->d_cand_probs : nullptr,
          want_prop ? impl_->d_proposal : nullptr,
          impl_->d_step_meta);
    } else {
      kern::gpu::launch_logit_softcap_and_argmax(impl_->stream, impl_->d_logits, n_draft, head.n_vocab,
                                                 s.final_logit_softcap, impl_->d_argmax,
                                                 s.output_multiplier, /*need_scaled_logits=*/want_logits);
    }
    prof_add(prof_sel_ms);
  };

  bool launched_graph = false;
  if (!impl_->cuda_graph_disabled && !do_prof && !impl_->tp2_ffn.valid) {
    const bool want_sparse_key = (sparse_cand_ids_out != nullptr) || (sparse_cand_probs_out != nullptr && stochastic);
    DFlashGraphKey key{q_len, 1, n_draft, static_cast<uint8_t>(stochastic ? 1 : 0),
                       static_cast<uint8_t>(want_prop ? 1 : 0),
                       static_cast<uint8_t>(want_logits ? 1 : 0),
                       static_cast<uint8_t>(want_sparse_key ? 1 : 0),
                       static_cast<uint8_t>(want_ddtree ? 1 : 0)};
    DFlashGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_graphs) {
      if (g.key == key) { entry = &g; break; }
    }
    if (!entry && impl_->propose_graphs.size() < 24) {
      impl_->propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
      entry = &impl_->propose_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        const cudaError_t lerr = cudaGraphLaunch(entry->exec, impl_->stream);
        if (lerr == cudaSuccess) {
          launched_graph = true;
        } else {
          if (lerr != cudaErrorMemoryAllocation) AXD_DF_CK(lerr);
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_propose_gpu();
        launched_graph = true;
      } else {
        cudaError_t launch_err = cudaSuccess;
        cudaGraph_t graph = nullptr;
        {
          vx::gpu::ScopedStreamCapture cap(impl_->stream);
          if (cap.active) {
            emit_propose_gpu();
            const cudaError_t cap_end = cap.end(&graph);
            if (cap_end == cudaSuccess && graph != nullptr) {
              cudaGraphExec_t exec = nullptr;
              if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                (void)cudaGraphDestroy(graph);
                launch_err = cudaGraphLaunch(exec, impl_->stream);
                if (launch_err == cudaSuccess) {
                  entry->exec = exec;
                  launched_graph = true;
                } else {
                  (void)cudaGraphExecDestroy(exec);
                }
              } else {
                (void)cudaGraphDestroy(graph);
              }
            } else if (graph != nullptr) {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_graph) {
          if (launch_err != cudaSuccess && launch_err != cudaErrorMemoryAllocation) {
            AXD_DF_CK(launch_err);
          }
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_graph) emit_propose_gpu();
  if (use_tp2_head) {
    auto& tp2 = impl_->tp2_head;
    const int top_k = impl_->has_selector ? s.selector_top_k : impl_->proposal_top_k_val;
    const bool head_ada = head.adapair_s8;
    const auto h1 = impl_->target.shared_output_head_shard(1, nullptr);
    const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
    const size_t x_bytes = static_cast<size_t>(n_draft) * static_cast<size_t>(s.n_embd) * sizeof(__half);
    const size_t tk_elems = static_cast<size_t>(n_draft) * static_cast<size_t>(top_k);

    prof_begin();
    AXD_DF_CK(cudaEventRecord(tp2.ev_x_ready, impl_->stream));

    // GPU0 shard [0, n_vocab0)
    kern::gpu::launch_dense_linear_cuda(
        impl_->stream, head.type, head.d_weight, head.row_bytes,
        tp2.n_vocab0, s.n_embd, impl_->d_x_norm, s.n_embd,
        nullptr, impl_->d_x_rot, nullptr, n_draft, impl_->d_logits, tp2.n_vocab0,
        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
        impl_->d_x_rot_f16, /*force_wmma_fp16=*/false,
        impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
        head.fitq_sp, head_ada, head.scale2, /*allow_imma4=*/false,
        axd::spec::dflash2::volta_q4k_draft_tc(), head.d_row_scales);
    k_topk_stage1<8><<<s1_grid, 256, 0, impl_->stream>>>(
        impl_->d_logits, tp2.n_vocab0, top_k, s.output_multiplier, s.final_logit_softcap, false,
        impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
    k_topk_stage2<8><<<n_draft, 256, 0, impl_->stream>>>(
        impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
        top_k, tp2.r0_val, tp2.r0_idx, tp2.r0_lse, /*write_lse=*/true);

    // GPU1 shard [v1_off, v1_off + n_vocab1) in parallel
    AXD_DF_CK(cudaSetDevice(tp2.dev1));
    AXD_DF_CK(cudaStreamWaitEvent(tp2.r1_stream, tp2.ev_x_ready, 0));
    AXD_DF_CK(cudaMemcpyPeerAsync(tp2.r1_x_f16, tp2.dev1, impl_->d_x_rot_f16, impl_->device,
                                  x_bytes, tp2.r1_stream));
    kern::gpu::launch_dense_linear_cuda(
        tp2.r1_stream, h1.type, h1.d_weight, h1.row_bytes,
        tp2.n_vocab1, s.n_embd, nullptr, s.n_embd,
        nullptr, nullptr, nullptr, n_draft, tp2.r1_logits, tp2.n_vocab1,
        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
        tp2.r1_x_f16, /*force_wmma_fp16=*/false,
        nullptr, 0,
        h1.fitq_sp, h1.adapair_s8, h1.scale2, /*allow_imma4=*/false,
        axd::spec::dflash2::volta_q4k_draft_tc(), h1.d_row_scales);
    k_topk_stage1<8><<<s1_grid, 256, 0, tp2.r1_stream>>>(
        tp2.r1_logits, tp2.n_vocab1, top_k, s.output_multiplier, s.final_logit_softcap, false,
        tp2.r1_s1_val, tp2.r1_s1_idx, tp2.r1_s1_lse);
    k_topk_stage2<8><<<n_draft, 256, 0, tp2.r1_stream>>>(
        tp2.r1_s1_val, tp2.r1_s1_idx, tp2.r1_s1_lse,
        top_k, tp2.r1_val, tp2.r1_idx, tp2.r1_lse, /*write_lse=*/true);
    AXD_DF_CK(cudaMemcpyPeerAsync(tp2.r0_recv_val, impl_->device, tp2.r1_val, tp2.dev1,
                                  tk_elems * sizeof(float), tp2.r1_stream));
    AXD_DF_CK(cudaMemcpyPeerAsync(tp2.r0_recv_idx, impl_->device, tp2.r1_idx, tp2.dev1,
                                  tk_elems * sizeof(int32_t), tp2.r1_stream));
    AXD_DF_CK(cudaMemcpyPeerAsync(tp2.r0_recv_lse, impl_->device, tp2.r1_lse, tp2.dev1,
                                  static_cast<size_t>(n_draft) * sizeof(float), tp2.r1_stream));
    AXD_DF_CK(cudaEventRecord(tp2.ev_r1_done, tp2.r1_stream));
    AXD_DF_CK(cudaSetDevice(impl_->device));

    AXD_DF_CK(cudaStreamWaitEvent(impl_->stream, tp2.ev_r1_done, 0));
    k_merge_tp2_topk<<<n_draft, 32, 0, impl_->stream>>>(
        tp2.r0_val, tp2.r0_idx, tp2.r0_lse,
        tp2.r0_recv_val, tp2.r0_recv_idx, tp2.r0_recv_lse,
        tp2.v1_off, top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
    prof_add(prof_head_ms);

    prof_begin();
    if (impl_->has_selector) {
      if (want_ddtree && impl_->d_dd_compat != nullptr) {
        const dim3 cgrid(static_cast<unsigned>(n_draft), static_cast<unsigned>(top_k + 1));
        k_dflash2_selector_compat<<<cgrid, 256, 0, impl_->stream>>>(
            impl_->d_cand_ids, impl_->d_sel_hidden,
            impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
            impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
            head.n_vocab, n_draft, s.selector_rank, top_k,
            0, impl_->d_dd_compat, impl_->d_step_meta);
      }
      if (want_ddtree && !stochastic && impl_->d_dd_compat != nullptr) {
        k_dflash2_path_from_compat<<<1, 32, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_dd_compat,
            head.n_vocab, n_draft, top_k, impl_->d_argmax, want_prop ? impl_->d_proposal : nullptr);
      } else {
        k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
            impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
            impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
            head.n_vocab, n_draft, s.selector_rank, top_k,
            0, 0.0f, 0ULL,
            impl_->d_argmax,
            stochastic ? impl_->d_cand_probs : nullptr,
            want_prop ? impl_->d_proposal : nullptr,
            impl_->d_step_meta);
      }
    } else {
      k_dflash1_build_proposal<<<1, 32, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
          head.n_vocab, n_draft, top_k,
          0.0f, 0ULL,
          impl_->d_argmax,
          stochastic ? impl_->d_cand_probs : nullptr,
          want_prop ? impl_->d_proposal : nullptr,
          impl_->d_step_meta);
    }
    prof_add(prof_sel_ms);
  }
  if (do_prof) {
    (void)cudaEventDestroy(pev_start);
    (void)cudaEventDestroy(pev_end);
    impl_->profile_dflash_printed = true;
    std::fprintf(stderr,
                 "[DFLASH-PROF] q_len=%d n_draft=%d | attn=%.3fms ffn=%.3fms head=%.3fms sel=%.3fms | sum=%.3fms\n",
                 q_len, n_draft, prof_attn_ms, prof_ffn_ms, prof_head_ms, prof_sel_ms,
                 prof_attn_ms + prof_ffn_ms + prof_head_ms + prof_sel_ms);
  }

  {
    const int top_k = impl_->proposal_top_k_val;
    if (proposal_out) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_pin, impl_->d_proposal,
                                sizeof(DFlashProposal), cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_ids_out || want_ddtree) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_cand_ids_pin, impl_->d_cand_ids,
                                static_cast<size_t>(n_draft * top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (want_ddtree) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_cand_unary_pin, impl_->d_cand_unary,
                                static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_row_mass_pin, impl_->d_row_mass,
                                static_cast<size_t>(n_draft) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
      if (impl_->has_selector && impl_->d_dd_compat != nullptr) {
        const size_t compat_elems = static_cast<size_t>(n_draft) * (top_k + 1) * top_k;
        AXD_DF_CK(cudaMemcpyAsync(impl_->h_dd_compat_pin, impl_->d_dd_compat,
                                  compat_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->stream));
      }
    }
    if (sparse_cand_probs_out && stochastic) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_cand_probs_pin, impl_->d_cand_probs,
                                static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
  }

  if (draft_tokens_out && !proposal_out) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(n_draft) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (logits_out) {
    AXD_DF_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(n_draft) * head.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
  impl_->async_ingest_pending = false;

  {
    const int top_k = impl_->proposal_top_k_val;
    if (sparse_cand_ids_out) {
      std::memcpy(sparse_cand_ids_out, impl_->h_cand_ids_pin,
                  static_cast<size_t>(n_draft * top_k) * sizeof(int32_t));
    }
    if (ddtree_out) {
      if (want_ddtree) {
        ddtree_out->depth = n_draft;
        ddtree_out->top_k = top_k;
        ddtree_out->has_compat = (impl_->has_selector && impl_->d_dd_compat != nullptr) ? 1 : 0;
        std::memcpy(ddtree_out->cand_ids, impl_->h_cand_ids_pin,
                    static_cast<size_t>(n_draft * top_k) * sizeof(int32_t));
        std::memcpy(ddtree_out->cand_unary, impl_->h_cand_unary_pin,
                    static_cast<size_t>(n_draft * top_k) * sizeof(float));
        std::memcpy(ddtree_out->row_mass, impl_->h_row_mass_pin,
                    static_cast<size_t>(n_draft) * sizeof(float));
        if (ddtree_out->has_compat) {
          const size_t compat_elems = static_cast<size_t>(n_draft) * (top_k + 1) * top_k;
          std::memcpy(ddtree_out->compat, impl_->h_dd_compat_pin, compat_elems * sizeof(float));
        }
      } else {
        ddtree_out->depth = 0;
        ddtree_out->top_k = 0;
        ddtree_out->has_compat = 0;
      }
    }
    if (sparse_cand_probs_out && stochastic) {
      std::memcpy(sparse_cand_probs_out, impl_->h_cand_probs_pin,
                  static_cast<size_t>(n_draft * top_k) * sizeof(float));
    }
  }
  if (proposal_out) {
    *proposal_out = *impl_->h_proposal_pin;
    if (draft_tokens_out) {
      std::memcpy(draft_tokens_out, proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
    }
  } else if (draft_tokens_out) {
    std::memcpy(draft_tokens_out, impl_->h_argmax_pin, static_cast<size_t>(n_draft) * sizeof(int32_t));
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms = ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

void DFlashDrafter::propose_chained_continuation(int32_t root_token,
                                                 std::span<const int32_t> prefix_draft_tokens,
                                                 int tail_draft_count,
                                                 int32_t* tail_tokens_out,
                                                 DFlashProposal* tail_proposal_out) {
  if (tail_draft_count <= 0 || prefix_draft_tokens.empty() || impl_->tp2_ffn.valid) return;
  const int k_pfx = 1 + static_cast<int>(prefix_draft_tokens.size());
  if (k_pfx >= engine::kMaxSpecWindow) return;
  const int n_draft = std::min({tail_draft_count, impl_->spec.block_size - 1, engine::kMaxSpecWindow - k_pfx});
  if (n_draft <= 0) return;
  const int q_len = k_pfx + n_draft;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int spec_margin = dflash2::kv_max_proposal_margin(
      s.block_size, /*supports_chain2=*/false, engine::kMaxSpecWindow);
  const int start = impl_->committed_len;
  int swa_ring = -1;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (lg.is_sliding) {
      if (swa_ring < 0) swa_ring = lg.swa_ring_cap;
      if (lg.swa_ring_cap + q_len > lg.kv_cap_tokens) return;
    } else if (start < 0 || start + q_len > lg.kv_cap_tokens) {
      return;
    }
  }
  if (swa_ring < 0) swa_ring = std::max(s.sliding_window, 512);
  const int full_eff_swa_chain = dflash2::kv_effective_sliding_window(
      s.sliding_window, swa_ring, impl_->max_context + engine::kMaxSpecWindow, spec_margin);

  // Stage `[root_token, prefix_draft_tokens...]` embeddings into pinned buffer & copy to `d_x[0..k_pfx-1]`:
  impl_->target.dequant_token_embedding(root_token, impl_->h_root_embd_pin, impl_->eff_embd_scale);
  for (size_t i = 0; i < prefix_draft_tokens.size(); ++i) {
    impl_->target.dequant_token_embedding(
        prefix_draft_tokens[i],
        impl_->h_root_embd_pin + (1 + i) * static_cast<size_t>(s.n_embd),
        impl_->eff_embd_scale);
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                            static_cast<size_t>(k_pfx) * s.n_embd * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream));

  // Clean in-context prefix mask (`0 .. k_pfx - 2` attend only to KV + concrete prefix `0 .. k_pfx - 1`, zero [MASK] pollution!),
  // while Block 2 (`[prefix.back(), mask x n_draft]` at `k_pfx - 1 .. q_len - 1`) forms an exact bidirectional diffusion window!
  const uint32_t pfx_mask = (k_pfx >= 32) ? 0xFFFFFFFFu : ((1u << k_pfx) - 1u);
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  impl_->h_step_meta_pin->prefix_len = start;
  impl_->h_step_meta_pin->root_token = prefix_draft_tokens.back();
  impl_->h_step_meta_pin->temperature = 0.0f;
  impl_->h_step_meta_pin->rng_seed = 0ULL;
  impl_->slot_max_written_end[0] = std::max(impl_->slot_max_written_end[0], start + q_len);
  impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];
  const int mvp_chain = impl_->slot_min_valid_pos[0];
  const int min_attn_pos_chain = (mvp_chain > 0) ? (mvp_chain + full_eff_swa_chain - 1) : 0;
  for (int m = 0; m < q_len; ++m) {
    const int pm = start + m;
    impl_->h_step_meta_pin->positions[m] = pm;
    impl_->h_step_meta_pin->attn_positions[m] = (mvp_chain > 0) ? std::max(pm, min_attn_pos_chain) : pm;
    impl_->h_step_meta_pin->slots_swa[m] = swa_ring + m;
    impl_->h_step_meta_pin->bidir_mask[m] = (m < k_pfx - 1) ? pfx_mask : full_mask;
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;
  const bool want_prop = (tail_proposal_out != nullptr);
  const auto head = impl_->target.shared_output_head_rank(impl_->tp_rank);

  auto emit_chain_gpu = [&]() {
    const int mask_elems = n_draft * s.n_embd;
    k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_mask_embd, s.n_embd, n_draft, impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd);

    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];

      const float* d_attn_in = impl_->d_x_norm;
      const bool q_is_tr = df_is_trellis128(lg.wq.type);
      const bool q_is_vtq = df_is_vtq(lg.wq.type);
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 cproj_tr, cproj_vtq, lg.w_attn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_tr) impl_->quant_act(d_attn_in, s.n_embd, q_len, q_is_vtq, lg.wq.fitq_sp);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 q_is_tr, q_is_vtq, lg.wq.fitq_sp);
      }

      DFlashSharedActState attn_st;
      impl_->seed_shared_act_state(lg.wq.type, q_len, lg.wq.fitq_sp, attn_st);
      impl_->ensure_shared_act(lg.wq.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wq.fitq_sp);
      impl_->linear_prequant(lg.wq, d_attn_in, q_len, impl_->d_q);
      if (lg.wkv.d_ptr != nullptr) {
        impl_->ensure_shared_act(lg.wkv.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wkv.fitq_sp);
        impl_->linear_prequant_2seg(lg.wkv, d_attn_in, q_len, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim());
      } else {
        impl_->ensure_shared_act(lg.wk.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wk.fitq_sp);
        impl_->linear_prequant(lg.wk, d_attn_in, q_len, impl_->d_k_raw);
        impl_->ensure_shared_act(lg.wv.type, d_attn_in, s.n_embd, q_len, attn_st, lg.wv.fitq_sp);
        impl_->linear_prequant(lg.wv, d_attn_in, q_len, impl_->d_v_raw);
      }

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          impl_->stream, prep_grid,
          impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
          s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
          /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
          impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

      const int chain_swa_win = lg.is_sliding
                                    ? dflash2::kv_effective_sliding_window(
                                          s.sliding_window, lg.swa_ring_cap,
                                          impl_->max_context + engine::kMaxSpecWindow, spec_margin)
                                    : 0;
      kern::gpu::launch_flash_attention<false>(
          impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache,
          q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, /*softcap=*/0.0f,
          lg.is_sliding, chain_swa_win, ring_or_cap,
          lg.is_sliding ? impl_->d_attn_positions : impl_->d_positions, d_slots,
          lg.is_causal ? nullptr : impl_->d_bidir_mask,
          impl_->d_attn_out,
          nullptr, nullptr,
          &impl_->d_step_meta->prefix_len);

      if (lg.has_attn_conv) {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true);
      } else {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_x, /*accumulate=*/true);
      }

      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_ada = lg.w_gate_up.d_ptr ? lg.w_gate_up.fitq_sp : lg.ffn_gate.fitq_sp;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 fproj_tr, fproj_vtq, lg.w_ffn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_tr) impl_->quant_act(d_ffn_in, s.n_embd, q_len, gu_is_vtq, gu_ada);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm,
                                 gu_is_tr, gu_is_vtq, gu_ada);
      }

      DFlashSharedActState ffn_st;
      impl_->seed_shared_act_state(gu_t, q_len, gu_ada, ffn_st);
      if (lg.w_gate_up.d_ptr != nullptr) {
        impl_->ensure_shared_act(lg.w_gate_up.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.w_gate_up.fitq_sp);
        impl_->linear_prequant_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff);
      } else {
        impl_->ensure_shared_act(lg.ffn_gate.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.ffn_gate.fitq_sp);
        impl_->linear_prequant(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf);
        impl_->ensure_shared_act(lg.ffn_up.type, d_ffn_in, s.n_embd, q_len, ffn_st, lg.ffn_up.fitq_sp);
        impl_->linear_prequant(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf);
      }

      const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
      const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
      if (down_is_tr && (s.n_ff % 128 == 0)) {
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           q_len, s.n_ff, /*is_geglu=*/false,
                                           /*d_h_opt=*/nullptr,
                                           impl_->fitq_xq_dst(down_is_vtq, q_len, lg.ffn_down.fitq_sp),
                                           nullptr, nullptr,
                                           impl_->fitq_f16_dst(down_is_vtq, q_len, lg.ffn_down.fitq_sp),
                                           down_is_vtq, lg.ffn_down.fitq_sp);
        if (lg.has_ffn_conv) {
          impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
        } else {
          impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_x, /*accumulate=*/true);
        }
      } else {
        const int glu_tot = q_len * s.n_ff;
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false, impl_->d_gate_buf);
        if (lg.has_ffn_conv) {
          impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
        } else {
          impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_x, /*accumulate=*/true);
        }
      }

      if (lg.has_ffn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true);
      }
    }

    // Evaluate `dflash.norm + w_sel_hidden + Shared LM Head + TopK + Selector/Proposal` ONLY on the `n_draft` tail rows `k_pfx .. q_len - 1`!
    const bool head_is_fitq_any = head.is_fitq1 || head.is_fitq2;
    const bool head_tr = (!head_is_fitq_any) && df_is_trellis128(head.type);
    const bool head_vtq = (!head_is_fitq_any) && df_is_vtq(head.type);
    const bool sel_tr = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_trellis128(impl_->w_sel_hidden.type);
    const bool sel_vtq = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_vtq(impl_->w_sel_hidden.type);
    const bool head_ada = head_vtq ? head.adapair_s8 : true;
    DFlashSharedActState head_st;
    if (impl_->has_selector) {
      impl_->rmsnorm_and_quant(impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd,
                               impl_->d_output_norm, s.n_embd, n_draft,
                               impl_->d_x_norm, sel_tr, sel_vtq, impl_->w_sel_hidden.fitq_sp);
      impl_->seed_shared_act_state(impl_->w_sel_hidden.type, n_draft, impl_->w_sel_hidden.fitq_sp, head_st);
      impl_->ensure_shared_act(impl_->w_sel_hidden.type, impl_->d_x_norm, s.n_embd, n_draft,
                               head_st, impl_->w_sel_hidden.fitq_sp);
      impl_->linear_prequant(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden);
    } else {
      impl_->rmsnorm_and_quant(impl_->d_x + static_cast<size_t>(k_pfx) * s.n_embd,
                               impl_->d_output_norm, s.n_embd, n_draft,
                               impl_->d_x_norm, head_tr, head_vtq, head_ada);
      if (!head_is_fitq_any) {
        impl_->seed_shared_act_state(head.type, n_draft, head_ada, head_st);
      }
    }

    if (head.is_fitq2) {
      impl_->run_shared_head_fitq2(head, impl_->d_x_norm, n_draft, impl_->d_logits);
    } else if (head.is_fitq1) {
      const bool head_a16 = head.fitq1_force_a16 || (head.fitq1_rot_in <= 1);
      const float* head_x_f32 = nullptr;
      if (head_a16) {
        if (head.fitq1_rot_in > 1 || head.d_fitq1_sign_in != nullptr) {
          vx::dense_fitq1::launch_m5_fitq1_rot_f32(
              impl_->d_x_norm, head.d_fitq1_sign_in, n_draft, s.n_embd, head.fitq1_rot_in,
              false, 0.0f, impl_->d_fitq1_rot_tmp, impl_->stream);
          head_x_f32 = impl_->d_fitq1_rot_tmp;
        } else {
          head_x_f32 = impl_->d_x_norm;
        }
      } else {
        vx::dense_fitq1::launch_m5_fitq1_rot_a8(
            impl_->d_x_norm, head.d_fitq1_sign_in, n_draft, s.n_embd, head.fitq1_rot_in,
            false, 0.0f, impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum,
            impl_->d_fitq1_rot_tmp, impl_->stream);
      }
      if (head.fitq1_is_plain8) {
        vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
            head.d_weight, head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_rot_out,
            impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
            n_draft, head.n_vocab, s.n_embd, head.n_vocab, /*add_to_y=*/false,
            /*exact_mode=*/head_a16, /*det_mode=*/false, impl_->d_logits, nullptr, impl_->stream);
      } else {
        vx::dense_fitq1::launch_m5_fitq1_packed_linear(
            head.fitq1_code, reinterpret_cast<const uint32_t*>(head.d_weight),
            head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_unit, head.fitq1_c256,
            head.fitq1_rot_out,
            impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
            n_draft, head.n_vocab, s.n_embd, head.n_vocab, /*add_to_y=*/false,
            /*exact_mode=*/head_a16, /*det_mode=*/false, impl_->d_logits, nullptr, impl_->stream);
      }
    } else {
      impl_->ensure_shared_act(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_st, head_ada, head.fitq_sp);
      const __half* head_f16 = impl_->prepare_act_f16(head.type, impl_->d_x_norm, s.n_embd, n_draft, head_ada);
      kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                          head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                          impl_->fitq_xq_dst(head_vtq, n_draft, head_ada, head.fitq_sp),
                                          impl_->d_x_rot, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                          /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          head_f16,
                                          /*force_wmma_fp16=*/false,
                                          impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
                                          head.fitq_sp, head_ada, head.scale2,
                                          /*allow_imma4=*/false, axd::spec::dflash2::volta_q4k_draft_tc(),
                                          head.d_row_scales);
    }

    const int top_k = impl_->proposal_top_k_val;
    const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
    if (head.n_vocab <= kTopKChunks * 256 * 8) {
      k_topk_stage1<8><<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, false,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
    } else {
      k_topk_stage1<16><<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, false,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
    }
    if (top_k <= 16) {
      k_topk_stage2<8><<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
    } else {
      k_topk_stage2<16><<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
    }
    if (impl_->has_selector) {
      k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
          impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
          impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
          head.n_vocab, n_draft, s.selector_rank, top_k,
          0, 0.0f, 0ULL, impl_->d_argmax, nullptr,
          want_prop ? impl_->d_proposal : nullptr, impl_->d_step_meta);
    } else {
      k_dflash1_build_proposal<<<1, 32, 0, impl_->stream>>>(
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
          head.n_vocab, n_draft, top_k, 0.0f, 0ULL, impl_->d_argmax, nullptr,
          want_prop ? impl_->d_proposal : nullptr, impl_->d_step_meta);
    }
  };

  bool launched_graph = false;
  if (!impl_->cuda_graph_disabled) {
    DFlashGraphKey key{q_len, k_pfx, n_draft, 0, static_cast<uint8_t>(want_prop ? 1 : 0), 0, 0};
    DFlashGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_graphs) {
      if (g.key == key) { entry = &g; break; }
    }
    if (!entry && impl_->propose_graphs.size() < 24) {
      impl_->propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
      entry = &impl_->propose_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        const cudaError_t lerr = cudaGraphLaunch(entry->exec, impl_->stream);
        if (lerr == cudaSuccess) {
          launched_graph = true;
        } else {
          if (lerr != cudaErrorMemoryAllocation) AXD_DF_CK(lerr);
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_chain_gpu();
        launched_graph = true;
      } else {
        cudaError_t launch_err = cudaSuccess;
        cudaGraph_t graph = nullptr;
        {
          vx::gpu::ScopedStreamCapture cap(impl_->stream);
          if (cap.active) {
            emit_chain_gpu();
            const cudaError_t cap_end = cap.end(&graph);
            if (cap_end == cudaSuccess && graph != nullptr) {
              cudaGraphExec_t exec = nullptr;
              if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                (void)cudaGraphDestroy(graph);
                launch_err = cudaGraphLaunch(exec, impl_->stream);
                if (launch_err == cudaSuccess) {
                  entry->exec = exec;
                  launched_graph = true;
                } else {
                  (void)cudaGraphExecDestroy(exec);
                }
              } else {
                (void)cudaGraphDestroy(graph);
              }
            } else if (graph != nullptr) {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_graph) {
          if (launch_err != cudaSuccess && launch_err != cudaErrorMemoryAllocation) {
            AXD_DF_CK(launch_err);
          }
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_graph) emit_chain_gpu();

  if (tail_proposal_out) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_pin, impl_->d_proposal,
                              sizeof(DFlashProposal), cudaMemcpyDeviceToHost, impl_->stream));
  } else if (tail_tokens_out) {
    AXD_DF_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(n_draft) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;

  if (tail_proposal_out) {
    *tail_proposal_out = *impl_->h_proposal_pin;
    if (tail_tokens_out) {
      std::memcpy(tail_tokens_out, tail_proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
    }
  } else if (tail_tokens_out) {
    std::memcpy(tail_tokens_out, impl_->h_argmax_pin, static_cast<size_t>(n_draft) * sizeof(int32_t));
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms += ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

void DFlashDrafter::propose_batch(std::span<const BatchDraftRequest> reqs,
                                  std::vector<BatchDraftResult>& outs,
                                  bool want_proposals) {
  const int C = static_cast<int>(reqs.size());
  outs.assign(static_cast<size_t>(C), BatchDraftResult{});
  if (C <= 0) return;

  if (!peer_r1_) {
    propose_batch_single(reqs, outs, want_proposals, /*record_stats=*/true);
    return;
  }
  if (C == 1 && reqs[0].slot_id == 0 && !peer_r1_->impl_->async_ingest_pending) {
    propose_batch_single(reqs, outs, want_proposals, /*record_stats=*/true);
    return;
  }

  std::vector<BatchDraftRequest> reqs0, reqs1;
  std::vector<int> idx0, idx1;
  reqs0.reserve(static_cast<size_t>(C));
  reqs1.reserve(static_cast<size_t>(C));
  idx0.reserve(static_cast<size_t>(C));
  idx1.reserve(static_cast<size_t>(C));
  for (int i = 0; i < C; ++i) {
    const auto& r = reqs[static_cast<size_t>(i)];
    if (r.slot_id < 0 || r.slot_id >= total_max_slots_) {
      vx::fail("DFlashDrafter::propose_batch: slot_id {} out of [0, {})", r.slot_id, total_max_slots_);
    }
    BatchDraftRequest rm = r;
    rm.slot_id = r.slot_id >> 1;
    if (r.slot_id & 1) {
      reqs1.push_back(rm);
      idx1.push_back(i);
    } else {
      reqs0.push_back(rm);
      idx0.push_back(i);
    }
  }
  std::vector<BatchDraftResult> outs0, outs1;
  const auto t0 = std::chrono::steady_clock::now();
  impl_->target.tp2_executor()->run_both([&](int r) {
    if (r == 0) {
      if (!reqs0.empty()) {
        propose_batch_single(reqs0, outs0, want_proposals, /*record_stats=*/false);
      } else if (impl_->async_ingest_pending) {
        AXD_DF_CK(cudaSetDevice(impl_->device));
        AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
        impl_->row_idx_event_pending = false;
        impl_->async_ingest_pending = false;
      }
    } else {
      if (!reqs1.empty()) {
        peer_r1_->propose_batch_single(reqs1, outs1, want_proposals, /*record_stats=*/false);
      } else if (peer_r1_->impl_->async_ingest_pending) {
        peer_r1_->sync_stream();
      }
    }
  });
  for (size_t k = 0; k < idx0.size(); ++k) outs[static_cast<size_t>(idx0[k])] = std::move(outs0[k]);
  for (size_t k = 0; k < idx1.size(); ++k) outs[static_cast<size_t>(idx1[k])] = std::move(outs1[k]);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms = ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

void DFlashDrafter::propose_batch_single(std::span<const BatchDraftRequest> reqs,
                                         std::vector<BatchDraftResult>& outs,
                                         bool want_proposals,
                                         bool record_stats) {
  const int C = static_cast<int>(reqs.size());
  outs.assign(static_cast<size_t>(C), BatchDraftResult{});
  if (C <= 0) return;

  // Fast path: single request on slot 0 delegates directly to CUDA-Graph `propose_block`!
  if (C == 1 && reqs[0].slot_id == 0) {
    const auto& r = reqs[0];
    if (r.verify_size <= 1) {
      if (impl_->async_ingest_pending) {
        AXD_DF_CK(cudaSetDevice(impl_->device));
        AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
        impl_->row_idx_event_pending = false;
        impl_->async_ingest_pending = false;
      }
      return;
    }
    const int q_len = std::min(r.verify_size, impl_->spec.block_size);
    const int n_draft = (r.max_draft_out > 0 && r.max_draft_out < (q_len - 1)) ? r.max_draft_out : (q_len - 1);
    auto& o = outs[0];
    o.n_draft = n_draft;
    int32_t* cid_ptr = nullptr;
    float* cpr_ptr = nullptr;
    if (impl_->has_selector && r.temperature > 0.0f) {
      o.sparse_cand_ids.resize(static_cast<size_t>(n_draft * impl_->spec.selector_top_k));
      o.sparse_cand_probs.resize(static_cast<size_t>(n_draft * impl_->spec.selector_top_k));
      cid_ptr = o.sparse_cand_ids.data();
      cpr_ptr = o.sparse_cand_probs.data();
    }
    propose_block(r.root_token, r.verify_size, o.tokens, nullptr,
                  r.temperature, r.rng_seed, cid_ptr, cpr_ptr,
                  want_proposals ? &o.proposal : nullptr, r.max_draft_out);
    return;
  }

  if (impl_->max_slots <= 1) {
    vx::fail("DFlashDrafter::propose_batch: C={} requires drafter initialized with max_slots > 1", C);
  }
  if (C > impl_->max_slots) {
    vx::fail("DFlashDrafter::propose_batch: C={} > max_slots={}", C, impl_->max_slots);
  }

  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));
  const auto& s = impl_->spec;

  int Q_tot = 0;
  int N_draft_tot = 0;
  int max_seq_q = 0;
  int max_prefix = 0;
  bool any_stochastic = false;

  int q_lens[engine::kMaxBatchSlots] = {};
  int n_drafts[engine::kMaxBatchSlots] = {};
  DFlashBatchMeta& bm = *impl_->h_batch_meta_pin;

  const int swa_ring = (impl_->uniform_swa_ring_cap > 0) ? impl_->uniform_swa_ring_cap : std::max(s.sliding_window, 512);
  const int swa_stride = impl_->uniform_swa_slot_stride;
  const int glob_stride = impl_->uniform_glob_slot_stride;
  const int batch_spec_margin = dflash2::kv_max_proposal_margin(
      s.block_size, /*supports_chain2=*/false, engine::kMaxSpecWindow);
  const int full_eff_swa_batch = dflash2::kv_effective_sliding_window(
      s.sliding_window, swa_ring, impl_->max_context + engine::kMaxSpecWindow, batch_spec_margin);

  for (int i = 0; i < C; ++i) {
    const auto& r = reqs[static_cast<size_t>(i)];
    if (r.slot_id < 0 || r.slot_id >= impl_->max_slots) {
      vx::fail("DFlashDrafter::propose_batch: slot_id {} out of [0, {})", r.slot_id, impl_->max_slots);
    }
    const int ql = std::clamp(r.verify_size, 2, s.block_size);
    if (ql > batch_spec_margin) {
      vx::fail("DFlashDrafter::propose_batch: q_len {} exceeds max_proposal_margin {}", ql, batch_spec_margin);
    }
    const int nd = (r.max_draft_out > 0 && r.max_draft_out < (ql - 1)) ? r.max_draft_out : (ql - 1);
    const int start = impl_->slot_committed[static_cast<size_t>(r.slot_id)];
    for (int l = 0; l < s.n_layer; ++l) {
      const auto& lg = impl_->layers[static_cast<size_t>(l)];
      if (lg.is_sliding) {
        if (lg.swa_ring_cap < ql) {
          vx::fail("DFlashDrafter::propose_batch: SWA ring cap {} < q_len {} at layer {}",
                   lg.swa_ring_cap, ql, l);
        }
      } else if (start < 0 || start + ql > lg.kv_cap_tokens) {
        vx::fail("DFlashDrafter::propose_batch: context overflow on slot {} layer {} ({}+{} > {})",
                 r.slot_id, l, start, ql, lg.kv_cap_tokens);
      }
    }
    q_lens[i] = ql;
    n_drafts[i] = nd;
    outs[static_cast<size_t>(i)].n_draft = nd;

    bm.seqs_swa[i] = kern::gpu::BatchSeqDesc{Q_tot, ql, r.slot_id * swa_stride, start};
    bm.seqs_glob[i] = kern::gpu::BatchSeqDesc{Q_tot, ql, r.slot_id * glob_stride, start};
    bm.sel_descs[i] = DFlashBatchSelDesc{N_draft_tot, nd, r.root_token, r.temperature, r.rng_seed};
    if (r.temperature > 0.0f) any_stochastic = true;

    impl_->target.dequant_token_embedding(
        r.root_token, impl_->h_batch_roots_pin + static_cast<size_t>(i) * s.n_embd, impl_->eff_embd_scale);

    Q_tot += ql;
    N_draft_tot += nd;
    max_seq_q = std::max(max_seq_q, ql);
    max_prefix = std::max(max_prefix, start);
  }

  if (Q_tot > impl_->max_draft_q) {
    vx::fail("DFlashDrafter::propose_batch: total Q={} exceeds max_draft_q={}", Q_tot, impl_->max_draft_q);
  }

  int q_off = 0;
  int d_off = 0;
  for (int i = 0; i < C; ++i) {
    const int sid = reqs[static_cast<size_t>(i)].slot_id;
    const int ql = q_lens[i];
    const int nd = n_drafts[i];
    const int start = impl_->slot_committed[static_cast<size_t>(sid)];
    impl_->slot_max_written_end[static_cast<size_t>(sid)] =
        std::max(impl_->slot_max_written_end[static_cast<size_t>(sid)], start + ql);
    if (sid == 0) impl_->max_written_end_since_reset = impl_->slot_max_written_end[0];
    const uint32_t full_mask = (ql >= 32) ? 0xFFFFFFFFu : ((1u << ql) - 1u);
    const int base_swa = sid * swa_stride;
    const int base_glob = sid * glob_stride;
    const int mvp_i = impl_->slot_min_valid_pos[static_cast<size_t>(sid)];
    const int min_attn_pos_i = (mvp_i > 0) ? (mvp_i + full_eff_swa_batch - 1) : 0;
    for (int j = 0; j < ql; ++j) {
      const int gi = q_off + j;
      const int pm = start + j;
      bm.pos[gi] = pm;
      // Per-slot SWA floor clamping without cross-slot contamination or off-by-`j` clipping!
      bm.attn_pos[gi] = (mvp_i > 0) ? std::max(pm, min_attn_pos_i) : pm;
      bm.slots_swa[gi] = base_swa + df_ring_wrap(pm, swa_ring);
      bm.slots_glob[gi] = base_glob + pm;
      bm.bidir_mask[gi] = full_mask;
      bm.tok_seq[gi] = i;
      bm.tok_start[gi] = q_off;
    }
    for (int j = 0; j < nd; ++j) {
      bm.draft_rows[d_off + j] = q_off + 1 + j;
    }
    q_off += ql;
    d_off += nd;
  }

  // Only 2 pinned async H2D transfers total (roots + contiguous DFlashBatchMeta -> 0 pageable host syncs!):
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_batch_roots, impl_->h_batch_roots_pin,
                            static_cast<size_t>(C) * s.n_embd * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_batch_meta, impl_->h_batch_meta_pin,
                            sizeof(DFlashBatchMeta), cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int emb_elems = Q_tot * s.n_embd;
  const int conv_blocks = (Q_tot * s.n_embd + 255) / 256;
  const auto head = impl_->target.shared_output_head_rank(impl_->tp_rank);
  const bool head_is_fitq_any = head.is_fitq1 || head.is_fitq2;
  const bool sel_tr = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_trellis128(impl_->w_sel_hidden.type);
  const bool sel_vtq = impl_->has_selector && !impl_->w_sel_hidden.is_fitq2 && df_is_vtq(impl_->w_sel_hidden.type);
  const bool head_tr = (!head_is_fitq_any) && df_is_trellis128(head.type);
  const bool head_vtq = (!head_is_fitq_any) && df_is_vtq(head.type);
  const int top_k = s.selector_top_k;

  const int prof_bit = (C <= 1) ? 1 : ((C <= 4) ? 2 : ((C <= 8) ? 4 : 8));
  const bool do_prof = impl_->profile_dflash && ((impl_->batch_prof_printed_mask & prof_bit) == 0);
  cudaEvent_t pev_start = nullptr, pev_end = nullptr;
  float prof_body_ms = 0.0f, prof_head_ms = 0.0f, prof_topk_ms = 0.0f, prof_sel_ms = 0.0f;
  if (do_prof) {
    AXD_DF_CK(cudaEventCreate(&pev_start));
    AXD_DF_CK(cudaEventCreate(&pev_end));
  }
  auto prof_begin = [&]() {
    if (do_prof) AXD_DF_CK(cudaEventRecord(pev_start, impl_->stream));
  };
  auto prof_add = [&](float& acc) {
    if (do_prof) {
      AXD_DF_CK(cudaEventRecord(pev_end, impl_->stream));
      AXD_DF_CK(cudaEventSynchronize(pev_end));
      float dms = 0.0f;
      AXD_DF_CK(cudaEventElapsedTime(&dms, pev_start, pev_end));
      acc += dms;
    }
  };

  auto emit_batch_gpu = [&]() {
    prof_begin();
    k_scatter_batch_root_and_mask<<<(emb_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_batch_roots, impl_->d_mask_embd, impl_->d_batch_tok_seq, impl_->d_batch_tok_start,
        Q_tot, s.n_embd, impl_->d_x);

    // Run all 5 DFlash-2 Decoder Layers across the entire multi-slot batch in ONE pass!
    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];

      const float* d_attn_in = impl_->d_x_norm;
      const bool q_is_tr = df_is_trellis128(lg.wq.type);
      const bool q_is_vtq = df_is_vtq(lg.wq.type);
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, Q_tot, impl_->d_x_norm,
                                 cproj_tr, cproj_vtq, lg.w_attn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_attn_conv_proj, impl_->d_x_norm, Q_tot, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            Q_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp, false, impl_->d_batch_tok_start);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_tr) impl_->quant_act(d_attn_in, s.n_embd, Q_tot, q_is_vtq, lg.wq.fitq_sp);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, Q_tot, impl_->d_x_norm,
                                 q_is_tr, q_is_vtq, lg.wq.fitq_sp);
      }
      DFlashSharedActState attn_st;
      impl_->seed_shared_act_state(lg.wq.type, Q_tot, lg.wq.fitq_sp, attn_st);
      impl_->ensure_shared_act(lg.wq.type, d_attn_in, s.n_embd, Q_tot, attn_st, lg.wq.fitq_sp);
      impl_->linear_prequant(lg.wq, d_attn_in, Q_tot, impl_->d_q);
      if (lg.wkv.d_ptr != nullptr) {
        impl_->ensure_shared_act(lg.wkv.type, d_attn_in, s.n_embd, Q_tot, attn_st, lg.wkv.fitq_sp);
        impl_->linear_prequant_2seg(lg.wkv, d_attn_in, Q_tot, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim());
      } else {
        impl_->ensure_shared_act(lg.wk.type, d_attn_in, s.n_embd, Q_tot, attn_st, lg.wk.fitq_sp);
        impl_->linear_prequant(lg.wk, d_attn_in, Q_tot, impl_->d_k_raw);
        impl_->ensure_shared_act(lg.wv.type, d_attn_in, s.n_embd, Q_tot, attn_st, lg.wv.fitq_sp);
        impl_->linear_prequant(lg.wv, d_attn_in, Q_tot, impl_->d_v_raw);
      }

      const int32_t* d_slots = lg.is_sliding ? impl_->d_batch_slots_swa : impl_->d_batch_slots_glob;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      const int prep_items = Q_tot * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          impl_->stream, prep_grid,
          impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          Q_tot, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
          s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
          /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
          impl_->d_batch_pos, d_slots, lg.d_k_cache, lg.d_v_cache);

      const int eff_swa_win = lg.is_sliding
                                  ? dflash2::kv_effective_sliding_window(
                                        s.sliding_window, lg.swa_ring_cap, impl_->max_context + engine::kMaxSpecWindow,
                                        batch_spec_margin)
                                  : 0;
      kern::gpu::launch_flash_attention_batch<false>(
          impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache,
          Q_tot, lg.is_sliding ? impl_->d_batch_seqs_swa : impl_->d_batch_seqs_glob,
          impl_->d_batch_tok_seq, C, max_seq_q, max_prefix,
          s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, /*softcap=*/0.0f,
          lg.is_sliding, eff_swa_win, ring_or_cap,
          lg.is_sliding ? impl_->d_batch_attn_pos : impl_->d_batch_pos, d_slots,
          lg.is_causal ? nullptr : impl_->d_batch_bidir_mask,
          impl_->d_attn_out);

      if (lg.has_attn_conv) {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, Q_tot, impl_->d_proj_tmp);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
            Q_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true, impl_->d_batch_tok_start);
      } else {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, Q_tot, impl_->d_x, /*accumulate=*/true);
      }

      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_ada = lg.w_gate_up.d_ptr ? lg.w_gate_up.fitq_sp : lg.ffn_gate.fitq_sp;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, Q_tot, impl_->d_x_norm,
                                 fproj_tr, fproj_vtq, lg.w_ffn_conv_proj.fitq_sp);
        impl_->linear_prequant(lg.w_ffn_conv_proj, impl_->d_x_norm, Q_tot, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            Q_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp, false, impl_->d_batch_tok_start);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_tr) impl_->quant_act(d_ffn_in, s.n_embd, Q_tot, gu_is_vtq, gu_ada);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, Q_tot, impl_->d_x_norm,
                                 gu_is_tr, gu_is_vtq, gu_ada);
      }

      DFlashSharedActState ffn_st;
      impl_->seed_shared_act_state(gu_t, Q_tot, gu_ada, ffn_st);
      if (lg.w_gate_up.d_ptr != nullptr) {
        impl_->ensure_shared_act(lg.w_gate_up.type, d_ffn_in, s.n_embd, Q_tot, ffn_st, lg.w_gate_up.fitq_sp);
        impl_->linear_prequant_2seg(lg.w_gate_up, d_ffn_in, Q_tot, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff);
      } else {
        impl_->ensure_shared_act(lg.ffn_gate.type, d_ffn_in, s.n_embd, Q_tot, ffn_st, lg.ffn_gate.fitq_sp);
        impl_->linear_prequant(lg.ffn_gate, d_ffn_in, Q_tot, impl_->d_gate_buf);
        impl_->ensure_shared_act(lg.ffn_up.type, d_ffn_in, s.n_embd, Q_tot, ffn_st, lg.ffn_up.fitq_sp);
        impl_->linear_prequant(lg.ffn_up, d_ffn_in, Q_tot, impl_->d_up_buf);
      }

      const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
      const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
      if (down_is_tr && (s.n_ff % 128 == 0)) {
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           Q_tot, s.n_ff, /*is_geglu=*/false,
                                           nullptr,
                                           impl_->fitq_xq_dst(down_is_vtq, Q_tot, lg.ffn_down.fitq_sp),
                                           nullptr, nullptr,
                                           impl_->fitq_f16_dst(down_is_vtq, Q_tot, lg.ffn_down.fitq_sp),
                                           down_is_vtq, lg.ffn_down.fitq_sp);
        if (lg.has_ffn_conv) {
          impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, Q_tot, impl_->d_proj_tmp);
        } else {
          impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, Q_tot, impl_->d_x, /*accumulate=*/true);
        }
      } else {
        const int glu_tot = Q_tot * s.n_ff;
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false, impl_->d_gate_buf);
        if (lg.has_ffn_conv) {
          impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, Q_tot, impl_->d_proj_tmp);
        } else {
          impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, Q_tot, impl_->d_x, /*accumulate=*/true);
        }
      }

      if (lg.has_ffn_conv) {
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            Q_tot, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
            impl_->d_x, /*add_to_out=*/true, impl_->d_batch_tok_start);
      }
    }

    const int gather_elems = N_draft_tot * s.n_embd;
    k_gather_rows_f32<<<(gather_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_x, impl_->d_batch_draft_rows, N_draft_tot, s.n_embd, impl_->d_proj_tmp);

    const bool use_fused_batch_sp8_lm =
        !impl_->has_selector && !head_is_fitq_any && head.fitq_sp &&
        vx::quant::fitq::is_fitq(static_cast<int>(head.type)) &&
        !impl_->fitq_uses_wmma && (s.output_multiplier > 0.0f) &&
        head.n_vocab >= 64 && ((head.n_vocab & 7) == 0) && ((s.n_embd & 127) == 0) &&
        (impl_->d_lm_part_val != nullptr) && (impl_->d_lm_part_idx != nullptr) &&
        (impl_->fitq_xq_dst(false, N_draft_tot) != nullptr);

    impl_->rmsnorm_and_quant(impl_->d_proj_tmp, impl_->d_output_norm, s.n_embd, N_draft_tot,
                             impl_->d_x_norm, sel_tr || use_fused_batch_sp8_lm,
                             use_fused_batch_sp8_lm ? false : sel_vtq,
                             use_fused_batch_sp8_lm ? true : impl_->w_sel_hidden.fitq_sp);
    if (impl_->has_selector) {
      impl_->linear_prequant(impl_->w_sel_hidden, impl_->d_x_norm, N_draft_tot, impl_->d_sel_hidden);
    }
    prof_add(prof_body_ms);

    bool batch_fused_done = false;
    const bool use_batch_svd =
        impl_->svd_head.valid && head.is_fitq1 && head.fitq1_is_plain8 &&
        !head.fitq1_force_a16 && head.fitq1_rot_in > 1 && head.fitq1_rot_out == 1 &&
        impl_->has_selector && (top_k <= 16) && (N_draft_tot <= std::min(impl_->svd_head.max_rows, 64));
    if (use_fused_batch_sp8_lm) {
      prof_begin();
      batch_fused_done = kern::gpu::launch_fitq_sp8_lm_argmax_sm86(
          impl_->stream, head.type, head.d_weight, head.n_vocab, s.n_embd,
          impl_->fitq_xq_dst(false, N_draft_tot), N_draft_tot,
          kern::gpu::kFitqLmArgmaxMaxChunks, impl_->d_lm_part_val, impl_->d_lm_part_idx, impl_->d_argmax);
      prof_add(prof_head_ms);
    } else if (use_batch_svd) {
      prof_begin();
      impl_->run_svd_shortlist_topk(head, impl_->d_x_norm, N_draft_tot, top_k,
                                    impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);
      batch_fused_done = true;
      prof_add(prof_head_ms);
    }

    // Run Shared Target LM Head + TopK (or Argmax) in chunks of `df_logit_row_cap` (1 single call on 24GB!)
    for (int off = 0; !batch_fused_done && off < N_draft_tot; off += impl_->df_logit_row_cap) {
      const int cur = std::min(impl_->df_logit_row_cap, N_draft_tot - off);
      const float* d_in_chunk = impl_->d_x_norm + static_cast<size_t>(off) * s.n_embd;
      prof_begin();
      if (head.is_fitq2) {
        impl_->run_shared_head_fitq2(head, d_in_chunk, cur, impl_->d_logits);
      } else if (head.is_fitq1) {
        const bool head_a16 = head.fitq1_force_a16 || (head.fitq1_rot_in <= 1);
        const float* head_x_f32 = nullptr;
        if (head_a16) {
          if (head.fitq1_rot_in > 1 || head.d_fitq1_sign_in != nullptr) {
            vx::dense_fitq1::launch_m5_fitq1_rot_f32(
                d_in_chunk, head.d_fitq1_sign_in, cur, s.n_embd, head.fitq1_rot_in,
                false, 0.0f, impl_->d_fitq1_rot_tmp, impl_->stream);
            head_x_f32 = impl_->d_fitq1_rot_tmp;
          } else {
            head_x_f32 = d_in_chunk;
          }
        } else {
          vx::dense_fitq1::launch_m5_fitq1_rot_a8(
              d_in_chunk, head.d_fitq1_sign_in, cur, s.n_embd, head.fitq1_rot_in,
              false, 0.0f, impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum,
              impl_->d_fitq1_rot_tmp, impl_->stream);
        }
        if (head.fitq1_is_plain8) {
          vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
              head.d_weight, head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_rot_out,
              impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
              cur, head.n_vocab, s.n_embd, head.n_vocab, false, head_a16, false, impl_->d_logits, nullptr, impl_->stream);
        } else {
          vx::dense_fitq1::launch_m5_fitq1_packed_linear(
              head.fitq1_code, reinterpret_cast<const uint32_t*>(head.d_weight),
              head.d_fitq1_s_row, head.d_fitq1_out_signs, head.fitq1_unit, head.fitq1_c256, head.fitq1_rot_out,
              impl_->d_fitq1_i8, impl_->d_fitq1_scale, impl_->d_fitq1_sum, head_x_f32,
              cur, head.n_vocab, s.n_embd, head.n_vocab, false, head_a16, false, impl_->d_logits, nullptr, impl_->stream);
        }
      } else {
        const bool head_ada = head_vtq ? head.adapair_s8 : true;
        if (head_tr) impl_->quant_act(d_in_chunk, s.n_embd, cur, head_vtq, head_ada, head.fitq_sp);
        const __half* head_f16 = impl_->prepare_act_f16(head.type, d_in_chunk, s.n_embd, cur, head_ada);
        kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                            head.n_vocab, s.n_embd, d_in_chunk, s.n_embd,
                                            impl_->fitq_xq_dst(head_vtq, cur, head_ada, head.fitq_sp),
                                            impl_->d_x_rot, nullptr, cur, impl_->d_logits, head.n_vocab,
                                            false, false, true, head_f16,
                                            false, impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes, head.fitq_sp,
                                            head_ada, head.scale2, /*allow_imma4=*/false,
                                            axd::spec::dflash2::volta_q4k_draft_tc(), head.d_row_scales);
      }
      prof_add(prof_head_ms);

      prof_begin();
      if (impl_->has_selector) {
        const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(cur));
        if (head.n_vocab <= kTopKChunks * 256 * 8) {
          k_topk_stage1<8><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, false,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        } else {
          k_topk_stage1<16><<<s1_grid, 256, 0, impl_->stream>>>(
              impl_->d_logits, head.n_vocab, top_k, s.output_multiplier, s.final_logit_softcap, false,
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
        }
        if (top_k <= 16) {
          k_topk_stage2<8><<<cur, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse, top_k,
              impl_->d_cand_unary + static_cast<size_t>(off) * top_k,
              impl_->d_cand_ids + static_cast<size_t>(off) * top_k,
              impl_->d_row_mass + off);
        } else {
          k_topk_stage2<16><<<cur, 256, 0, impl_->stream>>>(
              impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse, top_k,
              impl_->d_cand_unary + static_cast<size_t>(off) * top_k,
              impl_->d_cand_ids + static_cast<size_t>(off) * top_k,
              impl_->d_row_mass + off);
        }
      } else {
        kern::gpu::launch_logit_softcap_and_argmax(impl_->stream, impl_->d_logits, cur, head.n_vocab,
                                                   s.final_logit_softcap, impl_->d_argmax + off,
                                                   s.output_multiplier, false);
      }
      prof_add(prof_topk_ms);
    }

    prof_begin();
    if (impl_->has_selector) {
      k_dflash2_selector_parallel_batch<<<C, 512, 0, impl_->stream>>>(
          impl_->d_batch_sel_descs,
          impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
          impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
          impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
          head.n_vocab, s.selector_rank, top_k,
          impl_->d_argmax,
          any_stochastic ? impl_->d_cand_probs : nullptr,
          want_proposals ? impl_->d_proposal_batch : nullptr);
    }
    prof_add(prof_sel_ms);
  };

  bool launched_batch_graph = false;
  if (!impl_->cuda_graph_disabled && !do_prof) {
    const int eff_swa_graph = (impl_->uniform_swa_ring_cap > 0)
                                  ? dflash2::kv_effective_sliding_window(
                                        s.sliding_window, impl_->uniform_swa_ring_cap,
                                        impl_->max_context + engine::kMaxSpecWindow,
                                        dflash2::kv_max_proposal_margin(s.block_size, false, engine::kMaxSpecWindow))
                                  : s.sliding_window;
    const int n_sp_swa = kern::gpu::compute_flash_batch_splits(
        Q_tot, C, max_seq_q, max_prefix, s.n_head, s.n_head_kv, s.head_dim, true, eff_swa_graph);
    const int n_sp_glob = kern::gpu::compute_flash_batch_splits(
        Q_tot, C, max_seq_q, max_prefix, s.n_head, s.n_head_kv, s.head_dim, false, 0);
    const DFlashBatchGraphKey bkey{C, Q_tot, N_draft_tot, max_seq_q, n_sp_swa, n_sp_glob,
                                   static_cast<uint8_t>(any_stochastic ? 1 : 0),
                                   static_cast<uint8_t>(want_proposals ? 1 : 0)};
    DFlashBatchGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_batch_graphs) {
      if (g.key == bkey) { entry = &g; break; }
    }
    if (!entry && impl_->propose_batch_graphs.size() < 12u) {
      impl_->propose_batch_graphs.push_back(DFlashBatchGraphEntry{bkey, 0, nullptr});
      entry = &impl_->propose_batch_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        const cudaError_t lerr = cudaGraphLaunch(entry->exec, impl_->stream);
        if (lerr == cudaSuccess) {
          launched_batch_graph = true;
        } else {
          if (lerr != cudaErrorMemoryAllocation) AXD_DF_CK(lerr);
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_batch_gpu();
        launched_batch_graph = true;
      } else {
        cudaError_t launch_err = cudaSuccess;
        cudaGraph_t graph = nullptr;
        {
          vx::gpu::ScopedStreamCapture cap(impl_->stream);
          if (cap.active) {
            emit_batch_gpu();
            const cudaError_t cap_end = cap.end(&graph);
            if (cap_end == cudaSuccess && graph != nullptr) {
              cudaGraphExec_t exec = nullptr;
              if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                (void)cudaGraphDestroy(graph);
                launch_err = cudaGraphLaunch(exec, impl_->stream);
                if (launch_err == cudaSuccess) {
                  entry->exec = exec;
                  entry->seen = 2;
                  launched_batch_graph = true;
                } else {
                  (void)cudaGraphExecDestroy(exec);
                }
              } else {
                (void)cudaGraphDestroy(graph);
              }
            } else if (graph != nullptr) {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_batch_graph) {
          if (launch_err != cudaSuccess && launch_err != cudaErrorMemoryAllocation) {
            AXD_DF_CK(launch_err);
          }
          (void)cudaGetLastError();
          AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
          impl_->clear_propose_graphs();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_batch_graph) emit_batch_gpu();

  if (do_prof) {
    (void)cudaEventDestroy(pev_start);
    (void)cudaEventDestroy(pev_end);
    impl_->batch_prof_printed_mask |= prof_bit;
    std::fprintf(stderr,
                 "[DFLASH-BATCH-PROF] C=%d Q=%d N=%d | body=%.3fms head=%.3fms topk=%.3fms sel=%.3fms | sum=%.3fms\n",
                 C, Q_tot, N_draft_tot, prof_body_ms, prof_head_ms, prof_topk_ms, prof_sel_ms,
                 prof_body_ms + prof_head_ms + prof_topk_ms + prof_sel_ms);
  }

  if (impl_->has_selector) {
    if (want_proposals) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_batch_pin, impl_->d_proposal_batch,
                                static_cast<size_t>(C) * sizeof(DFlashProposal),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (any_stochastic) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_cand_ids_pin, impl_->d_cand_ids,
                                static_cast<size_t>(N_draft_tot * top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream));
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_cand_probs_pin, impl_->d_cand_probs,
                                static_cast<size_t>(N_draft_tot * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                            static_cast<size_t>(N_draft_tot) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, impl_->stream));
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
  impl_->async_ingest_pending = false;

  for (int i = 0; i < C; ++i) {
    auto& o = outs[static_cast<size_t>(i)];
    const int off = bm.sel_descs[i].draft_offset;
    const int nd = bm.sel_descs[i].n_draft;
    std::memcpy(o.tokens, impl_->h_argmax_pin + off, static_cast<size_t>(nd) * sizeof(int32_t));
    if (want_proposals && impl_->has_selector) {
      o.proposal = impl_->h_proposal_batch_pin[i];
    }
    if (impl_->has_selector && reqs[static_cast<size_t>(i)].temperature > 0.0f) {
      const size_t cnt = static_cast<size_t>(nd * top_k);
      o.sparse_cand_ids.resize(cnt);
      o.sparse_cand_probs.resize(cnt);
      std::memcpy(o.sparse_cand_ids.data(), impl_->h_cand_ids_pin + static_cast<size_t>(off * top_k),
                  cnt * sizeof(int32_t));
      std::memcpy(o.sparse_cand_probs.data(), impl_->h_cand_probs_pin + static_cast<size_t>(off * top_k),
                  cnt * sizeof(float));
    }
  }

  if (record_stats) {
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl_->last_prop_ms = ms;
    impl_->total_ms += ms;
    impl_->calls += 1;
  }
}

int DFlashDrafter::kv_ring_cap() const {
  for (const auto& lg : impl_->layers) {
    if (lg.is_sliding) return lg.swa_ring_cap;
  }
  return 0;
}

int DFlashDrafter::effective_sliding_window() const {
  const int cap = kv_ring_cap();
  if (cap <= 0) return 0;
  return dflash2::kv_effective_sliding_window(
      impl_->spec.sliding_window, cap, impl_->max_context + engine::kMaxSpecWindow,
      dflash2::kv_max_proposal_margin(impl_->spec.block_size, /*supports_chain2=*/false, engine::kMaxSpecWindow));
}

void DFlashDrafter::warmup_eager_draft_graphs(int32_t dummy_root_token) {
  const int max_b = block_size();
  if (max_b < 2) return;
  const bool has_sel = has_candidate_selector();
  const int n_vocab = impl_->target.shared_output_head().n_vocab;
  const int32_t tok = std::clamp(dummy_root_token, 0, std::max(0, n_vocab - 1));
  std::vector<int32_t> tmp_toks(static_cast<size_t>(max_b), 0);
  DFlashProposal tmp_prop{};

  const double saved_last = impl_->last_prop_ms;
  const double saved_tot = impl_->total_ms;
  const uint64_t saved_calls = impl_->calls;

  for (int b : dflash2::kEagerDraftGraphBuckets) {
    if (b < 2 || b > max_b) continue;
    for (int pass = 0; pass < 2; ++pass) {
      propose_block(tok, b, tmp_toks.data(), nullptr, 0.0f, 0ULL, nullptr, nullptr,
                    has_sel ? &tmp_prop : nullptr, 0);
    }
  }

  impl_->last_prop_ms = saved_last;
  impl_->total_ms = saved_tot;
  impl_->calls = saved_calls;
}

int run_dflash_svd_and_ddtree_kcheck(int device) {
  int failures = 0;
  AXD_DF_CK(cudaSetDevice(device));

  // ---- Check A: Hybrid Core-Exact + Spec-Exact + Tail-SVD Shortlist Draft LM-Head Parity ----
  {
    constexpr int32_t kRows = 4;
    constexpr int32_t kK = 512;
    constexpr int32_t kV = 24576;
    constexpr int32_t kCore = 2048;
    constexpr int32_t kSpecStart = 24064;
    constexpr int32_t kSpecLen = 512;
    constexpr int32_t kTailLen = kSpecStart - kCore;  // 22016
    constexpr int32_t kTopK = 16;
    constexpr float kOutMult = 1.0f;
    constexpr float kSoftcap = 30.0f;

    std::mt19937 rng(2026083);
    std::uniform_int_distribution<int> u8_dist(64, 191);
    std::normal_distribution<float> x_nd(0.0f, 1.0f);

    std::vector<uint8_t> h_lm_u8(static_cast<size_t>(kV) * kK);
    std::vector<uint16_t> h_lm_srow(static_cast<size_t>(kV));
    std::vector<float> h_x_f32(static_cast<size_t>(kRows) * kK);
    for (auto& b : h_lm_u8) b = static_cast<uint8_t>(u8_dist(rng));
    for (int32_t v = 0; v < kV; ++v) {
      const float sr = 0.002f + 0.001f * static_cast<float>(v % 7);
      const __half hs = __float2half_rn(sr);
      std::memcpy(&h_lm_srow[static_cast<size_t>(v)], &hs, sizeof(uint16_t));
    }
    for (auto& xf : h_x_f32) xf = x_nd(rng);

    // Plant strong aligned rows in Core, Tail, and Spec regions so all 3 regions compete in Top-16!
    const int32_t planted[6] = {17, 1500, kCore + 333, kCore + 15000, kSpecStart + 12, kSpecStart + 400};
    for (int pi = 0; pi < 6; ++pi) {
      const int32_t vid = planted[pi];
      for (int c = 0; c < kK; ++c) {
        const float xv = h_x_f32[static_cast<size_t>(pi % kRows) * kK + c];
        h_lm_u8[static_cast<size_t>(vid) * kK + c] = static_cast<uint8_t>(xv >= 0.0f ? 220 : 36);
      }
      const __half hs = __float2half_rn(0.0045f + 0.0003f * static_cast<float>(pi));
      std::memcpy(&h_lm_srow[static_cast<size_t>(vid)], &hs, sizeof(uint16_t));
    }

    uint8_t* d_lm_u8 = nullptr;
    uint16_t* d_lm_srow = nullptr;
    float *d_x = nullptr, *d_x_scale = nullptr, *d_rot_tmp = nullptr;
    int8_t* d_x_i8 = nullptr;
    int32_t* d_x_sum = nullptr;
    float *d_full_logits = nullptr, *d_core_part = nullptr, *d_spec_part = nullptr;
    int32_t *d_cand_ids = nullptr, *d_out_ids = nullptr;
    float *d_cand_logits = nullptr, *d_out_vals = nullptr, *d_row_mass = nullptr;

    AXD_DF_CK(cudaMalloc(&d_lm_u8, h_lm_u8.size()));
    AXD_DF_CK(cudaMalloc(&d_lm_srow, h_lm_srow.size() * sizeof(uint16_t)));
    AXD_DF_CK(cudaMalloc(&d_x, h_x_f32.size() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x_i8, static_cast<size_t>(kRows) * kK));
    AXD_DF_CK(cudaMalloc(&d_x_scale, static_cast<size_t>(kRows) * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x_sum, static_cast<size_t>(kRows) * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_rot_tmp, static_cast<size_t>(kRows) * kK * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_full_logits, static_cast<size_t>(kRows) * kV * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_core_part, static_cast<size_t>(kRows) * kSvdCoreChunks * kSvdPartStride * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_spec_part, static_cast<size_t>(kRows) * kSvdPartStride * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_cand_ids, static_cast<size_t>(kRows) * kSvdShortlistCand * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_cand_logits, static_cast<size_t>(kRows) * kSvdShortlistCand * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_out_vals, static_cast<size_t>(kRows) * kTopK * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_out_ids, static_cast<size_t>(kRows) * kTopK * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_mass, static_cast<size_t>(kRows) * sizeof(float)));

    AXD_DF_CK(cudaMemcpy(d_lm_u8, h_lm_u8.data(), h_lm_u8.size(), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_lm_srow, h_lm_srow.data(), h_lm_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_x, h_x_f32.data(), h_x_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

    vx::dense_fitq1::launch_m5_fitq1_rot_a8(
        d_x, nullptr, kRows, kK, /*rot_in=*/1, false, 0.0f,
        d_x_i8, d_x_scale, d_x_sum, d_rot_tmp, nullptr);
    vx::dense_fitq1::launch_m5_fitq1_plain8_linear(
        d_lm_u8, d_lm_srow, nullptr, 1, d_x_i8, d_x_scale, d_x_sum, nullptr,
        kRows, kV, kK, kV, false, false, false, d_full_logits, nullptr, nullptr);

    // Run Core exact chunk top-k, Spec exact chunk top-k, Tail screen + shortlist exact plain8 + merge:
    const dim3 cg(static_cast<unsigned>(kSvdCoreChunks), static_cast<unsigned>(kRows));
    k_svd_exact_chunk_topk<<<cg, 256>>>(
        d_full_logits, kRows, kV, kCore, 0, kOutMult, kSoftcap, d_core_part);
    const dim3 sg(1u, static_cast<unsigned>(kRows));
    k_svd_exact_chunk_topk<<<sg, 256>>>(
        d_full_logits + kSpecStart, kRows, kV, kSpecLen, kSpecStart, kOutMult, kSoftcap, d_spec_part);
    const dim3 scg(static_cast<unsigned>(kRows), static_cast<unsigned>(kSvdTailChunks));
    k_svd_tail_screen<<<scg, 256>>>(
        d_full_logits + kCore, kRows, kV, kTailLen, kCore, d_cand_ids);
    const dim3 rsg(static_cast<unsigned>(kRows), static_cast<unsigned>((kSvdShortlistCand + 7) / 8));
    k_svd_shortlist_plain8<<<rsg, 256>>>(
        d_x_i8, d_x_scale, d_lm_u8, d_lm_srow, d_cand_ids, d_cand_logits,
        kRows, kK, kV, kSvdShortlistCand, kOutMult, kSoftcap);
    k_svd_merge_topk<<<static_cast<unsigned>(kRows), 256>>>(
        d_cand_ids, d_cand_logits, d_core_part, kSvdCoreChunks, d_spec_part,
        kRows, kSvdShortlistCand, kV, kTopK, d_out_vals, d_out_ids, d_row_mass);
    AXD_DF_CK(cudaDeviceSynchronize());

    std::vector<float> h_full(static_cast<size_t>(kRows) * kV);
    std::vector<float> h_out_v(static_cast<size_t>(kRows) * kTopK);
    std::vector<int32_t> h_out_i(static_cast<size_t>(kRows) * kTopK);
    std::vector<float> h_mass(static_cast<size_t>(kRows));
    AXD_DF_CK(cudaMemcpy(h_full.data(), d_full_logits, h_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(h_out_v.data(), d_out_vals, h_out_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(h_out_i.data(), d_out_ids, h_out_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(h_mass.data(), d_row_mass, h_mass.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int exact_id_matches = 0;
    float max_logit_diff = 0.0f;
    bool mass_ok = true;
    for (int r = 0; r < kRows; ++r) {
      if (!std::isfinite(h_mass[r]) || h_mass[r] <= 0.0f || h_mass[r] > 1.0001f) mass_ok = false;
      std::vector<std::pair<float, int32_t>> ref_row;
      ref_row.reserve(kV);
      for (int v = 0; v < kV; ++v) {
        float lv = h_full[static_cast<size_t>(r) * kV + v] * kOutMult;
        if (kSoftcap > 0.0f) lv = kSoftcap * std::tanh(lv / kSoftcap);
        ref_row.emplace_back(lv, v);
      }
      std::partial_sort(ref_row.begin(), ref_row.begin() + kTopK, ref_row.end(),
                        [](const auto& a, const auto& b) {
                          return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                        });
      for (int k = 0; k < kTopK; ++k) {
        const int32_t gid = h_out_i[static_cast<size_t>(r) * kTopK + k];
        const float gv = h_out_v[static_cast<size_t>(r) * kTopK + k];
        if (gid == ref_row[k].second) ++exact_id_matches;
        max_logit_diff = std::max(max_logit_diff, std::fabs(gv - ref_row[k].first));
      }
    }

    (void)cudaFree(d_lm_u8); (void)cudaFree(d_lm_srow); (void)cudaFree(d_x);
    (void)cudaFree(d_x_i8); (void)cudaFree(d_x_scale); (void)cudaFree(d_x_sum); (void)cudaFree(d_rot_tmp);
    (void)cudaFree(d_full_logits); (void)cudaFree(d_core_part); (void)cudaFree(d_spec_part);
    (void)cudaFree(d_cand_ids); (void)cudaFree(d_cand_logits);
    (void)cudaFree(d_out_vals); (void)cudaFree(d_out_ids); (void)cudaFree(d_row_mass);

    const bool svd_ok = (exact_id_matches == kRows * kTopK) && (max_logit_diff < 1e-4f) && mass_ok;
    if (!svd_ok) ++failures;
    std::printf(" [%s] DFlash Hybrid Core+Spec+Tail-SVD Plain8 Shortlist Parity (top16_id=%d/%d, max_diff=%.2e)\n",
                svd_ok ? "PASS" : "FAIL", exact_id_matches, kRows * kTopK, max_logit_diff);
  }

  // ---- Check B: DDTree Pairwise `k_dflash2_selector_compat` + `k_dflash2_path_from_compat` Parity ----
  {
    constexpr int32_t kVocab = 256;
    constexpr int32_t kDraft = 6;
    constexpr int32_t kRank = 256;
    constexpr int32_t kTopK = 16;
    constexpr int32_t kRootTok = 42;
    constexpr size_t kSplitRowBytes = 272;  // 256 int8 + 8 fp16 scales

    std::mt19937 rng(2026084);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_int_distribution<int> q_dist(-120, 120);

    std::vector<uint8_t> h_pred(static_cast<size_t>(kVocab) * kSplitRowBytes, 0);
    std::vector<uint8_t> h_succ(static_cast<size_t>(kVocab) * kSplitRowBytes, 0);
    for (int v = 0; v < kVocab; ++v) {
      uint8_t* pr = h_pred.data() + static_cast<size_t>(v) * kSplitRowBytes;
      uint8_t* sr = h_succ.data() + static_cast<size_t>(v) * kSplitRowBytes;
      for (int r = 0; r < kRank; ++r) {
        pr[r] = static_cast<uint8_t>(static_cast<int8_t>(q_dist(rng)));
        sr[r] = static_cast<uint8_t>(static_cast<int8_t>(q_dist(rng)));
      }
      for (int b = 0; b < 8; ++b) {
        const __half hp = __float2half_rn(0.008f + 0.001f * static_cast<float>((v + b) % 5));
        const __half hs = __float2half_rn(0.007f + 0.001f * static_cast<float>((v + b * 3) % 5));
        std::memcpy(pr + 256 + b * 2, &hp, sizeof(uint16_t));
        std::memcpy(sr + 256 + b * 2, &hs, sizeof(uint16_t));
      }
    }

    std::vector<int32_t> h_cand_ids(kDraft * kTopK);
    std::vector<float> h_cand_unary(kDraft * kTopK);
    std::vector<float> h_row_mass(kDraft, 0.92f);
    std::vector<float> h_sel_hidden(kDraft * kRank);
    for (int d = 0; d < kDraft; ++d) {
      for (int k = 0; k < kTopK; ++k) {
        h_cand_ids[d * kTopK + k] = (d * 23 + k * 11 + 5) % kVocab;
        h_cand_unary[d * kTopK + k] = 6.0f - 0.35f * static_cast<float>(k) + nd(rng);
      }
    }
    for (float& v : h_sel_hidden) v = nd(rng);

    DFlashStepMeta h_meta{};
    h_meta.root_token = kRootTok;
    h_meta.temperature = 0.0f;
    h_meta.rng_seed = 0ULL;

    uint8_t *d_pred = nullptr, *d_succ = nullptr;
    int32_t *d_cids = nullptr, *d_toks_ref = nullptr, *d_toks_dd = nullptr;
    float *d_cu = nullptr, *d_rm = nullptr, *d_sh = nullptr, *d_compat = nullptr;
    DFlashProposal *d_prop_ref = nullptr, *d_prop_dd = nullptr;
    DFlashStepMeta* d_meta = nullptr;

    AXD_DF_CK(cudaMalloc(&d_pred, h_pred.size()));
    AXD_DF_CK(cudaMalloc(&d_succ, h_succ.size()));
    AXD_DF_CK(cudaMalloc(&d_cids, h_cand_ids.size() * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_cu, h_cand_unary.size() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_rm, h_row_mass.size() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_sh, h_sel_hidden.size() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_compat, static_cast<size_t>(kDraft) * (kTopK + 1) * kTopK * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_toks_ref, kDraft * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_toks_dd, kDraft * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_prop_ref, sizeof(DFlashProposal)));
    AXD_DF_CK(cudaMalloc(&d_prop_dd, sizeof(DFlashProposal)));
    AXD_DF_CK(cudaMalloc(&d_meta, sizeof(DFlashStepMeta)));

    AXD_DF_CK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size(), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size(), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_cids, h_cand_ids.data(), h_cand_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_cu, h_cand_unary.data(), h_cand_unary.size() * sizeof(float), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_rm, h_row_mass.data(), h_row_mass.size() * sizeof(float), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_sh, h_sel_hidden.data(), h_sel_hidden.size() * sizeof(float), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMemcpy(d_meta, &h_meta, sizeof(DFlashStepMeta), cudaMemcpyHostToDevice));

    k_dflash2_selector_parallel<<<1, 512>>>(
        d_cu, d_cids, d_rm, d_sh,
        d_pred, static_cast<uint32_t>(vx::GgmlType::Q8_0), kSplitRowBytes, true,
        d_succ, static_cast<uint32_t>(vx::GgmlType::Q8_0), kSplitRowBytes, true,
        kVocab, kDraft, kRank, kTopK, 0, 0.0f, 0ULL, d_toks_ref, nullptr, d_prop_ref, d_meta);

    const dim3 cgrid(static_cast<unsigned>(kDraft), static_cast<unsigned>(kTopK + 1));
    k_dflash2_selector_compat<<<cgrid, 256>>>(
        d_cids, d_sh,
        d_pred, static_cast<uint32_t>(vx::GgmlType::Q8_0), kSplitRowBytes, true,
        d_succ, static_cast<uint32_t>(vx::GgmlType::Q8_0), kSplitRowBytes, true,
        kVocab, kDraft, kRank, kTopK, 0, d_compat, d_meta);
    k_dflash2_path_from_compat<<<1, 32>>>(
        d_cu, d_cids, d_rm, d_compat, kVocab, kDraft, kTopK, d_toks_dd, d_prop_dd);
    AXD_DF_CK(cudaDeviceSynchronize());

    std::vector<int32_t> h_tref(kDraft), h_tdd(kDraft);
    DFlashProposal h_pref{}, h_pdd{};
    AXD_DF_CK(cudaMemcpy(h_tref.data(), d_toks_ref, kDraft * sizeof(int32_t), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(h_tdd.data(), d_toks_dd, kDraft * sizeof(int32_t), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(&h_pref, d_prop_ref, sizeof(DFlashProposal), cudaMemcpyDeviceToHost));
    AXD_DF_CK(cudaMemcpy(&h_pdd, d_prop_dd, sizeof(DFlashProposal), cudaMemcpyDeviceToHost));

    bool path_ok = (h_tref == h_tdd);
    float max_p_diff = 0.0f;
    for (int d = 0; d < kDraft; ++d) {
      if (h_pref.toks[d] != h_pdd.toks[d]) path_ok = false;
      max_p_diff = std::max(max_p_diff, std::fabs(h_pref.probs[d] - h_pdd.probs[d]));
    }
    for (int k = 0; k < DFlashProposal::kRootTopK; ++k) {
      if (h_pref.root_rank_tok[k] != h_pdd.root_rank_tok[k]) path_ok = false;
    }
    for (int k = 0; k < DFlashProposal::kStep1TopK; ++k) {
      if (h_pref.step1_rank_tok[k] != h_pdd.step1_rank_tok[k]) path_ok = false;
    }

    (void)cudaFree(d_pred); (void)cudaFree(d_succ); (void)cudaFree(d_cids);
    (void)cudaFree(d_cu); (void)cudaFree(d_rm); (void)cudaFree(d_sh); (void)cudaFree(d_compat);
    (void)cudaFree(d_toks_ref); (void)cudaFree(d_toks_dd);
    (void)cudaFree(d_prop_ref); (void)cudaFree(d_prop_dd); (void)cudaFree(d_meta);

    const bool dd_ok = path_ok && (max_p_diff < 1e-4f);
    if (!dd_ok) ++failures;
    std::printf(" [%s] DFlash-2 Pairwise Selector Compat + 1-Warp Path Parity (exact_ranks=%s, max_p_diff=%.2e)\n",
                dd_ok ? "PASS" : "FAIL", path_ok ? "YES" : "NO", max_p_diff);
  }

  return failures;
}

}  // namespace axd::spec
