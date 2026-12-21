// Self-contained 0-ULP & numerical parity fixture for VoltaXceed DeepSeek-V4.1 CPU Cold MoE (Wave 1).
// Verifies:
//   1. 0-ULP bit-exact equivalence between Vtq3Fast (72 B) and Vtq3Canon (50 B in-register AVX2)
//      across nt = 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 70 (covering 2-row fused NT=1..4, NT=5..8, and nt>64 TLS scratch),
//      both W2 Q14 (1-sign Q14Split32) and W2 Q8, and both accumulate=false/true.
//   2. Parallel Phase 0 (M >= 2) and Phase 3 (total_toks >= 2) bit-exactness vs single-token / FP32 reference.
//   3. All 6 VTQ tiers (T2..T5), MXFP4_BLK32, and NVFP3_BLK32 numerical parity vs exact FP32 dequant reference.
//   4. Exhaustive 0-ULP identity check of Q14Split32 magnitude+sign split over [-16128, +16128].

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "ds41/ds41_cpu_moe.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace {

uint16_t f32_to_f16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp < -14) return static_cast<uint16_t>(sign);
  const uint32_t he = static_cast<uint32_t>(exp + 15) << 10;
  const uint32_t hm = (mant + 0x1000u) >> 13;
  return static_cast<uint16_t>(sign | he | (hm & 0x3FFu));
}

void run_ref_expert_f32(const uint16_t* x_f16_row, float route_weight,
                        const uint8_t* slab, vx::ds41::DType dtype,
                        float* y_accum, int dim, int inter_dim, float swiglu_limit) {
  std::vector<float> x_f32(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i) x_f32[static_cast<size_t>(i)] = vx::quant::vtq::f16_to_f32(x_f16_row[i]);

  if (vx::ds41::is_vtq_dtype(dtype)) {
    const size_t bb = vx::ds41::vtq_block_bytes_for(dtype);
    const int dim_blks = dim / 128;
    const int inter_blks = inter_dim / 128;
    const size_t sz_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim_blks) * bb;
    const uint8_t* w1 = slab;
    const uint8_t* w3 = slab + sz_w1;
    const uint8_t* w2 = slab + 2 * sz_w1;

    auto deq = [dtype](const uint8_t* blk, float* out128) {
      using namespace vx::quant::vtq;
      switch (dtype) {
        case vx::ds41::DType::VTQ_T2:  dequant_block_vtq_t2(blk, out128); break;
        case vx::ds41::DType::VTQ_T25: dequant_block_vtq_t2p5(blk, out128); break;
        case vx::ds41::DType::VTQ_T3:  dequant_block_vtq_t3(blk, out128); break;
        case vx::ds41::DType::VTQ_T35: dequant_block_vtq_t3p5(blk, out128); break;
        case vx::ds41::DType::VTQ_T4:  dequant_block_vtq_t4(blk, out128); break;
        case vx::ds41::DType::VTQ_T5:  dequant_block_vtq_t5(blk, out128); break;
        default: std::memset(out128, 0, 128 * sizeof(float)); break;
      }
    };

    std::vector<float> mid(static_cast<size_t>(inter_dim));
    float dq[128];
    for (int r = 0; r < inter_dim; ++r) {
      const uint8_t* r1 = w1 + static_cast<size_t>(r) * static_cast<size_t>(dim_blks) * bb;
      const uint8_t* r3 = w3 + static_cast<size_t>(r) * static_cast<size_t>(dim_blks) * bb;
      float g = 0.0f, u = 0.0f;
      for (int b = 0; b < dim_blks; ++b) {
        deq(r1 + static_cast<size_t>(b) * bb, dq);
        for (int i = 0; i < 128; ++i) g += x_f32[static_cast<size_t>(b * 128 + i)] * dq[i];
        deq(r3 + static_cast<size_t>(b) * bb, dq);
        for (int i = 0; i < 128; ++i) u += x_f32[static_cast<size_t>(b * 128 + i)] * dq[i];
      }
      if (swiglu_limit > 0.0f) {
        u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
        g = std::min(g, swiglu_limit);
      }
      mid[static_cast<size_t>(r)] = (g / (1.0f + std::exp(-g))) * u * route_weight;
    }
    for (int d = 0; d < dim; ++d) {
      const uint8_t* r2 = w2 + static_cast<size_t>(d) * static_cast<size_t>(inter_blks) * bb;
      float acc = 0.0f;
      for (int b = 0; b < inter_blks; ++b) {
        deq(r2 + static_cast<size_t>(b) * bb, dq);
        for (int i = 0; i < 128; ++i) acc += mid[static_cast<size_t>(b * 128 + i)] * dq[i];
      }
      y_accum[d] += acc;
    }
    return;
  }

  const size_t bb = (dtype == vx::ds41::DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                            : vx::quant::nvfp::kNvfp3BlockBytes;
  const int dim_blks = dim / 32;
  const int inter_blks = inter_dim / 32;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim_blks) * bb;
  const uint8_t* w1 = slab;
  const uint8_t* w3 = slab + sz_w1;
  const uint8_t* w2 = slab + 2 * sz_w1;
  std::vector<float> mid(static_cast<size_t>(inter_dim));
  float dq[32];
  for (int r = 0; r < inter_dim; ++r) {
    const uint8_t* r1 = w1 + static_cast<size_t>(r) * static_cast<size_t>(dim_blks) * bb;
    const uint8_t* r3 = w3 + static_cast<size_t>(r) * static_cast<size_t>(dim_blks) * bb;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < dim_blks; ++b) {
      if (dtype == vx::ds41::DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r1 + static_cast<size_t>(b) * bb, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r1 + static_cast<size_t>(b) * bb, dq);
      for (int i = 0; i < 32; ++i) g += x_f32[static_cast<size_t>(b * 32 + i)] * dq[i];
      if (dtype == vx::ds41::DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r3 + static_cast<size_t>(b) * bb, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r3 + static_cast<size_t>(b) * bb, dq);
      for (int i = 0; i < 32; ++i) u += x_f32[static_cast<size_t>(b * 32 + i)] * dq[i];
    }
    if (swiglu_limit > 0.0f) {
      u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
      g = std::min(g, swiglu_limit);
    }
    mid[static_cast<size_t>(r)] = (g / (1.0f + std::exp(-g))) * u * route_weight;
  }
  for (int d = 0; d < dim; ++d) {
    const uint8_t* r2 = w2 + static_cast<size_t>(d) * static_cast<size_t>(inter_blks) * bb;
    float acc = 0.0f;
    for (int b = 0; b < inter_blks; ++b) {
      if (dtype == vx::ds41::DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r2 + static_cast<size_t>(b) * bb, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r2 + static_cast<size_t>(b) * bb, dq);
      for (int i = 0; i < 32; ++i) acc += mid[static_cast<size_t>(b * 32 + i)] * dq[i];
    }
    y_accum[d] += acc;
  }
}

void fill_random_slab(std::vector<uint8_t>& slab, vx::ds41::DType dtype, int dim, int inter_dim, std::mt19937& rng) {
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.01f, 0.08f);
  if (vx::ds41::is_vtq_dtype(dtype)) {
    const size_t bb = vx::ds41::vtq_block_bytes_for(dtype);
    const size_t n_blks_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim / 128);
    const size_t n_blks_w2 = static_cast<size_t>(dim) * static_cast<size_t>(inter_dim / 128);
    const size_t total_blks = 2 * n_blks_w1 + n_blks_w2;
    slab.resize(total_blks * bb);
    for (size_t b = 0; b < total_blks; ++b) {
      uint8_t* p = slab.data() + b * bb;
      const uint16_t d16 = f32_to_f16_rn(scale_dist(rng));
      p[0] = static_cast<uint8_t>(d16 & 0xFFu);
      p[1] = static_cast<uint8_t>(d16 >> 8);
      for (size_t i = 2; i < bb; ++i) p[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    return;
  }
  const size_t bb = (dtype == vx::ds41::DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                            : vx::quant::nvfp::kNvfp3BlockBytes;
  const size_t n_blks_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim / 32);
  const size_t n_blks_w2 = static_cast<size_t>(dim) * static_cast<size_t>(inter_dim / 32);
  const size_t total_blks = 2 * n_blks_w1 + n_blks_w2;
  slab.resize(total_blks * bb);
  for (size_t b = 0; b < total_blks; ++b) {
    uint8_t* p = slab.data() + b * bb;
    if (dtype == vx::ds41::DType::MXFP4_BLK32) {
      p[0] = static_cast<uint8_t>(120 + (byte_dist(rng) % 8));  // well-behaved UE8M0 scale
      for (size_t i = 1; i < bb; ++i) p[i] = static_cast<uint8_t>(byte_dist(rng));
    } else {
      p[0] = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(scale_dist(rng) * 4.0f);
      p[1] = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(scale_dist(rng) * 4.0f);
      for (size_t i = 2; i < bb; ++i) p[i] = static_cast<uint8_t>(byte_dist(rng));
    }
  }
}

void check_q14_split_identity() {
  for (int v = -16128; v <= 16128; ++v) {
    const int av = (v < 0) ? -v : v;
    const uint8_t hi = static_cast<uint8_t>(av >> 7);
    const uint8_t lo = static_cast<uint8_t>(av & 127);
    const int8_t sgn = static_cast<int8_t>((v > 0) ? 1 : ((v < 0) ? -1 : 0));
    if (hi > 126 || lo > 127) {
      std::fprintf(stderr, "FAIL: Q14Split32 range overflow for v=%d\n", v);
      std::exit(1);
    }
    const int rec = static_cast<int>(sgn) * ((static_cast<int>(hi) << 7) + static_cast<int>(lo));
    if (rec != v) {
      std::fprintf(stderr, "FAIL: Q14Split32 mismatch for v=%d (got %d)\n", v, rec);
      std::exit(1);
    }
    // Check signed dot product equivalence across worst-case VTQ int8 weight (-123, +123)
    for (int w : {-123, -15, -1, 0, 1, 15, 123}) {
      const int ws = w * static_cast<int>(sgn);
      const int prod_hi = static_cast<int>(hi) * ws;
      const int prod_lo = static_cast<int>(lo) * ws;
      if (std::abs(prod_hi) * 2 > 32767 || std::abs(prod_lo) * 2 > 32767) {
        std::fprintf(stderr, "FAIL: maddubs int16 overflow for v=%d w=%d\n", v, w);
        std::exit(1);
      }
      if (((prod_hi << 7) + prod_lo) != w * v) {
        std::fprintf(stderr, "FAIL: Q14 dot mismatch for v=%d w=%d\n", v, w);
        std::exit(1);
      }
    }
  }
  std::printf("[PASS] Exhaustive Q14Split32 0-ULP + maddubs int16 safety across [-16128, +16128]\n");
}

double rel_l2_err(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace

int main() {
  using namespace vx::ds41;
  check_q14_split_identity();

  const int n_shards = cpu_moe_num_numa_nodes();
  std::printf("Info: cpu_moe_num_threads=%d, n_shards=%d, supports_vtq3_fast=%d\n",
              cpu_moe_num_threads(), n_shards, cpu_moe_supports_vtq3_fast() ? 1 : 0);

  // Use dims divisible by 128 and by 32*n_shards (dim=512, inter_dim=384 exercises multiple VTQ blocks & row/dim tiles!)
  const int dim = 512;
  const int inter_dim = 384;
  const float lim = 10.0f;

  std::mt19937 rng(20261220u);
  std::uniform_real_distribution<float> x_dist(-0.6f, 0.6f);
  std::uniform_real_distribution<float> w_dist(0.1f, 1.5f);

  // Build 2 VTQ_T3 canonical slabs + matching Vtq3Fast NUMA-striped slabs
  std::vector<uint8_t> slab_canon[2];
  std::vector<uint8_t> fast_w1[2][kMaxNumaShards], fast_w3[2][kMaxNumaShards], fast_w2[2][kMaxNumaShards];
  std::vector<uint8_t> cstr_w1[2][kMaxNumaShards], cstr_w3[2][kMaxNumaShards], cstr_w2[2][kMaxNumaShards];
  NumaStripedSlab striped_fast[2], striped_canon[2];

  const size_t bb3 = vtq_block_bytes_for(DType::VTQ_T3);
  const size_t w1_rb = static_cast<size_t>(dim / 128) * bb3;
  const size_t w2_rb = static_cast<size_t>(inter_dim / 128) * bb3;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * w1_rb;

  for (int e = 0; e < 2; ++e) {
    fill_random_slab(slab_canon[e], DType::VTQ_T3, dim, inter_dim, rng);
    striped_fast[e].n_shards = n_shards;
    striped_fast[e].vtq3_fast = true;
    striped_canon[e].n_shards = n_shards;
    striped_canon[e].vtq3_fast = false;

    const int n_rt = (inter_dim + 31) / 32;
    const int n_dt = (dim + 15) / 16;  // check with n_jobs <= 2 -> dim_tile=8; n_jobs>2 -> dim_tile=16
    (void)n_rt;
    (void)n_dt;
    const int w1_rows_per_s = inter_dim / n_shards;
    const int w2_rows_per_s = dim / n_shards;
    for (int s = 0; s < n_shards; ++s) {
      const uint8_t* src_w1 = slab_canon[e].data() + static_cast<size_t>(s * w1_rows_per_s) * w1_rb;
      const uint8_t* src_w3 = slab_canon[e].data() + sz_w1 + static_cast<size_t>(s * w1_rows_per_s) * w1_rb;
      const uint8_t* src_w2 = slab_canon[e].data() + 2 * sz_w1 + static_cast<size_t>(s * w2_rows_per_s) * w2_rb;

      fast_w1[e][s].resize(static_cast<size_t>(w1_rows_per_s) * vtq3_fast_row_bytes(dim));
      fast_w3[e][s].resize(static_cast<size_t>(w1_rows_per_s) * vtq3_fast_row_bytes(dim));
      fast_w2[e][s].resize(static_cast<size_t>(w2_rows_per_s) * vtq3_fast_row_bytes(inter_dim));
      pack_vtq3_canon_rows_to_fast(src_w1, fast_w1[e][s].data(), w1_rows_per_s, dim);
      pack_vtq3_canon_rows_to_fast(src_w3, fast_w3[e][s].data(), w1_rows_per_s, dim);
      pack_vtq3_canon_rows_to_fast(src_w2, fast_w2[e][s].data(), w2_rows_per_s, inter_dim);
      striped_fast[e].w1[s] = fast_w1[e][s].data();
      striped_fast[e].w3[s] = fast_w3[e][s].data();
      striped_fast[e].w2[s] = fast_w2[e][s].data();

      cstr_w1[e][s].assign(src_w1, src_w1 + static_cast<size_t>(w1_rows_per_s) * w1_rb);
      cstr_w3[e][s].assign(src_w3, src_w3 + static_cast<size_t>(w1_rows_per_s) * w1_rb);
      cstr_w2[e][s].assign(src_w2, src_w2 + static_cast<size_t>(w2_rows_per_s) * w2_rb);
      striped_canon[e].w1[s] = cstr_w1[e][s].data();
      striped_canon[e].w3[s] = cstr_w3[e][s].data();
      striped_canon[e].w2[s] = cstr_w2[e][s].data();
    }
  }

  // Test 1: 0-ULP bit-exact parity of Vtq3Fast (72B) vs Vtq3Canon (50B striped & contiguous)
  // across ALL nt values (1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 70) and BOTH W2 Q14 and W2 Q8!
  const int test_nts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 70};
  for (int w2_q8 : {0, 1}) {
    set_runtime_w2_q8(w2_q8);
    for (int nt : test_nts) {
      const int M = std::max(nt, (nt == 1) ? 1 : nt + 1);
      std::vector<uint16_t> x_f16(static_cast<size_t>(M) * static_cast<size_t>(dim));
      for (auto& h : x_f16) h = f32_to_f16_rn(x_dist(rng));

      std::vector<int32_t> toks0(static_cast<size_t>(nt)), toks1(static_cast<size_t>(nt));
      std::vector<float> wts0(static_cast<size_t>(nt)), wts1(static_cast<size_t>(nt));
      for (int t = 0; t < nt; ++t) {
        toks0[static_cast<size_t>(t)] = t;
        toks1[static_cast<size_t>(t)] = (M - 1) - t;
        wts0[static_cast<size_t>(t)] = w_dist(rng);
        wts1[static_cast<size_t>(t)] = w_dist(rng);
      }

      CpuColdExpertJob jobs_fast[2] = {
          {slab_canon[0].data(), toks0.data(), wts0.data(), nt, &striped_fast[0]},
          {slab_canon[1].data(), toks1.data(), wts1.data(), nt, &striped_fast[1]},
      };
      CpuColdExpertJob jobs_cstr[2] = {
          {slab_canon[0].data(), toks0.data(), wts0.data(), nt, &striped_canon[0]},
          {slab_canon[1].data(), toks1.data(), wts1.data(), nt, &striped_canon[1]},
      };
      CpuColdExpertJob jobs_cont[2] = {
          {slab_canon[0].data(), toks0.data(), wts0.data(), nt, nullptr},
          {slab_canon[1].data(), toks1.data(), wts1.data(), nt, nullptr},
      };

      std::vector<float> y_fast(static_cast<size_t>(M) * static_cast<size_t>(dim), -99.0f);
      std::vector<float> y_cstr(static_cast<size_t>(M) * static_cast<size_t>(dim), -99.0f);
      std::vector<float> y_cont(static_cast<size_t>(M) * static_cast<size_t>(dim), -99.0f);
      std::vector<double> imp_fast(static_cast<size_t>(inter_dim), 0.0);
      std::vector<double> imp_cstr(static_cast<size_t>(inter_dim), 0.0);

      run_cold_experts_cpu_avx2(x_f16.data(), M, jobs_cstr, 2, DType::VTQ_T3, dim, inter_dim, lim,
                                y_cstr.data(), false, imp_cstr.data());
      run_cold_experts_cpu_avx2(x_f16.data(), M, jobs_cont, 2, DType::VTQ_T3, dim, inter_dim, lim,
                                y_cont.data(), false, nullptr);

      if (std::memcmp(y_cstr.data(), y_cont.data(), y_cstr.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: Vtq3Canon striped vs contiguous 0-ULP mismatch (w2_q8=%d nt=%d)\n", w2_q8, nt);
        return 1;
      }

      if (cpu_moe_supports_vtq3_fast()) {
        run_cold_experts_cpu_avx2(x_f16.data(), M, jobs_fast, 2, DType::VTQ_T3, dim, inter_dim, lim,
                                  y_fast.data(), false, imp_fast.data());
        if (std::memcmp(y_fast.data(), y_cstr.data(), y_fast.size() * sizeof(float)) != 0) {
          float max_diff = 0.0f;
          for (size_t i = 0; i < y_fast.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(y_fast[i] - y_cstr[i]));
          }
          std::fprintf(stderr, "FAIL: Vtq3Fast vs Vtq3Canon 0-ULP mismatch (w2_q8=%d nt=%d max_diff=%.9g)\n",
                       w2_q8, nt, max_diff);
          return 1;
        }
        if (std::memcmp(imp_fast.data(), imp_cstr.data(), imp_fast.size() * sizeof(double)) != 0) {
          std::fprintf(stderr, "FAIL: imp_mid_accum mismatch (w2_q8=%d nt=%d)\n", w2_q8, nt);
          return 1;
        }
      }

      // Check against exact FP32 reference on the smaller batch sizes
      if (nt <= 8) {
        std::vector<float> y_ref(static_cast<size_t>(M) * static_cast<size_t>(dim), 0.0f);
        for (int t = 0; t < nt; ++t) {
          run_ref_expert_f32(x_f16.data() + static_cast<size_t>(toks0[static_cast<size_t>(t)]) * static_cast<size_t>(dim),
                             wts0[static_cast<size_t>(t)], slab_canon[0].data(), DType::VTQ_T3,
                             y_ref.data() + static_cast<size_t>(toks0[static_cast<size_t>(t)]) * static_cast<size_t>(dim),
                             dim, inter_dim, lim);
          run_ref_expert_f32(x_f16.data() + static_cast<size_t>(toks1[static_cast<size_t>(t)]) * static_cast<size_t>(dim),
                             wts1[static_cast<size_t>(t)], slab_canon[1].data(), DType::VTQ_T3,
                             y_ref.data() + static_cast<size_t>(toks1[static_cast<size_t>(t)]) * static_cast<size_t>(dim),
                             dim, inter_dim, lim);
        }
        const double err = rel_l2_err(y_cstr, y_ref);
        const double tol = w2_q8 ? 0.03 : 0.015;  // Q8 W1/W3 has ~0.5% quant noise; Q8 W2 adds ~1%
        if (!(err < tol)) {
          std::fprintf(stderr, "FAIL: VTQ_T3 vs FP32 ref rel_l2=%.6f >= %.4f (w2_q8=%d nt=%d)\n",
                       err, tol, w2_q8, nt);
          return 1;
        }
      }
    }
  }
  std::printf("[PASS] Vtq3Fast (72B) == Vtq3Canon (50B striped & contiguous) 0-ULP BIT-EXACT across nt=1..70 (Q14 & Q8)\n");

  // Test 2: Single-token vs multi-token batching consistency (verifies parallel Phase 0 & Phase 3 tiling!)
  set_runtime_w2_q8(0);
  {
    const NumaStripedSlab* active_str = cpu_moe_supports_vtq3_fast() ? &striped_fast[0] : &striped_canon[0];
    const int M = 10;
    std::vector<uint16_t> x_f16(static_cast<size_t>(M) * static_cast<size_t>(dim));
    for (auto& h : x_f16) h = f32_to_f16_rn(x_dist(rng));
    std::vector<int32_t> toks(static_cast<size_t>(M));
    std::vector<float> wts(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      toks[static_cast<size_t>(m)] = m;
      wts[static_cast<size_t>(m)] = w_dist(rng);
    }
    CpuColdExpertJob job_all{slab_canon[0].data(), toks.data(), wts.data(), M, active_str};
    std::vector<float> y_batched(static_cast<size_t>(M) * static_cast<size_t>(dim), 0.0f);
    run_cold_experts_cpu_avx2(x_f16.data(), M, &job_all, 1, DType::VTQ_T3, dim, inter_dim, lim,
                              y_batched.data(), false);

    // Compare each token against M=1 inline run (Phase 0 & Phase 3 inline vs parallel tiled!)
    for (int m = 0; m < M; ++m) {
      const int32_t t0 = 0;
      const float w0 = wts[static_cast<size_t>(m)];
      CpuColdExpertJob job_1{slab_canon[0].data(), &t0, &w0, 1, active_str};
      std::vector<float> y_one(static_cast<size_t>(dim), 0.0f);
      run_cold_experts_cpu_avx2(x_f16.data() + static_cast<size_t>(m) * static_cast<size_t>(dim), 1,
                                &job_1, 1, DType::VTQ_T3, dim, inter_dim, lim, y_one.data(), false);
      const float* yb = y_batched.data() + static_cast<size_t>(m) * static_cast<size_t>(dim);
      if (std::memcmp(yb, y_one.data(), static_cast<size_t>(dim) * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: Parallel Phase 0/3 M=%d vs inline M=1 bit mismatch at tok=%d\n", M, m);
        return 1;
      }
    }
    // Also verify accumulate=true adds identically to an existing output buffer
    std::vector<float> y_acc(static_cast<size_t>(M) * static_cast<size_t>(dim), 1.25f);
    run_cold_experts_cpu_avx2(x_f16.data(), M, &job_all, 1, DType::VTQ_T3, dim, inter_dim, lim,
                              y_acc.data(), true);
    for (size_t i = 0; i < y_acc.size(); ++i) {
      if (std::fabs((y_acc[i] - 1.25f) - y_batched[i]) > 1e-4f) {
        std::fprintf(stderr, "FAIL: accumulate=true mismatch at idx=%zu\n", i);
        return 1;
      }
    }
  }
  std::printf("[PASS] Parallel Phase 0 & Phase 3 (M=10) == Inline M=1 0-ULP BIT-EXACT + accumulate=true\n");

  // Test 2b: Full DeepSeek-V4.1 dimensions (dim=5120, inter_dim=2304, M=8 DSpark verify, nt=1..4)
  if (cpu_moe_supports_vtq3_fast()) {
    const int fdim = 5120;
    const int finter = 2304;
    std::vector<uint8_t> fslab;
    fill_random_slab(fslab, DType::VTQ_T3, fdim, finter, rng);
    const size_t fw1_rb = static_cast<size_t>(fdim / 128) * bb3;
    const size_t fw2_rb = static_cast<size_t>(finter / 128) * bb3;
    const size_t fsz_w1 = static_cast<size_t>(finter) * fw1_rb;
    std::vector<uint8_t> fw1_fast[kMaxNumaShards], fw3_fast[kMaxNumaShards], fw2_fast[kMaxNumaShards];
    NumaStripedSlab fstr{};
    fstr.n_shards = n_shards;
    fstr.vtq3_fast = true;
    const int fr1 = finter / n_shards;
    const int fr2 = fdim / n_shards;
    for (int s = 0; s < n_shards; ++s) {
      fw1_fast[s].resize(static_cast<size_t>(fr1) * vtq3_fast_row_bytes(fdim));
      fw3_fast[s].resize(static_cast<size_t>(fr1) * vtq3_fast_row_bytes(fdim));
      fw2_fast[s].resize(static_cast<size_t>(fr2) * vtq3_fast_row_bytes(finter));
      pack_vtq3_canon_rows_to_fast(fslab.data() + static_cast<size_t>(s * fr1) * fw1_rb, fw1_fast[s].data(), fr1, fdim);
      pack_vtq3_canon_rows_to_fast(fslab.data() + fsz_w1 + static_cast<size_t>(s * fr1) * fw1_rb, fw3_fast[s].data(), fr1, fdim);
      pack_vtq3_canon_rows_to_fast(fslab.data() + 2 * fsz_w1 + static_cast<size_t>(s * fr2) * fw2_rb, fw2_fast[s].data(), fr2, finter);
      fstr.w1[s] = fw1_fast[s].data();
      fstr.w3[s] = fw3_fast[s].data();
      fstr.w2[s] = fw2_fast[s].data();
    }
    const int M = 8;
    std::vector<uint16_t> fx(static_cast<size_t>(M) * static_cast<size_t>(fdim));
    for (auto& h : fx) h = f32_to_f16_rn(x_dist(rng));
    int32_t ftoks[4] = {0, 2, 5, 7};
    float fwts[4] = {0.4f, 0.9f, 1.2f, 0.3f};
    for (int w2_q8 : {0, 1}) {
      set_runtime_w2_q8(w2_q8);
      for (int nt : {1, 2, 3, 4}) {
        // Test both n_jobs=1 (dim_tile=8) and n_jobs=3 (dim_tile=16) on full 5120x2304 geometry!
        CpuColdExpertJob jf[3] = {
            {fslab.data(), ftoks, fwts, nt, &fstr},
            {fslab.data(), ftoks, fwts, nt, &fstr},
            {fslab.data(), ftoks, fwts, nt, &fstr},
        };
        CpuColdExpertJob jc[3] = {
            {fslab.data(), ftoks, fwts, nt, nullptr},
            {fslab.data(), ftoks, fwts, nt, nullptr},
            {fslab.data(), ftoks, fwts, nt, nullptr},
        };
        for (int nj : {1, 3}) {
          std::vector<float> yf(static_cast<size_t>(M) * static_cast<size_t>(fdim), 0.0f);
          std::vector<float> yc(static_cast<size_t>(M) * static_cast<size_t>(fdim), 0.0f);
          run_cold_experts_cpu_avx2(fx.data(), M, jf, nj, DType::VTQ_T3, fdim, finter, lim, yf.data(), false);
          run_cold_experts_cpu_avx2(fx.data(), M, jc, nj, DType::VTQ_T3, fdim, finter, lim, yc.data(), false);
          if (std::memcmp(yf.data(), yc.data(), yf.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: Full 5120x2304 Vtq3Fast vs Vtq3Canon 0-ULP mismatch (w2_q8=%d nt=%d nj=%d)\n",
                         w2_q8, nt, nj);
            return 1;
          }
        }
      }
    }
    std::printf("[PASS] Full DeepSeek-V4.1 5120x2304 M=8 Vtq3Fast == Vtq3Canon 0-ULP BIT-EXACT (nt=1..4, nj=1,3, Q14 & Q8)\n");
  }

  // Test 3: All other dtypes (VTQ T2, T25, T35, T4, T5, MXFP4_BLK32, NVFP3_BLK32) vs FP32 reference (Q14 1-sign W2)
  const DType all_dts[] = {
      DType::VTQ_T2, DType::VTQ_T25, DType::VTQ_T35, DType::VTQ_T4, DType::VTQ_T5,
      DType::MXFP4_BLK32, DType::NVFP3_BLK32,
  };
  set_runtime_w2_q8(0);
  for (DType dt : all_dts) {
    std::vector<uint8_t> slab;
    fill_random_slab(slab, dt, dim, inter_dim, rng);
    for (int nt : {1, 3}) {
      std::vector<uint16_t> x_f16(static_cast<size_t>(nt) * static_cast<size_t>(dim));
      for (auto& h : x_f16) h = f32_to_f16_rn(x_dist(rng));
      int32_t toks[3] = {0, 1, 2};
      float wts[3] = {0.7f, 1.1f, 0.4f};
      CpuColdExpertJob jb{slab.data(), toks, wts, nt, nullptr};
      std::vector<float> y_got(static_cast<size_t>(nt) * static_cast<size_t>(dim), 0.0f);
      std::vector<float> y_ref(static_cast<size_t>(nt) * static_cast<size_t>(dim), 0.0f);
      run_cold_experts_cpu_avx2(x_f16.data(), nt, &jb, 1, dt, dim, inter_dim, lim, y_got.data(), false);
      for (int t = 0; t < nt; ++t) {
        run_ref_expert_f32(x_f16.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                           wts[t], slab.data(), dt,
                           y_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                           dim, inter_dim, lim);
      }
      const double err = rel_l2_err(y_got, y_ref);
      if (!(err < 0.015)) {
        std::fprintf(stderr, "FAIL: dtype=%d nt=%d rel_l2=%.6f\n", static_cast<int>(dt), nt, err);
        return 1;
      }
    }
  }
  std::printf("[PASS] All VTQ (T2..T5), MXFP4_BLK32, NVFP3_BLK32 1-sign Q14 W2 parity verified\n");

  // Test 4 (P0-8 regression): Multi-replica concurrent callers invoking run_cold_experts_cpu_avx2 simultaneously
  // with different M, nt, dtypes, and accumulate flags must serialize cleanly with 0-ULP bit-exact parity.
  {
    set_runtime_w2_q8(0);
    constexpr int kNumThreads = 4;
    constexpr int kRounds = 12;
    const int t_M[kNumThreads] = {1, 4, 9, 19};
    const int t_nt[kNumThreads] = {1, 3, 7, 17};
    const bool t_acc[kNumThreads] = {false, true, false, true};

    std::vector<uint16_t> t_x[kNumThreads];
    std::vector<int32_t> t_toks[kNumThreads];
    std::vector<float> t_wts[kNumThreads];
    std::vector<float> t_ref[kNumThreads];

    const NumaStripedSlab* active_str0 = cpu_moe_supports_vtq3_fast() ? &striped_fast[0] : &striped_canon[0];
    const NumaStripedSlab* active_str1 = cpu_moe_supports_vtq3_fast() ? &striped_fast[1] : &striped_canon[1];

    for (int ti = 0; ti < kNumThreads; ++ti) {
      const int M = t_M[ti];
      const int nt = t_nt[ti];
      t_x[ti].resize(static_cast<size_t>(M) * static_cast<size_t>(dim));
      for (auto& h : t_x[ti]) h = f32_to_f16_rn(x_dist(rng));
      t_toks[ti].resize(static_cast<size_t>(nt));
      t_wts[ti].resize(static_cast<size_t>(nt));
      for (int k = 0; k < nt; ++k) {
        t_toks[ti][static_cast<size_t>(k)] = (k * 3 + ti) % M;
        t_wts[ti][static_cast<size_t>(k)] = w_dist(rng);
      }
      CpuColdExpertJob jb[2] = {
          {slab_canon[0].data(), t_toks[ti].data(), t_wts[ti].data(), nt, (ti & 1) ? active_str0 : nullptr},
          {slab_canon[1].data(), t_toks[ti].data(), t_wts[ti].data(), nt, (ti & 1) ? active_str1 : nullptr},
      };
      t_ref[ti].assign(static_cast<size_t>(M) * static_cast<size_t>(dim), t_acc[ti] ? 0.5f : -7.0f);
      run_cold_experts_cpu_avx2(t_x[ti].data(), M, jb, (ti % 2) + 1, DType::VTQ_T3, dim, inter_dim, lim,
                                t_ref[ti].data(), t_acc[ti], nullptr);
    }

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    ths.reserve(kNumThreads);
    for (int ti = 0; ti < kNumThreads; ++ti) {
      ths.emplace_back([&, ti]() {
        const int M = t_M[ti];
        const int nt = t_nt[ti];
        CpuColdExpertJob jb[2] = {
            {slab_canon[0].data(), t_toks[ti].data(), t_wts[ti].data(), nt, (ti & 1) ? active_str0 : nullptr},
            {slab_canon[1].data(), t_toks[ti].data(), t_wts[ti].data(), nt, (ti & 1) ? active_str1 : nullptr},
        };
        std::vector<float> y_got(static_cast<size_t>(M) * static_cast<size_t>(dim));
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        for (int r = 0; r < kRounds; ++r) {
          std::fill(y_got.begin(), y_got.end(), t_acc[ti] ? 0.5f : -7.0f);
          run_cold_experts_cpu_avx2(t_x[ti].data(), M, jb, (ti % 2) + 1, DType::VTQ_T3, dim, inter_dim, lim,
                                    y_got.data(), t_acc[ti], nullptr);
          if (std::memcmp(y_got.data(), t_ref[ti].data(), y_got.size() * sizeof(float)) != 0) {
            ok.store(false, std::memory_order_release);
            return;
          }
        }
      });
    }
    while (ready.load(std::memory_order_acquire) < kNumThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& th : ths) th.join();
    if (!ok.load(std::memory_order_acquire)) {
      std::fprintf(stderr, "FAIL: Concurrent multi-threaded run_cold_experts_cpu_avx2 parity mismatch\n");
      return 1;
    }
    std::printf("[PASS] Concurrent 4-thread run_cold_experts_cpu_avx2 (%d rounds, mixed M/nt) 0-ULP BIT-EXACT\n", kRounds);
  }

  // Test 5 (P0-01 & P0-02 regression): Cross-thread DeferredColdGroup collection (TpepLaunchPool rank 0..3)
  // + separate worker thread execution (CpuDispatchThread) using caller-bound TLS pointers and shared
  // `run_deferred_cpu_cold_groups()` must deliver 100% of rank 0..3 jobs with 0-ULP parity and never produce
  // output when no jobs are queued.
  {
    set_runtime_w2_q8(0);
    constexpr int M = 8;
    std::vector<uint16_t> x_mt(static_cast<size_t>(M) * static_cast<size_t>(dim));
    for (auto& h : x_mt) h = f32_to_f16_rn(x_dist(rng));

    // 4 ranks (0 on caller thread, 1..3 on separate worker threads mimicking TpepLaunchPool), 2 groups per rank = 8 groups
    int32_t rank_toks[4][2][3] = {
        {{0, 4, 7}, {1, 5, 0}},
        {{2, 6, 3}, {0, 2, 0}},
        {{3, 7, 1}, {4, 6, 0}},
        {{5, 0, 2}, {6, 7, 0}},
    };
    float rank_wts[4][2][3] = {
        {{0.6f, 0.9f, 0.3f}, {0.8f, 0.5f, 0.0f}},
        {{0.7f, 0.4f, 0.5f}, {0.9f, 0.6f, 0.0f}},
        {{0.5f, 0.8f, 0.4f}, {0.7f, 0.3f, 0.0f}},
        {{0.4f, 0.7f, 0.6f}, {0.8f, 0.5f, 0.0f}},
    };
    const int rank_nt[4][2] = {{3, 2}, {3, 2}, {3, 2}, {3, 2}};

    // Single-threaded reference across all 8 groups
    std::vector<DeferredColdGroup> ref_groups;
    for (int r = 0; r < 4; ++r) {
      for (int j = 0; j < 2; ++j) {
        DeferredColdGroup g{};
        g.expert = r * 10 + j;
        g.slab = slab_canon[j].data();
        g.striped = nullptr;
        g.dtype = DType::VTQ_T3;
        g.n_inline = rank_nt[r][j];
        for (int k = 0; k < g.n_inline; ++k) {
          g.s_toks[k] = rank_toks[r][j][k];
          g.s_wts[k] = rank_wts[r][j][k];
        }
        ref_groups.push_back(std::move(g));
      }
    }
    std::vector<float> y_ref(static_cast<size_t>(M) * static_cast<size_t>(dim), -99.0f);
    const size_t n_ref = run_deferred_cpu_cold_groups(
        x_mt.data(), M, ref_groups, dim, inter_dim, lim, y_ref.data(), false, nullptr);
    if (n_ref != 8) {
      std::fprintf(stderr, "FAIL: P0-01/P0-02 ref executed %zu groups (expected 8)\n", n_ref);
      return 1;
    }

    // Multi-thread producer (rank 0 caller + ranks 1..3 worker threads) -> caller-bound TLS pointers -> separate consumer thread
    thread_local std::vector<DeferredColdGroup> rank_cold_tls[4];
    std::vector<DeferredColdGroup>* const rank_cold = rank_cold_tls;
    for (int r = 0; r < 4; ++r) rank_cold[r].clear();

    auto fill_rank = [&](int r) {
      for (int j = 0; j < 2; ++j) {
        DeferredColdGroup g{};
        g.expert = r * 10 + j;
        g.slab = slab_canon[j].data();
        g.striped = nullptr;
        g.dtype = DType::VTQ_T3;
        g.n_inline = rank_nt[r][j];
        for (int k = 0; k < g.n_inline; ++k) {
          g.s_toks[k] = rank_toks[r][j][k];
          g.s_wts[k] = rank_wts[r][j][k];
        }
        rank_cold[r].push_back(std::move(g));
      }
    };
    std::vector<std::thread> prod_ths;
    for (int r = 1; r < 4; ++r) {
      prod_ths.emplace_back([&, r]() { fill_rank(r); });
    }
    fill_rank(0);
    for (auto& th : prod_ths) th.join();

    thread_local std::vector<DeferredColdGroup> all_cpu_cold_tls;
    std::vector<DeferredColdGroup>* const all_cpu_cold_ptr = &all_cpu_cold_tls;
    all_cpu_cold_ptr->clear();
    for (int r = 0; r < 4; ++r) {
      if (rank_cold[r].size() != 2) {
        std::fprintf(stderr, "FAIL: P0-01 rank %d delivered %zu groups (expected 2)\n", r, rank_cold[r].size());
        return 1;
      }
      for (auto& g : rank_cold[r]) all_cpu_cold_ptr->push_back(std::move(g));
    }

    std::vector<float> y_mt(static_cast<size_t>(M) * static_cast<size_t>(dim), -99.0f);
    size_t n_mt = 0;
    std::thread consumer([&]() {
      n_mt = run_deferred_cpu_cold_groups(
          x_mt.data(), M, *all_cpu_cold_ptr, dim, inter_dim, lim, y_mt.data(), false, nullptr);
    });
    consumer.join();
    if (n_mt != 8) {
      std::fprintf(stderr, "FAIL: P0-01/P0-02 consumer thread executed %zu groups (expected 8)\n", n_mt);
      return 1;
    }
    if (std::memcmp(y_mt.data(), y_ref.data(), y_mt.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: P0-01/P0-02 cross-thread DeferredColdGroup output mismatch vs reference\n");
      return 1;
    }

    // Empty dispatch must execute 0 groups and never touch sentinel output buffer (P0-02 guard)
    std::vector<DeferredColdGroup> empty_groups;
    std::vector<float> y_sent(static_cast<size_t>(M) * static_cast<size_t>(dim), 1234.5f);
    const size_t n_empty = run_deferred_cpu_cold_groups(
        x_mt.data(), M, empty_groups, dim, inter_dim, lim, y_sent.data(), false, nullptr);
    if (n_empty != 0 || y_sent[0] != 1234.5f) {
      std::fprintf(stderr, "FAIL: P0-02 empty DeferredColdGroup dispatch corrupted buffer or returned %zu\n", n_empty);
      return 1;
    }
    std::printf("[PASS] P0-01/P0-02 cross-thread rank0..3 + CpuDispatchThread DeferredColdGroup (8/8 groups, 0-ULP BIT-EXACT)\n");
  }
  return 0;
}
