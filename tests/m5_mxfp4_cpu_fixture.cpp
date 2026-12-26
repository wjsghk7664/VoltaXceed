// Host conformance test & benchmark fixture for Pack #5C / #5H / #5J:
//   - Zero-copy GGUF MXFP4 Row-Major (`Mxfp4Row`)
//   - Pack #5J-A Neuron-Major ReLU^2 ZeroSkip (`Mxfp4Nm`) + `transpose_mxfp4_row_to_nm`
//   - Pack #5J-B Canonical VTQ 1.0 (`VtqT2..VtqT5`) with AVX-512 VNNI+VL / AVX2 / Scalar
//   - Pack #5J-B Unrotated `Q2opt_g128` active-neuron `dW_up` residual refinement (`AsymT2Q2`)
//   - `--bench [--threads N] [--reps R]` CPU throughput microbenchmark for Mistral 5 Flash (D=1536, F=6144).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mistral5/mistral5_mxfp4_cpu.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace {

using vx::mistral5::mxfp4_cpu::BatchJob;
using vx::mistral5::mxfp4_cpu::CpuIsa;
using vx::mistral5::mxfp4_cpu::CpuWeightFmt;
using vx::mistral5::mxfp4_cpu::HostMxfp4ExpertDesc;
using vx::mistral5::mxfp4_cpu::Mxfp4CpuPool;
using vx::mistral5::mxfp4_cpu::SparsityStats;

uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f32(uint32_t& s, float scale = 1.0f) {
  return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

float rand_gauss(uint32_t& s, float sigma = 1.0f) {
  // Irwin-Hall sum of 6 uniforms -> smooth near-Gaussian without log/cos issues
  float sum = 0.0f;
  for (int i = 0; i < 6; ++i) sum += (static_cast<float>(xorshift32(s) & 0xFFFFu) / 65536.0f - 0.5f);
  return sum * 1.41421356f * sigma;
}

uint16_t encode_f16_simple(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int e = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t m = (x >> 13) & 0x3FFu;
  if (e <= 0) return static_cast<uint16_t>(sign);
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | m);
}

std::vector<uint8_t> make_random_mxfp4_matrix(uint32_t& rng, int rows, int cols) {
  const int nb32 = cols / 32;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(nb32) * 17);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb32; ++b) {
      uint8_t* bp = buf.data() + (static_cast<size_t>(r) * nb32 + b) * 17;
      // Reasonable UE8M0 exponents in [122..130] (scales 2^-5 .. 2^3) so dots stay well-conditioned
      bp[0] = static_cast<uint8_t>(122 + (xorshift32(rng) % 9));
      for (int j = 0; j < 16; ++j) {
        bp[1 + j] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
      }
    }
  }
  return buf;
}

std::vector<uint8_t> make_random_vtq_matrix(uint32_t& rng, int rows, int cols, CpuWeightFmt fmt) {
  const int bb = vx::quant::vtq::block_bytes(static_cast<int>(fmt));
  const int nb128 = cols / 128;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(nb128) * static_cast<size_t>(bb));
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb128; ++b) {
      uint8_t* bp = buf.data() + (static_cast<size_t>(r) * nb128 + b) * static_cast<size_t>(bb);
      const float d = 0.02f + 0.04f * (static_cast<float>(xorshift32(rng) & 0xFFu) / 255.0f);
      const uint16_t dh = encode_f16_simple(d);
      bp[0] = static_cast<uint8_t>(dh & 0xFFu);
      bp[1] = static_cast<uint8_t>((dh >> 8) & 0xFFu);
      for (int j = 2; j < bb; ++j) {
        bp[j] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
      }
    }
  }
  return buf;
}

std::vector<float> dequant_mxfp4_matrix(const uint8_t* raw, int rows, int cols) {
  std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  const int nb32 = cols / 32;
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb32; ++b) {
      const uint8_t* bp = raw + (static_cast<size_t>(r) * nb32 + b) * 17;
      vx::quant::nvfp::dequant_block_mxfp4(bp, out.data() + static_cast<size_t>(r) * cols + b * 32);
    }
  }
  return out;
}

std::vector<float> dequant_vtq_matrix(const uint8_t* raw, int rows, int cols, CpuWeightFmt fmt) {
  std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  const int t = static_cast<int>(fmt);
  const int bb = vx::quant::vtq::block_bytes(t);
  const int nb128 = cols / 128;
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb128; ++b) {
      const uint8_t* bp = raw + (static_cast<size_t>(r) * nb128 + b) * static_cast<size_t>(bb);
      float* dst = out.data() + static_cast<size_t>(r) * cols + b * 128;
      switch (fmt) {
        case CpuWeightFmt::VtqT2:   vx::quant::vtq::dequant_block_vtq_t2(bp, dst); break;
        case CpuWeightFmt::VtqT2P5: vx::quant::vtq::dequant_block_vtq_t2p5(bp, dst); break;
        case CpuWeightFmt::VtqT3:   vx::quant::vtq::dequant_block_vtq_t3(bp, dst); break;
        case CpuWeightFmt::VtqT3P5: vx::quant::vtq::dequant_block_vtq_t3p5(bp, dst); break;
        case CpuWeightFmt::VtqT4:   vx::quant::vtq::dequant_block_vtq_t4(bp, dst); break;
        case CpuWeightFmt::VtqT5:   vx::quant::vtq::dequant_block_vtq_t5(bp, dst); break;
        default: break;
      }
    }
  }
  return out;
}

float ref_clamped_relu2(float x, float clamp_c) {
  const float pos = (x > 0.0f) ? x : 0.0f;
  if (clamp_c <= 0.0f) return pos * pos;
  const float y = clamp_c * std::tanh(pos / clamp_c);
  return y * y;
}

void compute_max_diff(const std::vector<float>& a, const std::vector<float>& b,
                      double& max_abs, double& max_ref, double& rel) {
  max_abs = 0.0;
  max_ref = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    max_ref = std::max(max_ref, std::fabs(static_cast<double>(b[i])));
  }
  rel = max_abs / std::max(1.0, max_ref);
}

double compute_sqnr_db(const std::vector<float>& ref, const std::vector<float>& test) {
  double p_sig = 0.0, p_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = static_cast<double>(ref[i]);
    const double e = r - static_cast<double>(test[i]);
    p_sig += r * r;
    p_err += e * e;
  }
  return 10.0 * std::log10(p_sig / std::max(p_err, 1e-30));
}

void run_reference_moe_fp64(const std::vector<std::vector<float>>& up_mats,
                            const std::vector<std::vector<float>>& dn_mats,
                            bool dn_is_nm,
                            const std::vector<int32_t>& eff_ffs,
                            const std::vector<int32_t>& starts,
                            const std::vector<int32_t>& cell_row,
                            const std::vector<float>& cell_w,
                            const std::vector<float>& z_in,
                            int R, int D, float clamp_c,
                            std::vector<float>& z_out,
                            uint64_t* out_exact_zeros = nullptr) {
  z_out.assign(static_cast<size_t>(R) * static_cast<size_t>(D), 0.0f);
  uint64_t zeros = 0;
  const int n_exp = static_cast<int>(eff_ffs.size());
  for (int e = 0; e < n_exp; ++e) {
    const int F = eff_ffs[static_cast<size_t>(e)];
    if (F <= 0) continue;
    const auto& w_up = up_mats[static_cast<size_t>(e)];
    const auto& w_dn = dn_mats[static_cast<size_t>(e)];
    for (int c = starts[static_cast<size_t>(e)]; c < starts[static_cast<size_t>(e + 1)]; ++c) {
      const int rw = cell_row[static_cast<size_t>(c)];
      const float cw = cell_w[static_cast<size_t>(c)];
      std::vector<float> h(static_cast<size_t>(F), 0.0f);
      for (int f = 0; f < F; ++f) {
        double acc = 0.0;
        for (int k = 0; k < D; ++k) {
          acc += static_cast<double>(w_up[static_cast<size_t>(f) * D + k]) *
                 static_cast<double>(z_in[static_cast<size_t>(rw) * D + k]);
        }
        h[static_cast<size_t>(f)] = ref_clamped_relu2(static_cast<float>(acc), clamp_c);
        if (h[static_cast<size_t>(f)] == 0.0f) ++zeros;
      }
      if (dn_is_nm) {
        std::vector<double> y_acc(static_cast<size_t>(D), 0.0);
        for (int f = 0; f < F; ++f) {
          const double hf = static_cast<double>(h[static_cast<size_t>(f)]);
          if (hf == 0.0) continue;
          const float* row = w_dn.data() + static_cast<size_t>(f) * D;
          for (int d = 0; d < D; ++d) y_acc[static_cast<size_t>(d)] += hf * static_cast<double>(row[d]);
        }
        for (int d = 0; d < D; ++d) {
          z_out[static_cast<size_t>(rw) * D + d] += cw * static_cast<float>(y_acc[static_cast<size_t>(d)]);
        }
      } else {
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int f = 0; f < F; ++f) {
            acc += static_cast<double>(w_dn[static_cast<size_t>(d) * F + f]) *
                   static_cast<double>(h[static_cast<size_t>(f)]);
          }
          z_out[static_cast<size_t>(rw) * D + d] += cw * static_cast<float>(acc);
        }
      }
    }
  }
  if (out_exact_zeros) *out_exact_zeros = zeros;
}

// -----------------------------------------------------------------------------
// 1. Original Pack #5C Mxfp4Row parity test
// -----------------------------------------------------------------------------
bool check_mxfp4_row_case(const char* name, int R, int D, const std::vector<int32_t>& eff_ffs,
                          float clamp_c, uint32_t seed) {
  uint32_t rng = seed;
  const int n_exp = static_cast<int>(eff_ffs.size());
  std::vector<std::vector<uint8_t>> up_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<uint8_t>> dn_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> up_f32(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_f32(static_cast<size_t>(n_exp));
  std::vector<HostMxfp4ExpertDesc> descs(static_cast<size_t>(n_exp));
  for (int e = 0; e < n_exp; ++e) {
    const int F = eff_ffs[static_cast<size_t>(e)];
    if (F > 0) {
      up_mats[static_cast<size_t>(e)] = make_random_mxfp4_matrix(rng, F, D);
      dn_mats[static_cast<size_t>(e)] = make_random_mxfp4_matrix(rng, D, F);
      up_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(up_mats[static_cast<size_t>(e)].data(), F, D);
      dn_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(dn_mats[static_cast<size_t>(e)].data(), D, F);
      descs[static_cast<size_t>(e)].up_ptr = up_mats[static_cast<size_t>(e)].data();
      descs[static_cast<size_t>(e)].dn_ptr = dn_mats[static_cast<size_t>(e)].data();
      descs[static_cast<size_t>(e)].eff_ff = F;
    }
  }

  std::vector<int32_t> starts{0}, cell_row;
  std::vector<float> cell_w;
  for (int e = 0; e < n_exp; ++e) {
    const int cnt = 1 + static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(std::max(1, R)));
    for (int i = 0; i < cnt; ++i) {
      cell_row.push_back(static_cast<int32_t>((e + i) % R));
      cell_w.push_back(0.25f + 0.15f * static_cast<float>((i + e) % 4));
    }
    starts.push_back(static_cast<int32_t>(cell_row.size()));
  }

  std::vector<float> z_in(static_cast<size_t>(R) * static_cast<size_t>(D));
  for (float& v : z_in) v = rand_f32(rng, 0.35f);

  std::vector<float> z_ref;
  run_reference_moe_fp64(up_f32, dn_f32, false, eff_ffs, starts, cell_row, cell_w, z_in, R, D, clamp_c, z_ref);

  auto verify_isa = [&](CpuIsa isa, int n_threads, const char* tag) -> bool {
    std::vector<float> z_got(static_cast<size_t>(R) * static_cast<size_t>(D), -123.0f);
    BatchJob job{};
    job.experts = descs.data();
    job.n_experts = n_exp;
    job.starts = starts.data();
    job.cell_row = cell_row.data();
    job.cell_w = cell_w.data();
    job.n_cells = static_cast<int>(cell_row.size());
    job.z_in = z_in.data();
    job.R = R;
    job.D_lat = D;
    job.clamp_c = clamp_c;
    job.z_out = z_got.data();
    vx::mistral5::mxfp4_cpu::run_batch_sync(job, isa, n_threads);

    double max_abs = 0.0, max_ref = 0.0, rel = 0.0;
    compute_max_diff(z_got, z_ref, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-4) {
      std::fprintf(stderr, "FAIL [%s / %s]: max_abs=%.6g max_ref=%.6g rel=%.6g\n", name, tag, max_abs, max_ref, rel);
      return false;
    }
    std::printf("PASS [%s / %s]: max_abs=%.3e rel=%.3e\n", name, tag, max_abs, rel);
    return true;
  };

  if (!verify_isa(CpuIsa::Scalar, 1, "scalar-1t")) return false;
  if (!verify_isa(CpuIsa::Scalar, 4, "scalar-4t")) return false;
  const auto auto_isa = vx::mistral5::fitq1_cpu::select_cpu_isa();
  if (auto_isa == CpuIsa::Avx2) {
    if (!verify_isa(CpuIsa::Avx2, 1, "simd-1t")) return false;
    if (!verify_isa(CpuIsa::Avx2, 4, "simd-4t")) return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// 2. Pack #5J-A: transpose_mxfp4_row_to_nm + Mxfp4Nm ReLU^2 ZeroSkip & Threshold
// -----------------------------------------------------------------------------
bool check_mxfp4_nm_case(const char* name, int R, int D, const std::vector<int32_t>& eff_ffs,
                         float clamp_c, float dn_tau, int dn_topk_pct, uint32_t seed) {
  uint32_t rng = seed;
  const int n_exp = static_cast<int>(eff_ffs.size());
  std::vector<std::vector<uint8_t>> up_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<uint8_t>> dn_nm_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_norms(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> up_f32(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_nm_f32(static_cast<size_t>(n_exp));
  std::vector<HostMxfp4ExpertDesc> descs(static_cast<size_t>(n_exp));

  for (int e = 0; e < n_exp; ++e) {
    const int F = eff_ffs[static_cast<size_t>(e)];
    if (F <= 0) continue;
    up_mats[static_cast<size_t>(e)] = make_random_mxfp4_matrix(rng, F, D);
    auto dn_row = make_random_mxfp4_matrix(rng, D, F);
    const auto dn_row_f32 = dequant_mxfp4_matrix(dn_row.data(), D, F);

    dn_nm_mats[static_cast<size_t>(e)].resize(static_cast<size_t>(F) * static_cast<size_t>(D / 32) * 17);
    dn_norms[static_cast<size_t>(e)].resize(static_cast<size_t>(F));
    vx::mistral5::mxfp4_cpu::transpose_mxfp4_row_to_nm(
        dn_row.data(), D, F, dn_nm_mats[static_cast<size_t>(e)].data(), dn_norms[static_cast<size_t>(e)].data());

    up_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(up_mats[static_cast<size_t>(e)].data(), F, D);
    dn_nm_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(dn_nm_mats[static_cast<size_t>(e)].data(), F, D);

    // Verify transpose fidelity & exact per-neuron L2 norms
    std::vector<float> dn_row_T(static_cast<size_t>(F) * static_cast<size_t>(D));
    for (int f = 0; f < F; ++f) {
      double ss = 0.0;
      for (int d = 0; d < D; ++d) {
        const float v = dn_row_f32[static_cast<size_t>(d) * F + f];
        dn_row_T[static_cast<size_t>(f) * D + d] = v;
        ss += static_cast<double>(v) * static_cast<double>(v);
      }
      const float ref_norm = static_cast<float>(std::sqrt(ss));
      const float got_norm = dn_norms[static_cast<size_t>(e)][static_cast<size_t>(f)];
      if (std::fabs(got_norm - ref_norm) / std::max(1.0f, ref_norm) > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: dn_norm mismatch e=%d f=%d got=%.6g ref=%.6g\n",
                     name, e, f, got_norm, ref_norm);
        return false;
      }
    }
    const double tr_sqnr = compute_sqnr_db(dn_row_T, dn_nm_f32[static_cast<size_t>(e)]);
    if (tr_sqnr < 16.0) {
      std::fprintf(stderr, "FAIL [%s]: transpose_mxfp4_row_to_nm SQNR too low (%.2f dB)\n", name, tr_sqnr);
      return false;
    }

    descs[static_cast<size_t>(e)].up_ptr = up_mats[static_cast<size_t>(e)].data();
    descs[static_cast<size_t>(e)].dn_ptr = dn_nm_mats[static_cast<size_t>(e)].data();
    descs[static_cast<size_t>(e)].eff_ff = F;
    descs[static_cast<size_t>(e)].up_fmt = CpuWeightFmt::Mxfp4Row;
    descs[static_cast<size_t>(e)].dn_fmt = CpuWeightFmt::Mxfp4Nm;
    descs[static_cast<size_t>(e)].dn_norm_ptr = dn_norms[static_cast<size_t>(e)].data();
  }

  std::vector<int32_t> starts{0}, cell_row;
  std::vector<float> cell_w;
  for (int e = 0; e < n_exp; ++e) {
    const int cnt = 1 + static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(std::max(1, R)));
    for (int i = 0; i < cnt; ++i) {
      cell_row.push_back(static_cast<int32_t>((e + i) % R));
      cell_w.push_back(0.25f + 0.15f * static_cast<float>((i + e) % 4));
    }
    starts.push_back(static_cast<int32_t>(cell_row.size()));
  }

  std::vector<float> z_in(static_cast<size_t>(R) * static_cast<size_t>(D));
  for (float& v : z_in) v = rand_f32(rng, 0.35f);

  std::vector<float> z_fp64;
  uint64_t ref_zeros = 0;
  run_reference_moe_fp64(up_f32, dn_nm_f32, true, eff_ffs, starts, cell_row, cell_w,
                         z_in, R, D, clamp_c, z_fp64, &ref_zeros);

  std::vector<float> z_scalar_1t(static_cast<size_t>(R) * static_cast<size_t>(D), 0.0f);
  SparsityStats st_scalar_1t{};
  auto run_one = [&](CpuIsa isa, int n_threads, std::vector<float>& z_out, SparsityStats& stats) {
    z_out.assign(static_cast<size_t>(R) * static_cast<size_t>(D), -77.0f);
    BatchJob job{};
    job.experts = descs.data();
    job.n_experts = n_exp;
    job.starts = starts.data();
    job.cell_row = cell_row.data();
    job.cell_w = cell_w.data();
    job.n_cells = static_cast<int>(cell_row.size());
    job.z_in = z_in.data();
    job.R = R;
    job.D_lat = D;
    job.clamp_c = clamp_c;
    job.z_out = z_out.data();
    job.dn_skip_tau = dn_tau;
    job.dn_topk_pct = dn_topk_pct;
    job.collect_sparsity = true;
    vx::mistral5::mxfp4_cpu::run_batch_sync(job, isa, n_threads, &stats);
  };

  run_one(CpuIsa::Scalar, 1, z_scalar_1t, st_scalar_1t);
  if (dn_tau == 0.0f && dn_topk_pct == 0) {
    double max_abs = 0.0, max_ref = 0.0, rel = 0.0;
    compute_max_diff(z_scalar_1t, z_fp64, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-4) {
      std::fprintf(stderr, "FAIL [%s / exact-fp64]: max_abs=%.6g rel=%.6g\n", name, max_abs, rel);
      return false;
    }
    if (st_scalar_1t.exact_zero_neurons != ref_zeros || st_scalar_1t.skipped_dn_neurons != ref_zeros) {
      std::fprintf(stderr, "FAIL [%s / sparsity]: zero=%llu skip=%llu ref=%llu\n",
                   name,
                   static_cast<unsigned long long>(st_scalar_1t.exact_zero_neurons),
                   static_cast<unsigned long long>(st_scalar_1t.skipped_dn_neurons),
                   static_cast<unsigned long long>(ref_zeros));
      return false;
    }
    std::printf("PASS [%s / exact-fp64]: max_abs=%.3e rel=%.3e (zeros=%llu/%llu %.1f%%)\n",
                name, max_abs, rel,
                static_cast<unsigned long long>(st_scalar_1t.exact_zero_neurons),
                static_cast<unsigned long long>(st_scalar_1t.total_neurons),
                100.0 * static_cast<double>(st_scalar_1t.exact_zero_neurons) /
                    std::max(1.0, static_cast<double>(st_scalar_1t.total_neurons)));
  } else {
    if (st_scalar_1t.skipped_dn_neurons <= st_scalar_1t.exact_zero_neurons) {
      std::fprintf(stderr, "FAIL [%s / threshold]: skipped (%llu) did not exceed exact_zero (%llu)\n",
                   name,
                   static_cast<unsigned long long>(st_scalar_1t.skipped_dn_neurons),
                   static_cast<unsigned long long>(st_scalar_1t.exact_zero_neurons));
      return false;
    }
    std::printf("PASS [%s / threshold-stats]: skipped=%llu/%llu (%.1f%%, exact_zero=%.1f%%)\n",
                name,
                static_cast<unsigned long long>(st_scalar_1t.skipped_dn_neurons),
                static_cast<unsigned long long>(st_scalar_1t.total_neurons),
                100.0 * static_cast<double>(st_scalar_1t.skipped_dn_neurons) /
                    std::max(1.0, static_cast<double>(st_scalar_1t.total_neurons)),
                100.0 * static_cast<double>(st_scalar_1t.exact_zero_neurons) /
                    std::max(1.0, static_cast<double>(st_scalar_1t.total_neurons)));
  }

  auto check_against_scalar = [&](CpuIsa isa, int nt, const char* tag) -> bool {
    std::vector<float> z_got;
    SparsityStats st{};
    run_one(isa, nt, z_got, st);
    double max_abs = 0.0, max_ref = 0.0, rel = 0.0;
    compute_max_diff(z_got, z_scalar_1t, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-4 || st.total_neurons != st_scalar_1t.total_neurons) {
      std::fprintf(stderr, "FAIL [%s / %s]: max_abs=%.6g rel=%.6g\n", name, tag, max_abs, rel);
      return false;
    }
    std::printf("PASS [%s / %s]: max_abs=%.3e rel=%.3e\n", name, tag, max_abs, rel);
    return true;
  };

  if (!check_against_scalar(CpuIsa::Scalar, 4, "scalar-4t")) return false;
  if (vx::mistral5::fitq1_cpu::select_cpu_isa() == CpuIsa::Avx2) {
    if (!check_against_scalar(CpuIsa::Avx2, 1, "simd-1t")) return false;
    if (!check_against_scalar(CpuIsa::Avx2, 4, "simd-4t")) return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// 3. Pack #5J-B: Canonical VTQ_T2..T5 (all 6 tiers) Scalar vs AVX2/VNNI & FP64
// -----------------------------------------------------------------------------
bool check_vtq_tier(const char* name, CpuWeightFmt up_fmt, CpuWeightFmt dn_fmt,
                    int R, int D, const std::vector<int32_t>& eff_ffs, float clamp_c, uint32_t seed) {
  uint32_t rng = seed;
  const int n_exp = static_cast<int>(eff_ffs.size());
  std::vector<std::vector<uint8_t>> up_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<uint8_t>> dn_mats(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> up_f32(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_f32(static_cast<size_t>(n_exp));
  std::vector<HostMxfp4ExpertDesc> descs(static_cast<size_t>(n_exp));

  const bool dn_is_nm = (dn_fmt == CpuWeightFmt::Mxfp4Nm);
  for (int e = 0; e < n_exp; ++e) {
    const int F = eff_ffs[static_cast<size_t>(e)];
    if (F <= 0) continue;
    up_mats[static_cast<size_t>(e)] = make_random_vtq_matrix(rng, F, D, up_fmt);
    up_f32[static_cast<size_t>(e)] = dequant_vtq_matrix(up_mats[static_cast<size_t>(e)].data(), F, D, up_fmt);
    if (dn_is_nm) {
      dn_mats[static_cast<size_t>(e)] = make_random_mxfp4_matrix(rng, F, D);
      dn_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(dn_mats[static_cast<size_t>(e)].data(), F, D);
    } else {
      dn_mats[static_cast<size_t>(e)] = make_random_vtq_matrix(rng, D, F, dn_fmt);
      dn_f32[static_cast<size_t>(e)] = dequant_vtq_matrix(dn_mats[static_cast<size_t>(e)].data(), D, F, dn_fmt);
    }
    descs[static_cast<size_t>(e)].up_ptr = up_mats[static_cast<size_t>(e)].data();
    descs[static_cast<size_t>(e)].dn_ptr = dn_mats[static_cast<size_t>(e)].data();
    descs[static_cast<size_t>(e)].eff_ff = F;
    descs[static_cast<size_t>(e)].up_fmt = up_fmt;
    descs[static_cast<size_t>(e)].dn_fmt = dn_fmt;
  }

  std::vector<int32_t> starts{0}, cell_row;
  std::vector<float> cell_w;
  for (int e = 0; e < n_exp; ++e) {
    const int cnt = 1 + static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(std::max(1, R)));
    for (int i = 0; i < cnt; ++i) {
      cell_row.push_back(static_cast<int32_t>((e + i) % R));
      cell_w.push_back(0.3f + 0.1f * static_cast<float>((i + e) % 3));
    }
    starts.push_back(static_cast<int32_t>(cell_row.size()));
  }

  std::vector<float> z_in(static_cast<size_t>(R) * static_cast<size_t>(D));
  for (float& v : z_in) v = rand_gauss(rng, 0.35f);

  std::vector<float> z_fp64;
  run_reference_moe_fp64(up_f32, dn_f32, dn_is_nm, eff_ffs, starts, cell_row, cell_w,
                         z_in, R, D, clamp_c, z_fp64);

  auto run_one = [&](CpuIsa isa, int nt) -> std::vector<float> {
    std::vector<float> z_out(static_cast<size_t>(R) * static_cast<size_t>(D), -55.0f);
    BatchJob job{};
    job.experts = descs.data();
    job.n_experts = n_exp;
    job.starts = starts.data();
    job.cell_row = cell_row.data();
    job.cell_w = cell_w.data();
    job.n_cells = static_cast<int>(cell_row.size());
    job.z_in = z_in.data();
    job.R = R;
    job.D_lat = D;
    job.clamp_c = clamp_c;
    job.z_out = z_out.data();
    vx::mistral5::mxfp4_cpu::run_batch_sync(job, isa, nt);
    return z_out;
  };

  const auto z_s1 = run_one(CpuIsa::Scalar, 1);
  // Check Scalar integer Q8/Q14 path against FP64 dequantized VTQ reference (expect > 35 dB SQNR)
  const double sqnr_fp64 = compute_sqnr_db(z_fp64, z_s1);
  if (!std::isfinite(sqnr_fp64) || sqnr_fp64 < 34.0) {
    std::fprintf(stderr, "FAIL [%s / vs-fp64]: SQNR=%.2f dB (< 34 dB)\n", name, sqnr_fp64);
    return false;
  }

  auto check_simd = [&](CpuIsa isa, int nt, const char* tag) -> bool {
    const auto z_got = run_one(isa, nt);
    double max_abs = 0.0, max_ref = 0.0, rel = 0.0;
    compute_max_diff(z_got, z_s1, max_abs, max_ref, rel);
    // Integer dot paths (Q8 / Q14Split32) are mathematically identical between Scalar / AVX2 / VNNI!
    if (!std::isfinite(max_abs) || rel > 1e-5) {
      std::fprintf(stderr, "FAIL [%s / %s]: max_abs=%.6g rel=%.6g\n", name, tag, max_abs, rel);
      return false;
    }
    std::printf("PASS [%s / %s]: vs-scalar rel=%.3e (vs-fp64=%.2f dB)\n", name, tag, rel, sqnr_fp64);
    return true;
  };

  if (!check_simd(CpuIsa::Scalar, 4, "scalar-4t")) return false;
  if (vx::mistral5::fitq1_cpu::select_cpu_isa() == CpuIsa::Avx2) {
    if (!check_simd(CpuIsa::Avx2, 1, "simd-1t")) return false;
    if (!check_simd(CpuIsa::Avx2, 4, "simd-4t")) return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// 4. Pack #5J-B: Q2opt_g128 codec + AsymT2Q2 (VtqT2 + Q2opt dW_up + Mxfp4Nm)
// -----------------------------------------------------------------------------
bool check_asym_t2q2_case(uint32_t seed) {
  uint32_t rng = seed;
  // 4A. Q2opt_g128 roundtrip SQNR & zero-row test
  {
    constexpr int K = 1536;
    std::vector<float> src(K), dst(K);
    for (float& v : src) v = rand_gauss(rng, 0.05f);
    std::vector<uint8_t> enc((K / 128) * 34);
    vx::mistral5::mxfp4_cpu::encode_q2opt_g128_row(src.data(), K, enc.data());
    vx::mistral5::mxfp4_cpu::dequant_q2opt_g128_row(enc.data(), K, dst.data());
    const double sqnr = compute_sqnr_db(src, dst);
    if (sqnr < 8.5) {
      std::fprintf(stderr, "FAIL [q2opt_g128_roundtrip]: SQNR=%.2f dB (< 8.5 dB)\n", sqnr);
      return false;
    }
    std::printf("PASS [q2opt_g128_roundtrip]: 2.125-bpw Gaussian SQNR=%.2f dB\n", sqnr);

    // Zero row must decode to exact 0.0f
    std::vector<float> zeros(K, 0.0f);
    vx::mistral5::mxfp4_cpu::encode_q2opt_g128_row(zeros.data(), K, enc.data());
    vx::mistral5::mxfp4_cpu::dequant_q2opt_g128_row(enc.data(), K, dst.data());
    for (float v : dst) {
      if (v != 0.0f) {
        std::fprintf(stderr, "FAIL [q2opt_g128_zero]: expected 0.0f got %.6g\n", v);
        return false;
      }
    }
  }

  // 4B. Full AsymT2Q2 pipeline: Scalar vs SIMD parity + measurable fidelity gain over bare VtqT2!
  const int R = 4, D = 256;
  const std::vector<int32_t> eff_ffs = {256, 0, 384, 256};
  const int n_exp = static_cast<int>(eff_ffs.size());
  const float clamp_c = 7.0f;

  std::vector<std::vector<uint8_t>> up_t2(static_cast<size_t>(n_exp));
  std::vector<std::vector<uint8_t>> up_res_q2(static_cast<size_t>(n_exp));
  std::vector<std::vector<uint8_t>> dn_nm(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_norms(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> up_true_f32(static_cast<size_t>(n_exp));
  std::vector<std::vector<float>> dn_nm_f32(static_cast<size_t>(n_exp));
  std::vector<HostMxfp4ExpertDesc> descs_bare(static_cast<size_t>(n_exp));
  std::vector<HostMxfp4ExpertDesc> descs_asym(static_cast<size_t>(n_exp));

  for (int e = 0; e < n_exp; ++e) {
    const int F = eff_ffs[static_cast<size_t>(e)];
    if (F <= 0) continue;
    up_t2[static_cast<size_t>(e)] = make_random_vtq_matrix(rng, F, D, CpuWeightFmt::VtqT2);
    auto base_f32 = dequant_vtq_matrix(up_t2[static_cast<size_t>(e)].data(), F, D, CpuWeightFmt::VtqT2);
    // Construct true W_up = base_f32 + synthetic residual (approx 35% of base RMS -> ~9 dB base SQNR!)
    up_true_f32[static_cast<size_t>(e)].resize(base_f32.size());
    up_res_q2[static_cast<size_t>(e)].resize(static_cast<size_t>(F) * static_cast<size_t>(D / 128) * 34);
    for (int f = 0; f < F; ++f) {
      std::vector<float> res_row(static_cast<size_t>(D));
      for (int k = 0; k < D; ++k) {
        const float r = rand_gauss(rng, 0.045f);
        res_row[static_cast<size_t>(k)] = r;
        up_true_f32[static_cast<size_t>(e)][static_cast<size_t>(f) * D + k] =
            base_f32[static_cast<size_t>(f) * D + k] + r;
      }
      vx::mistral5::mxfp4_cpu::encode_q2opt_g128_row(
          res_row.data(), D, up_res_q2[static_cast<size_t>(e)].data() + static_cast<size_t>(f) * (D / 128) * 34);
    }

    auto dn_row = make_random_mxfp4_matrix(rng, D, F);
    dn_nm[static_cast<size_t>(e)].resize(static_cast<size_t>(F) * static_cast<size_t>(D / 32) * 17);
    dn_norms[static_cast<size_t>(e)].resize(static_cast<size_t>(F));
    vx::mistral5::mxfp4_cpu::transpose_mxfp4_row_to_nm(
        dn_row.data(), D, F, dn_nm[static_cast<size_t>(e)].data(), dn_norms[static_cast<size_t>(e)].data());
    dn_nm_f32[static_cast<size_t>(e)] = dequant_mxfp4_matrix(dn_nm[static_cast<size_t>(e)].data(), F, D);

    descs_bare[static_cast<size_t>(e)].up_ptr = up_t2[static_cast<size_t>(e)].data();
    descs_bare[static_cast<size_t>(e)].dn_ptr = dn_nm[static_cast<size_t>(e)].data();
    descs_bare[static_cast<size_t>(e)].eff_ff = F;
    descs_bare[static_cast<size_t>(e)].up_fmt = CpuWeightFmt::VtqT2;
    descs_bare[static_cast<size_t>(e)].dn_fmt = CpuWeightFmt::Mxfp4Nm;
    descs_bare[static_cast<size_t>(e)].dn_norm_ptr = dn_norms[static_cast<size_t>(e)].data();

    descs_asym[static_cast<size_t>(e)] = descs_bare[static_cast<size_t>(e)];
    descs_asym[static_cast<size_t>(e)].up_res_q2_ptr = up_res_q2[static_cast<size_t>(e)].data();
  }

  std::vector<int32_t> starts{0}, cell_row;
  std::vector<float> cell_w;
  for (int e = 0; e < n_exp; ++e) {
    for (int i = 0; i < 2; ++i) {
      cell_row.push_back(static_cast<int32_t>((e + i) % R));
      cell_w.push_back(0.4f + 0.1f * static_cast<float>(i));
    }
    starts.push_back(static_cast<int32_t>(cell_row.size()));
  }
  std::vector<float> z_in(static_cast<size_t>(R) * static_cast<size_t>(D));
  for (float& v : z_in) v = rand_gauss(rng, 0.45f);

  std::vector<float> z_true;
  run_reference_moe_fp64(up_true_f32, dn_nm_f32, true, eff_ffs, starts, cell_row, cell_w,
                         z_in, R, D, clamp_c, z_true);

  auto run_cfg = [&](const std::vector<HostMxfp4ExpertDesc>& d, CpuIsa isa, int nt,
                     int res_pct, int dn_topk, SparsityStats& st) -> std::vector<float> {
    std::vector<float> z_out(static_cast<size_t>(R) * static_cast<size_t>(D), 0.0f);
    BatchJob job{};
    job.experts = d.data();
    job.n_experts = n_exp;
    job.starts = starts.data();
    job.cell_row = cell_row.data();
    job.cell_w = cell_w.data();
    job.n_cells = static_cast<int>(cell_row.size());
    job.z_in = z_in.data();
    job.R = R;
    job.D_lat = D;
    job.clamp_c = clamp_c;
    job.z_out = z_out.data();
    job.up_res_topk_pct = res_pct;
    job.dn_skip_tau = 0.0f;
    job.dn_topk_pct = dn_topk;
    job.collect_sparsity = true;
    vx::mistral5::mxfp4_cpu::run_batch_sync(job, isa, nt, &st);
    return z_out;
  };

  SparsityStats st_bare{}, st_s1{}, st_s4{}, st_simd1{}, st_simd4{};
  const auto z_bare = run_cfg(descs_bare, CpuIsa::Scalar, 1, 0, 0, st_bare);
  const auto z_s1   = run_cfg(descs_asym, CpuIsa::Scalar, 1, 25, 0, st_s1);
  const auto z_s4   = run_cfg(descs_asym, CpuIsa::Scalar, 4, 25, 0, st_s4);

  const double sqnr_bare = compute_sqnr_db(z_true, z_bare);
  const double sqnr_asym = compute_sqnr_db(z_true, z_s1);
  if (st_s1.refined_up_neurons == 0 || sqnr_asym <= sqnr_bare + 2.0) {
    std::fprintf(stderr, "FAIL [AsymT2Q2 quality gain]: bare=%.2f dB asym=%.2f dB refined=%llu\n",
                 sqnr_bare, sqnr_asym, static_cast<unsigned long long>(st_s1.refined_up_neurons));
    return false;
  }
  std::printf("PASS [AsymT2Q2 quality gain]: bare_T2=%.2f dB -> AsymT2Q2(25%%)=%.2f dB (+%.2f dB, refined=%llu)\n",
              sqnr_bare, sqnr_asym, sqnr_asym - sqnr_bare,
              static_cast<unsigned long long>(st_s1.refined_up_neurons));

  double max_abs = 0.0, max_ref = 0.0, rel = 0.0;
  compute_max_diff(z_s4, z_s1, max_abs, max_ref, rel);
  if (rel > 1e-5) {
    std::fprintf(stderr, "FAIL [AsymT2Q2 / scalar-4t]: rel=%.6g\n", rel);
    return false;
  }
  if (vx::mistral5::fitq1_cpu::select_cpu_isa() == CpuIsa::Avx2) {
    const auto z_simd1 = run_cfg(descs_asym, CpuIsa::Avx2, 1, 25, 0, st_simd1);
    const auto z_simd4 = run_cfg(descs_asym, CpuIsa::Avx2, 4, 25, 0, st_simd4);
    compute_max_diff(z_simd1, z_s1, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-5 || st_simd1.refined_up_neurons != st_s1.refined_up_neurons) {
      std::fprintf(stderr, "FAIL [AsymT2Q2 / simd-1t]: rel=%.6g refined=%llu vs %llu\n",
                   rel, static_cast<unsigned long long>(st_simd1.refined_up_neurons),
                   static_cast<unsigned long long>(st_s1.refined_up_neurons));
      return false;
    }
    std::printf("PASS [AsymT2Q2 / simd-1t]: vs-scalar rel=%.3e\n", rel);
    compute_max_diff(z_simd4, z_s1, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-5) {
      std::fprintf(stderr, "FAIL [AsymT2Q2 / simd-4t]: rel=%.6g\n", rel);
      return false;
    }
    std::printf("PASS [AsymT2Q2 / simd-4t]: vs-scalar rel=%.3e\n", rel);

    // Also verify top-k% Down skip parity in AsymT2Q2
    SparsityStats st_k_s{}, st_k_v{};
    const auto zk_s = run_cfg(descs_asym, CpuIsa::Scalar, 1, 15, 25, st_k_s);
    const auto zk_v = run_cfg(descs_asym, CpuIsa::Avx2, 4, 15, 25, st_k_v);
    compute_max_diff(zk_v, zk_s, max_abs, max_ref, rel);
    if (!std::isfinite(max_abs) || rel > 1e-5) {
      std::fprintf(stderr, "FAIL [AsymT2Q2_k15_dn25 / simd-4t]: rel=%.6g\n", rel);
      return false;
    }
    std::printf("PASS [AsymT2Q2_k15_dn25 / simd-4t]: vs-scalar rel=%.3e (skip=%.1f%%)\n",
                rel, 100.0 * static_cast<double>(st_k_v.skipped_dn_neurons) /
                         std::max(1.0, static_cast<double>(st_k_v.total_neurons)));
  }
  return true;
}

// -----------------------------------------------------------------------------
// 5. Realistic Mistral 5 Flash 422B Pruned CPU Throughput Microbenchmark
//    (10 cold experts/layer, F=6144, D_lat=1536, R=1 & R=4 MTP verify!)
// -----------------------------------------------------------------------------
int run_benchmark(int n_threads, int reps) {
  constexpr int kExperts = 10;
  constexpr int kF = 6144;
  constexpr int kD = 1536;
  uint32_t rng = 0x5090BEEFu;

  const auto isa = vx::mistral5::fitq1_cpu::select_cpu_isa();
  Mxfp4CpuPool pool(n_threads, isa);
  std::printf("=== Mistral 5 Flash CPU Benchmark: threads=%d isa=%s experts=%d F=%d D=%d reps=%d ===\n",
              pool.num_threads(), pool.detail_isa_name(), kExperts, kF, kD, reps);

  // Allocate multi-set rotating banks so every rep streams cold from DDR (not L3 cache!)
  constexpr int kBanks = 3;
  std::vector<std::vector<uint8_t>> mxfp4_up(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> mxfp4_dn_row(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> mxfp4_dn_nm(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> vtq_t2_up(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> vtq_t2p5_up(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> vtq_t3_up(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> vtq_t3_dn(kBanks * kExperts);
  std::vector<std::vector<uint8_t>> q2_res_up(kBanks * kExperts);
  std::vector<std::vector<float>> dn_norms(kBanks * kExperts);

  for (int i = 0; i < kBanks * kExperts; ++i) {
    mxfp4_up[static_cast<size_t>(i)]     = make_random_mxfp4_matrix(rng, kF, kD);
    mxfp4_dn_row[static_cast<size_t>(i)] = make_random_mxfp4_matrix(rng, kD, kF);
    mxfp4_dn_nm[static_cast<size_t>(i)]  = make_random_mxfp4_matrix(rng, kF, kD);
    vtq_t2_up[static_cast<size_t>(i)]    = make_random_vtq_matrix(rng, kF, kD, CpuWeightFmt::VtqT2);
    vtq_t2p5_up[static_cast<size_t>(i)]  = make_random_vtq_matrix(rng, kF, kD, CpuWeightFmt::VtqT2P5);
    vtq_t3_up[static_cast<size_t>(i)]    = make_random_vtq_matrix(rng, kF, kD, CpuWeightFmt::VtqT3);
    vtq_t3_dn[static_cast<size_t>(i)]    = make_random_vtq_matrix(rng, kD, kF, CpuWeightFmt::VtqT3);
    q2_res_up[static_cast<size_t>(i)].resize(static_cast<size_t>(kF) * static_cast<size_t>(kD / 128) * 34);
    for (auto& b : q2_res_up[static_cast<size_t>(i)]) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
    dn_norms[static_cast<size_t>(i)].assign(kF, 1.0f);
  }

  auto bench_mode = [&](const char* label, int R, CpuWeightFmt up_fmt, CpuWeightFmt dn_fmt,
                        bool with_q2, int up_res_pct, int dn_topk_pct, double eff_bpw_est) {
    std::vector<float> z_in(static_cast<size_t>(R) * kD);
    for (float& v : z_in) v = rand_gauss(rng, 0.35f);
    std::vector<float> z_out(static_cast<size_t>(R) * kD, 0.0f);

    std::vector<int32_t> starts(kExperts + 1), cell_row;
    std::vector<float> cell_w;
    for (int e = 0; e < kExperts; ++e) {
      starts[static_cast<size_t>(e)] = static_cast<int32_t>(cell_row.size());
      for (int r = 0; r < R; ++r) {
        cell_row.push_back(r);
        cell_w.push_back(0.1f);
      }
    }
    starts[kExperts] = static_cast<int32_t>(cell_row.size());

    auto build_descs = [&](int bank) {
      std::vector<HostMxfp4ExpertDesc> d(kExperts);
      for (int e = 0; e < kExperts; ++e) {
        const size_t idx = static_cast<size_t>(bank * kExperts + e);
        d[static_cast<size_t>(e)].eff_ff = kF;
        d[static_cast<size_t>(e)].up_fmt = up_fmt;
        d[static_cast<size_t>(e)].dn_fmt = dn_fmt;
        if (up_fmt == CpuWeightFmt::Mxfp4Row) d[static_cast<size_t>(e)].up_ptr = mxfp4_up[idx].data();
        else if (up_fmt == CpuWeightFmt::VtqT2) d[static_cast<size_t>(e)].up_ptr = vtq_t2_up[idx].data();
        else if (up_fmt == CpuWeightFmt::VtqT2P5) d[static_cast<size_t>(e)].up_ptr = vtq_t2p5_up[idx].data();
        else d[static_cast<size_t>(e)].up_ptr = vtq_t3_up[idx].data();

        if (dn_fmt == CpuWeightFmt::Mxfp4Row) d[static_cast<size_t>(e)].dn_ptr = mxfp4_dn_row[idx].data();
        else if (dn_fmt == CpuWeightFmt::Mxfp4Nm) d[static_cast<size_t>(e)].dn_ptr = mxfp4_dn_nm[idx].data();
        else d[static_cast<size_t>(e)].dn_ptr = vtq_t3_dn[idx].data();

        if (with_q2) d[static_cast<size_t>(e)].up_res_q2_ptr = q2_res_up[idx].data();
        d[static_cast<size_t>(e)].dn_norm_ptr = dn_norms[idx].data();
      }
      return d;
    };

    std::vector<std::vector<HostMxfp4ExpertDesc>> bank_descs(kBanks);
    for (int b = 0; b < kBanks; ++b) bank_descs[static_cast<size_t>(b)] = build_descs(b);

    // Warmup
    for (int w = 0; w < 2; ++w) {
      BatchJob job{};
      job.experts = bank_descs[static_cast<size_t>(w % kBanks)].data();
      job.n_experts = kExperts;
      job.starts = starts.data();
      job.cell_row = cell_row.data();
      job.cell_w = cell_w.data();
      job.n_cells = static_cast<int>(cell_row.size());
      job.z_in = z_in.data();
      job.R = R;
      job.D_lat = kD;
      job.clamp_c = 7.0f;
      job.z_out = z_out.data();
      job.up_res_topk_pct = up_res_pct;
      job.dn_skip_tau = 0.0f;
      job.dn_topk_pct = dn_topk_pct;
      job.collect_sparsity = false;
      pool.submit(job);
      (void)pool.wait();
    }

    pool.reset_sparsity_stats();
    double best_ms = 1e9, sum_ms = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
      BatchJob job{};
      job.experts = bank_descs[static_cast<size_t>(rep % kBanks)].data();
      job.n_experts = kExperts;
      job.starts = starts.data();
      job.cell_row = cell_row.data();
      job.cell_w = cell_w.data();
      job.n_cells = static_cast<int>(cell_row.size());
      job.z_in = z_in.data();
      job.R = R;
      job.D_lat = kD;
      job.clamp_c = 7.0f;
      job.z_out = z_out.data();
      job.up_res_topk_pct = up_res_pct;
      job.dn_skip_tau = 0.0f;
      job.dn_topk_pct = dn_topk_pct;
      job.collect_sparsity = true;
      pool.submit(job);
      const double ms = pool.wait();
      best_ms = std::min(best_ms, ms);
      sum_ms += ms;
    }
    const double avg_ms = sum_ms / reps;
    const auto st = pool.sparsity_stats();
    const double bytes_est = static_cast<double>(kExperts) * 2.0 * kF * kD * (eff_bpw_est / 8.0);
    const double gbps = (bytes_est / 1e9) / (best_ms * 1e-3);
    const double skip_pct = 100.0 * static_cast<double>(st.skipped_dn_neurons) /
                            std::max(1.0, static_cast<double>(st.total_neurons));
    std::printf("  %-34s R=%d | best=%6.3f ms  avg=%6.3f ms | 36L=%5.1f ms | eff_BW=%6.1f GB/s | dn_skip=%4.1f%%\n",
                label, R, best_ms, avg_ms, best_ms * 36.0, gbps, skip_pct);
  };

  for (int R : {1, 4}) {
    std::printf("--- Batch R=%d ---\n", R);
    bench_mode("Baseline Mxfp4Row (Pack #5H)", R, CpuWeightFmt::Mxfp4Row, CpuWeightFmt::Mxfp4Row, false, 0, 0, 4.25);
    bench_mode("Pack #5J-A Mxfp4Nm (h>0 exact)", R, CpuWeightFmt::Mxfp4Row, CpuWeightFmt::Mxfp4Nm, false, 0, 0, 3.19);
    bench_mode("Pack #5J-A Mxfp4Nm (dn top-25%)", R, CpuWeightFmt::Mxfp4Row, CpuWeightFmt::Mxfp4Nm, false, 0, 25, 2.66);
    bench_mode("Pack #5J-B AsymT2Q2 (k15, h>0)", R, CpuWeightFmt::VtqT2, CpuWeightFmt::Mxfp4Nm, true, 15, 0, 2.28);
    bench_mode("Pack #5J-B AsymT2Q2 (k15, dn25%)", R, CpuWeightFmt::VtqT2, CpuWeightFmt::Mxfp4Nm, true, 15, 25, 1.75);
    bench_mode("Pack #5J-B AsymT2P5Q2 (k15, dn25%)", R, CpuWeightFmt::VtqT2P5, CpuWeightFmt::Mxfp4Nm, true, 15, 25, 2.00);
    bench_mode("Pure VtqT3 (Up+Dn VTQ_T3)", R, CpuWeightFmt::VtqT3, CpuWeightFmt::VtqT3, false, 0, 0, 3.125);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool do_bench = false;
  int n_threads = 32;
  int reps = 9;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      do_bench = true;
    } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      n_threads = std::max(1, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
      reps = std::max(1, std::atoi(argv[++i]));
    }
  }
  if (do_bench) return run_benchmark(n_threads, reps);

  bool ok = true;
  // 1. Original Mxfp4Row cases
  ok &= check_mxfp4_row_case("mxfp4_uniform_R1", 1, 128, {128, 128, 128}, 7.0f, 0x12345u);
  ok &= check_mxfp4_row_case("mxfp4_ragged_R1_64tail", 1, 256, {64, 192, 0, 320, 128}, 7.0f, 0x54321u);
  ok &= check_mxfp4_row_case("mxfp4_ragged_R4_mtp", 4, 256, {128, 64, 256, 192}, 7.0f, 0x99991u);
  ok &= check_mxfp4_row_case("mxfp4_ragged_R7_unclamped", 7, 192, {96, 128, 224}, 0.0f, 0xABCDEu);

  // 2. Pack #5J-A Mxfp4Nm cases (exact h>0, tau threshold, top-k% cap)
  ok &= check_mxfp4_nm_case("nm_exact_R1", 1, 256, {128, 256, 0, 192}, 7.0f, 0.0f, 0, 0x20001u);
  ok &= check_mxfp4_nm_case("nm_exact_R4_unclamped", 4, 192, {64, 224, 128}, 0.0f, 0.0f, 0, 0x20002u);
  ok &= check_mxfp4_nm_case("nm_tau_R4", 4, 256, {256, 128, 192}, 7.0f, 0.05f, 0, 0x20003u);
  ok &= check_mxfp4_nm_case("nm_topk25_R7", 7, 256, {256, 128, 384}, 7.0f, 0.0f, 25, 0x20004u);

  // 3. Pack #5J-B Canonical VTQ_T2..T5 (all 6 tiers + hybrid VTQ_Up + Mxfp4Nm_Dn!)
  ok &= check_vtq_tier("vtq_t2_up_nm_dn", CpuWeightFmt::VtqT2, CpuWeightFmt::Mxfp4Nm, 4, 256, {256, 0, 384}, 7.0f, 0x30001u);
  ok &= check_vtq_tier("vtq_t2p5_up_nm_dn", CpuWeightFmt::VtqT2P5, CpuWeightFmt::Mxfp4Nm, 4, 256, {256, 128, 384}, 7.0f, 0x30002u);
  ok &= check_vtq_tier("vtq_t3_both_R4", CpuWeightFmt::VtqT3, CpuWeightFmt::VtqT3, 4, 256, {256, 128, 384}, 7.0f, 0x30003u);
  ok &= check_vtq_tier("vtq_t3p5_both_R1", CpuWeightFmt::VtqT3P5, CpuWeightFmt::VtqT3P5, 1, 256, {256, 128}, 7.0f, 0x30004u);
  ok &= check_vtq_tier("vtq_t4_both_R4", CpuWeightFmt::VtqT4, CpuWeightFmt::VtqT4, 4, 256, {128, 256}, 0.0f, 0x30005u);
  ok &= check_vtq_tier("vtq_t5_both_R1", CpuWeightFmt::VtqT5, CpuWeightFmt::VtqT5, 1, 256, {256, 128}, 7.0f, 0x30006u);

  // 4. Pack #5J-B Q2opt_g128 + AsymT2Q2 end-to-end
  ok &= check_asym_t2q2_case(0x40001u);

  std::printf("\n=== ALL PACK #5C/#5J CPU FIXTURE TESTS %s ===\n", ok ? "PASSED" : "FAILED");
  return ok ? 0 : 1;
}
