#pragma once
// Wave 6A/6B pure C++20 host-safe helpers for Mistral 5 Flash 422B.
// Zero CUDA runtime dependencies so vxhost, vxcuda, and host unit tests (tests/plan_fixture.cpp)
// compile cleanly under both Linux GCC/Clang/NVCC (-DVX_WERROR=ON) and Windows MSVC (/W4 /WX).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vx::mistral5 {

// Internal runtime-only 32B-aligned Row-Planar Q8S layout (0 B extra VRAM, bit-exact weights):
// For any cols % 128 == 0:
//   [0 .. cols)              : contiguous int8_t qs[cols]
//   [cols .. cols + cols/16) : contiguous uint16_t d[cols / 32] (IEEE FP16 scales)
// Total bytes/row = cols + cols/16 == (cols / 32) * 34 (identical to GGUF Q8_0!).
// For cols % 512 == 0 (all Flash-422B & Nano-95B projections: 1536, 3072, 5632, 11264),
// BOTH `qs` and `d` start on exact 32-byte L2 cache sector boundaries!
inline constexpr uint32_t kM5TypeQ8SId = 1008u;

// Internal runtime-only Row-Planar Q4S layout for private drafter lm_head (cols % 256 == 0):
//   [0 .. cols/2)                 : contiguous packed uint8_t nibbles (lo = e0 + 8, hi = e1 + 8)
//   [cols/2 .. cols/2 + cols/16)  : contiguous uint16_t d[cols / 32] (IEEE FP16 scales)
// Total bytes/row = cols * 9 / 16 (3168 B for D=5632, 207.6 MB/GPU for V_local=65536).
inline constexpr uint32_t kM5TypeQ4SId = 1004u;

inline constexpr size_t m5_q8s_row_bytes(int cols) noexcept {
  return (cols > 0) ? (static_cast<size_t>(cols) + static_cast<size_t>(cols >> 4)) : 0ULL;
}

inline constexpr size_t m5_q8s_scales_offset(int cols) noexcept {
  return (cols > 0) ? static_cast<size_t>(cols) : 0ULL;
}

inline constexpr bool m5_q8s_is_32b_aligned(int cols) noexcept {
  return (cols > 0) && ((cols % 512) == 0) && ((m5_q8s_row_bytes(cols) % 32ULL) == 0ULL);
}

inline constexpr size_t m5_q4s_row_bytes(int cols) noexcept {
  return (cols > 0) ? (static_cast<size_t>(cols >> 1) + static_cast<size_t>(cols >> 4)) : 0ULL;
}

inline constexpr size_t m5_q4s_scales_offset(int cols) noexcept {
  return (cols > 0) ? static_cast<size_t>(cols >> 1) : 0ULL;
}

inline constexpr bool m5_q4s_is_32b_aligned(int cols) noexcept {
  return (cols > 0) && ((cols % 512) == 0) && ((m5_q4s_row_bytes(cols) % 32ULL) == 0ULL);
}

// Lossless GGUF Q8_0 row -> Row-Planar Q8S row repack (0 B extra memory, bit-exact qs & d).
inline void m5_pack_q8_0_to_q8s_planar_row(const uint8_t* src_row, uint8_t* dst_row, int cols) noexcept {
  const int nblk = cols >> 5;
  uint8_t* dst_q = dst_row;
  uint8_t* dst_d = dst_row + static_cast<size_t>(cols);
  for (int b = 0; b < nblk; ++b) {
    const uint8_t* sb = src_row + static_cast<size_t>(b) * 34ULL;
    std::memcpy(dst_d + static_cast<size_t>(b) * 2ULL, sb, 2ULL);
    std::memcpy(dst_q + static_cast<size_t>(b) * 32ULL, sb + 2ULL, 32ULL);
  }
}

// IEEE-754 half-to-float conversion (host-safe, zero CUDA runtime dependency).
inline float m5_f16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Exact host reference for Wave 6A Rank #1 lossless 15-bit Hi+Lo activation quantizer (32-elem block).
// Matches GPU `m5_quant_x_hilo_kernel`:
//   d_hi = max(|x|) / 127.0f
//   q_hi = clamp(rintf(x * (127.0f / max(|x|))), -127, 127)
//   q_lo = clamp(rintf((x - q_hi * d_hi) * (254.0f / d_hi)), -127, 127)
// Constant ratio d_lo = d_hi / 254.0f => 15 signed bits of precision (rel_err < 2e-5).
inline void m5_hilo_q8_quant_block32(const float* x, int8_t* q_hi, int8_t* q_lo, float* d_hi_out) noexcept {
  float amx = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(x[i]);
    if (a > amx) amx = a;
  }
  if (!(amx > 1e-30f) || !std::isfinite(amx)) {
    std::memset(q_hi, 0, 32);
    std::memset(q_lo, 0, 32);
    *d_hi_out = 0.0f;
    return;
  }
  const float d_hi = amx * (1.0f / 127.0f);
  const float inv_hi = 127.0f / amx;
  const float inv_lo = 254.0f / d_hi;
  *d_hi_out = d_hi;
  for (int i = 0; i < 32; ++i) {
    const int hi = std::clamp(static_cast<int>(std::lrintf(x[i] * inv_hi)), -127, 127);
    const float rem = x[i] - static_cast<float>(hi) * d_hi;
    const int lo = std::clamp(static_cast<int>(std::lrintf(rem * inv_lo)), -127, 127);
    q_hi[i] = static_cast<int8_t>(hi);
    q_lo[i] = static_cast<int8_t>(lo);
  }
}

// Host reference 15-bit Hi+Lo dp4a dot product against a Row-Planar Q8S weight row.
inline float m5_hilo_q8s_dot_host(const uint8_t* w_q8s_row, const float* x, int cols) noexcept {
  const int nblk = cols >> 5;
  const int8_t* wq = reinterpret_cast<const int8_t*>(w_q8s_row);
  const uint16_t* wd = reinterpret_cast<const uint16_t*>(w_q8s_row + static_cast<size_t>(cols));
  float acc = 0.0f;
  int8_t qh[32];
  int8_t ql[32];
  constexpr float kInv254 = 1.0f / 254.0f;
  for (int b = 0; b < nblk; ++b) {
    float d_hi = 0.0f;
    m5_hilo_q8_quant_block32(x + static_cast<size_t>(b) * 32ULL, qh, ql, &d_hi);
    if (d_hi == 0.0f) continue;
    const float dw = m5_f16_to_f32_host(wd[b]);
    int32_t dot_hi = 0;
    int32_t dot_lo = 0;
    const int8_t* wb = wq + static_cast<size_t>(b) * 32ULL;
    for (int i = 0; i < 32; ++i) {
      dot_hi += static_cast<int32_t>(wb[i]) * static_cast<int32_t>(qh[i]);
      dot_lo += static_cast<int32_t>(wb[i]) * static_cast<int32_t>(ql[i]);
    }
    acc = std::fmaf(dw * d_hi, std::fmaf(kInv254, static_cast<float>(dot_lo), static_cast<float>(dot_hi)), acc);
  }
  return acc;
}

// Exact FP32 dot product against a Row-Planar Q8S weight row (for numerical verification).
inline float m5_fp32_q8s_dot_host(const uint8_t* w_q8s_row, const float* x, int cols) noexcept {
  const int nblk = cols >> 5;
  const int8_t* wq = reinterpret_cast<const int8_t*>(w_q8s_row);
  const uint16_t* wd = reinterpret_cast<const uint16_t*>(w_q8s_row + static_cast<size_t>(cols));
  double acc = 0.0;
  for (int b = 0; b < nblk; ++b) {
    const double dw = static_cast<double>(m5_f16_to_f32_host(wd[b]));
    const int8_t* wb = wq + static_cast<size_t>(b) * 32ULL;
    const float* xb = x + static_cast<size_t>(b) * 32ULL;
    double sub = 0.0;
    for (int i = 0; i < 32; ++i) {
      sub += static_cast<double>(wb[i]) * static_cast<double>(xb[i]);
    }
    acc += dw * sub;
  }
  return static_cast<float>(acc);
}

// Planar Hi+Lo Q8 activation scratch bytes for R rows x K cols (2.125 B/elem, 32B-aligned planes).
inline constexpr size_t m5_hilo_x_scratch_bytes(int R, int K) noexcept {
  const size_t n = static_cast<size_t>(R > 0 ? R : 0) * static_cast<size_t>(K > 0 ? K : 0);
  const size_t q_bytes = (n + 31ULL) & ~31ULL;
  const size_t d_bytes = (static_cast<size_t>(R > 0 ? R : 0) * static_cast<size_t>(K > 0 ? (K >> 5) : 0)) * sizeof(float);
  return 2ULL * q_bytes + d_bytes;
}

// ---- Wave 6A Rank #5: Tail-Guarded LL16-BF16 Packet Math ----

// Number of 16B uint4 packets (6 BF16s + 2B seq16 + 2B pad) required for `elems` elements.
inline constexpr int m5_ll16_pkts_for_elems(int elems) noexcept {
  return (elems > 0) ? ((elems + 5) / 6) : 0;
}

// Valid BF16 elements in the final uint4 packet (1..6; remaining 6 - valid are zero-padded).
inline constexpr int m5_ll16_tail_valid_elems(int elems) noexcept {
  if (elems <= 0) return 0;
  const int r = elems % 6;
  return (r == 0) ? 6 : r;
}

// Number of uint4 packets per row across `ctas_per_row` CTAs each owning `elems_cta` elements.
// Note: each CTA gets a disjoint `m5_ll16_pkts_for_elems(elems_cta)` packet slice so adjacent CTAs
// never overlap on tail packets when `elems_cta % 6 != 0` (e.g. D=5632, C=11, elems_cta=512 -> 11*86 = 946).
inline constexpr int m5_ll16_row_pkts(int ctas_per_row, int elems_cta) noexcept {
  return (ctas_per_row > 0 && elems_cta > 0) ? (ctas_per_row * m5_ll16_pkts_for_elems(elems_cta)) : 0;
}

// Checks whether R rows of `pkts_per_row` uint4 packets fit inside one half-ring (`ll8_stride_u2 / 4` uint4 slots).
inline constexpr bool m5_ll16_fits_ring(int R, int pkts_per_row, size_t ll8_stride_u2) noexcept {
  return (R > 0 && pkts_per_row > 0) &&
         (static_cast<size_t>(R) * static_cast<size_t>(pkts_per_row) <= (ll8_stride_u2 >> 2));
}

// ---- Wave 6A Rank #2 & Rank #3: TP-4 SegRoute & TP-4 mtp.proj Sharding Helpers ----

inline constexpr bool m5_can_tp_shard_seg_route(int s_world, bool is_ep_aux, bool det_mode,
                                                bool p2p_all, int E, int D_lat) noexcept {
  return (s_world > 1) && !is_ep_aux && !det_mode && p2p_all &&
         (E > 0) && (D_lat > 0) &&
         ((E % s_world) == 0) && ((D_lat % s_world) == 0) &&
         (((E / s_world) % 4) == 0) && (((D_lat / s_world) % 4) == 0);
}

inline constexpr uint64_t m5_seg_route_vram_savings_per_rank(int s_world, int n_moe_trunk,
                                                             int E, int D_lat,
                                                             size_t gate_row_bytes,
                                                             size_t rdown_row_bytes) noexcept {
  if (s_world <= 1 || n_moe_trunk <= 0 || E <= 0 || D_lat <= 0) return 0ULL;
  const uint64_t saved_gate_rows = static_cast<uint64_t>(E - E / s_world);
  const uint64_t saved_rdown_rows = static_cast<uint64_t>(D_lat - D_lat / s_world);
  return static_cast<uint64_t>(n_moe_trunk) *
         (saved_gate_rows * static_cast<uint64_t>(gate_row_bytes) +
          saved_rdown_rows * static_cast<uint64_t>(rdown_row_bytes));
}

inline constexpr bool m5_can_tp_shard_mtp_proj(int s_world, bool det_mode, bool p2p_all, int D) noexcept {
  return (s_world > 1) && !det_mode && p2p_all && (D > 0) && (((2 * D) % (s_world * 128)) == 0);
}

inline constexpr uint64_t m5_mtp_proj_vram_savings_per_rank(int s_world, int D, size_t full_row_bytes) noexcept {
  if (s_world <= 1 || D <= 0) return 0ULL;
  const size_t shard_row_bytes = full_row_bytes / static_cast<size_t>(s_world);
  return static_cast<uint64_t>(D) * static_cast<uint64_t>(full_row_bytes - shard_row_bytes);
}

// ---- Wave 6B Rank #7: VRAM-Slack-Gated prefill_chunk (512 -> 1024, safe fallback to 512) ----

struct M5PrefillChunkDecision {
  int chunk = 512;
  bool upgraded = false;
  const char* reason = "default";
};

// Pure host decision helper for upgrading default prefill_chunk 512 -> 1024 without risking OOM on
// tight 4x/6x 16 GB offload or PCIeAux GPUs.
// - `env_override_chunk > 0`: honors VX_M5_PREFILL_CHUNK clamped to [64, 4096].
// - `requested_chunk != 512`: respects explicit caller choice.
// - `exact_mode || pp_hybrid`: stays at 512.
// - With `has_remote_aux`: upgrades to 1024 when >= 2 NVLink ranks each have >= 14 GiB free VRAM
//   (or >= 2 GiB post-weight slack) AND any PCIeAux rank has >= 14 GiB free VRAM (d_exp_h stays 128 MiB-capped!).
// - Without `has_remote_aux`: upgrades to 1024 ONLY when estimated post-model per-GPU VRAM slack >= 2 GiB
//   (so tight 4x/6x 16 GB offload stays safely at 512!).
inline constexpr M5PrefillChunkDecision choose_m5_prefill_chunk(
    int requested_chunk,
    int env_override_chunk,
    bool exact_mode,
    bool pp_hybrid,
    bool has_remote_aux,
    int n_nv_ranks,
    int n_aux_ranks,
    uint64_t min_nv_free_bytes,
    uint64_t min_aux_free_bytes,
    uint64_t est_nv_slack_bytes) noexcept {
  if (env_override_chunk > 0) {
    const int c = (env_override_chunk < 64) ? 64 : ((env_override_chunk > 4096) ? 4096 : env_override_chunk);
    return {c, c != requested_chunk, "env"};
  }
  if (requested_chunk != 512) {
    return {requested_chunk, false, "explicit"};
  }
  if (exact_mode || pp_hybrid) {
    return {512, false, "mode_guard"};
  }
  constexpr uint64_t kMinFree14G = 14ULL << 30;
  constexpr uint64_t kMinSlack2G = 2ULL << 30;
  if (has_remote_aux) {
    const bool nv_ok = (n_nv_ranks >= 2) && (min_nv_free_bytes >= kMinFree14G || est_nv_slack_bytes >= kMinSlack2G);
    const bool aux_ok = (n_aux_ranks == 0) || (min_aux_free_bytes >= kMinFree14G);
    if (nv_ok && aux_ok) {
      return {1024, true, "remote_aux_slack"};
    }
    return {512, false, "remote_aux_tight"};
  }
  constexpr uint64_t kMinSlack10G = 10ULL << 30;
  constexpr uint64_t kMinSlack5G = 5ULL << 30;
  if (n_nv_ranks >= 1 && est_nv_slack_bytes >= kMinSlack10G) {
    return {4096, true, "vram_slack_4096"};
  }
  if (n_nv_ranks >= 1 && est_nv_slack_bytes >= kMinSlack5G) {
    return {2048, true, "vram_slack_2048"};
  }
  if (n_nv_ranks >= 1 && est_nv_slack_bytes >= kMinSlack2G) {
    return {1024, true, "vram_slack"};
  }
  return {512, false, "tight_vram_fallback"};
}

// ---- Wave 6B Rank #8: Strict-IOMMU-Safe RemoteAux Worker P2P & Zero-P2P GPU-FP16 Policy ----

// Pure host-safe P2P enablement guard for multi-GPU RemoteAux workers (`m5-aux-worker`).
// Prevents AMD-Vi / Intel VT-d strict-IOMMU IO_PAGE_FAULT / Xid 154 on non-NVLink PCIe worker rigs (e.g. epyc2).
// `p2p_env_mode`: -1 = Off (`VX_M5_P2P=0`), 0 = Auto (unset), +1 = Force On (`VX_M5_P2P=1`).
inline constexpr bool m5_worker_allow_p2p(int n_gpus,
                                          bool can_access_all_pairs,
                                          bool all_nvlink,
                                          bool strict_iommu,
                                          int p2p_env_mode) noexcept {
  if (n_gpus <= 1 || !can_access_all_pairs || p2p_env_mode < 0) return false;
  if (all_nvlink) return true;
  if (strict_iommu && p2p_env_mode <= 0) return false;
  return true;
}

// Decouples zero-P2P per-GPU GPU-side FP16 cast from verified-P2P GPU-to-GPU reduction.
enum class M5WorkerOutMode : uint8_t {
  CpuFp32 = 0,           // FP32 D2H -> CPU FP32 sum -> optional CPU FP16 pack
  GpuFp16Single = 1,     // n_active == 1: GPU checked FP16 cast -> 2x smaller FP16 D2H -> direct send (0 P2P)
  GpuFp16P2pReduce = 2,  // n_active > 1 && p2p_all && R >= 64: verified NVLink/safe P2P GPU reduce -> GPU FP16 D2H
  GpuFp16HostReduce = 3  // n_active > 1 && !p2p_all && R >= 64: ZERO-P2P per-GPU checked FP16 D2H -> CPU sum -> FP16
};

inline constexpr M5WorkerOutMode m5_worker_select_out_mode(
    int n_active,
    int R,
    bool worker_gpu_f16_on,
    bool req_f16,
    bool worker_force_fp32,
    bool p2p_all,
    bool gpu_f16_bufs_ready) noexcept {
  if (n_active <= 0 || !worker_gpu_f16_on || !req_f16 || worker_force_fp32 || !gpu_f16_bufs_ready) {
    return M5WorkerOutMode::CpuFp32;
  }
  if (n_active == 1) {
    return M5WorkerOutMode::GpuFp16Single;
  }
  if (p2p_all && R >= 64) {
    return M5WorkerOutMode::GpuFp16P2pReduce;
  }
  if (R >= 64) {
    return M5WorkerOutMode::GpuFp16HostReduce;
  }
  return M5WorkerOutMode::CpuFp32;
}

// ---- Wave 6C-1 Pillar 1 + Wave 2 Pillar D2: Volta sm_70 HMMA.884 Tensor Core Q8S GEMM Eligibility & Split-K Policy ----

inline constexpr int m5_q8s_hmma_ntiles(int R) noexcept {
  return (R > 16) ? 4 : ((R > 8) ? 2 : 1);
}

inline constexpr bool m5_q8s_hmma_eligible(int R, int M, int K, bool det_mode) noexcept {
  return !det_mode && (R >= 3) && (R <= 32) && (M >= 64) && (K >= 128) && ((K & 127) == 0);
}

// Chooses intra-CTA Split-K KS in {1, 2, 4, 8} (RG = 8/KS groups of 8 output rows/CTA) to saturate
// Volta's 80 SMs across all Mistral 5 projections at R in [3..32] with single-pass weight reads (gy == 1):
//   - R in [3..8]  (N_TILES=1): KS <= 8 (SMEM <= 22.5 KB)
//   - R in [9..16] (N_TILES=2): KS <= 4 (SMEM <= 22.5 KB, 2x less HBM2 weight traffic vs N_TILES=1!)
//   - R in [17..32](N_TILES=4): KS <= 2 (SMEM <= 25.5 KB, 4x less HBM2 weight traffic vs N_TILES=1!)
inline constexpr int m5_q8s_hmma_choose_ks(int R, int M, int K) noexcept {
  const int nt = m5_q8s_hmma_ntiles(R);
  const int max_ks = (nt == 4) ? 2 : ((nt == 2) ? 4 : 8);
  const int n_tiles = K >> 7;        // K / 128
  const int blk_k1 = (M + 63) >> 6;  // KS=1 -> 64 rows/CTA
  int ks = 1;
  if (blk_k1 < 40 && n_tiles >= 16) ks = 8;        // M <= 2560 -> 48..320 CTAs, 0 K-loop syncs!
  else if (blk_k1 < 120 && n_tiles >= 4) ks = 4;   // M <= 7680 -> 288..352 CTAs (GDP qkv_gate, o_proj, Dense)
  else if (blk_k1 < 240 && n_tiles >= 2) ks = 2;   // e.g. GDP o_proj K=384 (n_tiles=3) -> 176 CTAs!
  return (ks > max_ks) ? max_ks : ks;
}

// IEEE-754 float32 -> float16 round-to-nearest-even (host-safe, zero CUDA runtime dependency).
inline uint16_t m5_f32_to_f16_host(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) {
    return static_cast<uint16_t>(sign | 0x7C00u | ((abs_x > 0x7F800000u) ? 0x0200u : 0u));
  }
  if (abs_x >= 0x477FE000u) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // saturate to finite max FP16 (65504)
  }
  const int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127;
  const uint32_t mant = abs_x & 0x007FFFFFu;
  if (exp < -24) return static_cast<uint16_t>(sign);
  if (exp < -14) {
    const uint32_t sig = 0x00800000u | mant;
    const int shift = -14 - exp + 13;
    const uint32_t half_ulp = 1u << (shift - 1);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t q = sig >> shift;
    if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
    return static_cast<uint16_t>(sign | q);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant >= 0x0400u) {
      h_mant = 0u;
      ++h_exp;
      if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

// Host reference model of Volta HMMA.884 Q8S per-128-tile scaled dot product (kWScale=8, X scaled to [-256, 256]).
inline float m5_q8s_hmma_tile_dot_host(const uint8_t* w_q8s_row, const float* x, int cols) noexcept {
  const int n_tiles = cols >> 7;
  const int8_t* wq = reinterpret_cast<const int8_t*>(w_q8s_row);
  const uint16_t* wd = reinterpret_cast<const uint16_t*>(w_q8s_row + static_cast<size_t>(cols));
  float acc = 0.0f;
  for (int st = 0; st < n_tiles; ++st) {
    const float* xt = x + static_cast<size_t>(st) * 128ULL;
    float amx = 0.0f;
    for (int i = 0; i < 128; ++i) {
      const float a = std::fabs(xt[i]);
      if (a > amx) amx = a;
    }
    if (!(amx > 1e-30f) || !std::isfinite(amx)) continue;
    const float inv_dx = 256.0f / amx;
    const float dx_folded = amx * (1.0f / 2048.0f);
    float sub = 0.0f;
    for (int b_loc = 0; b_loc < 4; ++b_loc) {
      const int b = st * 4 + b_loc;
      const float d_h = m5_f16_to_f32_host(m5_f32_to_f16_host(m5_f16_to_f32_host(wd[b]) * 8.0f));
      const int8_t* wb = wq + static_cast<size_t>(b) * 32ULL;
      for (int i = 0; i < 32; ++i) {
        const float w_h = m5_f16_to_f32_host(m5_f32_to_f16_host(static_cast<float>(wb[i]) * d_h));
        const float x_h = m5_f16_to_f32_host(m5_f32_to_f16_host(xt[b_loc * 32 + i] * inv_dx));
        sub = std::fmaf(w_h, x_h, sub);
      }
    }
    acc = std::fmaf(sub, dx_folded, acc);
  }
  return acc;
}

// ---- Wave 6C-1 Pillar 2: Adaptive Recursive MTP Depth State Machine (3 -> 5 -> 6 -> 3) ----

inline constexpr int kM5AdaptiveMtpBaseDepth = 3;
inline constexpr int kM5AdaptiveMtpMidDepth = 5;
inline constexpr int kM5AdaptiveMtpMaxDepth = 6;
inline constexpr int kM5AdaptiveMtpMaxVerifyChain = 7;  // 1 root + up to 6 drafts

inline bool m5_adaptive_mtp_enabled_from_env(const char* env_val) noexcept {
  return !env_val || !*env_val || (env_val[0] != '0' || env_val[1] != '\0');
}

struct M5AdaptiveMtpState {
  int cur_depth = kM5AdaptiveMtpBaseDepth;
  int full_streak = 0;
  int suffix_cooldown = 0;
  float ema_acc_ratio = 0.75f;
};

// Selects active round depth:
// - Multi-slot concurrent waves (cur_wb > 1) clamp to base_d (3) so 4 x 4 = 16 fits 1 fused wave.
// - Explicit --draft or disabled adaptive mode returns clamped policy_cap <= engine_max_d.
// - Single-slot adaptive mode starts at base_d (3), climbs 3 -> 5 -> 6 on sustained full accepts,
//   and respects policy_cap / rem_ctx / engine_max_d / kLl8MaxRows-1.
inline constexpr int m5_adaptive_mtp_choose_depth(
    const M5AdaptiveMtpState& st,
    int policy_cap,
    int engine_max_d,
    bool adaptive_on,
    int cur_wb,
    int base_d = kM5AdaptiveMtpBaseDepth,
    bool offload_heavy = false) noexcept {
  if (policy_cap <= 0 || engine_max_d <= 0) return 0;
  const int eff_base = (base_d > 0) ? ((base_d < engine_max_d) ? base_d : engine_max_d) : 1;
  if (cur_wb > 1) {
    const int cap = (eff_base < 3) ? eff_base : 3;
    return (policy_cap < cap) ? policy_cap : cap;
  }
  if (!adaptive_on || engine_max_d <= eff_base) {
    return (policy_cap < engine_max_d) ? policy_cap : engine_max_d;
  }
  const int eff_min = offload_heavy ? ((eff_base < 2) ? eff_base : 2) : eff_base;
  int d = st.cur_depth;
  if (d < eff_min) d = eff_min;
  if (d > engine_max_d) d = engine_max_d;
  return (policy_cap < d) ? policy_cap : d;
}

// Updates adaptive depth after verifying a chain with `d_used` drafts and `n_acc_total` accepted tokens (1..d_used+1).
// Responsive on structured/code/JSON (climbs 3 -> 5 after 2 consecutive full accepts, 5 -> 6 after full accept at 5),
// zero wasted extra draft heads on prose (immediate backoff whenever extra drafts beyond base_d do not pay off!).
// When `offload_heavy` is true (expert_residency < 50%, DDR4-BW-bound cold MoE), allows backing off to d=2 on hard
// prose (ema < 0.65) and requires sustained streaks before stepping 3 -> 4 -> 5 (100% lossless, cuts wasted cold reads).
inline void m5_adaptive_mtp_update(M5AdaptiveMtpState& st,
                                   int d_used,
                                   int n_acc_total,
                                   int base_d = kM5AdaptiveMtpBaseDepth,
                                   int max_d = kM5AdaptiveMtpMaxDepth,
                                   bool offload_heavy = false) noexcept {
  const int eff_base = (base_d > 0) ? base_d : 1;
  const int eff_max = (max_d >= eff_base) ? max_d : eff_base;
  if (offload_heavy) {
    const int eff_min = std::min(eff_base, 2);
    const int mid_d = std::clamp(kM5AdaptiveMtpMidDepth, eff_base, eff_max);
    if (d_used <= 0) {
      st.cur_depth = std::clamp(st.cur_depth, eff_min, eff_max);
      return;
    }
    const int acc_drafts = std::clamp(n_acc_total - 1, 0, d_used);
    const float ratio = static_cast<float>(acc_drafts) / static_cast<float>(d_used);
    st.ema_acc_ratio = st.ema_acc_ratio * 0.65f + ratio * 0.35f;
    if (n_acc_total >= d_used + 1) {
      ++st.full_streak;
      if (st.cur_depth < eff_base) {
        st.cur_depth = eff_base;
      } else if (st.cur_depth <= eff_base) {
        if (st.full_streak >= 2 && mid_d > eff_base) {
          st.cur_depth = mid_d;
        }
      } else if (st.cur_depth < eff_max) {
        if (d_used >= mid_d) {
          st.cur_depth = eff_max;
        }
      }
    } else {
      st.full_streak = 0;
      if (n_acc_total <= 2 && st.ema_acc_ratio < 0.55f) {
        st.cur_depth = eff_min;
      } else if (n_acc_total <= 2) {
        st.cur_depth = eff_base;
      } else if (st.cur_depth > eff_base) {
        if (st.cur_depth > mid_d) {
          if (n_acc_total >= st.cur_depth) {
            // keep
          } else if (n_acc_total == mid_d) {
            st.cur_depth = mid_d;
          } else {
            st.cur_depth = eff_base;
          }
        } else if (n_acc_total < mid_d) {
          st.cur_depth = eff_base;
        }
      }
    }
    st.cur_depth = std::clamp(st.cur_depth, eff_min, eff_max);
    return;
  }
  if (d_used <= 0) {
    st.cur_depth = std::clamp(st.cur_depth, eff_base, eff_max);
    return;
  }
  const int acc_drafts = std::clamp(n_acc_total - 1, 0, d_used);
  const float ratio = static_cast<float>(acc_drafts) / static_cast<float>(d_used);
  st.ema_acc_ratio = st.ema_acc_ratio * 0.65f + ratio * 0.35f;
  const int mid_d = std::clamp(kM5AdaptiveMtpMidDepth, eff_base, eff_max);

  if (n_acc_total >= d_used + 1) {
    // Full-chain acceptance!
    ++st.full_streak;
    if (st.cur_depth <= eff_base) {
      if (st.full_streak >= 2 && mid_d > eff_base) {
        st.cur_depth = mid_d;
      }
    } else if (st.cur_depth < eff_max) {
      if (d_used >= mid_d) {
        st.cur_depth = eff_max;
      }
    }
  } else {
    st.full_streak = 0;
    if (n_acc_total <= 2) {
      st.cur_depth = eff_base;
    } else if (st.cur_depth > eff_base) {
      if (st.cur_depth > mid_d) {
        // Currently at max_d (6): stay at 6 if >=5 drafts accepted (n_acc>=6), step to 5 on n_acc==5, else drop to 3.
        if (n_acc_total >= st.cur_depth) {
          // keep st.cur_depth
        } else if (n_acc_total == mid_d) {
          st.cur_depth = mid_d;
        } else {
          st.cur_depth = eff_base;
        }
      } else {
        // Currently at mid_d (5): stay at 5 only if >=4 drafts accepted (n_acc>=5), else drop to base_d (3).
        if (n_acc_total < mid_d) {
          st.cur_depth = eff_base;
        }
      }
    }
  }
  st.cur_depth = std::clamp(st.cur_depth, eff_base, eff_max);
}

// ---- Wave 6C-2: Neuron-Major VTQ_NM W_dn (ReLU^2 50% Zero-Skip, 0 B Extra VRAM!) ----

// GGUF KV key & value identifying Neuron-Major canonical VTQ W_dn layout (`[F_exp, D_lat/128]` blocks
// rotated along D_lat instead of output-major `[D_lat, F_exp/128]` rotated along F_exp).
// Absent or any other value selects legacy output-major Quadpair W_dn (100% backward compatible).
inline constexpr const char* kM5VtqWDnLayoutKey = "mistral5.vtq_w_dn_layout";
inline constexpr const char* kM5VtqWDnLayoutNeuronMajor = "neuron_major";

inline bool m5_is_vtq_w_dn_neuron_major(const char* layout_val) noexcept {
  return (layout_val != nullptr) && (std::strcmp(layout_val, kM5VtqWDnLayoutNeuronMajor) == 0);
}

// Exact byte size of a single expert's W_dn matrix in Neuron-Major VTQ_NM layout (`ff_e * (d_lat / 128) * block_bytes`).
// Mathematically identical to standard output-major `(ff_e / 128) * d_lat * block_bytes` whenever ff_e % 128 == 0
// and d_lat % 128 == 0 -> ZERO VRAM inflation and 100% identical sharding/offset arithmetic!
inline constexpr size_t m5_vtq_nm_down_exp_bytes(int block_bytes, int ff_e, int d_lat) noexcept {
  if (block_bytes <= 0 || ff_e <= 0 || d_lat <= 0 || (ff_e & 127) != 0 || (d_lat & 127) != 0) return 0ULL;
  return static_cast<size_t>(ff_e) * static_cast<size_t>(d_lat >> 7) * static_cast<size_t>(block_bytes);
}

// Clamped ReLU^2 activation matching GPU `clamped_relu2` (host-safe, zero CUDA dependency).
inline float m5_clamped_relu2_host(float x, float clamp_c) noexcept {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * std::tanh(x / clamp_c);
    return y * y;
  }
  return x * x;
}

// ---- Wave 6C-2.1: Load-Time NM_QP Neuron-Row SoA Layout (0 B Extra VRAM, Zero Disk Reconversion!) ----
//
// For a Neuron-Major W_dn row of `nb_out = D_lat / 128` blocks (`S = 4 * nb_out` slices, `s = bo * 4 + q`):
//   T2   (64, BB=34): lo[S] (u64) | d[B] (u16)                                    = 8S + 2B = 34B
//   T2P5 (65, BB=42): lo[S] (u64) | hp[S] (u16) | d[B] (u16)                      = 10S + 2B = 42B
//   T3   (66, BB=50): lo[S] (u64) | hi[S] (u32) | d[B] (u16)                      = 12S + 2B = 50B
//   T3P5 (67, BB=58): lo[S] (u64) | mid[S] (u32) | hp[S] (u16) | d[B] (u16)       = 14S + 2B = 58B
//   T4   (68, BB=66): w01[S] (u64) | w23[S] (u64) | d[B] (u16)                    = 16S + 2B = 66B
//   T5   (69, BB=82): w01[S] (u64) | w23[S] (u64) | hp[S] (u32) | d[B] (u16)      = 20S + 2B = 82B
// For D_lat=1536 (B=12, S=48): row_bytes in {408,504,600,696,792,984} (ALL 8B-aligned!),
// and 16 contiguous slices (4 blocks) of lo/w01/w23 = EXACTLY 128 B (1 full Volta HBM2 cache line)!
struct M5VtqNmQpRowLayout {
  size_t p0_off = 0;     // lo[S] (T2..T3P5) or w01[S] (T4..T5), 8 bytes/slice
  size_t p1_off = 0;     // hp[S] (T2P5), hi/mid[S] (T3/T3P5), w23[S] (T4/T5); 0 if unused (T2)
  size_t p2_off = 0;     // hp[S] (T3P5 u16, T5 u32); 0 if unused
  size_t d_off = 0;      // d[nb_out] (u16 FP16 scales)
  size_t row_bytes = 0;  // == nb_out * block_bytes(vtype) (exact 0 B overhead!)
};

inline constexpr M5VtqNmQpRowLayout m5_vtq_nm_qp_row_layout(int vtype, int nb_out) noexcept {
  if (nb_out <= 0) return {};
  const size_t B = static_cast<size_t>(nb_out);
  const size_t S = B * 4ULL;
  switch (vtype) {
    case 64:  // kVTQ_T2 (34 B/blk)
      return {0ULL, 0ULL, 0ULL, 8ULL * S, 8ULL * S + 2ULL * B};
    case 65:  // kVTQ_T2P5 (42 B/blk)
      return {0ULL, 8ULL * S, 0ULL, 10ULL * S, 10ULL * S + 2ULL * B};
    case 66:  // kVTQ_T3 (50 B/blk)
      return {0ULL, 8ULL * S, 0ULL, 12ULL * S, 12ULL * S + 2ULL * B};
    case 67:  // kVTQ_T3P5 (58 B/blk)
      return {0ULL, 8ULL * S, 12ULL * S, 14ULL * S, 14ULL * S + 2ULL * B};
    case 68:  // kVTQ_T4 (66 B/blk)
      return {0ULL, 8ULL * S, 0ULL, 16ULL * S, 16ULL * S + 2ULL * B};
    case 69:  // kVTQ_T5 (82 B/blk)
      return {0ULL, 8ULL * S, 16ULL * S, 20ULL * S, 20ULL * S + 2ULL * B};
    default:
      return {};
  }
}

// Host-side canonical VTQ_NM [n_rows, nb_out] -> NM_QP SoA-per-row packer (0 B extra memory, bit-exact).
inline void m5_pack_vtq_nm_to_qp_host(int vtype, const uint8_t* src, uint8_t* dst,
                                      int n_rows, int nb_out) noexcept {
  if (n_rows <= 0 || nb_out <= 0) return;
  const M5VtqNmQpRowLayout lay = m5_vtq_nm_qp_row_layout(vtype, nb_out);
  if (lay.row_bytes == 0ULL) return;
  const size_t bb = lay.row_bytes / static_cast<size_t>(nb_out);
  for (int r = 0; r < n_rows; ++r) {
    const uint8_t* srow = src + static_cast<size_t>(r) * lay.row_bytes;
    uint8_t* drow = dst + static_cast<size_t>(r) * lay.row_bytes;
    uint8_t* dp0 = drow + lay.p0_off;
    uint8_t* dp1 = drow + lay.p1_off;
    uint8_t* dp2 = drow + lay.p2_off;
    uint8_t* dd  = drow + lay.d_off;
    for (int bo = 0; bo < nb_out; ++bo) {
      const uint8_t* blk = srow + static_cast<size_t>(bo) * bb;
      std::memcpy(dd + static_cast<size_t>(bo) * 2ULL, blk, 2ULL);
      const uint8_t* pay = blk + 2ULL;
      for (int q = 0; q < 4; ++q) {
        const size_t s = static_cast<size_t>(bo) * 4ULL + static_cast<size_t>(q);
        if (vtype == 64) {  // T2
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 8ULL, 8ULL);
        } else if (vtype == 65) {  // T2P5
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 8ULL, 8ULL);
          std::memcpy(dp1 + s * 2ULL, pay + 32ULL + static_cast<size_t>(q) * 2ULL, 2ULL);
        } else if (vtype == 66) {  // T3
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 8ULL, 8ULL);
          std::memcpy(dp1 + s * 4ULL, pay + 32ULL + static_cast<size_t>(q) * 4ULL, 4ULL);
        } else if (vtype == 67) {  // T3P5
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 8ULL, 8ULL);
          std::memcpy(dp1 + s * 4ULL, pay + 32ULL + static_cast<size_t>(q) * 4ULL, 4ULL);
          std::memcpy(dp2 + s * 2ULL, pay + 48ULL + static_cast<size_t>(q) * 2ULL, 2ULL);
        } else if (vtype == 68) {  // T4
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 16ULL, 8ULL);
          std::memcpy(dp1 + s * 8ULL, pay + static_cast<size_t>(q) * 16ULL + 8ULL, 8ULL);
        } else {  // T5
          std::memcpy(dp0 + s * 8ULL, pay + static_cast<size_t>(q) * 16ULL, 8ULL);
          std::memcpy(dp1 + s * 8ULL, pay + static_cast<size_t>(q) * 16ULL + 8ULL, 8ULL);
          std::memcpy(dp2 + s * 4ULL, pay + 64ULL + static_cast<size_t>(q) * 4ULL, 4ULL);
        }
      }
    }
  }
}

// Host-side inverse NM_QP -> canonical VTQ_NM unpacker (for exact round-trip verification in unit tests).
inline void m5_unpack_vtq_nm_qp_to_canon_host(int vtype, const uint8_t* src, uint8_t* dst,
                                              int n_rows, int nb_out) noexcept {
  if (n_rows <= 0 || nb_out <= 0) return;
  const M5VtqNmQpRowLayout lay = m5_vtq_nm_qp_row_layout(vtype, nb_out);
  if (lay.row_bytes == 0ULL) return;
  const size_t bb = lay.row_bytes / static_cast<size_t>(nb_out);
  for (int r = 0; r < n_rows; ++r) {
    const uint8_t* srow = src + static_cast<size_t>(r) * lay.row_bytes;
    uint8_t* drow = dst + static_cast<size_t>(r) * lay.row_bytes;
    const uint8_t* sp0 = srow + lay.p0_off;
    const uint8_t* sp1 = srow + lay.p1_off;
    const uint8_t* sp2 = srow + lay.p2_off;
    const uint8_t* sd  = srow + lay.d_off;
    for (int bo = 0; bo < nb_out; ++bo) {
      uint8_t* blk = drow + static_cast<size_t>(bo) * bb;
      std::memcpy(blk, sd + static_cast<size_t>(bo) * 2ULL, 2ULL);
      uint8_t* pay = blk + 2ULL;
      for (int q = 0; q < 4; ++q) {
        const size_t s = static_cast<size_t>(bo) * 4ULL + static_cast<size_t>(q);
        if (vtype == 64) {  // T2
          std::memcpy(pay + static_cast<size_t>(q) * 8ULL, sp0 + s * 8ULL, 8ULL);
        } else if (vtype == 65) {  // T2P5
          std::memcpy(pay + static_cast<size_t>(q) * 8ULL, sp0 + s * 8ULL, 8ULL);
          std::memcpy(pay + 32ULL + static_cast<size_t>(q) * 2ULL, sp1 + s * 2ULL, 2ULL);
        } else if (vtype == 66) {  // T3
          std::memcpy(pay + static_cast<size_t>(q) * 8ULL, sp0 + s * 8ULL, 8ULL);
          std::memcpy(pay + 32ULL + static_cast<size_t>(q) * 4ULL, sp1 + s * 4ULL, 4ULL);
        } else if (vtype == 67) {  // T3P5
          std::memcpy(pay + static_cast<size_t>(q) * 8ULL, sp0 + s * 8ULL, 8ULL);
          std::memcpy(pay + 32ULL + static_cast<size_t>(q) * 4ULL, sp1 + s * 4ULL, 4ULL);
          std::memcpy(pay + 48ULL + static_cast<size_t>(q) * 2ULL, sp2 + s * 2ULL, 2ULL);
        } else if (vtype == 68) {  // T4
          std::memcpy(pay + static_cast<size_t>(q) * 16ULL, sp0 + s * 8ULL, 8ULL);
          std::memcpy(pay + static_cast<size_t>(q) * 16ULL + 8ULL, sp1 + s * 8ULL, 8ULL);
        } else {  // T5
          std::memcpy(pay + static_cast<size_t>(q) * 16ULL, sp0 + s * 8ULL, 8ULL);
          std::memcpy(pay + static_cast<size_t>(q) * 16ULL + 8ULL, sp1 + s * 8ULL, 8ULL);
          std::memcpy(pay + 64ULL + static_cast<size_t>(q) * 4ULL, sp2 + s * 4ULL, 4ULL);
        }
      }
    }
  }
}

// Pure-host Split-N grid.z chooser for VTQ_NM NM_QP v4 kernels (Wave 6C-2.3):
//   - Deterministic (!atomic_out): strictly KS = 1 (zero atomic non-determinism).
//   - CUDA-Graph GPU-bucketed decode (`device_counted == true`): `ng_max = min(R * K_top, E_l)` is a worst-case
//     upper bound (~4x larger than actual active experts/GPU on LocalMoE and ~10x larger on PCIeAux), so scale
//     `eff_ng = max(1, (ng_max + 3) / 4)` to avoid 4x-6x under-splitting at R=4..8!
//   - Decode/verify (atomic_out && decode_fast, gx=6, 32t = 1 warp/CTA, 24 CTAs/SM = 1920 slots):
//       K>=6144 (422B ff=7168): eff_ng<=12 -> ks=56 (128 rows/CTA, 2 exact n0 chunks!), eff_ng<=16 -> ks=48
//       K>=4096: eff_ng<=16 -> ks=32 (128 rows/CTA!), eff_ng<=32 -> ks=16
//       K>=2048: eff_ng<=16 -> ks=20 (1920 CTAs @ ng=16 = EXACTLY 24.0 CTAs/SM, ZERO wave tail!).
//   - Prefill HMMA (atomic_out && !decode_fast, gx=6, 256t, 3 CTAs/SM = 240 slots):
//       K>=4096: eff_ng<=8 -> ks=16 (hot experts!), <=16 -> 8, <=32 -> 4, <=96 -> 2 (halves ragged tail wave!)
//       K>=2048: eff_ng<=8 -> ks=10, <=16 -> 5, <=32 -> 2.
inline constexpr int m5_vtq_nm_choose_ks(int K, int ng_max, bool atomic_out, bool decode_fast,
                                         bool device_counted = false) noexcept {
  if (!atomic_out || K < 512) return 1;
  const int scaled_ng = (ng_max + 3) / 4;
  const int eff_ng = device_counted ? ((scaled_ng > 1) ? scaled_ng : 1) : ng_max;
  if (decode_fast) {
    if (K >= 6144) return (eff_ng <= 12) ? 56 : ((eff_ng <= 16) ? 48 : ((eff_ng <= 32) ? 20 : ((eff_ng <= 64) ? 10 : 4)));
    if (K >= 4096) return (eff_ng <= 16) ? 32 : ((eff_ng <= 32) ? 16 : ((eff_ng <= 64) ? 8 : 2));
    if (K >= 2048) return (eff_ng <= 16) ? 20 : ((eff_ng <= 32) ? 10 : ((eff_ng <= 64) ? 5 : 2));
    if (K >= 1024) return (eff_ng <= 16) ? 10 : ((eff_ng <= 32) ? 5 : 2);
    return (eff_ng <= 16) ? 5 : 2;
  }
  if (K >= 6144 && device_counted) {
    // GPU-bucketed large-ff VTQ_NM HMMA prefill (e.g. Flash-422B ff=7168, ng_max=128..512):
    // Prevents 6-SM hot-expert straggler tail across TP1/TP2/TP4 stages (live 9x V100: R1 -13.8%, R0 -7.2%, S1 -3.1%).
    return (eff_ng <= 8) ? 16 : ((eff_ng <= 16) ? 12 : 8);
  }
  if (K >= 4096) return (eff_ng <= 8) ? 16 : ((eff_ng <= 16) ? 8 : ((eff_ng <= 32) ? 4 : ((eff_ng <= 96) ? 2 : 1)));
  if (K >= 2048) return (eff_ng <= 8) ? 10 : ((eff_ng <= 16) ? 5 : ((eff_ng <= 32) ? 2 : 1));
  return 1;
}

}  // namespace vx::mistral5
