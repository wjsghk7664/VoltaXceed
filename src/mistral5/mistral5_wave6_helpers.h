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

}  // namespace vx::mistral5
