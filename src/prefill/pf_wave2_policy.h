#pragma once
// Wave 2 (Pillar 5A) — Pure host prefill scheduling policy & lossless sparse-QSA CPU reference.
// Zero CUDA dependency (compiles cleanly under -DVX_CUDA=OFF / MSVC /W4 /WX).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace vx::prefill {

inline constexpr int kPfSparseFa2Br = 16;
inline constexpr int kPfSparseFa2Bc = 32;

// Exact deduplicated union of up to Br=16 sorted per-row top-K token index lists,
// paired with a 16-bit per-token row-membership bitmask so every query row attends
// to its exact original top-K token set (100% lossless, zero approximation).
struct SparseQsaUnion {
  std::vector<int32_t> tokens;
  std::vector<uint16_t> row_masks;
};

// Build exact 16-way sorted union for rows [0, n_rows) (n_rows <= 16).
// Precondition: for each row r, sel_rows[r] is sorted strictly ascending (as produced by
// qsa_select_kernel and pf_idx).
inline SparseQsaUnion build_sparse_qsa_union(const std::vector<std::vector<int32_t>>& sel_rows) {
  SparseQsaUnion out;
  const int nr = std::min<int>(static_cast<int>(sel_rows.size()), kPfSparseFa2Br);
  if (nr <= 0) return out;

  std::vector<size_t> cur(static_cast<size_t>(nr), 0);
  size_t total_cap = 0;
  for (int r = 0; r < nr; ++r) total_cap = std::max(total_cap, sel_rows[static_cast<size_t>(r)].size());
  out.tokens.reserve(total_cap);
  out.row_masks.reserve(total_cap);

  constexpr int32_t kInfTok = std::numeric_limits<int32_t>::max();
  for (;;) {
    int32_t min_tok = kInfTok;
    for (int r = 0; r < nr; ++r) {
      const auto& row = sel_rows[static_cast<size_t>(r)];
      if (cur[static_cast<size_t>(r)] < row.size()) {
        const int32_t t = row[cur[static_cast<size_t>(r)]];
        if (t < min_tok) min_tok = t;
      }
    }
    if (min_tok == kInfTok) break;
    uint16_t mask = 0u;
    for (int r = 0; r < nr; ++r) {
      const auto& row = sel_rows[static_cast<size_t>(r)];
      while (cur[static_cast<size_t>(r)] < row.size() && row[cur[static_cast<size_t>(r)]] == min_tok) {
        mask |= static_cast<uint16_t>(1u << r);
        ++cur[static_cast<size_t>(r)];
      }
    }
    out.tokens.push_back(min_tok);
    out.row_masks.push_back(mask);
  }
  return out;
}

// Reference single-row sparse attention (FP32) for exactness parity testing against
// block-coherent multi-row Br=16 union-masked FA2.
inline void ref_sparse_attn_single_row(const float* q_row,
                                       const float* k_mat,  // [n_kv, hd]
                                       const float* v_mat,  // [n_kv, hd]
                                       const std::vector<int32_t>& sel_toks,
                                       int hd,
                                       float scale,
                                       float* out_row) {
  std::fill(out_row, out_row + hd, 0.0f);
  if (sel_toks.empty()) return;
  std::vector<float> logits(sel_toks.size(), 0.0f);
  float m = -std::numeric_limits<float>::infinity();
  for (size_t j = 0; j < sel_toks.size(); ++j) {
    const float* kj = k_mat + static_cast<size_t>(sel_toks[j]) * static_cast<size_t>(hd);
    float s = 0.0f;
    for (int d = 0; d < hd; ++d) s += q_row[d] * kj[d];
    s *= scale;
    logits[j] = s;
    if (s > m) m = s;
  }
  float l = 0.0f;
  for (size_t j = 0; j < sel_toks.size(); ++j) {
    const float w = std::exp(logits[j] - m);
    l += w;
    const float* vj = v_mat + static_cast<size_t>(sel_toks[j]) * static_cast<size_t>(hd);
    for (int d = 0; d < hd; ++d) out_row[d] += w * vj[d];
  }
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  for (int d = 0; d < hd; ++d) out_row[d] *= inv_l;
}

// Reference tiled multi-row Br=16 union-masked online-softmax FA2 (mirrors Volta kernel math).
inline void ref_sparse_attn_block_union(const float* q_mat,  // [n_rows, hd]
                                        const float* k_mat,  // [n_kv, hd]
                                        const float* v_mat,  // [n_kv, hd]
                                        const std::vector<std::vector<int32_t>>& sel_rows,
                                        int hd,
                                        float scale,
                                        float* out_mat) {  // [n_rows, hd]
  const int nr = std::min<int>(static_cast<int>(sel_rows.size()), kPfSparseFa2Br);
  const SparseQsaUnion u = build_sparse_qsa_union(sel_rows);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  std::vector<float> m_row(static_cast<size_t>(nr), kNegInf);
  std::vector<float> l_row(static_cast<size_t>(nr), 0.0f);
  std::fill(out_mat, out_mat + static_cast<size_t>(nr) * static_cast<size_t>(hd), 0.0f);

  const size_t n_union = u.tokens.size();
  for (size_t base = 0; base < n_union; base += static_cast<size_t>(kPfSparseFa2Bc)) {
    const size_t tile_n = std::min<size_t>(static_cast<size_t>(kPfSparseFa2Bc), n_union - base);
    for (int r = 0; r < nr; ++r) {
      const float* qr = q_mat + static_cast<size_t>(r) * static_cast<size_t>(hd);
      float tile_s[kPfSparseFa2Bc];
      float tile_m = kNegInf;
      for (size_t cj = 0; cj < tile_n; ++cj) {
        const bool active = ((u.row_masks[base + cj] >> r) & 1u) != 0u;
        if (!active) {
          tile_s[cj] = kNegInf;
          continue;
        }
        const float* kj = k_mat + static_cast<size_t>(u.tokens[base + cj]) * static_cast<size_t>(hd);
        float s = 0.0f;
        for (int d = 0; d < hd; ++d) s += qr[d] * kj[d];
        s *= scale;
        tile_s[cj] = s;
        if (s > tile_m) tile_m = s;
      }
      if (!std::isfinite(tile_m)) continue;  // Row has zero active keys in this tile: O, m, l unchanged.
      const float m_old = m_row[static_cast<size_t>(r)];
      const float m_new = std::max(m_old, tile_m);
      const float alpha = std::isfinite(m_old) ? std::exp(m_old - m_new) : 0.0f;
      float* orow = out_mat + static_cast<size_t>(r) * static_cast<size_t>(hd);
      if (alpha != 1.0f) {
        for (int d = 0; d < hd; ++d) orow[d] *= alpha;
      }
      float l_tile = 0.0f;
      for (size_t cj = 0; cj < tile_n; ++cj) {
        if (!std::isfinite(tile_s[cj])) continue;
        const float p = std::exp(tile_s[cj] - m_new);
        l_tile += p;
        const float* vj = v_mat + static_cast<size_t>(u.tokens[base + cj]) * static_cast<size_t>(hd);
        for (int d = 0; d < hd; ++d) orow[d] += p * vj[d];
      }
      l_row[static_cast<size_t>(r)] = l_row[static_cast<size_t>(r)] * alpha + l_tile;
      m_row[static_cast<size_t>(r)] = m_new;
    }
  }
  for (int r = 0; r < nr; ++r) {
    const float inv_l = (l_row[static_cast<size_t>(r)] > 0.0f) ? (1.0f / l_row[static_cast<size_t>(r)]) : 0.0f;
    float* orow = out_mat + static_cast<size_t>(r) * static_cast<size_t>(hd);
    for (int d = 0; d < hd; ++d) orow[d] *= inv_l;
  }
}

// Eligibility gate for Wave 2 block-coherent multi-row sparse QSA FA2 (Br=16).
// Excludes Q4+QJL (`has_q4_qjl == true`) so QJL residual sign projections route to the QJL-aware attention kernel.
inline bool pf_sparse_fa2_eligible(int n_rows,
                                   int hd,
                                   int q_heads,
                                   int kv_heads,
                                   int page_tokens,
                                   bool attn_tc_ok,
                                   bool eff_hilo,
                                   bool repro_or_exact,
                                   bool env_sparse_fa2_on,
                                   bool has_q4_qjl = false) noexcept {
  if (!env_sparse_fa2_on || !attn_tc_ok || eff_hilo || repro_or_exact || has_q4_qjl) return false;
  if (n_rows < 4) return false;
  if (hd != 256 || page_tokens != 64) return false;
  if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return false;
  return true;
}

// Final QSA prefill attention path selector (Codex R2 P0-1).
// Guarantees Q4+QJL (`has_q4_qjl == true`) NEVER falls into Sparse FA2 OR any non-QJL TC attention
// kernel (`pf_qsa_attn_tc_gn_kernel` / `pf_qsa_attn_tc_kernel`), always landing on `ScalarQjlAttn`
// (`launch_pf_qsa_attn<2/3/4/6>` which evaluates `kvq4_dot_qjl_warp8()`).
enum class PfQsaAttnPath : uint8_t {
  ScalarQjlAttn = 0,
  TcAttn = 1,
  SparseFa2 = 2,
};

inline PfQsaAttnPath select_pf_qsa_attn_path(int n_rows,
                                             int hd,
                                             int q_heads,
                                             int kv_heads,
                                             int page_tokens,
                                             bool attn_tc_enabled,
                                             bool tpep_tc_gn_ok,
                                             bool attn_tc_generic_ok,
                                             bool eff_hilo,
                                             bool repro_or_exact,
                                             bool env_sparse_fa2_on,
                                             bool has_q4_qjl) noexcept {
  if (has_q4_qjl) return PfQsaAttnPath::ScalarQjlAttn;
  if (pf_sparse_fa2_eligible(n_rows, hd, q_heads, kv_heads, page_tokens, attn_tc_enabled,
                             eff_hilo, repro_or_exact, env_sparse_fa2_on, has_q4_qjl)) {
    return PfQsaAttnPath::SparseFa2;
  }
  if (attn_tc_enabled && (tpep_tc_gn_ok || attn_tc_generic_ok)) {
    return PfQsaAttnPath::TcAttn;
  }
  return PfQsaAttnPath::ScalarQjlAttn;
}

// Eligibility gate for Wave 2 zero-host-sync device-scheduled fused HMMA.884 grouped MoE prefill
// (eliminates 40x cudaEventSynchronize host stalls + FP16 HBM weight materializations in cuBLAS MoE).
inline bool pf_moe_prefer_zerosync_t64(int n_f,
                                       int hidden_dim,
                                       int ff_dim,
                                       bool has_vtq_or_fitq_t64,
                                       bool exp_tp,
                                       bool dev_shared,
                                       bool use_hilo,
                                       bool repro_or_exact,
                                       bool env_zerosync_on) noexcept {
  if (!env_zerosync_on || !has_vtq_or_fitq_t64) return false;
  if (exp_tp || dev_shared || use_hilo || repro_or_exact) return false;
  if (n_f < 64) return false;
  if (hidden_dim <= 0 || ff_dim <= 0 || (hidden_dim % 128) != 0 || (ff_dim % 128) != 0) return false;
  return true;
}

// Eligibility gate for Wave 2 GDN WY2 CH=64 tile path (2x HMMA reuse, halves HBM intermediates).
inline bool pf_gdn_wy2_ch64_eligible(int max_group_rows,
                                     int kd,
                                     int vd,
                                     bool has_workspace,
                                     bool repro_or_exact,
                                     bool env_ch64_on) noexcept {
  if (!env_ch64_on || repro_or_exact || !has_workspace) return false;
  if (kd != 128 || vd != 128) return false;
  return max_group_rows >= 64;
}

}  // namespace vx::prefill
