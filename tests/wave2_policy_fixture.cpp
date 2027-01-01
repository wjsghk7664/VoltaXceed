// Wave 2 (Pillar 5A-5D) comprehensive pure-host policy, math-parity, and KV COW fixture.
// Compiles cleanly under both Windows MSVC /W4 /WX (-DVX_CUDA=OFF) and Linux CUDA 12.9 (-DVX_CUDA=ON).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/env_registry.h"
#include "gpu/kv_page_pool.h"
#include "kern/dense_register.h"
#include "kern/skinny_moe_policy.h"
#include "multi/dcp_policy.h"
#include "multi/exec_topology.h"
#include "prefill/pf_wave2_policy.h"
#include "spec/batch_cohort_policy.h"
#include "spec/paged_attn_policy.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return (static_cast<float>(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

// =================================================================================================
// 1. Pillar 5A — Multi-row Sparse QSA Block-Union + Exact Parity & Prefill Policy Gates
// =================================================================================================
void test_pillar5a_sparse_qsa_union_and_policies() {
  using namespace vx::prefill;
  constexpr int kRows = 16;
  constexpr int kNKv = 256;
  constexpr int kHd = 256;

  // Build 16 sorted per-row top-K index lists with shared prefixes, disjoint islands, and empty intermediate tiles.
  std::vector<std::vector<int32_t>> sel_rows(kRows);
  for (int r = 0; r < kRows; ++r) {
    // Shared anchor tokens 0..15 across all rows
    for (int t = 0; t < 16; ++t) sel_rows[static_cast<size_t>(r)].push_back(t);
    // Strided / cluster tokens so rows have partial overlaps and some rows skip entire Bc=32 tiles!
    if ((r & 1) == 0) {
      for (int t = 20 + r; t < 60; t += 2) sel_rows[static_cast<size_t>(r)].push_back(t);
    }
    if (r >= 8) {
      for (int t = 120; t < 180; t += 3) sel_rows[static_cast<size_t>(r)].push_back(t);
    }
    // Tail tokens unique per row
    for (int t = 200 + r * 3; t < 200 + r * 3 + 5 && t < kNKv; ++t) {
      sel_rows[static_cast<size_t>(r)].push_back(t);
    }
    auto& row = sel_rows[static_cast<size_t>(r)];
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
  }

  const SparseQsaUnion u = build_sparse_qsa_union(sel_rows);
  check(!u.tokens.empty() && u.tokens.size() == u.row_masks.size(), "5A: sparse union non-empty and aligned");
  for (size_t i = 1; i < u.tokens.size(); ++i) {
    check(u.tokens[i] > u.tokens[i - 1], "5A: sparse union tokens strictly ascending");
  }
  // Verify exact reconstruction of every row's top-K set from the union + 16-bit mask
  for (int r = 0; r < kRows; ++r) {
    std::vector<int32_t> reconstructed;
    for (size_t i = 0; i < u.tokens.size(); ++i) {
      if (((u.row_masks[i] >> r) & 1u) != 0u) reconstructed.push_back(u.tokens[i]);
    }
    check(reconstructed == sel_rows[static_cast<size_t>(r)], "5A: union mask reconstructs exact row top-K set");
  }

  // Numerical parity: multi-row Br=16 tiled union-masked FA2 vs single-row exact sparse attention
  std::vector<float> q_mat(static_cast<size_t>(kRows) * kHd);
  std::vector<float> k_mat(static_cast<size_t>(kNKv) * kHd);
  std::vector<float> v_mat(static_cast<size_t>(kNKv) * kHd);
  for (size_t i = 0; i < q_mat.size(); ++i) q_mat[i] = det_val(static_cast<uint32_t>(i + 11));
  for (size_t i = 0; i < k_mat.size(); ++i) k_mat[i] = det_val(static_cast<uint32_t>(i + 10007));
  for (size_t i = 0; i < v_mat.size(); ++i) v_mat[i] = det_val(static_cast<uint32_t>(i + 90001));

  const float scale = 1.0f / std::sqrt(static_cast<float>(kHd));
  std::vector<float> out_union(static_cast<size_t>(kRows) * kHd, 0.0f);
  ref_sparse_attn_block_union(q_mat.data(), k_mat.data(), v_mat.data(), sel_rows, kHd, scale, out_union.data());

  float max_err = 0.0f;
  std::vector<float> out_single(kHd, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    ref_sparse_attn_single_row(q_mat.data() + static_cast<size_t>(r) * kHd, k_mat.data(), v_mat.data(),
                               sel_rows[static_cast<size_t>(r)], kHd, scale, out_single.data());
    for (int d = 0; d < kHd; ++d) {
      const float err = std::fabs(out_union[static_cast<size_t>(r) * kHd + static_cast<size_t>(d)] -
                                  out_single[static_cast<size_t>(d)]);
      if (err > max_err) max_err = err;
    }
  }
  check(max_err < 1e-5f, "5A: multi-row Br=16 union sparse FA2 matches single-row exact sparse attention (<1e-5)");

  // Policy eligibility checks
  check(pf_sparse_fa2_eligible(64, 256, 24, 2, 64, true, false, false, true), "5A: sparse FA2 enabled on valid QSA");
  check(!pf_sparse_fa2_eligible(64, 256, 24, 2, 64, true, false, false, true, /*has_q4_qjl=*/true),
        "5A: sparse FA2 excludes Q4+QJL so residual sign projections route to QJL-aware kernel");
  // Codex R2 P0-1: verify FINAL selected QSA attention path for Q4+QJL lands on ScalarQjlAttn (NOT SparseFa2, NOT TcAttn)!
  check(select_pf_qsa_attn_path(64, 256, 4, 2, 64, true, false, true, false, false, true, /*has_q4_qjl=*/false) ==
            PfQsaAttnPath::SparseFa2,
        "5A: Q4 without QJL (G=2, n_rows=64) selects SparseFa2");
  check(select_pf_qsa_attn_path(2, 256, 4, 2, 64, true, false, true, false, false, true, /*has_q4_qjl=*/false) ==
            PfQsaAttnPath::TcAttn,
        "5A: Q4 without QJL (G=2, n_rows=2) selects TcAttn");
  check(select_pf_qsa_attn_path(64, 256, 4, 2, 64, true, false, true, false, false, true, /*has_q4_qjl=*/true) ==
            PfQsaAttnPath::ScalarQjlAttn,
        "5A: Q4+QJL (G=2, n_rows=64, attn_tc=true) bypasses BOTH SparseFa2 and TcAttn -> ScalarQjlAttn");
  check(select_pf_qsa_attn_path(64, 256, 24, 2, 64, true, true, true, false, false, true, /*has_q4_qjl=*/true) ==
            PfQsaAttnPath::ScalarQjlAttn,
        "5A: Q4+QJL (G=12, tpep_tc_gn=true) bypasses ALL TC kernels -> ScalarQjlAttn");
  check(!pf_sparse_fa2_eligible(3, 256, 24, 2, 64, true, false, false, true), "5A: sparse FA2 falls back on tiny tail <4");
  check(!pf_sparse_fa2_eligible(64, 256, 24, 2, 64, true, false, true, true), "5A: sparse FA2 off in exact/repro");
  check(!pf_sparse_fa2_eligible(64, 256, 24, 2, 64, true, true, false, true), "5A: sparse FA2 off in HiLo");
  check(!pf_sparse_fa2_eligible(64, 256, 24, 2, 64, true, false, false, false), "5A: sparse FA2 off when env=0");

  check(pf_moe_prefer_zerosync_t64(256, 2048, 512, true, false, false, false, false, true),
        "5A: zero-sync MoE enabled for VTQ/FITQ n_f>=64");
  check(!pf_moe_prefer_zerosync_t64(32, 2048, 512, true, false, false, false, false, true),
        "5A: zero-sync MoE disabled for small n_f<64");
  check(!pf_moe_prefer_zerosync_t64(256, 2048, 512, true, false, false, false, true, true),
        "5A: zero-sync MoE disabled in exact/repro");
  check(!pf_moe_prefer_zerosync_t64(256, 2048, 512, true, false, false, false, false, false),
        "5A: zero-sync MoE disabled when env=0");

  check(pf_gdn_wy2_ch64_eligible(128, 128, 128, true, false, true), "5A: GDN WY2 CH=64 enabled at rows>=64");
  check(!pf_gdn_wy2_ch64_eligible(48, 128, 128, true, false, true), "5A: GDN WY2 CH=64 falls back to CH=32 at rows<64");
  check(!pf_gdn_wy2_ch64_eligible(128, 128, 128, true, true, true), "5A: GDN WY2 CH=64 disabled in exact/repro");
}

// =================================================================================================
// 2. Pillar 5B.1 — SM-Adaptive Split-K PagedAttn Policy (80 / 108 / 128 SMs & S = min(R, 4))
// =================================================================================================
void test_pillar5b_paged_attn_splitk() {
  using namespace vx::spec;
  using namespace vx::multi;

  check(compute_paged_attn_splits(80, 1, 2, 64) == 1, "5B.1: n_tok < 128 uses 1 split");
  const int sp80 = compute_paged_attn_splits(80, 1, 2, 4096);
  const int sp108 = compute_paged_attn_splits(108, 1, 2, 4096);
  const int sp128 = compute_paged_attn_splits(128, 1, 2, 4096);
  check(sp80 == 64 && sp108 == 64 && sp128 == 64, "5B.1: R=1 clamps cleanly to max 64 splits at 4K");

  // At R=4, kv_heads=2 (denom=8), splits scale strictly across 80 / 108 / 128 SMs!
  const int r4_80 = compute_paged_attn_splits(80, 4, 2, 4096);    // 160/8 = 20
  const int r4_108 = compute_paged_attn_splits(108, 4, 2, 4096);  // 216/8 = 27
  const int r4_128 = compute_paged_attn_splits(128, 4, 2, 4096);  // 256/8 = 32
  check(r4_80 == 20 && r4_108 == 27 && r4_128 == 32, "5B.1: n_splits scales across 80/108/128 SMs");
  check(r4_80 < r4_108 && r4_108 < r4_128, "5B.1: strictly monotonic SM scaling");

  // S = min(R, 4) multi-row grouping
  check(compute_paged_attn_row_group(1) == 1, "5B.1: R=1 -> S=1");
  check(compute_paged_attn_row_group(2) == 2, "5B.1: R=2 -> S=2");
  check(compute_paged_attn_row_group(4) == 4, "5B.1: R=4 -> S=4");
  check(compute_paged_attn_row_group(16) == 4, "5B.1: R=16 -> S=4");

  ExecTopologyDesc t80{};
  t80.sm_count = 80;
  const auto p_def = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, true, false, false, false, true);
  check(p_def.n_splits == 20 && p_def.row_group == 4 && p_def.use_inplace_reduce,
        "5B.1: Default mode enables SM-adaptive fused Split-K");
  const auto p_lossless = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, false, true, false, false, true);
  check(p_lossless.use_inplace_reduce, "5B.1: Lossless preset enables fused Split-K");
  const auto p_exact = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, false, false, false, false, true);
  check(!p_exact.use_inplace_reduce, "5B.1: Exact mode falls back to deterministic 2-pass combine");
  const auto p_repro = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, true, false, true, false, true);
  check(!p_repro.use_inplace_reduce, "5B.1: Reproducible/batch-invariant disables atomic in-place combine");
  const auto p_verify = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, true, false, false, true, true);
  check(!p_verify.use_inplace_reduce, "5B.1: Verify mode disables atomic in-place combine");
  const auto p_envoff = plan_paged_attn_splitk(t80, 4, 2, 2048, 32, true, false, false, false, false);
  check(!p_envoff.use_inplace_reduce, "5B.1: VX_PAGED_SPLITK_FUSED=0 disables atomic in-place combine");
}

// =================================================================================================
// 3. Pillar 5B.2 — Topology-Adaptive DCP Policy Matrix + Exact Online LSE Shard Merge
// =================================================================================================
void test_pillar5b_dcp_topology_and_lse() {
  using namespace vx::multi;

  auto make_topo = [](int world, int rank, CommLinkKind lk, double p2p_gbs, int sms = 80) {
    ExecTopologyDesc t{};
    t.world = world;
    t.rank = rank;
    t.link_kind = lk;
    t.min_p2p_gbs = p2p_gbs;
    t.sm_count = sms;
    return t;
  };

  // 1x PCIe -> OFF
  check(!plan_decode_dcp(make_topo(1, 0, CommLinkKind::SingleGpu, 0.0), 32768, 2, true, false, false, false).enable,
        "5B.2: DCP OFF on 1x PCIe");
  // 2x slow PCIe (< 50 GB/s) -> OFF
  check(!plan_decode_dcp(make_topo(2, 0, CommLinkKind::PcieP2P, 12.0), 32768, 2, true, false, false, false).enable,
        "5B.2: DCP OFF on slow 2x PCIe (<50 GB/s)");
  // 2x fast PCIe (>= 50 GB/s) -> ON at ctx >= 8192
  check(plan_decode_dcp(make_topo(2, 0, CommLinkKind::PcieP2P, 60.0), 8192, 2, true, false, false, false).enable,
        "5B.2: DCP ON on fast >=50 GB/s 2x P2P at ctx>=8192");
  // 2x NVLink -> ON at ctx >= 8192, OFF at short ctx when kv_heads % 2 == 0
  check(plan_decode_dcp(make_topo(2, 1, CommLinkKind::NvLinkMesh, 120.0), 16384, 2, true, false, false, false).enable,
        "5B.2: DCP ON on 2x NVLink at 16K ctx");
  check(!plan_decode_dcp(make_topo(2, 1, CommLinkKind::NvLinkMesh, 120.0), 2048, 2, true, false, false, false).enable,
        "5B.2: DCP auto-OFF on 2x NVLink at short ctx with even kv_heads");
  // 3x odd TP-3/EP-3 (kv_heads=2 % 3 != 0) -> auto-ON even at short ctx!
  const auto p3 = plan_decode_dcp(make_topo(3, 2, CommLinkKind::NvLinkMesh, 100.0), 2048, 2, true, false, false, false);
  check(p3.enable && p3.world == 3 && p3.rank == 2 && p3.peer_count == 2 &&
            p3.reason == DcpReason::EnabledUnevenKvHeads,
        "5B.2: DCP auto-ON on odd 3x NVLink EP-3/TP-3 (kv_heads=2 % 3 != 0)");
  // 4x NVLink -> ON at ctx >= 8192
  const auto p4 = plan_decode_dcp(make_topo(4, 3, CommLinkKind::NvLinkMesh, 150.0), 8192, 2, true, false, false, false);
  check(p4.enable && p4.world == 4 && p4.peer_count == 3, "5B.2: DCP ON on 4x NVLink at 8K ctx");
  // 4x Cross-NUMA slow PCIe -> OFF
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::PcieP2P, 8.0), 32768, 2, true, false, false, false).enable,
        "5B.2: DCP OFF on 4x Cross-NUMA slow PCIe");
  // IOMMU HostMailbox -> OFF
  check(!plan_decode_dcp(make_topo(2, 0, CommLinkKind::HostMailbox, 0.0), 32768, 2, true, false, false, false).enable,
        "5B.2: DCP OFF on IOMMU HostMailbox");
  // PipelineHop (PP) -> OFF
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::PipelineHop, 150.0), 32768, 2, true, false, false, false).enable,
        "5B.2: DCP OFF on PipelineHop PP");
  // Exact / reproducible / verify / env=0 -> OFF
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::NvLinkMesh, 150.0), 32768, 2, false, false, false, false).enable,
        "5B.2: DCP OFF in exact mode");
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::NvLinkMesh, 150.0), 32768, 2, true, false, true, false).enable,
        "5B.2: DCP OFF in batch-invariant/reproducible mode");
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::NvLinkMesh, 150.0), 32768, 2, true, false, false, true).enable,
        "5B.2: DCP OFF in verify mode");
  check(!plan_decode_dcp(make_topo(4, 0, CommLinkKind::NvLinkMesh, 150.0), 32768, 2, true, false, false, false, 0).enable,
        "5B.2: DCP OFF when VX_DECODE_DCP=0");

  // Numerical exactness of logical_page % world sharding + online LSE shard merge across world in {2, 3, 4}
  constexpr int kPageTok = 64;
  constexpr int kNKv = 320;  // 5 pages -> uneven across world=3 and world=4 (tests empty/uneven shards!)
  constexpr int kHd = 256;
  std::vector<float> q(kHd), K(static_cast<size_t>(kNKv) * kHd), V(static_cast<size_t>(kNKv) * kHd);
  for (int i = 0; i < kHd; ++i) q[static_cast<size_t>(i)] = det_val(static_cast<uint32_t>(i + 7));
  for (size_t i = 0; i < K.size(); ++i) K[i] = det_val(static_cast<uint32_t>(i + 3001));
  for (size_t i = 0; i < V.size(); ++i) V[i] = det_val(static_cast<uint32_t>(i + 7001));
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHd));

  std::vector<int32_t> all_toks(kNKv);
  for (int t = 0; t < kNKv; ++t) all_toks[static_cast<size_t>(t)] = t;
  std::vector<float> ref_o(kHd, 0.0f);
  vx::prefill::ref_sparse_attn_single_row(q.data(), K.data(), V.data(), all_toks, kHd, scale, ref_o.data());

  for (int world : {2, 3, 4}) {
    std::vector<DcpShardHead> shards(static_cast<size_t>(world));
    std::vector<DcpShardHead> shards_norm(static_cast<size_t>(world));
    int owned_pages = 0;
    for (int pg = 0; pg < (kNKv / kPageTok); ++pg) {
      int owners = 0;
      for (int r = 0; r < world; ++r) {
        if (dcp_rank_owns_logical_page(pg, r, world)) ++owners;
      }
      check(owners == 1, "5B.2: every logical KV page owned by exactly 1 DCP rank");
      owned_pages += owners;
    }
    check(owned_pages == (kNKv / kPageTok), "5B.2: DCP page sharding covers all logical pages");

    for (int r = 0; r < world; ++r) {
      auto& sh = shards[static_cast<size_t>(r)];
      sh.o.assign(kHd, 0.0f);
      sh.m = -std::numeric_limits<float>::infinity();
      sh.l = 0.0f;
      for (int t = 0; t < kNKv; ++t) {
        if (!dcp_rank_owns_logical_page(t / kPageTok, r, world)) continue;
        float s = 0.0f;
        for (int d = 0; d < kHd; ++d) s += q[static_cast<size_t>(d)] * K[static_cast<size_t>(t) * kHd + static_cast<size_t>(d)];
        s *= scale;
        const float m_new = std::max(sh.m, s);
        const float alpha = std::isfinite(sh.m) ? std::exp(sh.m - m_new) : 0.0f;
        const float w = std::exp(s - m_new);
        for (int d = 0; d < kHd; ++d) {
          sh.o[static_cast<size_t>(d)] = sh.o[static_cast<size_t>(d)] * alpha +
                                         w * V[static_cast<size_t>(t) * kHd + static_cast<size_t>(d)];
        }
        sh.l = sh.l * alpha + w;
        sh.m = m_new;
      }
      shards_norm[static_cast<size_t>(r)] = sh;
      if (sh.l > 0.0f) {
        for (float& x : shards_norm[static_cast<size_t>(r)].o) x /= sh.l;
      }
    }
    const auto merged_unnorm = dcp_merge_shards_ref(shards, kHd, false);
    const auto merged_norm = dcp_merge_shards_ref(shards_norm, kHd, true);
    float max_err_u = 0.0f, max_err_n = 0.0f;
    for (int d = 0; d < kHd; ++d) {
      max_err_u = std::max(max_err_u, std::fabs(merged_unnorm[static_cast<size_t>(d)] - ref_o[static_cast<size_t>(d)]));
      max_err_n = std::max(max_err_n, std::fabs(merged_norm[static_cast<size_t>(d)] - ref_o[static_cast<size_t>(d)]));
    }
    check(max_err_u < 1e-6f && max_err_n < 1e-6f, "5B.2: DCP online LSE shard merge matches exact full attention (<1e-6)");
  }
}

// =================================================================================================
// 4. Pillar 5C — Skinny MoE SM-Scaled Split-K Policy & Fused SwiGLU -> VtqAct128 Parity
// =================================================================================================
void test_pillar5c_skinny_moe_policy_and_parity() {
  using namespace vx::kern::hc3;

  // Small-M fused GU+SwiGLU -> VtqAct128 & Split-K occupancy across 1x and 4x EP + 80/108/128 SMs
  const auto p_1x_r1 = plan_skinny_moe_vtq(80, 1, 8, 2048, 512, 1, true, true, true, false, true);
  check(p_1x_r1.use_fused_gu_swiglu && p_1x_r1.gu_sk == 4, "5C: 1x R=1 uses fused GU+SwiGLU with SK=4");

  // On 4x EP, rows=6 (cells=12 local experts) stays Split-K active to fill 80+ SMs!
  const auto p_4x_r6 = plan_skinny_moe_vtq(80, 6, 12, 2048, 512, 4, true, true, true, false, true);
  check(p_4x_r6.use_fused_gu_swiglu && p_4x_r6.gu_sk >= 2, "5C: 4x EP rows=6 extends Split-K occupancy");

  // SM-scaled dn_gy across 80 / 108 / 128 SMs (n_embd=2048 -> x_ctas=64)
  const auto d80 = plan_skinny_moe_vtq(80, 4, 32, 2048, 512, 1, true, true, true, false, true);
  const auto d108 = plan_skinny_moe_vtq(108, 4, 32, 2048, 512, 1, true, true, true, false, true);
  const auto d128 = plan_skinny_moe_vtq(128, 4, 32, 2048, 512, 1, true, true, true, false, true);
  check(d80.dn_gy == 4 && d108.dn_gy == 6 && d128.dn_gy == 6, "5C: dn_gy scales dynamically across 80/108/128 SMs");

  // Strict / env=0 / M>16 / non-128 fallback checks
  check(!plan_skinny_moe_vtq(80, 32, 256, 2048, 512, 1, true, true, true, false, true).use_fused_gu_swiglu,
        "5C: M>16 bypasses small-M fused kernel");
  check(!plan_skinny_moe_vtq(80, 4, 32, 2048, 512, 1, true, true, false, false, true).use_fused_gu_swiglu,
        "5C: exact mode bypasses fused GU+SwiGLU");
  check(!plan_skinny_moe_vtq(80, 4, 32, 2048, 512, 1, true, true, true, true, true).use_fused_gu_swiglu,
        "5C: strict deterministic mode bypasses fused GU+SwiGLU");
  check(!plan_skinny_moe_vtq(80, 4, 32, 2048, 512, 1, true, true, true, false, false).use_fused_gu_swiglu,
        "5C: VX_VTQ_FUSED_GU_SWIGLU=0 bypasses fused GU+SwiGLU");

  // Numerical parity check of fused silu(g)*u -> rot128_2x64 -> Quadpair VtqAct128
  float gate[128], up[128], expected_h[128];
  float max_h = 0.0f;
  for (int i = 0; i < 128; ++i) {
    gate[i] = 2.0f * det_val(static_cast<uint32_t>(i + 501));
    up[i] = 1.5f * det_val(static_cast<uint32_t>(i + 809));
    expected_h[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    max_h = std::max(max_h, std::fabs(expected_h[i]));
  }
  const HostVtqAct128 act = skinny_moe_swiglu_vtq_act128_ref(gate, up);
  check(act.scale > 0.0f && act.pad == 0u, "5C: HostVtqAct128 valid scale and zero pad");

  // Unpack Quadpair qs[q][w] back into 128 rotated floats, check sum_q, and invert rot128_2x64!
  float rot_rec[128] = {};
  int32_t check_sum[4] = {0, 0, 0, 0};
  for (int lane = 0; lane < 32; ++lane) {
    const int q_dst = (lane >> 2) & 3;
    const int w_dst = ((lane >> 4) << 2) | (lane & 3);
    const uint32_t u = static_cast<uint32_t>(act.qs[q_dst][w_dst]);
    const int base = (lane >> 4) * 64 + (lane & 15) * 4;
    for (int k = 0; k < 4; ++k) {
      const int8_t qi = static_cast<int8_t>((u >> (8 * k)) & 0xFFu);
      check_sum[q_dst] += static_cast<int32_t>(qi);
      rot_rec[base + k] = static_cast<float>(qi) * act.scale;
    }
  }
  for (int q_dst = 0; q_dst < 4; ++q_dst) {
    check(act.sum_q[q_dst] == static_cast<int16_t>(check_sum[q_dst]), "5C: VtqAct128 sum_q exact match");
  }
  vx::quant::vtq::rot128_2x64_inv(rot_rec);
  float max_rec_err = 0.0f;
  for (int i = 0; i < 128; ++i) {
    max_rec_err = std::max(max_rec_err, std::fabs(rot_rec[i] - expected_h[i]));
  }
  check(max_rec_err < 0.02f * max_h, "5C: fused SwiGLU -> VtqAct128 inverse reconstruction matches silu(g)*u");

  // Also verify FITQ skinny MoE parity (HostFitqAct128 + plan_skinny_moe_fitq)
  const auto p_fitq = plan_skinny_moe_fitq(80, 1, 10, 2560, 640, 1, true, true, true, false, true);
  check(p_fitq.use_fused_gu_swiglu && p_fitq.gu_sk >= 2 && p_fitq.dn_gy >= 2,
        "5C: FITQ skinny MoE plan mirrors VTQ SM-scaled Split-K & dn_gy");
  const HostFitqAct128 fact = skinny_moe_swiglu_fitq_act128_ref(gate, up);
  check(fact.scale > 0.0f && fact.pad[0] == 0u && fact.pad[1] == 0u,
        "5C: HostFitqAct128 valid scale and zero pad");
  float frot_rec[128] = {};
  int32_t fsum_check = 0;
  for (int lane = 0; lane < 32; ++lane) {
    const uint32_t u = static_cast<uint32_t>(fact.qs[lane]);
    for (int k = 0; k < 4; ++k) {
      const int8_t qi = static_cast<int8_t>((u >> (8 * k)) & 0xFFu);
      fsum_check += static_cast<int32_t>(qi);
      frot_rec[lane * 4 + k] = static_cast<float>(qi) * fact.scale;
    }
  }
  check(std::fabs(fact.sum_a - static_cast<float>(fsum_check)) < 1e-4f, "5C: FitqAct128 sum_a exact match");
  vx::quant::fitq::rot128_inv(frot_rec);
  float fmax_rec_err = 0.0f;
  for (int i = 0; i < 128; ++i) {
    fmax_rec_err = std::max(fmax_rec_err, std::fabs(frot_rec[i] - expected_h[i]));
  }
  check(fmax_rec_err < 0.02f * max_h, "5C: fused SwiGLU -> FitqAct128 inverse reconstruction matches silu(g)*u");

  // A3: Verify RTX 3090 (82 SMs) / RTX 3060 (28 SMs) FITQ down Y-grid is NEVER collapsed to sp.dn_gy=4 at rows >= 2!
  {
    const auto sp3090_r1 = plan_skinny_moe_fitq(82, 1, 8, 2048, 512, 1, true, true, true, false, false);
    const auto sp3090_r4 = plan_skinny_moe_fitq(82, 4, 32, 2048, 512, 1, true, true, true, false, false);
    const auto sp3090_r16 = plan_skinny_moe_fitq(82, 16, 128, 2048, 512, 1, true, true, true, false, false);
    check(resolve_fitq_ampere_dn_gy_cap(82, 1, 1, sp3090_r1.dn_gy) == sp3090_r1.dn_gy,
          "A3: R=1 single-GPU keeps skinny sp.dn_gy clamp");
    check(resolve_fitq_ampere_dn_gy_cap(82, 2, 1, sp3090_r4.dn_gy) == 128,
          "A3: RTX 3090 (82 SMs) rows=2 restores full gy_dn_cap=128 (no gy_dn=4 collapse)");
    check(resolve_fitq_ampere_dn_gy_cap(82, 4, 1, sp3090_r4.dn_gy) == 128,
          "A3: RTX 3090 (82 SMs) rows=4 restores full gy_dn_cap=128");
    check(resolve_fitq_ampere_dn_gy_cap(82, 16, 1, sp3090_r16.dn_gy) == 128,
          "A3: RTX 3090 (82 SMs) rows=16 restores full gy_dn_cap=128");
    check(resolve_fitq_ampere_dn_gy_cap(28, 4, 1, sp3090_r4.dn_gy) == 64,
          "A3: RTX 3060 (28 SMs) rows=4 restores full gy_dn_cap=64");
    check(resolve_fitq_ampere_dn_gy_cap(82, 4, 2, sp3090_r4.dn_gy) == sp3090_r4.dn_gy,
          "A3: multi-rank EP (ep_world>=2) keeps skinny sp.dn_gy clamp at rows<=16");
    check(resolve_fitq_ampere_dn_gy_cap(82, 32, 2, sp3090_r4.dn_gy) == 128,
          "A3: multi-rank EP restores full gy_dn_cap=128 at rows>16");

    // A3: fitq_fused_gu_swiglu defaults OFF on cc < 90 (Volta/Turing/Ampere/Ada), opt-in via VX_FITQ_FUSED_GU_SWIGLU=1.
    check(!resolve_fitq_fused_gu_swiglu_default(70), "A3: fused FITQ GU+SwiGLU defaults OFF on sm_70");
    check(!resolve_fitq_fused_gu_swiglu_default(75), "A3: fused FITQ GU+SwiGLU defaults OFF on sm_75");
    check(!resolve_fitq_fused_gu_swiglu_default(80), "A3: fused FITQ GU+SwiGLU defaults OFF on sm_80");
    check(!resolve_fitq_fused_gu_swiglu_default(86), "A3: fused FITQ GU+SwiGLU defaults OFF on sm_86");
    check(!resolve_fitq_fused_gu_swiglu_default(89), "A3: fused FITQ GU+SwiGLU defaults OFF on sm_89");
    check(resolve_fitq_fused_gu_swiglu_default(90), "A3: fused FITQ GU+SwiGLU defaults ON on sm_90");
    check(resolve_fitq_fused_gu_swiglu_default(120), "A3: fused FITQ GU+SwiGLU defaults ON on sm_120");
    check(resolve_fitq_fused_gu_swiglu_default(86, "1"), "A3: VX_FITQ_FUSED_GU_SWIGLU=1 opts sm_86 in");
    check(resolve_fitq_fused_gu_swiglu_default(86, nullptr, "1"), "A3: VX_FITQ_GU_QUANT=1 opts sm_86 in");
    check(!resolve_fitq_fused_gu_swiglu_default(90, "0"), "A3: VX_FITQ_FUSED_GU_SWIGLU=0 forces OFF on sm_90");
  }

  // A4: Verify Ampere tc2_16816 carries Precision::Exact + kcheck_compat=false (min_cc=80) in Pass 1 on sm_86,
  // stays invisible on sm_70, and stays excluded from Exact/Reproducible modes.
  {
    using namespace vx::kern;
    Registry reg;
    dense::register_dense_kernels_meta(reg);
    dense::register_tc2_dispatch_meta(reg, nullptr, nullptr, /*tc2_16816_on=*/true);
    CardKey sm86{};
    sm86.cc_major = 8; sm86.cc_minor = 6; sm86.vram = 24ull << 30;
    CardKey sm70{};
    sm70.cc_major = 7; sm70.cc_minor = 0; sm70.vram = 16ull << 30;
    Selection sel_def{};
    sel_def.mode = Mode::Default;
    Selection sel_exact{};
    sel_exact.mode = Mode::Exact;
    Selection sel_repro{};
    sel_repro.mode = Mode::Reproducible;

    bool found_sm86_pass1 = false;
    bool found_sm70_16816 = false;
    for (const Entry& e : reg.entries()) {
      if (e.impl != dense::kTc2Impl || e.op != "gemv" || e.format != T_Q4_K || e.r_min != 3) continue;
      if (e.card.matches(sm86) && e.allowed(sel_def, 4) && e.grade(4) == Precision::Exact && !e.kcheck_compat) {
        found_sm86_pass1 = true;
      }
      if (e.card.matches(sm70)) found_sm70_16816 = true;
      check(!e.allowed(sel_exact, 4) && !e.allowed(sel_repro, 4),
            "A4: tc2_16816 remains excluded in Exact and Reproducible modes");
    }
    check(!found_sm70_16816, "A4: tc2_16816 Q4_K stays invisible on V100 sm_70");
#if defined(CX_ARCH_PACK_AMPERE)
    check(found_sm86_pass1, "A4: Ampere tc2_16816 has Precision::Exact + kcheck_compat=false in Default Pass 1 on sm_86");
#else
    check(!found_sm86_pass1, "A4: non-Ampere build keeps tc2_16816 kcheck_compat only");
#endif
  }
}

// =================================================================================================
// 5. Pillar 5D.1 — VRAM-Aware Graph Buckets & Mixed-K Micro-Cohort Partitioning
// =================================================================================================
void test_pillar5d_buckets_and_cohorts() {
  using namespace vx::spec;

  // Rich continuous-batching buckets (max_slots >= 4 && free_vram > 1 GiB)
  const auto b_rich = build_vram_aware_graph_buckets(128, 16, 4ull * 1024ull * 1024ull * 1024ull, false, false, true);
  const std::vector<int> exp_rich = {1, 2, 4, 5, 8, 12, 16, 24, 32, 40, 64, 96, 128};
  check(b_rich == exp_rich, "5D.1: rich VRAM > 1 GiB selects full C=4/8/16 continuous-batching buckets");

  // Tight 12-16 GB VRAM (free_vram <= 1 GiB) -> compact bucket set
  const auto b_tight = build_vram_aware_graph_buckets(64, 8, 512ull * 1024ull * 1024ull, false, false, false);
  const std::vector<int> exp_tight = {1, 2, 4, 8, 16, 32, 64};
  check(b_tight == exp_tight, "5D.1: tight VRAM <= 1 GiB selects compact bucket set");

  // Heterogeneous prose (B=5/8) + code (B=16) micro-cohort partitioning
  const std::vector<SlotDraftBudget> mixed = {{0, 5}, {1, 16}, {2, 8}, {3, 16}, {4, 5}};
  const auto cohorts = partition_mixed_k_cohorts(mixed, true, 4);
  check(cohorts.size() == 2, "5D.1: mixed prose/code batch splits into exactly 2 micro-cohorts");
  check(cohorts[0].block_b == 8 && cohorts[0].slot_indices == std::vector<int>({0, 2, 4}),
        "5D.1: low-B prose cohort groups {0,2,4} at B=8 preserving order");
  check(cohorts[1].block_b == 16 && cohorts[1].slot_indices == std::vector<int>({1, 3}),
        "5D.1: high-B code cohort groups {1,3} at B=16 preserving order");

  // Homogeneous batch stays 1 unified cohort
  const std::vector<SlotDraftBudget> hom = {{0, 14}, {1, 16}, {2, 15}};
  const auto c_hom = partition_mixed_k_cohorts(hom, true, 4);
  check(c_hom.size() == 1 && c_hom[0].block_b == 16 && c_hom[0].slot_indices.size() == 3,
        "5D.1: homogeneous batch stays 1 cohort");

  // Disabled cohorting -> 1 cohort at max B
  const auto c_off = partition_mixed_k_cohorts(mixed, false, 4);
  check(c_off.size() == 1 && c_off[0].block_b == 16 && c_off[0].slot_indices.size() == 5,
        "5D.1: cohorting disabled keeps single uniform cohort");

  // Codex P0-2: Consensus TP bucket intersection across heterogeneous free-VRAM ranks.
  // Ranks 0..2 have >1 GiB free (rich {...,24,32,40,64,96,128}); rank 3 has <=1 GiB free (compact {...,16,32,64,128}).
  // Intersection MUST reconcile all ranks to the exact common set so n=36 runs R=64 identically on every rank!
  {
    const auto r_rich = build_vram_aware_graph_buckets(128, 16, 4ull * 1024ull * 1024ull * 1024ull, false, false, true);
    const auto r_tight = build_vram_aware_graph_buckets(128, 16, 512ull * 1024ull * 1024ull, false, false, false);
    const std::vector<std::vector<int>> heterog = {r_rich, r_rich, r_rich, r_tight};
    check(!buckets_identical_across_ranks(heterog), "5D.1: raw heterogeneous VRAM buckets differ across ranks");
    const auto consensus = intersect_sorted_buckets(heterog);
    const std::vector<int> exp_consensus = {1, 2, 4, 8, 16, 32, 64, 128};
    check(consensus == exp_consensus, "5D.1: TP bucket intersection reconciles heterogeneous ranks to exact common set");
    const std::vector<std::vector<int>> synced = {consensus, consensus, consensus, consensus};
    check(buckets_identical_across_ranks(synced), "5D.1: reconciled TP buckets are identical across all ranks");
    // Verify n=36 selects R=64 on every rank after reconciliation (never R=40 on rank 0 vs R=64 on rank 3).
    auto pick_bucket = [](const std::vector<int>& b, int n) {
      auto it = std::lower_bound(b.begin(), b.end(), n);
      return (it == b.end()) ? b.back() : *it;
    };
    check(pick_bucket(r_rich, 36) == 40 && pick_bucket(r_tight, 36) == 64,
          "5D.1: unreconciled ranks would diverge at n=36 (40 vs 64)");
    check(pick_bucket(consensus, 36) == 64, "5D.1: reconciled TP consensus selects R=64 uniformly at n=36");
  }
}

// =================================================================================================
// 6. Pillar 5D.2 — KvPagePool Zero-Copy COW Radix Prefix Pages + 2D Block-Table Collapse
// =================================================================================================
void test_pillar5d_kv_cow_and_2d_bt() {
  using namespace vx::gpu;

  // Test both 2D collapsed mode (collapse_2d=true) and 3D mode (collapse_2d=false)
  for (bool collapse_2d : {true, false}) {
    constexpr int32_t kSlots = 4;
    constexpr int32_t kQsa = 10;
    constexpr int32_t kMaxPages = 8;
    constexpr int32_t kUsable = 16;
    constexpr int32_t kSink = 16;
    const size_t expected_elems =
        static_cast<size_t>(kSlots) * static_cast<size_t>(collapse_2d ? 1 : kQsa) * static_cast<size_t>(kMaxPages);

    std::vector<int32_t> host_bt(expected_elems, -1);
    KvPagePool pool;
    pool.init(kSlots, kQsa, kMaxPages, 64, kUsable, kUsable + 1, kSink, false, host_bt.data(), 0, 0, collapse_2d);

    check(pool.bt_layers_stored() == (collapse_2d ? 1 : kQsa), "5D.2: bt_layers_stored matches 2D/3D mode");
    check(pool.bt_total_elems() == expected_elems, "5D.2: 2D collapse shrinks block_table 10x");
    check(pool.collapse_2d_invariant_ok(), "5D.2: initial block_table satisfies 2D invariant");

    // Slot 0 allocates 3 prefix pages (192 tokens)
    int upload_calls = 0;
    int copy_calls = 0;
    pool.ensure_pages(0, 192, 0,
                      [&](int32_t, int32_t) { ++copy_calls; },
                      [&](int) { ++upload_calls; });
    const auto prefix_pages = pool.get_slot_pages(0, 3);
    check(prefix_pages.size() == 3 && copy_calls == 0 && pool.unique_live_page_count() == 3,
          "5D.2: slot 0 allocates 3 unique physical pages with 0 copies");

    // Retain prefix in simulated radix cache (+1 refcount -> 2)
    pool.retain_pages(prefix_pages);
    for (int32_t p : prefix_pages) check(pool.page_refcount(p) == 2, "5D.2: radix retain bumps refcount to 2");

    // Attach shared prefix zero-copy to slots 1 and 2
    pool.attach_shared_prefix_pages(1, prefix_pages, [&](int) { ++upload_calls; });
    pool.attach_shared_prefix_pages(2, prefix_pages, [&](int) { ++upload_calls; });
    check(pool.unique_live_page_count() == 3, "5D.2: shared prefix attach creates ZERO duplicate KV pages");
    check(pool.get_slot_pages(1, 3) == prefix_pages && pool.get_slot_pages(2, 3) == prefix_pages,
          "5D.2: slots 0/1/2 share identical physical prefix page_ids");
    for (int32_t p : prefix_pages) check(pool.page_refcount(p) == 4, "5D.2: refcount == 4 (radix + 3 slots)");
    check(pool.collapse_2d_invariant_ok(), "5D.2: shared prefix attach preserves 2D block_table invariant");

    // Partial-page append / mutation on slot 1 logical page 2 triggers exactly 1 COW clone!
    int32_t copied_dst = -1, copied_src = -1;
    const int32_t orig_p2 = prefix_pages[2];
    const int32_t cow_p2 = pool.ensure_writable_page(
        1, 2,
        [&](int32_t dst, int32_t src) {
          ++copy_calls;
          copied_dst = dst;
          copied_src = src;
        },
        [&](int) { ++upload_calls; });
    check(copy_calls == 1 && cow_p2 != orig_p2 && copied_dst == cow_p2 && copied_src == orig_p2,
          "5D.2: ensure_writable_page performs COW clone when refcount > 1");
    check(pool.page_refcount(orig_p2) == 3 && pool.page_refcount(cow_p2) == 1,
          "5D.2: COW decrements old refcount and gives new page exclusive refcount=1");
    check(pool.get_slot_pages(0, 3)[2] == orig_p2 && pool.get_slot_pages(2, 3)[2] == orig_p2,
          "5D.2: COW on slot 1 leaves sibling slots 0 and 2 untouched");
    check(pool.collapse_2d_invariant_ok(), "5D.2: COW preserves 2D block_table invariant");

    // Second write to slot 1 logical page 2 (already refcount == 1) performs ZERO copies!
    const int32_t same_p2 = pool.ensure_writable_page(
        1, 2,
        [&](int32_t, int32_t) { ++copy_calls; },
        [&](int) { ++upload_calls; });
    check(same_p2 == cow_p2 && copy_calls == 1, "5D.2: exclusively owned page skips COW copy");

    // Rollback safety when upload_bt_fn throws during COW on slot 2 logical page 1
    const int free_before = pool.free_page_count();
    bool threw = false;
    try {
      (void)pool.ensure_writable_page(
          2, 1,
          [&](int32_t, int32_t) {},
          [&](int) { throw std::runtime_error("simulated upload failure"); });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw && pool.free_page_count() == free_before && pool.get_slot_pages(2, 3)[1] == prefix_pages[1] &&
              pool.page_refcount(prefix_pages[1]) == 4,
          "5D.2: failed COW upload rolls back cleanly with zero leaked pages");

    // Release all slots + radix cache -> verify zero leaked pages!
    pool.free_slot(0);
    pool.free_slot(1);
    pool.free_slot(2);
    check(pool.unique_live_page_count() == 3, "5D.2: radix cache still pins 3 prefix pages after slots freed");
    for (int32_t p : prefix_pages) check(pool.page_refcount(p) == 1, "5D.2: radix-only refcount == 1");
    check(pool.page_refcount(cow_p2) == 0, "5D.2: slot 1 COW page reclaimed immediately on free_slot");

    pool.release_pages(prefix_pages);
    check(pool.unique_live_page_count() == 0 && pool.free_page_count() == kUsable,
          "5D.2: full reclamation returns 100% of physical pages with zero leaks");
    check(pool.collapse_2d_invariant_ok(), "5D.2: empty pool satisfies 2D block_table invariant");
  }
}

void test_pillar5b_ram_kv_validity_and_sharing() {
  using namespace vx::spec;

  // RAM offset 0 encodes as ~0 == -1 (< 0); decoding must recover offset 0 with is_ram=true.
  const int64_t enc_ram0 = splitk_kv_encode_off(0, true);
  const int64_t enc_ram256 = splitk_kv_encode_off(256, true);
  const int64_t enc_vram0 = splitk_kv_encode_off(0, false);
  check(enc_ram0 == -1 && enc_ram256 == ~int64_t{256} && enc_vram0 == 0,
        "5B.3: kv_encode_off maps RAM offset 0 to ~0 == -1 and VRAM 0 to 0");

  bool is_ram = false;
  check(splitk_kv_decode_off(enc_ram0, true, is_ram) == 0 && is_ram,
        "5B.3: kv_decode_off recovers RAM offset 0 from -1");
  check(splitk_kv_decode_off(enc_ram256, true, is_ram) == 256 && is_ram,
        "5B.3: kv_decode_off recovers RAM offset 256");
  check(splitk_kv_decode_off(enc_vram0, true, is_ram) == 0 && !is_ram,
        "5B.3: kv_decode_off keeps VRAM offset 0 non-RAM");

  // Shared RAM KV tile (including enc_ram0 == -1) must compare as shared when valid masks match.
  int64_t koff[4][8] = {};
  uint8_t kvalid[4][8] = {};
  uint8_t kpg[4][8] = {};
  for (int rr = 0; rr < 2; ++rr) {
    koff[rr][0] = enc_ram0;
    kvalid[rr][0] = 1u;
    kpg[rr][0] = 2u;
    koff[rr][1] = enc_ram256;
    kvalid[rr][1] = 1u;
    kpg[rr][1] = 2u;
    koff[rr][2] = 0;
    kvalid[rr][2] = 0u;  // inactive tail slot
    kpg[rr][2] = 255u;
  }
  check(splitk_tile_kv_shared_host<4, 8>(2, 3, koff, kvalid),
        "5B.3: identical valid RAM offsets (incl. ~0 == -1) share KV tile");
  check(splitk_tile_kv_shared_host<4, 8>(2, 3, koff, kvalid, kpg),
        "5B.3: identical tree RAM offsets and tiers share KV tile");

  // Validity mismatch MUST break sharing even if koff bits are equal (-1 vs -1).
  koff[1][0] = enc_ram0;
  kvalid[1][0] = 0u;
  check(!splitk_tile_kv_shared_host<4, 8>(2, 3, koff, kvalid),
        "5B.3: valid RAM offset -1 vs invalid slot (-1) does not falsely share KV");

  // Restore validity, change RAM offset -> breaks sharing.
  kvalid[1][0] = 1u;
  koff[1][0] = enc_ram256;
  check(!splitk_tile_kv_shared_host<4, 8>(2, 3, koff, kvalid),
        "5B.3: distinct RAM offsets do not share KV");

  // Restore offset, change tree tier (RAM vs VRAM/scratch) -> breaks sharing.
  koff[1][0] = enc_ram0;
  kpg[1][0] = 1u;
  check(!splitk_tile_kv_shared_host<4, 8>(2, 3, koff, kvalid, kpg),
        "5B.3: differing tree KV tiers break KV sharing");
}

}  // namespace

int main() {
  test_pillar5a_sparse_qsa_union_and_policies();
  test_pillar5b_paged_attn_splitk();
  test_pillar5b_ram_kv_validity_and_sharing();
  test_pillar5b_dcp_topology_and_lse();
  test_pillar5c_skinny_moe_policy_and_parity();
  test_pillar5d_buckets_and_cohorts();
  test_pillar5d_kv_cow_and_2d_bt();

  // Verify Volta sm_70 hardware-proven opt-in ("0") defaults in central public env registry
  int checked_opt_in = 0;
  for (const auto& ev : vx::kPublicEnvVars) {
    if (ev.name == "VX_PF_FA2_SPARSE" || ev.name == "VX_PF_MOE_ZEROSYNC" ||
        ev.name == "VX_PF_GDN_WY2_CH64" || ev.name == "VX_VTQ_FUSED_GU_SWIGLU" ||
        ev.name == "VX_PAGED_SPLITK_FUSED" || ev.name == "VX_FUSED_HEAD_ARGMAX" ||
        ev.name == "VX_VOLTA_VTQ_HC3") {
      check(ev.default_val == "0", "Wave 2 sm_70 opt-in env var default must be '0' in kPublicEnvVars");
      ++checked_opt_in;
    }
  }
  check(checked_opt_in == 7, "Wave 2 sm_70 opt-in env registry check covered all 7 flags");

  {
    using namespace vx::kern;
    check(!hc3::parse_volta_vtq_hc3_env(nullptr) && !hc3::parse_volta_vtq_hc3_env("") &&
              !hc3::parse_volta_vtq_hc3_env("0") && !hc3::parse_volta_vtq_hc3_env("10") &&
              hc3::parse_volta_vtq_hc3_env("1"),
          "VX_VOLTA_VTQ_HC3 strict '1' parser contract");
    const auto automatic = hc3::resolve_volta_vtq_policy(nullptr, nullptr, "");
    const auto disabled = hc3::resolve_volta_vtq_policy("0", "1", "2");
    const auto canonical = hc3::resolve_volta_vtq_policy("on", "0", "1");
    const auto def = hc3::resolve_volta_vtq_policy("1", nullptr, nullptr);
    check(automatic.canonical && !automatic.qp && automatic.direct_gu == 2 && automatic.direct_dn == 2,
          "VTQ unset policy and Direct defaults");
    check(hc3::vtq_prefix_tag(disabled, true) == 0 && !disabled.qp, "Explicit disable");
    check(!canonical.qp && hc3::vtq_prefix_tag(canonical, true) == hc3::vtq_prefix_tag(automatic, false),
          "Canonical-only prefixes ignore unused Direct modes");
    check(hc3::vtq_prefix_tag(def, false) == hc3::vtq_prefix_tag(automatic, false),
          "Blocked QP ignores Direct modes");
    check(hc3::parse_vtq_direct_mode("3") == 0 && hc3::parse_vtq_direct_mode("bad") == 0,
          "Invalid Direct modes fall back to the legacy kernels");
    uint64_t tags[9]{};
    int count = 0;
    for (const char* gu : {"0", "1", "2"}) {
      for (const char* dn : {"0", "1", "2"}) {
        const auto p = hc3::resolve_volta_vtq_policy("1", gu, dn);
        const auto tag = hc3::vtq_prefix_tag(p, true);
        check(tag && tag != 0x5654514843330001ULL && tag != hc3::vtq_prefix_tag(automatic, false),
              "Each QP prefix excludes old unversioned and canonical-only entries");
        for (int j = 0; j < count; ++j) check(tag != tags[j], "Distinct GU and DN pairs");
        tags[count++] = tag;
      }
    }
    check(tags[8] == hc3::vtq_prefix_tag(def, true), "Implicit and explicit Direct defaults agree");
    CardKey sm70{};
    sm70.cc_major = 7;
    sm70.cc_minor = 0;
    sm70.sm_count = 80;
    CardKey sm80 = sm70;
    sm80.cc_major = 8;
    Selection s_def{};
    s_def.mode = Mode::Default;
    check(hc3::volta_vtq_hc3_allowed(sm70, s_def, true), "VTQ HC3 allowed on sm_70 in default mode when opted in");
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_def, false), "VTQ HC3 disabled by default when env is off");
    check(!hc3::volta_vtq_hc3_allowed(sm80, s_def, true), "VTQ HC3 gated off outside sm_70");
    Selection s_lossless = s_def;
    s_lossless.lossless_preset = true;
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_lossless, true), "VTQ HC3 blocked in lossless preset");
    Selection s_ver = s_def;
    s_ver.verify = true;
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_ver, true), "VTQ HC3 blocked in verify runs");
    Selection s_bi = s_def;
    s_bi.require_batch_invariance = true;
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_bi, true), "VTQ HC3 blocked under batch invariance");
    Selection s_repro = s_def;
    s_repro.mode = Mode::Reproducible;
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_repro, true), "VTQ HC3 blocked in reproducible mode");
    Selection s_exact = s_def;
    s_exact.mode = Mode::Exact;
    check(!hc3::volta_vtq_hc3_allowed(sm70, s_exact, true), "VTQ HC3 blocked in exact mode");
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "vx-wave2-policy-fixture: %d checks FAILED\n", g_fail);
    return 1;
  }
  std::printf("vx-wave2-policy-fixture: ALL Wave 2 (Pillar 5A-5D) checks PASSED!\n");
  return 0;
}
