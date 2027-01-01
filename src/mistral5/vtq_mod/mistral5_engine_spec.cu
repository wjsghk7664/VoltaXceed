// Mistral 5 Volta sm_70 engine TU (spec): Speculative MTP/DFlash2/DMTP drafting, 1-Graph fused MtpChain+Verify, commit/rollback, snapshots, replay, and kcheck.
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

namespace vx::mistral5::vtq_mod {


// ---- Native MTP Single-Stream Draft Step ----
void Mistral5Engine::Impl::mtp_draft_batch_impl(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                          bool use_trunk_h, bool want_logits, int top_k,
                          const LogitShapeRow* shapes,
                          std::vector<std::vector<float>>* logits_out,
                          std::vector<TopKRow>* topk_out,
                          std::vector<int32_t>& argmax_out,
                          std::vector<float>* argmax_prob_out) {
  if (req_slots.empty()) return;
  if (remote_pp_active && remote_pp_has_mtp && pp_client) {
    for (int sl : req_slots) {
      if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
        fail_request(sl, "mistral5: invalid slot {}", sl);
      }
      const SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
      if (mp < 0) {
        fail_request(sl, "mistral5: invalid MTP position {} (slot {})", mp, sl);
      }
    }
    std::string err;
    if (!pp_client->mtp_draft_step(req_slots, tokens, use_trunk_h, want_logits, top_k, shapes, V,
                                   logits_out, topk_out, argmax_out, argmax_prob_out, &err)) {
      fail_device(-1, "mistral5: --pp-peer mtp_draft_step failed: {}", err);
    }
    for (int sl : req_slots) {
      SlotMeta& sm = slots[static_cast<size_t>(sl)];
      const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
      sm.mtp_draft_pos = mp + 1;
      if (use_trunk_h) sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    }
    return;
  }
  if (!mtp_mf) return;
  const auto mtp_prof_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  struct VxpMtpScope {
    Impl* self;
    std::chrono::steady_clock::time_point t0;
    ~VxpMtpScope() {
      if (self->vx_profile_on) {
        self->vxp.pending_mtp_draft_us +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      }
    }
  } vxp_mtp_guard{this, mtp_prof_t0};
  const int B = static_cast<int>(req_slots.size());
  std::vector<int32_t> sids(static_cast<size_t>(B));
  std::vector<int32_t> pids(static_cast<size_t>(B));
  int max_kv_len = 1;
  for (int i = 0; i < B; ++i) {
    const int sl = req_slots[static_cast<size_t>(i)];
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: invalid slot {}", sl);
    }
    const SlotMeta& sm = slots[static_cast<size_t>(sl)];
    const int mp = use_trunk_h ? (sm.pos - 1) : sm.mtp_draft_pos;
    if (mp < 0) {
      fail_request(sl, "mistral5: invalid MTP position {} (slot {})", mp, sl);
    }
    sids[static_cast<size_t>(i)] = sl;
    pids[static_cast<size_t>(i)] = mp;
    max_kv_len = std::max(max_kv_len, mp + 1);
  }
  for (int i = 0; i < B; ++i) {
    ensure_kv_pages(sids[static_cast<size_t>(i)], pids[static_cast<size_t>(i)] + 1);
  }
  auto commit_mtp_meta = [&]() {
    for (int i = 0; i < B; ++i) {
      SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
      sm.mtp_draft_pos = pids[static_cast<size_t>(i)] + 1;
      if (use_trunk_h) sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    }
  };

  const int r_s1 = head_beg();
  const int r_end = head_end();
  const int st_id = pp_multi ? ranks[static_cast<size_t>(r_s1)].stage : 1;
  if (mtp_graphs_enabled && B <= kLl8MaxRows && B * K_top <= ranks[static_cast<size_t>(r_s1)].max_cells_cap) {
    const std::vector<int32_t> empty_v;
    run_fast_graph_pass(use_trunk_h ? FastPassKind::MtpTrunk : FastPassKind::MtpSelf,
                        tokens, sids, pids, empty_v, empty_v, empty_v, max_kv_len,
                        want_logits, argmax_out, want_logits ? logits_out : nullptr,
                        want_logits ? 0 : top_k, want_logits ? nullptr : shapes,
                        (!want_logits && top_k > 0) ? topk_out : nullptr,
                        (!want_logits && top_k == 0) ? argmax_prob_out : nullptr);
    commit_mtp_meta();
    return;
  }

  begin_ll8_pass(st_id);

  gather_embeddings_to_gpus(tokens, r_s1, r_end, pp_hybrid || pp_multi);

  const bool det = det_mode();
  const bool proj_tp = ranks[static_cast<size_t>(r_s1)].mtp.proj_tp_sharded && (r_end - r_s1 > 1);
  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    // Gather h_prev per slot into d_h_final scratch
    const float* h_pool = use_trunk_h ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
    for (int i = 0; i < B; ++i) {
      VX_CK(cudaMemcpyAsync(Rk.d_h_final + static_cast<size_t>(i) * D,
                            h_pool + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
    }
    kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                    rms_eps, Rk.d_mtp_cat, B, D, Rk.stream);
    if (proj_tp) {
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                             Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                             B, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      launch_linear(Rk, Rk.mtp.proj, Rk.d_mtp_cat, Rk.d_mtp_x, B, 2 * D, D, false, det);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, B, D, Rk.stream);
    }
  }
  if (proj_tp) {
    if (!try_eager_fused_ar_mtp_copy_norm(r_s1, r_end, st_id, B)) {
      allreduce_ar_buf(static_cast<int64_t>(B) * D, false, st_id);
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_mtp_x, Rk.d_ar_buf, static_cast<size_t>(B) * static_cast<size_t>(D) * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
        kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, B, D, Rk.stream);
      }
    }
  }

  const bool mtp_ar_can_fuse =
      (r_end - r_s1 > 1) && (B <= kLl8MaxRows) && ranks[static_cast<size_t>(r_s1)].mtp.shortcut_moe &&
      ranks[static_cast<size_t>(r_s1)].mtp.moe.sc_norm != nullptr &&
      plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, B, st_id).is_fused();
  run_mqa_dsa(B, max_kv_len, false, -1, 0, 1, 0, true, r_s1, r_end, st_id, /*skip_ar=*/mtp_ar_can_fuse);

  bool mtp_fused_done = false;
  if (mtp_ar_can_fuse) {
    mtp_fused_done = try_eager_fused_ar_mtp_add2_norm(r_s1, r_end, st_id, B);
    if (!mtp_fused_done) {
      allreduce_ar_buf(static_cast<int64_t>(B) * D, false, st_id);
    }
  }
  if (!mtp_fused_done) {
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(B) * D, Rk.stream);
      kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, B, D, Rk.stream);
      if (Rk.mtp.shortcut_moe) {
        kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, B, D, Rk.stream);
      }
    }
  }

  run_latent_moe(B, 0, true, r_s1, r_end, st_id);

  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(B) * D_lat;
    kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(B) * D, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, B, D, Rk.stream);
    for (int i = 0; i < B; ++i) {
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_mtp + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                            Rk.d_h_final + static_cast<size_t>(i) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
    }
  }

  if (use_trunk_h && info.is_dmtp && dflash2_sess) {
    if (B == 1) {
      (void)spec::dflash2::capture_dmtp_hidden(dflash2_sess, sids[0], ranks[0].d_h_final, D, ranks[0].stream);
    } else {
      for (int i = 0; i < B; ++i) {
        (void)spec::dflash2::capture_dmtp_hidden_slot(
            dflash2_sess, sids[static_cast<size_t>(i)],
            ranks[0].d_h_final + static_cast<size_t>(i) * D, D, ranks[0].stream);
      }
    }
  }

  const float* h_ptrs[kMaxWorld] = {};
  for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
  run_lm_head(h_ptrs, B, want_logits, argmax_out, want_logits ? logits_out : nullptr,
              want_logits ? 0 : top_k, want_logits ? nullptr : shapes,
              (!want_logits && top_k > 0) ? topk_out : nullptr,
              (!want_logits && top_k == 0) ? argmax_prob_out : nullptr);
  commit_mtp_meta();
}


void Mistral5Engine::Impl::mtp_draft_batch(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                     bool use_trunk_h, bool want_logits,
                     std::vector<std::vector<float>>& logits_out,
                     std::vector<int32_t>& argmax_out,
                     std::vector<float>* argmax_prob_out) {
  mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, want_logits, 0, nullptr,
                       want_logits ? &logits_out : nullptr, nullptr, argmax_out, argmax_prob_out);
}


void Mistral5Engine::Impl::mtp_draft_batch_shaped(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                            bool use_trunk_h, int top_k,
                            const std::vector<LogitShapeRow>& shapes,
                            std::vector<TopKRow>& topk_out,
                            std::vector<int32_t>& argmax_out,
                            std::vector<float>* argmax_prob_out) {
  const LogitShapeRow* sp = (shapes.size() == req_slots.size()) ? shapes.data() : nullptr;
  mtp_draft_batch_impl(req_slots, tokens, use_trunk_h, false, top_k, sp,
                       nullptr, top_k > 0 ? &topk_out : nullptr, argmax_out, argmax_prob_out);
}


// ---- 1-Graph GPU-Fused K-Step Greedy MTP Drafting (ZERO inter-step CPU sync/H2D!) ----
bool Mistral5Engine::Impl::mtp_draft_chain_greedy(int sl, int32_t root_token, int depth,
                            std::vector<int32_t>& draft_toks_out,
                            std::vector<float>* draft_probs_out) {
  auto fail_fused = [&]() -> bool {
    st.fused_fallbacks += 1;
    return false;
  };
  if (remote_pp_active && !remote_pp_is_head) {
    if (!remote_pp_has_mtp || !pp_client) return fail_fused();
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return fail_fused();
    static const bool pp_tim = [] {
      const char* s = std::getenv("VX_M5_PP_TIMING");
      return s && *s && std::atoi(s) != 0;
    }();
    const auto td0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool ok_fused = false;
    std::string err;
    if (!pp_client->mtp_draft_chain_greedy(sl, root_token, depth, draft_toks_out, draft_probs_out, &ok_fused, &err)) {
      fail_device(-1, "mistral5: --pp-peer mtp_draft_chain_greedy failed: {}", err);
    }
    if (pp_tim) {
      std::fprintf(stderr, "[pp-tim] draft_greedy(d=%d,ok=%d)=%.2fms\n", depth, ok_fused ? 1 : 0, ms_since(td0));
    }
    if (!ok_fused) return fail_fused();
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    sm.mtp_draft_pos = (sm.pos - 1) + depth;
    sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    st.fused_draft_calls += 1;
    return true;
  }
  if (!can_fused_mtp_draft()) return fail_fused();
  if (depth < 1 || depth > kLl8MaxRows - 1) return fail_fused();
  if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return fail_fused();
  SlotMeta& sm = slots[static_cast<size_t>(sl)];
  const int mp0 = sm.pos - 1;
  if (mp0 < 0 || mp0 + depth >= cfg.max_context) return fail_fused();
  ensure_kv_pages(sl, mp0 + depth);
  const bool need_sparse = (mp0 + depth > idx_topk);
  if (need_sparse && mp0 < idx_topk) return fail_fused();  // Single boundary step falls back to host loop.

  const int r_s1 = head_beg();
  const int r_end = head_end();
  static const bool pp_tim = [] {
    const char* s = std::getenv("VX_M5_PP_TIMING");
    return s && *s && std::atoi(s) != 0;
  }();
  const auto td_loc0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const auto mtp_prof_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (need_sparse) {
    for (int r = r_s1; r < r_end; ++r) ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
  }
  bool& eager_pend = stage_ll8_eager_pending_ref(ranks[static_cast<size_t>(r_s1)].stage);
  if (eager_pend) {
    for (int r = r_s1; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    eager_pend = false;
  }

  const int want_probs_k = (draft_probs_out != nullptr) ? 1 : 0;
  const GraphKey key{static_cast<int>(FastPassKind::MtpChain), depth, 0, need_sparse ? 1 : 0, 0, 0, want_probs_k, 0};
  const GraphEntry& entry = capture_or_get_graph(key, r_s1, r_end, [&](int r, RankCtx&) {
    enqueue_fast_pass_rank(r, FastPassKind::MtpChain, depth, 0, need_sparse, false, false, want_probs_k);
  });

  const bool use_gpu_root_emb = gpu_emb_ready && (ranks[static_cast<size_t>(r_s1)].d_tok_embd != nullptr) &&
                                (ranks[static_cast<size_t>(r_s1)].d_mtp_root_tok != nullptr) &&
                                (h_mtp_root_tok_pinned != nullptr);
  if (use_gpu_root_emb) {
    h_mtp_root_tok_pinned[0] = (root_token >= 0 && root_token < V) ? root_token : 0;
  } else {
    gather_embeddings_to_gpus({root_token}, r_s1, r_end, pp_hybrid || pp_multi);
  }
  h_meta_pinned[0] = sl;
  h_mtp_pos_pinned[0] = mp0;
  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (use_gpu_root_emb) {
      VX_CK(cudaMemcpyAsync(Rk.d_mtp_root_tok, h_mtp_root_tok_pinned, sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, h_meta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_pos_ids, h_mtp_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
  }
  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    Rk.emb_inflight = false;
  }
  emb_inflight = false;
  if (vx_profile_on) {
    vxp.pending_mtp_draft_us +=
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - mtp_prof_t0).count();
  }
  sm.mtp_draft_pos = mp0 + depth;
  sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
  st.expert_cells += static_cast<uint64_t>(depth) * K_top;
  st.fused_draft_calls += 1;

  draft_toks_out.resize(static_cast<size_t>(depth));
  for (int s = 0; s < depth; ++s) draft_toks_out[static_cast<size_t>(s)] = ranks[static_cast<size_t>(r_s1)].h_mtp_chain_toks[s];
  if (draft_probs_out) {
    draft_probs_out->resize(static_cast<size_t>(depth));
    for (int s = 0; s < depth; ++s) (*draft_probs_out)[static_cast<size_t>(s)] = ranks[static_cast<size_t>(r_s1)].h_mtp_chain_probs[s];
  }
  if (pp_tim) {
    std::fprintf(stderr, "[pp-tim] draft_local(d=%d,q4h=%d)=%.2fms\n",
                 depth, draft_q4_head_ready ? 1 : 0, ms_since(td_loc0));
  }
  return true;
}


// ---- Wave 6A Rank #2: 1-Graph GPU-Fused K-Step Sampled (T>0) MTP Drafting (100% Lossless via exact Top-128 Dist!) ----
bool Mistral5Engine::Impl::mtp_draft_chain_sampled(int sl, int32_t root_token, int depth,
                             int32_t root_pos, uint64_t seed,
                             float temperature, int top_k, float top_p, float min_p,
                             std::vector<int32_t>& draft_toks_out,
                             std::vector<std::vector<int32_t>>& dist_toks_out,
                             std::vector<std::vector<double>>& dist_probs_out) {
  auto fail_fused = [&]() -> bool {
    st.fused_fallbacks += 1;
    return false;
  };
  if (remote_pp_active && !remote_pp_is_head) {
    if (!remote_pp_has_mtp || !pp_client) return fail_fused();
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return fail_fused();
    bool ok_fused = false;
    std::string err;
    if (!pp_client->mtp_draft_chain_sampled(sl, root_token, depth, root_pos, seed,
                                            temperature, top_k, top_p, min_p,
                                            draft_toks_out, dist_toks_out, dist_probs_out,
                                            &ok_fused, &err)) {
      fail_device(-1, "mistral5: --pp-peer mtp_draft_chain_sampled failed: {}", err);
    }
    if (!ok_fused) return fail_fused();
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    sm.mtp_draft_pos = (sm.pos - 1) + depth;
    sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    st.fused_draft_calls += 1;
    return true;
  }
  if (!can_fused_mtp_draft()) return fail_fused();
  if (depth < 1 || depth > std::min(8, kLl8MaxRows - 1)) return fail_fused();
  if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) return fail_fused();
  if (!(temperature > 0.0f) || !std::isfinite(temperature)) return fail_fused();

  const int r_s1 = head_beg();
  const int r_end = head_end();
  static const bool pp_tim = [] {
    const char* s = std::getenv("VX_M5_PP_TIMING");
    return s && *s && std::atoi(s) != 0;
  }();
  const auto td_loc0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const RankCtx& RL = ranks[static_cast<size_t>(r_s1)];
  if (!RL.d_tok_embd || !RL.d_mtp_root_tok || !RL.d_mtp_sampled_root_pos || !RL.d_mtp_sampled_seed || !RL.d_mtp_sampled_params ||
      !RL.d_mtp_sampled_n || !RL.d_mtp_sampled_toks || !RL.d_mtp_sampled_probs ||
      !RL.h_mtp_sampled_n || !RL.h_mtp_sampled_toks || !RL.h_mtp_sampled_probs ||
      !RL.d_topk_inv_t || !RL.d_topk_stats || !h_mtp_root_tok_pinned || !h_topk_inv_t_pinned) {
    return fail_fused();
  }
  SlotMeta& sm = slots[static_cast<size_t>(sl)];
  const int mp0 = sm.pos - 1;
  if (mp0 < 0 || mp0 + depth >= cfg.max_context) return fail_fused();
  ensure_kv_pages(sl, mp0 + depth);
  const bool need_sparse = (mp0 + depth > idx_topk);
  if (need_sparse && mp0 < idx_topk) return fail_fused();

  const auto mtp_prof_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (need_sparse) {
    for (int r = r_s1; r < r_end; ++r) ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
  }
  bool& eager_pend = stage_ll8_eager_pending_ref(ranks[static_cast<size_t>(r_s1)].stage);
  if (eager_pend) {
    for (int r = r_s1; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    eager_pend = false;
  }

  const GraphKey key{static_cast<int>(FastPassKind::MtpChainSampled), depth, 0, need_sparse ? 1 : 0, 0, 0, 0, 1};
  const GraphEntry& entry = capture_or_get_graph(key, r_s1, r_end, [&](int r, RankCtx&) {
    enqueue_fast_pass_rank(r, FastPassKind::MtpChainSampled, depth, 0, need_sparse, false, false, 0, true);
  });

  const float inv_t = 1.0f / temperature;
  // Stage all scalar params inside pinned h_meta_pinned (capacity 5*kLl8MaxRows = 80 int32s) so every H2D is 100% async pinned!
  const float h_sp[4] = {inv_t, static_cast<float>(top_k), top_p, min_p};
  h_meta_pinned[0] = sl;
  std::memcpy(h_meta_pinned + 16, &seed, sizeof(uint64_t));   // 64B offset (8B aligned)
  h_meta_pinned[18] = root_pos;                                // 72B offset (4B aligned)
  std::memcpy(h_meta_pinned + 20, h_sp, sizeof(h_sp));         // 80B offset (16B aligned)
  h_mtp_pos_pinned[0] = mp0;
  h_mtp_root_tok_pinned[0] = (root_token >= 0 && root_token < V) ? root_token : 0;
  h_topk_inv_t_pinned[0] = inv_t;

  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_root_tok, h_mtp_root_tok_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, h_meta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_pos_ids, h_mtp_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_topk_inv_t, h_topk_inv_t_pinned, sizeof(float), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_sampled_seed, h_meta_pinned + 16, sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_sampled_root_pos, h_meta_pinned + 18, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_mtp_sampled_params, h_meta_pinned + 20, sizeof(h_sp), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
  }
  for (int r = r_s1; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    Rk.emb_inflight = false;
  }
  emb_inflight = false;
  if (vx_profile_on) {
    vxp.pending_mtp_draft_us +=
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - mtp_prof_t0).count();
  }
  sm.mtp_draft_pos = mp0 + depth;
  sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
  st.expert_cells += static_cast<uint64_t>(depth) * K_top;
  st.fused_draft_calls += 1;

  draft_toks_out.resize(static_cast<size_t>(depth));
  dist_toks_out.resize(static_cast<size_t>(depth));
  dist_probs_out.resize(static_cast<size_t>(depth));
  for (int s = 0; s < depth; ++s) {
    draft_toks_out[static_cast<size_t>(s)] = RL.h_mtp_chain_toks[s];
    const int n_s = std::clamp(RL.h_mtp_sampled_n[s], 1, 128);
    dist_toks_out[static_cast<size_t>(s)].assign(
        RL.h_mtp_sampled_toks + static_cast<size_t>(s) * 128ULL,
        RL.h_mtp_sampled_toks + static_cast<size_t>(s) * 128ULL + static_cast<size_t>(n_s));
    dist_probs_out[static_cast<size_t>(s)].assign(
        RL.h_mtp_sampled_probs + static_cast<size_t>(s) * 128ULL,
        RL.h_mtp_sampled_probs + static_cast<size_t>(s) * 128ULL + static_cast<size_t>(n_s));
  }
  return true;
}


// ---- 1-Graph GPU-Fused K-Step Greedy MTP + Target Verify (B = 1..4 slots, LITERALLY 1 CPU sync per round!) ----
bool Mistral5Engine::Impl::mtp_chain_and_verify_greedy_batch(const std::vector<int>& req_slots,
                                       const std::vector<int32_t>& root_tokens,
                                       int depth, int verify_top_k,
                                       std::vector<std::vector<int32_t>>& draft_toks_out,
                                       std::vector<ChainVerifyOut>& vout) {
  auto fail_fused = [&]() -> bool {
    st.fused_fallbacks += 1;
    return false;
  };
  if (!can_fused_mtp_verify() || req_slots.empty() || req_slots.size() != root_tokens.size()) {
    return fail_fused();
  }
  const int r_s1 = s1_beg();
  const int r_tp_end = tp_end();
  int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(r_s1)].max_cells_cap);
  for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
    min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
  }
  const int max_ver_ch = ranks[static_cast<size_t>(r_s1)].max_ver_chains;
  const int max_fused_rows = std::min({kLl8MaxRows, ranks[static_cast<size_t>(r_s1)].logits_rows_cap, ranks[0].buf_rows});

  std::vector<int> slot_positions(static_cast<size_t>(cfg.max_requests), 0);
  std::vector<uint8_t> slot_active(static_cast<size_t>(cfg.max_requests), 0);
  for (int s = 0; s < cfg.max_requests; ++s) {
    slot_positions[static_cast<size_t>(s)] = slots[static_cast<size_t>(s)].pos;
    slot_active[static_cast<size_t>(s)] = slots[static_cast<size_t>(s)].active ? 1u : 0u;
  }
  const M5FusedVerifyPlan plan = plan_m5_fused_verify_batch(
      req_slots, slot_positions, slot_active, depth, verify_top_k,
      max_fused_rows, max_verify_chain, max_ver_ch, min_cells_cap,
      K_top, kMaxGpuTopK, cfg.max_context, idx_topk, pp_hybrid);
  if (!plan.eligible) return fail_fused();

  const int B = plan.batch_size;
  const int chain_len = plan.chain_len;
  const int R_ver = plan.total_rows;
  const bool need_sparse = plan.need_sparse;
  const auto t0 = std::chrono::steady_clock::now();

  for (int b = 0; b < B; ++b) {
    const int sl = req_slots[static_cast<size_t>(b)];
    ensure_kv_pages(sl, slots[static_cast<size_t>(sl)].pos + chain_len);
  }

  if (need_sparse) {
    for (int r = 0; r < r_tp_end; ++r) {
      if (ranks[static_cast<size_t>(r)].n_mqa_local > 0 || (ranks[static_cast<size_t>(r)].owns_head_and_mtp && mtp_mf)) {
        ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
      }
    }
  }
  if (ll8_eager_pending) {
    for (int r = r_s1; r < r_tp_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    ll8_eager_pending = false;
  }

  auto ensure_graph_range = [&](const GraphKey& key, int c_beg, int c_end, FastPassKind gkind, int gR,
                                int gn_ch, bool gwant_lg, int gtop_k) -> const GraphEntry& {
    return capture_or_get_graph(key, c_beg, c_end, [&](int r, RankCtx&) {
      enqueue_fast_pass_rank(r, gkind, gR, gn_ch, need_sparse, gwant_lg, false, gtop_k);
    });
  };

  const bool want_topk = (verify_top_k > 0);
  const GraphEntry* entry_mtp = nullptr;
  if (pp_hybrid) {
    const GraphKey key_a{static_cast<int>(FastPassKind::MtpChain), depth, 0, need_sparse ? 1 : 0, 1, 0, 0, 0};
    entry_mtp = &ensure_graph_range(key_a, r_s1, W, FastPassKind::MtpChain, depth, 0, true, 0);
  }
  const GraphKey key{static_cast<int>(FastPassKind::MtpChainVerify), R_ver, B,
                     need_sparse ? 1 : 0, want_topk ? 1 : 0, 0, want_topk ? verify_top_k : 0, 0};
  const GraphEntry& entry = ensure_graph_range(key, 0, W, FastPassKind::MtpChainVerify, R_ver,
                                               B, want_topk, want_topk ? verify_top_k : 0);

  // Upload ONLY B root embeddings (B * 12 KB) + tiny metadata (TP ranks ONLY; ep_aux uses Direct-PUSH ring)!
  for (int r = 0; r < r_tp_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (Rk.emb_inflight) {
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaEventSynchronize(Rk.emb_done));
      Rk.emb_inflight = false;
    }
  }
  emb_inflight = false;
  for (int b = 0; b < B; ++b) {
    int32_t rt = (root_tokens[static_cast<size_t>(b)] >= 0 && root_tokens[static_cast<size_t>(b)] < V)
                     ? root_tokens[static_cast<size_t>(b)]
                     : 0;
    const uint8_t* row_p = h_tok_embd + static_cast<size_t>(rt) * static_cast<size_t>(tok_embd_row_bytes);
    float* dst = h_emb_pinned + static_cast<size_t>(b) * D;
    if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
    } else {
      quant::dequant_row(tok_embd_type, row_p, dst, D);
    }
  }

  int32_t* hm_sids = h_meta_pinned;
  int32_t* hm_pids = h_meta_pinned + kLl8MaxRows;
  int32_t* hm_csl = h_meta_pinned + 2 * kLl8MaxRows;
  int32_t* hm_cof = h_meta_pinned + 3 * kLl8MaxRows;
  int32_t* hm_cln = h_meta_pinned + 4 * kLl8MaxRows;
  for (int b = 0; b < B; ++b) {
    const int sl = req_slots[static_cast<size_t>(b)];
    const int old_pos = slots[static_cast<size_t>(sl)].pos;
    const int off = b * chain_len;
    for (int t = 0; t < chain_len; ++t) {
      hm_sids[off + t] = sl;
      hm_pids[off + t] = old_pos + t;
    }
    hm_csl[b] = sl;
    hm_cof[b] = off;
    hm_cln[b] = chain_len;
    h_mtp_pos_pinned[b] = old_pos - 1;
  }

  const size_t emb_b_bytes = static_cast<size_t>(B) * static_cast<size_t>(D) * sizeof(float);
  for (int r = 0; r < r_tp_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_emb, h_emb_pinned, emb_b_bytes, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
    Rk.emb_inflight = true;
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, hm_sids, static_cast<size_t>(R_ver) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, hm_pids, static_cast<size_t>(R_ver) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, hm_csl, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, hm_cof, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, hm_cln, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    if (!pp_hybrid || Rk.owns_head_and_mtp) {
      VX_CK(cudaMemcpyAsync(Rk.d_mtp_pos_ids, h_mtp_pos_pinned, static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
  }

  if (pp_hybrid) {
    // Zero-sync 1+4 PP-Hybrid round (B == 1): Stage 1 MtpChain -> P2P emb -> Stage 0 Verify -> P2P -> Stage 1 Verify!
    for (int r = r_s1; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry_mtp->exec[r], Rk.stream));
    }
    RankCtx& R0 = ranks[0];
    RankCtx& R1 = ranks[1];
    VX_CK(cudaSetDevice(R1.dev));
    VX_CK(cudaEventRecord(R1.pp_s1_mtp_done, R1.stream));

    VX_CK(cudaSetDevice(R0.dev));
    VX_CK(cudaStreamWaitEvent(R0.stream, R1.pp_s1_mtp_done, 0));
    VX_CK(cudaMemcpyPeerAsync(R0.d_emb + static_cast<size_t>(D), R0.dev,
                              R1.d_emb_ver + static_cast<size_t>(D), R1.dev,
                              static_cast<size_t>(depth) * static_cast<size_t>(D) * sizeof(float), R0.stream));
    VX_CK(cudaGraphLaunch(entry.exec[0], R0.stream));
    handoff_s0_to_s1_direct(R_ver);
    for (int r = r_s1; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
  } else {
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
  }

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    Rk.emb_inflight = false;
  }
  emb_inflight = false;
  last_logits_r0 = 0;
  last_logits_r1 = 0;

  last_ver_slots.assign(req_slots.begin(), req_slots.end());
  last_ver_offs.resize(static_cast<size_t>(B));
  last_ver_lens.assign(static_cast<size_t>(B), chain_len);
  draft_toks_out.resize(static_cast<size_t>(B));
  for (int b = 0; b < B; ++b) {
    const int sl = req_slots[static_cast<size_t>(b)];
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    last_ver_offs[static_cast<size_t>(b)] = b * chain_len;
    sm.mtp_draft_pos = (sm.pos - 1) + depth;
    sm.mtp_kv_pos = std::max(sm.mtp_kv_pos, sm.pos);
    draft_toks_out[static_cast<size_t>(b)].resize(static_cast<size_t>(depth));
    for (int s = 0; s < depth; ++s) {
      draft_toks_out[static_cast<size_t>(b)][static_cast<size_t>(s)] =
          ranks[static_cast<size_t>(r_s1)].h_mtp_chain_toks[b * depth + s];
    }
  }

  vout.clear();
  vout.resize(static_cast<size_t>(B));
  if (want_topk) {
    std::vector<TopKRow> all_tk(static_cast<size_t>(R_ver));
    std::vector<int32_t> all_am(static_cast<size_t>(R_ver), -1);
    merge_global_topk_rows(R_ver, verify_top_k, verify_top_k, 0, all_tk, all_am);
    for (int b = 0; b < B; ++b) {
      const int off = b * chain_len;
      vout[static_cast<size_t>(b)].argmax.assign(all_am.begin() + off, all_am.begin() + off + chain_len);
      vout[static_cast<size_t>(b)].topk.resize(static_cast<size_t>(chain_len));
      for (int t = 0; t < chain_len; ++t) {
        vout[static_cast<size_t>(b)].topk[static_cast<size_t>(t)] = std::move(all_tk[static_cast<size_t>(off + t)]);
      }
    }
  } else {
    for (int b = 0; b < B; ++b) {
      const int off = b * chain_len;
      vout[static_cast<size_t>(b)].argmax.assign(static_cast<size_t>(chain_len), -1);
      for (int t = 0; t < chain_len; ++t) {
        const int i = off + t;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = r_s1; r < r_tp_end; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        vout[static_cast<size_t>(b)].argmax[static_cast<size_t>(t)] = (best_id < V) ? best_id : -1;
      }
    }
  }

  const double tot_ms = ms_since(t0);
  st.expert_cells += static_cast<uint64_t>(B * depth + R_ver * n_moe) * K_top;
  st.decode_windows += 1;
  st.mtp_windows += 1;
  st.fused_verify_calls += 1;
  st.fused_verify_chains += static_cast<uint64_t>(B);
  st.decode_ms += tot_ms;
  return true;
}


bool Mistral5Engine::Impl::mtp_chain_and_verify_greedy(int sl, int32_t root_token, int depth, int verify_top_k,
                                 std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout) {
  std::vector<std::vector<int32_t>> batch_toks;
  std::vector<ChainVerifyOut> batch_vout;
  if (!mtp_chain_and_verify_greedy_batch({sl}, {root_token}, depth, verify_top_k, batch_toks, batch_vout)) {
    return false;
  }
  draft_toks_out = std::move(batch_toks[0]);
  vout = std::move(batch_vout[0]);
  return true;
}


// ---- Batched Target Verification of Speculative Chains (Without Mutating Live GDP State!) ----
void Mistral5Engine::Impl::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  out.clear();
  if (chains.empty()) return;
  if (!mtp_mf && !remote_pp_has_mtp && !d2_active) fail("mistral5: verify_chains called without drafter loaded");
  const auto t0 = std::chrono::steady_clock::now();

  const int n_ch = static_cast<int>(chains.size());
  const int max_ch = (remote_pp_active && remote_pp_max_ver_chains > 0)
                         ? std::min(ranks[0].max_ver_chains, remote_pp_max_ver_chains)
                         : ranks[0].max_ver_chains;
  if (n_ch > max_ch) {
    fail("mistral5: verify_chains count {} exceeds max_ver_chains {}", n_ch, max_ch);
  }

  std::vector<int32_t> tokens, sids, pids, ch_slots, ch_offs, ch_lens;
  std::vector<LogitShapeRow> all_shapes;
  bool any_logits = false;
  bool any_shape = false;
  int max_topk = 0;
  for (int ci = 0; ci < n_ch; ++ci) {
    const auto& ch = chains[static_cast<size_t>(ci)];
    const int sl = ch.slot;
    const int cl = static_cast<int>(ch.tokens.size());
    if (cl < 1 || cl > max_verify_chain) fail_request(sl, "mistral5: invalid verify chain len {}", cl);
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: invalid slot {}", sl);
    }
    if (slots[static_cast<size_t>(sl)].pos + cl > cfg.max_context) {
      fail_request(sl, "mistral5: verify chain exceeds max_context");
    }
    ensure_kv_pages(sl, slots[static_cast<size_t>(sl)].pos + cl);
    ch_slots.push_back(sl);
    ch_offs.push_back(static_cast<int32_t>(tokens.size()));
    ch_lens.push_back(cl);
    for (int t = 0; t < cl; ++t) {
      tokens.push_back(ch.tokens[static_cast<size_t>(t)]);
      sids.push_back(sl);
      pids.push_back(slots[static_cast<size_t>(sl)].pos + t);
      if (static_cast<int>(ch.shapes.size()) == cl) {
        const auto& sh = ch.shapes[static_cast<size_t>(t)];
        if (sh.has_mask() || sh.has_penalties() || sh.has_temperature()) any_shape = true;
        all_shapes.push_back(sh);
      } else {
        all_shapes.emplace_back();
      }
    }
    if (ch.want_logits) any_logits = true;
    if (ch.top_k > 0) max_topk = std::max(max_topk, ch.top_k);
  }

  const int max_vr = (remote_pp_active && remote_pp_max_ver_rows > 0)
                         ? std::min(ranks[0].max_ver_rows, remote_pp_max_ver_rows)
                         : ranks[0].max_ver_rows;
  if (static_cast<int>(tokens.size()) > max_vr) {
    fail("mistral5: verify_chains total rows {} exceeds max_ver_rows {}", tokens.size(), max_vr);
  }

  last_ver_slots = ch_slots;
  last_ver_offs = ch_offs;
  last_ver_lens = ch_lens;

  const int R = static_cast<int>(tokens.size());
  if (R > ranks[0].buf_rows) fail("mistral5: verify_chains rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
  const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
  const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? all_shapes.data() : nullptr;

  if (pp_multi) {
    static const bool pp_tim = [] {
      const char* s = std::getenv("VX_M5_PP_TIMING");
      return s && *s && std::atoi(s) != 0;
    }();
    int max_kv_len = 1;
    for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
    double t_rem_head = 0.0;
    if (remote_pp_is_head) {
      const auto trh0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const uint64_t pp_bytes32 = static_cast<uint64_t>(pp_buf_rows) * 3ULL * static_cast<uint64_t>(D) * sizeof(float);
      uint64_t rx_bytes = 0ULL;
      bool rx_f16 = true;
      std::string err;
      if (!pp_client->head_verify_chains(pending_head_commits, tokens, pids, ch_slots, ch_offs, ch_lens,
                                         h_tail_rx[0], pp_bytes32, &rx_bytes, &rx_f16, &err)) {
        fail_device(-1, "mistral5: --pp-peer head_verify_chains failed: {}", err);
      }
      pending_head_commits.clear();
      if (pp_tim) t_rem_head = ms_since(trh0);
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, ch_slots.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, ch_offs.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, ch_lens.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      }
      const PpStageDesc& s0 = *stages[0];
      const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
      const size_t bytes32 = static_cast<size_t>(n_el) * sizeof(float);
      const size_t bytes16 = static_cast<size_t>(n_el) * sizeof(__half);
      RankCtx& Lead = ranks[static_cast<size_t>(s0.r_beg)];
      if (rx_f16) {
        if (s0.s_world == 1 || s0.p2p_all) {
          VX_CK(cudaSetDevice(Lead.dev));
          VX_CK(cudaMemcpyAsync(Lead.d_pp_f16[0], h_tail_rx[0], bytes16, cudaMemcpyHostToDevice, Lead.stream));
          kern::launch_m5_f16_to_f32(Lead.d_pp_f16[0], Lead.d_streams, n_el, Lead.stream);
          VX_CK(cudaEventRecord(Lead.pp_s1_read_done[0], Lead.stream));
          for (int r = s0.r_beg + 1; r < s0.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Lead.pp_s1_read_done[0], 0));
            VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, Lead.d_streams, Lead.dev, bytes32, Rk.stream));
          }
        } else {
          for (int r = s0.r_beg; r < s0.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaMemcpyAsync(Rk.d_pp_f16[0], h_tail_rx[0], bytes16, cudaMemcpyHostToDevice, Rk.stream));
            kern::launch_m5_f16_to_f32(Rk.d_pp_f16[0], Rk.d_streams, n_el, Rk.stream);
          }
        }
      } else {
        if (s0.s_world == 1 || s0.p2p_all) {
          VX_CK(cudaSetDevice(Lead.dev));
          VX_CK(cudaMemcpyAsync(Lead.d_streams, h_tail_rx[0], bytes32, cudaMemcpyHostToDevice, Lead.stream));
          VX_CK(cudaEventRecord(Lead.pp_s1_read_done[0], Lead.stream));
          for (int r = s0.r_beg + 1; r < s0.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Lead.pp_s1_read_done[0], 0));
            VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, Lead.d_streams, Lead.dev, bytes32, Rk.stream));
          }
        } else {
          for (int r = s0.r_beg; r < s0.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaMemcpyAsync(Rk.d_streams, h_tail_rx[0], bytes32, cudaMemcpyHostToDevice, Rk.stream));
          }
        }
      }
    } else {
      gather_embeddings_to_gpus(tokens, stages[0]->r_beg, stages[0]->r_end, false);
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, ch_slots.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, ch_offs.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, ch_lens.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        if (Rk.stage == 0) kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
      }
    }

    double t_st_ms[8] = {};
    int st_gr[8] = {};
    for (size_t s = 0; s < stages.size(); ++s) {
      const int sid = static_cast<int>(s);
      const auto ts0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const bool used_g = run_pp_stage_graph_body(sid, RunMode::Verify, R, max_kv_len, n_ch);
      if (!used_g) {
        begin_ll8_pass(sid);
        run_trunk_stage_body(sid, RunMode::Verify, R, max_kv_len, n_ch, -1, 0);
      }
      if (pp_tim && s < 8u) {
        RankCtx& L = ranks[static_cast<size_t>(stages[s]->tx_rank())];
        VX_CK(cudaSetDevice(L.dev));
        VX_CK(cudaStreamSynchronize(L.stream));
        t_st_ms[s] = ms_since(ts0);
        st_gr[s] = used_g ? 1 : 0;
      }
      if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
    }

    if (remote_pp_active && !remote_pp_is_head) {
      const auto td2h0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      RankCtx& Lead = ranks[static_cast<size_t>(stages.back()->tx_rank())];
      VX_CK(cudaSetDevice(Lead.dev));
      const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
      bool use_f16 = !det_mode() && !pp_force_fp32_wire;
      const void* s_ptr = nullptr;
      uint64_t s_bytes = 0ULL;
      if (use_f16) {
        VX_CK(cudaMemsetAsync(Lead.d_pp_ovf[0], 0, sizeof(uint32_t), Lead.stream));
        kern::launch_m5_f32_to_f16_checked(Lead.d_streams, Lead.d_pp_f16[0], Lead.d_pp_ovf[0], n_el, Lead.stream);
        VX_CK(cudaMemcpyAsync(h_pp_tx_f16[0], Lead.d_pp_f16[0], static_cast<size_t>(n_el) * sizeof(__half),
                              cudaMemcpyDeviceToHost, Lead.stream));
        VX_CK(cudaMemcpyAsync(h_pp_tx_ovf[0], Lead.d_pp_ovf[0], sizeof(uint32_t), cudaMemcpyDeviceToHost, Lead.stream));
        VX_CK(cudaStreamSynchronize(Lead.stream));
        if (*h_pp_tx_ovf[0] != 0u) {
          use_f16 = false;
          VX_CK(cudaMemcpy(h_pp_tx_f32[0], Lead.d_streams, static_cast<size_t>(n_el) * sizeof(float), cudaMemcpyDeviceToHost));
        }
      } else {
        VX_CK(cudaMemcpyAsync(h_pp_tx_f32[0], Lead.d_streams, static_cast<size_t>(n_el) * sizeof(float),
                              cudaMemcpyDeviceToHost, Lead.stream));
        VX_CK(cudaStreamSynchronize(Lead.stream));
      }
      const double t_d2h = pp_tim ? ms_since(td2h0) : 0.0;
      if (use_f16) {
        s_ptr = h_pp_tx_f16[0];
        s_bytes = static_cast<uint64_t>(n_el) * sizeof(__half);
      } else {
        s_ptr = h_pp_tx_f32[0];
        s_bytes = static_cast<uint64_t>(n_el) * sizeof(float);
      }
      const auto trpc0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      std::string err;
      if (!pp_client->verify_chains(chains, pids, ch_slots, ch_offs, ch_lens,
                                    s_ptr, s_bytes, use_f16, V, out, &err)) {
        fail_device(-1, "mistral5: --pp-peer verify_chains failed: {}", err);
      }
      if (pp_tim) {
        const double t_rpc = ms_since(trpc0);
        std::fprintf(stderr, "[pp-tim] verify(R=%d): S0(g=%d)=%.2fms S1(g=%d)=%.2fms d2h=%.2fms remote_rpc=%.2fms tot=%.2fms\n",
                     R, st_gr[0], t_st_ms[0], st_gr[1], t_st_ms[1], t_d2h, t_rpc, ms_since(t0));
      }
    } else {
      const int hb = head_beg();
      const int he = head_end();
      for (int r = hb; r < he; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      }
      std::vector<int32_t> all_am;
      std::vector<std::vector<float>> all_lg;
      std::vector<TopKRow> all_tk;
      const float* h_ptrs[kMaxWorld] = {};
      for (int r = hb; r < he; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      const auto tlm0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
                  eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
      if (pp_tim) {
        std::fprintf(stderr, "[pp-tim] verify(R=%d,q4h=%d,rh=%d): rem_head=%.2fms S0(g=%d)=%.2fms S1(g=%d)=%.2fms lm_head=%.2fms tot=%.2fms\n",
                     R, draft_q4_head_ready ? 1 : 0, remote_pp_is_head ? 1 : 0, t_rem_head,
                     st_gr[0], t_st_ms[0], st_gr[1], t_st_ms[1], ms_since(tlm0), ms_since(t0));
      }
      out.resize(static_cast<size_t>(n_ch));
      for (int ci = 0; ci < n_ch; ++ci) {
        const int off = ch_offs[static_cast<size_t>(ci)];
        const int cl = ch_lens[static_cast<size_t>(ci)];
        out[static_cast<size_t>(ci)].argmax.assign(all_am.begin() + off, all_am.begin() + off + cl);
        if (chains[static_cast<size_t>(ci)].want_logits) {
          out[static_cast<size_t>(ci)].logits.resize(static_cast<size_t>(cl));
          for (int t = 0; t < cl; ++t) {
            out[static_cast<size_t>(ci)].logits[static_cast<size_t>(t)] = std::move(all_lg[static_cast<size_t>(off + t)]);
          }
        } else if (eff_topk > 0 && chains[static_cast<size_t>(ci)].top_k > 0) {
          out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
          for (int t = 0; t < cl; ++t) {
            out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] = std::move(all_tk[static_cast<size_t>(off + t)]);
          }
        }
      }
    }

    for (const auto& sp : stages) {
      st.expert_cells += sp->expert_cells.exchange(0, std::memory_order_relaxed);
    }
    st.decode_windows += 1;
    st.mtp_windows += 1;
    st.decode_ms += ms_since(t0);
    return;
  }

  if (dflash2_sess && d_dflash2_tap_buf) {
    if (d2_active && n_ch == 1 && R <= 16 && !slots[static_cast<size_t>(ch_slots[0])].d2_invalid) {
      spec::dflash2::on_window_begin(dflash2_sess, ch_slots[0], d_dflash2_tap_buf, pids[0], R,
                                     tokens.data(), pids.data(), -1, 0.0f, chains[0].is_relaxed, true);
    } else {
      spec::dflash2::on_window_disarm(dflash2_sess, false);
    }
  }

  std::vector<int32_t> all_am;
  std::vector<std::vector<float>> all_lg;
  std::vector<TopKRow> all_tk;

  const int r_s1 = s1_beg();
  const int r_end = tp_end();
  int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(r_s1)].max_cells_cap);
  for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
    min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
  }
  if (graphs_enabled && R <= kLl8MaxRows && R * K_top <= min_cells_cap) {
    int max_kv_len = 1;
    for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
    run_fast_graph_pass(FastPassKind::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens,
                        max_kv_len, any_logits, all_am, any_logits ? &all_lg : nullptr,
                        eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
  } else {
    run_trunk_chunk(RunMode::Verify, tokens, sids, pids, ch_slots, ch_offs, ch_lens, -1, 0);

    // Save d_h_final -> d_h_final_ver for commit_chains (Stage 1 / TP ranks ONLY!)
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                            cudaMemcpyDeviceToDevice, Rk.stream));
    }

    const float* h_ptrs[kMaxWorld] = {};
    for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
    run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
                eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
  }

  out.resize(static_cast<size_t>(n_ch));
  for (int ci = 0; ci < n_ch; ++ci) {
    const int off = ch_offs[static_cast<size_t>(ci)];
    const int cl = ch_lens[static_cast<size_t>(ci)];
    out[static_cast<size_t>(ci)].argmax.assign(all_am.begin() + off, all_am.begin() + off + cl);
    if (chains[static_cast<size_t>(ci)].want_logits) {
      out[static_cast<size_t>(ci)].logits.resize(static_cast<size_t>(cl));
      for (int t = 0; t < cl; ++t) {
        out[static_cast<size_t>(ci)].logits[static_cast<size_t>(t)] = std::move(all_lg[static_cast<size_t>(off + t)]);
      }
    } else if (eff_topk > 0 && chains[static_cast<size_t>(ci)].top_k > 0) {
      out[static_cast<size_t>(ci)].topk.resize(static_cast<size_t>(cl));
      for (int t = 0; t < cl; ++t) {
        out[static_cast<size_t>(ci)].topk[static_cast<size_t>(t)] = std::move(all_tk[static_cast<size_t>(off + t)]);
      }
    }
  }

  const double ver_ms = ms_since(t0);
  if (dflash2_sess && R >= 2) {
    spec::dflash2::observe_verify_ms(dflash2_sess, n_ch, R, ver_ms, R);
  }
  st.decode_windows += 1;
  st.mtp_windows += 1;
  st.decode_ms += ver_ms;
}


// ---- Exact GDP/Conv/KV/MTP Commit & Rollback ----
void Mistral5Engine::Impl::commit_chains(const std::vector<ChainCommitIn>& commits) {
  if (commits.size() > last_ver_offs.size()) {
    fail("mistral5: commit_chains count {} exceeds last verified chains {}", commits.size(), last_ver_offs.size());
  }
  for (size_t ci = 0; ci < commits.size(); ++ci) {
    const auto& cm = commits[ci];
    if (cm.slot < 0 || cm.slot >= cfg.max_requests || !slots[static_cast<size_t>(cm.slot)].active) {
      fail_request(cm.slot, "mistral5: commit_chains invalid or inactive slot {}", cm.slot);
    }
    const int max_acc = std::min<int>(static_cast<int>(cm.tokens.size()), max_verify_chain);
    if (cm.n_accept_total < 1 || cm.n_accept_total > max_acc) {
      fail_request(cm.slot, "mistral5: commit_chains invalid n_accept_total={} (allowed [1..{}])", cm.n_accept_total, max_acc);
    }
    ensure_kv_pages(cm.slot, slots[static_cast<size_t>(cm.slot)].pos + cm.n_accept_total);
  }
  if (dflash2_sess && d_dflash2_tap_buf && !commits.empty()) {
    std::vector<size_t> d2_ci;
    d2_ci.reserve(commits.size());
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      if (d2_should_commit(slots[static_cast<size_t>(commits[ci].slot)])) d2_ci.push_back(ci);
    }
    if (d2_ci.size() == 1) {
      const size_t ci0 = d2_ci[0];
      const auto& cm = commits[ci0];
      const int sl = cm.slot;
      const int n_acc = cm.n_accept_total;
      const int row_off = last_ver_offs[ci0];
      const int old_pos = slots[static_cast<size_t>(sl)].pos;
      std::vector<int> rows_i(static_cast<size_t>(n_acc));
      std::vector<int> pos_i(static_cast<size_t>(n_acc));
      for (int j = 0; j < n_acc; ++j) {
        rows_i[static_cast<size_t>(j)] = row_off + j;
        pos_i[static_cast<size_t>(j)] = old_pos + j;
      }
      spec::dflash2::on_commit(dflash2_sess, sl, d_dflash2_tap_buf,
                               row_off == 0 ? nullptr : rows_i.data(),
                               pos_i.data(), cm.tokens.data(), n_acc,
                               /*is_prefill=*/false, ranks[0].stream);
      if (cm.bonus_token >= 0) {
        spec::dflash2::on_bonus_token(dflash2_sess, sl, old_pos + n_acc, cm.bonus_token);
      }
    } else if (d2_ci.size() > 1) {
      std::vector<std::vector<int>> rows_v(d2_ci.size());
      std::vector<std::vector<int>> pos_v(d2_ci.size());
      std::vector<spec::dflash2::CommitItem> citems(d2_ci.size());
      for (size_t k = 0; k < d2_ci.size(); ++k) {
        const size_t ci = d2_ci[k];
        const auto& cm = commits[ci];
        const int sl = cm.slot;
        const int n_acc = cm.n_accept_total;
        const int row_off = last_ver_offs[ci];
        const int old_pos = slots[static_cast<size_t>(sl)].pos;
        rows_v[k].resize(static_cast<size_t>(n_acc));
        pos_v[k].resize(static_cast<size_t>(n_acc));
        for (int j = 0; j < n_acc; ++j) {
          rows_v[k][static_cast<size_t>(j)] = row_off + j;
          pos_v[k][static_cast<size_t>(j)] = old_pos + j;
        }
        citems[k] = {sl, rows_v[k].data(), pos_v[k].data(), cm.tokens.data(), n_acc};
      }
      spec::dflash2::on_commit_batch(dflash2_sess, d_dflash2_tap_buf, citems.data(),
                                     static_cast<int>(citems.size()),
                                     /*is_prefill=*/false, ranks[0].stream);
    }
  }

  const int r_s1 = head_beg();
  const int r_end = head_end();
  static const bool pp_tim = [] {
    const char* s = std::getenv("VX_M5_PP_TIMING");
    return s && *s && std::atoi(s) != 0;
  }();
  const auto td_loc0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const int r_all_end = pp_multi ? W : tp_end();

  // 0. Coalesced Step-0 MTP KV backfill for any slot whose draft step 0 was skipped (e.g. Grammar Jump).
  //    Must run BEFORE Step 1 overwrites committed d_slot_h_final!
  if (mtp_mf) {
    std::vector<int32_t> bf_toks, bf_slots, bf_pos;
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      const int sl = cm.slot;
      const SlotMeta& sm = slots[static_cast<size_t>(sl)];
      if (sm.pos > 0 && sm.mtp_kv_pos < sm.pos && !cm.tokens.empty()) {
        bf_toks.push_back(cm.tokens[0]);
        bf_slots.push_back(sl);
        bf_pos.push_back(sm.pos - 1);
      }
    }
    if (!bf_toks.empty()) {
      if (mtp_graphs_enabled && static_cast<int>(bf_toks.size()) <= kLl8MaxRows) {
        mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, bf_toks, bf_slots, bf_pos);
      } else {
        for (size_t i = 0; i < bf_toks.size(); ++i) {
          const int sl = bf_slots[i];
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({bf_toks[i]}, {sl}, {bf_pos[i]}, h_prevs);
        }
      }
    }
  }

  // 1. Copy exact post-accept GDP S & conv state + final hidden state from verify buffer into live slot state!
  for (size_t ci = 0; ci < commits.size(); ++ci) {
    const auto& cm = commits[ci];
    const int sl = cm.slot;
    const int step_idx = cm.n_accept_total - 1;  // [0 .. cl-1]
    const int row_off = last_ver_offs[ci];
    for (int r = 0; r < r_all_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (Rk.n_gdp_local > 0) {
        const size_t s_slot_elems = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128;
        const size_t ver_idx = static_cast<size_t>(row_off + step_idx);
        VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(sl) * s_slot_elems,
                              Rk.d_gdp_S_ver + ver_idx * s_slot_elems,
                              s_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        if (Rk.d_gdp_qkv_ver != nullptr) {
          // Wave 6A Rank #6: Single-launch float4 reconstruction of all n_gdp_local conv histories from 1x flat-row qkv_ver!
          kern::launch_m5_gdp_conv_commit_all(Rk.d_gdp_conv, Rk.d_gdp_qkv_ver, sl,
                                              row_off, cm.n_accept_total,
                                              Rk.n_gdp_local, Rk.H_l * 704, Rk.stream);
        } else {
          const size_t c_slot_elems = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704;
          VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(sl) * c_slot_elems,
                                Rk.d_gdp_conv_ver + ver_idx * c_slot_elems,
                                c_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
      if (Rk.owns_head_and_mtp) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sl) * D,
                              Rk.d_h_final_ver + static_cast<size_t>(row_off + step_idx) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
    }
  }

  if (remote_pp_active && pp_client) {
    if (remote_pp_is_head) {
      // Piggyback remote head GDP state commit onto the very next PpHeadVerifyReq (0.00 ms extra RTT!).
      pending_head_commits = commits;
    } else {
      static const bool pp_tim = [] {
        const char* s = std::getenv("VX_M5_PP_TIMING");
        return s && *s && std::atoi(s) != 0;
      }();
      const auto tc0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      std::string err;
      if (!pp_client->commit_chains(commits, &err)) {
        fail_device(-1, "mistral5: --pp-peer commit_chains failed: {}", err);
      }
      if (pp_tim) {
        std::fprintf(stderr, "[pp-tim] commit_remote(acc=%d)=%.2fms\n", commits[0].n_accept_total, ms_since(tc0));
      }
    }
  }

  // 2. Coalesced MTP KV refresh for ALL accepted draft positions [old_pos .. old_pos + n_acc - 2] across the wave!
  //    Eliminates 3/4 CPU syncs + 3 ungraphed warmups per round in C=2..4 concurrent serving via MtpWarmupVerIdx!
  if (mtp_mf) {
    std::vector<int32_t> wt, ws, wp, wv;
    for (size_t ci = 0; ci < commits.size(); ++ci) {
      const auto& cm = commits[ci];
      const int sl = cm.slot;
      const int n_acc = cm.n_accept_total;
      const int row_off = last_ver_offs[ci];
      const int old_pos = slots[static_cast<size_t>(sl)].pos;
      for (int j = 1; j < n_acc; ++j) {
        wt.push_back(cm.tokens[static_cast<size_t>(j)]);
        ws.push_back(sl);
        wp.push_back(old_pos + j - 1);
        wv.push_back(row_off + j - 1);
      }
    }
    if (!wt.empty()) {
      const bool contig_from_zero = (commits.size() == 1 && last_ver_offs[0] == 0);
      if (mtp_graphs_enabled && static_cast<int>(wt.size()) <= kLl8MaxRows) {
        if (contig_from_zero) {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupVer, wt, ws, wp);
        } else {
          mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupVerIdx, wt, ws, wp, &wv);
        }
      } else {
        for (size_t ci = 0; ci < commits.size(); ++ci) {
          const auto& cm = commits[ci];
          const int sl = cm.slot;
          const int n_acc = cm.n_accept_total;
          if (n_acc <= 1) continue;
          const int row_off = last_ver_offs[ci];
          const int old_pos = slots[static_cast<size_t>(sl)].pos;
          std::vector<int32_t> mt, ms, mp;
          mt.reserve(static_cast<size_t>(n_acc - 1));
          ms.reserve(static_cast<size_t>(n_acc - 1));
          mp.reserve(static_cast<size_t>(n_acc - 1));
          for (int j = 1; j < n_acc; ++j) {
            mt.push_back(cm.tokens[static_cast<size_t>(j)]);
            ms.push_back(sl);
            mp.push_back(old_pos + j - 1);
          }
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final_ver + static_cast<size_t>(row_off) * D;
          }
          mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
        }
      }
    }
  }

  // 3. Advance slot positions & update speculative statistics
  for (size_t ci = 0; ci < commits.size(); ++ci) {
    const auto& cm = commits[ci];
    const int sl = cm.slot;
    const int n_acc = cm.n_accept_total;
    SlotMeta& sm = slots[static_cast<size_t>(sl)];
    sm.pos += n_acc;
    sm.mtp_kv_pos = std::max(0, sm.pos - 1);
    sm.has_h_final = true;
    // Release any extra KV pages allocated for rejected speculative tail tokens past sm.pos.
    const int32_t keep_pg = (sm.pos > 0) ? ((sm.pos + kern::kM5KvPage - 1) >> kern::kM5KvPageShift) : 0;
    release_kv_pages(sl, keep_pg);
    st.decode_tokens += static_cast<uint64_t>(n_acc);
    st.mtp_drafted += static_cast<uint64_t>(std::max<int>(0, static_cast<int>(cm.tokens.size()) - 1));
    st.mtp_accepted += static_cast<uint64_t>(std::max<int>(0, n_acc - 1));
    st.mtp_chains += 1;
  }
}


// ---- Host-RAM Slot Snapshots / Restore ----
int64_t Mistral5Engine::Impl::snapshot_slot(int slot) {
  if (remote_pp_active || is_remote_head || is_remote_tail) return -1;
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) return -1;
  const SlotMeta& sm = slots[static_cast<size_t>(slot)];
  HostSnapshot hs;
  hs.pos = sm.pos;
  hs.has_h_final = sm.has_h_final;
  hs.gdp_S.resize(static_cast<size_t>(W));
  hs.gdp_conv.resize(static_cast<size_t>(W));
  const size_t k_row_b = kv_k_span_bytes(kv_mode, 256ULL);
  const size_t v_row_b = kv_v_span_bytes(kv_mode, 256ULL);
  const size_t ks_row_b = kv_k_scale_span_bytes(kv_mode, 256ULL);
  const size_t vs_row_b = kv_v_scale_span_bytes(kv_mode, 256ULL);
  const size_t ix_row_b = 128ULL * (kv_is_f32() ? sizeof(float) : sizeof(__half));

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    if (Rk.n_gdp_local <= 0) continue;
    const size_t sb = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128 * sizeof(float);
    const size_t cb = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704 * sizeof(float);
    hs.gdp_S[static_cast<size_t>(r)].resize(sb);
    hs.gdp_conv[static_cast<size_t>(r)].resize(cb);
    VX_CK(cudaMemcpy(hs.gdp_S[static_cast<size_t>(r)].data(),
                     Rk.d_gdp_S + static_cast<size_t>(slot) * Rk.n_gdp_local * Rk.H_l * 64 * 128, sb, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hs.gdp_conv[static_cast<size_t>(r)].data(),
                     Rk.d_gdp_conv + static_cast<size_t>(slot) * Rk.n_gdp_local * 3 * Rk.H_l * 704, cb, cudaMemcpyDeviceToHost));
  }
  // KV / Indexer (stage-aware for PP-Hybrid & PP-Multi, flat or paged VRAM+RAM!) & h_final / MTP KV (head lead)
  {
    const RankCtx& Rhead = ranks[static_cast<size_t>(head_beg())];
    if (!Rhead.owns_head_and_mtp || !Rhead.d_slot_h_final) return -1;
    VX_CK(cudaSetDevice(Rhead.dev));
    hs.h_final.resize(static_cast<size_t>(D) * sizeof(float));
    VX_CK(cudaMemcpy(hs.h_final.data(), Rhead.d_slot_h_final + static_cast<size_t>(slot) * D,
                     hs.h_final.size(), cudaMemcpyDeviceToHost));
    auto copy_layer_d2h = [&](const RankCtx& Rsrc, int lql, int n_kv_l, int n_toks, bool is_mtp,
                              uint8_t* dst_k, uint8_t* dst_v, uint8_t* dst_ks, uint8_t* dst_vs, uint8_t* dst_ix) {
      const void* k_vram = is_mtp ? Rsrc.d_mtp_kv_k : Rsrc.d_kv_k;
      const void* v_vram = is_mtp ? Rsrc.d_mtp_kv_v : Rsrc.d_kv_v;
      const __half* ks_vram = is_mtp ? Rsrc.d_mtp_kv_k_scale : Rsrc.d_kv_k_scale;
      const __half* vs_vram = is_mtp ? Rsrc.d_mtp_kv_v_scale : Rsrc.d_kv_v_scale;
      const void* ix_vram = is_mtp ? Rsrc.d_mtp_idx_k : Rsrc.d_idx_k;
      VX_CK(cudaSetDevice(Rsrc.dev));
      if (!Rsrc.kv_pool.enabled) {
        const size_t flat_stride = static_cast<size_t>(
            (Rsrc.flat_kv_ctx_stride > 0) ? Rsrc.flat_kv_ctx_stride : cfg.max_context);
        const size_t tok_off = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
                               flat_stride;
        const size_t nt = static_cast<size_t>(n_toks);
        VX_CK(cudaMemcpy(dst_k, static_cast<const uint8_t*>(k_vram) + tok_off * k_row_b, nt * k_row_b,
                         cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(dst_v, static_cast<const uint8_t*>(v_vram) + tok_off * v_row_b, nt * v_row_b,
                         cudaMemcpyDeviceToHost));
        if (ks_row_b > 0 && ks_vram && dst_ks) {
          VX_CK(cudaMemcpy(dst_ks, reinterpret_cast<const uint8_t*>(ks_vram) + tok_off * ks_row_b, nt * ks_row_b,
                           cudaMemcpyDeviceToHost));
        }
        if (vs_row_b > 0 && vs_vram && dst_vs) {
          VX_CK(cudaMemcpy(dst_vs, reinterpret_cast<const uint8_t*>(vs_vram) + tok_off * vs_row_b, nt * vs_row_b,
                           cudaMemcpyDeviceToHost));
        }
        VX_CK(cudaMemcpy(dst_ix, static_cast<const uint8_t*>(ix_vram) + tok_off * ix_row_b, nt * ix_row_b,
                         cudaMemcpyDeviceToHost));
        return;
      }
      const void* k_ram_h = is_mtp ? Rsrc.h_mtp_kv_k_ram : Rsrc.h_kv_k_ram;
      const void* v_ram_h = is_mtp ? Rsrc.h_mtp_kv_v_ram : Rsrc.h_kv_v_ram;
      const __half* ks_ram_h = is_mtp ? Rsrc.h_mtp_kv_k_scale_ram : Rsrc.h_kv_k_scale_ram;
      const __half* vs_ram_h = is_mtp ? Rsrc.h_mtp_kv_v_scale_ram : Rsrc.h_kv_v_scale_ram;
      const void* ix_ram_h = is_mtp ? Rsrc.h_mtp_idx_k_ram : Rsrc.h_idx_k_ram;
      const int32_t n_pg = (n_toks + kern::kM5KvPage - 1) >> kern::kM5KvPageShift;
      const auto& sp = Rsrc.kv_pool.slot_pages[static_cast<size_t>(slot)];
      for (int32_t lp = 0; lp < n_pg; ++lp) {
        const size_t t0 = static_cast<size_t>(lp << kern::kM5KvPageShift);
        const size_t cnt = static_cast<size_t>(std::min<int32_t>(kern::kM5KvPage, n_toks - static_cast<int32_t>(t0)));
        const int32_t phys = (lp < Rsrc.kv_pool.max_pages) ? sp[static_cast<size_t>(lp)] : -1;
        if (phys < 0) {
          std::memset(dst_k + t0 * k_row_b, 0, cnt * k_row_b);
          std::memset(dst_v + t0 * v_row_b, 0, cnt * v_row_b);
          if (ks_row_b > 0 && dst_ks) std::memset(dst_ks + t0 * ks_row_b, 0, cnt * ks_row_b);
          if (vs_row_b > 0 && dst_vs) std::memset(dst_vs + t0 * vs_row_b, 0, cnt * vs_row_b);
          std::memset(dst_ix + t0 * ix_row_b, 0, cnt * ix_row_b);
          continue;
        }
        const bool kv_is_vram = (phys < Rsrc.kv_pool.n_vram_pages);
        const int32_t kv_pg = kv_is_vram ? phys : (phys - Rsrc.kv_pool.n_vram_pages);
        const size_t kv_tok_base =
            (static_cast<size_t>(kv_pg) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
            static_cast<size_t>(kern::kM5KvPage);
        if (kv_is_vram) {
          VX_CK(cudaMemcpy(dst_k + t0 * k_row_b, static_cast<const uint8_t*>(k_vram) + kv_tok_base * k_row_b,
                           cnt * k_row_b, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(dst_v + t0 * v_row_b, static_cast<const uint8_t*>(v_vram) + kv_tok_base * v_row_b,
                           cnt * v_row_b, cudaMemcpyDeviceToHost));
          if (ks_row_b > 0 && ks_vram && dst_ks) {
            VX_CK(cudaMemcpy(dst_ks + t0 * ks_row_b, reinterpret_cast<const uint8_t*>(ks_vram) + kv_tok_base * ks_row_b,
                             cnt * ks_row_b, cudaMemcpyDeviceToHost));
          }
          if (vs_row_b > 0 && vs_vram && dst_vs) {
            VX_CK(cudaMemcpy(dst_vs + t0 * vs_row_b, reinterpret_cast<const uint8_t*>(vs_vram) + kv_tok_base * vs_row_b,
                             cnt * vs_row_b, cudaMemcpyDeviceToHost));
          }
        } else {
          std::memcpy(dst_k + t0 * k_row_b, static_cast<const uint8_t*>(k_ram_h) + kv_tok_base * k_row_b, cnt * k_row_b);
          std::memcpy(dst_v + t0 * v_row_b, static_cast<const uint8_t*>(v_ram_h) + kv_tok_base * v_row_b, cnt * v_row_b);
          if (ks_row_b > 0 && ks_ram_h && dst_ks) {
            std::memcpy(dst_ks + t0 * ks_row_b, reinterpret_cast<const uint8_t*>(ks_ram_h) + kv_tok_base * ks_row_b,
                        cnt * ks_row_b);
          }
          if (vs_row_b > 0 && vs_ram_h && dst_vs) {
            std::memcpy(dst_vs + t0 * vs_row_b, reinterpret_cast<const uint8_t*>(vs_ram_h) + kv_tok_base * vs_row_b,
                        cnt * vs_row_b);
          }
        }
        const bool ix_is_vram = Rsrc.kv_pool.idx_in_vram || (phys < Rsrc.kv_pool.n_idx_vram_pages);
        const int32_t ix_pg = ix_is_vram ? phys : (phys - Rsrc.kv_pool.n_idx_vram_pages);
        const size_t ix_tok_base =
            (static_cast<size_t>(ix_pg) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
            static_cast<size_t>(kern::kM5KvPage);
        if (ix_is_vram) {
          VX_CK(cudaMemcpy(dst_ix + t0 * ix_row_b, static_cast<const uint8_t*>(ix_vram) + ix_tok_base * ix_row_b,
                           cnt * ix_row_b, cudaMemcpyDeviceToHost));
        } else {
          std::memcpy(dst_ix + t0 * ix_row_b, static_cast<const uint8_t*>(ix_ram_h) + ix_tok_base * ix_row_b,
                      cnt * ix_row_b);
        }
      }
    };
    if (sm.pos > 0) {
      const size_t per_l_k = static_cast<size_t>(sm.pos) * k_row_b;
      const size_t per_l_v = static_cast<size_t>(sm.pos) * v_row_b;
      const size_t per_l_ks = static_cast<size_t>(sm.pos) * ks_row_b;
      const size_t per_l_vs = static_cast<size_t>(sm.pos) * vs_row_b;
      const size_t per_l_ix = static_cast<size_t>(sm.pos) * ix_row_b;
      hs.kv_k.resize(static_cast<size_t>(n_mqa) * per_l_k);
      hs.kv_v.resize(static_cast<size_t>(n_mqa) * per_l_v);
      if (ks_row_b > 0) hs.kv_k_scale.resize(static_cast<size_t>(n_mqa) * per_l_ks);
      if (vs_row_b > 0) hs.kv_v_scale.resize(static_cast<size_t>(n_mqa) * per_l_vs);
      hs.idx_k.resize(static_cast<size_t>(n_mqa) * per_l_ix);
      for (int ql = 0; ql < n_mqa; ++ql) {
        const RankCtx* psrc = nullptr;
        for (int r = 0; r < W; ++r) {
          const RankCtx& Rk = ranks[static_cast<size_t>(r)];
          if (!Rk.is_ep_aux && Rk.n_mqa_local > 0 && ql >= Rk.mqa_beg && ql < Rk.mqa_beg + Rk.n_mqa_local) {
            psrc = &Rk;
            break;
          }
        }
        if (!psrc) return -1;
        const RankCtx& Rsrc = *psrc;
        const int lql = ql - Rsrc.mqa_beg;
        copy_layer_d2h(Rsrc, lql, Rsrc.n_mqa_local, sm.pos, false,
                       hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k,
                       hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v,
                       ks_row_b > 0 ? (hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks) : nullptr,
                       vs_row_b > 0 ? (hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs) : nullptr,
                       hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix);
      }
      if (mtp_mf && sm.pos > 1) {
        const int mpos = sm.pos - 1;
        const size_t mk = static_cast<size_t>(mpos) * k_row_b;
        const size_t mv = static_cast<size_t>(mpos) * v_row_b;
        const size_t mks = static_cast<size_t>(mpos) * ks_row_b;
        const size_t mvs = static_cast<size_t>(mpos) * vs_row_b;
        const size_t mix = static_cast<size_t>(mpos) * ix_row_b;
        hs.mtp_kv_k.resize(mk);
        hs.mtp_kv_v.resize(mv);
        if (ks_row_b > 0) hs.mtp_kv_k_scale.resize(mks);
        if (vs_row_b > 0) hs.mtp_kv_v_scale.resize(mvs);
        hs.mtp_idx_k.resize(mix);
        copy_layer_d2h(Rhead, 0, 1, mpos, true,
                       hs.mtp_kv_k.data(), hs.mtp_kv_v.data(),
                       ks_row_b > 0 ? hs.mtp_kv_k_scale.data() : nullptr,
                       vs_row_b > 0 ? hs.mtp_kv_v_scale.data() : nullptr,
                       hs.mtp_idx_k.data());
      }
    }
  }
  if (m5_d2_should_snapshot(d2_active, dflash2_sess != nullptr, sm.pos, sm.d2_invalid)) {
    (void)spec::dflash2::snapshot_req(dflash2_sess, slot, hs.d2_snap);
  }
  const int64_t id = next_snap_id++;
  snaps.emplace(id, std::move(hs));
  return id;
}


bool Mistral5Engine::Impl::restore_slot(int64_t snap_id, int slot) {
  if (remote_pp_active || is_remote_head || is_remote_tail) return false;
  auto it = snaps.find(snap_id);
  if (it == snaps.end() || slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    return false;
  }
  const HostSnapshot& hs = it->second;
  const int32_t keep_pg = (hs.pos > 0) ? ((hs.pos + kern::kM5KvPage - 1) >> kern::kM5KvPageShift) : 0;
  release_kv_pages(slot, keep_pg);
  if (hs.pos > 0) ensure_kv_pages(slot, hs.pos);
  const size_t k_row_b = kv_k_span_bytes(kv_mode, 256ULL);
  const size_t v_row_b = kv_v_span_bytes(kv_mode, 256ULL);
  const size_t ks_row_b = kv_k_scale_span_bytes(kv_mode, 256ULL);
  const size_t vs_row_b = kv_v_scale_span_bytes(kv_mode, 256ULL);
  const size_t ix_row_b = 128ULL * (kv_is_f32() ? sizeof(float) : sizeof(__half));

  auto copy_layer_h2d = [&](RankCtx& Rk, int lql, int n_kv_l, int n_toks, bool is_mtp,
                            const uint8_t* src_k, const uint8_t* src_v,
                            const uint8_t* src_ks, const uint8_t* src_vs, const uint8_t* src_ix) {
    void* k_vram = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
    void* v_vram = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
    __half* ks_vram = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
    __half* vs_vram = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
    void* ix_vram = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;
    if (!Rk.kv_pool.enabled) {
      const size_t flat_stride = static_cast<size_t>(
          (Rk.flat_kv_ctx_stride > 0) ? Rk.flat_kv_ctx_stride : cfg.max_context);
      const size_t tok_off = (static_cast<size_t>(slot) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
                             flat_stride;
      const size_t nt = static_cast<size_t>(n_toks);
      VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(k_vram) + tok_off * k_row_b, src_k, nt * k_row_b,
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(v_vram) + tok_off * v_row_b, src_v, nt * v_row_b,
                            cudaMemcpyHostToDevice, Rk.stream));
      if (ks_row_b > 0 && ks_vram && src_ks) {
        VX_CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ks_vram) + tok_off * ks_row_b, src_ks, nt * ks_row_b,
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (vs_row_b > 0 && vs_vram && src_vs) {
        VX_CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(vs_vram) + tok_off * vs_row_b, src_vs, nt * vs_row_b,
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(ix_vram) + tok_off * ix_row_b, src_ix, nt * ix_row_b,
                            cudaMemcpyHostToDevice, Rk.stream));
      return;
    }
    void* k_ram_h = is_mtp ? Rk.h_mtp_kv_k_ram : Rk.h_kv_k_ram;
    void* v_ram_h = is_mtp ? Rk.h_mtp_kv_v_ram : Rk.h_kv_v_ram;
    __half* ks_ram_h = is_mtp ? Rk.h_mtp_kv_k_scale_ram : Rk.h_kv_k_scale_ram;
    __half* vs_ram_h = is_mtp ? Rk.h_mtp_kv_v_scale_ram : Rk.h_kv_v_scale_ram;
    void* ix_ram_h = is_mtp ? Rk.h_mtp_idx_k_ram : Rk.h_idx_k_ram;
    const int32_t n_pg = (n_toks + kern::kM5KvPage - 1) >> kern::kM5KvPageShift;
    const auto& sp = Rk.kv_pool.slot_pages[static_cast<size_t>(slot)];
    for (int32_t lp = 0; lp < n_pg; ++lp) {
      const size_t t0 = static_cast<size_t>(lp << kern::kM5KvPageShift);
      const size_t cnt = static_cast<size_t>(std::min<int32_t>(kern::kM5KvPage, n_toks - static_cast<int32_t>(t0)));
      const int32_t phys = (lp < Rk.kv_pool.max_pages) ? sp[static_cast<size_t>(lp)] : -1;
      if (phys < 0) continue;
      const bool kv_is_vram = (phys < Rk.kv_pool.n_vram_pages);
      const int32_t kv_pg = kv_is_vram ? phys : (phys - Rk.kv_pool.n_vram_pages);
      const size_t kv_tok_base =
          (static_cast<size_t>(kv_pg) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
          static_cast<size_t>(kern::kM5KvPage);
      if (kv_is_vram) {
        VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(k_vram) + kv_tok_base * k_row_b, src_k + t0 * k_row_b,
                              cnt * k_row_b, cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(v_vram) + kv_tok_base * v_row_b, src_v + t0 * v_row_b,
                              cnt * v_row_b, cudaMemcpyHostToDevice, Rk.stream));
        if (ks_row_b > 0 && ks_vram && src_ks) {
          VX_CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ks_vram) + kv_tok_base * ks_row_b, src_ks + t0 * ks_row_b,
                                cnt * ks_row_b, cudaMemcpyHostToDevice, Rk.stream));
        }
        if (vs_row_b > 0 && vs_vram && src_vs) {
          VX_CK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(vs_vram) + kv_tok_base * vs_row_b, src_vs + t0 * vs_row_b,
                                cnt * vs_row_b, cudaMemcpyHostToDevice, Rk.stream));
        }
      } else {
        std::memcpy(static_cast<uint8_t*>(k_ram_h) + kv_tok_base * k_row_b, src_k + t0 * k_row_b, cnt * k_row_b);
        std::memcpy(static_cast<uint8_t*>(v_ram_h) + kv_tok_base * v_row_b, src_v + t0 * v_row_b, cnt * v_row_b);
        if (ks_row_b > 0 && ks_ram_h && src_ks) {
          std::memcpy(reinterpret_cast<uint8_t*>(ks_ram_h) + kv_tok_base * ks_row_b, src_ks + t0 * ks_row_b,
                      cnt * ks_row_b);
        }
        if (vs_row_b > 0 && vs_ram_h && src_vs) {
          std::memcpy(reinterpret_cast<uint8_t*>(vs_ram_h) + kv_tok_base * vs_row_b, src_vs + t0 * vs_row_b,
                      cnt * vs_row_b);
        }
      }
      const bool ix_is_vram = Rk.kv_pool.idx_in_vram || (phys < Rk.kv_pool.n_idx_vram_pages);
      const int32_t ix_pg = ix_is_vram ? phys : (phys - Rk.kv_pool.n_idx_vram_pages);
      const size_t ix_tok_base =
          (static_cast<size_t>(ix_pg) * static_cast<size_t>(n_kv_l) + static_cast<size_t>(lql)) *
          static_cast<size_t>(kern::kM5KvPage);
      if (ix_is_vram) {
        VX_CK(cudaMemcpyAsync(static_cast<uint8_t*>(ix_vram) + ix_tok_base * ix_row_b, src_ix + t0 * ix_row_b,
                              cnt * ix_row_b, cudaMemcpyHostToDevice, Rk.stream));
      } else {
        std::memcpy(static_cast<uint8_t*>(ix_ram_h) + ix_tok_base * ix_row_b, src_ix + t0 * ix_row_b, cnt * ix_row_b);
      }
    }
  };

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (Rk.n_gdp_local > 0) {
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(slot) * Rk.n_gdp_local * Rk.H_l * 64 * 128,
                            hs.gdp_S[static_cast<size_t>(r)].data(), hs.gdp_S[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_conv + static_cast<size_t>(slot) * Rk.n_gdp_local * 3 * Rk.H_l * 704,
                            hs.gdp_conv[static_cast<size_t>(r)].data(), hs.gdp_conv[static_cast<size_t>(r)].size(),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
    if (Rk.owns_head_and_mtp) {
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                            hs.h_final.data(), hs.h_final.size(), cudaMemcpyHostToDevice, Rk.stream));
    }
    if (hs.pos > 0) {
      // Sync prior GPU kernels BEFORE host memcpy writes into mapped pinned RAM KV pages (zero GPU-CPU race!).
      if (Rk.kv_pool.enabled && Rk.kv_pool.n_ram_pages > 0) {
        VX_CK(cudaStreamSynchronize(Rk.stream));
      }
      const size_t per_l_k = static_cast<size_t>(hs.pos) * k_row_b;
      const size_t per_l_v = static_cast<size_t>(hs.pos) * v_row_b;
      const size_t per_l_ks = static_cast<size_t>(hs.pos) * ks_row_b;
      const size_t per_l_vs = static_cast<size_t>(hs.pos) * vs_row_b;
      const size_t per_l_ix = static_cast<size_t>(hs.pos) * ix_row_b;
      for (int lql = 0; lql < Rk.n_mqa_local; ++lql) {
        const int ql = Rk.mqa_beg + lql;
        copy_layer_h2d(Rk, lql, Rk.n_mqa_local, hs.pos, false,
                       hs.kv_k.data() + static_cast<size_t>(ql) * per_l_k,
                       hs.kv_v.data() + static_cast<size_t>(ql) * per_l_v,
                       (ks_row_b > 0 && !hs.kv_k_scale.empty()) ? (hs.kv_k_scale.data() + static_cast<size_t>(ql) * per_l_ks) : nullptr,
                       (vs_row_b > 0 && !hs.kv_v_scale.empty()) ? (hs.kv_v_scale.data() + static_cast<size_t>(ql) * per_l_vs) : nullptr,
                       hs.idx_k.data() + static_cast<size_t>(ql) * per_l_ix);
      }
      if (Rk.owns_head_and_mtp && mtp_mf && !hs.mtp_kv_k.empty()) {
        const int mpos = static_cast<int>(hs.mtp_kv_k.size() / k_row_b);
        if (mpos > 0) {
          copy_layer_h2d(Rk, 0, 1, mpos, true,
                         hs.mtp_kv_k.data(), hs.mtp_kv_v.data(),
                         (ks_row_b > 0 && !hs.mtp_kv_k_scale.empty()) ? hs.mtp_kv_k_scale.data() : nullptr,
                         (vs_row_b > 0 && !hs.mtp_kv_v_scale.empty()) ? hs.mtp_kv_v_scale.data() : nullptr,
                         hs.mtp_idx_k.data());
        }
      }
    }
  }
  for (int r = 0; r < W; ++r) {
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
    VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
  }
  SlotMeta& sm = slots[static_cast<size_t>(slot)];
  sm.pos = hs.pos;
  sm.mtp_kv_pos = std::max(0, hs.pos - 1);
  sm.mtp_draft_pos = hs.pos;
  sm.has_h_final = hs.has_h_final;
  sm.d2_invalid = false;
  const M5D2RestoreAction d2_act =
      plan_m5_d2_restore_action(d2_active, dflash2_sess != nullptr, hs.pos, hs.d2_snap.valid);
  if (d2_act == M5D2RestoreAction::ResetSlot) {
    spec::dflash2::reset_req(dflash2_sess, slot);
  } else if (d2_act == M5D2RestoreAction::RestoreKv) {
    if (spec::dflash2::restore_req(dflash2_sess, slot, hs.d2_snap)) {
      st.d2_restore_snapshots += 1;
    } else {
      spec::dflash2::invalidate_req(dflash2_sess, slot);
      sm.d2_invalid = true;
      st.d2_restore_fallbacks += 1;
    }
  } else if (d2_act == M5D2RestoreAction::InvalidateKv) {
    spec::dflash2::invalidate_req(dflash2_sess, slot);
    sm.d2_invalid = true;
    st.d2_restore_fallbacks += 1;
  }
  return true;
}


uint64_t Mistral5Engine::Impl::snapshot_host_bytes(int64_t snap_id) const {
  if (snap_id < 0) {
    uint64_t tot = 0;
    for (const auto& [_, hs] : snaps) tot += hs.total_host_bytes();
    return tot;
  }
  const auto it = snaps.find(snap_id);
  return (it == snaps.end()) ? 0ULL : it->second.total_host_bytes();
}


bool Mistral5Engine::Impl::dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                         std::vector<std::vector<int32_t>>& out_tokens,
                         std::vector<std::vector<float>>& out_q,
                         std::vector<uint8_t>& out_handled,
                         std::vector<std::vector<int32_t>>* out_topi) {
  out_tokens.assign(reqs.size(), {});
  out_q.assign(reqs.size(), {});
  out_handled.assign(reqs.size(), 0);
  if (out_topi) out_topi->assign(reqs.size(), {});
  if (!d2_active || !dflash2_sess || reqs.empty()) return false;

  std::vector<size_t> valid_idx;
  std::vector<spec::dflash2::DraftReq> d2r;
  valid_idx.reserve(reqs.size());
  d2r.reserve(reqs.size());
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto& r = reqs[i];
    if (r.slot < 0 || r.slot >= cfg.max_requests) continue;
    const SlotMeta& sm = slots[static_cast<size_t>(r.slot)];
    if (!sm.active || sm.d2_invalid) continue;
    spec::dflash2::DraftReq o{};
    o.req = r.slot;
    o.root_token = r.root_token;
    o.root_pos = sm.pos;
    const int lim = std::min(r.max_draft, std::max(0, max_verify_chain - 1));
    o.max_draft = lim;
    o.burst_max_draft = lim;
    o.hist = r.hist;
    o.hist_len = r.hist_len;
    o.eos_token = r.eos_token;
    o.allow_suffix = r.allow_suffix;
    o.prose_now = r.prose_now;
    o.relaxed_now = r.relax_on;
    o.greedy_unshaped = r.greedy_unshaped;
    o.has_grammar = r.has_grammar;
    valid_idx.push_back(i);
    d2r.push_back(o);
  }
  if (d2r.empty()) return false;
  std::vector<std::vector<int32_t>> sub_toks;
  std::vector<std::vector<float>> sub_q;
  std::vector<uint8_t> sub_handled;
  std::vector<std::vector<int32_t>> sub_topi;
  double dms = 0.0;
  const bool ok = spec::dflash2::propose_standalone_batch(
      dflash2_sess, d2r, sub_toks, sub_q, sub_handled, &dms, out_topi ? &sub_topi : nullptr,
      /*out_branches0=*/nullptr, max_verify_chain, /*max_save_branches=*/0);
  if (!ok) return false;
  for (size_t j = 0; j < valid_idx.size(); ++j) {
    const size_t i = valid_idx[j];
    if (j < sub_toks.size()) out_tokens[i] = std::move(sub_toks[j]);
    if (j < sub_q.size()) out_q[i] = std::move(sub_q[j]);
    if (j < sub_handled.size()) out_handled[i] = sub_handled[j];
    if (out_topi && j < sub_topi.size()) (*out_topi)[i] = std::move(sub_topi[j]);
  }
  return true;
}


float Mistral5Engine::Impl::dmtp_min_t1_p(bool is_relaxed) const {
  return (info.is_dmtp && dflash2_sess) ? spec::dflash2::dmtp_min_t1_p(dflash2_sess, is_relaxed) : 1.0f;
}


void Mistral5Engine::Impl::dmtp_note_skip_low_t1() {
  if (dflash2_sess) spec::dflash2::note_dmtp_skip_low_t1(dflash2_sess);
}


bool Mistral5Engine::Impl::dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token) {
  if (!info.is_dmtp || !dflash2_sess || slot < 0 || slot >= cfg.max_requests ||
      slots[static_cast<size_t>(slot)].d2_invalid) {
    return false;
  }
  return spec::dflash2::kick_dmtp_async(dflash2_sess, slot, root_token,
                                        slots[static_cast<size_t>(slot)].pos, t1_token);
}


bool Mistral5Engine::Impl::dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                        int cap, int32_t eos_token, bool is_relaxed,
                        std::vector<int32_t>& out_ext_tokens,
                        std::vector<float>& out_ext_q,
                        std::vector<int32_t>* out_topi,
                        bool return_all_raw) {
  if (!info.is_dmtp || !dflash2_sess || slot < 0 || slot >= cfg.max_requests ||
      slots[static_cast<size_t>(slot)].d2_invalid) {
    return false;
  }
  const int eff_cap = std::min(cap, std::max(0, max_verify_chain - 1));
  double dms = 0.0;
  return spec::dflash2::propose_dmtp_chain(
      dflash2_sess, slot, root_token, slots[static_cast<size_t>(slot)].pos,
      t1_token, t1_prob, eff_cap, eos_token, is_relaxed,
      out_ext_tokens, out_ext_q, &dms,
      /*out_branches=*/nullptr, max_verify_chain, /*max_save_branches=*/0,
      /*verify_buckets=*/nullptr, out_topi, return_all_raw);
}


// Offline teacher-forced 1-layer Native MTP replay over existing D2TAP02 files -> paired MTPHID1 (.mtphid)
int Mistral5Engine::Impl::replay_mtphid_from_d2tap_list(const std::string& list_path) {
  if (!mtp_mf) fail("mistral5 mtphid-replay: mistral5_mtp sidecar is not loaded");
  std::ifstream lf(platform::utf8_path(list_path));
  if (!lf.good()) fail("mistral5 mtphid-replay: cannot open list '{}'", list_path);
  std::vector<std::string> files;
  for (std::string line; std::getline(lf, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    if (!line.empty()) files.push_back(line);
  }
  if (files.empty()) fail("mistral5 mtphid-replay: empty file list '{}'", list_path);

  const int r_s1 = s1_beg();
  const int r_end = tp_end();
  const int sl = open_slot();
  if (sl < 0) fail("mistral5 mtphid-replay: no free slot");
  struct ReplaySlotGuard {
    Impl* self;
    int slot;
    ~ReplaySlotGuard() {
      if (slot >= 0) self->close_slot(slot);
    }
  } slot_guard{this, sl};
  int chunk_cap = std::min({cfg.prefill_chunk, ranks[static_cast<size_t>(r_s1)].buf_rows, 256});
  if (ranks[static_cast<size_t>(r_s1)].max_cells_cap > 0) {
    chunk_cap = std::min(chunk_cap, std::max(1, ranks[static_cast<size_t>(r_s1)].max_cells_cap / std::max(1, K_top)));
  }

  auto run_mtp_forward = [&](const std::vector<int32_t>& tokens,
                             const std::vector<float>& aligned_final,
                             int n_rows, int max_chunk,
                             std::vector<float>& out_h_f32) {
    out_h_f32.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(D));
    std::vector<int32_t> c_toks, c_sids, c_pids;
    for (int c0 = 0; c0 < n_rows; c0 += max_chunk) {
      const int cb = std::min(max_chunk, n_rows - c0);
      c_toks.resize(static_cast<size_t>(cb));
      c_sids.assign(static_cast<size_t>(cb), sl);
      c_pids.resize(static_cast<size_t>(cb));
      for (int j = 0; j < cb; ++j) {
        c_toks[static_cast<size_t>(j)] = tokens[static_cast<size_t>(c0 + j + 1)];
        c_pids[static_cast<size_t>(j)] = c0 + j;
      }
      const float* h_src = aligned_final.data() + static_cast<size_t>(c0) * static_cast<size_t>(D);
      begin_ll8_pass();
      gather_embeddings_to_gpus(c_toks, r_s1, r_end, pp_hybrid);
      const bool det = det_mode();
      const bool proj_tp = ranks[static_cast<size_t>(r_s1)].mtp.proj_tp_sharded && (r_end - r_s1 > 1);
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, c_sids.data(), static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, c_pids.data(), static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_h_final, h_src, static_cast<size_t>(cb) * static_cast<size_t>(D) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
        kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                        rms_eps, Rk.d_mtp_cat, cb, D, Rk.stream);
        if (proj_tp) {
          kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                                 Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                                 cb, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        } else {
          launch_linear(Rk, Rk.mtp.proj, Rk.d_mtp_cat, Rk.d_mtp_x, cb, 2 * D, D, false, det);
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, cb, D, Rk.stream);
        }
      }
      if (proj_tp) {
        if (!try_eager_fused_ar_mtp_copy_norm(r_s1, r_end, 1, cb)) {
          allreduce_ar_buf(static_cast<int64_t>(cb) * D, false, 1);
          for (int r = r_s1; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaMemcpyAsync(Rk.d_mtp_x, Rk.d_ar_buf,
                                  static_cast<size_t>(cb) * static_cast<size_t>(D) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, Rk.stream));
            kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, cb, D, Rk.stream);
          }
        }
      }
      run_mqa_dsa(cb, c0 + cb, /*is_prefill_single=*/(cb > 1), sl, c0, 1, 0, /*is_mtp=*/true, r_s1, r_end, 1);
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(cb) * D, Rk.stream);
        kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, cb, D, Rk.stream);
        if (Rk.mtp.shortcut_moe) {
          kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, cb, D, Rk.stream);
        }
      }
      run_latent_moe(cb, 0, /*is_mtp=*/true, r_s1, r_end, 1);
      for (int r = r_s1; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(cb) * D_lat;
        kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(cb) * D, Rk.stream);
        kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, cb, D, Rk.stream);
      }
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r_s1)].dev));
      VX_CK(cudaMemcpyAsync(out_h_f32.data() + static_cast<size_t>(c0) * static_cast<size_t>(D),
                            ranks[static_cast<size_t>(r_s1)].d_h_final, static_cast<size_t>(cb) * static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToHost, ranks[static_cast<size_t>(r_s1)].stream));
      for (int r = r_s1; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
      }
    }
  };

  const auto t0 = std::chrono::steady_clock::now();
  int done_files = 0;
  int skip_files = 0;
  uint64_t total_rows_done = 0;
  bool verified_first = false;

  for (size_t fi = 0; fi < files.size(); ++fi) {
    const std::string& p = files[fi];
    if (p.size() <= 6 || p.compare(p.size() - 6, 6, ".d2tap") != 0) {
      ++skip_files;
      continue;
    }
    const std::string mp = p.substr(0, p.size() - 6) + ".mtphid";
    std::ifstream f(platform::utf8_path(p), std::ios::binary);
    if (!f.good()) { ++skip_files; continue; }
    char magic[8] = {};
    int32_t hdr[6] = {};
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(hdr), 24);
    if (!f.good() || std::memcmp(magic, "D2TAP02", 7) != 0) { ++skip_files; continue; }
    const int fH = hdr[0];
    const int nlayers = hdr[1];
    const int prompt_len = hdr[2];
    const int total_taps = hdr[3];
    const int total_tokens = hdr[4];
    if (fH != D || nlayers < 6 || nlayers > 64 || total_taps < 2 || total_tokens < 3 ||
        total_taps > 1'000'000 || total_tokens > 1'000'000 || prompt_len < 0 || prompt_len > total_tokens) {
      ++skip_files;
      continue;
    }

    std::vector<int32_t> tokens(static_cast<size_t>(total_tokens));
    std::vector<int32_t> tap_pos(static_cast<size_t>(total_taps));
    std::vector<uint16_t> taps_raw(static_cast<size_t>(total_taps) * static_cast<size_t>(nlayers) * static_cast<size_t>(D));
    f.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    f.read(reinterpret_cast<char*>(tap_pos.data()), static_cast<std::streamsize>(tap_pos.size() * sizeof(int32_t)));
    f.read(reinterpret_cast<char*>(taps_raw.data()), static_cast<std::streamsize>(taps_raw.size() * sizeof(uint16_t)));
    if (!f.good()) { ++skip_files; continue; }

    int max_pos = -1;
    for (int i = 0; i < total_taps; ++i) {
      const int pos = tap_pos[static_cast<size_t>(i)];
      if (pos < 0) {
        fail("mistral5 mtphid-replay: '{}' contains negative tap_pos[{}]={}", p, i, pos);
      }
      max_pos = std::max(max_pos, pos);
    }
    const int max_allowed_rows = cfg.max_context - 1;
    if (total_taps > max_allowed_rows || max_pos >= max_allowed_rows) {
      fail("mistral5 mtphid-replay: '{}' has total_taps={} (max_pos={}) exceeding max_context-1={}; "
           "pass --ctx {} or higher (refusing to truncate output)",
           p, total_taps, max_pos, max_allowed_rows, std::max(total_taps, max_pos + 1) + 1);
    }

    const int l_cap = max_pos + 1;
    std::vector<uint8_t> seen(static_cast<size_t>(l_cap), 0);
    std::vector<float> aligned_final(static_cast<size_t>(l_cap) * static_cast<size_t>(D), 0.0f);
    for (int i = 0; i < total_taps; ++i) {
      const int pos = tap_pos[static_cast<size_t>(i)];
      const uint16_t* src = taps_raw.data() +
          (static_cast<size_t>(i) * static_cast<size_t>(nlayers) + 5ULL) * static_cast<size_t>(D);
      float* dst = aligned_final.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) {
        __half hv;
        std::memcpy(&hv, src + d, sizeof(uint16_t));
        dst[d] = __half2float(hv);
      }
      seen[static_cast<size_t>(pos)] = 1;
    }
    int l_valid = 0;
    while (l_valid < l_cap && seen[static_cast<size_t>(l_valid)]) ++l_valid;
    if (l_valid < l_cap) {
      fail("mistral5 mtphid-replay: '{}' has non-contiguous tap positions (first gap at pos {} of {})",
           p, l_valid, l_cap);
    }
    const int n_rows = std::min(l_valid, total_tokens - 1);
    if (n_rows < 4) { ++skip_files; continue; }
    if (prompt_len > n_rows + 1) {
      fail("mistral5 mtphid-replay: '{}' has prompt_len={} > n_rows+1={} (refusing to write inconsistent header)",
           p, prompt_len, n_rows + 1);
    }

    std::vector<float> h_chunked;
    run_mtp_forward(tokens, aligned_final, n_rows, chunk_cap, h_chunked);

    // Built-in bit-exact & T1-alignment self-check on the first valid file!
    if (!verified_first) {
      verified_first = true;
      const int n_chk = std::min(n_rows, 96);
      std::vector<float> h_seq;
      run_mtp_forward(tokens, aligned_final, n_chk, 1, h_seq);
      double dot = 0.0, na = 0.0, nb = 0.0, max_ad = 0.0;
      for (size_t i = 0; i < h_seq.size(); ++i) {
        const double a = h_chunked[i], b = h_seq[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_ad = std::max(max_ad, std::fabs(a - b));
      }
      const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
      // Also verify MTP LM-head T1 accuracy over generation tokens (proves 0 off-by-one!)
      const int g0 = std::max(0, std::min(prompt_len, n_rows - 2));
      const int g1 = std::min(n_rows - 1, total_tokens - 2);
      int t1_hits = 0, t1_tot = 0;
      if (g1 > g0) {
        const int ng = std::min(g1 - g0, ranks[static_cast<size_t>(r_s1)].logits_rows_cap);
        for (int r = r_s1; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_h_final, h_chunked.data() + static_cast<size_t>(g0) * static_cast<size_t>(D),
                                static_cast<size_t>(ng) * static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        std::vector<int32_t> am;
        run_lm_head(h_ptrs, ng, false, am, nullptr);
        for (int j = 0; j < ng; ++j) {
          if (am[static_cast<size_t>(j)] == tokens[static_cast<size_t>(g0 + j + 2)]) ++t1_hits;
          ++t1_tot;
        }
      }
      std::printf("mistral5 mtphid-replay SELF-CHECK (file0=%s, n_rows=%d, chk=%d): "
                  "chunk_vs_seq cos=%.6f max_abs=%.4e | MTP_T1_acc=%d/%d (%.1f%%)\n",
                  p.c_str(), n_rows, n_chk, cos_sim, max_ad,
                  t1_hits, t1_tot, t1_tot > 0 ? 100.0 * t1_hits / t1_tot : 0.0);
      std::fflush(stdout);
      if (cos_sim < 0.999) {
        fail("mistral5 mtphid-replay: chunk_vs_seq cos_sim={} < 0.999!", cos_sim);
      }
    }

    std::vector<uint8_t> m_valid(static_cast<size_t>(n_rows), 1);
    std::vector<uint16_t> m_hid(static_cast<size_t>(n_rows) * static_cast<size_t>(D));
    for (size_t i = 0; i < m_hid.size(); ++i) {
      const __half hv = __float2half_rn(h_chunked[i]);
      std::memcpy(m_hid.data() + i, &hv, sizeof(uint16_t));
    }

    // Atomic write via same-directory temp file + strict flush/close/size verification so
    // partial writes or ENOSPC never corrupt or overwrite an existing .mtphid file.
    const std::filesystem::path dst_path = platform::utf8_path(mp);
    const std::filesystem::path tmp_path = platform::utf8_path(mp + ".tmp");
    const uint64_t expected_bytes =
        8ULL + 16ULL + static_cast<uint64_t>(m_valid.size()) + static_cast<uint64_t>(m_hid.size()) * sizeof(uint16_t);
    auto cleanup_tmp = [&]() noexcept {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
    };
    {
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      if (!out.good()) {
        cleanup_tmp();
        fail("mistral5 mtphid-replay: cannot open temp output '{}'", mp + ".tmp");
      }
      const char mmagic[8] = {'M', 'T', 'P', 'H', 'I', 'D', '1', '\0'};
      const int32_t mhdr[4] = {D, n_rows, n_rows, prompt_len};
      out.write(mmagic, 8);
      out.write(reinterpret_cast<const char*>(mhdr), 16);
      out.write(reinterpret_cast<const char*>(m_valid.data()), static_cast<std::streamsize>(m_valid.size()));
      out.write(reinterpret_cast<const char*>(m_hid.data()),
                static_cast<std::streamsize>(m_hid.size() * sizeof(uint16_t)));
      out.flush();
      const bool write_ok = out.good();
      out.close();
      if (!write_ok || out.fail()) {
        cleanup_tmp();
        fail("mistral5 mtphid-replay: failed writing/closing '{}'", mp + ".tmp");
      }
    }
    std::error_code fs_ec;
    const uint64_t actual_bytes = std::filesystem::file_size(tmp_path, fs_ec);
    if (fs_ec || actual_bytes != expected_bytes) {
      cleanup_tmp();
      fail("mistral5 mtphid-replay: size mismatch on '{}' (wrote {} bytes, expected {})",
           mp + ".tmp", fs_ec ? 0ULL : actual_bytes, expected_bytes);
    }
    std::filesystem::rename(tmp_path, dst_path, fs_ec);
    if (fs_ec) {
      cleanup_tmp();
      fail("mistral5 mtphid-replay: atomic rename '{}' -> '{}' failed: {}",
           mp + ".tmp", mp, fs_ec.message());
    }
    ++done_files;
    total_rows_done += static_cast<uint64_t>(n_rows);
    if (done_files % 250 == 0 || fi + 1 == files.size()) {
      const double el = ms_since(t0) * 1e-3;
      std::printf("mistral5 mtphid-replay: %d/%zu files (%llu rows, skipped=%d) in %.1fs (%.0f tok/s)\n",
                  done_files, files.size(), static_cast<unsigned long long>(total_rows_done),
                  skip_files, el, el > 0.0 ? static_cast<double>(total_rows_done) / el : 0.0);
      std::fflush(stdout);
    }
  }
  return 0;
}


int Mistral5Engine::Impl::run_kcheck() {
  if (const auto rlist = platform::env_utf8("VX_M5_REPLAY_MTPHID_LIST"); rlist && !rlist->empty()) {
    return replay_mtphid_from_d2tap_list(*rlist);
  }
  auto count_bit_diffs = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> size_t {
    max_abs = 0.0;
    const size_t n = std::min(a.size(), b.size());
    size_t diffs = (a.size() == b.size()) ? 0 : std::max(a.size(), b.size()) - n;
    for (size_t i = 0; i < n; ++i) {
      uint32_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], sizeof(uint32_t));
      std::memcpy(&ub, &b[i], sizeof(uint32_t));
      if (ua != ub) ++diffs;
      max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return diffs;
  };

  // 1. End-to-end smoke & consistency check: compare 4-token chunk prefill vs 4 single-token decodes!
  const std::vector<int32_t> toks = {1, 22177, 1309, 1032};
  const int s_dec = open_slot();
  const int s_pf = open_slot();
  if (s_dec < 0 || s_pf < 0) fail("mistral5 kcheck: need at least 2 slots");

  std::vector<float> lg_dec, lg_pf;
  int32_t am_dec = -1, am_pf = -1;
  for (size_t i = 0; i < toks.size(); ++i) {
    StepOut so;
    decode_batch({{s_dec, toks[i], i + 1 == toks.size()}}, so);
    am_dec = so.argmax[0];
    if (i + 1 == toks.size()) lg_dec = std::move(so.logits[0]);
  }
  prefill(s_pf, toks, true, &lg_pf, &am_pf, false, nullptr);

  double max_diff = 0.0;
  const size_t bit_diffs_4 = count_bit_diffs(lg_dec, lg_pf, max_diff);
  double m_dec = -1e30, m_pf = -1e30;
  for (size_t i = 0; i < lg_dec.size(); ++i) {
    m_dec = std::max(m_dec, static_cast<double>(lg_dec[i]));
    m_pf = std::max(m_pf, static_cast<double>(lg_pf[i]));
  }
  double z_dec = 0.0, z_pf = 0.0;
  for (size_t i = 0; i < lg_dec.size(); ++i) {
    z_dec += std::exp(static_cast<double>(lg_dec[i]) - m_dec);
    z_pf += std::exp(static_cast<double>(lg_pf[i]) - m_pf);
  }
  const double lzd = std::log(z_dec) + m_dec;
  const double lzp = std::log(z_pf) + m_pf;
  double kl = 0.0;
  for (size_t i = 0; i < lg_dec.size(); ++i) {
    const double lp = static_cast<double>(lg_dec[i]) - lzd;
    const double lq = static_cast<double>(lg_pf[i]) - lzp;
    const double p = std::exp(lp);
    if (p > 1e-12) kl += p * (lp - lq);
  }
  std::printf("mistral5 kcheck: 4-tok decode vs prefill: argmax_dec=%d argmax_pf=%d bit_diffs=%zu max_abs_diff=%.4e kl=%.4e\n",
              am_dec, am_pf, bit_diffs_4, max_diff, kl);
  close_slot(s_dec);
  close_slot(s_pf);

  // In exact/reproducible modes, require bit-identical logits (bit_diffs == 0).
  // In default mode, non-deterministic KS=4 Split-K atomicAdd + FP16 VTQ prefill rounding (~1e-6)
  // can flip a single near-tie in the 512-expert MoE router (measured KL ~1.6e-4, argmax identical),
  // so match vx-prefill --decode-check's KL < 1e-3 gate plus bounded max_abs_diff < 0.5.
  bool ok = (am_dec == am_pf) &&
            (det_mode() ? (bit_diffs_4 == 0) : (kl < 1e-3 && max_diff < 0.5));

  // 2. Reproducible/Exact batch-size invariance gates (P1-09):
  //    (a) 65-row vs 69-row identical prefix prefill row[64] bitwise invariance (crosses 64-row MoE chunk & KS/R_BLK boundaries)
  //    (b) Single-request (R=1) vs multi-request (R=2..3, mixed positions) batched decode bitwise invariance
  if (det_mode()) {
    if (cfg.max_context >= 69) {
      const int32_t tok_mod = std::max(2, std::min(V - 1, 32000));
      std::vector<int32_t> toks69(69);
      toks69[0] = 1;
      for (int i = 1; i < 69; ++i) toks69[static_cast<size_t>(i)] = 1 + ((i * 997 + 13) % tok_mod);
      std::vector<int32_t> toks65(toks69.begin(), toks69.begin() + 65);

      const int s65 = open_slot();
      const int s69 = open_slot();
      if (s65 < 0 || s69 < 0) fail("mistral5 kcheck: need at least 2 slots for 65-vs-69 invariance check");
      std::vector<float> lg65;
      int32_t am65 = -1;
      prefill(s65, toks65, true, &lg65, &am65, false, nullptr);
      std::vector<std::vector<float>> all69;
      prefill(s69, toks69, false, nullptr, nullptr, true, &all69);
      double max_d65 = 0.0;
      const size_t diff_65_69 =
          (all69.size() > 64) ? count_bit_diffs(lg65, all69[64], max_d65) : static_cast<size_t>(V);
      std::printf("mistral5 kcheck: reproducible 65-vs-69 prefix row[64]: bit_diffs=%zu max_abs_diff=%.4e\n",
                  diff_65_69, max_d65);
      close_slot(s65);
      close_slot(s69);
      if (diff_65_69 != 0) ok = false;
    }

    const int multi_r = std::min(3, cfg.max_requests);
    if (multi_r >= 2 && cfg.max_context >= 16) {
      std::vector<int> mslots;
      mslots.reserve(static_cast<size_t>(multi_r));
      for (int m = 0; m < multi_r; ++m) {
        const int sl = open_slot();
        if (sl < 0) fail("mistral5 kcheck: failed to open slot for multi-request invariance check");
        mslots.push_back(sl);
      }
      // Offset sibling slots to distinct positions before concurrent batched decode with toks[0..3]
      prefill(mslots[1], {1, 500, 1200, 2345}, false, nullptr, nullptr, false, nullptr);
      if (multi_r >= 3) {
        prefill(mslots[2], {1, 888, 999, 1001, 2002, 3003}, false, nullptr, nullptr, false, nullptr);
      }
      std::vector<float> lg_multi;
      int32_t am_multi = -1;
      for (size_t i = 0; i < toks.size(); ++i) {
        std::vector<StepRowIn> batch;
        batch.push_back({mslots[0], toks[i], i + 1 == toks.size()});
        batch.push_back({mslots[1], static_cast<int32_t>(300 + i), false});
        if (multi_r >= 3) batch.push_back({mslots[2], static_cast<int32_t>(700 + i), false});
        StepOut so;
        decode_batch(batch, so);
        am_multi = so.argmax[0];
        if (i + 1 == toks.size()) lg_multi = std::move(so.logits[0]);
      }
      double max_dm = 0.0;
      const size_t diff_multi = count_bit_diffs(lg_dec, lg_multi, max_dm);
      std::printf("mistral5 kcheck: reproducible R=1 vs R=%d mixed-pos decode: argmax=%d bit_diffs=%zu max_abs_diff=%.4e\n",
                  multi_r, am_multi, diff_multi, max_dm);
      for (int sl : mslots) close_slot(sl);
      if (diff_multi != 0 || am_multi != am_dec) ok = false;
    }
  }
  return ok ? 0 : 2;
}

}  // namespace vx::mistral5::vtq_mod
