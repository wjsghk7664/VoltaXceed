// Mistral 5 Volta sm_70 engine TU (decode): MTP KV warmup, unified trunk forward, chunked prefill, CUDA-Graph fast passes, and batched decode.
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

namespace vx::mistral5::vtq_mod {


// Emits WideResWrite(wr, u1, u2) fused with next_l's input [Dual]Read_RMSNorm (or plain write at Stage 0 boundary,
// or final readout if next_l == n_layer).
void Mistral5Engine::Impl::enqueue_wide_res_write_and_next(RankCtx& Rk, const WideResWeights& wr,
                                     const float* u1, const float* u2,
                                     int next_l, int R) {
  if (next_l < Rk.layer_end) {
    const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
    const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
    if (nlw.ffn_kind == model::FfnKind::MoE && nlw.moe.shortcut_moe) {
      kern::launch_m5_wide_res_write_dual_read_rmsnorm(
          Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
          nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
          rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
    } else {
      kern::launch_m5_wide_res_write_read_rmsnorm(
          Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
          rms_eps, Rk.d_x_mix, R, D, Rk.stream);
    }
  } else if (next_l < hp.n_layer) {
    // End of Stage 0 (next_l == pp_split): commit wide residual into d_streams for PP handoff!
    kern::launch_m5_wide_res_write(
        Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
        wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2, R, D, Rk.stream);
  } else {
    kern::launch_m5_wide_res_write_read_rmsnorm(
        Rk.d_streams, wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
        wr.write_w[0], wr.write_w[1], wr.write_w[2], u1, u2,
        Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm,
        rms_eps, Rk.d_h_final, R, D, Rk.stream);
  }
}

bool Mistral5Engine::Impl::enqueue_rank_fused_ar_wide_res_to_ffn(RankCtx& Rk, const LayerWeights& lw, int R, int& sync_id) {
  if (Rk.s_world <= 1) return false;
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R);
  if (!plan.is_fused()) return false;
  if (sync_id >= 256) {
    kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
    sync_id = 0;
  }
  const int sid = sync_id++;
  const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
  kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
      ll8_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
      Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
      Rk.d_ar_buf, Rk.d_streams,
      lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
      lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
      lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2], fnw, Rk.d_x_ffn,
      0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
  return true;
}

bool Mistral5Engine::Impl::enqueue_rank_fused_ar_wide_res_to_next(RankCtx& Rk, const WideResWeights& wr,
                                                                  int next_l, int R, int& sync_id) {
  if (Rk.s_world <= 1) return false;
  if (next_l >= Rk.layer_end && next_l < hp.n_layer) return false;  // Stage 0 boundary
  const bool next_is_moe = (next_l < Rk.layer_end) &&
                           (Rk.layers[static_cast<size_t>(next_l)].ffn_kind == model::FfnKind::MoE) &&
                           Rk.layers[static_cast<size_t>(next_l)].moe.shortcut_moe &&
                           (Rk.layers[static_cast<size_t>(next_l)].moe.sc_norm != nullptr);
  const M5CollectivePlan plan = plan_fused_ar(
      next_is_moe ? M5CollectiveOp::WideResDualNorm : M5CollectiveOp::WideResSingleNorm, R);
  if (!plan.is_fused()) return false;
  if (sync_id >= 256) {
    kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
    sync_id = 0;
  }
  const int sid = sync_id++;
  if (next_l < Rk.layer_end) {
    const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
    const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
    if (next_is_moe) {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          ll8_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
          nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc,
          rms_eps, R, D, Rk.stream);
    } else {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          ll8_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
          0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
  } else {
    kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
        ll8_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_streams,
        wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
        wr.write_w[0], wr.write_w[1], wr.write_w[2],
        Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final,
        0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
  }
  return true;
}


// ---- MTP KV-Only Warmup (CUDA-Graph-accelerated for commit_chains & decode, eager fallback for prefill!) ----
void Mistral5Engine::Impl::mtp_warmup_kv_pairs_graph(FastPassKind gkind, const std::vector<int32_t>& tokens,
                               const std::vector<int32_t>& slot_ids,
                               const std::vector<int32_t>& mtp_pos_ids,
                               const std::vector<int32_t>* ver_row_ids) {
  const int R = static_cast<int>(tokens.size());
  if (!mtp_mf || R <= 0) return;
  const int r_beg = s1_beg();
  const int r_end = tp_end();
  if (warmup_h2d_inflight) {
    for (int r = r_beg; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].warmup_h2d_done));
    }
    warmup_h2d_inflight = false;
  }
  const GraphKey key{static_cast<int>(gkind), R, 0, 0, 0, 0, 0, 0};
  const bool det = det_mode();
  const int wm_sid = (gkind == FastPassKind::MtpWarmupSlot) ? 2 : 3;
  const GraphEntry& entry = capture_or_get_graph(key, r_beg, r_end, [&](int, RankCtx& Rk) {
    const float* h_prev = Rk.d_h_final_ver;
    if (gkind == FastPassKind::MtpWarmupSlot) {
      kern::launch_m5_gather_rows(Rk.d_slot_h_final, Rk.d_slot_ids, Rk.d_h_final, R, D, Rk.stream);
      h_prev = Rk.d_h_final;
    } else if (gkind == FastPassKind::MtpWarmupVerIdx) {
      kern::launch_m5_gather_rows(Rk.d_h_final_ver, Rk.d_chain_offs, Rk.d_h_final, R, D, Rk.stream);
      h_prev = Rk.d_h_final;
    }
    kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev, Rk.mtp.norm_h,
                                    rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
    if (Rk.mtp.proj_tp_sharded && Rk.s_world > 1) {
      // Wave 6A Rank #2: TP-4 column-sharded mtp.proj with disjoint ring slot (2 for Slot, 3 for Ver) -> zero pre-MTP sync!
      kern::launch_m5_linear(nullptr, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                             Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                             R, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                     Rk.d_ll8_epoch, ll8_stride, Rk.stream);
      const M5CollectivePlan proj_plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R);
      if (proj_plan.is_fused()) {
        kern::launch_m5_ll16_bf16_ar_copy_rmsnorm(
            ll8_peers, Rk.s_rank, Rk.s_world, proj_plan.use_ll16_bf16,
            Rk.d_ll8_epoch, wm_sid, ll8_stride, Rk.d_row_bars, proj_plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, Rk.d_x_mix, rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                      Rk.d_ll8_epoch, wm_sid, ll8_stride, Rk.d_ar_buf,
                                      static_cast<int64_t>(R) * D, Rk.stream, ll8_pack_mode);
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      }
    } else {
      launch_linear(Rk, Rk.mtp.proj, Rk.d_mtp_cat, Rk.d_mtp_x, R, 2 * D, D, false, det);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
    }
    enqueue_mqa_qkv_idx(Rk, Rk.mtp.mqa, R, det, /*kv_only=*/true);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                              Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, kv_mode, Rk.stream);
  });

  for (int i = 0; i < R; ++i) {
    int32_t tok = tokens[static_cast<size_t>(i)];
    if (tok < 0 || tok >= V) tok = 0;
    const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
    float* dst = h_warmup_emb_pinned + static_cast<size_t>(i) * D;
    if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
    } else {
      quant::dequant_row(tok_embd_type, row_p, dst, D);
    }
  }
  int32_t* wm_sids = h_warmup_meta_pinned;
  int32_t* wm_pids = h_warmup_meta_pinned + kLl8MaxRows;
  int32_t* wm_vids = h_warmup_meta_pinned + 2 * kLl8MaxRows;
  std::memcpy(wm_sids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
  std::memcpy(wm_pids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));
  const bool has_vids = (gkind == FastPassKind::MtpWarmupVerIdx && ver_row_ids != nullptr &&
                         static_cast<int>(ver_row_ids->size()) == R);
  if (has_vids) {
    std::memcpy(wm_vids, ver_row_ids->data(), static_cast<size_t>(R) * sizeof(int32_t));
  }
  const size_t emb_bytes = static_cast<size_t>(R) * D * sizeof(float);
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_emb, h_warmup_emb_pinned, emb_bytes, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, wm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, wm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    if (has_vids) {
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, wm_vids, static_cast<size_t>(R) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
    VX_CK(cudaEventRecord(Rk.warmup_h2d_done, Rk.stream));
    VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
  }
  warmup_h2d_inflight = true;
}


void Mistral5Engine::Impl::mtp_warmup_kv_pairs(const std::vector<int32_t>& tokens,
                         const std::vector<int32_t>& slot_ids,
                         const std::vector<int32_t>& mtp_pos_ids,
                         const float* const* h_prev_per_rank) {
  if (!mtp_mf || tokens.empty()) return;
  const int R = static_cast<int>(tokens.size());
  const int r_beg = s1_beg();
  const int r_end = tp_end();
  const bool det = det_mode();
  const bool proj_tp = ranks[static_cast<size_t>(r_beg)].mtp.proj_tp_sharded && (r_end - r_beg > 1);
  if (proj_tp) begin_ll8_pass();
  gather_embeddings_to_gpus(tokens, r_beg, r_end, pp_hybrid);
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, mtp_pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, h_prev_per_rank[r], Rk.mtp.norm_h,
                                    rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
    if (proj_tp) {
      kern::launch_m5_linear(&Rk.cublas, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                             Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                             R, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      launch_linear(Rk, Rk.mtp.proj, Rk.d_mtp_cat, Rk.d_mtp_x, R, 2 * D, D, false, det);
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
    }
  }
  if (proj_tp) {
    if (!try_eager_fused_ar_mtp_copy_norm(r_beg, r_end, 1, R)) {
      allreduce_ar_buf(static_cast<int64_t>(R) * D, false, 1);
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      }
    }
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    enqueue_mqa_qkv_idx(Rk, Rk.mtp.mqa, R, det, /*kv_only=*/true);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, Rk.mtp.mqa.idx_k_norm_w, Rk.mtp.mqa.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              Rk.d_mtp_kv_k, Rk.d_mtp_kv_v, Rk.d_mtp_idx_k,
                              Rk.d_mtp_kv_k_scale, Rk.d_mtp_kv_v_scale,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, 1, 0, kv_mode, Rk.stream);
  }
}


// ---- Unified Trunk Forward Pass (Stage-aware: supports both single-stage TP+EP and 1+4 PP-Hybrid!) ----

bool Mistral5Engine::Impl::can_use_segmented_graphs(RunMode mode, int R) const {
  if (!seg_graphs_enabled || pp_hybrid || dflash2_sess != nullptr) return false;
  if (tp_end() > 1 && !ll8_enabled) return false;
  if (mode != RunMode::Decode && mode != RunMode::Verify) return false;
  if (R <= 0 || R >= 16 || n_moe <= 0) return false;
  if (!remote_all_vram_2server || !remote_aux_active || !remote_aux || !remote_aux->is_ready()) return false;
  if (static_cast<int>(layer_is_remote_global.size()) != hp.n_layer) return false;
  const RankCtx& RL = ranks[0];
  if (!RL.route_stream || !RL.copy_stream || !RL.sc_ready || !RL.router_ready || !RL.d2h_ready || !RL.d_q8_x_route ||
      !RL.h_cpu_z_in || !RL.d_remote_z_out || !RL.d_remote_z_out_f16) {
    return false;
  }
  const int r_tp_end = tp_end();
  for (int r = 0; r < W; ++r) {
    if (R * K_top > ranks[static_cast<size_t>(r)].max_cells_cap) return false;
  }
  for (int l = 0; l < hp.n_layer; ++l) {
    if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
    if (layer_is_remote_global[static_cast<size_t>(l)].empty()) return false;
    const MoeLayerWeights& m0 = RL.layers[static_cast<size_t>(l)].moe;
    if (!m0.shortcut_moe || m0.gate_inp.lora_slot >= 0 || m0.routed_down.lora_slot >= 0) return false;
    for (int r = 0; r < W; ++r) {
      const MoeLayerWeights& mr = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(l)].moe;
      if (!mr.has_gpu_static_table() || !mr.vram_slot.empty()) return false;
    }
  }
  if (ep_aux) {
    for (int r = 0; r < r_tp_end; ++r) {
      if (ranks[static_cast<size_t>(r)].owns_ep_aux_peers && !ranks[static_cast<size_t>(r)].d_ep_epoch) return false;
    }
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      const RankCtx& RA = ranks[static_cast<size_t>(ar)];
      if (!RA.d_ep_epoch || !RA.d_ep_in_ring || !RA.d_ep_out_ring || !RA.d_ep_in_ring_tx || !RA.d_ep_out_ring_tx) {
        return false;
      }
    }
  }
  return true;
}


void Mistral5Engine::Impl::run_trunk_stage_body_segmented_graphs(RunMode mode, int R, int max_kv_len, int n_chains) {
  const bool is_verify = (mode == RunMode::Verify);
  const bool need_sparse = (max_kv_len > idx_topk);
  const int r_tp_end = tp_end();
  if (need_sparse) {
    for (int r = 0; r < r_tp_end; ++r) {
      if (ranks[static_cast<size_t>(r)].n_mqa_local > 0) {
        ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
      }
    }
  }

  const SegGraphKey key{static_cast<int>(mode), R, n_chains, need_sparse ? 1 : 0};
  auto it = seg_graph_cache.find(key);
  if (it == seg_graph_cache.end()) {
    SegPassEntry entry{};
    auto destroy_seg_entry = [&](SegPassEntry& e) noexcept {
      auto kill_exec = [&](int r_idx, cudaGraphExec_t& ex) {
        if (ex) {
          if (r_idx >= 0 && r_idx < W && ranks[static_cast<size_t>(r_idx)].dev_initialized) {
            (void)cudaSetDevice(ranks[static_cast<size_t>(r_idx)].dev);
          }
          cudaGraphExecDestroy(ex);
          ex = nullptr;
        }
      };
      for (int r = 0; r < W; ++r) kill_exec(r, e.init[r]);
      for (auto& seg : e.moe_segs) {
        kill_exec(0, seg.route_rl);
        for (int r = 0; r < W; ++r) {
          kill_exec(r, seg.route[r]);
          kill_exec(r, seg.mix[r]);
          kill_exec(r, seg.moe_local[r]);
          kill_exec(r, seg.mix_moe[r]);
          kill_exec(r, seg.post[r]);
        }
      }
      e.moe_segs.clear();
    };

    auto capture_on_stream = [&](int dev, cudaStream_t st_cap, cudaGraphExec_t& dst_exec, auto&& record_fn) {
      VX_CK(cudaSetDevice(dev));
      VX_CK(cudaStreamSynchronize(st_cap));
      VX_CK(cudaStreamBeginCapture(st_cap, cudaStreamCaptureModeThreadLocal));
      cudaGraph_t g = nullptr;
      try {
        record_fn();
        VX_CK(cudaStreamEndCapture(st_cap, &g));
        VX_CK(cudaGraphInstantiate(&dst_exec, g, nullptr, nullptr, 0));
        VX_CK(cudaGraphDestroy(g));
        g = nullptr;
      } catch (...) {
        if (g) {
          cudaGraphDestroy(g);
        } else {
          cudaGraph_t tmp_g = nullptr;
          if (cudaStreamEndCapture(st_cap, &tmp_g) == cudaSuccess && tmp_g) {
            cudaGraphDestroy(tmp_g);
          }
          (void)cudaGetLastError();
        }
        throw;
      }
    };

    auto enqueue_non_moe_layer = [&](RankCtx& Rk, int r, int l, int& r_sid, bool& next_ready, bool& fin_ready) {
      const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      const bool is_gdp = lw.is_gdp;
      const model::FfnKind fk = lw.ffn_kind;
      const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;
      if (!next_ready) {
        kern::launch_m5_wide_res_read_rmsnorm(
            Rk.d_streams, lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2],
            anorm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
      }
      next_ready = false;

      if (is_gdp) {
        const GdpLayerWeights& g = lw.gdp;
        const int conv_C = Rk.H_l * 704;
        enqueue_gdp_qkv_ab(Rk, g, R, false);
        const bool use_fused_conv = fused_gdp_conv_enabled && (Rk.d_gdp_norm_bar != nullptr) &&
                                    (!is_verify || Rk.d_gdp_qkv_ver != nullptr);
        if (use_fused_conv) {
          kern::launch_m5_gdp_conv_chain_fused(
              Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, is_verify ? Rk.d_gdp_qkv_ver : nullptr,
              Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf, g.ssm_a, g.dt_bias, g.ssm_norm,
              rms_eps, decay_min, Rk.H_l,
              Rk.d_gdp_S, is_verify ? Rk.d_gdp_S_ver : nullptr,
              Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
              n_chains, is_verify ? max_verify_chain : 1,
              Rk.n_gdp_local, lw.mixer_idx, !is_verify,
              Rk.d_u_gdp, Rk.stream, R, Rk.d_gdp_norm_bar);
        } else if (!is_verify) {
          kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                          Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R,
                                          Rk.d_gdp_norm_bar);
        } else {
          kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                          Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                          Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, false, Rk.d_u_gdp,
                                          Rk.stream, R, Rk.d_gdp_norm_bar);
        }
        launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, false);
      } else {
        enqueue_mqa_dsa_rank(r, R, need_sparse, Rk.n_mqa_local, l, false);
      }

      bool ffn_in_ready = false;
      if (Rk.s_world > 1) {
        if (fk == model::FfnKind::DenseReLU2) {
          if (enqueue_rank_fused_ar_wide_res_to_ffn(Rk, lw, R, r_sid)) {
            ffn_in_ready = true;
          } else {
            if (r_sid >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                             Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              r_sid = 0;
            }
            const int sid = r_sid++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        } else {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.attn_wr, l + 1, R, r_sid)) {
            if (l + 1 < hp.n_layer) next_ready = true;
            else fin_ready = true;
          } else {
            if (r_sid >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                             Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              r_sid = 0;
            }
            const int sid = r_sid++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        }
      } else if (fk == model::FfnKind::DenseReLU2) {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams,
            lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
            lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
            Rk.d_ar_buf, nullptr,
            lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
            lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        ffn_in_ready = true;
      } else {
        enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
        if (l + 1 < hp.n_layer) next_ready = true;
        else fin_ready = true;
      }

      if (fk == model::FfnKind::DenseReLU2) {
        if (!ffn_in_ready) {
          kern::launch_m5_wide_res_read_rmsnorm(
              Rk.d_streams, lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        }
        launch_linear(Rk, lw.dense.ffn_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.F_l, false, false);
        kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
        launch_linear(Rk, lw.dense.ffn_down, Rk.d_ff_h, Rk.d_ar_buf, R, Rk.F_l, D, false, false);
        if (Rk.s_world > 1) {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.ffn_wr, l + 1, R, r_sid)) {
            if (l + 1 < hp.n_layer) next_ready = true;
            else fin_ready = true;
          } else {
            if (r_sid >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                             Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              r_sid = 0;
            }
            const int sid = r_sid++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (l + 1 < hp.n_layer) next_ready = true;
          else fin_ready = true;
        }
      }
    };

    std::vector<int> moe_layers;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) moe_layers.push_back(l);
    }

    try {
      // Sync all secondary streams before capturing.
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (Rk.route_stream) VX_CK(cudaStreamSynchronize(Rk.route_stream));
        if (Rk.copy_stream) VX_CK(cudaStreamSynchronize(Rk.copy_stream));
        if (Rk.shared_stream) VX_CK(cudaStreamSynchronize(Rk.shared_stream));
      }

      int sync_id = 0;
      const int l0 = moe_layers.front();
      // 1. Capture SegInit (d_ep_epoch bump on owners+aux, leading non-MoE layers 0..l0-1, dual-read for l0)
      int init_sync_out = 0;
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        int r_sid = sync_id;
        capture_on_stream(Rk.dev, Rk.stream, entry.init[r], [&]() {
          if (Rk.is_ep_aux) {
            kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
            return;
          }
          if (ep_aux && Rk.owns_ep_aux_peers) {
            kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
          }
          bool next_ready = false;
          bool fin_ready = false;
          for (int nl = 0; nl < l0; ++nl) {
            enqueue_non_moe_layer(Rk, r, nl, r_sid, next_ready, fin_ready);
          }
          if (!next_ready) {
            const LayerWeights& lw0 = Rk.layers[static_cast<size_t>(l0)];
            const float* anorm0 = lw0.is_gdp ? lw0.gdp.attn_norm : lw0.mqa.attn_norm;
            kern::launch_m5_wide_res_dual_read_rmsnorm(
                Rk.d_streams,
                lw0.attn_wr.read_w[0], lw0.attn_wr.read_w[1], lw0.attn_wr.read_w[2], anorm0,
                lw0.sc_read_w[0], lw0.sc_read_w[1], lw0.sc_read_w[2], lw0.moe.sc_norm,
                rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
          }
        });
        if (r == 0) init_sync_out = r_sid;
      }
      sync_id = init_sync_out;

      // 2. Capture 4 segments per MoE layer: SegRoute[l], SegMix[l], SegMoELocal[l], SegPostMoE[l]
      static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
      const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
      const int n_cells = R * K_top;
      const int n_xq_u32 = R * (D_lat >> 7) * 36;
      int ep_sid = 0;
      entry.moe_segs.resize(moe_layers.size());
      for (size_t mi = 0; mi < moe_layers.size(); ++mi) {
        const int l = moe_layers[mi];
        const int l_next_end = (mi + 1 < moe_layers.size()) ? moe_layers[mi + 1] : hp.n_layer;
        const bool bump_ep = (ep_aux && ep_sid >= 256);
        if (bump_ep) ep_sid = 0;
        const int cur_ep_sid = ep_aux ? ep_sid++ : -1;
        SegMoeGraphs& seg = entry.moe_segs[mi];
        seg.layer_idx = l;
        seg.ep_sid = cur_ep_sid;
        const bool use_tp_route_seg = ranks[0].layers[static_cast<size_t>(l)].moe.route_tp_sharded && (r_tp_end > 1);
        seg.merged_mix_moe = use_tp_route_seg;

        auto enqueue_moe_layer_mixer = [&](RankCtx& Rk, int r, int& r_sid) {
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          if (lw.is_gdp) {
            const GdpLayerWeights& g = lw.gdp;
            const int conv_C = Rk.H_l * 704;
            enqueue_gdp_qkv_ab(Rk, g, R, false);
            const bool use_fused_conv = fused_gdp_conv_enabled && (Rk.d_gdp_norm_bar != nullptr) &&
                                        (!is_verify || Rk.d_gdp_qkv_ver != nullptr);
            if (use_fused_conv) {
              kern::launch_m5_gdp_conv_chain_fused(
                  Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, is_verify ? Rk.d_gdp_qkv_ver : nullptr,
                  Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf, g.ssm_a, g.dt_bias, g.ssm_norm,
                  rms_eps, decay_min, Rk.H_l,
                  Rk.d_gdp_S, is_verify ? Rk.d_gdp_S_ver : nullptr,
                  Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                  n_chains, is_verify ? max_verify_chain : 1,
                  Rk.n_gdp_local, lw.mixer_idx, !is_verify,
                  Rk.d_u_gdp, Rk.stream, R, Rk.d_gdp_norm_bar);
            } else if (!is_verify) {
              kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                              Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream,
                                              R, Rk.d_gdp_norm_bar);
            } else {
              kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                              Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                              n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                              Rk.d_qkv_conv, Rk.stream);
              kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                              g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                              Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs,
                                              Rk.d_chain_lens, n_chains, max_verify_chain, Rk.n_gdp_local,
                                              lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R, Rk.d_gdp_norm_bar);
            }
            launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, false);
          } else {
            enqueue_mqa_dsa_rank(r, R, need_sparse, Rk.n_mqa_local, l, false);
          }
          if (Rk.s_world > 1) {
            if (!enqueue_rank_fused_ar_wide_res_to_ffn(Rk, lw, R, r_sid)) {
              if (r_sid >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                               Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                r_sid = 0;
              }
              const int sid = r_sid++;
              kern::launch_m5_ll8_allreduce_wide_res_write(
                  ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                  Rk.d_ar_buf, Rk.d_streams,
                  lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                  lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                  R, D, Rk.stream, ll8_pack_mode);
              kern::launch_m5_wide_res_read_rmsnorm(
                  Rk.d_streams, lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                  lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
            }
          } else {
            kern::launch_m5_wide_res_write_read_rmsnorm(
                Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                Rk.d_ar_buf, nullptr,
                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
          }
        };

        if (use_tp_route_seg) {
          // Wave 6A Rank #3 + Rank #4: TP-4 sharded SegRoute[l] -> tiny copy_stream D2H + merged SegMixMoE[l]!
          // Both RemoteAux AND PCIeAux start concurrently BEFORE Mixer even begins, eliminating 144 launches/step!
          int rt_sync_out = sync_id;
          for (int r = 0; r < r_tp_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            int r_sid = sync_id;
            capture_on_stream(Rk.dev, Rk.stream, seg.route[r], [&]() {
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
              enqueue_seg_route_shard_rank(Rk, m, Rk.d_x_sc, R, false, Rk.stream, Rk.d_q8_x, nullptr);
              if (r_sid >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                               Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                r_sid = 0;
              }
              const int rsid = r_sid++;
              kern::launch_m5_ll8_allgather_route_f32(
                  ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, rsid, ll8_stride,
                  Rk.d_router_logits, E, Rk.d_z_in, D_lat, R, Rk.stream);
              if (r == 0) {
                kern::launch_m5_router_topk(Rk.d_router_logits, m.exp_bias, R, E, K_top,
                                            bias_in_logits, weights_norm, routed_scale,
                                            Rk.d_top_ids, Rk.d_top_w, Rk.stream);
              }
            });
            if (r == 0) rt_sync_out = r_sid;
          }
          sync_id = rt_sync_out;

          {
            RankCtx& RL = ranks[0];
            capture_on_stream(RL.dev, RL.copy_stream, seg.route_rl, [&]() {
              VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(n_cells) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, RL.copy_stream));
              VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(n_cells) * sizeof(float),
                                    cudaMemcpyDeviceToHost, RL.copy_stream));
              VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes,
                                    cudaMemcpyDeviceToHost, RL.copy_stream));
            });
          }

          int mix_sync_out = sync_id;
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            int r_sid = sync_id;
            capture_on_stream(Rk.dev, Rk.stream, seg.mix_moe[r], [&]() {
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
              if (Rk.is_ep_aux) {
                if (bump_ep) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
                kern::launch_m5_ep_aux_recv_in(Rk.d_ep_in_ring, Rk.ep_aux_ring_is_host,
                                               Rk.d_ep_epoch, cur_ep_sid, ep_in_stride,
                                               Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                               n_cells, n_xq_u32, Rk.d_ar_buf, R * D_lat, Rk.stream);
                if (m.layer_max_ff > 0) {
                  kern::launch_m5_moe_bucket_resident(
                      Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
                      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
                      m.is_ragged ? m.d_exp_ff_loc : nullptr,
                      m.is_ragged ? m.d_vram_up_off : nullptr,
                      m.is_ragged ? m.d_vram_dn_off : nullptr,
                      m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                      m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                      m.d_static_up_ptr, m.d_static_dn_ptr);
                  enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, false, false);
                }
                kern::launch_m5_ep_aux_push_out(Rk.d_ep_out_ring_tx, Rk.d_ep_epoch, cur_ep_sid, ep_out_stride,
                                                Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
                return;
              }
              const bool pushed_ep_early = (ep_aux && Rk.owns_ep_aux_peers);
              if (pushed_ep_early) {
                if (bump_ep) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
                if (r > 0) {
                  kern::launch_m5_router_topk(Rk.d_router_logits, m.exp_bias, R, E, K_top,
                                              bias_in_logits, weights_norm, routed_scale,
                                              Rk.d_top_ids, Rk.d_top_w, Rk.stream);
                }
                kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
                for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                  const RankCtx& RA = ranks[static_cast<size_t>(ar)];
                  if (RA.ep_owner_rank != r) continue;
                  kern::launch_m5_ep_aux_push_in(RA.d_ep_in_ring_tx, Rk.d_ep_epoch, cur_ep_sid, ep_in_stride,
                                                 Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq, n_cells, n_xq_u32, Rk.stream);
                }
              }
              enqueue_moe_layer_mixer(Rk, r, r_sid);
              if (r == 0 || pushed_ep_early) {
                VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));
                if (m.layer_max_ff > 0) {
                  kern::launch_m5_moe_bucket_resident(
                      Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
                      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
                      m.is_ragged ? m.d_exp_ff_loc : nullptr,
                      m.is_ragged ? m.d_vram_up_off : nullptr,
                      m.is_ragged ? m.d_vram_dn_off : nullptr,
                      m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                      m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                      m.d_static_up_ptr, m.d_static_dn_ptr);
                }
                if (!pushed_ep_early) {
                  kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
                }
              } else {
                kern::launch_m5_router_topk_bucket_resident(
                    Rk.d_router_logits, m.exp_bias, R, E, K_top,
                    bias_in_logits, weights_norm, routed_scale,
                    m.e0, m.E_l, D_lat,
                    m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                    Rk.d_top_ids, Rk.d_top_w,
                    Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                    Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.d_ar_buf, Rk.stream,
                    m.is_ragged ? m.d_exp_ff_loc : nullptr,
                    m.is_ragged ? m.d_vram_up_off : nullptr,
                    m.is_ragged ? m.d_vram_dn_off : nullptr,
                    m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                    m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                    m.d_static_up_ptr, m.d_static_dn_ptr);
                kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
              }
              const bool sh_forked = enqueue_shared_expert_concurrent(Rk, m, R, false);
              enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, false, false);
              if (pushed_ep_early) {
                for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                  const RankCtx& RA = ranks[static_cast<size_t>(ar)];
                  if (RA.ep_owner_rank != r) continue;
                  kern::launch_m5_ep_aux_recv_add(RA.d_ep_out_ring, RA.ep_aux_ring_is_host,
                                                  Rk.d_ep_epoch, cur_ep_sid, ep_out_stride,
                                                  Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
                }
              }
              if (sh_forked) {
                VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
              }
            });
            if (r == 0) mix_sync_out = r_sid;
          }
          sync_id = mix_sync_out;
        } else {
          // 2a. SegRoute[l] on RL.route_stream (gate_inp + router_topk + routed_down + pinned D2H)
          {
            RankCtx& RL = ranks[0];
            const MoeLayerWeights& m0 = RL.layers[static_cast<size_t>(l)].moe;
            capture_on_stream(RL.dev, RL.route_stream, seg.route_rl, [&]() {
              kern::launch_m5_linear(nullptr, m0.gate_inp.type, m0.gate_inp.ptr, RL.d_x_sc, RL.d_router_logits,
                                     R, E, D, D, E, false, false, false, RL.d_q8_x_route, RL.route_stream);
              kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                          bias_in_logits, weights_norm, routed_scale,
                                          RL.d_top_ids, RL.d_top_w, RL.route_stream);
              kern::launch_m5_linear(nullptr, m0.routed_down.type, m0.routed_down.ptr, RL.d_x_sc, RL.d_z_in,
                                     R, D_lat, D, D, D_lat, false, false, false, RL.d_q8_x_route, RL.route_stream);
              VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(n_cells) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, RL.route_stream));
              VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(n_cells) * sizeof(float),
                                    cudaMemcpyDeviceToHost, RL.route_stream));
              VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes,
                                    cudaMemcpyDeviceToHost, RL.route_stream));
            });
          }

          // 2b. SegMix[l] on NVLink ranks 0..r_tp_end-1 (Mixer + Fused AR + WideResWrite + FFN RMSNorm)
          int mix_sync_out = sync_id;
          for (int r = 0; r < r_tp_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            int r_sid = sync_id;
            capture_on_stream(Rk.dev, Rk.stream, seg.mix[r], [&]() {
              enqueue_moe_layer_mixer(Rk, r, r_sid);
            });
            if (r == 0) mix_sync_out = r_sid;
          }
          sync_id = mix_sync_out;

          // 2c. SegMoELocal[l] on ALL W local GPUs (NVLink GPU-bucketing + Direct-PUSH PCIeAux + Concurrent Shared!)
          for (int r = 0; r < W; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            capture_on_stream(Rk.dev, Rk.stream, seg.moe_local[r], [&]() {
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
              if (Rk.is_ep_aux) {
                if (bump_ep) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
                kern::launch_m5_ep_aux_recv_in(Rk.d_ep_in_ring, Rk.ep_aux_ring_is_host,
                                               Rk.d_ep_epoch, cur_ep_sid, ep_in_stride,
                                               Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                               n_cells, n_xq_u32, Rk.d_ar_buf, R * D_lat, Rk.stream);
                if (m.layer_max_ff > 0) {
                  kern::launch_m5_moe_bucket_resident(
                      Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
                      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
                      m.is_ragged ? m.d_exp_ff_loc : nullptr,
                      m.is_ragged ? m.d_vram_up_off : nullptr,
                      m.is_ragged ? m.d_vram_dn_off : nullptr,
                      m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                      m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                      m.d_static_up_ptr, m.d_static_dn_ptr);
                  enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, false, false);
                }
                kern::launch_m5_ep_aux_push_out(Rk.d_ep_out_ring_tx, Rk.d_ep_epoch, cur_ep_sid, ep_out_stride,
                                                Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
                return;
              }
              if (bump_ep && Rk.owns_ep_aux_peers) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
              if (r == 0) {
                VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));
                if (m.layer_max_ff > 0) {
                  kern::launch_m5_moe_bucket_resident(
                      Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
                      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
                      m.is_ragged ? m.d_exp_ff_loc : nullptr,
                      m.is_ragged ? m.d_vram_up_off : nullptr,
                      m.is_ragged ? m.d_vram_dn_off : nullptr,
                      m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                      m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                      m.d_static_up_ptr, m.d_static_dn_ptr);
                }
                kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
              } else {
                launch_linear(Rk, m.gate_inp, Rk.d_x_sc, Rk.d_router_logits, R, D, E, false, false, false);
                kern::launch_m5_router_topk_bucket_resident(
                    Rk.d_router_logits, m.exp_bias, R, E, K_top,
                    bias_in_logits, weights_norm, routed_scale,
                    m.e0, m.E_l, D_lat,
                    m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                    Rk.d_top_ids, Rk.d_top_w,
                    Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                    Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.d_ar_buf, Rk.stream,
                    m.is_ragged ? m.d_exp_ff_loc : nullptr,
                    m.is_ragged ? m.d_vram_up_off : nullptr,
                    m.is_ragged ? m.d_vram_dn_off : nullptr,
                    m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                    m.is_ragged ? Rk.d_exp_cell_nb : nullptr,
                    m.d_static_up_ptr, m.d_static_dn_ptr);
                launch_linear(Rk, m.routed_down, Rk.d_x_sc, Rk.d_z_in, R, D, D_lat, false, false);
                kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
              }
              if (ep_aux && Rk.owns_ep_aux_peers) {
                for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                  const RankCtx& RA = ranks[static_cast<size_t>(ar)];
                  if (RA.ep_owner_rank != r) continue;
                  kern::launch_m5_ep_aux_push_in(RA.d_ep_in_ring_tx, Rk.d_ep_epoch, cur_ep_sid, ep_in_stride,
                                                 Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq, n_cells, n_xq_u32, Rk.stream);
                }
              }
              const bool sh_forked = enqueue_shared_expert_concurrent(Rk, m, R, false);
              enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, false, false);
              if (ep_aux && Rk.owns_ep_aux_peers) {
                for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
                  const RankCtx& RA = ranks[static_cast<size_t>(ar)];
                  if (RA.ep_owner_rank != r) continue;
                  kern::launch_m5_ep_aux_recv_add(RA.d_ep_out_ring, RA.ep_aux_ring_is_host,
                                                  Rk.d_ep_epoch, cur_ep_sid, ep_out_stride,
                                                  Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
                }
              }
              if (sh_forked) {
                VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
              }
            });
          }
        }

        // 2d. SegPostMoE[l] on NVLink ranks 0..r_tp_end-1 (Fused MoE AR+Norm, routed_up, WideResWrite,
        //     all following non-MoE layers l+1..l_next_end-1, and dual-read for next MoE or final readout!)
        int post_sync_out = sync_id;
        for (int r = 0; r < r_tp_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          int r_sid = sync_id;
          capture_on_stream(Rk.dev, Rk.stream, seg.post[r], [&]() {
            const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
            const MoeLayerWeights& m = lw.moe;
            bool norm_fused = false;
            if (Rk.s_world > 1) {
              if (r_sid >= 256) {
                kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                               Rk.d_ll8_epoch, ll8_stride, Rk.stream);
                r_sid = 0;
              }
              const int sid = r_sid++;
              const M5CollectivePlan moe_plan = plan_fused_ar(M5CollectiveOp::MoeRoutedNorm, R);
              if (moe_plan.is_fused()) {
                kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
                    ll8_peers, Rk.s_rank, Rk.s_world, moe_plan.use_ll16_bf16,
                    Rk.d_ll8_epoch, sid, ll8_stride, moe_plan.ctas_per_row,
                    Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, D, Rk.stream);
                norm_fused = true;
              } else {
                kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                              Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_ar_buf,
                                              static_cast<int64_t>(R) * (D_lat + D), Rk.stream, ll8_pack_mode);
              }
            }
            if (!norm_fused) {
              kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
            }
            launch_linear(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D_lat, D, false, false);
            const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
            enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
            bool next_ready = (l + 1 < hp.n_layer);
            bool fin_ready = (l + 1 == hp.n_layer);
            for (int nl = l + 1; nl < l_next_end; ++nl) {
              enqueue_non_moe_layer(Rk, r, nl, r_sid, next_ready, fin_ready);
            }
            if (l_next_end < hp.n_layer && !next_ready) {
              const LayerWeights& nlw = Rk.layers[static_cast<size_t>(l_next_end)];
              const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
              kern::launch_m5_wide_res_dual_read_rmsnorm(
                  Rk.d_streams,
                  nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm,
                  nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm,
                  rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
            } else if (l_next_end == hp.n_layer && !fin_ready) {
              kern::launch_m5_wide_res_read_rmsnorm(
                  Rk.d_streams, Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                  Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
            }
          });
          if (r == 0) post_sync_out = r_sid;
        }
        sync_id = post_sync_out;
      }
      entry.final_sync_id = sync_id;
      it = seg_graph_cache.emplace(key, std::move(entry)).first;
    } catch (...) {
      destroy_seg_entry(entry);
      throw;
    }
  }

  // ---- Execute cached 52L Segmented CUDA Graphs with 100% RemoteAux RoCEv2 overlap! ----
  const SegPassEntry& entry = it->second;
  RankCtx& RL = ranks[0];
  const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
  const int n_cells = R * K_top;

  // 1. Launch SegInit across all W GPUs (aux first so ep_epoch bumps cleanly).
  if (ep_aux) {
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      RankCtx& RA = ranks[static_cast<size_t>(ar)];
      VX_CK(cudaSetDevice(RA.dev));
      VX_CK(cudaGraphLaunch(entry.init[ar], RA.stream));
    }
  }
  for (int r = 0; r < r_tp_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaGraphLaunch(entry.init[r], Rk.stream));
  }

  int16_t rem_slot[512];
  std::fill(std::begin(rem_slot), std::end(rem_slot), static_cast<int16_t>(-1));
  int uniq_ge[512];
  int uniq_cnt[512];
  int uniq_off[512];

  struct SegRemoteGuard {
    M5RemoteAuxClient* client = nullptr;
    bool active = false;
    ~SegRemoteGuard() {
      if (active && client) client->wait_no_throw();
    }
  };

  for (const SegMoeGraphs& seg : entry.moe_segs) {
    if (seg.merged_mix_moe) {
      // A. Launch TP-4 sharded SegRoute[l] across NVLink ranks (~12 us), kick 30 KB D2H on RL.copy_stream,
      //    and IMMEDIATELY launch merged SegMixMoE[l] on ALL W GPUs (zero host bubble before Mixer/LocalMoE!).
      for (int r = 0; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(seg.route[r], Rk.stream));
      }
      VX_CK(cudaSetDevice(RL.dev));
      VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
      VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
      VX_CK(cudaGraphLaunch(seg.route_rl, RL.copy_stream));
      VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));
      if (ep_aux) {
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          VX_CK(cudaSetDevice(RA.dev));
          VX_CK(cudaGraphLaunch(seg.mix_moe[ar], RA.stream));
        }
      }
      for (int r = 0; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(seg.mix_moe[r], Rk.stream));
      }
    } else {
      // A. Kick SegRoute[l] on RL.route_stream (runs in parallel with SegMix[l] on all 4 NVLink GPUs!)
      VX_CK(cudaSetDevice(RL.dev));
      VX_CK(cudaEventRecord(RL.sc_ready, RL.stream));
      VX_CK(cudaStreamWaitEvent(RL.route_stream, RL.sc_ready, 0));
      VX_CK(cudaGraphLaunch(seg.route_rl, RL.route_stream));
      VX_CK(cudaEventRecord(RL.d2h_ready, RL.route_stream));

      // B. Immediately launch SegMix[l] on all NVLink ranks (overlaps 100% with SegRoute[l] + RemoteAux kick!)
      for (int r = 0; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(seg.mix[r], Rk.stream));
      }
    }

    // C. Wait ONLY for tiny route+D2H (completely hidden behind SegMix[l]!) & fire RoCEv2 RemoteAux!
    VX_CK(cudaSetDevice(RL.dev));
    VX_CK(cudaEventSynchronize(RL.d2h_ready));

    const auto& is_rem = layer_is_remote_global[static_cast<size_t>(seg.layer_idx)];
    s3_remote_groups.clear();
    s3_remote_rows.clear();
    s3_remote_w.clear();
    int n_uniq = 0;
    for (int i = 0; i < n_cells; ++i) {
      const int32_t ge = RL.h_top_ids[i];
      if (ge >= 0 && ge < E && is_rem[static_cast<size_t>(ge)] != 0u) {
        if (rem_slot[ge] < 0) {
          rem_slot[ge] = static_cast<int16_t>(n_uniq);
          uniq_ge[n_uniq] = ge;
          uniq_cnt[n_uniq] = 1;
          ++n_uniq;
        } else {
          uniq_cnt[rem_slot[ge]] += 1;
        }
      }
    }

    bool remote_ran = false;
    int remote_rp = 0;
    SegRemoteGuard ra_guard{remote_aux.get(), false};
    if (n_uniq > 0) {
      int tot_rc = 0;
      for (int u = 0; u < n_uniq; ++u) {
        uniq_off[u] = tot_rc;
        s3_remote_groups.push_back({uniq_ge[u], tot_rc, uniq_cnt[u], 0});
        tot_rc += uniq_cnt[u];
      }
      s3_remote_rows.resize(static_cast<size_t>(tot_rc));
      s3_remote_w.resize(static_cast<size_t>(tot_rc));
      for (int row = 0; row < R; ++row) {
        for (int k = 0; k < K_top; ++k) {
          const int idx = row * K_top + k;
          const int32_t ge = RL.h_top_ids[idx];
          if (ge >= 0 && ge < E && rem_slot[ge] >= 0) {
            const int u = rem_slot[ge];
            const int dst = uniq_off[u]++;
            s3_remote_rows[static_cast<size_t>(dst)] = row;
            s3_remote_w[static_cast<size_t>(dst)] = RL.h_top_w[idx];
          }
        }
      }
      for (int u = 0; u < n_uniq; ++u) rem_slot[uniq_ge[u]] = static_cast<int16_t>(-1);

      remote_rp = RL.remote_out_parity;
      RL.remote_out_parity ^= 1;
      if (RL.remote_h2d_inflight[remote_rp]) {
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaEventSynchronize(RL.remote_h2d_done[remote_rp]));
        RL.remote_h2d_inflight[remote_rp] = false;
      }
      remote_ran = true;
      ra_guard.active = true;
      remote_aux->dispatch_async(seg.layer_idx, R, D_lat, RL.h_cpu_z_in,
                                 s3_remote_groups.data(), static_cast<int>(s3_remote_groups.size()),
                                 s3_remote_rows.data(), s3_remote_w.data(), tot_rc,
                                 false, false, false,
                                 RL.h_remote_z_out[remote_rp], nullptr);
    }

    // D. Launch SegMoELocal[l] across ALL W local GPUs when not already merged into seg.mix_moe!
    if (!seg.merged_mix_moe) {
      if (ep_aux) {
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          VX_CK(cudaSetDevice(RA.dev));
          VX_CK(cudaGraphLaunch(seg.moe_local[ar], RA.stream));
        }
      }
      for (int r = 0; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(seg.moe_local[r], Rk.stream));
      }
    }

    // E. Receive RoCEv2 RemoteAux partial sum & fold into RL.d_ar_buf!
    if (remote_ran) {
      ra_guard.active = false;
      bool resp_is_fp16 = false;
      std::string ra_err;
      if (!remote_aux->wait_and_receive(&resp_is_fp16, &ra_err)) {
        fail_device(-1, "mistral5: remote-aux EXEC failed at layer {} (session closed): {}", seg.layer_idx, ra_err);
      }
      VX_CK(cudaSetDevice(RL.dev));
      if (resp_is_fp16) {
        const size_t f16_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(__half);
        VX_CK(cudaMemcpyAsync(RL.d_remote_z_out_f16, RL.h_remote_z_out[remote_rp], f16_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
        RL.remote_h2d_inflight[remote_rp] = true;
        kern::launch_m5_add_f16_inplace(RL.d_ar_buf, RL.d_remote_z_out_f16,
                                        static_cast<int64_t>(R) * D_lat, RL.stream);
      } else {
        VX_CK(cudaMemcpyAsync(RL.d_remote_z_out, RL.h_remote_z_out[remote_rp], z_out_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
        RL.remote_h2d_inflight[remote_rp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_remote_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }

    // F. Launch SegPostMoE[l] across all NVLink ranks (MoE AR+Norm, routed_up, WideRes, non-MoE layers, next dual-read!)
    for (int r = 0; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(seg.post[r], Rk.stream));
    }
  }

  st.expert_cells += static_cast<uint64_t>(R) * static_cast<uint64_t>(K_top) *
                     static_cast<uint64_t>(entry.moe_segs.size());
  ll8_next_slot = entry.final_sync_id & 3;
  ll8_eager_pending = true;
}


// Executes trunk layers [l_beg, l_end) on ranks [r_beg, r_end) (assumes d_streams and metadata are already ready!).
void Mistral5Engine::Impl::run_trunk_stage_body(int stage_id, RunMode mode, int R, int max_kv_len, int n_chains,
                          int pf_slot, int pf_pos0) {
  if (stage_id == 0 && can_use_segmented_graphs(mode, R)) {
    run_trunk_stage_body_segmented_graphs(mode, R, max_kv_len, n_chains);
    return;
  }
  const int r_beg = (pp_hybrid && stage_id == 1) ? 1 : 0;
  const int r_end = (pp_hybrid && stage_id == 0) ? 1 : tp_end();
  const int l_beg = ranks[static_cast<size_t>(r_beg)].layer_beg;
  const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
  const bool is_final_stage = ranks[static_cast<size_t>(r_beg)].owns_head_and_mtp;
  const int prof_r = s1_beg();

  bool next_attn_ready = false;
  bool final_ready = false;
  int vxp_moe_layers = 0;
  if (vx_profile_on && is_final_stage) {
    vxp_begin_step(mode == RunMode::Prefill);
  }
  for (int l = l_beg; l < l_end; ++l) {
    if (vx_profile_on && vxp.in_step) vxp.cur_layer = l;
    struct LookaheadScopeGuard {
      Impl* self;
      ~LookaheadScopeGuard() { self->cancel_sc_lookahead(); }
    } la_guard{this};
    const bool is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
    const model::FfnKind fk = ffn_kinds[static_cast<size_t>(l)];
    if (fk == model::FfnKind::MoE) ++vxp_moe_layers;

    // 1. Wide Residual Reader(s) from streams_pre (skipped when fused with previous layer's WideResWrite!)
    if (!next_attn_ready) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;
        if (fk == model::FfnKind::MoE && lw.moe.shortcut_moe) {
          kern::launch_m5_wide_res_dual_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
              lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
              rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
        } else {
          kern::launch_m5_wide_res_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
              rms_eps, Rk.d_x_mix, R, D, Rk.stream);
        }
        if (prof_on && r == prof_r) prof_end(prof.wide_res);
      }
    }
    next_attn_ready = false;

    // Upgrade 3: Shortcut-MoE Lookahead Overlap for S3 Offload (`d_x_sc` is ready BEFORE GDP/MQA mixer!).
    if (fk == model::FfnKind::MoE) {
      begin_sc_lookahead(R, l, r_beg, r_end);
    }

    // 2. Mixer (GDP or Sparse MQA+DSA)
    const bool det = det_mode();
    const bool next_sc_moe =
        (l + 1 < l_end) && (ffn_kinds[static_cast<size_t>(l + 1)] == model::FfnKind::MoE) &&
        ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(l + 1)].moe.shortcut_moe;
    const bool eager_mixer_can_fuse =
        !(pp_hybrid && stage_id == 0) && (r_end - r_beg > 1) && (R <= kLl8MaxRows) &&
        ((fk != model::FfnKind::None)
             ? plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R).is_fused()
             : ((l + 1 < l_end || l + 1 == hp.n_layer) &&
                plan_fused_ar(next_sc_moe
                                  ? M5CollectiveOp::WideResDualNorm
                                  : M5CollectiveOp::WideResSingleNorm,
                              R).is_fused()));
    if (vx_profile_on && is_final_stage) vxp_rec_beg(l, VxpGpuSlot::Mixer);
    if (is_gdp) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const GdpLayerWeights& g = lw.gdp;
        const int conv_C = Rk.H_l * 704;

        if (prof_on && r == prof_r) prof_begin();
        enqueue_gdp_qkv_ab(Rk, g, R, det);
        if (prof_on && r == prof_r) prof_end(prof.gdp_proj);

        if (prof_on && r == prof_r) prof_begin();
        const bool use_fused_conv = fused_gdp_conv_enabled && !det &&
                                    ((mode == RunMode::Decode) || (mode == RunMode::Verify && Rk.d_gdp_qkv_ver != nullptr));
        if (use_fused_conv) {
          const bool is_ver = (mode == RunMode::Verify);
          kern::launch_m5_gdp_conv_chain_fused(
              Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, is_ver ? Rk.d_gdp_qkv_ver : nullptr,
              Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf, g.ssm_a, g.dt_bias, g.ssm_norm,
              rms_eps, decay_min, Rk.H_l,
              Rk.d_gdp_S, is_ver ? Rk.d_gdp_S_ver : nullptr,
              Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
              n_chains, is_ver ? max_verify_chain : 1,
              Rk.n_gdp_local, lw.mixer_idx, !is_ver,
              Rk.d_u_gdp, Rk.stream, R, (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
        } else if (mode == RunMode::Decode) {
          kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                          Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R,
                                          (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
        } else if (mode == RunMode::Verify) {
          kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                          Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                          Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R,
                                          (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
        } else {  // Prefill (single slot pf_slot, R tokens)
          float* conv_slot = Rk.d_gdp_conv + (static_cast<size_t>(pf_slot) * Rk.n_gdp_local + lw.mixer_idx) * 3 * conv_C;
          kern::launch_m5_gdp_conv_prefill(Rk.d_qkv, g.conv_w, conv_slot, R, conv_C, Rk.d_qkv_conv, Rk.stream);
          if (R > 8 && !det) {
            ensure_wy_scratch(Rk, R);
            float* S_slot = Rk.d_gdp_S + (static_cast<size_t>(pf_slot) * Rk.n_gdp_local + lw.mixer_idx) * Rk.H_l * 64 * 128;
            kern::launch_m5_gdp_prefill_wy(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                           g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min,
                                           R, Rk.H_l, S_slot, Rk.d_wy_ws, Rk.d_u_gdp, Rk.stream);
          } else {
            kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                            g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                            Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                            1, R, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R,
                                            (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
          }
        }
        if (prof_on && r == prof_r) prof_end(prof.gdp_ssm);

        if (prof_on && r == prof_r) prof_begin();
        launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, det);
        if (prof_on && r == prof_r) prof_end(prof.gdp_proj);
      }
      if (vx_profile_on && is_final_stage) vxp_rec_end(l, VxpGpuSlot::Mixer);
      if (!eager_mixer_can_fuse && p2p_all && R >= 16) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        if (sc_la.active && !sc_la.cpu_kicked) {
          kick_sc_lookahead_cpu_moe();
        }
      } else {
        if (sc_la.active && !sc_la.cpu_kicked) {
          kick_sc_lookahead_cpu_moe();
        }
        if (!eager_mixer_can_fuse) {
          allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        }
      }
    } else {
      run_mqa_dsa(R, max_kv_len, mode == RunMode::Prefill, pf_slot, pf_pos0, 0, l, false, r_beg, r_end, stage_id,
                  /*skip_ar=*/eager_mixer_can_fuse);
    }

    // 3. Mixer Wide Residual Writer fused with FFN Reader (or next layer / boundary / final readout if FfnKind::None!)
    bool mixer_fused_done = false;
    if (eager_mixer_can_fuse) {
      mixer_fused_done = (fk != model::FfnKind::None)
                             ? try_eager_fused_ar_wide_res_to_ffn(r_beg, r_end, stage_id, l, R)
                             : try_eager_fused_ar_wide_res_to_next(r_beg, r_end, stage_id, l, false, R);
      if (!mixer_fused_done) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
      }
    }
    if (!mixer_fused_done) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        if (fk == model::FfnKind::DenseReLU2) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_write_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf, nullptr,
              lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
              lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
        }
        if (prof_on && r == prof_r) prof_end(prof.wide_res);
      }
    }
    if (fk == model::FfnKind::None) {
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    }

    // 4. FFN (None, DenseReLU2, or Latent Shortcut MoE)
    if (fk == model::FfnKind::DenseReLU2) {
      if (vx_profile_on && is_final_stage) vxp_rec_beg(l, VxpGpuSlot::Dense);
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        launch_linear(Rk, lw.dense.ffn_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.F_l, false, det);
        kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
        launch_linear(Rk, lw.dense.ffn_down, Rk.d_ff_h, Rk.d_ar_buf, R, Rk.F_l, D, false, det);
        if (prof_on && r == prof_r) prof_end(prof.dense_ffn);
      }
      if (vx_profile_on && is_final_stage) vxp_rec_end(l, VxpGpuSlot::Dense);
      if (!try_eager_fused_ar_wide_res_to_next(r_beg, r_end, stage_id, l, true, R)) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (prof_on && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (prof_on && r == prof_r) prof_end(prof.wide_res);
        }
      }
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    } else if (fk == model::FfnKind::MoE) {
      run_latent_moe(R, l, false, r_beg, r_end, stage_id);
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (prof_on && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
        enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
        if (prof_on && r == prof_r) prof_end(prof.wide_res);
      }
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    }

    if (!pp_hybrid && dflash2_sess && d_dflash2_tap_buf && l < hp.n_layer - 1) {
      const int tslot = d2_tap_slot_for_layer(l);
      if (tslot >= 0) {
        RankCtx& R0 = ranks[0];
        VX_CK(cudaSetDevice(R0.dev));
        kern::launch_m5_tap_readout_f16(R0.d_streams, R0.readout_w[0], R0.readout_w[1], R0.readout_w[2],
                                        d_dflash2_tap_buf, tslot, d2_tap_row_layers, R, D, R0.stream);
        if (tslot == spec::dflash2::kNumTapLayers - 1 && mode == RunMode::Verify) {
          spec::dflash2::enqueue_l45_signal(dflash2_sess, R0.stream);
        }
      }
    }

    if (trace_on) {
      const std::string tag = std::format("blk.{}", l);
      trace_streams_row0(tag.c_str(), stage_id);
    }
  }

  // 5. Final Readout -> d_h_final [R, D] (ONLY on final stage; skipped when fused with last layer's WideResWrite!)
  if (is_final_stage) {
    if (!final_ready) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                              Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                              Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
      }
    }
    if (!pp_hybrid && dflash2_sess && d_dflash2_tap_buf) {
      RankCtx& R0 = ranks[0];
      const int final_slot = d2_tap_slot_for_layer(hp.n_layer - 1);
      if (final_slot >= 0) {
        VX_CK(cudaSetDevice(R0.dev));
        kern::launch_m5_tap_copy_f16(R0.d_h_final, d_dflash2_tap_buf, final_slot,
                                     d2_tap_row_layers, R, D, R0.stream);
        if (final_slot == spec::dflash2::kNumTapLayers - 1 && mode == RunMode::Verify) {
          spec::dflash2::enqueue_l45_signal(dflash2_sess, R0.stream);
        }
      }
      if (d2_tap_row_layers > spec::dflash2::kNumTapLayers) {
        VX_CK(cudaSetDevice(R0.dev));
        kern::launch_m5_tap_copy_f16(R0.d_h_final, d_dflash2_tap_buf, spec::dflash2::kNumTapLayers,
                                     d2_tap_row_layers, R, D, R0.stream);
      }
    }
    if (prof_on) {
      prof.calls += 1;
      if (mode == RunMode::Prefill || prof.calls >= 8) {
        const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
        prof_print(tag);
      }
    }
    if (vx_profile_on && vxp.in_step) {
      const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
      vxp_finish_step(tag, R, l_end - l_beg, vxp_moe_layers, mode == RunMode::Prefill);
    }
  }
}


void Mistral5Engine::Impl::run_trunk_chunk(RunMode mode, const std::vector<int32_t>& tokens,
                     const std::vector<int32_t>& slot_ids, const std::vector<int32_t>& pos_ids,
                     const std::vector<int32_t>& chain_slots, const std::vector<int32_t>& chain_offs,
                     const std::vector<int32_t>& chain_lens, int pf_slot, int pf_pos0) {
  const int R = static_cast<int>(tokens.size());
  int max_kv_len = 1;
  for (int32_t p : pos_ids) max_kv_len = std::max(max_kv_len, p + 1);

  gather_embeddings_to_gpus(tokens, 0, s0_end(), false);

  const int n_chains = static_cast<int>(chain_slots.size());
  const int r_tp_end = tp_end();
  begin_ll8_pass();
  for (int r = 0; r < r_tp_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, slot_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    if (n_chains > 0) {
      VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, chain_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, chain_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, chain_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
    if (!pp_hybrid || r == 0) {
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }
  }
  trace_streams_row0("embed", 0);

  if (!pp_hybrid) {
    run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
  } else {
    run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
    handoff_s0_to_s1_direct(R);
    run_trunk_stage_body(1, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
  }
}


// ---- Prefill ----
void Mistral5Engine::Impl::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
             std::vector<float>* logits_out, int32_t* argmax_out,
             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    fail_request(slot, "mistral5: invalid slot {}", slot);
  }
  if (tokens.empty()) return;
  SlotMeta& sm = slots[static_cast<size_t>(slot)];
  if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
    fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
  }
  if (sm.pos == 0) sm.d2_invalid = false;

  const auto t0 = std::chrono::steady_clock::now();
  if (want_all_logits && all_logits_out) all_logits_out->clear();

  const int n_tot = static_cast<int>(tokens.size());
  const int r_s1 = s1_beg();
  int32_t last_am = -1;

  // 2-Stage Double-Buffered Pipelined Prefill for True 1+4 PP-Hybrid:
  // Stage 0 (PCIe GPU 0) processes micro-chunk k+1 in parallel while Stage 1 (4x NVLink) processes micro-chunk k!
  const int pp_mc = pp_hybrid ? std::min({cfg.prefill_chunk, pp_prefill_chunk, pp_buf_rows}) : 0;
  if (pp_hybrid && !want_all_logits && n_tot > pp_mc) {
    int k_idx = 0;
    for (int c0 = 0; c0 < n_tot; c0 += pp_mc, ++k_idx) {
      const int cb = std::min(pp_mc, n_tot - c0);
      const bool is_last_chunk = (c0 + cb == n_tot);
      const int pos0 = sm.pos;
      const int b = k_idx & 1;

      // Wait until Stage 1 finished reading parity `b` from 2 chunks ago (fires at chunk k-2's START -> 0ms stall!).
      if (pp_s1_read_inflight[b]) {
        for (int r = r_s1; r < W; ++r) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
          VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].pp_s1_read_done[b]));
        }
        pp_s1_read_inflight[b] = false;
      }

      std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
      for (int i = 0; i < cb; ++i) {
        h_pp_sids[b][i] = slot;
        h_pp_pids[b][i] = pos0 + i;
      }
      h_pp_ch[b][0] = slot;
      h_pp_ch[b][1] = 0;
      h_pp_ch[b][2] = cb;
      const int max_kv_len = pos0 + cb;

      // 1. Stage 0 (GPU 0): embeddings + pinned metadata + layers [0..pp_split)
      gather_embeddings_to_gpus(c_toks, 0, 1, false);
      {
        RankCtx& R0 = ranks[0];
        VX_CK(cudaSetDevice(R0.dev));
        VX_CK(cudaMemcpyAsync(R0.d_slot_ids, h_pp_sids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, R0.stream));
        VX_CK(cudaMemcpyAsync(R0.d_pos_ids, h_pp_pids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, R0.stream));
        VX_CK(cudaMemcpyAsync(R0.d_chain_slots, h_pp_ch[b] + 0, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
        VX_CK(cudaMemcpyAsync(R0.d_chain_offs, h_pp_ch[b] + 1, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
        VX_CK(cudaMemcpyAsync(R0.d_chain_lens, h_pp_ch[b] + 2, sizeof(int32_t), cudaMemcpyHostToDevice, R0.stream));
        kern::launch_m5_init_streams(R0.d_emb, R0.d_streams, cb, D, R0.stream);
      }
      run_trunk_stage_body(0, RunMode::Prefill, cb, max_kv_len, 1, slot, pos0);

      // 2. Stage 1 pre-chunk MTP warmup (if MTP loaded and previous chunk produced h_final)
      if (mtp_mf && sm.has_h_final && pos0 > 0) {
        const float* h_prevs[kMaxWorld] = {};
        for (int r = r_s1; r < W; ++r) {
          h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
        }
        mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs);
      }

      // 3. Stage 1 pinned metadata upload BEFORE handoff_s0_to_s1_pipe records pp_s1_read_done[b]!
      begin_ll8_pass();
      for (int r = r_s1; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, h_pp_sids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, h_pp_pids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, h_pp_ch[b] + 0, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, h_pp_ch[b] + 1, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, h_pp_ch[b] + 2, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      }

      // 4. Async double-buffered Stage 0 -> Stage 1 PCIe push + 3x NVLink fanout!
      handoff_s0_to_s1_pipe(cb, b, k_idx >= 2);

      // 5. Stage 1 (4x NVLink): layers [pp_split..n_layer) + Final Readout!
      run_trunk_stage_body(1, RunMode::Prefill, cb, max_kv_len, 1, slot, pos0);

      if (mtp_mf && cb > 1) {
        std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
        std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
        std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
        for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
        const float* h_prevs[kMaxWorld] = {};
        for (int r = r_s1; r < W; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
        mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
      }

      if (mtp_mf || is_last_chunk) {
        for (int r = r_s1; r < W; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                                Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
      }
      sm.pos += cb;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;

      if (is_last_chunk && (want_last_logits || argmax_out != nullptr)) {
        const float* h_ptrs[kMaxWorld] = {};
        for (int r = r_s1; r < W; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
        std::vector<int32_t> ams;
        std::vector<std::vector<float>> last_lg;
        run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
        last_am = ams[0];
        if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
      }
    }
    if (argmax_out) *argmax_out = last_am;
    st.prefill_tokens += static_cast<uint64_t>(n_tot);
    st.prefill_ms += ms_since(t0);
    return;
  }

  const int chunk = pp_hybrid ? std::min(cfg.prefill_chunk, pp_buf_rows) : cfg.prefill_chunk;
  const int r_end = tp_end();
  for (int c0 = 0; c0 < n_tot; c0 += chunk) {
    const int cb = std::min(chunk, n_tot - c0);
    const bool is_last_chunk = (c0 + cb == n_tot);
    const int pos0 = sm.pos;

    std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
    std::vector<int32_t> c_slots(static_cast<size_t>(cb), slot);
    std::vector<int32_t> c_pos(static_cast<size_t>(cb));
    for (int i = 0; i < cb; ++i) c_pos[static_cast<size_t>(i)] = pos0 + i;
    const std::vector<int32_t> ch_s{slot}, ch_o{0}, ch_l{cb};

    // If MTP loaded and slot already had a previous h_final (from earlier chunk), warm up MTP KV for (c_toks[0], prev_h_final) at pos0 - 1!
    if (mtp_mf && sm.has_h_final && pos0 > 0) {
      const float* h_prevs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(slot) * D;
      mtp_warmup_kv_pairs({c_toks[0]}, {slot}, {pos0 - 1}, h_prevs);
    }

    if (dflash2_sess) spec::dflash2::on_window_disarm(dflash2_sess, false);
    run_trunk_chunk(RunMode::Prefill, c_toks, c_slots, c_pos, ch_s, ch_o, ch_l, slot, pos0);
    if (d2_should_commit(sm)) {
      spec::dflash2::on_commit(dflash2_sess, slot, d_dflash2_tap_buf,
                               nullptr, c_pos.data(), c_toks.data(), cb,
                               /*is_prefill=*/true, ranks[0].stream);
    }

    // Warm up MTP KV for pairs (c_toks[1..cb-1], d_h_final[0..cb-2]) at positions pos0 .. pos0 + cb - 2!
    if (mtp_mf && cb > 1) {
      std::vector<int32_t> mt(c_toks.begin() + 1, c_toks.end());
      std::vector<int32_t> ms(static_cast<size_t>(cb - 1), slot);
      std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
      for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = pos0 + i;
      const float* h_prevs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
    }

    // Save last token's h_final into slot.d_slot_h_final
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(slot) * D,
                            Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
    }
    sm.pos += cb;
    sm.mtp_kv_pos = std::max(0, sm.pos - 1);
    sm.has_h_final = true;

    if (want_all_logits && all_logits_out) {
      const float* h_ptrs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
      std::vector<int32_t> ams;
      std::vector<std::vector<float>> chunk_lg;
      run_lm_head(h_ptrs, cb, true, ams, &chunk_lg);
      last_am = ams.back();
      for (auto& row_lg : chunk_lg) all_logits_out->push_back(std::move(row_lg));
      if (is_last_chunk && want_last_logits && logits_out && !all_logits_out->empty()) {
        *logits_out = all_logits_out->back();
      }
    } else if (is_last_chunk && (want_last_logits || argmax_out != nullptr)) {
      const float* h_ptrs[kMaxWorld] = {};
      for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
      std::vector<int32_t> ams;
      std::vector<std::vector<float>> last_lg;
      run_lm_head(h_ptrs, 1, want_last_logits, ams, want_last_logits ? &last_lg : nullptr);
      last_am = ams[0];
      if (want_last_logits && logits_out) *logits_out = std::move(last_lg[0]);
    }
  }

  if (argmax_out) *argmax_out = last_am;
  st.prefill_tokens += static_cast<uint64_t>(n_tot);
  st.prefill_ms += ms_since(t0);
}


// ---- Per-Rank Full Fast Forward Pass (ZERO Host Syncs, 100% CUDA-Graph Capturable!) ----
void Mistral5Engine::Impl::enqueue_mqa_dsa_rank(int r, int R, bool need_sparse, int n_kv_layers, int kv_l, bool is_mtp,
                          const int32_t* pos_ids_override, const int32_t* slot_ids_override) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const int32_t* sids = slot_ids_override ? slot_ids_override : Rk.d_slot_ids;
  const int32_t* pids = pos_ids_override ? pos_ids_override : Rk.d_pos_ids;
  const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
  const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
  void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
  void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
  __half* kv_k_sc = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
  __half* kv_v_sc = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
  void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

  const bool det = det_mode();
  enqueue_mqa_qkv_idx(Rk, m, R, det, /*kv_only=*/false);
  kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                            Rk.d_k_idx, R, idx_D, Rk.stream);
  kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                            kv_k_pool, kv_v_pool, idx_k_pool, kv_k_sc, kv_v_sc,
                            sids, pids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                            kv_mode, Rk.stream);

  const int32_t* sparse_ptr = nullptr;
  if (need_sparse) {
    kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                              Rk.d_q_ln, R, D, Rk.stream);
    launch_linear(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, D, idx_H * idx_D, false, det);
    launch_linear(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, D, idx_H, false, det);
    kern::launch_m5_dsa_topk(Rk.d_idx_q, Rk.d_idx_w, idx_k_pool,
                             sids, pids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                             idx_H, idx_D, idx_topk, kv_is_f32(),
                             Rk.d_idx_scores_graph, Rk.d_idx_topk_graph, Rk.stream);
    sparse_ptr = Rk.d_idx_topk_graph;
  }

  // Fixed split count (1 in reproducible/exact mode; 8 when sparse or >= 1024, 4 otherwise -> graph-invariant!)
  const int fixed_sp = det ? 1 : (need_sparse ? 8 : 4);
  kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool, kv_k_sc, kv_v_sc,
                             sids, pids, sparse_ptr, idx_topk,
                             R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                             idx_topk, kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream, fixed_sp);
  launch_linear(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, Rk.Q_l * 256, D, false, det);
}


void Mistral5Engine::Impl::enqueue_mtp_single_step_rank(int r, int R, bool use_trunk_h, bool need_sparse,
                                  const int32_t* pos_ids_override, int& sync_id,
                                  const int32_t* slot_ids_override) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const bool det = det_mode();
  const int32_t* sids = slot_ids_override ? slot_ids_override : Rk.d_slot_ids;
  const float* h_pool = use_trunk_h ? Rk.d_slot_h_final : Rk.d_slot_h_mtp;
  kern::launch_m5_gather_rows(h_pool, sids, Rk.d_h_final, R, D, Rk.stream);
  kern::launch_m5_rmsnorm_concat2(Rk.d_emb, Rk.mtp.norm_e, Rk.d_h_final, Rk.mtp.norm_h,
                                  rms_eps, Rk.d_mtp_cat, R, D, Rk.stream);
  if (Rk.mtp.proj_tp_sharded && Rk.s_world > 1) {
    kern::launch_m5_linear(nullptr, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                           Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                           R, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    if (sync_id >= 256) {
      kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                     Rk.d_ll8_epoch, ll8_stride, Rk.stream);
      sync_id = 0;
    }
    const int psid = sync_id++;
    const M5CollectivePlan proj_plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R);
    if (proj_plan.is_fused()) {
      kern::launch_m5_ll16_bf16_ar_copy_rmsnorm(
          ll8_peers, Rk.s_rank, Rk.s_world, proj_plan.use_ll16_bf16,
          Rk.d_ll8_epoch, psid, ll8_stride, Rk.d_row_bars, proj_plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, Rk.d_x_mix, rms_eps, R, D, Rk.stream);
    } else {
      kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                    Rk.d_ll8_epoch, psid, ll8_stride, Rk.d_ar_buf,
                                    static_cast<int64_t>(R) * D, Rk.stream, ll8_pack_mode);
      VX_CK(cudaMemcpyAsync(Rk.d_mtp_x, Rk.d_ar_buf, static_cast<size_t>(R) * static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, Rk.stream));
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
    }
  } else {
    launch_linear(Rk, Rk.mtp.proj, Rk.d_mtp_cat, Rk.d_mtp_x, R, 2 * D, D, false, det);
    kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, rms_eps, Rk.d_x_mix, R, D, Rk.stream);
  }

  enqueue_mqa_dsa_rank(r, R, need_sparse, 1, 0, true, pos_ids_override, sids);
  const M5CollectivePlan mtp_ar_plan =
      (Rk.s_world > 1 && Rk.mtp.shortcut_moe && Rk.mtp.moe.sc_norm != nullptr)
          ? plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, R)
          : M5CollectivePlan{};
  if (Rk.s_world > 1 && mtp_ar_plan.is_fused()) {
    if (sync_id >= 256) {
      kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
      sync_id = 0;
    }
    const int sid = sync_id++;
    kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
        ll8_peers, Rk.s_rank, Rk.s_world, mtp_ar_plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, ll8_stride, Rk.d_row_bars, mtp_ar_plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_mtp_x, Rk.d_mtp_res,
        Rk.mtp.moe.ffn_norm, Rk.d_x_ffn,
        Rk.mtp.moe.sc_norm, Rk.d_x_sc, rms_eps, R, D, Rk.stream);
  } else {
    if (Rk.s_world > 1) {
      if (sync_id >= 256) {
        kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
        sync_id = 0;
      }
      const int sid = sync_id++;
      kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                    Rk.d_ar_buf, static_cast<int64_t>(R) * D, Rk.stream, ll8_pack_mode);
    }

    kern::launch_m5_add2(Rk.d_mtp_res, Rk.d_mtp_x, Rk.d_ar_buf, nullptr, static_cast<int64_t>(R) * D, Rk.stream);
    kern::launch_m5_rmsnorm(Rk.d_mtp_res, Rk.mtp.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
    if (Rk.mtp.shortcut_moe) {
      kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.moe.sc_norm, rms_eps, Rk.d_x_sc, R, D, Rk.stream);
    }
  }

  enqueue_resident_moe_rank(r, R, 0, true, true, sync_id);

  const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
  kern::launch_m5_add2(Rk.d_mtp_x, Rk.d_mtp_res, Rk.d_u_routed, u_sh, static_cast<int64_t>(R) * D, Rk.stream);
  kern::launch_m5_rmsnorm(Rk.d_mtp_x, Rk.mtp.final_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
  kern::launch_m5_scatter_rows(Rk.d_h_final, sids, Rk.d_slot_h_mtp, R, D, Rk.stream);
}


void Mistral5Engine::Impl::enqueue_fast_pass_rank(int r, FastPassKind kind, int R, int n_chains, bool need_sparse,
                            bool want_logits, bool has_mask, int top_k, bool has_temp) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const bool det = det_mode();
  if (Rk.is_ep_aux) {
    // Dedicated CUDA-Graph loop for PCIe Routed-MoE Co-Processor rank (Decode, Verify, MtpChainVerify).
    // Spins on 7.5 KB Direct-PUSH ring from ranks[0], computes its 112/512 routed experts in parallel with
    // 4x NVLink Shared+Local MoE, and pushes back exact FP32 z_out!
    static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
    kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
    const int n_cells = R * K_top;
    const int n_xq_u32 = R * (D_lat >> 7) * 36;
    const bool decode_fast = det || (R < vtq_grouped_min_r);
    int ep_sid = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      if (ep_sid >= 256) {
        kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
        ep_sid = 0;
      }
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
      const int lff = m.layer_max_ff;
      const int ng_max = std::min(n_cells, m.E_l);
      const int32_t* g_ff = m.is_ragged ? Rk.d_exp_ff_active : nullptr;
      const int32_t* cell_nb = m.is_ragged ? Rk.d_exp_cell_nb : nullptr;
      kern::launch_m5_ep_aux_recv_in(Rk.d_ep_in_ring, Rk.ep_aux_ring_is_host,
                                     Rk.d_ep_epoch, ep_sid, ep_in_stride,
                                     Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                     n_cells, n_xq_u32, Rk.d_ar_buf, R * D_lat, Rk.stream);
      if (lff > 0) {
        kern::launch_m5_moe_bucket_resident(
            Rk.d_top_ids, Rk.d_top_w, R, K_top, m.e0, m.E_l,
            m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
            Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
            Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
            m.is_ragged ? m.d_exp_ff_loc : nullptr,
            m.is_ragged ? m.d_vram_up_off : nullptr,
            m.is_ragged ? m.d_vram_dn_off : nullptr,
            m.is_ragged ? Rk.d_exp_ff_active : nullptr,
            m.is_ragged ? Rk.d_exp_cell_nb : nullptr);
        kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, lff, cfg.exact_mode,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_xq, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
        if (m.w_dn_neuron_major) {
          if (det) {
            kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, false,
                                            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                            Rk.d_exp_h, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
            kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, n_cells, R, D_lat,
                                             Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts);
          } else {
            kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, true,
                                            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                            Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
          }
        } else {
          kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, n_cells, lff, clamp_c,
                                                  Rk.stream, Rk.d_exp_counts, cell_nb);
          if (det) {
            kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, false,
                                         Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                         Rk.d_exp_hq, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
            kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, n_cells, R, D_lat,
                                             Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts);
          } else {
            kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, true,
                                         Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                         Rk.d_exp_hq, Rk.d_ar_buf, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
          }
        }
      }
      kern::launch_m5_ep_aux_push_out(Rk.d_ep_out_ring_tx, Rk.d_ep_epoch, ep_sid, ep_out_stride,
                                      Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
      ++ep_sid;
    }
    return;
  }
  int sync_id = 0;
  if (Rk.s_world > 1) kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);

  if (kind == FastPassKind::MtpChain || kind == FastPassKind::MtpChainSampled) {
    const int depth = R;
    const bool is_sampled = (kind == FastPassKind::MtpChainSampled);
    const bool write_emb_ver = !is_sampled && want_logits;  // Reuse want_logits flag for PP-Hybrid MtpChain->Verify Graph A!
    const bool use_draft_q4 = draft_q4_head_ready && (Rk.draft_lm_head_q4.ptr != nullptr);
    const DevMatrix& draft_head = use_draft_q4 ? Rk.draft_lm_head_q4 : Rk.lm_head;
    if (gpu_emb_ready && Rk.d_tok_embd != nullptr && Rk.d_mtp_root_tok != nullptr && !write_emb_ver) {
      // Wave 6A Rank #2: 4-byte root token H2D + 1-CTA GPU embedding lookup inside graph!
      kern::launch_m5_dequant_tok_embd(Rk.d_mtp_root_tok, 1, Rk.d_tok_embd, tok_embd_type,
                                       static_cast<size_t>(tok_embd_row_bytes), V, D,
                                       Rk.d_emb, nullptr, 0, Rk.stream);
    }
    const int local_k = std::min(128, 128 / std::max(1, Rk.s_world));
    const kern::M5TopKScratch tk_sc = Rk.topk_scratch();
    for (int s = 0; s < depth; ++s) {
      enqueue_mtp_single_step_rank(r, 1, s == 0, need_sparse, Rk.d_mtp_pos_ids, sync_id);
      if (is_sampled) {
        launch_linear(Rk, draft_head, Rk.d_h_final, Rk.d_logits, 1, D, Rk.V_l, false, det);
        kern::launch_m5_logits_topk(Rk.d_logits, 1, Rk.V_l, Rk.v0, local_k, nullptr, 0,
                                    Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream,
                                    Rk.d_topk_inv_t, Rk.d_topk_stats, &tk_sc);
        int bsid = 0;
        if (Rk.s_world > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                           Rk.d_ll8_epoch, ll8_stride, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        kern::launch_m5_ll8_mtp_sampled_bridge(
            ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, bsid, ll8_stride,
            Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.d_topk_stats,
            local_k, depth, s, has_next,
            Rk.d_mtp_sampled_root_pos, Rk.d_mtp_sampled_seed, Rk.d_mtp_sampled_params,
            Rk.d_mtp_chain_toks, Rk.d_mtp_sampled_n, Rk.d_mtp_sampled_toks, Rk.d_mtp_sampled_probs,
            Rk.d_mtp_pos_ids,
            Rk.d_tok_embd, tok_embd_type, static_cast<size_t>(tok_embd_row_bytes), V, D,
            has_next ? Rk.d_emb : nullptr, nullptr, Rk.stream);
      } else {
        // Skip dead __expf() online-softmax Zsum on greedy MtpChain when caller does not need draft_probs (top_k == 0)!
        const bool want_probs = (!write_emb_ver && top_k != 0);
        float* blk_zs = want_probs ? Rk.d_lm_blk_zsum : nullptr;
        float* out_zs = want_probs ? Rk.d_argmax_zsum : nullptr;
        if (use_draft_q4 && Rk.lm_head.lora_slot < 0 &&
            kern::launch_m5_lm_head_q4s_argmax(Rk.draft_lm_head_q4.ptr, Rk.d_h_final, 1, Rk.V_l, Rk.v0, D,
                                               Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                               Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                               blk_zs, out_zs)) {
        } else if (Rk.lm_head.lora_slot < 0 && Rk.lm_head.type == kern::kM5TypeQ8S &&
                   kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, 1, Rk.V_l, Rk.v0, D,
                                                      Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                                      Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                                      blk_zs, out_zs, Rk.d_q8_x, det)) {
        } else {
          launch_linear(Rk, draft_head, Rk.d_h_final, Rk.d_logits, 1, D, Rk.V_l, false, det);
          kern::launch_m5_argmax(Rk.d_logits, 1, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, nullptr, 0, out_zs);
        }
        int bsid = 0;
        if (Rk.s_world > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                           Rk.d_ll8_epoch, ll8_stride, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        float* emb_ver_base = (write_emb_ver && Rk.s_rank == 0) ? Rk.d_emb_ver : nullptr;
        kern::launch_m5_ll8_mtp_step_bridge(
            ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, bsid, ll8_stride,
            Rk.d_argmax_val, Rk.d_argmax_idx, out_zs,
            /*B=*/1, depth, s, has_next, Rk.d_mtp_chain_toks, Rk.d_mtp_chain_probs, Rk.d_mtp_pos_ids,
            Rk.d_tok_embd, tok_embd_type, static_cast<size_t>(tok_embd_row_bytes), V, D,
            has_next ? Rk.d_emb : nullptr, emb_ver_base, Rk.stream);
      }
    }
    if (Rk.s_rank == 0) {
      VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                            static_cast<size_t>(depth) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
      if (is_sampled) {
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_sampled_n, Rk.d_mtp_sampled_n,
                              static_cast<size_t>(depth) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_sampled_toks, Rk.d_mtp_sampled_toks,
                              static_cast<size_t>(depth) * 128ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_sampled_probs, Rk.d_mtp_sampled_probs,
                              static_cast<size_t>(depth) * 128ULL * sizeof(double), cudaMemcpyDeviceToHost, Rk.stream));
      } else if (!write_emb_ver && top_k != 0) {
        VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_probs, Rk.d_mtp_chain_probs,
                              static_cast<size_t>(depth) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
      }
    }
    return;
  }

  if (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf) {
    enqueue_mtp_single_step_rank(r, R, kind == FastPassKind::MtpTrunk, need_sparse, nullptr, sync_id);
  } else {
    const bool is_fused_mv = (!pp_hybrid && kind == FastPassKind::MtpChainVerify);
    const bool is_verify = (kind == FastPassKind::Verify || kind == FastPassKind::MtpChainVerify);
    const int eff_n_chains = (kind == FastPassKind::MtpChainVerify) ? std::max(1, n_chains) : n_chains;
    if (is_fused_mv) {
      const int B = eff_n_chains;
      const int chain_len = R / B;
      const int depth = chain_len - 1;
      for (int b = 0; b < B; ++b) {
        VX_CK(cudaMemcpyAsync(Rk.d_emb_ver + static_cast<size_t>(b * chain_len) * D,
                              Rk.d_emb + static_cast<size_t>(b) * D,
                              static_cast<size_t>(D) * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
      }
      const bool use_draft_q4 = draft_q4_head_ready && (Rk.draft_lm_head_q4.ptr != nullptr);
      const DevMatrix& draft_head = use_draft_q4 ? Rk.draft_lm_head_q4 : Rk.lm_head;
      for (int s = 0; s < depth; ++s) {
        enqueue_mtp_single_step_rank(r, B, s == 0, need_sparse, Rk.d_mtp_pos_ids, sync_id, Rk.d_chain_slots);
        // MtpChainVerify never reads draft_probs -> COMPUTE_ZSUM=false (zero dead __expf() ops!)
        if (use_draft_q4 && Rk.lm_head.lora_slot < 0 &&
            kern::launch_m5_lm_head_q4s_argmax(Rk.draft_lm_head_q4.ptr, Rk.d_h_final, B, Rk.V_l, Rk.v0, D,
                                               Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                               Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                               nullptr, nullptr)) {
        } else if (Rk.lm_head.lora_slot < 0 && Rk.lm_head.type == kern::kM5TypeQ8S &&
                   kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, B, Rk.V_l, Rk.v0, D,
                                                      Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                                      Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, nullptr, 0,
                                                      nullptr, nullptr, Rk.d_q8_x, det)) {
        } else {
          launch_linear(Rk, draft_head, Rk.d_h_final, Rk.d_logits, B, D, Rk.V_l, false, det);
          kern::launch_m5_argmax(Rk.d_logits, B, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, nullptr, 0, nullptr);
        }
        int bsid = 0;
        if (Rk.s_world > 1) {
          if (sync_id >= 256) {
            kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        kern::launch_m5_ll8_mtp_step_bridge(
            ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, bsid, ll8_stride,
            Rk.d_argmax_val, Rk.d_argmax_idx, Rk.d_argmax_zsum,
            B, depth, s, has_next, Rk.d_mtp_chain_toks, Rk.d_mtp_chain_probs, Rk.d_mtp_pos_ids,
            Rk.d_tok_embd, tok_embd_type, static_cast<size_t>(tok_embd_row_bytes), V, D,
            has_next ? Rk.d_emb : nullptr, Rk.d_emb_ver, Rk.stream);
      }
    }
    if (!pp_hybrid || Rk.stage == 0) {
      kern::launch_m5_init_streams(is_fused_mv ? Rk.d_emb_ver : Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }

    int ep_sid = 0;
    if (ep_aux && Rk.owns_ep_aux_peers) {
      kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
    }
    bool next_attn_ready = false;
    bool final_ready = false;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      const bool is_gdp = lw.is_gdp;
      const model::FfnKind fk = lw.ffn_kind;
      const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;

      if (!next_attn_ready) {
        if (fk == model::FfnKind::MoE) {
          kern::launch_m5_wide_res_dual_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
              lw.sc_read_w[0], lw.sc_read_w[1], lw.sc_read_w[2], lw.moe.sc_norm,
              rms_eps, Rk.d_x_mix, Rk.d_x_sc, R, D, Rk.stream);
        } else {
          kern::launch_m5_wide_res_read_rmsnorm(
              Rk.d_streams,
              lw.attn_wr.read_w[0], lw.attn_wr.read_w[1], lw.attn_wr.read_w[2], anorm,
              rms_eps, Rk.d_x_mix, R, D, Rk.stream);
        }
      }
      next_attn_ready = false;

      if (is_gdp) {
        const GdpLayerWeights& g = lw.gdp;
        const int conv_C = Rk.H_l * 704;
        enqueue_gdp_qkv_ab(Rk, g, R, det);
        const bool use_fused_conv = fused_gdp_conv_enabled && !det && (R <= kLl8MaxRows) &&
                                    (Rk.d_gdp_norm_bar != nullptr) &&
                                    (!is_verify || Rk.d_gdp_qkv_ver != nullptr);
        if (use_fused_conv) {
          kern::launch_m5_gdp_conv_chain_fused(
              Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, is_verify ? Rk.d_gdp_qkv_ver : nullptr,
              Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf, g.ssm_a, g.dt_bias, g.ssm_norm,
              rms_eps, decay_min, Rk.H_l,
              Rk.d_gdp_S, is_verify ? Rk.d_gdp_S_ver : nullptr,
              Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
              eff_n_chains, is_verify ? max_verify_chain : 1,
              Rk.n_gdp_local, lw.mixer_idx, !is_verify,
              Rk.d_u_gdp, Rk.stream, R, Rk.d_gdp_norm_bar);
        } else if (!is_verify) {
          kern::launch_m5_gdp_conv_decode(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_slot_ids,
                                          Rk.n_gdp_local, lw.mixer_idx, R, conv_C, Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, nullptr, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          eff_n_chains, 1, Rk.n_gdp_local, lw.mixer_idx, true, Rk.d_u_gdp, Rk.stream, R,
                                          (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
        } else {
          kern::launch_m5_gdp_conv_verify(Rk.d_qkv, g.conv_w, Rk.d_gdp_conv, Rk.d_gdp_conv_ver,
                                          Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          eff_n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, conv_C,
                                          Rk.d_qkv_conv, Rk.stream);
          kern::launch_m5_gdp_chain_fused(Rk.d_qkv_conv, Rk.d_z_gate, Rk.d_a_buf, Rk.d_b_buf,
                                          g.ssm_a, g.dt_bias, g.ssm_norm, rms_eps, decay_min, Rk.H_l,
                                          Rk.d_gdp_S, Rk.d_gdp_S_ver, Rk.d_chain_slots, Rk.d_chain_offs, Rk.d_chain_lens,
                                          eff_n_chains, max_verify_chain, Rk.n_gdp_local, lw.mixer_idx, false, Rk.d_u_gdp, Rk.stream, R,
                                          (R <= kLl8MaxRows) ? Rk.d_gdp_norm_bar : nullptr);
        }
        launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, det);
      } else {
        enqueue_mqa_dsa_rank(r, R, need_sparse, Rk.n_mqa_local, l, false);
      }

      // Pillar 2C: Full Fused LL16/LL8-BF16 AR + WideResWrite + [Dual]ReadRMSNorm (or fallback unfused LL8/128)!
      bool ffn_in_ready = false;
      if (Rk.s_world > 1) {
        if (fk == model::FfnKind::DenseReLU2 || fk == model::FfnKind::MoE) {
          if (enqueue_rank_fused_ar_wide_res_to_ffn(Rk, lw, R, sync_id)) {
            ffn_in_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        } else {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.attn_wr, l + 1, R, sync_id)) {
            if (l + 1 < Rk.layer_end) next_attn_ready = true;
            else if (l + 1 == hp.n_layer) final_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        }
      } else if (fk == model::FfnKind::DenseReLU2) {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams,
            lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
            lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
            Rk.d_ar_buf, nullptr,
            lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
            lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        ffn_in_ready = true;
      } else if (fk == model::FfnKind::MoE) {
        kern::launch_m5_wide_res_write_read_rmsnorm(
            Rk.d_streams,
            lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
            lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
            Rk.d_ar_buf, nullptr,
            lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
            lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        ffn_in_ready = true;
      } else {
        enqueue_wide_res_write_and_next(Rk, lw.attn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
        if (l + 1 < Rk.layer_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      }

      if (fk == model::FfnKind::DenseReLU2) {
        if (!ffn_in_ready) {
          kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                lw.dense.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        }
        launch_linear(Rk, lw.dense.ffn_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.F_l, false, det);
        kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
        launch_linear(Rk, lw.dense.ffn_down, Rk.d_ff_h, Rk.d_ar_buf, R, Rk.F_l, D, false, det);
        if (Rk.s_world > 1) {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.ffn_wr, l + 1, R, sync_id)) {
            if (l + 1 < Rk.layer_end) next_attn_ready = true;
            else if (l + 1 == hp.n_layer) final_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, ll8_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, ll8_pack_mode);
          }
        } else {
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (l + 1 < Rk.layer_end) next_attn_ready = true;
          else if (l + 1 == hp.n_layer) final_ready = true;
        }
      } else if (fk == model::FfnKind::MoE) {
        if (!ffn_in_ready) {
          kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                                lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2],
                                                lw.moe.ffn_norm, rms_eps, Rk.d_x_ffn, R, D, Rk.stream);
        }
        int cur_ep_sid = -1;
        if (ep_aux) {
          if (ep_sid >= 256) {
            if (Rk.owns_ep_aux_peers) kern::launch_m5_bump_epoch(Rk.d_ep_epoch, Rk.stream);
            ep_sid = 0;
          }
          cur_ep_sid = ep_sid++;
        }
        enqueue_resident_moe_rank(r, R, l, false, true, sync_id, cur_ep_sid);
        const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
        enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
        if (l + 1 < Rk.layer_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      }
      if (!pp_hybrid && r == 0 && dflash2_sess && d_dflash2_tap_buf && l < hp.n_layer - 1) {
        const int tslot = d2_tap_slot_for_layer(l);
        if (tslot >= 0) {
          kern::launch_m5_tap_readout_f16(Rk.d_streams, Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                          d_dflash2_tap_buf, tslot, d2_tap_row_layers, R, D, Rk.stream);
          if (tslot == spec::dflash2::kNumTapLayers - 1 && is_verify) {
            spec::dflash2::enqueue_l45_signal(dflash2_sess, Rk.stream);
          }
        }
      }
    }

    // Stage 0 in pp_hybrid terminates right after committing d_streams for layer pp_split - 1!
    if (!Rk.owns_head_and_mtp) return;

    if (!final_ready) {
      kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                            Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                            Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
    }
    if (!pp_hybrid && r == 0 && dflash2_sess && d_dflash2_tap_buf) {
      const int final_slot = d2_tap_slot_for_layer(hp.n_layer - 1);
      if (final_slot >= 0) {
        kern::launch_m5_tap_copy_f16(Rk.d_h_final, d_dflash2_tap_buf, final_slot,
                                     d2_tap_row_layers, R, D, Rk.stream);
        if (final_slot == spec::dflash2::kNumTapLayers - 1 && is_verify) {
          spec::dflash2::enqueue_l45_signal(dflash2_sess, Rk.stream);
        }
      }
      if (d2_tap_row_layers > spec::dflash2::kNumTapLayers) {
        kern::launch_m5_tap_copy_f16(Rk.d_h_final, d_dflash2_tap_buf, spec::dflash2::kNumTapLayers,
                                     d2_tap_row_layers, R, D, Rk.stream);
      }
    }
    if (is_verify) {
      VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                            cudaMemcpyDeviceToDevice, Rk.stream));
    } else {
      kern::launch_m5_scatter_rows(Rk.d_h_final, Rk.d_slot_ids, Rk.d_slot_h_final, R, D, Rk.stream);
    }
  }

  // Vocab-sharded LM head + argmax (or in-graph 32-CTA parallel Top-K + exact Z_sum!) + pinned D2H
  const bool is_mtp_head = (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf);
  const bool use_draft_q4_head = is_mtp_head && draft_q4_head_ready && (Rk.draft_lm_head_q4.ptr != nullptr);
  const DevMatrix& active_lm_head = use_draft_q4_head ? Rk.draft_lm_head_q4 : Rk.lm_head;
  const int total_drafts = (kind == FastPassKind::MtpChainVerify) ? std::max(0, R - std::max(1, n_chains)) : 0;
  const uint32_t* mw = has_mask ? Rk.d_mask_words : nullptr;
  const int ms = has_mask ? mask_stride_words : 0;
  if (top_k > 0) {
    const int eff_tk = top_k;
    const kern::M5TopKScratch tk_sc = Rk.topk_scratch();
    launch_linear(Rk, active_lm_head, Rk.d_h_final, Rk.d_logits, R, D, Rk.V_l, false, det);
    kern::launch_m5_logits_topk(Rk.d_logits, R, Rk.V_l, Rk.v0, eff_tk, mw, ms,
                                Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream,
                                has_temp ? Rk.d_topk_inv_t : nullptr,
                                (Rk.d_topk_stats && Rk.h_topk_stats) ? Rk.d_topk_stats : nullptr,
                                &tk_sc);
    VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                          static_cast<size_t>(R) * static_cast<size_t>(eff_tk) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                          static_cast<size_t>(R) * static_cast<size_t>(eff_tk) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                          static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.stream));
    if (Rk.h_topk_stats && Rk.d_topk_stats) {
      VX_CK(cudaMemcpyAsync(Rk.h_topk_stats, Rk.d_topk_stats,
                            static_cast<size_t>(R) * sizeof(kern::M5TopKStats),
                            cudaMemcpyDeviceToHost, Rk.stream));
    }
    if (kind == FastPassKind::MtpChainVerify && !pp_hybrid && Rk.s_rank == 0 && total_drafts > 0) {
      VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                            static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
    }
    return;
  }

  // Only MtpTrunk/MtpSelf ever consume argmax_prob_out; Target Decode/Verify/MtpChainVerify skip dead __expf() (COMPUTE_ZSUM=false)!
  float* blk_zs = is_mtp_head ? Rk.d_lm_blk_zsum : nullptr;
  float* out_zs = is_mtp_head ? Rk.d_argmax_zsum : nullptr;
  if (!want_logits && use_draft_q4_head && Rk.lm_head.lora_slot < 0 &&
      kern::launch_m5_lm_head_q4s_argmax(Rk.draft_lm_head_q4.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D,
                                         Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                         Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms,
                                         blk_zs, out_zs)) {
    // Handled by fused private Q4S drafter LM head + argmax!
  } else if (!want_logits && Rk.lm_head.lora_slot < 0 && Rk.lm_head.type == kern::kM5TypeQ8S &&
             kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, Rk.d_h_final, R, Rk.V_l, Rk.v0, D,
                                                Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                                Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms,
                                                blk_zs, out_zs, Rk.d_q8_x, det)) {
    // Handled by fused Q8S (Hi+Lo dp4a for R=2..16) LM head + (optional masked) argmax!
  } else {
    launch_linear(Rk, active_lm_head, Rk.d_h_final, Rk.d_logits, R, D, Rk.V_l, false, det);
    kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                           Rk.stream, mw, ms, out_zs);
  }
  VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                        cudaMemcpyDeviceToHost, Rk.stream));
  VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, Rk.stream));
  if (is_mtp_head) {
    VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(R) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
  }
  if (kind == FastPassKind::MtpChainVerify && !pp_hybrid && Rk.s_rank == 0 && total_drafts > 0) {
    VX_CK(cudaMemcpyAsync(Rk.h_mtp_chain_toks, Rk.d_mtp_chain_toks,
                          static_cast<size_t>(total_drafts) * sizeof(int32_t), cudaMemcpyDeviceToHost, Rk.stream));
  }
}


void Mistral5Engine::Impl::run_fast_graph_pass(FastPassKind kind, const std::vector<int32_t>& tokens,
                         const std::vector<int32_t>& sids, const std::vector<int32_t>& pids,
                         const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                         const std::vector<int32_t>& ch_lens, int max_kv_len, bool want_logits,
                         std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                         int top_k, const LogitShapeRow* shapes,
                         std::vector<TopKRow>* topk_out,
                         std::vector<float>* argmax_prob_out) {
  const int R = static_cast<int>(tokens.size());
  const int n_chains = static_cast<int>(ch_slots.size());
  const bool need_sparse = (max_kv_len > idx_topk);
  const bool is_mtp_only = (kind == FastPassKind::MtpTrunk || kind == FastPassKind::MtpSelf);
  const int r_s1 = s1_beg();
  const int r_tp_end = tp_end();
  const int cap_beg = (pp_hybrid && is_mtp_only) ? r_s1 : 0;
  const int cap_end = (ep_aux && is_mtp_only) ? r_tp_end : W;

  if (need_sparse) {
    for (int r = cap_beg; r < r_tp_end; ++r) {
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

  last_logits_r0 = 0;
  last_logits_r1 = 0;
  bool any_mask = false, any_pen = false, any_temp = false;
  if (!want_logits && shapes) prepare_gpu_shapes(shapes, R, 0, any_mask, any_pen, any_temp);
  const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
  // Wave 2.3: Keep T>0 Top-K + exact FP64 Z_sum (with or without grammar mask) 100% INSIDE the CUDA Graph
  // whenever no sparse penalty descriptor needs pre-TopK modification (eliminates +2.08 ms/round MTP_Draft gap!).
  const bool graph_inline_topk = !want_logits && eff_topk > 0 && !any_pen;
  const bool need_epilogue = !want_logits && !graph_inline_topk && (eff_topk > 0 || any_pen);
  const bool graph_want_logits = want_logits || need_epilogue;
  const bool graph_has_mask = (!graph_want_logits && any_mask);
  const bool graph_has_temp = (graph_inline_topk && any_temp);
  const int graph_topk = graph_inline_topk ? eff_topk : 0;

  const GraphKey key{static_cast<int>(kind), R, n_chains, need_sparse ? 1 : 0,
                     graph_want_logits ? 1 : 0, graph_has_mask ? 1 : 0, graph_topk,
                     graph_has_temp ? 1 : 0};
  const GraphEntry& entry = capture_or_get_graph(key, cap_beg, cap_end, [&](int r, RankCtx&) {
    enqueue_fast_pass_rank(r, kind, R, n_chains, need_sparse, graph_want_logits, graph_has_mask,
                           graph_topk, graph_has_temp);
  });

  // 1. Async pinned H2D of tiny step metadata, embeddings, and (when masked) per-rank vocab bitmask slice
  gather_embeddings_to_gpus(tokens, is_mtp_only ? r_s1 : 0, is_mtp_only ? r_tp_end : s0_end(), is_mtp_only && pp_hybrid);
  int32_t* hm_sids = h_meta_pinned;
  int32_t* hm_pids = h_meta_pinned + kLl8MaxRows;
  int32_t* hm_csl = h_meta_pinned + 2 * kLl8MaxRows;
  int32_t* hm_cof = h_meta_pinned + 3 * kLl8MaxRows;
  int32_t* hm_cln = h_meta_pinned + 4 * kLl8MaxRows;
  std::memcpy(hm_sids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t));
  std::memcpy(hm_pids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t));
  if (n_chains > 0) {
    std::memcpy(hm_csl, ch_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
    std::memcpy(hm_cof, ch_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
    std::memcpy(hm_cln, ch_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
  }
  for (int r = cap_beg; r < r_tp_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, hm_sids, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, hm_pids, static_cast<size_t>(R) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
    if (n_chains > 0) {
      VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, hm_csl, static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, hm_cof, static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, hm_cln, static_cast<size_t>(n_chains) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
    if (graph_has_mask && Rk.owns_head_and_mtp) upload_rank_mask_slice(Rk, R);
    if (graph_has_temp && Rk.owns_head_and_mtp && Rk.d_topk_inv_t && h_topk_inv_t_pinned) {
      VX_CK(cudaMemcpyAsync(Rk.d_topk_inv_t, h_topk_inv_t_pinned,
                            static_cast<size_t>(R) * sizeof(float),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
  }

  // 2. Launch per-rank CUDA Graphs (with zero-sync P2P Stage 0 -> Stage 1 handoff in pp_hybrid mode!)
  if (pp_hybrid && !is_mtp_only) {
    VX_CK(cudaSetDevice(ranks[0].dev));
    VX_CK(cudaGraphLaunch(entry.exec[0], ranks[0].stream));
    handoff_s0_to_s1_direct(R);
    for (int r = r_s1; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
  } else {
    for (int r = cap_beg; r < cap_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
    }
  }

  // 2b. For DMTP pass-0 (MtpTrunk), stage post-final_norm MTP hidden state asynchronously onto aux GPU
  if (kind == FastPassKind::MtpTrunk && info.is_dmtp && dflash2_sess) {
    if (R == 1) {
      (void)spec::dflash2::capture_dmtp_hidden(dflash2_sess, sids[0], ranks[0].d_h_final, D, ranks[0].stream);
    } else {
      for (int i = 0; i < R; ++i) {
        (void)spec::dflash2::capture_dmtp_hidden_slot(
            dflash2_sess, sids[static_cast<size_t>(i)],
            ranks[0].d_h_final + static_cast<size_t>(i) * D, D, ranks[0].stream);
      }
    }
  }

  // 3. Optional zero-copy GPU penalty + Top-K/argmax epilogue OR full logits D2H (Stage 1 / TP ranks ONLY!)
  if (need_epilogue) {
    for (int r = r_s1; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (any_pen) {
        VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                              static_cast<size_t>(R) * sizeof(kern::M5PenaltyDesc),
                              cudaMemcpyHostToDevice, Rk.stream));
        kern::launch_m5_apply_logit_penalties(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
      }
      if (any_mask) upload_rank_mask_slice(Rk, R);
      if (eff_topk > 0 && any_temp && Rk.d_topk_inv_t && h_topk_inv_t_pinned) {
        VX_CK(cudaMemcpyAsync(Rk.d_topk_inv_t, h_topk_inv_t_pinned,
                              static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
      const int ms = any_mask ? mask_stride_words : 0;
      if (eff_topk > 0) {
        const kern::M5TopKScratch tk_sc = Rk.topk_scratch();
        kern::launch_m5_logits_topk(Rk.d_logits, R, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                    Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream,
                                    any_temp ? Rk.d_topk_inv_t : nullptr, Rk.d_topk_stats, &tk_sc);
        VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                              static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                              static_cast<size_t>(R) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                              static_cast<size_t>(R) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        if (Rk.h_topk_stats && Rk.d_topk_stats) {
          VX_CK(cudaMemcpyAsync(Rk.h_topk_stats, Rk.d_topk_stats,
                                static_cast<size_t>(R) * sizeof(kern::M5TopKStats),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
      } else {
        kern::launch_m5_argmax(Rk.d_logits, R, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                               Rk.stream, mw, ms, Rk.d_argmax_zsum);
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(R) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(R) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
      }
    }
  } else if (want_logits && logits_out) {
    logits_out->resize(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
    for (int r = r_s1; r < r_tp_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (Rk.h_logits_pinned) {
        VX_CK(cudaMemcpyAsync(Rk.h_logits_pinned, Rk.d_logits,
                              static_cast<size_t>(R) * static_cast<size_t>(Rk.V_l) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
      } else {
        for (int i = 0; i < R; ++i) {
          float* dst = (*logits_out)[static_cast<size_t>(i)].data() + Rk.v0;
          VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
    }
  }

  // 4. Synchronize active ranks & merge global Top-K / argmax
  for (int r = cap_beg; r < cap_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    Rk.emb_inflight = false;
  }
  if (want_logits && logits_out) {
    for (int r = r_s1; r < r_tp_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (!Rk.h_logits_pinned) continue;
      for (int i = 0; i < R; ++i) {
        std::memcpy((*logits_out)[static_cast<size_t>(i)].data() + Rk.v0,
                    Rk.h_logits_pinned + static_cast<size_t>(i) * static_cast<size_t>(Rk.V_l),
                    static_cast<size_t>(Rk.V_l) * sizeof(float));
      }
    }
  }
  if (graph_want_logits || graph_inline_topk) {
    last_logits_r0 = 0;
    last_logits_r1 = R;
  }
  emb_inflight = false;
  st.expert_cells += static_cast<uint64_t>(R) * K_top *
                     static_cast<uint64_t>(is_mtp_only ? 1 : n_moe);

  argmax_out.assign(static_cast<size_t>(R), -1);
  if (argmax_prob_out) argmax_prob_out->assign(static_cast<size_t>(R), 1.0f);
  if (eff_topk > 0) {
    topk_out->resize(static_cast<size_t>(R));
    merge_global_topk_rows(R, eff_topk, eff_topk, 0, *topk_out, argmax_out, /*has_stats=*/true);
  } else {
    for (int i = 0; i < R; ++i) {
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
      argmax_out[static_cast<size_t>(i)] = (best_id < V) ? best_id : -1;
      if (argmax_prob_out && best_id < V && std::isfinite(best_v)) {
        double z_tot = 0.0;
        for (int r = r_s1; r < r_tp_end; ++r) {
          const float rv = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t rid = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          const float rz = ranks[static_cast<size_t>(r)].h_argmax_zsum[i];
          if (rid >= 0 && std::isfinite(rv) && rz > 0.0f) {
            z_tot += static_cast<double>(rz) * std::exp(static_cast<double>(rv - best_v));
          }
        }
        (*argmax_prob_out)[static_cast<size_t>(i)] =
            (z_tot > 0.0 && std::isfinite(z_tot)) ? static_cast<float>(std::clamp(1.0 / z_tot, 0.0, 1.0)) : 1.0f;
      }
    }
  }
}


// ---- Standard Batched Decode (1 token per slot, commits immediately) ----
void Mistral5Engine::Impl::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  out.argmax.clear();
  out.logits.clear();
  out.topk.clear();
  if (rows.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  const int R = static_cast<int>(rows.size());
  if (R > ranks[0].buf_rows) fail("mistral5: decode_batch rows {} exceeds buf_rows {}", R, ranks[0].buf_rows);
  std::vector<int32_t> tokens(static_cast<size_t>(R));
  std::vector<int32_t> sids(static_cast<size_t>(R));
  std::vector<int32_t> pids(static_cast<size_t>(R));
  std::vector<int32_t> offs(static_cast<size_t>(R));
  std::vector<int32_t> lens(static_cast<size_t>(R), 1);
  std::vector<LogitShapeRow> shapes(static_cast<size_t>(R));
  bool any_logits = false;
  bool any_shape = false;
  int max_topk = 0;

  for (int i = 0; i < R; ++i) {
    const int sl = rows[static_cast<size_t>(i)].slot;
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: invalid slot {}", sl);
    }
    if (slots[static_cast<size_t>(sl)].pos >= cfg.max_context) {
      fail_request(sl, "mistral5: slot {} reached max_context {}", sl, cfg.max_context);
    }
    tokens[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].token;
    sids[static_cast<size_t>(i)] = sl;
    pids[static_cast<size_t>(i)] = slots[static_cast<size_t>(sl)].pos;
    offs[static_cast<size_t>(i)] = i;
    if (rows[static_cast<size_t>(i)].want_logits) any_logits = true;
    if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
    if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties() ||
        rows[static_cast<size_t>(i)].shape.has_temperature()) {
      any_shape = true;
      shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
    }
  }
  const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
  const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;

  // Keep MTP KV synchronized on non-speculative decode steps
  if (mtp_mf) {
    std::vector<int32_t> wt, ws, wp;
    for (int i = 0; i < R; ++i) {
      const int sl = sids[static_cast<size_t>(i)];
      if (slots[static_cast<size_t>(sl)].has_h_final && pids[static_cast<size_t>(i)] > 0) {
        wt.push_back(tokens[static_cast<size_t>(i)]);
        ws.push_back(sl);
        wp.push_back(pids[static_cast<size_t>(i)] - 1);
      }
    }
    if (!wt.empty()) {
      if (mtp_graphs_enabled && static_cast<int>(wt.size()) <= kLl8MaxRows) {
        mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, wt, ws, wp);
      } else {
        const int r_s1 = s1_beg();
        const int r_end = tp_end();
        for (size_t i = 0; i < wt.size(); ++i) {
          const int sl = ws[i];
          const float* h_prevs[kMaxWorld] = {};
          for (int r = r_s1; r < r_end; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
        }
      }
    }
  }

  if (dflash2_sess) spec::dflash2::on_window_disarm(dflash2_sess, false);

  int min_cells_cap = std::min(ranks[0].max_cells_cap, ranks[static_cast<size_t>(s1_beg())].max_cells_cap);
  for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
    min_cells_cap = std::min(min_cells_cap, ranks[static_cast<size_t>(ar)].max_cells_cap);
  }
  if (graphs_enabled && R <= kLl8MaxRows && R * K_top <= min_cells_cap) {
    int max_kv_len = 1;
    for (int32_t p : pids) max_kv_len = std::max(max_kv_len, p + 1);
    std::vector<std::vector<float>> all_lg;
    run_fast_graph_pass(FastPassKind::Decode, tokens, sids, pids, sids, offs, lens, max_kv_len,
                        any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                        eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
    for (int i = 0; i < R; ++i) {
      SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
      sm.pos += 1;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;
    }
    if (any_logits) {
      out.logits.resize(static_cast<size_t>(R));
      for (int i = 0; i < R; ++i) {
        if (rows[static_cast<size_t>(i)].want_logits) out.logits[static_cast<size_t>(i)] = std::move(all_lg[static_cast<size_t>(i)]);
      }
    }
  } else {
    run_trunk_chunk(RunMode::Decode, tokens, sids, pids, sids, offs, lens, -1, 0);

    // Save h_final per slot and advance positions (Stage 1 / TP ranks ONLY!)
    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    for (int r = r_s1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      for (int i = 0; i < R; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              Rk.d_h_final + static_cast<size_t>(i) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
    }
    for (int i = 0; i < R; ++i) {
      SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
      sm.pos += 1;
      sm.mtp_kv_pos = std::max(0, sm.pos - 1);
      sm.has_h_final = true;
    }

    const float* h_ptrs[kMaxWorld] = {};
    for (int r = r_s1; r < r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
    std::vector<std::vector<float>> all_lg;
    run_lm_head(h_ptrs, R, any_logits, out.argmax, any_logits ? &all_lg : nullptr,
                eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
    if (any_logits) {
      out.logits.resize(static_cast<size_t>(R));
      for (int i = 0; i < R; ++i) {
        if (rows[static_cast<size_t>(i)].want_logits) out.logits[static_cast<size_t>(i)] = std::move(all_lg[static_cast<size_t>(i)]);
      }
    }
  }

  if (dflash2_sess && d_dflash2_tap_buf) {
    std::vector<int> d2_rows;
    d2_rows.reserve(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) {
      if (d2_should_commit(slots[static_cast<size_t>(sids[static_cast<size_t>(i)])])) d2_rows.push_back(i);
    }
    if (d2_rows.size() == 1) {
      const int i0 = d2_rows[0];
      spec::dflash2::on_commit(dflash2_sess, sids[static_cast<size_t>(i0)], d_dflash2_tap_buf,
                               i0 == 0 ? nullptr : &d2_rows[0],
                               &pids[static_cast<size_t>(i0)], &tokens[static_cast<size_t>(i0)], 1,
                               /*is_prefill=*/false, ranks[0].stream);
    } else if (d2_rows.size() > 1) {
      std::vector<spec::dflash2::CommitItem> citems(d2_rows.size());
      for (size_t k = 0; k < d2_rows.size(); ++k) {
        const int i = d2_rows[k];
        citems[k] = {sids[static_cast<size_t>(i)], &d2_rows[k],
                     &pids[static_cast<size_t>(i)], &tokens[static_cast<size_t>(i)], 1};
      }
      spec::dflash2::on_commit_batch(dflash2_sess, d_dflash2_tap_buf, citems.data(),
                                     static_cast<int>(citems.size()),
                                     /*is_prefill=*/false, ranks[0].stream);
    }
  }

  st.decode_tokens += static_cast<uint64_t>(R);
  st.decode_windows += 1;
  st.decode_ms += ms_since(t0);
}


bool Mistral5Engine::Impl::compute_embedding(const std::vector<int32_t>& tokens,
                                             std::vector<float>& out_vec,
                                             std::string& err) {
  out_vec.clear();
  if (tokens.empty()) {
    err = "embedding input must not be empty";
    return false;
  }
  if (static_cast<int>(tokens.size()) > cfg.max_context) {
    err = std::format("embedding input of {} tokens exceeds max_context ({})",
                      tokens.size(), cfg.max_context);
    return false;
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || tokens[i] >= V) {
      err = std::format("mistral5: embedding token {} at index {} outside active vocabulary ({})",
                        tokens[i], i, V);
      return false;
    }
  }
  const int sl = open_slot();
  if (sl < 0) {
    err = "no free backend slot available for embedding computation";
    return false;
  }
  struct SlotGuard {
    Impl* self;
    int slot;
    ~SlotGuard() {
      try {
        if (self && slot >= 0) self->close_slot(slot);
      } catch (...) {
      }
    }
  } slot_guard{this, sl};

  try {
    const int n_tot = static_cast<int>(tokens.size());
    const int chunk = pp_hybrid ? std::min(cfg.prefill_chunk, pp_buf_rows) : cfg.prefill_chunk;
    const int r_s1 = s1_beg();
    const int r_end = tp_end();
    std::vector<double> accum(static_cast<size_t>(D), 0.0);
    std::vector<float> h_chunk;

    for (int c0 = 0; c0 < n_tot; c0 += chunk) {
      const int cb = std::min(chunk, n_tot - c0);
      const int pos0 = slots[static_cast<size_t>(sl)].pos;
      std::vector<int32_t> c_toks(tokens.begin() + c0, tokens.begin() + c0 + cb);
      std::vector<int32_t> c_slots(static_cast<size_t>(cb), sl);
      std::vector<int32_t> c_pos(static_cast<size_t>(cb));
      for (int i = 0; i < cb; ++i) c_pos[static_cast<size_t>(i)] = pos0 + i;
      const std::vector<int32_t> ch_s{sl}, ch_o{0}, ch_l{cb};

      if (dflash2_sess) spec::dflash2::on_window_disarm(dflash2_sess, false);
      run_trunk_chunk(RunMode::Prefill, c_toks, c_slots, c_pos, ch_s, ch_o, ch_l, sl, pos0);
      slots[static_cast<size_t>(sl)].pos += cb;

      RankCtx& RS1 = ranks[static_cast<size_t>(r_s1)];
      h_chunk.resize(static_cast<size_t>(cb) * static_cast<size_t>(D));
      VX_CK(cudaSetDevice(RS1.dev));
      VX_CK(cudaMemcpyAsync(h_chunk.data(), RS1.d_h_final,
                            h_chunk.size() * sizeof(float), cudaMemcpyDeviceToHost, RS1.stream));
      VX_CK(cudaStreamSynchronize(RS1.stream));
      for (int row = 0; row < cb; ++row) {
        const float* src = h_chunk.data() + static_cast<size_t>(row) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) {
          accum[static_cast<size_t>(d)] += static_cast<double>(src[d]);
        }
      }
    }

    for (int r = 0; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }

    const double inv_n = 1.0 / static_cast<double>(n_tot);
    double norm_sq = 0.0;
    for (int d = 0; d < D; ++d) {
      accum[static_cast<size_t>(d)] *= inv_n;
      norm_sq += accum[static_cast<size_t>(d)] * accum[static_cast<size_t>(d)];
    }
    const double inv_norm = (norm_sq > 1e-24 && std::isfinite(norm_sq)) ? (1.0 / std::sqrt(norm_sq)) : 1.0;
    out_vec.resize(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) {
      const double v = accum[static_cast<size_t>(d)] * inv_norm;
      out_vec[static_cast<size_t>(d)] = std::isfinite(v) ? static_cast<float>(v) : 0.0f;
    }
    return true;
  } catch (const DeviceFaultError&) {
    throw;
  } catch (const std::exception& e) {
    out_vec.clear();
    err = e.what();
    return false;
  }
}

}  // namespace vx::mistral5::vtq_mod
