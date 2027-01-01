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
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, Rk.stage);
  if (!plan.is_fused()) return false;
  const auto& st_peers = stage_ll8_peers(Rk.stage);
  const bool st_host = stage_ll8_is_host(Rk.stage);
  const size_t st_stride = stage_ll8_stride(Rk.stage);
  if (sync_id >= 256) {
    kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
    sync_id = 0;
  }
  const int sid = sync_id++;
  const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
  kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
      st_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
      Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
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
  if (next_l >= Rk.layer_end && next_l < hp.n_layer) return false;  // Intermediate stage boundary
  const bool next_is_moe = (next_l < Rk.layer_end) &&
                           (Rk.layers[static_cast<size_t>(next_l)].ffn_kind == model::FfnKind::MoE) &&
                           Rk.layers[static_cast<size_t>(next_l)].moe.shortcut_moe &&
                           (Rk.layers[static_cast<size_t>(next_l)].moe.sc_norm != nullptr);
  const M5CollectivePlan plan = plan_fused_ar(
      next_is_moe ? M5CollectiveOp::WideResDualNorm : M5CollectiveOp::WideResSingleNorm, R, Rk.stage);
  if (!plan.is_fused()) return false;
  const auto& st_peers = stage_ll8_peers(Rk.stage);
  const bool st_host = stage_ll8_is_host(Rk.stage);
  const size_t st_stride = stage_ll8_stride(Rk.stage);
  if (sync_id >= 256) {
    kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
    sync_id = 0;
  }
  const int sid = sync_id++;
  if (next_l < Rk.layer_end) {
    const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
    const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
    if (next_is_moe) {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          st_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
          nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc,
          rms_eps, R, D, Rk.stream);
    } else {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          st_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
          0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
  } else {
    kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
        st_peers, Rk.s_rank, Rk.s_world, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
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
  for (int i = 0; i < R; ++i) {
    ensure_kv_pages(slot_ids[static_cast<size_t>(i)], mtp_pos_ids[static_cast<size_t>(i)] + 1);
  }
  const int r_beg = head_beg();
  const int r_end = head_end();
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
      const auto& st_peers = stage_ll8_peers(Rk.stage);
      const bool st_host = stage_ll8_is_host(Rk.stage);
      const size_t st_stride = stage_ll8_stride(Rk.stage);
      const int st_pm = stage_ll8_pack_mode(Rk.stage);
      // Wave 6A Rank #2: TP-4 column-sharded mtp.proj with disjoint ring slot (2 for Slot, 3 for Ver) -> zero pre-MTP sync!
      kern::launch_m5_linear(nullptr, Rk.mtp.proj.type, Rk.mtp.proj.ptr,
                             Rk.d_mtp_cat + Rk.mtp.proj_c0, Rk.d_ar_buf,
                             R, D, Rk.mtp.proj_nc, 2 * D, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                     Rk.d_ll8_epoch, st_stride, Rk.stream);
      const M5CollectivePlan proj_plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, Rk.stage);
      if (proj_plan.is_fused()) {
        kern::launch_m5_ll16_bf16_ar_copy_rmsnorm(
            st_peers, Rk.s_rank, Rk.s_world, proj_plan.use_ll16_bf16,
            Rk.d_ll8_epoch, wm_sid, st_stride, Rk.d_row_bars, proj_plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, Rk.d_x_mix, rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_ll8_allreduce(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                      Rk.d_ll8_epoch, wm_sid, st_stride, Rk.d_ar_buf,
                                      static_cast<int64_t>(R) * D, Rk.stream, st_pm);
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
                              Rk.make_kv_view(true, 0, cfg.max_context),
                              Rk.d_slot_ids, Rk.d_pos_ids, R, kv_mode, Rk.stream);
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
  for (int i = 0; i < R; ++i) {
    ensure_kv_pages(slot_ids[static_cast<size_t>(i)], mtp_pos_ids[static_cast<size_t>(i)] + 1);
  }
  const int r_beg = head_beg();
  const int r_end = head_end();
  const int st_id = pp_multi ? ranks[static_cast<size_t>(r_beg)].stage : 1;
  const bool det = det_mode();
  const bool proj_tp = ranks[static_cast<size_t>(r_beg)].mtp.proj_tp_sharded && (r_end - r_beg > 1);
  if (proj_tp) begin_ll8_pass(st_id);
  gather_embeddings_to_gpus(tokens, r_beg, r_end, pp_hybrid || pp_multi);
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
    if (!try_eager_fused_ar_mtp_copy_norm(r_beg, r_end, st_id, R)) {
      allreduce_ar_buf(static_cast<int64_t>(R) * D, false, st_id);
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
                              Rk.make_kv_view(true, 0, cfg.max_context),
                              Rk.d_slot_ids, Rk.d_pos_ids, R, kv_mode, Rk.stream);
  }
}


// ---- Unified Trunk Forward Pass (Stage-aware: supports both single-stage TP+EP and 1+4 PP-Hybrid!) ----

bool Mistral5Engine::Impl::can_use_segmented_graphs(RunMode mode, int R) const {
  if (pp_multi || !seg_graphs_enabled || pp_hybrid || dflash2_sess != nullptr) return false;
  if (tp_end() > 1 && !ll8_enabled) return false;
  if (mode != RunMode::Decode && mode != RunMode::Verify) return false;
  if (R <= 0 || R >= 16 || n_moe <= 0) return false;
  const bool is_local_s3 = seg_s3_enabled && cpu_moe_enabled && cpu_moe != nullptr && !remote_aux_active;
  const bool is_remote_2srv = remote_all_vram_2server && remote_aux_active && remote_aux && remote_aux->is_ready();
  if (!is_local_s3 && !is_remote_2srv) return false;
  if (is_remote_2srv && static_cast<int>(layer_is_remote_global.size()) != hp.n_layer) return false;
  const RankCtx& RL = ranks[0];
  if (!RL.route_stream || !RL.copy_stream || !RL.sc_ready || !RL.router_ready || !RL.d2h_ready || !RL.d_q8_x_route ||
      !RL.h_cpu_z_in) {
    return false;
  }
  if (is_remote_2srv && (!RL.d_remote_z_out || !RL.d_remote_z_out_f16)) return false;
  if (is_local_s3 && (!RL.d_cpu_z_out || !RL.h_cpu_z_out[0] || !RL.h_cpu_z_out[1])) return false;
  const int r_tp_end = tp_end();
  for (int r = 0; r < W; ++r) {
    if (R * K_top > ranks[static_cast<size_t>(r)].max_cells_cap) return false;
  }
  for (int l = 0; l < hp.n_layer; ++l) {
    if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
    if (is_remote_2srv && layer_is_remote_global[static_cast<size_t>(l)].empty()) return false;
    const MoeLayerWeights& m0 = RL.layers[static_cast<size_t>(l)].moe;
    if (!m0.shortcut_moe || m0.gate_inp.lora_slot >= 0 || m0.routed_down.lora_slot >= 0) return false;
    for (int r = 0; r < W; ++r) {
      const MoeLayerWeights& mr = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(l)].moe;
      if (!mr.has_gpu_static_table()) return false;
      if (is_remote_2srv && !mr.vram_slot.empty()) return false;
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
      // Sync all secondary streams (and drain any inflight LFU+LRU promo) before capturing.
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        if (Rk.promo_inflight) reap_rank_promo(Rk, /*block=*/true);
        VX_CK(cudaSetDevice(Rk.dev));
        if (Rk.route_stream) VX_CK(cudaStreamSynchronize(Rk.route_stream));
        if (Rk.copy_stream) VX_CK(cudaStreamSynchronize(Rk.copy_stream));
        if (Rk.shared_stream) VX_CK(cudaStreamSynchronize(Rk.shared_stream));
        if (Rk.promo_stream) VX_CK(cudaStreamSynchronize(Rk.promo_stream));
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

  const bool is_local_s3 = seg_s3_enabled && cpu_moe_enabled && cpu_moe != nullptr && !remote_aux_active;
  for (const SegMoeGraphs& seg : entry.moe_segs) {
    if (is_local_s3) {
      // Reap completed async LFU+LRU promotions BEFORE launching seg.mix_moe so host m.vram_slot and
      // GPU m.d_static_up_ptr/d_static_dn_ptr are 100% lockstep synchronized!
      for (int r = 0; r < W; ++r) {
        if (ranks[static_cast<size_t>(r)].promo_inflight) {
          reap_rank_promo(ranks[static_cast<size_t>(r)], /*block=*/false);
        }
      }
    }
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

    // C. Wait ONLY for tiny route+D2H (completely hidden behind SegMixMoE[l]!) & run Local S3 CPU MoE OR RemoteAux!
    const auto s3_td0 = (is_local_s3 && prof_s3_on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    VX_CK(cudaSetDevice(RL.dev));
    VX_CK(cudaEventSynchronize(RL.d2h_ready));
    if (is_local_s3 && prof_s3_on) {
      s3_prof.d2h_ms += ms_since(s3_td0);
      ++s3_prof.calls;
    }

    if (is_local_s3) {
      const int layer_idx = seg.layer_idx;
      const int32_t* top_ids = RL.h_top_ids;
      const float* top_w = RL.h_top_w;
      if (static_cast<int>(s3_e_cnt.size()) < E) s3_e_cnt.resize(static_cast<size_t>(E));
      if (static_cast<int>(s3_e_off.size()) < E + 1) s3_e_off.resize(static_cast<size_t>(E + 1));
      std::fill(s3_e_cnt.begin(), s3_e_cnt.begin() + E, 0);
      for (int i = 0; i < n_cells; ++i) {
        const int32_t ge = top_ids[i];
        if (ge >= 0 && ge < E) ++s3_e_cnt[static_cast<size_t>(ge)];
      }
      int tot_c = 0;
      for (int e = 0; e < E; ++e) {
        s3_e_off[static_cast<size_t>(e)] = tot_c;
        tot_c += s3_e_cnt[static_cast<size_t>(e)];
      }
      s3_e_off[static_cast<size_t>(E)] = tot_c;
      if (static_cast<int>(s3_all_row.size()) < tot_c) {
        s3_all_row.resize(static_cast<size_t>(tot_c));
        s3_all_w.resize(static_cast<size_t>(tot_c));
      }
      int32_t e_cur_stack[512];
      std::vector<int32_t> e_cur_vec;
      int32_t* e_cur_p = e_cur_stack;
      if (E > 512) {
        e_cur_vec.resize(static_cast<size_t>(E));
        e_cur_p = e_cur_vec.data();
      }
      std::memcpy(e_cur_p, s3_e_off.data(), static_cast<size_t>(E) * sizeof(int32_t));
      for (int row = 0; row < R; ++row) {
        for (int k = 0; k < K_top; ++k) {
          const int idx = row * K_top + k;
          const int32_t ge = top_ids[idx];
          if (ge >= 0 && ge < E) {
            const int dst = e_cur_p[ge]++;
            s3_all_row[static_cast<size_t>(dst)] = row;
            s3_all_w[static_cast<size_t>(dst)] = top_w[idx];
          }
        }
      }

      const bool allow_promo = dynamic_cache_enabled && (R <= 8);
      int promo_cand_le[kMaxWorld];
      int promo_vic_slot[kMaxWorld];
      int promo_vic_cls[kMaxWorld];
      s3_cpu_tasks.clear();
      for (int r = 0; r < W; ++r) {
        promo_cand_le[r] = -1;
        promo_vic_slot[r] = -1;
        promo_vic_cls[r] = -1;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const bool has_cache = (!m.vram_slot.empty()) && (m.is_ragged ? !m.dyn_classes.empty() : (m.n_res > 0));
        if (has_cache) {
          ++m.cache_tick;
          if (allow_promo) {
            if (static_cast<int>(s3_active_le.size()) < m.E_l) s3_active_le.resize(static_cast<size_t>(m.E_l));
            std::fill(s3_active_le.begin(), s3_active_le.begin() + m.E_l, uint8_t{0});
          }
        }
        auto& off_les = s3_rank_off_les[r];
        off_les.clear();
        for (int le = 0; le < m.E_l; ++le) {
          const int ge = m.e0 + le;
          const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
          if (cnt <= 0) continue;
          if (has_cache) {
            m.exp_hits[static_cast<size_t>(le)] += static_cast<uint32_t>(cnt);
            m.exp_last_used[static_cast<size_t>(le)] = m.cache_tick;
            if (allow_promo) s3_active_le[static_cast<size_t>(le)] = 1u;
          }
          if (m.dev_up(le) != nullptr) {
            s3_cache_hits += static_cast<uint64_t>(cnt);
          } else {
            s3_cache_misses += static_cast<uint64_t>(cnt);
            off_les.push_back(le);
            const int b = s3_e_off[static_cast<size_t>(ge)];
            const int ffe = m.exp_ff_loc(le);
            s3_cpu_tasks.push_back({m.host_up_raw(le), m.host_down_raw(le), m.vtype_up, m.vtype_down,
                                    b, b + cnt, ffe, m.w_dn_neuron_major, m.exp_numa_loc(le)});
            st.expert_misses += 1;
            st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
          }
        }
        if (allow_promo && has_cache && !Rk.promo_inflight && !off_les.empty()) {
          if (m.is_ragged && !m.dyn_classes.empty()) {
            int best_le = -1, best_cls = -1, best_cnt = 0;
            uint32_t best_hits = 0;
            double best_score = -1.0;
            for (int le : off_les) {
              const int cls = (static_cast<size_t>(le) < m.exp_dyn_class.size())
                                  ? static_cast<int>(m.exp_dyn_class[static_cast<size_t>(le)])
                                  : -1;
              if (cls < 0) continue;
              const size_t pb = m.exp_pair_bytes_loc(le);
              if (pb == 0) continue;
              const uint32_t h = m.exp_hits[static_cast<size_t>(le)];
              const int c = s3_e_cnt[static_cast<size_t>(m.e0 + le)];
              const double sc = static_cast<double>(h) / static_cast<double>(pb);
              if (best_le < 0 || sc > best_score || (sc == best_score && c > best_cnt)) {
                best_le = le; best_cls = cls; best_hits = h; best_cnt = c; best_score = sc;
              }
            }
            if (best_le >= 0 && best_cls >= 0) {
              const auto& dc = m.dyn_classes[static_cast<size_t>(best_cls)];
              int vic_slot = -1;
              bool vic_empty = false;
              uint32_t vic_hits = std::numeric_limits<uint32_t>::max();
              double vic_score = std::numeric_limits<double>::max();
              uint64_t vic_lru = std::numeric_limits<uint64_t>::max();
              for (int s = 0; s < dc.n_slots; ++s) {
                const int oe = dc.slot_exp[static_cast<size_t>(s)];
                if (oe < 0) { vic_slot = s; vic_empty = true; vic_hits = 0u; vic_score = 0.0; break; }
                if (s3_active_le[static_cast<size_t>(oe)]) continue;
                const uint32_t oh = m.exp_hits[static_cast<size_t>(oe)];
                const uint64_t ol = m.exp_last_used[static_cast<size_t>(oe)];
                const size_t opb = std::max<size_t>(1ULL, m.exp_pair_bytes_loc(oe));
                const double osc = static_cast<double>(oh) / static_cast<double>(opb);
                if (vic_slot < 0 || osc < vic_score || (osc == vic_score && ol < vic_lru)) {
                  vic_slot = s; vic_hits = oh; vic_score = osc; vic_lru = ol;
                }
              }
              const bool pass = vic_empty ? (best_hits >= 1u)
                                          : ((vic_hits == 0u) ? (best_hits >= 2u)
                                                              : (best_hits >= 2u && best_score >= vic_score * 1.5));
              if (vic_slot >= 0 && pass) {
                promo_cand_le[r] = best_le;
                promo_vic_slot[r] = vic_slot;
                promo_vic_cls[r] = best_cls;
              }
            }
          } else if (!m.is_ragged && m.n_res > 0) {
            int best_le = -1, best_cnt = 0;
            uint32_t best_hits = 0;
            for (int le : off_les) {
              const uint32_t h = m.exp_hits[static_cast<size_t>(le)];
              const int c = s3_e_cnt[static_cast<size_t>(m.e0 + le)];
              if (best_le < 0 || h > best_hits || (h == best_hits && c > best_cnt)) {
                best_le = le; best_hits = h; best_cnt = c;
              }
            }
            int vic_slot = -1;
            bool vic_empty = false;
            uint32_t vic_hits = std::numeric_limits<uint32_t>::max();
            uint64_t vic_lru = std::numeric_limits<uint64_t>::max();
            for (int s = 0; s < m.n_res; ++s) {
              const int oe = m.slot_exp[static_cast<size_t>(s)];
              if (oe < 0) { vic_slot = s; vic_empty = true; vic_hits = 0u; break; }
              if (s3_active_le[static_cast<size_t>(oe)]) continue;
              const uint32_t oh = m.exp_hits[static_cast<size_t>(oe)];
              const uint64_t ol = m.exp_last_used[static_cast<size_t>(oe)];
              if (vic_slot < 0 || oh < vic_hits || (oh == vic_hits && ol < vic_lru)) {
                vic_slot = s; vic_hits = oh; vic_lru = ol;
              }
            }
            const uint32_t promo_thresh =
                vic_empty ? 1u : ((vic_hits == 0u) ? 2u : (vic_hits + std::max<uint32_t>(3u, vic_hits / 2u)));
            if (best_le >= 0 && vic_slot >= 0 && best_hits >= promo_thresh) {
              promo_cand_le[r] = best_le;
              promo_vic_slot[r] = vic_slot;
              promo_vic_cls[r] = -1;
            }
          }
        }
      }

      // Execute CPU-missed experts on EPYC pool in 100% overlap with seg.mix_moe (or seg.moe_local) on all 6 GPUs!
      if (!seg.merged_mix_moe) {
        int cp = -1;
        if (!s3_cpu_tasks.empty()) {
          cp = RL.cpu_out_parity;
          RL.cpu_out_parity ^= 1;
          if (RL.cpu_h2d_inflight[cp]) {
            VX_CK(cudaSetDevice(RL.dev));
            VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cp]));
            RL.cpu_h2d_inflight[cp] = false;
          }
          S3CpuAsyncRunner::Job cj{};
          cj.pool = cpu_moe.get();
          cj.tasks = s3_cpu_tasks.data();
          cj.n_tasks = static_cast<int>(s3_cpu_tasks.size());
          cj.cell_rows = s3_all_row.data();
          cj.cell_w = s3_all_w.data();
          cj.z_in = RL.h_cpu_z_in;
          cj.R = R;
          cj.D_lat = D_lat;
          cj.exp_ff = 0;
          cj.clamp_c = clamp_c;
          cj.use_i8 = cpu_moe_i8 && !cfg.exact_mode;
          cj.det_reduce = false;
          cj.z_out = RL.h_cpu_z_out[cp];
          s3_cpu_runner.submit(cj);
        }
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
        if (cp >= 0) {
          const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          s3_cpu_runner.wait_and_rethrow();
          if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cp], z_out_bytes, cudaMemcpyHostToDevice, RL.stream));
          VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
          RL.cpu_h2d_inflight[cp] = true;
          kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
        }
      } else if (!s3_cpu_tasks.empty()) {
        const int cp = RL.cpu_out_parity;
        RL.cpu_out_parity ^= 1;
        if (RL.cpu_h2d_inflight[cp]) {
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cp]));
          RL.cpu_h2d_inflight[cp] = false;
        }
        const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cpu_moe->execute(s3_cpu_tasks.data(), static_cast<int>(s3_cpu_tasks.size()),
                         s3_all_row.data(), s3_all_w.data(), RL.h_cpu_z_in,
                         R, D_lat, 0, clamp_c, cpu_moe_i8 && !cfg.exact_mode, false, RL.h_cpu_z_out[cp]);
        if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cp], z_out_bytes, cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
        RL.cpu_h2d_inflight[cp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }

      // F. Launch SegPostMoE[l] across all NVLink ranks!
      for (int r = 0; r < r_tp_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaGraphLaunch(seg.post[r], Rk.stream));
      }

      // G. Kick non-blocking background LFU+LRU promotion (coherent with GPU d_static_up_ptr / d_static_dn_ptr)!
      bool queued_any = false;
      for (int r = 0; r < W; ++r) {
        const int cand_le = promo_cand_le[r];
        const int vic_slot = promo_vic_slot[r];
        const int vic_cls = promo_vic_cls[r];
        if (cand_le < 0 || vic_slot < 0) continue;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
        const int old_exp = (vic_cls >= 0)
                                ? m.dyn_classes[static_cast<size_t>(vic_cls)].slot_exp[static_cast<size_t>(vic_slot)]
                                : m.slot_exp[static_cast<size_t>(vic_slot)];
        if (old_exp >= 0) {
          m.vram_slot[static_cast<size_t>(old_exp)] = -1;
          if (m.d_static_up_ptr && m.d_static_dn_ptr) {
            VX_CK(cudaMemsetAsync(m.d_static_up_ptr + old_exp, 0, sizeof(uint64_t), Rk.stream));
            VX_CK(cudaMemsetAsync(m.d_static_dn_ptr + old_exp, 0, sizeof(uint64_t), Rk.stream));
          }
        }
        if (vic_cls >= 0) {
          m.dyn_classes[static_cast<size_t>(vic_cls)].slot_exp[static_cast<size_t>(vic_slot)] = -1;
        } else {
          m.slot_exp[static_cast<size_t>(vic_slot)] = -1;
        }
        Rk.promo_inflight = true;
        Rk.promo_moe = &m;
        Rk.promo_le = cand_le;
        Rk.promo_slot = vic_slot;
        Rk.promo_cls = vic_cls;
        promo_gpu_recorded[r].store(false, std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lk(promo_mu);
          promo_q.push_back({r, &m, cand_le, vic_slot, vic_cls});
        }
        queued_any = true;
      }
      if (queued_any) promo_cv.notify_one();
      continue;
    }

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
  if (!pp_multi && stage_id == 0 && can_use_segmented_graphs(mode, R)) {
    run_trunk_stage_body_segmented_graphs(mode, R, max_kv_len, n_chains);
    return;
  }
  const int r_beg = pp_multi ? stages[static_cast<size_t>(stage_id)]->r_beg : ((pp_hybrid && stage_id == 1) ? 1 : 0);
  const int r_end = pp_multi ? stages[static_cast<size_t>(stage_id)]->r_end : ((pp_hybrid && stage_id == 0) ? 1 : tp_end());
  const int l_beg = ranks[static_cast<size_t>(r_beg)].layer_beg;
  const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
  const bool is_final_stage = ranks[static_cast<size_t>(r_beg)].owns_head_and_mtp;
  const int prof_r = prof_rank();
  const bool do_prof = prof_on && (!pp_multi || stage_id == static_cast<int>(stages.size()) - 1);
  const bool do_vxp = !pp_multi && vx_profile_on;

  bool next_attn_ready = false;
  bool final_ready = false;
  static const bool kSpPrefillEnabled = []() -> bool {
    const char* e = std::getenv("VX_M5_SP_PREFILL");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  const bool sp_pf = kSpPrefillEnabled && (mode == RunMode::Prefill) && !det_mode() && !pp_hybrid &&
                     stage_p2p_nvlink(stage_id) && rs_ag_ar_enabled && (r_end - r_beg == 4) &&
                     (R >= 64) && ((R & 3) == 0) && ((D & 7) == 0) && (D <= 6144) &&
                     (dflash2_sess == nullptr) && !trace_on &&
                     (ranks[static_cast<size_t>(r_beg)].d_ar_rs_f16[0] != nullptr);
  int vxp_moe_layers = 0;
  if (do_vxp && is_final_stage) {
    vxp_begin_step(mode == RunMode::Prefill);
  }
  for (int l = l_beg; l < l_end; ++l) {
    if (do_vxp && vxp.in_step) vxp.cur_layer = l;
    struct LookaheadScopeGuard {
      Impl* self;
      bool active;
      ~LookaheadScopeGuard() {
        if (active) self->cancel_sc_lookahead();
      }
    } la_guard{this, !pp_multi};
    const bool is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
    const model::FfnKind fk = ffn_kinds[static_cast<size_t>(l)];
    const bool is_interm_last = (l + 1 == l_end) && !is_final_stage;
    if (fk == model::FfnKind::MoE) ++vxp_moe_layers;

    // 1. Wide Residual Reader(s) from streams_pre (skipped when fused with previous layer's WideResWrite!)
    if (!next_attn_ready) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (do_prof && r == prof_r) prof_begin();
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
        if (do_prof && r == prof_r) prof_end(prof.wide_res);
      }
    }
    next_attn_ready = false;

    // Upgrade 3: Shortcut-MoE Lookahead Overlap for S3 Offload (`d_x_sc` is ready BEFORE GDP/MQA mixer!).
    if (!pp_multi && fk == model::FfnKind::MoE) {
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
             ? plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, stage_id).is_fused()
             : ((l + 1 < l_end || l + 1 == hp.n_layer) &&
                plan_fused_ar(next_sc_moe
                                  ? M5CollectiveOp::WideResDualNorm
                                  : M5CollectiveOp::WideResSingleNorm,
                              R, stage_id).is_fused()));
    if (do_vxp && is_final_stage) vxp_rec_beg(l, VxpGpuSlot::Mixer);
    if (is_gdp) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        const GdpLayerWeights& g = lw.gdp;
        const int conv_C = Rk.H_l * 704;

        if (do_prof && r == prof_r) prof_begin();
        enqueue_gdp_qkv_ab(Rk, g, R, det);
        if (do_prof && r == prof_r) prof_end(prof.gdp_proj);

        if (do_prof && r == prof_r) prof_begin();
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
        if (do_prof && r == prof_r) prof_end(prof.gdp_ssm);

        if (do_prof && r == prof_r) prof_begin();
        launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, det);
        if (do_prof && r == prof_r) prof_end(prof.gdp_proj);
      }
      if (do_vxp && is_final_stage) vxp_rec_end(l, VxpGpuSlot::Mixer);
      if (sp_pf && !eager_mixer_can_fuse) {
        if (!pp_multi && sc_la.active && !sc_la.cpu_kicked) {
          kick_sc_lookahead_cpu_moe();
        }
      } else if (!eager_mixer_can_fuse && stage_p2p_all(stage_id) && R >= 16) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        if (!pp_multi && sc_la.active && !sc_la.cpu_kicked) {
          kick_sc_lookahead_cpu_moe();
        }
      } else {
        if (!pp_multi && sc_la.active && !sc_la.cpu_kicked) {
          kick_sc_lookahead_cpu_moe();
        }
        if (!eager_mixer_can_fuse) {
          allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        }
      }
    } else {
      run_mqa_dsa(R, max_kv_len, mode == RunMode::Prefill, pf_slot, pf_pos0, 0, l, false, r_beg, r_end, stage_id,
                  /*skip_ar=*/eager_mixer_can_fuse || sp_pf);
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
    } else if (sp_pf) {
      if (fk != model::FfnKind::None) {
        sp_prefill_ar_wide_res_to_ffn(r_beg, r_end, l, R, stage_id);
        mixer_fused_done = true;
      } else if (is_interm_last) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        const int R_slice = R / 4;
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const size_t row0 = static_cast<size_t>(Rk.s_rank) * static_cast<size_t>(R_slice);
          kern::launch_m5_wide_res_write(
              Rk.d_streams + row0 * 3ULL * static_cast<size_t>(D),
              lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
              lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
              Rk.d_ar_buf + row0 * static_cast<size_t>(D), nullptr, R_slice, D, Rk.stream);
        }
        mixer_fused_done = true;
      } else {
        sp_prefill_ar_wide_res_to_next(r_beg, r_end, l, false, R, stage_id);
        mixer_fused_done = true;
      }
    }
    if (!mixer_fused_done) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (do_prof && r == prof_r) prof_begin();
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
        if (do_prof && r == prof_r) prof_end(prof.wide_res);
      }
    }
    if (fk == model::FfnKind::None) {
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    }

    // 4. FFN (None, DenseReLU2, or Latent Shortcut MoE)
    if (fk == model::FfnKind::DenseReLU2) {
      if (do_vxp && is_final_stage) vxp_rec_beg(l, VxpGpuSlot::Dense);
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (do_prof && r == prof_r) prof_begin();
        const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
        launch_linear(Rk, lw.dense.ffn_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.F_l, false, det);
        kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.F_l, clamp_c, Rk.stream);
        launch_linear(Rk, lw.dense.ffn_down, Rk.d_ff_h, Rk.d_ar_buf, R, Rk.F_l, D, false, det);
        if (do_prof && r == prof_r) prof_end(prof.dense_ffn);
      }
      if (do_vxp && is_final_stage) vxp_rec_end(l, VxpGpuSlot::Dense);
      if (sp_pf && is_interm_last) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        const int R_slice = R / 4;
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const size_t row0 = static_cast<size_t>(Rk.s_rank) * static_cast<size_t>(R_slice);
          kern::launch_m5_wide_res_write(
              Rk.d_streams + row0 * 3ULL * static_cast<size_t>(D),
              lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
              lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
              Rk.d_ar_buf + row0 * static_cast<size_t>(D), nullptr, R_slice, D, Rk.stream);
        }
      } else if (sp_pf) {
        sp_prefill_ar_wide_res_to_next(r_beg, r_end, l, true, R, stage_id);
      } else if (!try_eager_fused_ar_wide_res_to_next(r_beg, r_end, stage_id, l, true, R)) {
        allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (do_prof && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_ar_buf, nullptr, l + 1, R);
          if (do_prof && r == prof_r) prof_end(prof.wide_res);
        }
      }
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    } else if (fk == model::FfnKind::MoE) {
      run_latent_moe(R, l, false, r_beg, r_end, stage_id, sp_pf);
      if (sp_pf && is_interm_last) {
        const int R_slice = R / 4;
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const size_t row0 = static_cast<size_t>(Rk.s_rank) * static_cast<size_t>(R_slice);
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat + row0 * static_cast<size_t>(D);
          kern::launch_m5_wide_res_write(
              Rk.d_streams + row0 * 3ULL * static_cast<size_t>(D),
              lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
              lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
              Rk.d_u_routed + row0 * static_cast<size_t>(D), u_sh, R_slice, D, Rk.stream);
        }
      } else if (sp_pf) {
        sp_prefill_local_wide_res_to_next(r_beg, r_end, l, R, stage_id);
      } else {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          if (do_prof && r == prof_r) prof_begin();
          const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
          const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
          enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
          if (do_prof && r == prof_r) prof_end(prof.wide_res);
        }
      }
      if (l + 1 < l_end) next_attn_ready = true;
      else if (l + 1 == hp.n_layer) final_ready = true;
    }

    if (!pp_multi && !pp_hybrid && dflash2_sess && d_dflash2_tap_buf && l < hp.n_layer - 1) {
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

  // When an intermediate NVLink-4 stage used sequence-parallel prefill (sp_pf), each rank updated its own
  // 1/4 row slice of d_streams. Gather slices 1..3 over NVLink into Lead.d_streams (~0.2 ms) before PP handoff!
  if (sp_pf && !is_final_stage) {
    const int R_slice = R / 4;
    const size_t slice_floats = static_cast<size_t>(R_slice) * 3ULL * static_cast<size_t>(D);
    const size_t slice_bytes = slice_floats * sizeof(float);
    RankCtx& Lead = ranks[static_cast<size_t>(r_beg)];
    for (int r = r_beg + 1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
    }
    VX_CK(cudaSetDevice(Lead.dev));
    for (int r = r_beg + 1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaStreamWaitEvent(Lead.stream, Rk.compute_done, 0));
      const size_t off = static_cast<size_t>(Rk.s_rank) * slice_floats;
      VX_CK(cudaMemcpyPeerAsync(Lead.d_streams + off, Lead.dev, Rk.d_streams + off, Rk.dev,
                                slice_bytes, Lead.stream));
    }
    VX_CK(cudaEventRecord(Lead.compute_done, Lead.stream));
    for (int r = r_beg + 1; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, Lead.compute_done, 0));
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
    if (!pp_multi && !pp_hybrid && dflash2_sess && d_dflash2_tap_buf) {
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
    if (do_prof) {
      prof.calls += 1;
      if (mode == RunMode::Prefill || prof.calls >= 8) {
        const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
        prof_print(tag);
      }
    }
    if (do_vxp && vxp.in_step) {
      const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
      vxp_finish_step(tag, R, l_end - l_beg, vxp_moe_layers, mode == RunMode::Prefill);
    }
  } else if (do_prof) {
    prof.calls += 1;
    if (mode == RunMode::Prefill || prof.calls >= 8) {
      const char* tag = (mode == RunMode::Prefill) ? "prefill" : (mode == RunMode::Verify ? "verify" : "decode");
      prof_print(tag);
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
    if ((pp_multi ? (Rk.stage == 0) : (!pp_hybrid || r == 0)) && Rk.d_emb != nullptr) {
      kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }
  }
  trace_streams_row0("embed", 0);

  if (!pp_multi && !pp_hybrid) {
    run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
  } else if (pp_hybrid) {
    run_trunk_stage_body(0, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
    handoff_s0_to_s1_direct(R);
    run_trunk_stage_body(1, mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
  } else {
    for (size_t s = 0; s < stages.size(); ++s) {
      begin_ll8_pass(static_cast<int>(s));
      run_trunk_stage_body(static_cast<int>(s), mode, R, max_kv_len, n_chains, pf_slot, pf_pos0);
      if (s + 1 < stages.size()) handoff_stage_to_next_direct(static_cast<int>(s), R);
    }
  }
}


// ---- Prefill ----
void Mistral5Engine::Impl::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
             std::vector<float>* logits_out, int32_t* argmax_out,
             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  if (pp_multi) {
    prefill_multistage_pp(slot, tokens, want_last_logits, logits_out, argmax_out, want_all_logits, all_logits_out);
    return;
  }
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    fail_request(slot, "mistral5: invalid slot {}", slot);
  }
  if (tokens.empty()) return;
  flush_pending_head_commits();
  SlotMeta& sm = slots[static_cast<size_t>(slot)];
  if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
    fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
  }
  ensure_kv_pages(slot, sm.pos + static_cast<int>(tokens.size()));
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
  (void)n_kv_layers;
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const int32_t* sids = slot_ids_override ? slot_ids_override : Rk.d_slot_ids;
  const int32_t* pids = pos_ids_override ? pos_ids_override : Rk.d_pos_ids;
  const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
  const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
  const kern::M5KvPoolView kv_view = Rk.make_kv_view(is_mtp, eff_kv_l, cfg.max_context);

  const bool det = det_mode();
  enqueue_mqa_qkv_idx(Rk, m, R, det, /*kv_only=*/false);
  kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                            Rk.d_k_idx, R, idx_D, Rk.stream);
  kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx, kv_view,
                            sids, pids, R, kv_mode, Rk.stream);

  const int32_t* sparse_ptr = nullptr;
  if (need_sparse) {
    kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                              Rk.d_q_ln, R, D, Rk.stream);
    launch_linear(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, D, idx_H * idx_D, false, det);
    launch_linear(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, D, idx_H, false, det);
    kern::launch_m5_dsa_topk(Rk.d_idx_q, Rk.d_idx_w, kv_view,
                             sids, pids, R, idx_H, idx_D, idx_topk, kv_is_f32(),
                             Rk.d_idx_scores_graph, Rk.d_idx_topk_graph, Rk.stream,
                             false, false, 0, cfg.max_context);
    sparse_ptr = Rk.d_idx_topk_graph;
  }

  // Fixed split count (1 in reproducible/exact mode; 8 when sparse or >= 1024, 4 otherwise -> graph-invariant!)
  const int fixed_sp = det ? 1 : (need_sparse ? 8 : 4);
  kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_view,
                             sids, pids, sparse_ptr, idx_topk,
                             R, Rk.Q_l, idx_topk, kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream, fixed_sp);
  launch_linear(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, Rk.Q_l * 256, D, false, det);
}


void Mistral5Engine::Impl::enqueue_mtp_single_step_rank(int r, int R, bool use_trunk_h, bool need_sparse,
                                  const int32_t* pos_ids_override, int& sync_id,
                                  const int32_t* slot_ids_override) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const auto& st_peers = stage_ll8_peers(Rk.stage);
  const bool st_host = stage_ll8_is_host(Rk.stage);
  const size_t st_stride = stage_ll8_stride(Rk.stage);
  const int st_pm = stage_ll8_pack_mode(Rk.stage);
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
      kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                     Rk.d_ll8_epoch, st_stride, Rk.stream);
      sync_id = 0;
    }
    const int psid = sync_id++;
    const M5CollectivePlan proj_plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, Rk.stage);
    if (proj_plan.is_fused()) {
      kern::launch_m5_ll16_bf16_ar_copy_rmsnorm(
          st_peers, Rk.s_rank, Rk.s_world, proj_plan.use_ll16_bf16,
          Rk.d_ll8_epoch, psid, st_stride, Rk.d_row_bars, proj_plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, Rk.d_x_mix, rms_eps, R, D, Rk.stream);
    } else {
      kern::launch_m5_ll8_allreduce(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                    Rk.d_ll8_epoch, psid, st_stride, Rk.d_ar_buf,
                                    static_cast<int64_t>(R) * D, Rk.stream, st_pm);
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
          ? plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, R, Rk.stage)
          : M5CollectivePlan{};
  if (Rk.s_world > 1 && mtp_ar_plan.is_fused()) {
    if (sync_id >= 256) {
      kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
      sync_id = 0;
    }
    const int sid = sync_id++;
    kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
        st_peers, Rk.s_rank, Rk.s_world, mtp_ar_plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, mtp_ar_plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_mtp_x, Rk.d_mtp_res,
        Rk.mtp.moe.ffn_norm, Rk.d_x_ffn,
        Rk.mtp.moe.sc_norm, Rk.d_x_sc, rms_eps, R, D, Rk.stream);
  } else {
    if (Rk.s_world > 1) {
      if (sync_id >= 256) {
        kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
        sync_id = 0;
      }
      const int sid = sync_id++;
      kern::launch_m5_ll8_allreduce(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                                    Rk.d_ar_buf, static_cast<int64_t>(R) * D, Rk.stream, st_pm);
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
  const auto& st_peers = stage_ll8_peers(Rk.stage);
  const bool st_host = stage_ll8_is_host(Rk.stage);
  const size_t st_stride = stage_ll8_stride(Rk.stage);
  const int st_pm = stage_ll8_pack_mode(Rk.stage);
  if (Rk.s_world > 1) kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);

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
            kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                           Rk.d_ll8_epoch, st_stride, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        kern::launch_m5_ll8_mtp_sampled_bridge(
            st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, bsid, st_stride,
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
            kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                           Rk.d_ll8_epoch, st_stride, Rk.stream);
            sync_id = 0;
          }
          bsid = sync_id++;
        }
        const bool has_next = (s + 1 < depth);
        float* emb_ver_base = (write_emb_ver && Rk.s_rank == 0) ? Rk.d_emb_ver : nullptr;
        kern::launch_m5_ll8_mtp_step_bridge(
            st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, bsid, st_stride,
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
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
          }
        } else {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.attn_wr, l + 1, R, sync_id)) {
            if (l + 1 < Rk.layer_end) next_attn_ready = true;
            else if (l + 1 == hp.n_layer) final_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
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
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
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
  const int r_s1 = is_mtp_only ? head_beg() : s1_beg();
  const int r_tp_end = is_mtp_only ? head_end() : tp_end();
  const int cap_beg = ((pp_hybrid || pp_multi) && is_mtp_only) ? r_s1 : 0;
  const int cap_end = ((ep_aux || pp_multi) && is_mtp_only) ? r_tp_end : W;

  if (need_sparse) {
    for (int r = cap_beg; r < r_tp_end; ++r) {
      if (ranks[static_cast<size_t>(r)].n_mqa_local > 0 || (ranks[static_cast<size_t>(r)].owns_head_and_mtp && mtp_mf)) {
        ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
      }
    }
  }

  bool& eager_pend = stage_ll8_eager_pending_ref(ranks[static_cast<size_t>(r_s1)].stage);
  if (eager_pend) {
    for (int r = r_s1; r < r_tp_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    eager_pend = false;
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
  gather_embeddings_to_gpus(tokens, is_mtp_only ? r_s1 : 0, is_mtp_only ? r_tp_end : s0_end(),
                            is_mtp_only && (pp_hybrid || pp_multi));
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
  if (pp_multi) {
    decode_batch_multistage_pp(rows, out);
    return;
  }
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
    ensure_kv_pages(sl, slots[static_cast<size_t>(sl)].pos + 1);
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
  if (remote_pp_active) {
    err = "mistral5: compute_embedding is not supported with --pp-peer";
    return false;
  }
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
    ensure_kv_pages(sl, n_tot);
    const int chunk = (pp_hybrid || pp_multi) ? std::min(cfg.prefill_chunk, pp_buf_rows) : cfg.prefill_chunk;
    const int r_s1 = head_beg();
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

// =================================================================================================
// General Multi-Stage Hybrid TP x PP & 2-Node 40GbE RoCEv2 PP Persistent Pipeline Workers
// =================================================================================================

void Mistral5Engine::Impl::start_pp_workers() {
  if (!pp_multi || stages.empty()) return;
  for (size_t s = 0; s < stages.size(); ++s) {
    PpStageDesc& st = *stages[s];
    if (st.worker.joinable()) continue;
    st.stop = false;
    st.busy = false;
    st.out_slot_free[0] = true;
    st.out_slot_free[1] = true;
    st.worker = std::thread([this, sid = static_cast<int>(s)] { pp_stage_worker_loop(sid); });
  }
  if (!pp_owns_exit() && !pp_tx_thread.joinable()) {
    pp_tx_stop = false;
    pp_tx_busy = false;
    pp_tx_slot_free[0] = true;
    pp_tx_slot_free[1] = true;
    pp_tx_thread = std::thread([this] { pp_tx_worker_loop(); });
  }
}

void Mistral5Engine::Impl::stop_pp_workers() noexcept {
  for (auto& sp : stages) {
    if (!sp) continue;
    {
      std::lock_guard<std::mutex> lk(sp->q_mu);
      sp->stop = true;
    }
    sp->q_cv.notify_all();
    {
      std::lock_guard<std::mutex> lk(sp->slot_mu);
      sp->out_slot_free[0] = true;
      sp->out_slot_free[1] = true;
    }
    sp->slot_cv.notify_all();
  }
  {
    std::lock_guard<std::mutex> lk(pp_tx_q_mu);
    pp_tx_stop = true;
  }
  pp_tx_q_cv.notify_all();
  {
    std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
    pp_tx_slot_free[0] = true;
    pp_tx_slot_free[1] = true;
  }
  pp_tx_slot_cv.notify_all();
  {
    std::lock_guard<std::mutex> lk(tail_rx_mu);
    tail_rx_free[0] = true;
    tail_rx_free[1] = true;
  }
  tail_rx_cv.notify_all();
  for (auto& sp : stages) {
    if (sp && sp->worker.joinable()) sp->worker.join();
  }
  if (pp_tx_thread.joinable()) pp_tx_thread.join();
}

void Mistral5Engine::Impl::pp_fail_wave(std::exception_ptr e) noexcept {
  {
    std::lock_guard<std::mutex> lk(pp_wave_mu);
    if (!pp_wave_exc) pp_wave_exc = e;
    pp_wave_failed = true;
    pp_wave_done = true;
  }
  pp_wave_cv.notify_all();
  for (auto& sp : stages) {
    if (!sp) continue;
    {
      std::lock_guard<std::mutex> lk(sp->slot_mu);
      sp->out_slot_free[0] = true;
      sp->out_slot_free[1] = true;
    }
    sp->slot_cv.notify_all();
    sp->q_cv.notify_all();
  }
  {
    std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
    pp_tx_slot_free[0] = true;
    pp_tx_slot_free[1] = true;
  }
  pp_tx_slot_cv.notify_all();
  pp_tx_q_cv.notify_all();
  {
    std::lock_guard<std::mutex> lk(tail_rx_mu);
    tail_rx_free[0] = true;
    tail_rx_free[1] = true;
  }
  tail_rx_cv.notify_all();
}

void Mistral5Engine::Impl::handoff_stage_to_next_direct(int stage_id, int R) {
  if (!pp_multi || stage_id < 0 || static_cast<size_t>(stage_id + 1) >= stages.size() || R <= 0) return;
  PpStageDesc& st = *stages[static_cast<size_t>(stage_id)];
  PpStageDesc& nxt = *stages[static_cast<size_t>(stage_id + 1)];
  RankCtx& L0 = ranks[static_cast<size_t>(st.tx_rank())];
  RankCtx& L1 = ranks[static_cast<size_t>(nxt.r_beg)];
  const size_t bytes = static_cast<size_t>(R) * 3ULL * static_cast<size_t>(D) * sizeof(float);
  if (st.next_handoff_p2p) {
    VX_CK(cudaSetDevice(L0.dev));
    VX_CK(cudaMemcpyPeerAsync(L1.d_pp_streams[0], L1.dev, L0.d_streams, L0.dev, bytes, L0.stream));
    VX_CK(cudaEventRecord(L0.pp_s1_recv[0], L0.stream));
    for (int r = nxt.r_beg; r < nxt.r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, L0.pp_s1_recv[0], 0));
      if (r == nxt.r_beg) {
        VX_CK(cudaMemcpyAsync(Rk.d_streams, L1.d_pp_streams[0], bytes, cudaMemcpyDeviceToDevice, Rk.stream));
      } else {
        VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, L1.d_pp_streams[0], L1.dev, bytes, Rk.stream));
      }
    }
  } else {
    VX_CK(cudaSetDevice(L0.dev));
    VX_CK(cudaMemcpyAsync(st.h_handoff[0], L0.d_streams, bytes, cudaMemcpyDeviceToHost, L0.stream));
    VX_CK(cudaEventRecord(L0.pp_s1_recv[0], L0.stream));
    for (int r = nxt.r_beg; r < nxt.r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, L0.pp_s1_recv[0], 0));
      VX_CK(cudaMemcpyAsync(Rk.d_streams, st.h_handoff[0], bytes, cudaMemcpyHostToDevice, Rk.stream));
    }
  }
}

void Mistral5Engine::Impl::pp_stage_worker_loop(int stage_id) noexcept {
#if defined(__linux__)
  char tname[32];
  std::snprintf(tname, sizeof(tname), "m5-pp-s%d", stage_id);
  tname[15] = '\0';
  (void)::prctl(PR_SET_NAME, tname, 0UL, 0UL, 0UL);
#endif
  PpStageDesc& st = *stages[static_cast<size_t>(stage_id)];
  const int S = static_cast<int>(stages.size());
  while (true) {
    PpStageJob job{};
    {
      std::unique_lock<std::mutex> lk(st.q_mu);
      st.q_cv.wait(lk, [&] { return st.stop || !st.q.empty(); });
      if (st.stop && st.q.empty()) return;
      job = std::move(st.q.front());
      st.q.pop_front();
      st.busy = true;
    }

    auto finish_job = [&]() noexcept {
      {
        std::lock_guard<std::mutex> lk(st.q_mu);
        st.busy = false;
      }
      pp_wave_cv.notify_all();
    };

    {
      std::lock_guard<std::mutex> lk(pp_wave_mu);
      if (pp_wave_failed) {
        finish_job();
        continue;
      }
    }

    try {
      const auto t_st0 = std::chrono::steady_clock::now();
      const int b = job.mb_idx & 1;
      const int cb = job.cb;
      const int max_kv_len = job.pos0 + cb;
      const int64_t n_elems = static_cast<int64_t>(cb) * 3LL * static_cast<int64_t>(D);
      const size_t bytes32 = static_cast<size_t>(n_elems) * sizeof(float);
      const size_t bytes16 = static_cast<size_t>(n_elems) * sizeof(__half);

      // 1. Prepare per-stage pinned step metadata & start LL8 pass
      if (job.mb_idx >= 2) {
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaEventSynchronize(Rk.pp_meta_done[b]));
        }
      }
      for (int i = 0; i < cb; ++i) {
        st.h_meta_sids[b][i] = job.slot;
        st.h_meta_pids[b][i] = job.pos0 + i;
      }
      st.h_meta_ch[b][0] = job.slot;
      st.h_meta_ch[b][1] = 0;
      st.h_meta_ch[b][2] = cb;

      begin_ll8_pass(stage_id);
      for (int r = st.r_beg; r < st.r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, st.h_meta_sids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, st.h_meta_pids[b], static_cast<size_t>(cb) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, st.h_meta_ch[b] + 0, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, st.h_meta_ch[b] + 1, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, st.h_meta_ch[b] + 2, sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaEventRecord(Rk.pp_meta_done[b], Rk.stream));
      }

      // 2. Stage Input Materialization into Rk.d_streams
      RankCtx& Lead = ranks[static_cast<size_t>(st.r_beg)];
      if (stage_id == 0 && pp_owns_entry()) {
        gather_embeddings_to_gpus(job.tokens, st.r_beg, st.r_end, false);
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, cb, D, Rk.stream);
        }
      } else if (stage_id == 0 && !pp_owns_entry()) {
        if (job.rx_is_f16) {
          if (st.s_world == 1 || st.p2p_all) {
            VX_CK(cudaSetDevice(Lead.dev));
            VX_CK(cudaMemcpyAsync(Lead.d_pp_f16[b], job.rx_streams_ptr, bytes16, cudaMemcpyHostToDevice, Lead.stream));
            kern::launch_m5_f16_to_f32(Lead.d_pp_f16[b], Lead.d_streams, n_elems, Lead.stream);
            VX_CK(cudaEventRecord(Lead.pp_s1_read_done[b], Lead.stream));
            for (int r = st.r_beg + 1; r < st.r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Lead.pp_s1_read_done[b], 0));
              VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, Lead.d_streams, Lead.dev, bytes32, Rk.stream));
              VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
            }
          } else {
            for (int r = st.r_beg; r < st.r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              VX_CK(cudaMemcpyAsync(Rk.d_pp_f16[b], job.rx_streams_ptr, bytes16, cudaMemcpyHostToDevice, Rk.stream));
              kern::launch_m5_f16_to_f32(Rk.d_pp_f16[b], Rk.d_streams, n_elems, Rk.stream);
              VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
            }
          }
        } else {
          if (st.s_world == 1 || st.p2p_all) {
            VX_CK(cudaSetDevice(Lead.dev));
            VX_CK(cudaMemcpyAsync(Lead.d_streams, job.rx_streams_ptr, bytes32, cudaMemcpyHostToDevice, Lead.stream));
            VX_CK(cudaEventRecord(Lead.pp_s1_read_done[b], Lead.stream));
            for (int r = st.r_beg + 1; r < st.r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              VX_CK(cudaStreamWaitEvent(Rk.stream, Lead.pp_s1_read_done[b], 0));
              VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, Lead.d_streams, Lead.dev, bytes32, Rk.stream));
              VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
            }
          } else {
            for (int r = st.r_beg; r < st.r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              VX_CK(cudaMemcpyAsync(Rk.d_streams, job.rx_streams_ptr, bytes32, cudaMemcpyHostToDevice, Rk.stream));
              VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
            }
          }
        }
      } else {
        PpStageDesc& prev = *stages[static_cast<size_t>(stage_id - 1)];
        RankCtx& LeadPrev = ranks[static_cast<size_t>(prev.tx_rank())];
        if (prev.next_handoff_p2p) {
          for (int r = st.r_beg; r < st.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamWaitEvent(Rk.stream, LeadPrev.pp_s1_recv[b], 0));
            if (r == st.r_beg) {
              VX_CK(cudaMemcpyAsync(Rk.d_streams, Lead.d_pp_streams[b], bytes32, cudaMemcpyDeviceToDevice, Rk.stream));
            } else {
              VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, Lead.d_pp_streams[b], Lead.dev, bytes32, Rk.stream));
            }
            VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
          }
        } else {
          for (int r = st.r_beg; r < st.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamWaitEvent(Rk.stream, LeadPrev.pp_s1_recv[b], 0));
            VX_CK(cudaMemcpyAsync(Rk.d_streams, prev.h_handoff[b], bytes32, cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
          }
        }
      }

      // 3. Stage Trunk Layers [st.layer_beg .. st.layer_end)
      const bool rec_gpu_prof = (vx_profile_on || is_remote_worker()) && st.prof_beg[b] && st.prof_end[b];
      if (rec_gpu_prof && st.prof_inflight[b]) {
        VX_CK(cudaSetDevice(Lead.dev));
        VX_CK(cudaEventSynchronize(st.prof_end[b]));
        float dt_ms = 0.0f;
        VX_CK(cudaEventElapsedTime(&dt_ms, st.prof_beg[b], st.prof_end[b]));
        st.gpu_ms += static_cast<double>(dt_ms);
        st.prof_inflight[b] = false;
      }
      if (rec_gpu_prof) {
        VX_CK(cudaSetDevice(Lead.dev));
        VX_CK(cudaEventRecord(st.prof_beg[b], Lead.stream));
      }
      run_trunk_stage_body(stage_id, RunMode::Prefill, cb, max_kv_len, 1, job.slot, job.pos0);
      if (rec_gpu_prof) {
        VX_CK(cudaSetDevice(Lead.dev));
        VX_CK(cudaEventRecord(st.prof_end[b], Lead.stream));
        st.prof_inflight[b] = true;
      }

      // 4. Release upstream double-buffer slot `b` (pp_s1_read_done[b] completed at start of this MB!)
      if (stage_id > 0) {
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaEventSynchronize(Rk.pp_s1_read_done[b]));
        }
        PpStageDesc& prev = *stages[static_cast<size_t>(stage_id - 1)];
        {
          std::lock_guard<std::mutex> lk(prev.slot_mu);
          prev.out_slot_free[b] = true;
        }
        prev.slot_cv.notify_one();
      } else if (!pp_owns_entry()) {
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaEventSynchronize(Rk.pp_s1_read_done[b]));
        }
        {
          std::lock_guard<std::mutex> lk(tail_rx_mu);
          tail_rx_free[b] = true;
        }
        tail_rx_cv.notify_one();
      }

      // 5. Stage Output Handoff (next local stage, RoCEv2 TX worker, or final LM head!)
      if (stage_id + 1 < S) {
        PpStageDesc& nxt = *stages[static_cast<size_t>(stage_id + 1)];
        RankCtx& Tx = ranks[static_cast<size_t>(st.tx_rank())];
        RankCtx& LeadNxt = ranks[static_cast<size_t>(nxt.r_beg)];
        {
          std::unique_lock<std::mutex> lk(st.slot_mu);
          st.slot_cv.wait(lk, [&] { return st.out_slot_free[b] || st.stop || pp_wave_failed; });
          if (st.stop || pp_wave_failed) {
            finish_job();
            continue;
          }
          st.out_slot_free[b] = false;
        }
        VX_CK(cudaSetDevice(Tx.dev));
        VX_CK(cudaMemcpyAsync(Tx.d_pp_out[b], Tx.d_streams, bytes32, cudaMemcpyDeviceToDevice, Tx.stream));
        VX_CK(cudaEventRecord(Tx.pp_s0_done[b], Tx.stream));
        VX_CK(cudaStreamWaitEvent(Tx.pp_tx_stream, Tx.pp_s0_done[b], 0));
        if (st.next_handoff_p2p) {
          VX_CK(cudaMemcpyPeerAsync(LeadNxt.d_pp_streams[b], LeadNxt.dev, Tx.d_pp_out[b], Tx.dev,
                                    bytes32, Tx.pp_tx_stream));
        } else {
          VX_CK(cudaMemcpyAsync(st.h_handoff[b], Tx.d_pp_out[b], bytes32, cudaMemcpyDeviceToHost, Tx.pp_tx_stream));
        }
        VX_CK(cudaEventRecord(Tx.pp_s1_recv[b], Tx.pp_tx_stream));

        PpStageJob njob = job;
        if (!mtp_mf && !remote_pp_has_mtp) njob.tokens.clear();
        njob.rx_streams_ptr = nullptr;
        {
          std::lock_guard<std::mutex> lk(nxt.q_mu);
          nxt.q.push_back(std::move(njob));
        }
        nxt.q_cv.notify_one();
        st.wave_ms += ms_since(t_st0);
      } else if (!pp_owns_exit()) {
        RankCtx& Tx = ranks[static_cast<size_t>(st.tx_rank())];
        {
          std::unique_lock<std::mutex> lk(pp_tx_slot_mu);
          pp_tx_slot_cv.wait(lk, [&] { return pp_tx_slot_free[b] || pp_tx_stop || pp_wave_failed; });
          if (pp_tx_stop || pp_wave_failed) {
            finish_job();
            continue;
          }
          pp_tx_slot_free[b] = false;
        }
        const bool use_f16 = !det_mode() && !pp_force_fp32_wire;
        VX_CK(cudaSetDevice(Tx.dev));
        // Snapshot Tx.d_streams -> Tx.d_pp_out[b] (0.02 ms) so Tx immediately starts MB+1 and FP16 overflow can safely fallback!
        VX_CK(cudaMemcpyAsync(Tx.d_pp_out[b], Tx.d_streams, bytes32, cudaMemcpyDeviceToDevice, Tx.stream));
        if (use_f16) {
          VX_CK(cudaMemsetAsync(Tx.d_pp_ovf[b], 0, sizeof(uint32_t), Tx.stream));
          kern::launch_m5_f32_to_f16_checked(Tx.d_pp_out[b], Tx.d_pp_f16[b], Tx.d_pp_ovf[b], n_elems, Tx.stream);
        }
        VX_CK(cudaEventRecord(Tx.pp_s0_done[b], Tx.stream));
        VX_CK(cudaStreamWaitEvent(Tx.pp_tx_stream, Tx.pp_s0_done[b], 0));
        if (use_f16) {
          VX_CK(cudaMemcpyAsync(h_pp_tx_f16[b], Tx.d_pp_f16[b], bytes16, cudaMemcpyDeviceToHost, Tx.pp_tx_stream));
          VX_CK(cudaMemcpyAsync(h_pp_tx_ovf[b], Tx.d_pp_ovf[b], sizeof(uint32_t), cudaMemcpyDeviceToHost, Tx.pp_tx_stream));
        } else {
          VX_CK(cudaMemcpyAsync(h_pp_tx_f32[b], Tx.d_pp_out[b], bytes32, cudaMemcpyDeviceToHost, Tx.pp_tx_stream));
        }
        VX_CK(cudaEventRecord(Tx.pp_s1_recv[b], Tx.pp_tx_stream));

        PpTxJob txj{};
        txj.mb_idx = job.mb_idx;
        txj.slot = job.slot;
        txj.pos0 = job.pos0;
        txj.cb = cb;
        txj.is_final = job.is_final;
        txj.want_last_logits = job.want_last_logits;
        txj.want_argmax = job.want_argmax;
        txj.want_all_logits = job.want_all_logits;
        txj.use_f16 = use_f16;
        if (remote_pp_has_mtp) txj.tokens = std::move(job.tokens);
        {
          std::lock_guard<std::mutex> lk(pp_tx_q_mu);
          pp_tx_q.push_back(std::move(txj));
        }
        pp_tx_q_cv.notify_one();
        st.wave_ms += ms_since(t_st0);
      } else {
        // Final local stage (single-node pp_multi or remote worker tail)
        // Warm up native mistral5_mtp KV cache BEFORE overwriting Rk.d_slot_h_final[job.slot]!
        if (mtp_mf && !job.tokens.empty()) {
          if (job.pos0 > 0) {
            const float* h_prevs[kMaxWorld] = {};
            for (int r = st.r_beg; r < st.r_end; ++r) {
              h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(job.slot) * D;
            }
            mtp_warmup_kv_pairs({job.tokens[0]}, {job.slot}, {job.pos0 - 1}, h_prevs);
          }
          if (cb > 1) {
            std::vector<int32_t> mt(job.tokens.begin() + 1, job.tokens.end());
            std::vector<int32_t> ms(static_cast<size_t>(cb - 1), job.slot);
            std::vector<int32_t> mp(static_cast<size_t>(cb - 1));
            for (int i = 0; i < cb - 1; ++i) mp[static_cast<size_t>(i)] = job.pos0 + i;
            const float* h_prevs[kMaxWorld] = {};
            for (int r = st.r_beg; r < st.r_end; ++r) h_prevs[r] = ranks[static_cast<size_t>(r)].d_h_final;
            mtp_warmup_kv_pairs(mt, ms, mp, h_prevs);
          }
        }
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(job.slot) * D,
                                Rk.d_h_final + static_cast<size_t>(cb - 1) * D,
                                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
        }
        if (job.want_all_logits) {
          const float* h_ptrs[kMaxWorld] = {};
          for (int r = st.r_beg; r < st.r_end; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
          std::vector<int32_t> ams;
          std::vector<std::vector<float>> chunk_lg;
          run_lm_head(h_ptrs, cb, true, ams, &chunk_lg);
          pp_wave_argmax = ams.back();
          for (auto& row_lg : chunk_lg) pp_wave_all_logits.push_back(std::move(row_lg));
          if (job.is_final && job.want_last_logits && !pp_wave_all_logits.empty()) {
            pp_wave_last_logits = pp_wave_all_logits.back();
          }
        } else if (job.is_final && (job.want_last_logits || job.want_argmax)) {
          const float* h_ptrs[kMaxWorld] = {};
          for (int r = st.r_beg; r < st.r_end; ++r) {
            h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final + static_cast<size_t>(cb - 1) * D;
          }
          std::vector<int32_t> ams;
          std::vector<std::vector<float>> last_lg;
          run_lm_head(h_ptrs, 1, job.want_last_logits, ams, job.want_last_logits ? &last_lg : nullptr);
          pp_wave_argmax = ams[0];
          if (job.want_last_logits) pp_wave_last_logits = std::move(last_lg[0]);
        } else if (job.is_final) {
          for (int r = st.r_beg; r < st.r_end; ++r) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
            VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
          }
        }
        st.wave_ms += ms_since(t_st0);
        if (job.is_final) {
          {
            std::lock_guard<std::mutex> lk(pp_wave_mu);
            pp_wave_done = true;
          }
          pp_wave_cv.notify_all();
        }
      }
      finish_job();
    } catch (...) {
      finish_job();
      pp_fail_wave(std::current_exception());
    }
  }
}

void Mistral5Engine::Impl::pp_tx_worker_loop() noexcept {
#if defined(__linux__)
  (void)::prctl(PR_SET_NAME, "m5-pp-tx", 0UL, 0UL, 0UL);
#endif
  while (true) {
    PpTxJob job{};
    {
      std::unique_lock<std::mutex> lk(pp_tx_q_mu);
      pp_tx_q_cv.wait(lk, [&] { return pp_tx_stop || !pp_tx_q.empty(); });
      if (pp_tx_stop && pp_tx_q.empty()) return;
      job = pp_tx_q.front();
      pp_tx_q.pop_front();
      pp_tx_busy = true;
    }

    auto finish_tx = [&]() noexcept {
      {
        std::lock_guard<std::mutex> lk(pp_tx_q_mu);
        pp_tx_busy = false;
      }
      pp_wave_cv.notify_all();
    };

    {
      std::lock_guard<std::mutex> lk(pp_wave_mu);
      if (pp_wave_failed) {
        finish_tx();
        continue;
      }
    }

    try {
      const auto t_tx0 = std::chrono::steady_clock::now();
      const int b = job.mb_idx & 1;
      RankCtx& Lead = ranks[static_cast<size_t>(stages.back()->tx_rank())];
      VX_CK(cudaSetDevice(Lead.dev));
      VX_CK(cudaEventSynchronize(Lead.pp_s1_recv[b]));

      const size_t n_elems = static_cast<size_t>(job.cb) * 3ULL * static_cast<size_t>(D);
      bool send_f16 = job.use_f16;
      const void* payload = nullptr;
      uint64_t payload_bytes = 0ULL;
      if (send_f16 && *h_pp_tx_ovf[b] != 0u) {
        // Rare FP16 overflow guard: safely pull exact FP32 from snapshot d_pp_out[b]
        send_f16 = false;
        VX_CK(cudaMemcpy(h_pp_tx_f32[b], Lead.d_pp_out[b], n_elems * sizeof(float), cudaMemcpyDeviceToHost));
      }
      if (send_f16) {
        payload = h_pp_tx_f16[b];
        payload_bytes = static_cast<uint64_t>(n_elems * sizeof(__half));
      } else {
        payload = h_pp_tx_f32[b];
        payload_bytes = static_cast<uint64_t>(n_elems * sizeof(float));
      }

      if (is_remote_head) {
        std::vector<float> st_ms;
        if (job.is_final) {
          st_ms.resize(stages.size());
          for (size_t s = 0; s < stages.size(); ++s) {
            auto& sp = stages[s];
            RankCtx& L = ranks[static_cast<size_t>(sp->r_beg)];
            VX_CK(cudaSetDevice(L.dev));
            for (int p = 0; p < 2; ++p) {
              if (sp->prof_inflight[p]) {
                VX_CK(cudaEventSynchronize(sp->prof_end[p]));
                float dt_ms = 0.0f;
                VX_CK(cudaEventElapsedTime(&dt_ms, sp->prof_beg[p], sp->prof_end[p]));
                sp->gpu_ms += static_cast<double>(dt_ms);
                sp->prof_inflight[p] = false;
              }
            }
            st_ms[s] = static_cast<float>(sp->gpu_ms);
          }
        }
        std::string err;
        if (!pp_head_mb_cb || !(*pp_head_mb_cb)(job.mb_idx, job.cb, payload, payload_bytes, send_f16, st_ms, &err)) {
          fail_device(-1, "mistral5: pp_head_prefill_wave send mb={} failed: {}", job.mb_idx, err);
        }
        pp_tx_wave_ms += ms_since(t_tx0);
        {
          std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
          pp_tx_slot_free[b] = true;
        }
        pp_tx_slot_cv.notify_one();
        if (job.is_final) {
          {
            std::lock_guard<std::mutex> lk(pp_wave_mu);
            pp_wave_done = true;
          }
          pp_wave_cv.notify_all();
        }
        finish_tx();
        continue;
      }

      M5PpPrefillMbHdr hdr{};
      hdr.slot = job.slot;
      hdr.pos0 = job.pos0;
      hdr.cb = job.cb;
      hdr.mb_idx = job.mb_idx;
      hdr.flags = (send_f16 ? kM5PpFlagFp16 : 0u) |
                  (job.mb_idx == 0 ? kM5PpFlagIsFirst : 0u) |
                  (job.is_final ? kM5PpFlagIsFinal : 0u) |
                  (job.want_last_logits ? kM5PpFlagWantLastLogits : 0u) |
                  (job.want_argmax ? kM5PpFlagWantArgmax : 0u) |
                  (job.want_all_logits ? kM5PpFlagWantAllLogits : 0u);
      hdr.payload_bytes = static_cast<uint32_t>(payload_bytes);

      std::string err;
      const int32_t* send_toks = (remote_pp_has_mtp && static_cast<int>(job.tokens.size()) == job.cb)
                                     ? job.tokens.data()
                                     : nullptr;
      if (!pp_client->send_prefill_mb(hdr, payload, payload_bytes, &err, send_toks, send_toks ? job.cb : 0)) {
        fail_device(-1, "mistral5: --pp-peer send_prefill_mb(mb={}) failed: {}", job.mb_idx, err);
      }
      pp_tx_wave_ms += ms_since(t_tx0);

      // Immediately free TX double-buffer slot `b` so last local stage never waits on remote wave completion!
      {
        std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
        pp_tx_slot_free[b] = true;
      }
      pp_tx_slot_cv.notify_one();

      if (job.is_final) {
        int32_t r_am = -1;
        std::vector<float> r_last;
        std::vector<std::vector<float>> r_all;
        std::vector<float> r_st_ms;
        if (!pp_client->recv_prefill_resp(V, &r_am,
                                          job.want_last_logits ? &r_last : nullptr,
                                          job.want_all_logits ? &r_all : nullptr,
                                          &r_st_ms, &err)) {
          fail_device(-1, "mistral5: --pp-peer recv_prefill_resp failed: {}", err);
        }
        pp_wave_argmax = r_am;
        if (job.want_last_logits && !r_last.empty()) pp_wave_last_logits = std::move(r_last);
        if (job.want_all_logits) {
          for (auto& row_lg : r_all) pp_wave_all_logits.push_back(std::move(row_lg));
        }
        if (!r_st_ms.empty()) pp_wave_remote_stage_ms = std::move(r_st_ms);
        {
          std::lock_guard<std::mutex> lk(pp_wave_mu);
          pp_wave_done = true;
        }
        pp_wave_cv.notify_all();
      }
      finish_tx();
    } catch (...) {
      finish_tx();
      pp_fail_wave(std::current_exception());
    }
  }
}

void Mistral5Engine::Impl::prefill_multistage_pp(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                                                 std::vector<float>* logits_out, int32_t* argmax_out,
                                                 bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    fail_request(slot, "mistral5: invalid slot {}", slot);
  }
  if (tokens.empty()) return;
  flush_pending_head_commits();
  SlotMeta& sm = slots[static_cast<size_t>(slot)];
  if (sm.pos + static_cast<int>(tokens.size()) > cfg.max_context) {
    fail_request(slot, "mistral5: prompt exceeds max_context ({} + {} > {})", sm.pos, tokens.size(), cfg.max_context);
  }
  ensure_kv_pages(slot, sm.pos + static_cast<int>(tokens.size()));

  const auto t0 = std::chrono::steady_clock::now();
  const int n_tot = static_cast<int>(tokens.size());
  if (want_all_logits && all_logits_out) all_logits_out->clear();

  // Continuous wave micro-batch sizing: auto-use MB=256 on short prompts (<=4K) to cut pipeline bubble to 15.8%
  // while keeping R>=256 StridedBatched Volta Tensor Core cuBLAS active!
  int eff_mb = pp_mb_cap;
  if (!pp_mb_explicit && !det_mode() && !want_all_logits && n_tot <= 4096 && eff_mb > 256) {
    eff_mb = 256;
  }
  eff_mb = std::clamp(eff_mb, 64, pp_buf_rows);

  // Reset per-wave telemetry and synchronization flags
  {
    std::lock_guard<std::mutex> lk(pp_wave_mu);
    pp_wave_done = false;
    pp_wave_failed = false;
    pp_wave_exc = nullptr;
    pp_wave_argmax = -1;
    pp_wave_last_logits.clear();
    pp_wave_all_logits.clear();
    pp_wave_remote_stage_ms.clear();
  }
  for (auto& sp : stages) {
    sp->wave_ms = 0.0;
    sp->gpu_ms = 0.0;
    sp->prof_inflight[0] = false;
    sp->prof_inflight[1] = false;
    sp->expert_cells.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(sp->slot_mu);
    sp->out_slot_free[0] = true;
    sp->out_slot_free[1] = true;
  }
  pp_tx_wave_ms = 0.0;
  {
    std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
    pp_tx_slot_free[0] = true;
    pp_tx_slot_free[1] = true;
  }

  // Enqueue all micro-batches into Stage 0 (1 continuous wave across 4K/16K/32K!)
  int mb_idx = 0;
  int cur_pos = sm.pos;
  if (remote_pp_is_head) {
    {
      std::lock_guard<std::mutex> lk(tail_rx_mu);
      tail_rx_free[0] = true;
      tail_rx_free[1] = true;
    }
    std::string err;
    if (!pp_client->send_head_prefill_wave(slot, sm.pos, tokens.data(), n_tot, eff_mb, &err)) {
      fail_device(-1, "mistral5: --pp-peer send_head_prefill_wave failed: {}", err);
    }
    const uint64_t pp_bytes32 = static_cast<uint64_t>(pp_buf_rows) * 3ULL * static_cast<uint64_t>(D) * sizeof(float);
    for (int c0 = 0; c0 < n_tot; c0 += eff_mb, ++mb_idx) {
      const int cb = std::min(eff_mb, n_tot - c0);
      const bool is_final = (c0 + cb == n_tot);
      const int b = mb_idx & 1;
      {
        std::unique_lock<std::mutex> lk(tail_rx_mu);
        tail_rx_cv.wait(lk, [&] { return tail_rx_free[b] || pp_wave_failed; });
        if (pp_wave_failed) break;
        tail_rx_free[b] = false;
      }
      int rx_mb = -1, rx_cb = 0;
      uint64_t rx_bytes = 0ULL;
      bool rx_f16 = true;
      std::vector<float> r_ms;
      const auto trx0 = std::chrono::steady_clock::now();
      if (!pp_client->recv_head_prefill_mb(h_tail_rx[b], pp_bytes32, &rx_mb, &rx_cb, &rx_bytes, &rx_f16, &r_ms, &err)) {
        fail_device(-1, "mistral5: --pp-peer recv_head_prefill_mb(mb={}) failed: {}", mb_idx, err);
      }
      pp_tx_wave_ms += ms_since(trx0);
      if (rx_cb != cb) {
        fail_device(-1, "mistral5: --pp-peer head prefill mb={} cb mismatch ({} vs {})", mb_idx, rx_cb, cb);
      }
      if (!r_ms.empty()) pp_wave_remote_stage_ms = std::move(r_ms);
      PpStageJob j{};
      j.mb_idx = mb_idx;
      j.slot = slot;
      j.pos0 = cur_pos;
      j.cb = cb;
      j.is_final = is_final;
      j.want_last_logits = want_last_logits;
      j.want_argmax = (argmax_out != nullptr);
      j.want_all_logits = want_all_logits;
      j.rx_streams_ptr = h_tail_rx[b];
      j.rx_is_f16 = rx_f16;
      if (mtp_mf) j.tokens.assign(tokens.begin() + c0, tokens.begin() + c0 + cb);
      cur_pos += cb;
      {
        std::lock_guard<std::mutex> lk(stages[0]->q_mu);
        stages[0]->q.push_back(std::move(j));
      }
      stages[0]->q_cv.notify_one();
    }
  } else {
    for (int c0 = 0; c0 < n_tot; c0 += eff_mb, ++mb_idx) {
      const int cb = std::min(eff_mb, n_tot - c0);
      const bool is_final = (c0 + cb == n_tot);
      PpStageJob j{};
      j.mb_idx = mb_idx;
      j.slot = slot;
      j.pos0 = cur_pos;
      j.cb = cb;
      j.is_final = is_final;
      j.want_last_logits = want_last_logits;
      j.want_argmax = (argmax_out != nullptr);
      j.want_all_logits = want_all_logits;
      j.tokens.assign(tokens.begin() + c0, tokens.begin() + c0 + cb);
      cur_pos += cb;
      {
        std::lock_guard<std::mutex> lk(stages[0]->q_mu);
        stages[0]->q.push_back(std::move(j));
      }
      stages[0]->q_cv.notify_one();
    }
  }

  // Wait for final stage (or remote TX response) AND drain all workers cleanly
  {
    std::unique_lock<std::mutex> lk(pp_wave_mu);
    pp_wave_cv.wait(lk, [&] {
      if (!pp_wave_done && !pp_wave_failed) return false;
      for (const auto& sp : stages) {
        std::lock_guard<std::mutex> qlk(sp->q_mu);
        if (sp->busy || !sp->q.empty()) return false;
      }
      if (!pp_owns_exit()) {
        std::lock_guard<std::mutex> tlk(pp_tx_q_mu);
        if (pp_tx_busy || !pp_tx_q.empty()) return false;
      }
      return true;
    });
  }
  if (pp_wave_failed && pp_wave_exc) {
    std::rethrow_exception(pp_wave_exc);
  }

  sm.pos += n_tot;
  sm.mtp_kv_pos = std::max(0, sm.pos - 1);
  sm.has_h_final = true;

  for (const auto& sp : stages) {
    st.expert_cells += sp->expert_cells.load(std::memory_order_relaxed);
  }
  if (argmax_out) *argmax_out = pp_wave_argmax;
  if (want_last_logits && logits_out) *logits_out = std::move(pp_wave_last_logits);
  if (want_all_logits && all_logits_out) *all_logits_out = std::move(pp_wave_all_logits);

  const double wall_ms = ms_since(t0);
  st.prefill_tokens += static_cast<uint64_t>(n_tot);
  st.prefill_ms += wall_ms;

  if (vx_profile_on) {
    for (auto& sp : stages) {
      RankCtx& Lead = ranks[static_cast<size_t>(sp->r_beg)];
      VX_CK(cudaSetDevice(Lead.dev));
      for (int p = 0; p < 2; ++p) {
        if (sp->prof_inflight[p]) {
          VX_CK(cudaEventSynchronize(sp->prof_end[p]));
          float dt_ms = 0.0f;
          VX_CK(cudaEventElapsedTime(&dt_ms, sp->prof_beg[p], sp->prof_end[p]));
          sp->gpu_ms += static_cast<double>(dt_ms);
          sp->prof_inflight[p] = false;
        }
      }
    }
    std::string ps;
    for (size_t s = 0; s < stages.size(); ++s) {
      ps += std::format(" S{}(L{}-{})={:.1f}ms(gpu={:.1f}ms)", s, stages[s]->layer_beg, stages[s]->layer_end - 1,
                        stages[s]->wave_ms, stages[s]->gpu_ms);
    }
    if (remote_pp_active) {
      ps += std::format(" TX={:.1f}ms", pp_tx_wave_ms);
      for (size_t rs = 0; rs < pp_wave_remote_stage_ms.size(); ++rs) {
        ps += std::format(" R{}(gpu)={:.1f}ms", rs, static_cast<double>(pp_wave_remote_stage_ms[rs]));
      }
    }
    std::fprintf(stderr, "[m5-pp-profile n=%d mb=%d mbs=%d] wall=%.1fms (%.1f tok/s) |%s\n",
                 n_tot, eff_mb, mb_idx, wall_ms,
                 (wall_ms > 0.0) ? (static_cast<double>(n_tot) * 1000.0 / wall_ms) : 0.0,
                 ps.c_str());
    std::fflush(stderr);
  }
}

void Mistral5Engine::Impl::decode_batch_multistage_pp(const std::vector<StepRowIn>& rows, StepOut& out) {
  if (rows.empty()) return;
  flush_pending_head_commits();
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
  int max_kv_len = 1;
  for (int i = 0; i < R; ++i) {
    const int sl = rows[static_cast<size_t>(i)].slot;
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: invalid slot {}", sl);
    }
    if (slots[static_cast<size_t>(sl)].pos >= cfg.max_context) {
      fail_request(sl, "mistral5: slot {} reached max_context {}", sl, cfg.max_context);
    }
    ensure_kv_pages(sl, slots[static_cast<size_t>(sl)].pos + 1);
    tokens[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].token;
    sids[static_cast<size_t>(i)] = sl;
    pids[static_cast<size_t>(i)] = slots[static_cast<size_t>(sl)].pos;
    offs[static_cast<size_t>(i)] = i;
    max_kv_len = std::max(max_kv_len, pids[static_cast<size_t>(i)] + 1);
    if (rows[static_cast<size_t>(i)].want_logits) any_logits = true;
    if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
    if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties() ||
        rows[static_cast<size_t>(i)].shape.has_temperature()) {
      any_shape = true;
      shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
    }
  }

  // Keep MTP KV synchronized on non-speculative decode steps when primary owns local MTP
  if (pp_owns_exit() && mtp_mf) {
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
        const int hb = head_beg();
        const int he = head_end();
        for (size_t i = 0; i < wt.size(); ++i) {
          const int sl = ws[i];
          const float* h_prevs[kMaxWorld] = {};
          for (int r = hb; r < he; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
        }
      }
    }
  }

  // Stage 0 input materialization + metadata on all local ranks
  if (remote_pp_is_head) {
    const uint64_t pp_bytes32 = static_cast<uint64_t>(pp_buf_rows) * 3ULL * static_cast<uint64_t>(D) * sizeof(float);
    uint64_t rx_bytes = 0ULL;
    bool rx_f16 = true;
    std::string err;
    if (!pp_client->head_decode_batch(sids, pids, tokens, h_tail_rx[0], pp_bytes32, &rx_bytes, &rx_f16, &err)) {
      fail_device(-1, "mistral5: --pp-peer head_decode_batch failed: {}", err);
    }
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, offs.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, lens.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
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
      VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, offs.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, lens.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
      if (Rk.stage == 0) kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
    }
  }

  for (size_t s = 0; s < stages.size(); ++s) {
    const int sid = static_cast<int>(s);
    if (!run_pp_stage_graph_body(sid, RunMode::Decode, R, max_kv_len, R)) {
      begin_ll8_pass(sid);
      run_trunk_stage_body(sid, RunMode::Decode, R, max_kv_len, R, -1, 0);
    }
    if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
  }

  if (remote_pp_active && !remote_pp_is_head) {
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
    if (use_f16) {
      s_ptr = h_pp_tx_f16[0];
      s_bytes = static_cast<uint64_t>(n_el) * sizeof(__half);
    } else {
      s_ptr = h_pp_tx_f32[0];
      s_bytes = static_cast<uint64_t>(n_el) * sizeof(float);
    }
    std::string err;
    if (!pp_client->decode_batch(rows, pids, s_ptr, s_bytes, use_f16, V, out, &err)) {
      fail_device(-1, "mistral5: --pp-peer decode_batch failed: {}", err);
    }
  } else {
    const int hb = head_beg();
    const int he = head_end();
    for (int r = hb; r < he; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      for (int i = 0; i < R; ++i) {
        VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                              Rk.d_h_final + static_cast<size_t>(i) * D,
                              static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      }
    }
    const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
    const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;
    const float* h_ptrs[kMaxWorld] = {};
    for (int r = hb; r < he; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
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

  for (int i = 0; i < R; ++i) {
    SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
    sm.pos += 1;
    sm.mtp_kv_pos = std::max(0, sm.pos - 1);
    sm.has_h_final = true;
  }
  for (const auto& sp : stages) {
    st.expert_cells += sp->expert_cells.exchange(0, std::memory_order_relaxed);
  }
  st.decode_tokens += static_cast<uint64_t>(R);
  st.decode_windows += 1;
  st.decode_ms += ms_since(t0);
}

// ---- Remote Tail Wave & Decode Entrypoints (invoked inside `vx m5-pp-worker`) ----

void Mistral5Engine::Impl::pp_tail_begin_wave(int slot) {
  if (!is_remote_tail) fail("mistral5: pp_tail_begin_wave called on non-tail engine");
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    fail_request(slot, "mistral5: pp_tail_begin_wave invalid slot {}", slot);
  }
  tail_wave_slot = slot;
  tail_wave_mb_count = 0;
  {
    std::lock_guard<std::mutex> lk(pp_wave_mu);
    pp_wave_done = false;
    pp_wave_failed = false;
    pp_wave_exc = nullptr;
    pp_wave_argmax = -1;
    pp_wave_last_logits.clear();
    pp_wave_all_logits.clear();
  }
  for (auto& sp : stages) {
    sp->wave_ms = 0.0;
    sp->gpu_ms = 0.0;
    sp->prof_inflight[0] = false;
    sp->prof_inflight[1] = false;
    sp->expert_cells.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(sp->slot_mu);
    sp->out_slot_free[0] = true;
    sp->out_slot_free[1] = true;
  }
  {
    std::lock_guard<std::mutex> lk(tail_rx_mu);
    tail_rx_free[0] = true;
    tail_rx_free[1] = true;
  }
}

void Mistral5Engine::Impl::pp_tail_submit_mb(int slot, int pos0, int cb, const void* streams_data, bool is_f16,
                                             bool is_final, bool want_last_logits, bool want_argmax,
                                             bool want_all_logits, const int32_t* tokens) {
  if (!is_remote_tail) fail("mistral5: pp_tail_submit_mb called on non-tail engine");
  if (cb <= 0 || cb > pp_buf_rows) fail("mistral5: pp_tail_submit_mb cb={} out of range [1..{}]", cb, pp_buf_rows);
  ensure_kv_pages(slot, pos0 + cb);
  const int mb_idx = tail_wave_mb_count++;
  const int b = mb_idx & 1;
  {
    std::unique_lock<std::mutex> lk(tail_rx_mu);
    tail_rx_cv.wait(lk, [&] { return tail_rx_free[b] || pp_wave_failed; });
    if (pp_wave_failed) {
      if (pp_wave_exc) std::rethrow_exception(pp_wave_exc);
      fail("mistral5: pp_tail_submit_mb aborted due to upstream wave failure");
    }
    tail_rx_free[b] = false;
  }
  const size_t n_el = static_cast<size_t>(cb) * 3ULL * static_cast<size_t>(D);
  const size_t copy_bytes = n_el * (is_f16 ? sizeof(__half) : sizeof(float));
  std::memcpy(h_tail_rx[b], streams_data, copy_bytes);

  PpStageJob j{};
  j.mb_idx = mb_idx;
  j.slot = slot;
  j.pos0 = pos0;
  j.cb = cb;
  j.is_final = is_final;
  j.want_last_logits = want_last_logits;
  j.want_argmax = want_argmax;
  j.want_all_logits = want_all_logits;
  j.rx_streams_ptr = h_tail_rx[b];
  j.rx_is_f16 = is_f16;
  if (tokens != nullptr && cb > 0) {
    j.tokens.assign(tokens, tokens + cb);
  }
  {
    std::lock_guard<std::mutex> lk(stages[0]->q_mu);
    stages[0]->q.push_back(std::move(j));
  }
  stages[0]->q_cv.notify_one();
  slots[static_cast<size_t>(slot)].pos = pos0 + cb;
}

void Mistral5Engine::Impl::pp_tail_finish_wave(int32_t* argmax_out, std::vector<float>* last_logits_out,
                                               std::vector<std::vector<float>>* all_logits_out,
                                               std::vector<float>* stage_ms_out) {
  if (!is_remote_tail) fail("mistral5: pp_tail_finish_wave called on non-tail engine");
  {
    std::unique_lock<std::mutex> lk(pp_wave_mu);
    pp_wave_cv.wait(lk, [&] {
      if (!pp_wave_done && !pp_wave_failed) return false;
      for (const auto& sp : stages) {
        std::lock_guard<std::mutex> qlk(sp->q_mu);
        if (sp->busy || !sp->q.empty()) return false;
      }
      return true;
    });
  }
  if (pp_wave_failed && pp_wave_exc) {
    std::rethrow_exception(pp_wave_exc);
  }
  if (tail_wave_slot >= 0 && tail_wave_slot < cfg.max_requests) {
    SlotMeta& sm = slots[static_cast<size_t>(tail_wave_slot)];
    sm.has_h_final = true;
    sm.mtp_kv_pos = std::max(0, sm.pos - 1);
  }
  if (argmax_out) *argmax_out = pp_wave_argmax;
  if (last_logits_out) *last_logits_out = std::move(pp_wave_last_logits);
  if (all_logits_out) *all_logits_out = std::move(pp_wave_all_logits);
  if (stage_ms_out) {
    stage_ms_out->resize(stages.size());
    for (size_t s = 0; s < stages.size(); ++s) {
      auto& sp = stages[s];
      RankCtx& Lead = ranks[static_cast<size_t>(sp->r_beg)];
      VX_CK(cudaSetDevice(Lead.dev));
      for (int p = 0; p < 2; ++p) {
        if (sp->prof_inflight[p]) {
          VX_CK(cudaEventSynchronize(sp->prof_end[p]));
          float dt_ms = 0.0f;
          VX_CK(cudaEventElapsedTime(&dt_ms, sp->prof_beg[p], sp->prof_end[p]));
          sp->gpu_ms += static_cast<double>(dt_ms);
          sp->prof_inflight[p] = false;
        }
      }
      (*stage_ms_out)[s] = static_cast<float>(sp->gpu_ms);
    }
  }
}

bool Mistral5Engine::Impl::run_pp_stage_graph_body(int stage_id, RunMode mode, int R, int max_kv_len, int n_chains) {
  if (!stage_can_graph(stage_id)) return false;
  if (mode != RunMode::Decode && mode != RunMode::Verify) return false;
  if (R <= 0 || R > kLl8MaxRows) return false;
  PpStageDesc& st = *stages[static_cast<size_t>(stage_id)];
  for (int r = st.r_beg; r < st.r_end; ++r) {
    if (R * K_top > ranks[static_cast<size_t>(r)].max_cells_cap) return false;
  }

  const bool is_verify = (mode == RunMode::Verify);
  const bool need_sparse = (max_kv_len > idx_topk);
  if (need_sparse) {
    for (int r = st.r_beg; r < st.r_end; ++r) {
      if (ranks[static_cast<size_t>(r)].n_mqa_local > 0) {
        ensure_dsa_graph_scratch(ranks[static_cast<size_t>(r)]);
      }
    }
  }
  if (st.ll8_eager_pending) {
    for (int r = st.r_beg; r < st.r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    st.ll8_eager_pending = false;
  }

  const bool det = det_mode();
  const GraphKey key{is_verify ? static_cast<int>(FastPassKind::Verify) : static_cast<int>(FastPassKind::Decode),
                     R, n_chains, need_sparse ? 1 : 0, 0, 0, 0, 0, stage_id};
  const GraphEntry& entry = capture_or_get_graph(key, st.r_beg, st.r_end, [&](int r, RankCtx& Rk) {
    int sync_id = 0;
    const auto& st_peers = stage_ll8_peers(Rk.stage);
    const bool st_host = stage_ll8_is_host(Rk.stage);
    const size_t st_stride = stage_ll8_stride(Rk.stage);
    const int st_pm = stage_ll8_pack_mode(Rk.stage);
    if (Rk.s_world > 1) {
      kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
    }
    bool next_attn_ready = false;
    bool final_ready = false;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      const bool is_gdp = lw.is_gdp;
      const model::FfnKind fk = lw.ffn_kind;
      const float* anorm = is_gdp ? lw.gdp.attn_norm : lw.mqa.attn_norm;

      if (!next_attn_ready) {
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
        launch_linear(Rk, g.ssm_out, Rk.d_u_gdp, Rk.d_ar_buf, R, Rk.H_l * 64, D, false, det);
      } else {
        enqueue_mqa_dsa_rank(r, R, need_sparse, Rk.n_mqa_local, l, false);
      }

      bool ffn_in_ready = false;
      if (Rk.s_world > 1) {
        if (fk == model::FfnKind::DenseReLU2 || fk == model::FfnKind::MoE) {
          if (enqueue_rank_fused_ar_wide_res_to_ffn(Rk, lw, R, sync_id)) {
            ffn_in_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
          }
        } else {
          if (enqueue_rank_fused_ar_wide_res_to_next(Rk, lw.attn_wr, l + 1, R, sync_id)) {
            if (l + 1 < Rk.layer_end) next_attn_ready = true;
            else if (l + 1 == hp.n_layer) final_ready = true;
          } else {
            if (sync_id >= 256) {
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
                lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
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
              kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, st_stride, Rk.stream);
              sync_id = 0;
            }
            const int sid = sync_id++;
            kern::launch_m5_ll8_allreduce_wide_res_write(
                st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                Rk.d_ar_buf, Rk.d_streams,
                lw.ffn_wr.ret_w[0], lw.ffn_wr.ret_w[1], lw.ffn_wr.ret_w[2],
                lw.ffn_wr.write_w[0], lw.ffn_wr.write_w[1], lw.ffn_wr.write_w[2],
                R, D, Rk.stream, st_pm);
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
        enqueue_resident_moe_rank(r, R, l, false, true, sync_id, -1);
        const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
        enqueue_wide_res_write_and_next(Rk, lw.ffn_wr, Rk.d_u_routed, u_sh, l + 1, R);
        if (l + 1 < Rk.layer_end) next_attn_ready = true;
        else if (l + 1 == hp.n_layer) final_ready = true;
      }
    }

    if (Rk.owns_head_and_mtp && !final_ready) {
      kern::launch_m5_wide_res_read_rmsnorm(Rk.d_streams,
                                            Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2],
                                            Rk.output_norm, rms_eps, Rk.d_h_final, R, D, Rk.stream);
    }
  });

  for (int r = st.r_beg; r < st.r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaGraphLaunch(entry.exec[r], Rk.stream));
  }
  int n_moe_st = 0;
  for (int l = st.layer_beg; l < st.layer_end; ++l) {
    if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) ++n_moe_st;
  }
  st.expert_cells.fetch_add(static_cast<uint64_t>(R) * static_cast<uint64_t>(K_top) * static_cast<uint64_t>(n_moe_st),
                            std::memory_order_relaxed);
  return true;
}

void Mistral5Engine::Impl::pp_tail_decode_batch(const std::vector<StepRowIn>& rows,
                                                const std::vector<int32_t>& pos_ids,
                                                const void* streams_data, bool is_f16, StepOut& out) {
  if (!is_remote_tail) fail("mistral5: pp_tail_decode_batch called on non-tail engine");
  if (rows.empty()) return;
  const int R = static_cast<int>(rows.size());
  if (R > pp_buf_rows || static_cast<int>(pos_ids.size()) != R) {
    fail("mistral5: pp_tail_decode_batch invalid R={} / pos_ids={}", R, pos_ids.size());
  }
  std::vector<int32_t> sids(static_cast<size_t>(R));
  std::vector<int32_t> offs(static_cast<size_t>(R));
  std::vector<int32_t> lens(static_cast<size_t>(R), 1);
  std::vector<LogitShapeRow> shapes(static_cast<size_t>(R));
  bool any_logits = false;
  bool any_shape = false;
  int max_topk = 0;
  int max_kv_len = 1;
  for (int i = 0; i < R; ++i) {
    const int sl = rows[static_cast<size_t>(i)].slot;
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: pp_tail_decode_batch invalid slot {}", sl);
    }
    ensure_kv_pages(sl, pos_ids[static_cast<size_t>(i)] + 1);
    sids[static_cast<size_t>(i)] = sl;
    offs[static_cast<size_t>(i)] = i;
    max_kv_len = std::max(max_kv_len, pos_ids[static_cast<size_t>(i)] + 1);
    if (rows[static_cast<size_t>(i)].want_logits) any_logits = true;
    if (rows[static_cast<size_t>(i)].top_k > 0) max_topk = std::max(max_topk, rows[static_cast<size_t>(i)].top_k);
    if (rows[static_cast<size_t>(i)].shape.has_mask() || rows[static_cast<size_t>(i)].shape.has_penalties() ||
        rows[static_cast<size_t>(i)].shape.has_temperature()) {
      any_shape = true;
      shapes[static_cast<size_t>(i)] = rows[static_cast<size_t>(i)].shape;
    }
  }

  // Keep MTP KV synchronized on non-speculative decode steps before overwriting d_slot_h_final
  if (mtp_mf) {
    std::vector<int32_t> wt, ws, wp;
    for (int i = 0; i < R; ++i) {
      const int sl = sids[static_cast<size_t>(i)];
      if (slots[static_cast<size_t>(sl)].has_h_final && pos_ids[static_cast<size_t>(i)] > 0) {
        wt.push_back(rows[static_cast<size_t>(i)].token);
        ws.push_back(sl);
        wp.push_back(pos_ids[static_cast<size_t>(i)] - 1);
      }
    }
    if (!wt.empty()) {
      if (mtp_graphs_enabled && static_cast<int>(wt.size()) <= kLl8MaxRows) {
        mtp_warmup_kv_pairs_graph(FastPassKind::MtpWarmupSlot, wt, ws, wp);
      } else {
        const int hb = head_beg();
        const int he = head_end();
        for (size_t i = 0; i < wt.size(); ++i) {
          const int sl = ws[i];
          const float* h_prevs[kMaxWorld] = {};
          for (int r = hb; r < he; ++r) {
            h_prevs[r] = ranks[static_cast<size_t>(r)].d_slot_h_final + static_cast<size_t>(sl) * D;
          }
          mtp_warmup_kv_pairs({wt[i]}, {sl}, {wp[i]}, h_prevs);
        }
      }
    }
  }

  const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
  const size_t copy_bytes = static_cast<size_t>(n_el) * (is_f16 ? sizeof(__half) : sizeof(float));
  std::memcpy(h_tail_rx[0], streams_data, copy_bytes);

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, offs.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, lens.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
  }

  // Stage 0 input load from pinned h_tail_rx[0]
  {
    const PpStageDesc& s0 = *stages[0];
    const size_t bytes32 = static_cast<size_t>(n_el) * sizeof(float);
    const size_t bytes16 = static_cast<size_t>(n_el) * sizeof(__half);
    RankCtx& Lead = ranks[static_cast<size_t>(s0.r_beg)];
    if (is_f16) {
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
  }

  for (size_t s = 0; s < stages.size(); ++s) {
    const int sid = static_cast<int>(s);
    if (!run_pp_stage_graph_body(sid, RunMode::Decode, R, max_kv_len, R)) {
      begin_ll8_pass(sid);
      run_trunk_stage_body(sid, RunMode::Decode, R, max_kv_len, R, -1, 0);
    }
    if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
  }

  const int hb = head_beg();
  const int he = head_end();
  for (int r = hb; r < he; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int i = 0; i < R; ++i) {
      VX_CK(cudaMemcpyAsync(Rk.d_slot_h_final + static_cast<size_t>(sids[static_cast<size_t>(i)]) * D,
                            Rk.d_h_final + static_cast<size_t>(i) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
    }
  }
  const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
  const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? shapes.data() : nullptr;
  const float* h_ptrs[kMaxWorld] = {};
  for (int r = hb; r < he; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
  std::vector<std::vector<float>> all_lg;
  run_lm_head(h_ptrs, R, any_logits, out.argmax, any_logits ? &all_lg : nullptr,
              eff_topk, shapes_ptr, eff_topk > 0 ? &out.topk : nullptr);
  if (any_logits) {
    out.logits.resize(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) {
      if (rows[static_cast<size_t>(i)].want_logits) out.logits[static_cast<size_t>(i)] = std::move(all_lg[static_cast<size_t>(i)]);
    }
  }
  for (int i = 0; i < R; ++i) {
    SlotMeta& sm = slots[static_cast<size_t>(sids[static_cast<size_t>(i)])];
    sm.pos = pos_ids[static_cast<size_t>(i)] + 1;
    sm.mtp_kv_pos = std::max(0, sm.pos - 1);
    sm.has_h_final = true;
  }
}

void Mistral5Engine::Impl::pp_tail_verify_chains(const std::vector<ChainVerifyIn>& chains,
                                                 const std::vector<int32_t>& pos_ids,
                                                 const std::vector<int32_t>& ch_slots,
                                                 const std::vector<int32_t>& ch_offs,
                                                 const std::vector<int32_t>& ch_lens,
                                                 const void* streams_data, bool is_f16,
                                                 std::vector<ChainVerifyOut>& out) {
  if (!is_remote_tail) fail("mistral5: pp_tail_verify_chains called on non-tail engine");
  out.clear();
  if (chains.empty()) return;
  const int n_ch = static_cast<int>(chains.size());
  const int R = static_cast<int>(pos_ids.size());
  if (n_ch > ranks[0].max_ver_chains || R > ranks[0].max_ver_rows || R > pp_buf_rows) {
    fail("mistral5: pp_tail_verify_chains bounds exceeded (n_ch={} max={}, R={} max={})",
         n_ch, ranks[0].max_ver_chains, R, ranks[0].max_ver_rows);
  }

  std::vector<int32_t> sids(static_cast<size_t>(R));
  std::vector<LogitShapeRow> all_shapes(static_cast<size_t>(R));
  bool any_logits = false;
  bool any_shape = false;
  int max_topk = 0;
  int max_kv_len = 1;
  for (int ci = 0; ci < n_ch; ++ci) {
    const auto& ch = chains[static_cast<size_t>(ci)];
    const int o0 = ch_offs[static_cast<size_t>(ci)];
    const int cl = ch_lens[static_cast<size_t>(ci)];
    if (ch.slot < 0 || ch.slot >= cfg.max_requests || !slots[static_cast<size_t>(ch.slot)].active) {
      fail_request(ch.slot, "mistral5: pp_tail_verify_chains invalid slot {}", ch.slot);
    }
    if (ch.want_logits) any_logits = true;
    if (ch.top_k > 0) max_topk = std::max(max_topk, ch.top_k);
    int chain_end_pos = 0;
    for (int t = 0; t < cl; ++t) {
      const size_t ri = static_cast<size_t>(o0 + t);
      sids[ri] = ch.slot;
      chain_end_pos = std::max(chain_end_pos, pos_ids[ri] + 1);
      max_kv_len = std::max(max_kv_len, pos_ids[ri] + 1);
      if (static_cast<int>(ch.shapes.size()) == cl) {
        const auto& sh = ch.shapes[static_cast<size_t>(t)];
        if (sh.has_mask() || sh.has_penalties() || sh.has_temperature()) any_shape = true;
        all_shapes[ri] = sh;
      }
    }
    ensure_kv_pages(ch.slot, chain_end_pos);
  }
  last_ver_slots = ch_slots;
  last_ver_offs = ch_offs;
  last_ver_lens = ch_lens;

  const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
  const size_t copy_bytes = static_cast<size_t>(n_el) * (is_f16 ? sizeof(__half) : sizeof(float));
  std::memcpy(h_tail_rx[0], streams_data, copy_bytes);

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, ch_slots.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, ch_offs.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, ch_lens.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
  }

  // Stage 0 input load from pinned h_tail_rx[0]
  {
    const PpStageDesc& s0 = *stages[0];
    const size_t bytes32 = static_cast<size_t>(n_el) * sizeof(float);
    const size_t bytes16 = static_cast<size_t>(n_el) * sizeof(__half);
    RankCtx& Lead = ranks[static_cast<size_t>(s0.r_beg)];
    if (is_f16) {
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
  }

  static const bool pp_tim = [] {
    const char* s = std::getenv("VX_M5_PP_TIMING");
    return s && *s && std::atoi(s) != 0;
  }();
  double r_st_ms[8] = {};
  int r_gr[8] = {};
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
      r_st_ms[s] = ms_since(ts0);
      r_gr[s] = used_g ? 1 : 0;
    }
    if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
  }

  const auto tlm0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const int hb = head_beg();
  const int he = head_end();
  for (int r = hb; r < he; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_h_final_ver, Rk.d_h_final, static_cast<size_t>(R) * D * sizeof(float),
                          cudaMemcpyDeviceToDevice, Rk.stream));
  }

  const int eff_topk = any_logits ? 0 : std::min(max_topk, kMaxGpuTopK);
  const LogitShapeRow* shapes_ptr = (!any_logits && any_shape) ? all_shapes.data() : nullptr;
  const float* h_ptrs[kMaxWorld] = {};
  for (int r = hb; r < he; ++r) h_ptrs[r] = ranks[static_cast<size_t>(r)].d_h_final;
  std::vector<int32_t> all_am;
  std::vector<std::vector<float>> all_lg;
  std::vector<TopKRow> all_tk;
  run_lm_head(h_ptrs, R, any_logits, all_am, any_logits ? &all_lg : nullptr,
              eff_topk, shapes_ptr, eff_topk > 0 ? &all_tk : nullptr);
  if (pp_tim) {
    std::fprintf(stderr, "[pp-tim-tail] verify(R=%d,q4h=%d): R0(g=%d)=%.2fms R1(g=%d)=%.2fms lm_head=%.2fms\n",
                 R, draft_q4_head_ready ? 1 : 0, r_gr[0], r_st_ms[0], r_gr[1], r_st_ms[1], ms_since(tlm0));
    std::fflush(stderr);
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

void Mistral5Engine::Impl::pp_tail_commit_chains(const std::vector<ChainCommitIn>& commits) {
  if (!is_remote_tail) fail("mistral5: pp_tail_commit_chains called on non-tail engine");
  commit_chains(commits);
}

void Mistral5Engine::Impl::flush_pending_head_commits() {
  if (!remote_pp_is_head || pending_head_commits.empty() || !pp_client) return;
  std::vector<ChainCommitIn> to_send = std::move(pending_head_commits);
  pending_head_commits.clear();
  std::string err;
  if (!pp_client->commit_chains(to_send, &err)) {
    fail_device(-1, "mistral5: --pp-peer flush commit_chains failed: {}", err);
  }
}

void Mistral5Engine::Impl::pp_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                                                const Mistral5Engine::PpHeadMbCallback& on_mb) {
  if (!is_remote_head) fail("mistral5: pp_head_prefill_wave called on non-head engine");
  if (slot < 0 || slot >= cfg.max_requests || !slots[static_cast<size_t>(slot)].active) {
    fail_request(slot, "mistral5: pp_head_prefill_wave invalid slot {}", slot);
  }
  if (n_tokens <= 0 || !tokens) return;
  ensure_kv_pages(slot, pos0 + n_tokens);
  const int eff_mb = std::clamp(mb_rows, 64, pp_buf_rows);
  {
    std::lock_guard<std::mutex> lk(pp_wave_mu);
    pp_wave_done = false;
    pp_wave_failed = false;
    pp_wave_exc = nullptr;
  }
  for (auto& sp : stages) {
    sp->wave_ms = 0.0;
    sp->gpu_ms = 0.0;
    sp->prof_inflight[0] = false;
    sp->prof_inflight[1] = false;
    sp->expert_cells.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(sp->slot_mu);
    sp->out_slot_free[0] = true;
    sp->out_slot_free[1] = true;
  }
  pp_tx_wave_ms = 0.0;
  {
    std::lock_guard<std::mutex> lk(pp_tx_slot_mu);
    pp_tx_slot_free[0] = true;
    pp_tx_slot_free[1] = true;
  }
  pp_head_mb_cb = &on_mb;
  struct CbReset {
    const Mistral5Engine::PpHeadMbCallback** ptr;
    ~CbReset() { *ptr = nullptr; }
  } cb_guard{&pp_head_mb_cb};

  int mb_idx = 0;
  int cur_pos = pos0;
  for (int c0 = 0; c0 < n_tokens; c0 += eff_mb, ++mb_idx) {
    const int cb = std::min(eff_mb, n_tokens - c0);
    PpStageJob j{};
    j.mb_idx = mb_idx;
    j.slot = slot;
    j.pos0 = cur_pos;
    j.cb = cb;
    j.is_final = (c0 + cb == n_tokens);
    j.tokens.assign(tokens + c0, tokens + c0 + cb);
    cur_pos += cb;
    {
      std::lock_guard<std::mutex> lk(stages[0]->q_mu);
      stages[0]->q.push_back(std::move(j));
    }
    stages[0]->q_cv.notify_one();
  }
  {
    std::unique_lock<std::mutex> lk(pp_wave_mu);
    pp_wave_cv.wait(lk, [&] {
      if (!pp_wave_done && !pp_wave_failed) return false;
      for (const auto& sp : stages) {
        std::lock_guard<std::mutex> qlk(sp->q_mu);
        if (sp->busy || !sp->q.empty()) return false;
      }
      {
        std::lock_guard<std::mutex> tlk(pp_tx_q_mu);
        if (pp_tx_busy || !pp_tx_q.empty()) return false;
      }
      return true;
    });
  }
  if (pp_wave_failed && pp_wave_exc) {
    std::rethrow_exception(pp_wave_exc);
  }
  slots[static_cast<size_t>(slot)].pos = pos0 + n_tokens;
}

void Mistral5Engine::Impl::pp_head_decode_batch(const std::vector<int32_t>& req_slots,
                                                const std::vector<int32_t>& pos_ids,
                                                const std::vector<int32_t>& tokens,
                                                std::vector<uint8_t>& out_streams, bool& out_is_f16) {
  if (!is_remote_head) fail("mistral5: pp_head_decode_batch called on non-head engine");
  const int R = static_cast<int>(req_slots.size());
  if (R <= 0 || R > pp_buf_rows || static_cast<int>(pos_ids.size()) != R || static_cast<int>(tokens.size()) != R) {
    fail("mistral5: pp_head_decode_batch invalid R={}", R);
  }
  std::vector<int32_t> offs(static_cast<size_t>(R));
  std::vector<int32_t> lens(static_cast<size_t>(R), 1);
  int max_kv_len = 1;
  for (int i = 0; i < R; ++i) {
    const int sl = req_slots[static_cast<size_t>(i)];
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: pp_head_decode_batch invalid slot {}", sl);
    }
    ensure_kv_pages(sl, pos_ids[static_cast<size_t>(i)] + 1);
    offs[static_cast<size_t>(i)] = i;
    max_kv_len = std::max(max_kv_len, pos_ids[static_cast<size_t>(i)] + 1);
  }

  gather_embeddings_to_gpus(tokens, stages[0]->r_beg, stages[0]->r_end, false);
  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, req_slots.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, req_slots.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, offs.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, lens.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    if (Rk.stage == 0) kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
  }
  for (size_t s = 0; s < stages.size(); ++s) {
    const int sid = static_cast<int>(s);
    if (!run_pp_stage_graph_body(sid, RunMode::Decode, R, max_kv_len, R)) {
      begin_ll8_pass(sid);
      run_trunk_stage_body(sid, RunMode::Decode, R, max_kv_len, R, -1, 0);
    }
    if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
  }

  RankCtx& Lead = ranks[static_cast<size_t>(stages.back()->tx_rank())];
  VX_CK(cudaSetDevice(Lead.dev));
  const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
  bool use_f16 = !det_mode() && !pp_force_fp32_wire;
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
  out_is_f16 = use_f16;
  const size_t sb = static_cast<size_t>(n_el) * (use_f16 ? sizeof(__half) : sizeof(float));
  out_streams.resize(sb);
  std::memcpy(out_streams.data(), use_f16 ? static_cast<const void*>(h_pp_tx_f16[0]) : static_cast<const void*>(h_pp_tx_f32[0]), sb);
  for (int i = 0; i < R; ++i) {
    slots[static_cast<size_t>(req_slots[static_cast<size_t>(i)])].pos = pos_ids[static_cast<size_t>(i)] + 1;
  }
}

void Mistral5Engine::Impl::pp_head_verify_chains(const std::vector<int32_t>& tokens,
                                                 const std::vector<int32_t>& pos_ids,
                                                 const std::vector<int32_t>& ch_slots,
                                                 const std::vector<int32_t>& ch_offs,
                                                 const std::vector<int32_t>& ch_lens,
                                                 std::vector<uint8_t>& out_streams, bool& out_is_f16) {
  if (!is_remote_head) fail("mistral5: pp_head_verify_chains called on non-head engine");
  const int R = static_cast<int>(tokens.size());
  const int n_ch = static_cast<int>(ch_slots.size());
  if (n_ch <= 0 || R <= 0 || n_ch > ranks[0].max_ver_chains || R > ranks[0].max_ver_rows || R > pp_buf_rows) {
    fail("mistral5: pp_head_verify_chains bounds exceeded (n_ch={} max={}, R={} max={})",
         n_ch, ranks[0].max_ver_chains, R, ranks[0].max_ver_rows);
  }
  std::vector<int32_t> sids(static_cast<size_t>(R));
  int max_kv_len = 1;
  for (int ci = 0; ci < n_ch; ++ci) {
    const int sl = ch_slots[static_cast<size_t>(ci)];
    const int o0 = ch_offs[static_cast<size_t>(ci)];
    const int cl = ch_lens[static_cast<size_t>(ci)];
    if (sl < 0 || sl >= cfg.max_requests || !slots[static_cast<size_t>(sl)].active) {
      fail_request(sl, "mistral5: pp_head_verify_chains invalid slot {}", sl);
    }
    int chain_end_pos = 0;
    for (int t = 0; t < cl; ++t) {
      const size_t ri = static_cast<size_t>(o0 + t);
      sids[ri] = sl;
      chain_end_pos = std::max(chain_end_pos, pos_ids[ri] + 1);
      max_kv_len = std::max(max_kv_len, pos_ids[ri] + 1);
    }
    ensure_kv_pages(sl, chain_end_pos);
  }
  last_ver_slots = ch_slots;
  last_ver_offs = ch_offs;
  last_ver_lens = ch_lens;

  gather_embeddings_to_gpus(tokens, stages[0]->r_beg, stages[0]->r_end, false);
  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_slot_ids, sids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_pos_ids, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_slots, ch_slots.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_offs, ch_offs.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaMemcpyAsync(Rk.d_chain_lens, ch_lens.data(), static_cast<size_t>(n_ch) * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
    if (Rk.stage == 0) kern::launch_m5_init_streams(Rk.d_emb, Rk.d_streams, R, D, Rk.stream);
  }

  static const bool pp_tim = [] {
    const char* s = std::getenv("VX_M5_PP_TIMING");
    return s && *s && std::atoi(s) != 0;
  }();
  double h_ms[8] = {};
  int h_gr[8] = {};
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
      h_ms[s] = ms_since(ts0);
      h_gr[s] = used_g ? 1 : 0;
    }
    if (s + 1 < stages.size()) handoff_stage_to_next_direct(sid, R);
  }

  const auto td0 = pp_tim ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  RankCtx& Lead = ranks[static_cast<size_t>(stages.back()->tx_rank())];
  VX_CK(cudaSetDevice(Lead.dev));
  const int64_t n_el = static_cast<int64_t>(R) * 3LL * static_cast<int64_t>(D);
  bool use_f16 = !det_mode() && !pp_force_fp32_wire;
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
  out_is_f16 = use_f16;
  const size_t sb = static_cast<size_t>(n_el) * (use_f16 ? sizeof(__half) : sizeof(float));
  out_streams.resize(sb);
  std::memcpy(out_streams.data(), use_f16 ? static_cast<const void*>(h_pp_tx_f16[0]) : static_cast<const void*>(h_pp_tx_f32[0]), sb);
  if (pp_tim) {
    std::fprintf(stderr, "[pp-tim-head] verify(R=%d): R0(g=%d)=%.2fms R1(g=%d)=%.2fms d2h=%.2fms\n",
                 R, h_gr[0], h_ms[0], h_gr[1], h_ms[1], ms_since(td0));
    std::fflush(stderr);
  }
}

void Mistral5Engine::Impl::pp_head_commit_chains(const std::vector<ChainCommitIn>& commits) {
  if (!is_remote_head) fail("mistral5: pp_head_commit_chains called on non-head engine");
  if (commits.empty()) return;
  if (commits.size() != last_ver_slots.size()) {
    fail("mistral5: pp_head_commit_chains count {} != last verify count {}", commits.size(), last_ver_slots.size());
  }
  for (size_t ci = 0; ci < commits.size(); ++ci) {
    const auto& cm = commits[ci];
    const int sl = cm.slot;
    if (sl != last_ver_slots[ci] || cm.n_accept_total < 1 || cm.n_accept_total > last_ver_lens[ci]) {
      fail_request(sl, "mistral5: pp_head_commit_chains invalid commit for slot {}", sl);
    }
    const int step_idx = cm.n_accept_total - 1;
    const int row_off = last_ver_offs[ci];
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (Rk.n_gdp_local <= 0) continue;
      VX_CK(cudaSetDevice(Rk.dev));
      const size_t s_slot_elems = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128;
      const size_t ver_idx = static_cast<size_t>(row_off + step_idx);
      VX_CK(cudaMemcpyAsync(Rk.d_gdp_S + static_cast<size_t>(sl) * s_slot_elems,
                            Rk.d_gdp_S_ver + ver_idx * s_slot_elems,
                            s_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, Rk.stream));
      if (Rk.d_gdp_qkv_ver != nullptr) {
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
    slots[static_cast<size_t>(sl)].pos += cm.n_accept_total;
    const int32_t new_pos = slots[static_cast<size_t>(sl)].pos;
    const int32_t keep_pg = (new_pos > 0) ? ((new_pos + kern::kM5KvPage - 1) >> kern::kM5KvPageShift) : 0;
    release_kv_pages(sl, keep_pg);
  }
}

}  // namespace vx::mistral5::vtq_mod
