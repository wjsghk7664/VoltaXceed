// Mistral 5 Volta sm_70 engine TU (moe): Background S3 promotion worker, eager MQA/DSA, resident MoE, S3 CPU+VRAM hybrid MoE, and EP-Aux prefill.
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

namespace vx::mistral5::vtq_mod {


void Mistral5Engine::Impl::start_promo_worker() {
  if (promo_thread.joinable()) return;
  promo_stop = false;
  for (int r = 0; r < kMaxWorld; ++r) {
    promo_gpu_recorded[r].store(false, std::memory_order_relaxed);
    promo_err[r].store(0, std::memory_order_relaxed);
  }
  promo_thread = std::thread([this] {
    while (true) {
      PromoJob job{};
      {
        std::unique_lock<std::mutex> lk(promo_mu);
        promo_cv.wait(lk, [&] { return promo_stop || !promo_q.empty(); });
        if (promo_stop && promo_q.empty()) break;
        job = promo_q.front();
        promo_q.pop_front();
      }
      RankCtx& Rk = ranks[static_cast<size_t>(job.rank)];
      MoeLayerWeights& m = *job.moe;
      cudaError_t ce = cudaSuccess;
      try {
        const int ffe = m.exp_ff_loc(job.cand_le);
        const size_t ub = m.exp_up_bytes_loc(job.cand_le);
        const size_t db = m.exp_dn_bytes_loc(job.cand_le);
        if (ffe > 0 && ub > 0 && db > 0) {
          std::memcpy(Rk.h_promo_raw_up, m.host_up_raw(job.cand_le), ub);
          std::memcpy(Rk.h_promo_raw_down, m.host_down_raw(job.cand_le), db);
          ce = cudaSetDevice(Rk.dev);
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(Rk.promo_stream, Rk.compute_done, 0);
          if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(Rk.d_promo_raw_up, Rk.h_promo_raw_up, ub,
                                 cudaMemcpyHostToDevice, Rk.promo_stream);
          }
          if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(Rk.d_promo_raw_down, Rk.h_promo_raw_down, db,
                                 cudaMemcpyHostToDevice, Rk.promo_stream);
          }
          if (ce == cudaSuccess) {
            uint8_t* dst_up = (job.vic_cls >= 0)
                                  ? m.dyn_slot_up(job.vic_cls, job.vic_slot)
                                  : (m.d_up_slab + static_cast<size_t>(job.vic_slot) * m.up_exp_bytes);
            uint8_t* dst_dn = (job.vic_cls >= 0)
                                  ? m.dyn_slot_dn(job.vic_cls, job.vic_slot)
                                  : (m.d_down_slab + static_cast<size_t>(job.vic_slot) * m.down_exp_bytes);
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, Rk.d_promo_raw_up, dst_up, ffe, D_lat, Rk.promo_stream);
            if (m.w_dn_neuron_major) {
              kern::launch_m5_moe_vtq_swizzle_nm_row(m.vtype_down, Rk.d_promo_raw_down, dst_dn, ffe, D_lat, Rk.promo_stream);
              ce = cudaGetLastError();
            } else {
              kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, Rk.d_promo_raw_down, dst_dn, D_lat, ffe, Rk.promo_stream);
              ce = cudaGetLastError();
            }
            if (ce == cudaSuccess) ce = cudaGetLastError();
          }
          if (ce == cudaSuccess) ce = cudaEventRecord(Rk.promo_done, Rk.promo_stream);
        } else {
          ce = cudaSetDevice(Rk.dev);
          if (ce == cudaSuccess) ce = cudaEventRecord(Rk.promo_done, Rk.promo_stream);
        }
      } catch (...) {
        ce = cudaErrorUnknown;
      }
      if (ce != cudaSuccess) promo_err[job.rank].store(static_cast<int>(ce), std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(promo_mu);
        promo_gpu_recorded[job.rank].store(true, std::memory_order_release);
      }
      promo_done_cv.notify_all();
    }
  });
}


void Mistral5Engine::Impl::stop_promo_worker() {
  if (!promo_thread.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(promo_mu);
    promo_stop = true;
  }
  promo_cv.notify_all();
  promo_thread.join();
}


void Mistral5Engine::Impl::reap_rank_promo(RankCtx& Rk, bool block) {
  if (!Rk.promo_inflight) return;
  if (!promo_gpu_recorded[Rk.rank].load(std::memory_order_acquire)) {
    if (!block) return;
    std::unique_lock<std::mutex> lk(promo_mu);
    promo_done_cv.wait(lk, [&] { return promo_gpu_recorded[Rk.rank].load(std::memory_order_acquire) || promo_stop; });
  }
  const int err_i = promo_err[Rk.rank].exchange(0, std::memory_order_acq_rel);
  if (err_i != 0) {
    Rk.promo_inflight = false;
    Rk.promo_moe = nullptr;
    Rk.promo_le = -1;
    Rk.promo_slot = -1;
    Rk.promo_cls = -1;
    promo_gpu_recorded[Rk.rank].store(false, std::memory_order_release);
    VX_CK(static_cast<cudaError_t>(err_i));
  }
  VX_CK(cudaSetDevice(Rk.dev));
  if (block) {
    VX_CK(cudaEventSynchronize(Rk.promo_done));
  } else {
    const cudaError_t q = cudaEventQuery(Rk.promo_done);
    if (q == cudaErrorNotReady) return;
    VX_CK(q);
  }
  if (Rk.promo_moe && Rk.promo_le >= 0 && Rk.promo_slot >= 0) {
    Rk.promo_moe->vram_slot[static_cast<size_t>(Rk.promo_le)] = Rk.promo_slot;
    if (Rk.promo_cls >= 0) {
      Rk.promo_moe->dyn_classes[static_cast<size_t>(Rk.promo_cls)].slot_exp[static_cast<size_t>(Rk.promo_slot)] =
          Rk.promo_le;
    } else {
      Rk.promo_moe->slot_exp[static_cast<size_t>(Rk.promo_slot)] = Rk.promo_le;
    }
    if (Rk.promo_moe->d_static_up_ptr && Rk.promo_moe->d_static_dn_ptr && Rk.h_promo_ptrs) {
      const int ps = Rk.promo_ptr_pos;
      Rk.promo_ptr_pos = (ps + 1) & (RankCtx::kPromoPtrSlots - 1);
      Rk.h_promo_ptrs[ps * 2] =
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(Rk.promo_moe->dev_up(Rk.promo_le)));
      Rk.h_promo_ptrs[ps * 2 + 1] =
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(Rk.promo_moe->dev_down(Rk.promo_le)));
      VX_CK(cudaMemcpyAsync(Rk.promo_moe->d_static_up_ptr + Rk.promo_le, &Rk.h_promo_ptrs[ps * 2],
                            sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.promo_moe->d_static_dn_ptr + Rk.promo_le, &Rk.h_promo_ptrs[ps * 2 + 1],
                            sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
    }
    ++s3_cache_promos;
  }
  Rk.promo_inflight = false;
  Rk.promo_moe = nullptr;
  Rk.promo_le = -1;
  Rk.promo_slot = -1;
  Rk.promo_cls = -1;
  promo_gpu_recorded[Rk.rank].store(false, std::memory_order_relaxed);
}


// ---- Shared Sparse MQA + DSA Block (used by both trunk layers and MTP blk.0!) ----
void Mistral5Engine::Impl::run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                 int n_kv_layers_unused, int kv_l, bool is_mtp, int r_beg, int r_end,
                 int stage_id, bool skip_ar) {
  (void)n_kv_layers_unused;
  if (r_end < 0) r_end = tp_end();
  const bool need_sparse = (max_kv_len > idx_topk);
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MqaLayerWeights& m = is_mtp ? Rk.mtp.mqa : Rk.layers[static_cast<size_t>(kv_l)].mqa;
    const int eff_kv_l = is_mtp ? 0 : Rk.layers[static_cast<size_t>(kv_l)].mixer_idx;
    const int n_kv_layers = is_mtp ? 1 : Rk.n_mqa_local;
    void* kv_k_pool = is_mtp ? Rk.d_mtp_kv_k : Rk.d_kv_k;
    void* kv_v_pool = is_mtp ? Rk.d_mtp_kv_v : Rk.d_kv_v;
    __half* kv_k_sc = is_mtp ? Rk.d_mtp_kv_k_scale : Rk.d_kv_k_scale;
    __half* kv_v_sc = is_mtp ? Rk.d_mtp_kv_v_scale : Rk.d_kv_v_scale;
    void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

    if (prof_on && r == prof_rank()) prof_begin();
    const bool det = det_mode();
    enqueue_mqa_qkv_idx(Rk, m, R, det, /*kv_only=*/false);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    if (prof_on && r == prof_rank()) prof_end(prof.mqa_proj);

    if (prof_on && r == prof_rank()) prof_begin();
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              kv_k_pool, kv_v_pool, idx_k_pool, kv_k_sc, kv_v_sc,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                              kv_mode, Rk.stream);

    const int32_t* sparse_ptr = nullptr;
    if (need_sparse) {
      const int dsa_step = dsa_slice_rows();
      ensure_dsa_scratch(Rk, R);
      kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                Rk.d_q_ln, R, D, Rk.stream);
      launch_linear(Rk, m.idx_q_b, Rk.d_q_ln, Rk.d_idx_q, R, D, idx_H * idx_D, false, det);
      launch_linear(Rk, m.idx_proj, Rk.d_x_mix, Rk.d_idx_w, R, D, idx_H, false, det);
      // The score table is rows x max_context (1 MB per row at 256K), so score and select in row slices that share one
      // small table. Rows are independent; slices are multiples of the 32-row tiles.
      for (int r0 = 0; r0 < R;) {
        const int rb = (R - r0 < dsa_step + 32) ? (R - r0) : dsa_step;
        kern::launch_m5_dsa_topk(Rk.d_idx_q + static_cast<size_t>(r0) * idx_H * idx_D,
                                 Rk.d_idx_w + static_cast<size_t>(r0) * idx_H, idx_k_pool,
                                 Rk.d_slot_ids + r0, Rk.d_pos_ids + r0, rb, cfg.max_context, n_kv_layers, eff_kv_l,
                                 idx_H, idx_D, idx_topk, kv_is_f32(),
                                 Rk.d_idx_scores, Rk.d_idx_topk + static_cast<size_t>(r0) * idx_topk, Rk.stream,
                                 det, is_prefill_single, max_kv_len);
        r0 += rb;
      }
      sparse_ptr = Rk.d_idx_topk;
    }

    if (is_prefill_single && R > 64 && !det) {
      const size_t slot_tok_off = (static_cast<size_t>(pf_slot) * n_kv_layers + eff_kv_l) * cfg.max_context;
      const size_t k_off = slot_tok_off * kv_k_span_bytes(kv_mode, 256ULL);
      const size_t v_off = slot_tok_off * kv_v_span_bytes(kv_mode, 256ULL);
      const __half* k_sc_slot = kv_k_sc ? (kv_k_sc + slot_tok_off * 4ULL) : nullptr;
      const __half* v_sc_slot = kv_v_sc ? (kv_v_sc + slot_tok_off * 4ULL) : nullptr;
      kern::launch_m5_mqa_prefill(Rk.d_q_mqa,
                                  static_cast<const uint8_t*>(kv_k_pool) + k_off,
                                  static_cast<const uint8_t*>(kv_v_pool) + v_off,
                                  k_sc_slot, v_sc_slot,
                                  sparse_ptr, idx_topk, R, pf_pos0, Rk.Q_l, kv_mode,
                                  Rk.d_attn_out, Rk.stream);
    } else {
      kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool, kv_k_sc, kv_v_sc,
                                 Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                                 R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                                 max_kv_len, kv_mode, Rk.d_split_attn, Rk.d_attn_out, Rk.stream,
                                 det ? 1 : 0);
    }
    if (prof_on && r == prof_rank()) prof_end(prof.mqa_attn);

    if (prof_on && r == prof_rank()) prof_begin();
    launch_linear(Rk, m.attn_output, Rk.d_attn_out, Rk.d_ar_buf, R, Rk.Q_l * 256, D, false, det);
    if (prof_on && r == prof_rank()) prof_end(prof.mqa_proj);
  }
  if (!pp_multi && !is_mtp && vx_profile_on && vxp.in_step) vxp_rec_end(kv_l, VxpGpuSlot::Mixer);
  if (!skip_ar && stage_p2p_all(stage_id) && R >= 16) {
    // Wave 6B Rank #8: Enqueue non-blocking P2P/RS+AG Mixer AR FIRST so all GPUs execute AR concurrently
    // while host waits on RL.d2h_ready, buckets experts, and kicks RemoteAux RDMA!
    allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
    if (!pp_multi && !is_mtp && sc_la.active && !sc_la.cpu_kicked) {
      kick_sc_lookahead_cpu_moe();
    }
  } else {
    if (!pp_multi && !is_mtp && sc_la.active && !sc_la.cpu_kicked) {
      kick_sc_lookahead_cpu_moe();
    }
    if (!skip_ar) {
      allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
    }
  }
}


// ---- Single-Rank 100% GPU-Side Resident MoE (ZERO Host Sync, CUDA-Graph Safe!) ----
void Mistral5Engine::Impl::enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                       int r0, int rb, bool use_det, bool route_ready) {
  const float* x_sc_sub = (m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn) + static_cast<size_t>(r0) * D;
  float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
  const int lff = m.layer_max_ff;
  const int32_t* g_ff = m.is_ragged ? Rk.d_exp_ff_active : nullptr;
  const int32_t* cell_nb = m.is_ragged ? Rk.d_exp_cell_nb : nullptr;

  const bool do_p = prof_on && r == prof_rank();
  if (do_p) prof_begin();
  if (!route_ready) {
    launch_linear(Rk, m.gate_inp, x_sc_sub, Rk.d_router_logits, rb, D, E, false, use_det, false);
  }
  kern::launch_m5_router_topk_bucket_resident(
      Rk.d_router_logits, m.exp_bias, rb, E, K_top,
      bias_in_logits, weights_norm, routed_scale,
      m.e0, m.E_l, D_lat,
      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
      Rk.d_top_ids, Rk.d_top_w,
      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream,
      m.is_ragged ? m.d_exp_ff_loc : nullptr,
      m.is_ragged ? m.d_vram_up_off : nullptr,
      m.is_ragged ? m.d_vram_dn_off : nullptr,
      m.is_ragged ? Rk.d_exp_ff_active : nullptr,
      m.is_ragged ? Rk.d_exp_cell_nb : nullptr);
  if (do_p) prof_end(prof.moe_route);
  if (lff <= 0) return;

  if (do_p) prof_begin();
  if (!route_ready) {
    launch_linear(Rk, m.routed_down, x_sc_sub, Rk.d_z_in, rb, D, D_lat, false, use_det);
  }
  if (do_p) prof_end(prof.moe_route);
  const int ng_max = std::min(rb * K_top, m.E_l);
  const int cells_max = rb * K_top;
  const bool use_pf_f16 = !use_det && vtq_prefill_f16 && (rb >= 64) && ensure_vtq_f16_scratch(Rk, !m.w_dn_neuron_major);
  if (use_pf_f16) {
    if (do_p) prof_begin();
    kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, rb, D_lat, false, 0.0f, Rk.stream);
    if (m.w_dn_neuron_major) {
      static const bool kNmHf16 = []() -> bool {
        const char* e = std::getenv("VX_M5_VTQ_NM_HF16");
        return !(e && e[0] == '0' && e[1] == '\0');
      }();
      const bool use_nm_hf16 = kNmHf16 && kern::m5_vtq_bm64_enabled() && ((lff & 63) == 0) && ((D_lat & 127) == 0);
      if (use_nm_hf16) {
        __half* d_exp_h_f16 = reinterpret_cast<__half*>(Rk.d_exp_h);
        kern::launch_m5_moe_vtq_up_f16_relu2_f16(m.vtype_up, ng_max, D_lat, lff, clamp_c,
                                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                                 Rk.d_z_rot_f16, d_exp_h_f16, Rk.stream, Rk.d_exp_counts, g_ff);
        if (do_p) { prof_end(prof.moe_vtq_up); prof_begin(); }
        kern::launch_m5_moe_vtq_nm_down_f16(m.vtype_down, ng_max, lff, D_lat,
                                            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                            d_exp_h_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
        if (do_p) prof_end(prof.moe_vtq_dn);
      } else {
        kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, lff,
                                       Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                       Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, g_ff);
        if (do_p) { prof_end(prof.moe_vtq_up); prof_begin(); }
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, true,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, ar_sub, Rk.stream, Rk.d_exp_counts, false, g_ff);
        if (do_p) prof_end(prof.moe_vtq_dn);
      }
    } else if (!m.is_ragged && (lff & 127) == 0 && (D_lat & 127) == 0 &&
               kern::m5_vtq_bm64_enabled()) {
      kern::launch_m5_moe_vtq_up_f16_relu2_rot(m.vtype_up, ng_max, D_lat, lff, clamp_c,
                                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                               Rk.d_z_rot_f16, Rk.d_exp_h_rot_f16, Rk.stream, Rk.d_exp_counts);
      if (do_p) { prof_end(prof.moe_vtq_up); prof_begin(); }
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, lff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
      if (do_p) prof_end(prof.moe_vtq_dn);
    } else {
      kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, lff,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, g_ff);
      if (do_p) { prof_end(prof.moe_vtq_up); prof_begin(); }
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, lff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts, cell_nb);
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, lff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
      if (do_p) prof_end(prof.moe_vtq_dn);
    }
  } else {
    if (do_p) prof_begin();
    const void* z_act = nullptr;
    if (cfg.exact_mode) {
      kern::launch_m5_moe_vtq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, rb, D_lat, false, 0.0f, Rk.stream);
      z_act = Rk.d_z_rot_f32;
    } else {
      kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, rb, D_lat, Rk.stream);
      z_act = Rk.d_z_xq;
    }

    // In reproducible mode (use_det && !exact_mode), always use m5_vtq_decode_kernel<KS=1>
    // (direct_dot for all nc, AtomicOut=false) so per-cell accumulation never switches between
    // dp4a (nc <= 2) and HMMA (nc >= 3) when batch size changes!
    const bool decode_fast = use_det || (rb < vtq_grouped_min_r);
    kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, lff, cfg.exact_mode,
                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                               z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
    if (m.w_dn_neuron_major) {
      if (use_det) {
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, false,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, true,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
      }
    } else {
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, lff, true, clamp_c,
                                        Rk.stream, Rk.d_exp_counts, cell_nb);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, lff, clamp_c,
                                                Rk.stream, Rk.d_exp_counts, cell_nb);
        h_act = Rk.d_exp_hq;
      }
      if (use_det) {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, false,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
      }
    }
    if (do_p) prof_end(prof.moe_vtq);
  }
}


void Mistral5Engine::Impl::enqueue_resident_moe_vtq_body(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                   int r0, int rb, bool use_det, bool use_pf_f16) {
  const int lff = m.layer_max_ff;
  if (lff <= 0) return;
  float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
  const int ng_max = std::min(rb * K_top, m.E_l);
  const int cells_max = rb * K_top;
  const int32_t* g_ff = m.is_ragged ? Rk.d_exp_ff_active : nullptr;
  const int32_t* cell_nb = m.is_ragged ? Rk.d_exp_cell_nb : nullptr;
  if (use_pf_f16) {
    if (m.w_dn_neuron_major) {
      static const bool kNmHf16 = []() -> bool {
        const char* e = std::getenv("VX_M5_VTQ_NM_HF16");
        return !(e && e[0] == '0' && e[1] == '\0');
      }();
      const bool use_nm_hf16 = kNmHf16 && kern::m5_vtq_bm64_enabled() && ((lff & 63) == 0) && ((D_lat & 127) == 0);
      if (use_nm_hf16) {
        __half* d_exp_h_f16 = reinterpret_cast<__half*>(Rk.d_exp_h);
        kern::launch_m5_moe_vtq_up_f16_relu2_f16(m.vtype_up, ng_max, D_lat, lff, clamp_c,
                                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                                 Rk.d_z_rot_f16, d_exp_h_f16, Rk.stream, Rk.d_exp_counts, g_ff);
        kern::launch_m5_moe_vtq_nm_down_f16(m.vtype_down, ng_max, lff, D_lat,
                                            Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                            d_exp_h_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
      } else {
        kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, lff,
                                       Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                       Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, g_ff);
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, true,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, ar_sub, Rk.stream, Rk.d_exp_counts, false, g_ff);
      }
    } else if (!m.is_ragged && (lff & 127) == 0 && (D_lat & 127) == 0 &&
               kern::m5_vtq_bm64_enabled()) {
      kern::launch_m5_moe_vtq_up_f16_relu2_rot(m.vtype_up, ng_max, D_lat, lff, clamp_c,
                                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                               Rk.d_z_rot_f16, Rk.d_exp_h_rot_f16, Rk.stream, Rk.d_exp_counts);
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, lff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
    } else {
      kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, lff,
                                     Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                     Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, g_ff);
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, lff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts, cell_nb);
      kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, lff, D_lat, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts, g_ff);
    }
  } else {
    const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                       : static_cast<const void*>(Rk.d_z_xq);
    const bool decode_fast = use_det || (rb < vtq_grouped_min_r);
    kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, lff, cfg.exact_mode,
                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                               z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
    if (m.w_dn_neuron_major) {
      if (use_det) {
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, false,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_nm_down(m.vtype_down, ng_max, lff, D_lat, clamp_c, true,
                                        Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                        Rk.d_exp_h, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
      }
    } else {
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, lff, true, clamp_c,
                                        Rk.stream, Rk.d_exp_counts, cell_nb);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, lff, clamp_c,
                                                Rk.stream, Rk.d_exp_counts, cell_nb);
        h_act = Rk.d_exp_hq;
      }
      if (use_det) {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, false,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                         ar_sub, Rk.stream, Rk.d_exp_counts);
      } else {
        kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, lff, D_lat, cfg.exact_mode, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast, g_ff);
      }
    }
  }
  (void)r;
}


bool Mistral5Engine::Impl::enqueue_shared_expert_concurrent(RankCtx& Rk, const MoeLayerWeights& m, int R, bool det) {
  const bool can_fork = !det && !prof_on && (R > 0) && (R <= kLl8MaxRows) &&
                        (m.sh_up.lora_slot < 0) && (m.sh_down.lora_slot < 0) &&
                        (Rk.shared_stream != nullptr) && (Rk.shared_start != nullptr) &&
                        (Rk.shared_done != nullptr) && (Rk.d_q8_x_shared != nullptr);
  if (!can_fork) {
    launch_linear(Rk, m.sh_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.SF_l, false, det);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    launch_linear(Rk, m.sh_down, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                  R, Rk.SF_l, D, false, det);
    return false;
  }
  VX_CK(cudaEventRecord(Rk.shared_start, Rk.stream));
  VX_CK(cudaStreamWaitEvent(Rk.shared_stream, Rk.shared_start, 0));
  kern::launch_m5_linear(nullptr, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                         R, Rk.SF_l, D, D, Rk.SF_l, false, false, false, Rk.d_q8_x_shared, Rk.shared_stream);
  kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.shared_stream);
  kern::launch_m5_linear(nullptr, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h,
                         Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                         R, D, Rk.SF_l, Rk.SF_l, D, false, false, false, Rk.d_q8_x_shared, Rk.shared_stream);
  VX_CK(cudaEventRecord(Rk.shared_done, Rk.shared_stream));
  return true;
}


void Mistral5Engine::Impl::enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id,
                               int ep_sid) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
  const bool det_reduce = cfg.exact_mode || cfg.reproducible;
  const bool use_ep_aux_ring = (ep_aux && !is_mtp && use_ll8 && ep_sid >= 0);
  const bool use_tp_route = (m.route_tp_sharded && !is_mtp && Rk.s_world > 1);

  if (use_ep_aux_ring) {
    // Overlap-first order for Asymmetric TP4-NVLink + EP5-Asym (CUDA Graph):
    // 1) Router + routed_down + quant_act FIRST, immediately waking PCIe aux GPU via 7.5 KB Direct-PUSH!
    // 2) Fork Shared Expert onto Rk.shared_stream in parallel with local routed VTQ & PCIe aux MoE!
    // 3) Fold PCIe aux exact FP32 z_out (0 us wait!) + join Shared Expert -> 4x NVLink LL128_BF16 AllReduce!
    static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
    const float* x_routed = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
    if (use_tp_route) {
      enqueue_seg_route_shard_rank(Rk, m, x_routed, R, det_reduce, Rk.stream, Rk.d_q8_x, nullptr);
      if (sync_id >= 256) {
        kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                       Rk.d_ll8_epoch, ll8_stride, Rk.stream);
        sync_id = 0;
      }
      const int rsid = sync_id++;
      kern::launch_m5_ll8_allgather_route_f32(
          ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, rsid, ll8_stride,
          Rk.d_router_logits, E, Rk.d_z_in, D_lat, R, Rk.stream);
    } else {
      launch_linear(Rk, m.gate_inp, x_routed, Rk.d_router_logits, R, D, E, false, det_reduce, false);
    }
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
    if (!use_tp_route) {
      launch_linear(Rk, m.routed_down, x_routed, Rk.d_z_in, R, D, D_lat, false, det_reduce);
    }
    kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
    if (Rk.owns_ep_aux_peers) {
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        const RankCtx& RA = ranks[static_cast<size_t>(ar)];
        if (RA.ep_owner_rank != r) continue;
        kern::launch_m5_ep_aux_push_in(RA.d_ep_in_ring_tx,
                                       Rk.d_ep_epoch, ep_sid, ep_in_stride,
                                       Rk.d_top_ids, Rk.d_top_w, Rk.d_z_xq,
                                       R * K_top, R * (D_lat >> 7) * 36, Rk.stream);
      }
    }
    // Shared Expert on concurrent Rk.shared_stream (overlaps with BOTH local routed VTQ and PCIe aux MoE!)
    const bool sh_forked = enqueue_shared_expert_concurrent(Rk, m, R, det_reduce);
    // Local routed VTQ experts (also overlapped with PCIe aux MoE!)
    enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, det_reduce, false);
    if (Rk.owns_ep_aux_peers) {
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        const RankCtx& RA = ranks[static_cast<size_t>(ar)];
        if (RA.ep_owner_rank != r) continue;
        kern::launch_m5_ep_aux_recv_add(RA.d_ep_out_ring, RA.ep_aux_ring_is_host,
                                        Rk.d_ep_epoch, ep_sid, ep_out_stride,
                                        Rk.d_ar_buf, R * D_lat, /*pack_bf16=*/false, Rk.stream);
      }
    }
    if (sh_forked) {
      VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
    }
  } else {
    // 1. Shared Expert (writes directly to d_ar_buf + R * D_lat; overlaps with Routed MoE on R <= 16!)
    if (prof_on && r == prof_rank()) prof_begin();
    const bool sh_forked = enqueue_shared_expert_concurrent(Rk, m, R, det_reduce);
    if (prof_on && r == prof_rank()) prof_end(prof.moe_shared);

    // 2. Routed Experts: slice cleanly whenever R * K_top exceeds scratch capacity (fixes chunk=2048 host-sync!)
    //    and keep <= 64-row sub-batches in reproducible/exact mode (P1-09)!
    if (use_tp_route && use_ll8) {
      const auto& st_peers = stage_ll8_peers(Rk.stage);
      const bool st_host = stage_ll8_is_host(Rk.stage);
      const size_t st_stride = stage_ll8_stride(Rk.stage);
      const float* x_routed = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
      enqueue_seg_route_shard_rank(Rk, m, x_routed, R, det_reduce, Rk.stream, Rk.d_q8_x, nullptr);
      if (sync_id >= 256) {
        kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                       Rk.d_ll8_epoch, st_stride, Rk.stream);
        sync_id = 0;
      }
      const int rsid = sync_id++;
      kern::launch_m5_ll8_allgather_route_f32(
          st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, rsid, st_stride,
          Rk.d_router_logits, E, Rk.d_z_in, D_lat, R, Rk.stream);
      enqueue_resident_moe_routed_chunk(Rk, m, r, 0, R, det_reduce, /*route_ready=*/true);
    } else if (det_reduce && (R > 64 || R * K_top > Rk.det_cells_cap)) {
      const int row_step = std::max(1, std::min(64, Rk.det_cells_cap / K_top));
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, true);
      }
    } else {
      const int eff_cap = (!det_reduce && R >= 64 && Rk.exp_h_is_f16_prefill && Rk.d_z_rot_f16)
                              ? Rk.max_cells_cap
                              : Rk.max_cells_cap_f32;
      if (!det_reduce && R * K_top > eff_cap) {
        const int row_step = std::max(1, eff_cap / K_top);
        for (int r0 = 0; r0 < R; r0 += row_step) {
          const int rb = std::min(row_step, R - r0);
          enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
        }
      } else {
        enqueue_resident_moe_routed_chunk(Rk, m, r, 0, R, det_reduce);
      }
    }
    if (sh_forked) {
      VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
    }
  }

  // 3. Combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up (if inline!)
  if (use_ll8) {
    bool norm_fused = false;
    if (Rk.s_world > 1) {
      const auto& st_peers = stage_ll8_peers(Rk.stage);
      const bool st_host = stage_ll8_is_host(Rk.stage);
      const size_t st_stride = stage_ll8_stride(Rk.stage);
      const int st_pm = stage_ll8_pack_mode(Rk.stage);
      if (sync_id >= 256) {
        kern::launch_m5_bump_ll8_epoch(st_peers, Rk.s_rank, Rk.s_world, st_host,
                                       Rk.d_ll8_epoch, st_stride, Rk.stream);
        sync_id = 0;
      }
      const int sid = sync_id++;
      const M5CollectivePlan moe_plan = plan_fused_ar(M5CollectiveOp::MoeRoutedNorm, R, Rk.stage);
      if (moe_plan.is_fused()) {
        kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
            st_peers, Rk.s_rank, Rk.s_world, moe_plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, st_stride, moe_plan.ctas_per_row,
            Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, D, Rk.stream);
        norm_fused = true;
      } else {
        kern::launch_m5_ll8_allreduce(st_peers, Rk.s_rank, Rk.s_world, st_host, Rk.d_ll8_epoch, sid, st_stride,
                                      Rk.d_ar_buf, static_cast<int64_t>(R) * (D_lat + D), Rk.stream, st_pm);
      }
    }
    if (!norm_fused) {
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
    }
    launch_linear(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D_lat, D, false, det_reduce);
  }
}


// ---- Upgrade 3: Shortcut-MoE Lookahead Overlap for S3 Offload ----
// On trunk MoE layers (`m.shortcut_moe && need_offload`), `d_x_sc` is already materialized BEFORE layer `l`'s
// GDP/MQA mixer starts. We enqueue router + topk + routed_down + async D2H BEFORE the mixer, then launch
// AVX2 INT8 CPU MoE concurrently with GPU GDP/MQA + Mixer AllReduce + WideRes + Shared Expert + VRAM hits!
void Mistral5Engine::Impl::cancel_sc_lookahead() noexcept {
  if (!sc_la.active) return;
  if (sc_la.cpu_kicked && sc_la.cpu_cp >= 0) {
    s3_cpu_runner.wait_no_throw();
  }
  if (sc_la.remote_kicked && remote_aux) {
    remote_aux->wait_no_throw();
  }
  sc_la.active = false;
  sc_la.cpu_kicked = false;
  sc_la.remote_kicked = false;
  sc_la.used_route_stream = false;
  sc_la.used_gpu_f16_z = false;
  sc_la.all_ranks_routed = false;
  sc_la.remote_2slice = false;
  sc_la.remote_z_f16_ok = false;
  sc_la.allow_promo = false;
  sc_la.layer_idx = -1;
  sc_la.all_r_end = 0;
  sc_la.cpu_cp = -1;
  sc_la.remote_rp = -1;
  sc_la.remote_slice_half = 0;
}


void Mistral5Engine::Impl::begin_sc_lookahead(int R, int layer_idx, int r_beg, int r_end) {
  if (pp_multi || !sc_lookahead_enabled || det_mode() || trace_on || prof_on || R <= 0) return;
  if (r_end < 0) r_end = tp_end();
  const int all_r_end = ep_aux ? ep_aux_end() : r_end;
  RankCtx& RL = ranks[static_cast<size_t>(r_beg)];
  const MoeLayerWeights& m0 = RL.layers[static_cast<size_t>(layer_idx)].moe;
  if (!m0.shortcut_moe) return;
  // Skip lookahead if this layer is 100% resident on all local ranks (takes pure GPU resident path).
  bool layer_all_res = true;
  bool layer_has_remote = false;
  for (int r = r_beg; r < all_r_end; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    if (m.has_remote) layer_has_remote = true;
    if (!m.is_all_resident() || K_top > Rk.max_cells_cap) {
      layer_all_res = false;
    }
  }
  if (layer_all_res) return;
  const bool has_remote = layer_has_remote && remote_aux_active && remote_aux && remote_aux->is_ready() &&
                          RL.d_remote_z_out != nullptr && RL.h_cpu_z_in != nullptr;
  const bool has_cpu_pool =
      (cpu_moe_enabled && cpu_moe != nullptr && RL.d_cpu_z_out != nullptr && RL.h_cpu_z_in != nullptr);
  const int hyb_min_r = s3_hybrid_min_r();
  const bool cpu_all_misses = has_cpu_pool && (R < hyb_min_r);
  const bool cpu_hybrid_prefill = has_cpu_pool && (R >= hyb_min_r) && (prefill_cpu_pct > 0);
  if (!(has_remote || cpu_all_misses || cpu_hybrid_prefill)) return;
  if (!RL.route_stream || !RL.sc_ready || !RL.d_q8_x_route) return;

  VX_CK(cudaSetDevice(RL.dev));
  const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
  const bool has_sc_lora = (m0.gate_inp.lora_slot >= 0 || m0.routed_down.lora_slot >= 0);
  const bool tp_route = m0.route_tp_sharded && (r_end - r_beg > 1);
  const bool use_route_stream = !tp_route && !has_sc_lora && ((R < 16) || (RL.route_cublas.usable && !det_mode()));
  // On 2-server All-VRAM prefill (R >= 32, !has_cpu_pool), convert z_in -> FP16 with overflow check on GPU
  // for 2x smaller PCIe D2H and ZERO CPU FP32->FP16 conversion!
  // Uses the session-cached `remote_aux->force_fp32_wire()` so GPU pre-conversion and EXEC wire flags never diverge.
  const bool use_gpu_f16_z = has_remote && !has_cpu_pool && (R >= 32) &&
                             !remote_aux->force_fp32_wire() && RL.d_z_in_f16 && RL.h_z_in_f16 &&
                             RL.d_z_in_f16_ovf && RL.h_z_in_f16_ovf;
  if (tp_route) {
    // Wave 6A Rank #3: TP-4 sharded SegRoute (gate_inp + routed_down) across all NVLink ranks + exact FP32 AllGather!
    // Materializes complete d_router_logits & d_z_in on EVERY rank so run_latent_moe skips redundant routed_down!
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& mr = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      enqueue_seg_route_shard_rank(Rk, mr, Rk.d_x_sc, R, false, Rk.stream, Rk.d_q8_x,
                                   (R >= 16) ? &Rk.cublas : nullptr);
    }
    allgather_seg_route(r_beg, r_end, R);
    VX_CK(cudaSetDevice(RL.dev));
    kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                bias_in_logits, weights_norm, routed_scale,
                                RL.d_top_ids, RL.d_top_w, RL.stream);
    if (use_gpu_f16_z) {
      VX_CK(cudaMemsetAsync(RL.d_z_in_f16_ovf, 0, sizeof(uint32_t), RL.stream));
      kern::launch_m5_f32_to_f16_checked(RL.d_z_in, RL.d_z_in_f16, RL.d_z_in_f16_ovf,
                                         static_cast<int64_t>(R) * D_lat, RL.stream);
    }
    VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
  } else if (use_route_stream) {
    // Decode/Verify (R < 16, pure GEMV) AND Prefill (R >= 16, dedicated RL.route_cublas):
    // runs gate_inp + router_topk + routed_down (+ f16 cast) on RL.route_stream in parallel with GDP/MQA mixer!
    kern::CublasCtx* route_cb = (R >= 16 && RL.route_cublas.usable) ? &RL.route_cublas : nullptr;
    VX_CK(cudaEventRecord(RL.sc_ready, RL.stream));
    VX_CK(cudaStreamWaitEvent(RL.route_stream, RL.sc_ready, 0));
    kern::launch_m5_linear(route_cb, m0.gate_inp.type, m0.gate_inp.ptr, RL.d_x_sc, RL.d_router_logits,
                           R, E, D, D, E, false, false, false, RL.d_q8_x_route, RL.route_stream);
    kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                bias_in_logits, weights_norm, routed_scale,
                                RL.d_top_ids, RL.d_top_w, RL.route_stream);
    kern::launch_m5_linear(route_cb, m0.routed_down.type, m0.routed_down.ptr, RL.d_x_sc, RL.d_z_in,
                           R, D_lat, D, D, D_lat, false, false, false, RL.d_q8_x_route, RL.route_stream);
    if (use_gpu_f16_z) {
      VX_CK(cudaMemsetAsync(RL.d_z_in_f16_ovf, 0, sizeof(uint32_t), RL.route_stream));
      kern::launch_m5_f32_to_f16_checked(RL.d_z_in, RL.d_z_in_f16, RL.d_z_in_f16_ovf,
                                         static_cast<int64_t>(R) * D_lat, RL.route_stream);
    }
    VX_CK(cudaEventRecord(RL.router_ready, RL.route_stream));
  } else {
    // Prefill (R >= 16) or LoRA on router/routed_down: run at head of RL.stream before mixer (zero cuBLAS/d_lora_tmp race!),
    // immediately kicking D2H onto RL.copy_stream while GPU runs the entire GDP/MQA mixer!
    launch_linear(RL, m0.gate_inp, RL.d_x_sc, RL.d_router_logits, R, D, E, false, false, false);
    kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                bias_in_logits, weights_norm, routed_scale,
                                RL.d_top_ids, RL.d_top_w, RL.stream);
    launch_linear(RL, m0.routed_down, RL.d_x_sc, RL.d_z_in, R, D, D_lat, false, false);
    if (use_gpu_f16_z) {
      VX_CK(cudaMemsetAsync(RL.d_z_in_f16_ovf, 0, sizeof(uint32_t), RL.stream));
      kern::launch_m5_f32_to_f16_checked(RL.d_z_in, RL.d_z_in_f16, RL.d_z_in_f16_ovf,
                                         static_cast<int64_t>(R) * D_lat, RL.stream);
    }
    VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
  }
  VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
  VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, RL.copy_stream));
  VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                        cudaMemcpyDeviceToHost, RL.copy_stream));
  if (use_gpu_f16_z) {
    VX_CK(cudaMemcpyAsync(RL.h_z_in_f16, RL.d_z_in_f16,
                          static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(__half),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
    VX_CK(cudaMemcpyAsync(RL.h_z_in_f16_ovf, RL.d_z_in_f16_ovf, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
  } else {
    VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes, cudaMemcpyDeviceToHost, RL.copy_stream));
  }
  VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));

  sc_la.active = true;
  sc_la.cpu_kicked = false;
  sc_la.remote_kicked = false;
  sc_la.used_route_stream = use_route_stream;
  sc_la.used_gpu_f16_z = use_gpu_f16_z;
  sc_la.all_ranks_routed = tp_route;
  sc_la.remote_2slice = false;
  sc_la.remote_z_f16_ok = false;
  sc_la.allow_promo = dynamic_cache_enabled && (R < kS3PromoMaxR);
  sc_la.layer_idx = layer_idx;
  sc_la.r_beg = r_beg;
  sc_la.r_end = r_end;
  sc_la.all_r_end = all_r_end;
  sc_la.R = R;
  sc_la.cpu_cp = -1;
  sc_la.remote_rp = -1;
  sc_la.remote_slice_half = 0;
}


void Mistral5Engine::Impl::kick_sc_lookahead_cpu_moe() {
  if (!sc_la.active || sc_la.cpu_kicked) return;
  const int R = sc_la.R;
  const int layer_idx = sc_la.layer_idx;
  const int r_beg = sc_la.r_beg;
  const int r_end = sc_la.r_end;
  const int all_r_end = (sc_la.all_r_end > r_end) ? sc_la.all_r_end : r_end;
  const bool allow_promo = sc_la.allow_promo;
  RankCtx& RL = ranks[static_cast<size_t>(r_beg)];

  VX_CK(cudaSetDevice(RL.dev));
  const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  VX_CK(cudaEventSynchronize(RL.d2h_ready));
  if (vx_profile_on && vxp.in_step) {
    vxp.cur_host_sync_us +=
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
  }

  const int32_t* top_ids = RL.h_top_ids;
  const float* top_w = RL.h_top_w;
  const int n_tot_cells = R * K_top;
  s3_e_cnt.assign(static_cast<size_t>(E), 0);
  for (int i = 0; i < n_tot_cells; ++i) {
    const int32_t e = top_ids[i];
    if (e >= 0 && e < E) ++s3_e_cnt[static_cast<size_t>(e)];
  }
  s3_e_off.resize(static_cast<size_t>(E + 1));
  s3_e_off[0] = 0;
  for (int e = 0; e < E; ++e) {
    s3_e_off[static_cast<size_t>(e + 1)] = s3_e_off[static_cast<size_t>(e)] + s3_e_cnt[static_cast<size_t>(e)];
  }
  s3_cur_pos = s3_e_off;
  s3_all_row.resize(static_cast<size_t>(n_tot_cells));
  s3_all_w.resize(static_cast<size_t>(n_tot_cells));
  for (int row = 0; row < R; ++row) {
    for (int k = 0; k < K_top; ++k) {
      const int idx = row * K_top + k;
      const int32_t e = top_ids[idx];
      if (e >= 0 && e < E) {
        const int32_t p = s3_cur_pos[static_cast<size_t>(e)]++;
        s3_all_row[static_cast<size_t>(p)] = row;
        s3_all_w[static_cast<size_t>(p)] = top_w[idx];
      }
    }
  }

  for (int r = r_beg; r < all_r_end; ++r) {
    reap_rank_promo(ranks[static_cast<size_t>(r)], !allow_promo);
    sc_la.rank_res_les[r].clear();
    sc_la.gpu_off_les[r].clear();
    s3_rank_off_les[r].clear();
    sc_la.promo_cand_le[r] = -1;
    sc_la.promo_vic_slot[r] = -1;
    sc_la.promo_vic_cls[r] = -1;
  }

  auto& rank_off_les = s3_rank_off_les;
  s3_remote_groups.clear();
  s3_remote_rows.clear();
  s3_remote_w.clear();
  for (int r = r_beg; r < all_r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool has_cache = !m.vram_slot.empty();
    if (has_cache) {
      ++m.cache_tick;
      if (allow_promo && (m.cache_tick & 4095u) == 0u) {
        for (int le = 0; le < m.E_l; ++le) m.exp_hits[static_cast<size_t>(le)] >>= 1;
      }
    }
    if (allow_promo && has_cache) s3_active_le.assign(static_cast<size_t>(m.E_l), 0u);

    for (int le = 0; le < m.E_l; ++le) {
      const int ge = m.e0 + le;
      const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
      if (cnt == 0) continue;
      if (m.exp_ff_loc(le) <= 0) continue;
      if (has_cache) {
        m.exp_hits[static_cast<size_t>(le)] += 1u;
        m.exp_last_used[static_cast<size_t>(le)] = m.cache_tick;
        if (allow_promo) s3_active_le[static_cast<size_t>(le)] = 1u;
      }
      if (m.dev_up(le) != nullptr) {
        s3_cache_hits += static_cast<uint64_t>(cnt);
        sc_la.rank_res_les[r].push_back(le);
      } else if (m.is_remote(le)) {
        s3_cache_hits += static_cast<uint64_t>(cnt);
        const int b = s3_e_off[static_cast<size_t>(ge)];
        const int32_t c_off = static_cast<int32_t>(s3_remote_rows.size());
        for (int i = 0; i < cnt; ++i) {
          s3_remote_rows.push_back(s3_all_row[static_cast<size_t>(b + i)]);
          s3_remote_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
        }
        s3_remote_groups.push_back({ge, c_off, cnt, 0});
      } else {
        s3_cache_misses += static_cast<uint64_t>(cnt);
        rank_off_les[r].push_back(le);
      }
    }

    if (allow_promo && has_cache && !Rk.promo_inflight && !rank_off_les[r].empty()) {
      if (m.is_ragged) {
        if (!m.dyn_classes.empty()) {
          int best_le = -1, best_cls = -1, best_cnt = 0;
          uint32_t best_hits = 0;
          double best_score = -1.0;
          for (int le : rank_off_les[r]) {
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
              sc_la.promo_cand_le[r] = best_le;
              sc_la.promo_vic_slot[r] = vic_slot;
              sc_la.promo_vic_cls[r] = best_cls;
            }
          }
        }
      } else if (m.n_res > 0) {
        int best_le = -1, best_cnt = 0;
        uint32_t best_hits = 0;
        for (int le : rank_off_les[r]) {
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
          sc_la.promo_cand_le[r] = best_le;
          sc_la.promo_vic_slot[r] = vic_slot;
          sc_la.promo_vic_cls[r] = -1;
        }
      }
    }
  }

  const bool has_cpu_pool =
      (cpu_moe_enabled && cpu_moe != nullptr && RL.d_cpu_z_out != nullptr && RL.h_cpu_z_in != nullptr);

  // Immediately kick async 40GbE/RoCEv2 RemoteAux RPC BEFORE mixer AllReduce + Shared Expert + Local VRAM experts!
  if (!s3_remote_groups.empty()) {
    if (!remote_aux_active || !remote_aux || !remote_aux->is_ready()) {
      const std::string detail = (remote_aux && !remote_aux->last_error().empty()) ? remote_aux->last_error() : "disconnected";
      fail_device(-1, "mistral5: remote-aux session unavailable during lookahead at layer {}: {}", layer_idx, detail);
    }
    const uint16_t* z_f16_ptr = nullptr;
    if (sc_la.used_gpu_f16_z) {
      if (*RL.h_z_in_f16_ovf == 0u) {
        z_f16_ptr = RL.h_z_in_f16;
      } else {
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaMemcpy(RL.h_cpu_z_in, RL.d_z_in,
                         static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float),
                         cudaMemcpyDeviceToHost));
      }
    }
    // Wave 6B Rank #8: Async 2-Slice RemoteAux pipelining for large prefill chunks (R >= 768, e.g. 1024 -> 2x512).
    const bool do_2slice = prefill_2slice_enabled && remote_all_vram_2server && !has_cpu_pool && (R >= 768);
    if (do_2slice) {
      const int half = R / 2;
      sc_la.s3_remote_groups_s0.clear();
      sc_la.s3_remote_rows_s0.clear();
      sc_la.s3_remote_w_s0.clear();
      sc_la.s3_remote_groups_s1.clear();
      sc_la.s3_remote_rows_s1.clear();
      sc_la.s3_remote_w_s1.clear();
      for (const auto& gd : s3_remote_groups) {
        const int32_t off0 = static_cast<int32_t>(sc_la.s3_remote_rows_s0.size());
        const int32_t off1 = static_cast<int32_t>(sc_la.s3_remote_rows_s1.size());
        int cnt0 = 0, cnt1 = 0;
        for (int i = 0; i < gd.n_cells; ++i) {
          const int32_t rw = s3_remote_rows[static_cast<size_t>(gd.cell_off + i)];
          const float ww = s3_remote_w[static_cast<size_t>(gd.cell_off + i)];
          if (rw < half) {
            sc_la.s3_remote_rows_s0.push_back(rw);
            sc_la.s3_remote_w_s0.push_back(ww);
            ++cnt0;
          } else {
            sc_la.s3_remote_rows_s1.push_back(rw - half);
            sc_la.s3_remote_w_s1.push_back(ww);
            ++cnt1;
          }
        }
        if (cnt0 > 0) sc_la.s3_remote_groups_s0.push_back({gd.expert, off0, cnt0, 0});
        if (cnt1 > 0) sc_la.s3_remote_groups_s1.push_back({gd.expert, off1, cnt1, 0});
      }
      sc_la.remote_2slice = true;
      sc_la.remote_slice_half = half;
      sc_la.remote_z_f16_ok = (z_f16_ptr != nullptr);
      if (!sc_la.s3_remote_groups_s0.empty()) {
        const int rp = RL.remote_out_parity;
        RL.remote_out_parity ^= 1;
        if (RL.remote_h2d_inflight[rp]) {
          VX_CK(cudaSetDevice(RL.dev));
          const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          VX_CK(cudaEventSynchronize(RL.remote_h2d_done[rp]));
          if (vx_profile_on && vxp.in_step) {
            vxp.cur_host_sync_us +=
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
          }
          RL.remote_h2d_inflight[rp] = false;
        }
        const bool use_pf_f16 = vtq_prefill_f16 && (half >= 64);
        sc_la.remote_rp = rp;
        sc_la.remote_kicked = true;
        remote_aux->dispatch_async(layer_idx, half, D_lat, RL.h_cpu_z_in,
                                   sc_la.s3_remote_groups_s0.data(), static_cast<int>(sc_la.s3_remote_groups_s0.size()),
                                   sc_la.s3_remote_rows_s0.data(), sc_la.s3_remote_w_s0.data(),
                                   static_cast<int>(sc_la.s3_remote_rows_s0.size()),
                                   /*exact_mode=*/false, /*det_reduce=*/false, use_pf_f16,
                                   RL.h_remote_z_out[rp], z_f16_ptr);
      }
    } else {
      const int rp = RL.remote_out_parity;
      RL.remote_out_parity ^= 1;
      if (RL.remote_h2d_inflight[rp]) {
        VX_CK(cudaSetDevice(RL.dev));
        const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        VX_CK(cudaEventSynchronize(RL.remote_h2d_done[rp]));
        if (vx_profile_on && vxp.in_step) {
          vxp.cur_host_sync_us +=
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
        }
        RL.remote_h2d_inflight[rp] = false;
      }
      const bool use_pf_f16 = vtq_prefill_f16 && (R >= 64);
      sc_la.remote_rp = rp;
      sc_la.remote_kicked = true;
      remote_aux->dispatch_async(layer_idx, R, D_lat, RL.h_cpu_z_in,
                                 s3_remote_groups.data(), static_cast<int>(s3_remote_groups.size()),
                                 s3_remote_rows.data(), s3_remote_w.data(), static_cast<int>(s3_remote_rows.size()),
                                 /*exact_mode=*/false, /*det_reduce=*/false, use_pf_f16,
                                 RL.h_remote_z_out[rp], z_f16_ptr);
    }
  }

  s3_cpu_tasks.clear();
  if (!has_cpu_pool) {
    for (int r = r_beg; r < all_r_end; ++r) {
      sc_la.gpu_off_les[r] = std::move(rank_off_les[r]);
    }
  } else if (R < s3_hybrid_min_r()) {
    for (int r = r_beg; r < all_r_end; ++r) {
      const MoeLayerWeights& m = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
      for (int le : rank_off_les[r]) {
        const int ge = m.e0 + le;
        const int b = s3_e_off[static_cast<size_t>(ge)];
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        const int ffe = m.exp_ff_loc(le);
        s3_cpu_tasks.push_back({m.host_up_raw(le), m.host_down_raw(le), m.vtype_up, m.vtype_down, b, b + cnt, ffe, m.w_dn_neuron_major, m.exp_numa_loc(le)});
        st.expert_misses += 1;
        st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
      }
    }
  } else {
    struct MissItem {
      int r, le, ge, cnt, ff, blks;
      int64_t work;
    };
    std::vector<MissItem> all_miss;
    int64_t tot_blks = 0;
    for (int r = r_beg; r < all_r_end; ++r) {
      const MoeLayerWeights& m = ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
      for (int le : rank_off_les[r]) {
        const int ge = m.e0 + le;
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        const int ffe = m.exp_ff_loc(le);
        const int blks = ffe >> 7;
        all_miss.push_back({r, le, ge, cnt, ffe, blks, static_cast<int64_t>(cnt) * blks});
        tot_blks += blks;
      }
    }
    std::sort(all_miss.begin(), all_miss.end(), [](const MissItem& a, const MissItem& b) {
      if (a.cnt != b.cnt) return a.cnt < b.cnt;
      if (a.ff != b.ff) return a.ff < b.ff;
      return a.ge < b.ge;
    });
    const int n_miss = static_cast<int>(all_miss.size());
    const int sw = r_end - r_beg;
    const double cpu_scale =
        std::clamp(static_cast<double>(cpu_moe ? cpu_moe->num_threads() : 0) / 60.0, 0.25, 1.0);
    const int cpu_thr = cpu_moe ? cpu_moe->num_threads() : 0;
    const bool dual_numa = (cpu_moe && cpu_moe->numa_nodes().size() >= 2);
    const int auto_base_pct = (sw <= 1) ? 74 : ((cpu_thr >= 48) ? 80 : (dual_numa ? 78 : ((R < 64) ? 72 : 60)));
    const int eff_cpu_pct = prefill_cpu_pct_explicit
                                ? prefill_cpu_pct
                                : std::clamp(static_cast<int>(std::lround(auto_base_pct * cpu_scale)), 0, 100);
    const double base_cells = std::max((sw <= 1) ? 10500.0 : ((cpu_thr >= 48) ? 11000.0 : 7500.0), static_cast<double>(R) * (dual_numa ? 32.0 : 12.0));
    const int eff_max_cells =
        prefill_cpu_max_cells_explicit
            ? prefill_cpu_max_cells
            : std::max(1, static_cast<int>(std::lround(base_cells * cpu_scale)));
    const int64_t target_cpu_blks = (tot_blks * eff_cpu_pct + 50) / 100;
    const int64_t max_blk_cells = static_cast<int64_t>(eff_max_cells) * 32LL;
    int n_cpu = 0;
    int64_t acc_blks = 0;
    int64_t acc_work = 0;
    while (n_cpu < n_miss) {
      const auto& it = all_miss[static_cast<size_t>(n_cpu)];
      if (acc_blks >= target_cpu_blks && target_cpu_blks < tot_blks) break;
      if (!(prefill_cpu_pct_explicit && !prefill_cpu_max_cells_explicit)) {
        if (eff_max_cells <= 0) break;
        if (acc_work > 0 && acc_work + it.work > max_blk_cells) break;
      }
      acc_blks += it.blks;
      acc_work += it.work;
      ++n_cpu;
    }
    for (int i = 0; i < n_cpu; ++i) {
      const auto& it = all_miss[static_cast<size_t>(i)];
      const MoeLayerWeights& m = ranks[static_cast<size_t>(it.r)].layers[static_cast<size_t>(layer_idx)].moe;
      const int b = s3_e_off[static_cast<size_t>(it.ge)];
      s3_cpu_tasks.push_back({m.host_up_raw(it.le), m.host_down_raw(it.le), m.vtype_up, m.vtype_down, b, b + it.cnt, it.ff, m.w_dn_neuron_major, m.exp_numa_loc(it.le)});
      st.expert_misses += 1;
      st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(it.le));
    }
    std::vector<MissItem> gpu_items(all_miss.begin() + n_cpu, all_miss.end());
    std::sort(gpu_items.begin(), gpu_items.end(), [](const MissItem& a, const MissItem& b) {
      if (a.work != b.work) return a.work > b.work;
      return a.ge < b.ge;
    });
    for (const auto& it : gpu_items) {
      sc_la.gpu_off_les[it.r].push_back(it.le);
    }
  }

  if (!s3_cpu_tasks.empty()) {
    const int cp = RL.cpu_out_parity;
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
    cj.exp_ff = 0;  // per-task ragged exp_ff supplied in every CpuMoeTask!
    cj.clamp_c = clamp_c;
    cj.use_i8 = cpu_moe_i8 && !cfg.exact_mode;
    cj.det_reduce = false;
    cj.z_out = RL.h_cpu_z_out[cp];
    sc_la.cpu_cp = cp;
    s3_cpu_runner.submit(cj);
  }
  sc_la.cpu_kicked = true;
}


bool Mistral5Engine::Impl::try_run_resident_moe_cublas_prefill(int R, int layer_idx, int r_beg, int r_end, int stage_id) {
  // Tri-state VX_M5_RES_CUBLAS: 0=off, 1=force on, unset/auto=use cuBLAS only when avg cells/expert is high
  // enough to amortize FP16 HBM weight dequant + host sync (for VTQ-NM with avg_nc < 48, fused HMMA is 1.3-2.5x
  // faster and saves ~70 MiB/GPU by skipping d_exp_h_rot_f16!).
  static const int kResCublasMode = []() -> int {
    const char* e = std::getenv("VX_M5_RES_CUBLAS");
    if (!e || !*e) return -1;  // auto
    if (e[0] == '0' && e[1] == '\0') return 0;
    if (e[0] == '1' && e[1] == '\0') return 1;
    return -1;
  }();
  static const int kResCublasMinNc = []() -> int {
    const char* e = std::getenv("VX_M5_RES_CUBLAS_MIN_NC");
    if (e && *e) return std::max(0, std::atoi(e));
    return 8;
  }();
  static const bool kResCublasBatched = []() -> bool {
    const char* e = std::getenv("VX_M5_RES_CUBLAS_BATCHED");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  if (kResCublasMode == 0 || cfg.exact_mode || cfg.reproducible || !vtq_prefill_f16 || R < 256) return false;
  if (kResCublasMode < 0) {
    const MoeLayerWeights& m0 = ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(layer_idx)].moe;
    if (m0.w_dn_neuron_major && static_cast<int64_t>(R) * static_cast<int64_t>(K_top) < static_cast<int64_t>(E) * 48LL) {
      return false;
    }
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    // Resident cuBLAS prefill runs one bucket (<=8 experts, capped by scratch_f32_elems) or one expert
    // (nc <= R) at a time reusing d_exp_h from offset 0 — never all R*K_top cells simultaneously!
    const size_t need_f32_h =
        static_cast<size_t>(R) * static_cast<size_t>(std::max(1, Rk.max_exp_ff)) * sizeof(float);
    if (!Rk.cublas.usable || m.layer_max_ff <= 0 || R * K_top > Rk.bucket_cells_cap ||
        R > Rk.max_cells_cap || Rk.exp_h_bytes < need_f32_h ||
        !Rk.d_cold_starts || !Rk.h_exp_counts[0] || !Rk.copy_stream) {
      return false;
    }
    if (!ensure_vtq_f16_scratch(Rk, /*need_h_rot=*/!m.w_dn_neuron_major)) return false;
  }

  const bool res_tp_route =
      (r_end - r_beg > 1) && ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(layer_idx)].moe.route_tp_sharded;

  // 1. Router + routed_down ONCE for all R rows (zero 3-way row_step slicing!).
  if (res_tp_route) {
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const float* x_sc = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
      enqueue_seg_route_shard_rank(Rk, m, x_sc, R, false, Rk.stream, Rk.d_q8_x, &Rk.cublas);
      if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_route);
    }
    allgather_seg_route(r_beg, r_end, R, stage_id);
  }

  // 2. Bucket ALL R rows + FP16 rotate z_in ONCE, kick async 650-byte D2H on copy_stream,
  //    and immediately overlap Shared Expert on Rk.stream (zero GPU idle bubble!).
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const float* x_sc = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
    if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
    if (!res_tp_route) {
      launch_linear(Rk, m.gate_inp, x_sc, Rk.d_router_logits, R, D, E, false, false, false);
    }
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
        m.is_ragged ? Rk.d_exp_cell_nb : nullptr);
    if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_route);

    VX_CK(cudaEventRecord(Rk.router_ready, Rk.stream));
    VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.router_ready, 0));
    VX_CK(cudaMemcpyAsync(Rk.h_exp_counts[0], Rk.d_exp_counts, 2 * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.copy_stream));
    VX_CK(cudaMemcpyAsync(Rk.h_exp_starts[0], Rk.d_exp_starts, static_cast<size_t>(m.E_l + 1) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, Rk.copy_stream));
    VX_CK(cudaMemcpyAsync(Rk.h_exp_ptrs_up[0], Rk.d_exp_ptrs_up, static_cast<size_t>(m.E_l) * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost, Rk.copy_stream));
    VX_CK(cudaMemcpyAsync(Rk.h_exp_ptrs_down[0], Rk.d_exp_ptrs_down, static_cast<size_t>(m.E_l) * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost, Rk.copy_stream));
    if (m.is_ragged) {
      VX_CK(cudaMemcpyAsync(Rk.h_exp_ff_active[0], Rk.d_exp_ff_active, static_cast<size_t>(m.E_l) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, Rk.copy_stream));
    }
    VX_CK(cudaEventRecord(Rk.d2h_ready, Rk.copy_stream));

    if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
    launch_linear(Rk, m.sh_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.SF_l, false, false);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    launch_linear(Rk, m.sh_down, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat, R, Rk.SF_l, D, false, false);
    if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_shared);

    if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
    if (!res_tp_route) {
      launch_linear(Rk, m.routed_down, x_sc, Rk.d_z_in, R, D, D_lat, false, false);
    }
    kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, R, D_lat, false, 0.0f, Rk.stream);
    if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
  }

  // 3. Reap tiny 650-byte D2H (already finished behind Shared Expert!).
  int ng_rank[kMaxWorld] = {};
  int max_ng = 0;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaEventSynchronize(Rk.d2h_ready));
    ng_rank[r] = std::clamp(Rk.h_exp_counts[0][0], 0, m.E_l);
    max_ng = std::max(max_ng, ng_rank[r]);
  }

  // 4. Sorted-Bucket StridedBatched Volta Tensor Core cuBLAS across all ranks (up to 8 experts/launch -> 8x fewer launches!)
  struct ExpJob {
    int k = 0;
    int ff_e = 0;
    int c_off = 0;
    int nc = 0;
    uint64_t w_up = 0;
    uint64_t w_dn = 0;
  };
  struct ExpBucket {
    int ff_e = 0;
    int n_pad = 0;
    int g_cnt = 0;
    kern::M5VtqCublasBatchItem items[8] = {};
    int ks[8] = {};
  };
  std::vector<ExpBucket> rank_buckets[kMaxWorld];
  std::vector<ExpJob> rank_fallback[kMaxWorld];
  size_t max_nb = 0;
  size_t max_nf = 0;

  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const int eff_max_ff = (Rk.max_exp_ff > 0) ? Rk.max_exp_ff : exp_ff;
    const size_t scratch_f32_elems = static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(eff_max_ff);
    std::vector<ExpJob> jobs;
    jobs.reserve(static_cast<size_t>(ng_rank[r]));
    for (int k = 0; k < ng_rank[r]; ++k) {
      const int c_off = Rk.h_exp_starts[0][k];
      const int nc = Rk.h_exp_starts[0][k + 1] - c_off;
      const int ff_e = m.is_ragged ? Rk.h_exp_ff_active[0][k] : m.layer_max_ff;
      if (nc <= 0 || ff_e <= 0) continue;
      jobs.push_back({k, ff_e, c_off, nc, Rk.h_exp_ptrs_up[0][k], Rk.h_exp_ptrs_down[0][k]});
    }
    if (kResCublasBatched && !jobs.empty()) {
      std::sort(jobs.begin(), jobs.end(), [](const ExpJob& a, const ExpJob& b) {
        if (a.ff_e != b.ff_e) return a.ff_e < b.ff_e;
        return a.nc < b.nc;
      });
      size_t idx = 0;
      while (idx < jobs.size()) {
        const ExpJob& j0 = jobs[idx];
        if (j0.nc < kResCublasMinNc || (j0.ff_e & 127) != 0 || (D_lat & 127) != 0) {
          rank_fallback[r].push_back(j0);
          ++idx;
          continue;
        }
        const int min_ff = j0.ff_e;
        const int min_nc = j0.nc;
        const size_t w0_per_exp = static_cast<size_t>(min_ff) * static_cast<size_t>(D_lat);
        const int max_g0 = static_cast<int>(std::min<size_t>(8ULL, (32ULL << 20) / std::max<size_t>(1ULL, w0_per_exp)));
        if (max_g0 < 2 ||
            static_cast<size_t>(min_nc) * static_cast<size_t>(std::max(min_ff, D_lat)) > scratch_f32_elems) {
          rank_fallback[r].push_back(j0);
          ++idx;
          continue;
        }
        ExpBucket b{};
        b.ff_e = min_ff;
        while (idx < jobs.size() && b.g_cnt < 8) {
          const ExpJob& jc = jobs[idx];
          if ((jc.ff_e & 127) != 0) break;
          if (!m.w_dn_neuron_major && jc.ff_e != min_ff) break;
          if (m.w_dn_neuron_major && jc.ff_e > (min_ff * 5) / 4) break;
          const int next_ff = std::max(b.ff_e, jc.ff_e);
          const int next_npad = std::max(b.n_pad, jc.nc);
          if (b.g_cnt >= 2 && next_npad > min_nc * 2) break;
          if (static_cast<size_t>(b.g_cnt + 1) * static_cast<size_t>(next_ff) * static_cast<size_t>(D_lat) >
              (32ULL << 20)) {
            break;
          }
          const int next_dim = std::max(next_ff, D_lat);
          if (static_cast<size_t>(b.g_cnt + 1) * static_cast<size_t>(next_npad) * static_cast<size_t>(next_dim) >
              scratch_f32_elems) {
            break;
          }
          b.items[b.g_cnt] = {jc.w_up, jc.w_dn, jc.c_off, jc.nc, jc.ff_e};
          b.ks[b.g_cnt] = jc.k;
          b.n_pad = next_npad;
          b.ff_e = next_ff;
          ++b.g_cnt;
          ++idx;
        }
        if (b.g_cnt >= 2) {
          rank_buckets[r].push_back(b);
        } else {
          rank_fallback[r].push_back(j0);
        }
      }
    } else {
      rank_fallback[r] = std::move(jobs);
    }
    max_nb = std::max(max_nb, rank_buckets[r].size());
    max_nf = std::max(max_nf, rank_fallback[r].size());
  }

  if (!pp_multi && prof_on) {
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(s1_beg())].dev));
    prof_begin();
  }
  for (size_t bi = 0; bi < max_nb; ++bi) {
    for (int r = r_beg; r < r_end; ++r) {
      if (bi >= rank_buckets[r].size()) continue;
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const ExpBucket& b = rank_buckets[r][bi];
      VX_CK(cudaSetDevice(Rk.dev));
      if (!kern::launch_m5_moe_vtq_cublas_batched_up_down_f16(
              &Rk.cublas, m.vtype_up, m.vtype_down, m.w_dn_neuron_major,
              b.items, b.g_cnt, b.n_pad, b.ff_e, D_lat, clamp_c,
              Rk.d_z_rot_f16, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
              Rk.d_exp_h, Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream)) {
        for (int g = 0; g < b.g_cnt; ++g) {
          const int ffg = (b.items[g].ff_e > 0) ? b.items[g].ff_e : b.ff_e;
          rank_fallback[r].push_back({b.ks[g], ffg, b.items[g].c_off, b.items[g].nc,
                                      b.items[g].w_up, b.items[g].w_dn});
        }
        max_nf = std::max(max_nf, rank_fallback[r].size());
      }
    }
  }
  for (size_t fi = 0; fi < max_nf; ++fi) {
    for (int r = r_beg; r < r_end; ++r) {
      if (fi >= rank_fallback[r].size()) continue;
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const ExpJob& jb = rank_fallback[r][fi];
      const int k = jb.k;
      const int c_off = jb.c_off;
      const int nc = jb.nc;
      const int ff_e = jb.ff_e;
      VX_CK(cudaSetDevice(Rk.dev));

      const auto* w_up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_up));
      const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_dn));
      bool handled = false;
      if (nc >= kResCublasMinNc &&
          kern::launch_m5_moe_vtq_cublas_up_f16(&Rk.cublas, m.vtype_up, w_up, ff_e, D_lat,
                                                Rk.d_z_rot_f16, Rk.d_exp_cell_row + c_off, nc,
                                                Rk.d_exp_h, ff_e, Rk.stream)) {
        if (m.w_dn_neuron_major) {
          int done_cells = 0;
          if (!kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                  &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat, Rk.d_exp_h, ff_e, clamp_c,
                  Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off, nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
            if (done_cells < nc) {
              kern::launch_m5_set_i32_pair(Rk.d_cold_starts + 2 * k, done_cells, nc, Rk.stream);
              kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, ff_e, D_lat, clamp_c, true,
                                              Rk.d_exp_ptrs_down + k, Rk.d_cold_starts + 2 * k,
                                              Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                              Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false, nullptr);
            }
          }
          handled = true;
        } else {
          kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, nc, ff_e, true, clamp_c, Rk.stream);
          int done_cells = 0;
          if (!kern::launch_m5_moe_vtq_cublas_down_f16(
                  &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat, Rk.d_exp_h_rot_f16, ff_e,
                  Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off, nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
            if (done_cells < nc) {
              kern::launch_m5_set_i32_pair(Rk.d_cold_starts + 2 * k, done_cells, nc, Rk.stream);
              kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, ff_e, D_lat, true,
                                               Rk.d_exp_ptrs_down + k, Rk.d_cold_starts + 2 * k,
                                               Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                               Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, nullptr);
            }
          }
          handled = true;
        }
      }

      if (!handled) {
        kern::launch_m5_set_i32_pair(Rk.d_cold_starts + 2 * k, 0, nc, Rk.stream);
        if (m.w_dn_neuron_major) {
          kern::launch_m5_moe_vtq_up_f16(m.vtype_up, 1, D_lat, ff_e,
                                         Rk.d_exp_ptrs_up + k, Rk.d_cold_starts + 2 * k, Rk.d_exp_cell_row + c_off,
                                         Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr, nullptr);
          kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, ff_e, D_lat, clamp_c, true,
                                          Rk.d_exp_ptrs_down + k, Rk.d_cold_starts + 2 * k,
                                          Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                          Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false, nullptr);
        } else if ((ff_e & 127) == 0 && (D_lat & 127) == 0 && kern::m5_vtq_bm64_enabled()) {
          kern::launch_m5_moe_vtq_up_f16_relu2_rot(m.vtype_up, 1, D_lat, ff_e, clamp_c,
                                                   Rk.d_exp_ptrs_up + k, Rk.d_cold_starts + 2 * k,
                                                   Rk.d_exp_cell_row + c_off, Rk.d_z_rot_f16,
                                                   Rk.d_exp_h_rot_f16, Rk.stream, nullptr);
          kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, ff_e, D_lat, true,
                                           Rk.d_exp_ptrs_down + k, Rk.d_cold_starts + 2 * k,
                                           Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                           Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, nullptr);
        } else {
          kern::launch_m5_moe_vtq_up_f16(m.vtype_up, 1, D_lat, ff_e,
                                         Rk.d_exp_ptrs_up + k, Rk.d_cold_starts + 2 * k, Rk.d_exp_cell_row + c_off,
                                         Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr, nullptr);
          kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, nc, ff_e, true, clamp_c, Rk.stream);
          kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, ff_e, D_lat, true,
                                           Rk.d_exp_ptrs_down + k, Rk.d_cold_starts + 2 * k,
                                           Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                           Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, nullptr);
        }
      }
    }
  }
  if (!pp_multi && prof_on) {
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(s1_beg())].dev));
    prof_end(prof.moe_vtq);
  }
  return true;
}

// ---- Shared Latent Shortcut MoE (used by both trunk MoE layers and MTP blk.0!) ----
// Produces d_u_routed [R, D] and u_shared at d_ar_buf + R * D_lat [R, D] on all ranks in [r_beg, r_end).
void Mistral5Engine::Impl::run_latent_moe(int R, int layer_idx, bool is_mtp, int r_beg, int r_end, int stage_id,
                                          bool sp_pf) {
  if (r_end < 0) r_end = tp_end();
  const bool det_reduce = cfg.exact_mode || cfg.reproducible;
  const bool use_ep_aux = (ep_aux && !is_mtp);
  // Fast Path: 100% GPU-side resident MoE (ZERO host sync, ZERO heap allocs, ZERO H2D copies!)
  bool layer_all_res = true;
  for (int r = r_beg; r < r_end; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool fits_cells = det_reduce ? (K_top <= Rk.det_cells_cap) : (K_top <= Rk.max_cells_cap);
    if (!m.is_all_resident() || !fits_cells) {
      layer_all_res = false;
      break;
    }
  }
  if (layer_all_res && use_ep_aux) {
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      const RankCtx& RA = ranks[static_cast<size_t>(ar)];
      const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
      const bool fits_aux = det_reduce ? (K_top <= RA.det_cells_cap) : (K_top <= RA.max_cells_cap);
      if (!m_aux.is_all_resident() || !fits_aux) {
        layer_all_res = false;
        break;
      }
    }
  }
  if (layer_all_res) {
    if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      stages[static_cast<size_t>(stage_id)]->expert_cells.fetch_add(
          static_cast<uint64_t>(R) * static_cast<uint64_t>(K_top), std::memory_order_relaxed);
    } else {
      st.expert_cells += static_cast<uint64_t>(R) * K_top;
    }
    if (!pp_multi && !is_mtp && vx_profile_on && vxp.in_step) {
      vxp_rec_beg(layer_idx, VxpGpuSlot::LocalMoE);
    }
    if (use_ep_aux) {
      // Async Parallel Prefill / Exact / Reproducible Path for Asymmetric TP(N)-NVLink + EP(N+K)-Asym:
      // Each NVLink owner rank (e.g. R0->Aux0, R1->Aux1 on 4+2) computes router + routed_down + z_act FIRST,
      // dispatches async P2P/pinned copy in parallel on its copy_stream, and overlaps all K PCIe aux GPUs
      // 100% behind Nx NVLink Shared+Local MoE!
      int min_det_cap = 64 * K_top;
      int min_max_cap = std::numeric_limits<int>::max();
      bool all_aux_p2p = true;
      for (int r = r_beg; r < r_end; ++r) {
        min_det_cap = std::min(min_det_cap, ranks[static_cast<size_t>(r)].det_cells_cap);
        min_max_cap = std::min(min_max_cap, ranks[static_cast<size_t>(r)].max_cells_cap);
      }
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        const RankCtx& RA = ranks[static_cast<size_t>(ar)];
        min_det_cap = std::min(min_det_cap, RA.det_cells_cap);
        min_max_cap = std::min(min_max_cap, RA.max_cells_cap);
        if (!RA.ep_aux_p2p) all_aux_p2p = false;
      }
      const int row_step = det_reduce ? std::max(1, min_det_cap / K_top) : std::max(1, min_max_cap / K_top);
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        bool aux_pf_f16 = !det_reduce && vtq_prefill_f16 && (rb >= 64);
        if (aux_pf_f16) {
          for (int r = r_beg; r < r_end && aux_pf_f16; ++r) {
            if (ranks[static_cast<size_t>(r)].owns_ep_aux_peers) {
              aux_pf_f16 = ensure_vtq_f16_scratch(ranks[static_cast<size_t>(r)]);
            }
          }
          for (int ar = ep_aux_beg(); ar < ep_aux_end() && aux_pf_f16; ++ar) {
            aux_pf_f16 = ensure_vtq_f16_scratch(ranks[static_cast<size_t>(ar)]);
          }
        }
        const bool use_2slice_pipe = (all_aux_p2p && aux_pf_f16 && !det_reduce && rb >= 256);

        if (use_2slice_pipe) {
          // 2-Slice Async P2P Prefill Pipeline across all K PCIe aux GPUs in parallel!
          const int half = std::max(64, (rb / 2) & ~31);
          const int rem = rb - half;
          const size_t ids0_b = static_cast<size_t>(half) * K_top * sizeof(int32_t);
          const size_t w0_b = static_cast<size_t>(half) * K_top * sizeof(float);
          const size_t z0_b = static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(__half);
          const size_t out0_b = static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(float);
          const size_t ids1_b = static_cast<size_t>(rem) * K_top * sizeof(int32_t);
          const size_t w1_b = static_cast<size_t>(rem) * K_top * sizeof(float);
          const size_t z1_b = static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(__half);
          const size_t out1_b = static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(float);

          const bool res_tp_route = ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(layer_idx)].moe.route_tp_sharded &&
                                    (r_end - r_beg > 1);
          // Slice 0 on all NVLink owner ranks -> immediate parallel P2P kick to all K aux GPUs!
          if (res_tp_route) {
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m_r = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              const float* x_sc_sub = (m_r.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn) + static_cast<size_t>(r0) * D;
              enqueue_seg_route_shard_rank(Rk, m_r, x_sc_sub, half, false, Rk.stream, Rk.d_q8_x, &Rk.cublas);
            }
            allgather_seg_route(r_beg, r_end, half);
          }
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& RO = ranks[static_cast<size_t>(r)];
            if (!res_tp_route && !RO.owns_ep_aux_peers) continue;
            const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_sub = (m_o.shortcut_moe ? RO.d_x_sc : RO.d_x_ffn) + static_cast<size_t>(r0) * D;
            VX_CK(cudaSetDevice(RO.dev));
            if (prof_on && r == s1_beg()) prof_begin();
            if (!res_tp_route) {
              launch_linear(RO, m_o.gate_inp, x_sc_sub, RO.d_router_logits, half, D, E, false, false, false);
            }
            kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, half, E, K_top,
                                        bias_in_logits, weights_norm, routed_scale,
                                        RO.d_top_ids, RO.d_top_w, RO.stream);
            if (!res_tp_route) {
              launch_linear(RO, m_o.routed_down, x_sc_sub, RO.d_z_in, half, D, D_lat, false, false);
            }
            kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, half, D_lat, false, 0.0f, RO.stream);
            if (!RO.owns_ep_aux_peers) continue;
            VX_CK(cudaEventRecord(RO.router_ready, RO.stream));
            VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.router_ready, 0));
            for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
              RankCtx& RA = ranks[static_cast<size_t>(ar)];
              if (RA.ep_owner_rank != r) continue;
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids, RA.dev, RO.d_top_ids, RO.dev, ids0_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_w, RA.dev, RO.d_top_w, RO.dev, w0_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(RA.d_z_rot_f16, RA.dev, RO.d_z_rot_f16, RO.dev, z0_b, RO.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
            }
          }

          // Slice 1 on all NVLink owner ranks (overlapped with Slice 0 P2P!)
          if (res_tp_route) {
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m_r = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              const float* x_sc_s1 = (m_r.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn) + static_cast<size_t>(r0 + half) * D;
              enqueue_seg_route_shard_rank(Rk, m_r, x_sc_s1, rem, false, Rk.stream, Rk.d_q8_x, &Rk.cublas);
            }
            allgather_seg_route(r_beg, r_end, rem);
          }
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& RO = ranks[static_cast<size_t>(r)];
            if (!res_tp_route && !RO.owns_ep_aux_peers) continue;
            const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_s1 = (m_o.shortcut_moe ? RO.d_x_sc : RO.d_x_ffn) + static_cast<size_t>(r0 + half) * D;
            VX_CK(cudaSetDevice(RO.dev));
            if (!res_tp_route) {
              launch_linear(RO, m_o.gate_inp, x_sc_s1, RO.d_router_logits, rem, D, E, false, false, false);
            }
            kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, rem, E, K_top,
                                        bias_in_logits, weights_norm, routed_scale,
                                        RO.d_top_ids + static_cast<size_t>(half) * K_top,
                                        RO.d_top_w + static_cast<size_t>(half) * K_top, RO.stream);
            if (!res_tp_route) {
              launch_linear(RO, m_o.routed_down, x_sc_s1, RO.d_z_in, rem, D, D_lat, false, false);
            }
            kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                            rem, D_lat, false, 0.0f, RO.stream);
            if (!RO.owns_ep_aux_peers) continue;
            VX_CK(cudaEventRecord(RO.ep_in_ready2, RO.stream));
            if (prof_on && r == s1_beg()) prof_end(prof.moe_route);
            VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.ep_in_ready2, 0));
            for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
              RankCtx& RA = ranks[static_cast<size_t>(ar)];
              if (RA.ep_owner_rank != r) continue;
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids + static_cast<size_t>(half) * K_top, RA.dev,
                                        RO.d_top_ids + static_cast<size_t>(half) * K_top, RO.dev, ids1_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_w + static_cast<size_t>(half) * K_top, RA.dev,
                                        RO.d_top_w + static_cast<size_t>(half) * K_top, RO.dev, w1_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(RA.d_z_rot_f16 + static_cast<size_t>(half) * D_lat, RA.dev,
                                        RO.d_z_rot_f16 + static_cast<size_t>(half) * D_lat, RO.dev, z1_b, RO.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_owner_in_done2, RO.copy_stream));
            }
          }

          // Launch Slice 0 + Slice 1 on ALL K PCIe aux GPUs in parallel!
          for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
            RankCtx& RA = ranks[static_cast<size_t>(ar)];
            RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
            const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
            const int aux_ff = m_aux.layer_max_ff;
            const int32_t* aux_g_ff = m_aux.is_ragged ? RA.d_exp_ff_active : nullptr;
            const int32_t* aux_cell_nb = m_aux.is_ragged ? RA.d_exp_cell_nb : nullptr;
            VX_CK(cudaSetDevice(RA.dev));
            VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done, 0));
            if (!is_mtp && r0 == 0 && vx_profile_on && vxp.in_step) vxp_rec_beg_aux_rank(layer_idx, ar);
            VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
            if (aux_ff > 0) {
              kern::launch_m5_moe_bucket_resident(
                  RA.d_top_ids, RA.d_top_w, half, K_top, m_aux.e0, m_aux.E_l,
                  m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                  RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                  RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream,
                  m_aux.is_ragged ? m_aux.d_exp_ff_loc : nullptr,
                  m_aux.is_ragged ? m_aux.d_vram_up_off : nullptr,
                  m_aux.is_ragged ? m_aux.d_vram_dn_off : nullptr,
                  m_aux.is_ragged ? RA.d_exp_ff_active : nullptr,
                  m_aux.is_ragged ? RA.d_exp_cell_nb : nullptr);
              const int ng0 = std::min(half * K_top, m_aux.E_l);
              kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng0, D_lat, aux_ff,
                                             RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                             RA.d_z_rot_f16, RA.d_exp_h, RA.stream, RA.d_exp_counts, aux_g_ff);
              if (m_aux.w_dn_neuron_major) {
                kern::launch_m5_moe_vtq_nm_down(m_aux.vtype_down, ng0, aux_ff, D_lat, clamp_c, true,
                                                RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                RA.d_exp_h, RA.d_ar_buf, RA.stream, RA.d_exp_counts, false, aux_g_ff);
              } else {
                kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, half * K_top, aux_ff, true, clamp_c,
                                                RA.stream, RA.d_exp_counts, aux_cell_nb);
                kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng0, aux_ff, D_lat, true,
                                                 RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                 RA.d_exp_h_rot_f16, RA.d_ar_buf, RA.stream, RA.d_exp_counts, aux_g_ff);
              }
            }
            // Keep PCIe aux partial sums in exact FP32 to prevent FP16 >65504 overflow/Inf before cross-GPU summation.
            VX_CK(cudaEventRecord(RA.compute_done, RA.stream));
            VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.compute_done, 0));
            VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32, RO.dev, RA.d_ar_buf, RA.dev, out0_b, RA.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_out_done, RA.copy_stream));

            VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done2, 0));
            VX_CK(cudaMemsetAsync(RA.d_ar_buf + static_cast<size_t>(half) * D_lat, 0,
                                  static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
            if (aux_ff > 0) {
              kern::launch_m5_moe_bucket_resident(
                  RA.d_top_ids + static_cast<size_t>(half) * K_top,
                  RA.d_top_w + static_cast<size_t>(half) * K_top, rem, K_top, m_aux.e0, m_aux.E_l,
                  m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                  RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                  RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream,
                  m_aux.is_ragged ? m_aux.d_exp_ff_loc : nullptr,
                  m_aux.is_ragged ? m_aux.d_vram_up_off : nullptr,
                  m_aux.is_ragged ? m_aux.d_vram_dn_off : nullptr,
                  m_aux.is_ragged ? RA.d_exp_ff_active : nullptr,
                  m_aux.is_ragged ? RA.d_exp_cell_nb : nullptr);
              const int ng1 = std::min(rem * K_top, m_aux.E_l);
              kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng1, D_lat, aux_ff,
                                             RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                             RA.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                             RA.d_exp_h, RA.stream, RA.d_exp_counts, aux_g_ff);
              if (m_aux.w_dn_neuron_major) {
                kern::launch_m5_moe_vtq_nm_down(m_aux.vtype_down, ng1, aux_ff, D_lat, clamp_c, true,
                                                RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                RA.d_exp_h, RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                                RA.stream, RA.d_exp_counts, false, aux_g_ff);
              } else {
                kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, rem * K_top, aux_ff, true, clamp_c,
                                                RA.stream, RA.d_exp_counts, aux_cell_nb);
                kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng1, aux_ff, D_lat, true,
                                                 RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                                 RA.d_exp_h_rot_f16, RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                                 RA.stream, RA.d_exp_counts, aux_g_ff);
              }
            }
            VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32 + static_cast<size_t>(half) * D_lat, RO.dev,
                                      RA.d_ar_buf + static_cast<size_t>(half) * D_lat, RA.dev, out1_b, RA.stream));
            VX_CK(cudaEventRecord(RA.ep_out_done2, RA.stream));
          }

          // Phase C: Shared Expert + full-batch local VTQ on NVLink clique (100% overlapped with all K aux GPUs!)
          if (r0 == 0) {
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              if (prof_on && r == s1_beg()) prof_begin();
              launch_linear(Rk, m.sh_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.SF_l, false, false);
              kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
              launch_linear(Rk, m.sh_down, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat, R, Rk.SF_l, D, false, false);
              if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);
            }
          }
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            if (Rk.owns_ep_aux_peers || res_tp_route) {
              float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
              if (prof_on && r == s1_beg()) prof_begin();
              VX_CK(cudaMemsetAsync(ar_sub, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), Rk.stream));
              if (m.layer_max_ff > 0) {
                kern::launch_m5_moe_bucket_resident(
                    Rk.d_top_ids, Rk.d_top_w, rb, K_top, m.e0, m.E_l,
                    m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                    Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                    Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream,
                    m.is_ragged ? m.d_exp_ff_loc : nullptr,
                    m.is_ragged ? m.d_vram_up_off : nullptr,
                    m.is_ragged ? m.d_vram_dn_off : nullptr,
                    m.is_ragged ? Rk.d_exp_ff_active : nullptr,
                    m.is_ragged ? Rk.d_exp_cell_nb : nullptr);
                enqueue_resident_moe_vtq_body(Rk, m, r, r0, rb, false, true);
              }
              if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
            } else {
              enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
            }
          }
          // Phase D: Fold each aux GPU's return into its owning NVLink rank's d_ar_buf in parallel!
          for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
            RankCtx& RA = ranks[static_cast<size_t>(ar)];
            RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
            float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
            VX_CK(cudaSetDevice(RO.dev));
            VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_out_done, 0));
            VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_out_done2, 0));
            kern::launch_m5_add_inplace(ar_sub, RA.d_ep_out_f32, static_cast<int64_t>(rb) * D_lat, RO.stream);
          }
          continue;
        }

        // Phase A: All NVLink owner ranks compute router + topk_bucket + routed_down + z_act FIRST
        // and kick async P2P/host-staged transfers to their owned PCIe aux GPUs!
        const size_t ids_b = static_cast<size_t>(rb) * K_top * sizeof(int32_t);
        const size_t w_b = static_cast<size_t>(rb) * K_top * sizeof(float);
        const size_t z_b = aux_pf_f16
                               ? (static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(__half))
                               : (cfg.exact_mode
                                      ? (static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float))
                                      : (static_cast<size_t>(rb) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128)));
        const bool phase_tp_route = ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(layer_idx)].moe.route_tp_sharded &&
                                    (r_end - r_beg > 1);
        if (phase_tp_route) {
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m_r = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_sub = (m_r.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn) + static_cast<size_t>(r0) * D;
            enqueue_seg_route_shard_rank(Rk, m_r, x_sc_sub, rb, det_reduce, Rk.stream, Rk.d_q8_x, &Rk.cublas);
          }
          allgather_seg_route(r_beg, r_end, rb);
        }
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& RO = ranks[static_cast<size_t>(r)];
          if (!RO.owns_ep_aux_peers) continue;
          const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
          const float* x_sc_sub = (m_o.shortcut_moe ? RO.d_x_sc : RO.d_x_ffn) + static_cast<size_t>(r0) * D;
          float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
          VX_CK(cudaSetDevice(RO.dev));
          if (prof_on && r == s1_beg()) prof_begin();
          if (!phase_tp_route) {
            launch_linear(RO, m_o.gate_inp, x_sc_sub, RO.d_router_logits, rb, D, E, false, det_reduce, false);
          }
          kern::launch_m5_router_topk_bucket_resident(
              RO.d_router_logits, m_o.exp_bias, rb, E, K_top,
              bias_in_logits, weights_norm, routed_scale,
              m_o.e0, m_o.E_l, D_lat,
              m_o.d_up_slab, m_o.up_exp_bytes, m_o.d_down_slab, m_o.down_exp_bytes,
              RO.d_top_ids, RO.d_top_w,
              RO.d_exp_ptrs_up, RO.d_exp_ptrs_down, RO.d_exp_starts,
              RO.d_exp_cell_row, RO.d_exp_cell_w, RO.d_exp_counts, ar_sub, RO.stream,
              m_o.is_ragged ? m_o.d_exp_ff_loc : nullptr,
              m_o.is_ragged ? m_o.d_vram_up_off : nullptr,
              m_o.is_ragged ? m_o.d_vram_dn_off : nullptr,
              m_o.is_ragged ? RO.d_exp_ff_active : nullptr,
              m_o.is_ragged ? RO.d_exp_cell_nb : nullptr);
          if (prof_on && r == s1_beg()) prof_end(prof.moe_route);
          if (!phase_tp_route) {
            launch_linear(RO, m_o.routed_down, x_sc_sub, RO.d_z_in, rb, D, D_lat, false, det_reduce);
          }
          if (aux_pf_f16) {
            kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, rb, D_lat, false, 0.0f, RO.stream);
          } else if (cfg.exact_mode) {
            kern::launch_m5_moe_vtq_rot_f32(RO.d_z_in, RO.d_z_rot_f32, rb, D_lat, false, 0.0f, RO.stream);
          } else {
            kern::launch_m5_moe_vtq_quant_act(RO.d_z_in, RO.d_z_xq, rb, D_lat, RO.stream);
          }
          VX_CK(cudaEventRecord(RO.router_ready, RO.stream));
          const void* src_z = aux_pf_f16 ? static_cast<const void*>(RO.d_z_rot_f16)
                                         : (cfg.exact_mode ? static_cast<const void*>(RO.d_z_rot_f32)
                                                           : static_cast<const void*>(RO.d_z_xq));
          VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.router_ready, 0));
          for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
            RankCtx& RA = ranks[static_cast<size_t>(ar)];
            if (RA.ep_owner_rank != r) continue;
            void* dst_z = aux_pf_f16 ? static_cast<void*>(RA.d_z_rot_f16)
                                     : (cfg.exact_mode ? static_cast<void*>(RA.d_z_rot_f32)
                                                       : static_cast<void*>(RA.d_z_xq));
            VX_CK(cudaSetDevice(RO.dev));
            if (RA.ep_aux_p2p) {
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids, RA.dev, RO.d_top_ids, RO.dev, ids_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(RA.d_top_w, RA.dev, RO.d_top_w, RO.dev, w_b, RO.copy_stream));
              VX_CK(cudaMemcpyPeerAsync(dst_z, RA.dev, src_z, RO.dev, z_b, RO.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
            } else {
              VX_CK(cudaMemcpyAsync(RA.h_ep_top_ids, RO.d_top_ids, ids_b, cudaMemcpyDeviceToHost, RO.copy_stream));
              VX_CK(cudaMemcpyAsync(RA.h_ep_top_w, RO.d_top_w, w_b, cudaMemcpyDeviceToHost, RO.copy_stream));
              VX_CK(cudaMemcpyAsync(RA.h_ep_z_in, src_z, z_b, cudaMemcpyDeviceToHost, RO.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
              VX_CK(cudaSetDevice(RA.dev));
              VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.ep_owner_in_done, 0));
              VX_CK(cudaMemcpyAsync(RA.d_top_ids, RA.h_ep_top_ids, ids_b, cudaMemcpyHostToDevice, RA.copy_stream));
              VX_CK(cudaMemcpyAsync(RA.d_top_w, RA.h_ep_top_w, w_b, cudaMemcpyHostToDevice, RA.copy_stream));
              VX_CK(cudaMemcpyAsync(dst_z, RA.h_ep_z_in, z_b, cudaMemcpyHostToDevice, RA.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_in_done, RA.copy_stream));
            }
          }
        }

        // Phase B: Launch MoE compute + async return on all K PCIe aux GPUs in parallel!
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
          const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
          VX_CK(cudaSetDevice(RA.dev));
          VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_aux_p2p ? RA.ep_owner_in_done : RA.ep_in_done, 0));
          if (!is_mtp && r0 == 0 && vx_profile_on && vxp.in_step) vxp_rec_beg_aux_rank(layer_idx, ar);
          VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
          if (m_aux.layer_max_ff > 0) {
            kern::launch_m5_moe_bucket_resident(
                RA.d_top_ids, RA.d_top_w, rb, K_top, m_aux.e0, m_aux.E_l,
                m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream,
                m_aux.is_ragged ? m_aux.d_exp_ff_loc : nullptr,
                m_aux.is_ragged ? m_aux.d_vram_up_off : nullptr,
                m_aux.is_ragged ? m_aux.d_vram_dn_off : nullptr,
                m_aux.is_ragged ? RA.d_exp_ff_active : nullptr,
                m_aux.is_ragged ? RA.d_exp_cell_nb : nullptr);
            enqueue_resident_moe_vtq_body(RA, m_aux, ar, 0, rb, det_reduce, aux_pf_f16);
          }
          // Keep PCIe aux partial-sum transfer in exact FP32 (zero overflow risk, zero host sync).
          const size_t out_b = static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float);
          if (RA.ep_aux_p2p) {
            VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32, RO.dev, RA.d_ar_buf, RA.dev, out_b, RA.stream));
            VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
          } else {
            VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_buf, out_b, cudaMemcpyDeviceToHost, RA.stream));
            VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
            VX_CK(cudaSetDevice(RO.dev));
            VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
            VX_CK(cudaMemcpyAsync(RA.d_ep_out_f32, RA.h_ep_z_out, out_b, cudaMemcpyHostToDevice, RO.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
          }
        }

        // Phase C: In parallel with aux GPUs, execute Shared Expert (on r0 == 0) + local routed experts on NVLink clique!
        if (r0 == 0) {
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            if (prof_on && r == s1_beg()) prof_begin();
            launch_linear(Rk, m.sh_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.SF_l, false, det_reduce);
            kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
            launch_linear(Rk, m.sh_down, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat, R, Rk.SF_l, D, false, det_reduce);
            if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);
          }
        }
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
          if (Rk.owns_ep_aux_peers) {
            if (prof_on && r == s1_beg()) prof_begin();
            enqueue_resident_moe_vtq_body(Rk, m, r, r0, rb, det_reduce, aux_pf_f16);
            if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
          } else {
            enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, det_reduce, phase_tp_route);
          }
        }

        // Phase D: Fold each aux GPU's z_out into its owning NVLink rank's d_ar_buf + r0 * D_lat!
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
          float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
          VX_CK(cudaSetDevice(RO.dev));
          VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_aux_p2p ? RA.ep_out_done : RA.ep_owner_out_done, 0));
          kern::launch_m5_add_inplace(ar_sub, RA.d_ep_out_f32, static_cast<int64_t>(rb) * D_lat, RO.stream);
        }
      }
    } else {
      if (!is_mtp && !det_reduce && try_run_resident_moe_cublas_prefill(R, layer_idx, r_beg, r_end, stage_id)) {
        // Handled in single-pass cuBLAS Dequant-Once + FP16 GEMM across all R rows!
      } else {
        const bool res_tp_route = !is_mtp && (r_end - r_beg > 1) &&
                                  ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(layer_idx)].moe.route_tp_sharded;
        if (res_tp_route) {
          bool sh_forked[kMaxWorld] = {};
          int min_max_cap = std::numeric_limits<int>::max();
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            const int r_cap = (!det_reduce && R >= 64 && Rk.exp_h_is_f16_prefill && Rk.d_z_rot_f16)
                                  ? Rk.max_cells_cap
                                  : Rk.max_cells_cap_f32;
            min_max_cap = std::min(min_max_cap, r_cap);
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            sh_forked[r] = enqueue_shared_expert_concurrent(Rk, m, R, det_reduce);
          }
          const int row_step = std::max(1, min_max_cap / K_top);
          for (int r0 = 0; r0 < R; r0 += row_step) {
            const int rb = std::min(row_step, R - r0);
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              const float* x_sc_sub = (m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn) + static_cast<size_t>(r0) * D;
              enqueue_seg_route_shard_rank(Rk, m, x_sc_sub, rb, det_reduce, Rk.stream, Rk.d_q8_x, &Rk.cublas);
            }
            allgather_seg_route(r_beg, r_end, rb, stage_id);
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, det_reduce, /*route_ready=*/true);
            }
          }
          for (int r = r_beg; r < r_end; ++r) {
            if (!sh_forked[r]) continue;
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
          }
        } else {
          for (int r = r_beg; r < r_end; ++r) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
            int dummy_sid = 0;
            enqueue_resident_moe_rank(r, R, layer_idx, is_mtp, false, dummy_sid);
          }
        }
      }
    }
    if (!pp_multi && !is_mtp && vx_profile_on && vxp.in_step) {
      vxp_rec_end(layer_idx, VxpGpuSlot::LocalMoE);
      if (use_ep_aux) vxp_rec_end(layer_idx, VxpGpuSlot::PCIeAux);
    }
    if (sp_pf && !is_mtp && !det_reduce && (r_end - r_beg == 4) &&
        ((R * D_lat) & 31) == 0 && ((R * D) & 31) == 0) {
      // Wave 1C-2: Sequence-Parallel MoE Reduce-Scatter ONLY (no AllGather!) + 4x smaller R/4 routed_norm & routed_up!
      sp_prefill_rs_moe_buf(r_beg, r_end, layer_idx, R, stage_id);
      const int R_slice = R / 4;
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
        const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const size_t row0 = static_cast<size_t>(Rk.s_rank) * static_cast<size_t>(R_slice);
        kern::launch_m5_rmsnorm(Rk.d_ar_buf + row0 * D_lat, m.routed_norm, rms_eps,
                                Rk.d_z_norm + row0 * D_lat, R_slice, D_lat, Rk.stream);
        launch_linear(Rk, m.routed_up, Rk.d_z_norm + row0 * D_lat, Rk.d_u_routed + row0 * D,
                      R_slice, D_lat, D, false, false);
        if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
      }
      return;
    }
    const bool moe_norm_fused = try_eager_fused_ar_moe_routed_norm(r_beg, r_end, stage_id, layer_idx, is_mtp, R);
    if (!moe_norm_fused) {
      allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
    }
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (!pp_multi && prof_on && r == s1_beg()) prof_begin();
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      if (!moe_norm_fused) {
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      }
      launch_linear(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D_lat, D, false, det_reduce);
      if (!pp_multi && prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
    }
    return;
  }

  // S3 Offload Hybrid CPU+GPU + 40GbE/RoCEv2 RemoteAux + Optional PCIe EP-Aux + Dynamic Size-Class LFU/LRU VRAM Cache + Lookahead:
  std::unique_lock<std::mutex> pp_s3_lk(pp_s3_mu, std::defer_lock);
  if (pp_multi) pp_s3_lk.lock();
  const int all_r_end = use_ep_aux ? ep_aux_end() : r_end;
  RankCtx& RL = ranks[static_cast<size_t>(r_beg)];
  bool layer_has_remote = false;
  if (!is_mtp && remote_aux_active) {
    for (int r = r_beg; r < all_r_end; ++r) {
      if (ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe.has_remote) {
        layer_has_remote = true;
        break;
      }
    }
  }
  if (layer_has_remote && (!remote_aux || !remote_aux->is_ready() ||
                           RL.d_remote_z_out == nullptr || RL.h_cpu_z_in == nullptr)) {
    const std::string detail = (remote_aux && !remote_aux->last_error().empty()) ? remote_aux->last_error() : "disconnected";
    fail_device(-1, "mistral5: remote-aux session unavailable at layer {}: {}", layer_idx, detail);
  }
  const bool has_cpu_pool =
      (cpu_moe_enabled && cpu_moe != nullptr && RL.d_cpu_z_out != nullptr && RL.h_cpu_z_in != nullptr);
  const int hyb_min_r = s3_hybrid_min_r();
  const bool cpu_all_misses = has_cpu_pool && (det_reduce || R < hyb_min_r);
  const bool cpu_hybrid_prefill = has_cpu_pool && !det_reduce && (R >= hyb_min_r) && (prefill_cpu_pct > 0);
  const bool need_cpu_z_in = cpu_all_misses || cpu_hybrid_prefill || layer_has_remote;
  const bool allow_promo = dynamic_cache_enabled && !det_reduce && (R < kS3PromoMaxR);
  const bool use_la = (!is_mtp && sc_la.active && sc_la.layer_idx == layer_idx);
  if (use_la && !sc_la.cpu_kicked) {
    kick_sc_lookahead_cpu_moe();
  }
  const bool la_used_route_stream = use_la && sc_la.used_route_stream;
  const bool la_all_ranks_routed = use_la && sc_la.all_ranks_routed;
  const bool la_remote_2slice = use_la && sc_la.remote_2slice;
  const bool la_remote_z_f16_ok = use_la && sc_la.remote_z_f16_ok;
  const int la_remote_slice_half = use_la ? sc_la.remote_slice_half : 0;
  const int la_cpu_cp = use_la ? sc_la.cpu_cp : -1;
  const bool la_remote_kicked = use_la && sc_la.remote_kicked;
  const int la_remote_rp = use_la ? sc_la.remote_rp : -1;
  struct AsyncCpuGuard {
    S3CpuAsyncRunner* runner = nullptr;
    bool active = false;
    ~AsyncCpuGuard() {
      if (active && runner) runner->wait_no_throw();
    }
  } la_cpu_guard{&s3_cpu_runner, use_la && (la_cpu_cp >= 0)};
  struct AsyncRemoteGuard {
    M5RemoteAuxClient* client = nullptr;
    bool active = false;
    ~AsyncRemoteGuard() {
      if (active && client) client->wait_no_throw();
    }
  } la_remote_guard{remote_aux.get(), la_remote_kicked && (la_remote_rp >= 0)};
  if (use_la) {
    sc_la.active = false;
    sc_la.cpu_kicked = false;
    sc_la.remote_kicked = false;
    sc_la.used_route_stream = false;
    sc_la.used_gpu_f16_z = false;
    sc_la.all_ranks_routed = false;
    sc_la.remote_2slice = false;
    sc_la.remote_z_f16_ok = false;
    sc_la.layer_idx = -1;
    sc_la.all_r_end = 0;
    sc_la.cpu_cp = -1;
    sc_la.remote_rp = -1;
    sc_la.remote_slice_half = 0;
  }

  // Per-rank decoupled FP16 prefill VTQ rotation: a single tight PCIe aux GPU never forces NVLink/other aux GPUs to INT8!
  bool rank_pf_f16[kMaxWorld] = {};
  if (!det_reduce && vtq_prefill_f16 && (R >= 64)) {
    for (int r = r_beg; r < all_r_end; ++r) {
      rank_pf_f16[r] = ensure_vtq_f16_scratch(ranks[static_cast<size_t>(r)]);
    }
    if (use_ep_aux) {
      // An aux rank can receive FP16 rotated activations iff its owning NVLink rank also has FP16 scratch.
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        const int owner = ranks[static_cast<size_t>(ar)].ep_owner_rank;
        if (owner < 0 || owner >= kMaxWorld || !rank_pf_f16[owner]) {
          rank_pf_f16[ar] = false;
        }
      }
    }
  }

  if (!is_mtp && vx_profile_on && vxp.in_step) {
    vxp_rec_beg(layer_idx, VxpGpuSlot::LocalMoE);
  }

  // Wave 2.2: Zero-H2D GPU-side Static Bucketing + Concurrent Shared Expert fast path for eager 2-server All-VRAM
  // decode/verify (R <= kLl8MaxRows; active when VX_M5_SEG_GRAPHS=0, VX_M5_PROFILE=1, or R == 16!).
  // Eliminates all 7x6 = 42 per-layer metadata H2Ds and overlaps Shared Expert || LocalMoE || PCIeAux || RemoteAux!
  bool use_gpu_static_fast =
      remote_all_vram_2server && !is_mtp && !det_reduce && !prof_on && !prof_s3_on &&
      (R > 0) && (R <= kLl8MaxRows) && !has_cpu_pool &&
      layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_is_remote_global.size() &&
      !layer_is_remote_global[static_cast<size_t>(layer_idx)].empty();
  if (use_gpu_static_fast) {
    for (int r = r_beg; r < all_r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      if (!m.has_gpu_static_table() || !m.vram_slot.empty() || R * K_top > Rk.max_cells_cap) {
        use_gpu_static_fast = false;
        break;
      }
    }
  }
  if (use_gpu_static_fast) {
    const size_t z_out_bytes_f = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
    const size_t ids_b = static_cast<size_t>(R) * static_cast<size_t>(K_top) * sizeof(int32_t);
    const size_t w_b = static_cast<size_t>(R) * static_cast<size_t>(K_top) * sizeof(float);
    const size_t xq_b = static_cast<size_t>(R) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128);
    const bool fast_tp_route = RL.layers[static_cast<size_t>(layer_idx)].moe.route_tp_sharded && (r_end - r_beg > 1);
    if (!use_la) {
      if (fast_tp_route) {
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const MoeLayerWeights& mr = Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const float* x_routed_r = mr.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
          enqueue_seg_route_shard_rank(Rk, mr, x_routed_r, R, false, Rk.stream, Rk.d_q8_x, nullptr);
        }
        allgather_seg_route(r_beg, r_end, R);
      }
      VX_CK(cudaSetDevice(RL.dev));
      const MoeLayerWeights& m0 = RL.layers[static_cast<size_t>(layer_idx)].moe;
      const float* x_routed0 = m0.shortcut_moe ? RL.d_x_sc : RL.d_x_ffn;
      if (!fast_tp_route) {
        launch_linear(RL, m0.gate_inp, x_routed0, RL.d_router_logits, R, D, E, false, false, false);
      }
      kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                  bias_in_logits, weights_norm, routed_scale,
                                  RL.d_top_ids, RL.d_top_w, RL.stream);
      if (!fast_tp_route) {
        launch_linear(RL, m0.routed_down, x_routed0, RL.d_z_in, R, D, D_lat, false, false);
      }
      VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
      VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
      VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, ids_b, cudaMemcpyDeviceToHost, RL.copy_stream));
      VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, w_b, cudaMemcpyDeviceToHost, RL.copy_stream));
      VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes_f, cudaMemcpyDeviceToHost, RL.copy_stream));
      VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));
    }

    // Launch GPU-side router/bucketing + z_xq on NVLink ranks and immediately feed PCIe EP-Aux peers!
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const float* x_routed_r = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
      if (r == r_beg) {
        if (la_used_route_stream) {
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.router_ready, 0));
        }
        VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes_f, Rk.stream));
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
        if (!fast_tp_route) {
          launch_linear(Rk, m.gate_inp, x_routed_r, Rk.d_router_logits, R, D, E, false, false, false);
        }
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
        if (!fast_tp_route) {
          launch_linear(Rk, m.routed_down, x_routed_r, Rk.d_z_in, R, D, D_lat, false, false);
        }
        kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
      }
      if (use_ep_aux && Rk.owns_ep_aux_peers) {
        VX_CK(cudaEventRecord(Rk.router_ready, Rk.stream));
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.router_ready, 0));
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          if (RA.ep_owner_rank != r) continue;
          VX_CK(cudaSetDevice(Rk.dev));
          if (RA.ep_aux_p2p) {
            VX_CK(cudaMemcpyPeerAsync(RA.d_top_ids, RA.dev, Rk.d_top_ids, Rk.dev, ids_b, Rk.copy_stream));
            VX_CK(cudaMemcpyPeerAsync(RA.d_top_w, RA.dev, Rk.d_top_w, Rk.dev, w_b, Rk.copy_stream));
            VX_CK(cudaMemcpyPeerAsync(RA.d_z_xq, RA.dev, Rk.d_z_xq, Rk.dev, xq_b, Rk.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_owner_in_done, Rk.copy_stream));
          } else {
            VX_CK(cudaMemcpyAsync(RA.h_ep_top_ids, Rk.d_top_ids, ids_b, cudaMemcpyDeviceToHost, Rk.copy_stream));
            VX_CK(cudaMemcpyAsync(RA.h_ep_top_w, Rk.d_top_w, w_b, cudaMemcpyDeviceToHost, Rk.copy_stream));
            VX_CK(cudaMemcpyAsync(RA.h_ep_z_in, Rk.d_z_xq, xq_b, cudaMemcpyDeviceToHost, Rk.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_owner_in_done, Rk.copy_stream));
            VX_CK(cudaSetDevice(RA.dev));
            VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.ep_owner_in_done, 0));
            VX_CK(cudaMemcpyAsync(RA.d_top_ids, RA.h_ep_top_ids, ids_b, cudaMemcpyHostToDevice, RA.copy_stream));
            VX_CK(cudaMemcpyAsync(RA.d_top_w, RA.h_ep_top_w, w_b, cudaMemcpyHostToDevice, RA.copy_stream));
            VX_CK(cudaMemcpyAsync(RA.d_z_xq, RA.h_ep_z_in, xq_b, cudaMemcpyHostToDevice, RA.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_in_done, RA.copy_stream));
          }
        }
      }
    }

    // Launch ALL PCIe EP-Aux ranks (GPU-side static bucketing + VTQ + async FP32 return, 0 metadata H2Ds!)
    if (use_ep_aux) {
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        RankCtx& RA = ranks[static_cast<size_t>(ar)];
        RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
        const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
        VX_CK(cudaSetDevice(RA.dev));
        VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_aux_p2p ? RA.ep_owner_in_done : RA.ep_in_done, 0));
        if (vx_profile_on && vxp.in_step) vxp_rec_beg_aux_rank(layer_idx, ar);
        VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, z_out_bytes_f, RA.stream));
        if (m_aux.layer_max_ff > 0) {
          kern::launch_m5_moe_bucket_resident(
              RA.d_top_ids, RA.d_top_w, R, K_top, m_aux.e0, m_aux.E_l,
              m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
              RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
              RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream,
              m_aux.is_ragged ? m_aux.d_exp_ff_loc : nullptr,
              m_aux.is_ragged ? m_aux.d_vram_up_off : nullptr,
              m_aux.is_ragged ? m_aux.d_vram_dn_off : nullptr,
              m_aux.is_ragged ? RA.d_exp_ff_active : nullptr,
              m_aux.is_ragged ? RA.d_exp_cell_nb : nullptr,
              m_aux.d_static_up_ptr, m_aux.d_static_dn_ptr);
          enqueue_resident_moe_vtq_body(RA, m_aux, ar, 0, R, false, false);
        }
        if (RA.ep_aux_p2p) {
          VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32, RO.dev, RA.d_ar_buf, RA.dev, z_out_bytes_f, RA.stream));
          VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
        } else {
          VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_buf, z_out_bytes_f, cudaMemcpyDeviceToHost, RA.stream));
          VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
          VX_CK(cudaSetDevice(RO.dev));
          VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
          VX_CK(cudaMemcpyAsync(RA.d_ep_out_f32, RA.h_ep_z_out, z_out_bytes_f, cudaMemcpyHostToDevice, RO.copy_stream));
          VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
        }
      }
      if (vx_profile_on && vxp.in_step) vxp_rec_end(layer_idx, VxpGpuSlot::PCIeAux);
    }

    // Launch Concurrent Shared Expert + Local Routed VTQ on all NVLink ranks (ZERO waiting on CPU!)
    bool sh_forked[kMaxWorld] = {};
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      sh_forked[r] = enqueue_shared_expert_concurrent(Rk, m, R, false);
      enqueue_resident_moe_vtq_body(Rk, m, r, 0, R, false, false);
    }
    if (use_ep_aux) {
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        RankCtx& RA = ranks[static_cast<size_t>(ar)];
        RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
        VX_CK(cudaSetDevice(RO.dev));
        VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_aux_p2p ? RA.ep_out_done : RA.ep_owner_out_done, 0));
        kern::launch_m5_add_inplace(RO.d_ar_buf, RA.d_ep_out_f32, static_cast<int64_t>(R) * D_lat, RO.stream);
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      if (!sh_forked[r]) continue;
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.shared_done, 0));
    }

    // Kick RemoteAux if !use_la (under lookahead it was ALREADY fired during the Mixer!), then wait & fold!
    bool remote_ran_f = la_remote_kicked && (la_remote_rp >= 0);
    int remote_rp_f = la_remote_rp;
    AsyncRemoteGuard remote_wait_guard_f{remote_aux.get(), false};
    if (!use_la) {
      VX_CK(cudaSetDevice(RL.dev));
      const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      VX_CK(cudaEventSynchronize(RL.d2h_ready));
      if (vx_profile_on && vxp.in_step) {
        vxp.cur_host_sync_us +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
      }
      const auto& is_rem = layer_is_remote_global[static_cast<size_t>(layer_idx)];
      s3_remote_groups.clear();
      s3_remote_rows.clear();
      s3_remote_w.clear();
      int16_t rem_slot[512];
      std::fill(std::begin(rem_slot), std::end(rem_slot), static_cast<int16_t>(-1));
      int uniq_ge[512];
      int uniq_cnt[512];
      int n_uniq = 0;
      const int n_tot = R * K_top;
      for (int i = 0; i < n_tot; ++i) {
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
      if (n_uniq > 0) {
        int uniq_off[512];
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
        remote_rp_f = RL.remote_out_parity;
        RL.remote_out_parity ^= 1;
        if (RL.remote_h2d_inflight[remote_rp_f]) {
          VX_CK(cudaSetDevice(RL.dev));
          const auto hs2_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          VX_CK(cudaEventSynchronize(RL.remote_h2d_done[remote_rp_f]));
          if (vx_profile_on && vxp.in_step) {
            vxp.cur_host_sync_us +=
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs2_t0).count();
          }
          RL.remote_h2d_inflight[remote_rp_f] = false;
        }
        remote_ran_f = true;
        remote_wait_guard_f.active = true;
        remote_aux->dispatch_async(layer_idx, R, D_lat, RL.h_cpu_z_in,
                                   s3_remote_groups.data(), static_cast<int>(s3_remote_groups.size()),
                                   s3_remote_rows.data(), s3_remote_w.data(), tot_rc,
                                   false, false, false,
                                   RL.h_remote_z_out[remote_rp_f], nullptr);
      }
    }
    st.expert_cells += static_cast<uint64_t>(R) * K_top;
    if (remote_ran_f) {
      remote_wait_guard_f.active = false;
      la_remote_guard.active = false;
      bool resp_is_fp16 = false;
      std::string ra_err;
      if (!remote_aux->wait_and_receive(&resp_is_fp16, &ra_err)) {
        fail_device(-1, "mistral5: remote-aux EXEC failed at layer {} (session closed): {}", layer_idx, ra_err);
      }
      if (vx_profile_on && vxp.in_step) {
        vxp.cur_ra_send_us += remote_aux->last_rpc_send_us();
        vxp.cur_ra_wait_us += remote_aux->last_rpc_wait_us();
        vxp.cur_ra_worker_us += remote_aux->last_rpc_worker_us();
      }
      VX_CK(cudaSetDevice(RL.dev));
      if (resp_is_fp16) {
        const size_t f16_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(__half);
        VX_CK(cudaMemcpyAsync(RL.d_remote_z_out_f16, RL.h_remote_z_out[remote_rp_f], f16_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp_f], RL.stream));
        RL.remote_h2d_inflight[remote_rp_f] = true;
        kern::launch_m5_add_f16_inplace(RL.d_ar_buf, RL.d_remote_z_out_f16, static_cast<int64_t>(R) * D_lat, RL.stream);
      } else {
        VX_CK(cudaMemcpyAsync(RL.d_remote_z_out, RL.h_remote_z_out[remote_rp_f], z_out_bytes_f,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp_f], RL.stream));
        RL.remote_h2d_inflight[remote_rp_f] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_remote_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }
    if (vx_profile_on && vxp.in_step) vxp_rec_end(layer_idx, VxpGpuSlot::LocalMoE);

    const bool moe_norm_fused_f = try_eager_fused_ar_moe_routed_norm(r_beg, r_end, stage_id, layer_idx, false, R);
    if (!moe_norm_fused_f) {
      allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
    }
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      if (!moe_norm_fused_f) {
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      }
      launch_linear(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D_lat, D, false, false);
    }
    return;
  }

  // Step 1: Launch router + (if CPU/RemoteAux active) routed_down FIRST on stage lead rank RL, then enqueue non-blocking
  // tiny D2H on RL.copy_stream so GPU immediately moves on to Shared Expert while D2H flies!
  // (Skipped when Shortcut-MoE Lookahead already ran Step 1 + Step 3 before the GDP/MQA mixer!)
  const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
  bool step1_gpu_f16_z = false;
  bool all_ranks_routed = la_all_ranks_routed;
  if (!use_la) {
    const MoeLayerWeights& m0 = is_mtp ? RL.mtp.moe : RL.layers[static_cast<size_t>(layer_idx)].moe;
    const bool s3_tp_route = !is_mtp && m0.route_tp_sharded && (r_end - r_beg > 1);
    if (s3_tp_route) {
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        const MoeLayerWeights& mr = Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const float* x_routed_r = mr.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;
        enqueue_seg_route_shard_rank(Rk, mr, x_routed_r, R, det_reduce, Rk.stream, Rk.d_q8_x, &Rk.cublas);
      }
      allgather_seg_route(r_beg, r_end, R);
      all_ranks_routed = true;
    }
    VX_CK(cudaSetDevice(RL.dev));
    const float* x_routed0 = m0.shortcut_moe ? RL.d_x_sc : RL.d_x_ffn;
    step1_gpu_f16_z = need_cpu_z_in && layer_has_remote && !has_cpu_pool && !det_reduce && (R >= 32) &&
                      remote_aux && !remote_aux->force_fp32_wire() && RL.d_z_in_f16 && RL.h_z_in_f16 &&
                      RL.d_z_in_f16_ovf && RL.h_z_in_f16_ovf;
    if (prof_on && r_beg == s1_beg()) prof_begin();
    if (!s3_tp_route) {
      launch_linear(RL, m0.gate_inp, x_routed0, RL.d_router_logits, R, D, E, false, det_reduce, false);
    }
    kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                bias_in_logits, weights_norm, routed_scale,
                                RL.d_top_ids, RL.d_top_w, RL.stream);
    if (need_cpu_z_in) {
      if (!s3_tp_route) {
        launch_linear(RL, m0.routed_down, x_routed0, RL.d_z_in, R, D, D_lat, false, det_reduce);
      }
      if (step1_gpu_f16_z) {
        VX_CK(cudaMemsetAsync(RL.d_z_in_f16_ovf, 0, sizeof(uint32_t), RL.stream));
        kern::launch_m5_f32_to_f16_checked(RL.d_z_in, RL.d_z_in_f16, RL.d_z_in_f16_ovf,
                                           static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }
    if (prof_on && r_beg == s1_beg()) prof_end(prof.moe_route);
    VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
    VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
    VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
    VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
    if (need_cpu_z_in) {
      if (step1_gpu_f16_z) {
        VX_CK(cudaMemcpyAsync(RL.h_z_in_f16, RL.d_z_in_f16,
                              static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(__half),
                              cudaMemcpyDeviceToHost, RL.copy_stream));
        VX_CK(cudaMemcpyAsync(RL.h_z_in_f16_ovf, RL.d_z_in_f16_ovf, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, RL.copy_stream));
      } else {
        VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes,
                              cudaMemcpyDeviceToHost, RL.copy_stream));
      }
    }
    VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));
  }

  // Step 2 (ZERO SYNC):
  // When ep_aux is active, owning NVLink ranks compute routed_down + z_act FIRST and kick async P2P/host-staged
  // transfer of z_act -> PCIe EP-Aux GPUs BEFORE Shared Expert so PCIe aux overlaps 100% behind Shared + LocalMoE!
  bool ra_has_input[kMaxWorld] = {};
  if (use_ep_aux) {
    const size_t z_f16_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(__half);
    const size_t z_non_f16_bytes =
        cfg.exact_mode ? (static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float))
                       : (static_cast<size_t>(R) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128));
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& RO = ranks[static_cast<size_t>(r)];
      if (!RO.owns_ep_aux_peers) continue;
      bool any_peer_needed = false;
      bool any_peer_needs_non_f16 = false;
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        if (ranks[static_cast<size_t>(ar)].ep_owner_rank != r) continue;
        if (use_la && sc_la.rank_res_les[ar].empty() && sc_la.gpu_off_les[ar].empty()) continue;
        any_peer_needed = true;
        if (!rank_pf_f16[ar]) any_peer_needs_non_f16 = true;
      }
      VX_CK(cudaSetDevice(RO.dev));
      const MoeLayerWeights& m = RO.layers[static_cast<size_t>(layer_idx)].moe;
      const float* x_routed_r = m.shortcut_moe ? RO.d_x_sc : RO.d_x_ffn;
      if (!all_ranks_routed) {
        if (r > r_beg || (!need_cpu_z_in && !use_la)) {
          launch_linear(RO, m.routed_down, x_routed_r, RO.d_z_in, R, D, D_lat, false, det_reduce);
        } else if (la_used_route_stream) {
          VX_CK(cudaStreamWaitEvent(RO.stream, RO.router_ready, 0));
        }
      }
      if (rank_pf_f16[r]) {
        kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, R, D_lat, false, 0.0f, RO.stream);
        if (any_peer_needs_non_f16) {
          if (cfg.exact_mode) {
            kern::launch_m5_moe_vtq_rot_f32(RO.d_z_in, RO.d_z_rot_f32, R, D_lat, false, 0.0f, RO.stream);
          } else {
            kern::launch_m5_moe_vtq_quant_act(RO.d_z_in, RO.d_z_xq, R, D_lat, RO.stream);
          }
        }
      } else if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(RO.d_z_in, RO.d_z_rot_f32, R, D_lat, false, 0.0f, RO.stream);
      } else {
        kern::launch_m5_moe_vtq_quant_act(RO.d_z_in, RO.d_z_xq, R, D_lat, RO.stream);
      }
      if (!any_peer_needed) continue;
      VX_CK(cudaEventRecord(RO.router_ready, RO.stream));
      VX_CK(cudaStreamWaitEvent(RO.copy_stream, RO.router_ready, 0));
      for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
        RankCtx& RA = ranks[static_cast<size_t>(ar)];
        if (RA.ep_owner_rank != r) continue;
        if (use_la && sc_la.rank_res_les[ar].empty() && sc_la.gpu_off_les[ar].empty()) continue;
        ra_has_input[ar] = true;
        const bool pair_f16 = rank_pf_f16[ar];
        const size_t z_act_bytes = pair_f16 ? z_f16_bytes : z_non_f16_bytes;
        const void* src_z = pair_f16 ? static_cast<const void*>(RO.d_z_rot_f16)
                                     : (cfg.exact_mode ? static_cast<const void*>(RO.d_z_rot_f32)
                                                       : static_cast<const void*>(RO.d_z_xq));
        void* dst_z = pair_f16 ? static_cast<void*>(RA.d_z_rot_f16)
                               : (cfg.exact_mode ? static_cast<void*>(RA.d_z_rot_f32)
                                                 : static_cast<void*>(RA.d_z_xq));
        VX_CK(cudaSetDevice(RO.dev));
        if (RA.ep_aux_p2p) {
          VX_CK(cudaMemcpyPeerAsync(dst_z, RA.dev, src_z, RO.dev, z_act_bytes, RO.copy_stream));
          VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
        } else {
          VX_CK(cudaMemcpyAsync(RA.h_ep_z_in, src_z, z_act_bytes, cudaMemcpyDeviceToHost, RO.copy_stream));
          VX_CK(cudaEventRecord(RA.ep_owner_in_done, RO.copy_stream));
          VX_CK(cudaSetDevice(RA.dev));
          VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.ep_owner_in_done, 0));
          VX_CK(cudaMemcpyAsync(dst_z, RA.h_ep_z_in, z_act_bytes, cudaMemcpyHostToDevice, RA.copy_stream));
          VX_CK(cudaEventRecord(RA.ep_in_done, RA.copy_stream));
        }
      }
    }
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      if (!ra_has_input[ar]) continue;
      RankCtx& RA = ranks[static_cast<size_t>(ar)];
      VX_CK(cudaSetDevice(RA.dev));
      VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_aux_p2p ? RA.ep_owner_in_done : RA.ep_in_done, 0));
      if (!is_mtp && vx_profile_on && vxp.in_step) vxp_rec_beg_aux_rank(layer_idx, ar);
      VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, z_out_bytes, RA.stream));
    }
  }

  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const float* x_routed_r = m.shortcut_moe ? Rk.d_x_sc : Rk.d_x_ffn;

    if (prof_on && r == s1_beg()) prof_begin();
    VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));
    launch_linear(Rk, m.sh_up, Rk.d_x_ffn, Rk.d_ff_h, R, D, Rk.SF_l, false, det_reduce);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    launch_linear(Rk, m.sh_down, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat, R, Rk.SF_l, D, false, det_reduce);
    if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);

    if (use_ep_aux && Rk.owns_ep_aux_peers) continue;  // routed_down + z_act already launched above!
    if (!all_ranks_routed) {
      if (r > r_beg || (!need_cpu_z_in && !use_la)) {
        launch_linear(Rk, m.routed_down, x_routed_r, Rk.d_z_in, R, D, D_lat, false, det_reduce);
      } else if (la_used_route_stream) {
        // Ensure RL.route_stream finished writing RL.d_z_in before RL.stream quantizes it!
        VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.router_ready, 0));
      }
    }
    if (rank_pf_f16[r]) {
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, R, D_lat, false, 0.0f, Rk.stream);
    } else if (cfg.exact_mode) {
      kern::launch_m5_moe_vtq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
    } else {
      kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
    }
  }

  // Step 3: Wait ONLY for RL.d2h_ready (skipped when lookahead already synchronized & bucketed!)
  const auto s3_t0 = (prof_s3_on || vx_profile_on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (!use_la) {
    VX_CK(cudaSetDevice(RL.dev));
    VX_CK(cudaEventSynchronize(RL.d2h_ready));
  }
  const auto s3_t1 = (prof_s3_on || vx_profile_on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (prof_s3_on) {
    s3_prof.d2h_ms += std::chrono::duration<double, std::milli>(s3_t1 - s3_t0).count();
    ++s3_prof.calls;
  }
  if (!use_la && vx_profile_on && vxp.in_step) {
    vxp.cur_host_sync_us += std::chrono::duration<double, std::micro>(s3_t1 - s3_t0).count();
  }
  const int32_t* top_ids = RL.h_top_ids;
  const float* top_w = RL.h_top_w;
  st.expert_cells += static_cast<uint64_t>(R) * K_top;

  // Step 4: Reap completed background promotions + zero-allocation host bucketing + immediate GPU VRAM-hit launch!
  const bool decode_fast = det_reduce || (R < vtq_grouped_min_r);

  auto exec_vtq_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                            const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                            const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                            const std::vector<float>& cw,
                            const std::vector<int32_t>& g_ff_vec, const std::vector<int32_t>& cell_nb_vec,
                            int ng, int n_cells) {
    const int lff = m.layer_max_ff;
    if (ng <= 0 || n_cells <= 0 || lff <= 0) return;
    const int batch_cells_cap = det_reduce ? Rk.det_cells_cap : Rk.max_cells_cap_f32;
    const bool use_pf_f16 = rank_pf_f16[Rk.rank];
    static const bool kExecCublasBatched = []() -> bool {
      const char* e = std::getenv("VX_M5_RES_CUBLAS_BATCHED");
      return !(e && *e == '0' && e[1] == '\0');
    }();
    static const bool kExecMinNcEnvSet = (std::getenv("VX_M5_VTQ_CUBLAS_MIN_NC") != nullptr);
    const int base_min_nc = use_pf_f16 ? kern::m5_vtq_cublas_min_nc() : 0;
    const bool use_exec_batched =
        use_pf_f16 && !det_reduce && !cfg.exact_mode && kExecCublasBatched && Rk.cublas.usable && (R >= 128);
    const int cublas_min_nc =
        (!kExecMinNcEnvSet && use_exec_batched && base_min_nc > 8) ? 8 : base_min_nc;
    const bool split_cublas = use_pf_f16 && (cublas_min_nc > 0) && Rk.cublas.usable;
    const int nm_cublas_min_nc =
        (!det_reduce && !cfg.exact_mode && m.w_dn_neuron_major && Rk.cublas.usable && (use_pf_f16 || R >= 16))
            ? kern::m5_vtq_nm_cublas_min_nc()
            : 0;
    const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                       : static_cast<const void*>(Rk.d_z_xq);
    static const bool kZcMetaEnabled =
        (parse_m5_tristate_env("VX_M5_ZC_META", std::getenv("VX_M5_ZC_META")) != M5TriState::Off);
    const int32_t* d_g_ff = m.is_ragged ? Rk.d_exp_ff_active : nullptr;
    const int32_t* d_c_nb = m.is_ragged ? Rk.d_exp_cell_nb : nullptr;

    auto run_nm_cublas_one = [&](int k, int mp) {
      const int c_off = Rk.h_exp_starts[mp][k];
      const int nc = Rk.h_exp_starts[mp][k + 1] - c_off;
      const int ff_e = m.is_ragged ? Rk.h_exp_ff_active[mp][k] : lff;
      const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(Rk.h_exp_ptrs_down[mp][k]));
      int done_cells = 0;
      if (!kern::launch_m5_moe_vtq_nm_cublas_down_f16(
              &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat,
              Rk.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff, clamp_c,
              Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off, nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
        if (done_cells < nc) {
          const int32_t* fb_starts = Rk.d_exp_starts + k;
          if (done_cells > 0) {
            if (Rk.cublas.d_fallback_starts) {
              kern::launch_m5_set_i32_pair(Rk.cublas.d_fallback_starts, c_off + done_cells, c_off + nc, Rk.stream);
              fb_starts = Rk.cublas.d_fallback_starts;
            } else {
              kern::launch_m5_set_i32_pair(Rk.d_exp_starts + k, c_off + done_cells, c_off + nc, Rk.stream);
            }
          }
          kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, lff, D_lat, clamp_c, true,
                                          Rk.d_exp_ptrs_down + k, fb_starts,
                                          Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                          Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                          d_g_ff ? (d_g_ff + k) : nullptr);
        }
      }
    };

    auto run_sub_batch = [&](int sub_ng, int sub_cells, int n_mid, int n_cold_up, int mp) {
      if (use_pf_f16) {
        const int n_hot_up = sub_ng - n_cold_up;
        if (use_exec_batched && n_hot_up >= 2 && (D_lat & 127) == 0 && Rk.d_exp_h && Rk.d_exp_h_rot_f16) {
          if (n_cold_up > 0) {
            const int cold_cells = Rk.h_exp_starts[mp][n_cold_up];
            kern::launch_m5_moe_vtq_up_f16(m.vtype_up, n_cold_up, D_lat, lff,
                                           Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                           Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr, d_g_ff);
            if (m.w_dn_neuron_major) {
              const int n_dn_cold = n_cold_up - n_mid;
              if (n_dn_cold > 0) {
                kern::launch_m5_moe_vtq_nm_down(m.vtype_down, n_dn_cold, lff, D_lat, clamp_c, true,
                                                Rk.d_exp_ptrs_down + n_mid, Rk.d_exp_starts + n_mid,
                                                Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                                Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                                d_g_ff ? (d_g_ff + n_mid) : nullptr);
              }
              for (int k = 0; k < n_mid; ++k) run_nm_cublas_one(k, mp);
            } else if (cold_cells > 0) {
              kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cold_cells, lff, true, clamp_c,
                                              Rk.stream, nullptr, d_c_nb);
              kern::launch_m5_moe_vtq_down_f16(m.vtype_down, n_cold_up, lff, D_lat, true,
                                               Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                               Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, d_g_ff);
            }
          }
          struct ExecHotJob {
            int k = 0;
            int ff_e = 0;
            int c_off = 0;
            int nc = 0;
            uint64_t w_up = 0;
            uint64_t w_dn = 0;
          };
          std::vector<ExecHotJob> hot_jobs;
          hot_jobs.reserve(static_cast<size_t>(n_hot_up));
          for (int k = n_cold_up; k < sub_ng; ++k) {
            const int c_off = Rk.h_exp_starts[mp][k];
            const int nc = Rk.h_exp_starts[mp][k + 1] - c_off;
            const int ff_e = m.is_ragged ? Rk.h_exp_ff_active[mp][k] : lff;
            if (nc > 0 && ff_e > 0) {
              hot_jobs.push_back({k, ff_e, c_off, nc, Rk.h_exp_ptrs_up[mp][k], Rk.h_exp_ptrs_down[mp][k]});
            }
          }
          std::sort(hot_jobs.begin(), hot_jobs.end(), [](const ExecHotJob& a, const ExecHotJob& b) {
            if (a.ff_e != b.ff_e) return a.ff_e < b.ff_e;
            if (a.nc != b.nc) return a.nc < b.nc;
            return a.k < b.k;
          });
          const size_t scratch_f32_elems = Rk.exp_h_bytes / sizeof(float);
          std::vector<ExecHotJob> fb_jobs;
          size_t hi = 0;
          while (hi < hot_jobs.size()) {
            const ExecHotJob& j0 = hot_jobs[hi];
            if ((j0.ff_e & 127) != 0) {
              fb_jobs.push_back(j0);
              ++hi;
              continue;
            }
            const int min_ff = j0.ff_e;
            const int min_nc = j0.nc;
            const size_t w0_per_exp = static_cast<size_t>(min_ff) * static_cast<size_t>(D_lat);
            const int max_g0 = static_cast<int>(std::min<size_t>(8ULL, (32ULL << 20) / std::max<size_t>(1ULL, w0_per_exp)));
            if (max_g0 < 2 ||
                static_cast<size_t>(min_nc) * static_cast<size_t>(std::max(min_ff, D_lat)) > scratch_f32_elems) {
              fb_jobs.push_back(j0);
              ++hi;
              continue;
            }
            kern::M5VtqCublasBatchItem items[8]{};
            int g_cnt = 0;
            int n_pad = 0;
            int ff_pad = min_ff;
            const size_t start_hi = hi;
            while (hi < hot_jobs.size() && g_cnt < 8) {
              const ExecHotJob& jc = hot_jobs[hi];
              if ((jc.ff_e & 127) != 0) break;
              if (!m.w_dn_neuron_major && jc.ff_e != min_ff) break;
              if (m.w_dn_neuron_major && jc.ff_e > (min_ff * 5) / 4) break;
              const int next_ff = std::max(ff_pad, jc.ff_e);
              const int next_npad = std::max(n_pad, jc.nc);
              if (g_cnt >= 2 && next_npad > min_nc * 2) break;
              if (static_cast<size_t>(g_cnt + 1) * static_cast<size_t>(next_ff) * static_cast<size_t>(D_lat) >
                  (32ULL << 20)) {
                break;
              }
              const int next_dim = std::max(next_ff, D_lat);
              if (static_cast<size_t>(g_cnt + 1) * static_cast<size_t>(next_npad) * static_cast<size_t>(next_dim) >
                  scratch_f32_elems) {
                break;
              }
              items[g_cnt++] = {jc.w_up, jc.w_dn, jc.c_off, jc.nc, jc.ff_e};
              n_pad = next_npad;
              ff_pad = next_ff;
              ++hi;
            }
            if (g_cnt >= 2) {
              if (!kern::launch_m5_moe_vtq_cublas_batched_up_down_f16(
                      &Rk.cublas, m.vtype_up, m.vtype_down, m.w_dn_neuron_major,
                      items, g_cnt, n_pad, ff_pad, D_lat, clamp_c,
                      Rk.d_z_rot_f16, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                      Rk.d_exp_h, Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream)) {
                for (size_t fi = start_hi; fi < hi; ++fi) fb_jobs.push_back(hot_jobs[fi]);
              }
            } else {
              fb_jobs.push_back(j0);
            }
          }
          for (const ExecHotJob& jb : fb_jobs) {
            const int k = jb.k;
            const int c_off = jb.c_off;
            const int nc = jb.nc;
            const int ff_e = jb.ff_e;
            const auto* w_up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_up));
            const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(jb.w_dn));
            if (!kern::launch_m5_moe_vtq_cublas_up_f16(
                    &Rk.cublas, m.vtype_up, w_up, ff_e, D_lat,
                    Rk.d_z_rot_f16, Rk.d_exp_cell_row + c_off, nc,
                    Rk.d_exp_h, ff_e, Rk.stream)) {
              kern::launch_m5_moe_vtq_up_f16(m.vtype_up, 1, D_lat, lff,
                                             Rk.d_exp_ptrs_up + k, Rk.d_exp_starts + k, Rk.d_exp_cell_row,
                                             Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr,
                                             d_g_ff ? (d_g_ff + k) : nullptr);
              if (m.w_dn_neuron_major) {
                kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, lff, D_lat, clamp_c, true,
                                                Rk.d_exp_ptrs_down + k, Rk.d_exp_starts + k,
                                                Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                                Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                                d_g_ff ? (d_g_ff + k) : nullptr);
              } else {
                kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff),
                                                Rk.d_exp_h_rot_f16 + static_cast<size_t>(c_off) * static_cast<size_t>(lff),
                                                nc, lff, true, clamp_c, Rk.stream, nullptr,
                                                d_c_nb ? (d_c_nb + c_off) : nullptr);
                kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, lff, D_lat, true,
                                                 Rk.d_exp_ptrs_down + k, Rk.d_exp_starts + k,
                                                 Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                                 Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr,
                                                 d_g_ff ? (d_g_ff + k) : nullptr);
              }
            } else if (m.w_dn_neuron_major) {
              int done_cells = 0;
              if (!kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                      &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat,
                      Rk.d_exp_h, ff_e, clamp_c,
                      Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off, nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
                if (done_cells < nc && Rk.cublas.d_fallback_starts) {
                  kern::launch_m5_set_i32_pair(Rk.cublas.d_fallback_starts, done_cells, nc, Rk.stream);
                  kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, ff_e, D_lat, clamp_c, true,
                                                  Rk.d_exp_ptrs_down + k, Rk.cublas.d_fallback_starts,
                                                  Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                                  Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false, nullptr);
                }
              }
            } else {
              kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, nc, ff_e, true, clamp_c, Rk.stream);
              int done_cells = 0;
              if (!kern::launch_m5_moe_vtq_cublas_down_f16(
                      &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat,
                      Rk.d_exp_h_rot_f16, ff_e, Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                      nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
                if (done_cells < nc && Rk.cublas.d_fallback_starts) {
                  kern::launch_m5_set_i32_pair(Rk.cublas.d_fallback_starts, done_cells, nc, Rk.stream);
                  kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, ff_e, D_lat, true,
                                                   Rk.d_exp_ptrs_down + k, Rk.cublas.d_fallback_starts,
                                                   Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off,
                                                   Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, nullptr);
                }
              }
            }
          }
          return;
        }
        if (n_cold_up > 0) {
          kern::launch_m5_moe_vtq_up_f16(m.vtype_up, n_cold_up, D_lat, lff,
                                         Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                         Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr, d_g_ff);
        }
        for (int k = n_cold_up; k < sub_ng; ++k) {
          const int c_off = Rk.h_exp_starts[mp][k];
          const int nc = Rk.h_exp_starts[mp][k + 1] - c_off;
          const int ff_e = m.is_ragged ? Rk.h_exp_ff_active[mp][k] : lff;
          const auto* w_up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(Rk.h_exp_ptrs_up[mp][k]));
          if (!kern::launch_m5_moe_vtq_cublas_up_f16(
                  &Rk.cublas, m.vtype_up, w_up, ff_e, D_lat,
                  Rk.d_z_rot_f16, Rk.d_exp_cell_row + c_off, nc,
                  Rk.d_exp_h + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff, Rk.stream)) {
            kern::launch_m5_moe_vtq_up_f16(m.vtype_up, 1, D_lat, lff,
                                           Rk.d_exp_ptrs_up + k, Rk.d_exp_starts + k, Rk.d_exp_cell_row,
                                           Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, nullptr,
                                           d_g_ff ? (d_g_ff + k) : nullptr);
          }
        }
        if (m.w_dn_neuron_major) {
          if (nm_cublas_min_nc == 0) {
            // Wave 6C-2.3: Split hot (nc>=48, small count -> ks=10..16!) from cold (nc<=32, LPT -> ks=2..4!)
            // so heavy un-chunked hot experts NEVER stall the tail wave at ks=1!
            const int n_hot = sub_ng - n_cold_up;
            if (n_hot > 0) {
              kern::launch_m5_moe_vtq_nm_down(m.vtype_down, n_hot, lff, D_lat, clamp_c, true,
                                              Rk.d_exp_ptrs_down + n_cold_up, Rk.d_exp_starts + n_cold_up,
                                              Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                              Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                              d_g_ff ? (d_g_ff + n_cold_up) : nullptr);
            }
            if (n_cold_up > 0) {
              kern::launch_m5_moe_vtq_nm_down(m.vtype_down, n_cold_up, lff, D_lat, clamp_c, true,
                                              Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                                              Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                              Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false, d_g_ff);
            }
          } else {
            const int n_dn_cold = n_cold_up - n_mid;
            if (n_dn_cold > 0) {
              kern::launch_m5_moe_vtq_nm_down(m.vtype_down, n_dn_cold, lff, D_lat, clamp_c, true,
                                              Rk.d_exp_ptrs_down + n_mid, Rk.d_exp_starts + n_mid,
                                              Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                              Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                              d_g_ff ? (d_g_ff + n_mid) : nullptr);
            }
            for (int k = 0; k < n_mid; ++k) {
              run_nm_cublas_one(k, mp);
            }
            for (int k = n_cold_up; k < sub_ng; ++k) {
              const int nc = Rk.h_exp_starts[mp][k + 1] - Rk.h_exp_starts[mp][k];
              if (nc >= nm_cublas_min_nc) {
                run_nm_cublas_one(k, mp);
              } else {
                kern::launch_m5_moe_vtq_nm_down(m.vtype_down, 1, lff, D_lat, clamp_c, true,
                                                Rk.d_exp_ptrs_down + k, Rk.d_exp_starts + k,
                                                Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                                Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, false,
                                                d_g_ff ? (d_g_ff + k) : nullptr);
              }
            }
          }
          return;
        }
        kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, sub_cells, lff, true, clamp_c,
                                        Rk.stream, nullptr, d_c_nb);
        if (n_cold_up > 0) {
          kern::launch_m5_moe_vtq_down_f16(m.vtype_down, n_cold_up, lff, D_lat, true,
                                           Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                           Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr, d_g_ff);
        }
        for (int k = n_cold_up; k < sub_ng; ++k) {
          const int c_off = Rk.h_exp_starts[mp][k];
          const int nc = Rk.h_exp_starts[mp][k + 1] - c_off;
          const int ff_e = m.is_ragged ? Rk.h_exp_ff_active[mp][k] : lff;
          const auto* w_dn = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(Rk.h_exp_ptrs_down[mp][k]));
          int done_cells = 0;
          if (!kern::launch_m5_moe_vtq_cublas_down_f16(
                  &Rk.cublas, m.vtype_down, w_dn, ff_e, D_lat,
                  Rk.d_exp_h_rot_f16 + static_cast<size_t>(c_off) * static_cast<size_t>(lff), lff,
                  Rk.d_exp_cell_row + c_off, Rk.d_exp_cell_w + c_off, nc, Rk.d_ar_buf, Rk.stream, &done_cells)) {
            if (done_cells < nc) {
              const int32_t* fb_starts = Rk.d_exp_starts + k;
              if (done_cells > 0) {
                if (Rk.cublas.d_fallback_starts) {
                  kern::launch_m5_set_i32_pair(Rk.cublas.d_fallback_starts, c_off + done_cells, c_off + nc, Rk.stream);
                  fb_starts = Rk.cublas.d_fallback_starts;
                } else {
                  kern::launch_m5_set_i32_pair(Rk.d_exp_starts + k, c_off + done_cells, c_off + nc, Rk.stream);
                }
              }
              kern::launch_m5_moe_vtq_down_f16(m.vtype_down, 1, lff, D_lat, true,
                                               Rk.d_exp_ptrs_down + k, fb_starts,
                                               Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                               Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream, nullptr,
                                               d_g_ff ? (d_g_ff + k) : nullptr);
            }
          }
        }
        return;
      }
      kern::launch_m5_moe_vtq_up(m.vtype_up, sub_ng, D_lat, lff, cfg.exact_mode,
                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                 z_act, Rk.d_exp_h, Rk.stream, nullptr, decode_fast, d_g_ff);
      if (m.w_dn_neuron_major) {
        if (det_reduce) {
          kern::launch_m5_moe_vtq_nm_down(m.vtype_down, sub_ng, lff, D_lat, clamp_c, false,
                                          Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                          Rk.d_exp_h, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast, d_g_ff);
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream);
        } else {
          const int n_dn_cold = sub_ng - n_mid;
          if (n_dn_cold > 0) {
            kern::launch_m5_moe_vtq_nm_down(m.vtype_down, n_dn_cold, lff, D_lat, clamp_c, true,
                                            Rk.d_exp_ptrs_down + n_mid, Rk.d_exp_starts + n_mid,
                                            Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                            Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast,
                                            d_g_ff ? (d_g_ff + n_mid) : nullptr);
          }
          for (int k = 0; k < n_mid; ++k) {
            run_nm_cublas_one(k, mp);
          }
        }
      } else {
        const void* h_act = nullptr;
        if (cfg.exact_mode) {
          kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, lff, true, clamp_c,
                                          Rk.stream, nullptr, d_c_nb);
          h_act = Rk.d_exp_h_rot;
        } else {
          kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, lff, clamp_c,
                                                  Rk.stream, nullptr, d_c_nb);
          h_act = Rk.d_exp_hq;
        }
        if (det_reduce) {
          kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, lff, D_lat, cfg.exact_mode, false,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       h_act, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast, d_g_ff);
          kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                           Rk.d_ar_buf, Rk.stream);
        } else {
          kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, lff, D_lat, cfg.exact_mode, true,
                                       Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                       h_act, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast, d_g_ff);
        }
      }
    };

    int g0 = 0;
    while (g0 < ng) {
      int g1 = g0;
      const int c_base = starts[static_cast<size_t>(g0)];
      while (g1 < ng && (starts[static_cast<size_t>(g1 + 1)] - c_base) <= batch_cells_cap) ++g1;
      if (g1 == g0) {
        const int c_end = starts[static_cast<size_t>(g0 + 1)];
        for (int cb = c_base; cb < c_end; cb += batch_cells_cap) {
          const int cn = std::min(batch_cells_cap, c_end - cb);
          const int mp = Rk.meta_parity;
          Rk.meta_parity ^= 1;
          if (Rk.meta_inflight[mp]) {
            VX_CK(cudaEventSynchronize(Rk.meta_done[mp]));
            Rk.meta_inflight[mp] = false;
          }
          Rk.h_exp_ptrs_up[mp][0] = p_up[static_cast<size_t>(g0)];
          Rk.h_exp_ptrs_down[mp][0] = p_dn[static_cast<size_t>(g0)];
          Rk.h_exp_starts[mp][0] = 0;
          Rk.h_exp_starts[mp][1] = cn;
          std::memcpy(Rk.h_exp_cell_row[mp], crow.data() + cb, static_cast<size_t>(cn) * sizeof(int32_t));
          std::memcpy(Rk.h_exp_cell_w[mp], cw.data() + cb, static_cast<size_t>(cn) * sizeof(float));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[mp], sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[mp], sizeof(uint64_t), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[mp], 2 * sizeof(int32_t), cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[mp], static_cast<size_t>(cn) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, Rk.stream));
          VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[mp], static_cast<size_t>(cn) * sizeof(float),
                                cudaMemcpyHostToDevice, Rk.stream));
          if (m.is_ragged) {
            Rk.h_exp_ff_active[mp][0] = g_ff_vec[static_cast<size_t>(g0)];
            std::memcpy(Rk.h_exp_cell_nb[mp], cell_nb_vec.data() + cb, static_cast<size_t>(cn) * sizeof(int32_t));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_ff_active, Rk.h_exp_ff_active[mp], sizeof(int32_t),
                                  cudaMemcpyHostToDevice, Rk.stream));
            VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_nb, Rk.h_exp_cell_nb[mp], static_cast<size_t>(cn) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, Rk.stream));
          }
          VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
          Rk.meta_inflight[mp] = true;
          const bool hot_up = split_cublas && cn >= cublas_min_nc;
          const bool hot_dn_mid = !hot_up && (nm_cublas_min_nc > 0) && (cn >= nm_cublas_min_nc);
          const int n_mid = hot_dn_mid ? 1 : 0;
          const int n_cold_up = hot_up ? 0 : 1;
          run_sub_batch(1, cn, n_mid, n_cold_up, mp);
        }
        g0 = g0 + 1;
        continue;
      }

      const int sub_ng = g1 - g0;
      const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
      // Cycle 3B: 64-slot HBM2 VRAM Packed Single-Memcpy Metadata Ring (!use_pf_f16 && small batch).
      // Packs all 7 metadata arrays tightly (~68..420 B) -> 1 single cudaMemcpyAsync(HtoD) into L2-cached HBM2!
      // Eliminates 7x tiny HtoD copies, 2-slot host stalls, AND Volta sm_70 PCIe mapped-read latency!
      if (kZcMetaEnabled && !use_pf_f16 && Rk.h_zc_meta && Rk.d_zc_meta &&
          sub_ng <= RankCtx::kZcMetaMaxNg && sub_cells <= RankCtx::kZcMetaMaxCells &&
          (nm_cublas_min_nc == 0 || det_reduce)) {
        const int zs = Rk.zc_meta_pos;
        Rk.zc_meta_pos = (zs + 1) & (RankCtx::kZcMetaSlots - 1);
        if (Rk.zc_meta_inflight[zs]) {
          VX_CK(cudaEventSynchronize(Rk.zc_meta_done[zs]));
          Rk.zc_meta_inflight[zs] = false;
        }
        uint8_t* hbase = Rk.h_zc_meta[zs].raw;
        uint8_t* dbase = Rk.d_zc_meta[zs].raw;
        const size_t b_up = static_cast<size_t>(sub_ng) * sizeof(uint64_t);
        const size_t b_dn = static_cast<size_t>(sub_ng) * sizeof(uint64_t);
        const size_t b_st = static_cast<size_t>(sub_ng + 1) * sizeof(int32_t);
        const size_t b_row = static_cast<size_t>(sub_cells) * sizeof(int32_t);
        const size_t b_w = static_cast<size_t>(sub_cells) * sizeof(float);
        const size_t b_ff = m.is_ragged ? (static_cast<size_t>(sub_ng) * sizeof(int32_t)) : 0u;
        const size_t b_nb = m.is_ragged ? (static_cast<size_t>(sub_cells) * sizeof(int32_t)) : 0u;
        const size_t o_up = 0u;
        const size_t o_dn = o_up + b_up;
        const size_t o_st = o_dn + b_dn;
        const size_t o_row = o_st + b_st;
        const size_t o_w = o_row + b_row;
        const size_t o_ff = o_w + b_w;
        const size_t o_nb = o_ff + b_ff;
        const size_t tot_b = o_nb + b_nb;
        std::memcpy(hbase + o_up, p_up.data() + g0, b_up);
        std::memcpy(hbase + o_dn, p_dn.data() + g0, b_dn);
        int32_t* h_st = reinterpret_cast<int32_t*>(hbase + o_st);
        for (int i = 0; i <= sub_ng; ++i) h_st[i] = starts[static_cast<size_t>(g0 + i)] - c_base;
        std::memcpy(hbase + o_row, crow.data() + c_base, b_row);
        std::memcpy(hbase + o_w, cw.data() + c_base, b_w);
        if (m.is_ragged) {
          std::memcpy(hbase + o_ff, g_ff_vec.data() + g0, b_ff);
          std::memcpy(hbase + o_nb, cell_nb_vec.data() + c_base, b_nb);
        }
        VX_CK(cudaMemcpyAsync(dbase, hbase, tot_b, cudaMemcpyHostToDevice, Rk.stream));
        const uint64_t* d_up_p = reinterpret_cast<const uint64_t*>(dbase + o_up);
        const uint64_t* d_dn_p = reinterpret_cast<const uint64_t*>(dbase + o_dn);
        const int32_t* d_st_p = reinterpret_cast<const int32_t*>(dbase + o_st);
        const int32_t* d_row_p = reinterpret_cast<const int32_t*>(dbase + o_row);
        const float* d_w_p = reinterpret_cast<const float*>(dbase + o_w);
        const int32_t* zc_g_ff = m.is_ragged ? reinterpret_cast<const int32_t*>(dbase + o_ff) : nullptr;
        const int32_t* zc_c_nb = m.is_ragged ? reinterpret_cast<const int32_t*>(dbase + o_nb) : nullptr;
        kern::launch_m5_moe_vtq_up(m.vtype_up, sub_ng, D_lat, lff, cfg.exact_mode,
                                   d_up_p, d_st_p, d_row_p,
                                   z_act, Rk.d_exp_h, Rk.stream, nullptr, decode_fast, zc_g_ff);
        if (m.w_dn_neuron_major) {
          if (det_reduce) {
            kern::launch_m5_moe_vtq_nm_down(m.vtype_down, sub_ng, lff, D_lat, clamp_c, false,
                                            d_dn_p, d_st_p, d_row_p, d_w_p,
                                            Rk.d_exp_h, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast, zc_g_ff);
            kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, d_row_p, sub_cells, R, D_lat,
                                             Rk.d_ar_buf, Rk.stream);
          } else {
            kern::launch_m5_moe_vtq_nm_down(m.vtype_down, sub_ng, lff, D_lat, clamp_c, true,
                                            d_dn_p, d_st_p, d_row_p, d_w_p,
                                            Rk.d_exp_h, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast, zc_g_ff);
          }
        } else {
          const void* h_act = nullptr;
          if (cfg.exact_mode) {
            kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, lff, true, clamp_c,
                                            Rk.stream, nullptr, zc_c_nb);
            h_act = Rk.d_exp_h_rot;
          } else {
            kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, lff, clamp_c,
                                                    Rk.stream, nullptr, zc_c_nb);
            h_act = Rk.d_exp_hq;
          }
          if (det_reduce) {
            kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, lff, D_lat, cfg.exact_mode, false,
                                         d_dn_p, d_st_p, d_row_p, d_w_p,
                                         h_act, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast, zc_g_ff);
            kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, d_row_p, sub_cells, R, D_lat,
                                             Rk.d_ar_buf, Rk.stream);
          } else {
            kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, lff, D_lat, cfg.exact_mode, true,
                                         d_dn_p, d_st_p, d_row_p, d_w_p,
                                         h_act, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast, zc_g_ff);
          }
        }
        VX_CK(cudaEventRecord(Rk.zc_meta_done[zs], Rk.stream));
        Rk.zc_meta_inflight[zs] = true;
        g0 = g1;
        continue;
      }
      const int mp = Rk.meta_parity;
      Rk.meta_parity ^= 1;
      if (Rk.meta_inflight[mp]) {
        VX_CK(cudaEventSynchronize(Rk.meta_done[mp]));
        Rk.meta_inflight[mp] = false;
      }

      int out_ng = sub_ng;
      int n_mid = 0;
      int n_cold_up = sub_ng;
      if ((use_pf_f16 || nm_cublas_min_nc > 0) && !det_reduce) {
        // Wave 3.4 + Wave 6B Rank #8 + Wave 6C-2.1: Zero-alloc persistent packing workspace.
        // Decouples W_dn VTQ_NM cuBLAS cutoff (default 8) from W_up Quadpair cuBLAS cutoff (default 48)
        // while preserving heaviest-first LPT order across [mid (8..47) | cold (1..7)] for W_up!
        s3_vtq_mid.clear();
        s3_vtq_cold.clear();
        s3_vtq_hot.clear();
        int extra_budget = use_pf_f16 ? std::max(0, E - sub_ng) : 0;
        for (int g = g0; g < g1; ++g) {
          const int s0 = starts[static_cast<size_t>(g)];
          const int cn = starts[static_cast<size_t>(g + 1)] - s0;
          const int ff_e = m.is_ragged ? g_ff_vec[static_cast<size_t>(g)] : lff;
          if (split_cublas && cn >= cublas_min_nc) {
            s3_vtq_hot.push_back({g, 0, s0, cn, ff_e});
          } else if (nm_cublas_min_nc > 0 && cn >= nm_cublas_min_nc) {
            if (use_pf_f16 && cn > 32 && extra_budget > 0) {
              const int n_chunks = std::min((cn + 31) / 32, 1 + extra_budget);
              if (cn / n_chunks >= nm_cublas_min_nc) {
                extra_budget -= (n_chunks - 1);
                const int base_sz = cn / n_chunks;
                const int rem_sz = cn % n_chunks;
                int cur_s = s0;
                for (int ci = 0; ci < n_chunks; ++ci) {
                  const int csz = base_sz + (ci < rem_sz ? 1 : 0);
                  s3_vtq_mid.push_back({g, 0, cur_s, csz, ff_e});
                  cur_s += csz;
                }
              } else {
                s3_vtq_mid.push_back({g, 0, s0, cn, ff_e});
              }
            } else {
              s3_vtq_mid.push_back({g, 0, s0, cn, ff_e});
            }
          } else if (use_pf_f16 && cn > 32 && extra_budget > 0) {
            const int n_chunks = std::min((cn + 31) / 32, 1 + extra_budget);
            extra_budget -= (n_chunks - 1);
            const int base_sz = cn / n_chunks;
            const int rem_sz = cn % n_chunks;
            int cur_s = s0;
            for (int ci = 0; ci < n_chunks; ++ci) {
              const int csz = base_sz + (ci < rem_sz ? 1 : 0);
              s3_vtq_cold.push_back({g, 0, cur_s, csz, ff_e});
              cur_s += csz;
            }
          } else {
            s3_vtq_cold.push_back({g, 0, s0, cn, ff_e});
          }
        }
        auto lpt_cmp = [](const VtqPackItem& a, const VtqPackItem& b) {
          const int64_t wa = static_cast<int64_t>(a.ff) * static_cast<int64_t>((a.nc + 7) >> 3);
          const int64_t wb = static_cast<int64_t>(b.ff) * static_cast<int64_t>((b.nc + 7) >> 3);
          if (wa != wb) return wa > wb;
          if (a.nc != b.nc) return a.nc > b.nc;
          return a.le < b.le;
        };
        if (s3_vtq_mid.size() > 1) std::sort(s3_vtq_mid.begin(), s3_vtq_mid.end(), lpt_cmp);
        if (use_pf_f16 && s3_vtq_cold.size() > 1) std::sort(s3_vtq_cold.begin(), s3_vtq_cold.end(), lpt_cmp);
        if (use_pf_f16 && s3_vtq_hot.size() > 1) std::sort(s3_vtq_hot.begin(), s3_vtq_hot.end(), lpt_cmp);
        n_mid = static_cast<int>(s3_vtq_mid.size());
        n_cold_up = n_mid + static_cast<int>(s3_vtq_cold.size());
        out_ng = n_cold_up + static_cast<int>(s3_vtq_hot.size());
        int dst_k = 0;
        int cpos = 0;
        Rk.h_exp_starts[mp][0] = 0;
        auto emit_item = [&](const VtqPackItem& it) {
          Rk.h_exp_ptrs_up[mp][dst_k] = p_up[static_cast<size_t>(it.le)];
          Rk.h_exp_ptrs_down[mp][dst_k] = p_dn[static_cast<size_t>(it.le)];
          std::memcpy(Rk.h_exp_cell_row[mp] + cpos, crow.data() + it.c0, static_cast<size_t>(it.nc) * sizeof(int32_t));
          std::memcpy(Rk.h_exp_cell_w[mp] + cpos, cw.data() + it.c0, static_cast<size_t>(it.nc) * sizeof(float));
          if (m.is_ragged) {
            Rk.h_exp_ff_active[mp][dst_k] = it.ff;
            std::memcpy(Rk.h_exp_cell_nb[mp] + cpos, cell_nb_vec.data() + it.c0,
                        static_cast<size_t>(it.nc) * sizeof(int32_t));
          }
          cpos += it.nc;
          ++dst_k;
          Rk.h_exp_starts[mp][dst_k] = cpos;
        };
        for (const auto& it : s3_vtq_mid) emit_item(it);
        for (const auto& it : s3_vtq_cold) emit_item(it);
        for (const auto& it : s3_vtq_hot) emit_item(it);
      } else {
        std::memcpy(Rk.h_exp_ptrs_up[mp], p_up.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
        std::memcpy(Rk.h_exp_ptrs_down[mp], p_dn.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
        for (int i = 0; i <= sub_ng; ++i) Rk.h_exp_starts[mp][i] = starts[static_cast<size_t>(g0 + i)] - c_base;
        std::memcpy(Rk.h_exp_cell_row[mp], crow.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t));
        std::memcpy(Rk.h_exp_cell_w[mp], cw.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(float));
        if (m.is_ragged) {
          std::memcpy(Rk.h_exp_ff_active[mp], g_ff_vec.data() + g0, static_cast<size_t>(sub_ng) * sizeof(int32_t));
          std::memcpy(Rk.h_exp_cell_nb[mp], cell_nb_vec.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t));
        }
      }

      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[mp], static_cast<size_t>(out_ng) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[mp], static_cast<size_t>(out_ng) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[mp], static_cast<size_t>(out_ng + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[mp], static_cast<size_t>(sub_cells) * sizeof(float),
                            cudaMemcpyHostToDevice, Rk.stream));
      if (m.is_ragged) {
        VX_CK(cudaMemcpyAsync(Rk.d_exp_ff_active, Rk.h_exp_ff_active[mp], static_cast<size_t>(out_ng) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_nb, Rk.h_exp_cell_nb[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
      Rk.meta_inflight[mp] = true;

      run_sub_batch(out_ng, sub_cells, n_mid, n_cold_up, mp);
      g0 = g1;
    }
  };

  for (int r = r_beg; r < all_r_end; ++r) {
    s3_rank_off_les[r].clear();
    s3_rank_res_les[r].clear();
  }
  auto& rank_off_les = s3_rank_off_les;
  bool ra_ran[kMaxWorld] = {};
  int promo_cand_le[kMaxWorld];
  int promo_vic_slot[kMaxWorld];
  int promo_vic_cls[kMaxWorld];
  for (int r = r_beg; r < all_r_end; ++r) {
    promo_cand_le[r] = -1;
    promo_vic_slot[r] = -1;
    promo_vic_cls[r] = -1;
  }

  bool remote_ran = la_remote_kicked && (la_remote_rp >= 0);
  int remote_rp = la_remote_rp;
  int remote_res_row_off = 0;
  int remote_res_rows = la_remote_2slice ? la_remote_slice_half : R;
  AsyncRemoteGuard remote_wait_guard{remote_aux.get(), false};

  // Launch PCIe EP-Aux ranks BEFORE NVLink ranks so slower PCIe aux GPUs start immediately while NVLink queues up!
  int hit_launch_order[kMaxWorld] = {};
  int n_hit_order = 0;
  if (use_ep_aux) {
    for (int ar = ep_aux_beg(); ar < all_r_end; ++ar) hit_launch_order[n_hit_order++] = ar;
  }
  for (int r = r_beg; r < r_end; ++r) hit_launch_order[n_hit_order++] = r;
  const int split_oi = (n_hit_order > 0) ? ((n_hit_order - 1) / 2) : 0;

  if (use_la) {
    // Lookahead already bucketed hosts & started RemoteAux + CPU MoE concurrently; enqueue VRAM hits on ALL local GPUs now!
    for (int oi = 0; oi < n_hit_order; ++oi) {
      const int r = hit_launch_order[oi];
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      s3_res_up.clear();
      s3_res_dn.clear();
      s3_res_st.clear();
      s3_res_st.push_back(0);
      s3_res_row.clear();
      s3_res_w.clear();
      s3_res_ff.clear();
      s3_res_cell_nb.clear();
      for (int le : sc_la.rank_res_les[r]) {
        const uint8_t* du = m.dev_up(le);
        const uint8_t* dd = m.dev_down(le);
        const int ffe = m.exp_ff_loc(le);
        if (!du || !dd || ffe <= 0) continue;
        const int ge = m.e0 + le;
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        const int b = s3_e_off[static_cast<size_t>(ge)];
        s3_res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
        s3_res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));
        s3_res_ff.push_back(ffe);
        const int nb_e = ffe >> 7;
        for (int i = 0; i < cnt; ++i) {
          s3_res_row.push_back(s3_all_row[static_cast<size_t>(b + i)]);
          s3_res_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
          if (m.is_ragged) s3_res_cell_nb.push_back(nb_e);
        }
        s3_res_st.push_back(static_cast<int32_t>(s3_res_row.size()));
      }
      if (!s3_res_up.empty()) {
        if (Rk.is_ep_aux) ra_ran[r] = true;
        exec_vtq_batch(Rk, m, s3_res_up, s3_res_dn, s3_res_st, s3_res_row, s3_res_w, s3_res_ff, s3_res_cell_nb,
                       static_cast<int>(s3_res_up.size()), static_cast<int>(s3_res_row.size()));
      }
      promo_cand_le[r] = sc_la.promo_cand_le[r];
      promo_vic_slot[r] = sc_la.promo_vic_slot[r];
      promo_vic_cls[r] = sc_la.promo_vic_cls[r];
      if (promo_cand_le[r] >= 0 && promo_vic_slot[r] >= 0) {
        VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
      }
      // Wave 6B Rank #8: Mid-way through local hit launches, receive RemoteAux Slice 0 & kick Slice 1!
      if (la_remote_2slice && oi == split_oi) {
        if (remote_ran) {
          la_remote_guard.active = false;
          bool resp_is_fp16 = false;
          std::string ra_err;
          if (!remote_aux->wait_and_receive(&resp_is_fp16, &ra_err)) {
            fail_device(-1, "mistral5: remote-aux EXEC Slice 0 failed at layer {} (session closed): {}", layer_idx, ra_err);
          }
          if (vx_profile_on && vxp.in_step) {
            vxp.cur_ra_send_us += remote_aux->last_rpc_send_us();
            vxp.cur_ra_wait_us += remote_aux->last_rpc_wait_us();
            vxp.cur_ra_worker_us += remote_aux->last_rpc_worker_us();
          }
          VX_CK(cudaSetDevice(RL.dev));
          const size_t s0_elems = static_cast<size_t>(la_remote_slice_half) * static_cast<size_t>(D_lat);
          if (resp_is_fp16) {
            VX_CK(cudaMemcpyAsync(RL.d_remote_z_out_f16, RL.h_remote_z_out[remote_rp], s0_elems * sizeof(__half),
                                  cudaMemcpyHostToDevice, RL.stream));
            VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
            RL.remote_h2d_inflight[remote_rp] = true;
            kern::launch_m5_add_f16_inplace(RL.d_ar_buf, RL.d_remote_z_out_f16, static_cast<int64_t>(s0_elems), RL.stream);
          } else {
            VX_CK(cudaMemcpyAsync(RL.d_remote_z_out, RL.h_remote_z_out[remote_rp], s0_elems * sizeof(float),
                                  cudaMemcpyHostToDevice, RL.stream));
            VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
            RL.remote_h2d_inflight[remote_rp] = true;
            kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_remote_z_out, static_cast<int64_t>(s0_elems), RL.stream);
          }
          remote_ran = false;
        }
        if (!sc_la.s3_remote_groups_s1.empty()) {
          const int r1_rows = R - la_remote_slice_half;
          remote_rp = RL.remote_out_parity;
          RL.remote_out_parity ^= 1;
          if (RL.remote_h2d_inflight[remote_rp]) {
            VX_CK(cudaSetDevice(RL.dev));
            const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            VX_CK(cudaEventSynchronize(RL.remote_h2d_done[remote_rp]));
            if (vx_profile_on && vxp.in_step) {
              vxp.cur_host_sync_us +=
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
            }
            RL.remote_h2d_inflight[remote_rp] = false;
          }
          const uint16_t* z_f16_s1 = la_remote_z_f16_ok
              ? (RL.h_z_in_f16 + static_cast<size_t>(la_remote_slice_half) * static_cast<size_t>(D_lat))
              : nullptr;
          const float* z_f32_s1 = RL.h_cpu_z_in + static_cast<size_t>(la_remote_slice_half) * static_cast<size_t>(D_lat);
          const bool use_pf_f16_s1 = vtq_prefill_f16 && (r1_rows >= 64);
          remote_ran = true;
          remote_wait_guard.active = true;
          remote_res_row_off = la_remote_slice_half;
          remote_res_rows = r1_rows;
          remote_aux->dispatch_async(layer_idx, r1_rows, D_lat, z_f32_s1,
                                     sc_la.s3_remote_groups_s1.data(), static_cast<int>(sc_la.s3_remote_groups_s1.size()),
                                     sc_la.s3_remote_rows_s1.data(), sc_la.s3_remote_w_s1.data(),
                                     static_cast<int>(sc_la.s3_remote_rows_s1.size()),
                                     /*exact_mode=*/false, /*det_reduce=*/false, use_pf_f16_s1,
                                     RL.h_remote_z_out[remote_rp], z_f16_s1);
        }
      }
    }
  } else {
    // Bucket assignments by global expert id [0..E) once on host (reusable vectors, zero allocs!)
    const int n_tot_cells = R * K_top;
    s3_e_cnt.assign(static_cast<size_t>(E), 0);
    for (int i = 0; i < n_tot_cells; ++i) {
      const int32_t e = top_ids[i];
      if (e >= 0 && e < E) ++s3_e_cnt[static_cast<size_t>(e)];
    }
    s3_e_off.resize(static_cast<size_t>(E + 1));
    s3_e_off[0] = 0;
    for (int e = 0; e < E; ++e) {
      s3_e_off[static_cast<size_t>(e + 1)] = s3_e_off[static_cast<size_t>(e)] + s3_e_cnt[static_cast<size_t>(e)];
    }
    s3_cur_pos = s3_e_off;
    s3_all_row.resize(static_cast<size_t>(n_tot_cells));
    s3_all_w.resize(static_cast<size_t>(n_tot_cells));
    for (int row = 0; row < R; ++row) {
      for (int k = 0; k < K_top; ++k) {
        const int idx = row * K_top + k;
        const int32_t e = top_ids[idx];
        if (e >= 0 && e < E) {
          const int32_t p = s3_cur_pos[static_cast<size_t>(e)]++;
          s3_all_row[static_cast<size_t>(p)] = row;
          s3_all_w[static_cast<size_t>(p)] = top_w[idx];
        }
      }
    }

    // Reap completed async promotions (non-blocking during decode/verify, blocking before prefill/det).
    for (int r = r_beg; r < all_r_end; ++r) {
      reap_rank_promo(ranks[static_cast<size_t>(r)], !allow_promo);
    }

    s3_remote_groups.clear();
    s3_remote_rows.clear();
    s3_remote_w.clear();
    auto& rank_res_les = s3_rank_res_les;

    // Phase 4a: Classify ALL local ranks + collect RemoteAux groups FIRST so RemoteAux RDMA flies BEFORE local GPU launches!
    for (int r = r_beg; r < all_r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const bool has_cache = !m.vram_slot.empty();
      if (has_cache) {
        ++m.cache_tick;
        if (allow_promo && (m.cache_tick & 4095u) == 0u) {
          for (int le = 0; le < m.E_l; ++le) m.exp_hits[static_cast<size_t>(le)] >>= 1;
        }
      }
      if (allow_promo && has_cache) s3_active_le.assign(static_cast<size_t>(m.E_l), 0u);

      for (int le = 0; le < m.E_l; ++le) {
        const int ge = m.e0 + le;
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        if (cnt == 0) continue;
        const int ffe = m.exp_ff_loc(le);
        if (ffe <= 0) continue;
        if (has_cache) {
          m.exp_hits[static_cast<size_t>(le)] += 1u;
          m.exp_last_used[static_cast<size_t>(le)] = m.cache_tick;
          if (allow_promo) s3_active_le[static_cast<size_t>(le)] = 1u;
        }
        if (m.dev_up(le) != nullptr) {
          s3_cache_hits += static_cast<uint64_t>(cnt);
          rank_res_les[r].push_back(le);
        } else if (m.is_remote(le)) {
          s3_cache_hits += static_cast<uint64_t>(cnt);
          const int b = s3_e_off[static_cast<size_t>(ge)];
          const int32_t c_off = static_cast<int32_t>(s3_remote_rows.size());
          for (int i = 0; i < cnt; ++i) {
            s3_remote_rows.push_back(s3_all_row[static_cast<size_t>(b + i)]);
            s3_remote_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
          }
          s3_remote_groups.push_back({ge, c_off, cnt, 0});
        } else {
          s3_cache_misses += static_cast<uint64_t>(cnt);
          rank_off_les[r].push_back(le);
        }
      }

      // Select at most 1 promotion candidate for async background copy AFTER CPU MoE finishes.
      if (allow_promo && has_cache && !Rk.promo_inflight && !rank_off_les[r].empty()) {
        if (m.is_ragged) {
          if (!m.dyn_classes.empty()) {
            int best_le = -1, best_cls = -1, best_cnt = 0;
            uint32_t best_hits = 0;
            double best_score = -1.0;
            for (int le : rank_off_les[r]) {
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
          }
        } else if (m.n_res > 0) {
          int best_le = -1;
          uint32_t best_hits = 0;
          int best_cnt = 0;
          for (int le : rank_off_les[r]) {
            const uint32_t h = m.exp_hits[static_cast<size_t>(le)];
            const int c = s3_e_cnt[static_cast<size_t>(m.e0 + le)];
            if (best_le < 0 || h > best_hits || (h == best_hits && c > best_cnt)) {
              best_le = le;
              best_hits = h;
              best_cnt = c;
            }
          }
          int vic_slot = -1;
          bool vic_empty = false;
          uint32_t vic_hits = std::numeric_limits<uint32_t>::max();
          uint64_t vic_lru = std::numeric_limits<uint64_t>::max();
          for (int s = 0; s < m.n_res; ++s) {
            const int oe = m.slot_exp[static_cast<size_t>(s)];
            if (oe < 0) {
              vic_slot = s;
              vic_empty = true;
              vic_hits = 0u;
              break;
            }
            if (s3_active_le[static_cast<size_t>(oe)]) continue;
            const uint32_t oh = m.exp_hits[static_cast<size_t>(oe)];
            const uint64_t ol = m.exp_last_used[static_cast<size_t>(oe)];
            if (vic_slot < 0 || oh < vic_hits || (oh == vic_hits && ol < vic_lru)) {
              vic_slot = s;
              vic_hits = oh;
              vic_lru = ol;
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

    // Phase 4b: Kick RemoteAux RPC IMMEDIATELY BEFORE local GPU launches (maximizes overlap!).
    if (!s3_remote_groups.empty()) {
      if (!layer_has_remote || !remote_aux || !remote_aux->is_ready()) {
        const std::string detail = (remote_aux && !remote_aux->last_error().empty()) ? remote_aux->last_error() : "disconnected";
        fail_device(-1, "mistral5: remote-aux session unavailable at layer {}: {}", layer_idx, detail);
      }
      remote_rp = RL.remote_out_parity;
      RL.remote_out_parity ^= 1;
      if (RL.remote_h2d_inflight[remote_rp]) {
        VX_CK(cudaSetDevice(RL.dev));
        const auto hs_t0 = vx_profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        VX_CK(cudaEventSynchronize(RL.remote_h2d_done[remote_rp]));
        if (vx_profile_on && vxp.in_step) {
          vxp.cur_host_sync_us +=
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
        }
        RL.remote_h2d_inflight[remote_rp] = false;
      }
      const uint16_t* z_f16_ptr = nullptr;
      if (step1_gpu_f16_z) {
        if (*RL.h_z_in_f16_ovf == 0u) {
          z_f16_ptr = RL.h_z_in_f16;
        } else {
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaMemcpy(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes, cudaMemcpyDeviceToHost));
        }
      }
      const bool use_pf_f16 = !det_reduce && vtq_prefill_f16 && (R >= 64);
      remote_ran = true;
      remote_wait_guard.active = true;
      remote_aux->dispatch_async(layer_idx, R, D_lat, RL.h_cpu_z_in,
                                 s3_remote_groups.data(), static_cast<int>(s3_remote_groups.size()),
                                 s3_remote_rows.data(), s3_remote_w.data(), static_cast<int>(s3_remote_rows.size()),
                                 cfg.exact_mode, det_reduce, use_pf_f16,
                                 RL.h_remote_z_out[remote_rp], z_f16_ptr);
    }

    // Phase 4c: Launch local VRAM hits across ALL local ranks (PCIe EP-Aux FIRST, then NVLink) in parallel with RemoteAux!
    for (int oi = 0; oi < n_hit_order; ++oi) {
      const int r = hit_launch_order[oi];
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      s3_res_up.clear();
      s3_res_dn.clear();
      s3_res_st.clear();
      s3_res_st.push_back(0);
      s3_res_row.clear();
      s3_res_w.clear();
      s3_res_ff.clear();
      s3_res_cell_nb.clear();
      for (int le : rank_res_les[r]) {
        const uint8_t* du = m.dev_up(le);
        const uint8_t* dd = m.dev_down(le);
        const int ffe = m.exp_ff_loc(le);
        if (!du || !dd || ffe <= 0) continue;
        const int ge = m.e0 + le;
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        const int b = s3_e_off[static_cast<size_t>(ge)];
        s3_res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
        s3_res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));
        s3_res_ff.push_back(ffe);
        const int nb_e = ffe >> 7;
        for (int i = 0; i < cnt; ++i) {
          s3_res_row.push_back(s3_all_row[static_cast<size_t>(b + i)]);
          s3_res_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
          if (m.is_ragged) s3_res_cell_nb.push_back(nb_e);
        }
        s3_res_st.push_back(static_cast<int32_t>(s3_res_row.size()));
      }
      if (!s3_res_up.empty()) {
        if (Rk.is_ep_aux) ra_ran[r] = true;
        exec_vtq_batch(Rk, m, s3_res_up, s3_res_dn, s3_res_st, s3_res_row, s3_res_w, s3_res_ff, s3_res_cell_nb,
                       static_cast<int>(s3_res_up.size()), static_cast<int>(s3_res_row.size()));
      }
      if (promo_cand_le[r] >= 0 && promo_vic_slot[r] >= 0) {
        VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
      }
    }
  }
  const auto s3_t2 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (prof_s3_on) s3_prof.hits_enq_ms += std::chrono::duration<double, std::milli>(s3_t2 - s3_t1).count();

  // Step 5: Execute all VRAM-missed experts via AVX2 CPU MoE (decode/verify & det) OR Hybrid CPU+PCIe (prefill)!
  if (!use_la && cpu_all_misses) {
    s3_cpu_tasks.clear();
    for (int r = r_beg; r < all_r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      for (int le : rank_off_les[r]) {
        const int ge = m.e0 + le;
        const int b = s3_e_off[static_cast<size_t>(ge)];
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        const int ffe = m.exp_ff_loc(le);
        s3_cpu_tasks.push_back({m.host_up_raw(le), m.host_down_raw(le), m.vtype_up, m.vtype_down, b, b + cnt, ffe, m.w_dn_neuron_major, m.exp_numa_loc(le)});
        st.expert_misses += 1;
        st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
      }
    }
    if (!s3_cpu_tasks.empty()) {
      const int cp = RL.cpu_out_parity;
      RL.cpu_out_parity ^= 1;
      if (RL.cpu_h2d_inflight[cp]) {
        VX_CK(cudaSetDevice(RL.dev));
        VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cp]));
        RL.cpu_h2d_inflight[cp] = false;
      }
      const bool use_i8 = cpu_moe_i8 && !cfg.exact_mode;
      const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      cpu_moe->execute(s3_cpu_tasks.data(), static_cast<int>(s3_cpu_tasks.size()),
                       s3_all_row.data(), s3_all_w.data(), RL.h_cpu_z_in,
                       R, D_lat, 0, clamp_c, use_i8, det_reduce, RL.h_cpu_z_out[cp]);
      if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
      static const bool kZcCpuOut =
          (parse_m5_tristate_env("VX_M5_ZC_CPU_OUT", std::getenv("VX_M5_ZC_CPU_OUT")) == M5TriState::On);
      VX_CK(cudaSetDevice(RL.dev));
      if (kZcCpuOut && R <= 16 && RL.d_cpu_z_out_mapped[cp] != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out_mapped[cp], static_cast<int64_t>(R) * D_lat, RL.stream);
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
        RL.cpu_h2d_inflight[cp] = true;
      } else {
        VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cp], z_out_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
        RL.cpu_h2d_inflight[cp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }
  } else {
    std::vector<int> gpu_off_les[kMaxWorld];
    int cpu_cp = la_cpu_cp;
    bool cpu_ran = (use_la && la_cpu_cp >= 0);
    AsyncCpuGuard cpu_wait_guard{&s3_cpu_runner, false};
    if (use_la) {
      for (int r = r_beg; r < all_r_end; ++r) gpu_off_les[r] = std::move(sc_la.gpu_off_les[r]);
    } else {
      s3_cpu_tasks.clear();
      if (cpu_hybrid_prefill) {
        // Upgrade 4: Ragged Block-Weighted Prefill Hybrid Split (weighted by cnt * (ff_e >> 7))!
        struct MissItem {
          int r, le, ge, cnt, ff, blks;
          int64_t work;
        };
        std::vector<MissItem> all_miss;
        int64_t tot_blks = 0;
        for (int r = r_beg; r < all_r_end; ++r) {
          const RankCtx& Rk = ranks[static_cast<size_t>(r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          for (int le : rank_off_les[r]) {
            const int ge = m.e0 + le;
            const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
            const int ffe = m.exp_ff_loc(le);
            const int blks = ffe >> 7;
            all_miss.push_back({r, le, ge, cnt, ffe, blks, static_cast<int64_t>(cnt) * blks});
            tot_blks += blks;
          }
        }
        std::sort(all_miss.begin(), all_miss.end(), [](const MissItem& a, const MissItem& b) {
          if (a.cnt != b.cnt) return a.cnt < b.cnt;
          if (a.ff != b.ff) return a.ff < b.ff;
          return a.ge < b.ge;
        });
        const int n_miss = static_cast<int>(all_miss.size());
        const int sw = r_end - r_beg;
        const double cpu_scale =
            std::clamp(static_cast<double>(cpu_moe ? cpu_moe->num_threads() : 0) / 60.0, 0.25, 1.0);
        const int cpu_thr = cpu_moe ? cpu_moe->num_threads() : 0;
        const bool dual_numa = (cpu_moe && cpu_moe->numa_nodes().size() >= 2);
        const int auto_base_pct = (sw <= 1) ? 74 : ((cpu_thr >= 48) ? 80 : (dual_numa ? 78 : ((R < 64) ? 72 : 60)));
        const int eff_cpu_pct = prefill_cpu_pct_explicit
                                    ? prefill_cpu_pct
                                    : std::clamp(static_cast<int>(std::lround(auto_base_pct * cpu_scale)), 0, 100);
        const double base_cells = std::max((sw <= 1) ? 10500.0 : ((cpu_thr >= 48) ? 11000.0 : 7500.0), static_cast<double>(R) * (dual_numa ? 32.0 : 12.0));
        const int eff_max_cells =
            prefill_cpu_max_cells_explicit
                ? prefill_cpu_max_cells
                : std::max(1, static_cast<int>(std::lround(base_cells * cpu_scale)));
        const int64_t target_cpu_blks = (tot_blks * eff_cpu_pct + 50) / 100;
        const int64_t max_blk_cells = static_cast<int64_t>(eff_max_cells) * 32LL;
        int n_cpu = 0;
        int64_t acc_blks = 0;
        int64_t acc_work = 0;
        while (n_cpu < n_miss) {
          const auto& it = all_miss[static_cast<size_t>(n_cpu)];
          if (acc_blks >= target_cpu_blks && target_cpu_blks < tot_blks) break;
          if (!(prefill_cpu_pct_explicit && !prefill_cpu_max_cells_explicit)) {
            if (eff_max_cells <= 0) break;
            if (acc_work > 0 && acc_work + it.work > max_blk_cells) break;
          }
          acc_blks += it.blks;
          acc_work += it.work;
          ++n_cpu;
        }
        for (int i = 0; i < n_cpu; ++i) {
          const auto& it = all_miss[static_cast<size_t>(i)];
          const RankCtx& Rk = ranks[static_cast<size_t>(it.r)];
          const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
          const int b = s3_e_off[static_cast<size_t>(it.ge)];
          s3_cpu_tasks.push_back({m.host_up_raw(it.le), m.host_down_raw(it.le), m.vtype_up, m.vtype_down, b, b + it.cnt, it.ff, m.w_dn_neuron_major, m.exp_numa_loc(it.le)});
          st.expert_misses += 1;
          st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(it.le));
        }
        // Push GPU-assigned experts in DESCENDING block-weighted work order so the heaviest HMMA batches run FIRST!
        std::vector<MissItem> gpu_items(all_miss.begin() + n_cpu, all_miss.end());
        std::sort(gpu_items.begin(), gpu_items.end(), [](const MissItem& a, const MissItem& b) {
          if (a.work != b.work) return a.work > b.work;
          return a.ge < b.ge;
        });
        for (const auto& it : gpu_items) {
          gpu_off_les[it.r].push_back(it.le);
        }
      } else {
        for (int r = r_beg; r < all_r_end; ++r) gpu_off_les[r] = std::move(rank_off_les[r]);
      }

      if (!s3_cpu_tasks.empty()) {
        cpu_cp = RL.cpu_out_parity;
        RL.cpu_out_parity ^= 1;
        if (RL.cpu_h2d_inflight[cpu_cp]) {
          VX_CK(cudaSetDevice(RL.dev));
          VX_CK(cudaEventSynchronize(RL.cpu_h2d_done[cpu_cp]));
          RL.cpu_h2d_inflight[cpu_cp] = false;
        }
        const bool use_i8 = cpu_moe_i8 && !cfg.exact_mode;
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
        cj.use_i8 = use_i8;
        cj.det_reduce = det_reduce;
        cj.z_out = RL.h_cpu_z_out[cpu_cp];
        cpu_ran = true;
        cpu_wait_guard.active = true;
        s3_cpu_runner.submit(cj);
      }
    }

    int off_pos[kMaxWorld] = {};
    int buf_idx[kMaxWorld] = {};
    for (int r = r_beg; r < all_r_end; ++r) {
      const MoeLayerWeights& m = is_mtp ? ranks[static_cast<size_t>(r)].mtp.moe
                                        : ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
      st.expert_misses += static_cast<uint64_t>(gpu_off_les[r].size());
      for (int le : gpu_off_les[r]) {
        st.expert_miss_bytes += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
      }
    }
    while (true) {
      bool any_work = false;
      for (int r = r_beg; r < all_r_end; ++r) {
        const int n_off = static_cast<int>(gpu_off_les[r].size());
        if (off_pos[r] >= n_off) continue;
        any_work = true;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const int o0 = off_pos[r];
        const int b = buf_idx[r];
        VX_CK(cudaSetDevice(Rk.dev));
        if (Rk.h2d_stage_inflight[b]) {
          VX_CK(cudaEventSynchronize(Rk.h2d_stage_done[b]));
          Rk.h2d_stage_inflight[b] = false;
        }
        s3_st_up.clear();
        s3_st_dn.clear();
        s3_st_starts.clear();
        s3_st_starts.push_back(0);
        s3_st_row.clear();
        s3_st_w.clear();
        s3_st_ff.clear();
        s3_st_cell_nb.clear();
        int ob = 0;
        if (m.is_ragged) {
          // Tight ragged byte-packed PCIe staging (packs 2x-4x more early-layer experts per H2D transfer!).
          s3_st_up_off.clear();
          s3_st_dn_off.clear();
          uint64_t tot_up_b = 0, tot_dn_b = 0;
          while (o0 + ob < n_off && ob < E) {
            const int le = gpu_off_les[r][static_cast<size_t>(o0 + ob)];
            const uint64_t ub = static_cast<uint64_t>(m.exp_up_bytes_loc(le));
            const uint64_t db = static_cast<uint64_t>(m.exp_dn_bytes_loc(le));
            if (ob > 0 && (tot_up_b + ub > Rk.stage_up_buf_bytes || tot_dn_b + db > Rk.stage_dn_buf_bytes)) break;
            s3_st_up_off.push_back(tot_up_b);
            s3_st_dn_off.push_back(tot_dn_b);
            tot_up_b += ub;
            tot_dn_b += db;
            ++ob;
          }
          const auto s3_ts0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          s3_copy_pool.copy_batch(gpu_off_les[r].data() + o0, ob, m,
                                  Rk.h_stage_raw_up[b], Rk.h_stage_raw_down[b],
                                  s3_st_up_off.data(), s3_st_dn_off.data());
          if (prof_s3_on) s3_prof.stage_copy_ms += ms_since(s3_ts0);
          for (int k = 0; k < ob; ++k) {
            const int le = gpu_off_les[r][static_cast<size_t>(o0 + k)];
            const int ffe = m.exp_ff_loc(le);
            const int nb_e = ffe >> 7;
            uint8_t* du = Rk.d_stage_up[b] + s3_st_up_off[static_cast<size_t>(k)];
            uint8_t* dd = Rk.d_stage_down[b] + s3_st_dn_off[static_cast<size_t>(k)];
            s3_st_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            s3_st_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));
            s3_st_ff.push_back(ffe);
            const int ge = m.e0 + le;
            const int cb = s3_e_off[static_cast<size_t>(ge)];
            const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              s3_st_row.push_back(s3_all_row[static_cast<size_t>(cb + i)]);
              s3_st_w.push_back(s3_all_w[static_cast<size_t>(cb + i)]);
              s3_st_cell_nb.push_back(nb_e);
            }
            s3_st_starts.push_back(static_cast<int32_t>(s3_st_row.size()));
          }
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[b], 0));
          if (tot_up_b > 0) {
            VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_up[b], Rk.h_stage_raw_up[b],
                                  static_cast<size_t>(tot_up_b), cudaMemcpyHostToDevice, Rk.copy_stream));
          }
          if (tot_dn_b > 0) {
            VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_down[b], Rk.h_stage_raw_down[b],
                                  static_cast<size_t>(tot_dn_b), cudaMemcpyHostToDevice, Rk.copy_stream));
          }
          VX_CK(cudaEventRecord(Rk.h2d_stage_done[b], Rk.copy_stream));
          Rk.h2d_stage_inflight[b] = true;
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.h2d_stage_done[b], 0));
          for (int k = 0; k < ob; ++k) {
            const int ffe = s3_st_ff[static_cast<size_t>(k)];
            const uint8_t* su = Rk.d_stage_raw_up[b] + s3_st_up_off[static_cast<size_t>(k)];
            const uint8_t* sd = Rk.d_stage_raw_down[b] + s3_st_dn_off[static_cast<size_t>(k)];
            uint8_t* du = Rk.d_stage_up[b] + s3_st_up_off[static_cast<size_t>(k)];
            uint8_t* dd = Rk.d_stage_down[b] + s3_st_dn_off[static_cast<size_t>(k)];
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, su, du, ffe, D_lat, Rk.stream);
            if (m.w_dn_neuron_major) {
              kern::launch_m5_moe_vtq_swizzle_nm_row(m.vtype_down, sd, dd, ffe, D_lat, Rk.stream);
            } else {
              kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, sd, dd, D_lat, ffe, Rk.stream);
            }
          }
        } else {
          const int cap = std::max(1, Rk.stage_slots_per_buf);
          ob = std::min(cap, n_off - o0);
          const auto s3_ts0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          s3_copy_pool.copy_batch(gpu_off_les[r].data() + o0, ob, m, Rk.h_stage_raw_up[b], Rk.h_stage_raw_down[b]);
          if (prof_s3_on) s3_prof.stage_copy_ms += ms_since(s3_ts0);
          for (int k = 0; k < ob; ++k) {
            const int le = gpu_off_les[r][static_cast<size_t>(o0 + k)];
            uint8_t* du = Rk.d_stage_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* dd = Rk.d_stage_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            s3_st_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
            s3_st_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd)));
            const int ge = m.e0 + le;
            const int cb = s3_e_off[static_cast<size_t>(ge)];
            const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
            for (int i = 0; i < cnt; ++i) {
              s3_st_row.push_back(s3_all_row[static_cast<size_t>(cb + i)]);
              s3_st_w.push_back(s3_all_w[static_cast<size_t>(cb + i)]);
            }
            s3_st_starts.push_back(static_cast<int32_t>(s3_st_row.size()));
          }
          // Keep copy_stream 100% pure PCIe H2D DMA: wait for prior swizzle to release d_stage_raw[b],
          // stream H2D, then run swizzle + VTQ compute back-to-back on compute stream!
          VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.stage_free[b], 0));
          VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_up[b], Rk.h_stage_raw_up[b],
                                static_cast<size_t>(ob) * m.up_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaMemcpyAsync(Rk.d_stage_raw_down[b], Rk.h_stage_raw_down[b],
                                static_cast<size_t>(ob) * m.down_exp_bytes, cudaMemcpyHostToDevice, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.h2d_stage_done[b], Rk.copy_stream));
          Rk.h2d_stage_inflight[b] = true;
          VX_CK(cudaStreamWaitEvent(Rk.stream, Rk.h2d_stage_done[b], 0));
          const int lff = m.layer_max_ff;
          for (int k = 0; k < ob; ++k) {
            const uint8_t* su = Rk.d_stage_raw_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            const uint8_t* sd = Rk.d_stage_raw_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            uint8_t* du = Rk.d_stage_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
            uint8_t* dd = Rk.d_stage_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
            kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, su, du, lff, D_lat, Rk.stream);
            if (m.w_dn_neuron_major) {
              kern::launch_m5_moe_vtq_swizzle_nm_row(m.vtype_down, sd, dd, lff, D_lat, Rk.stream);
            } else {
              kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, sd, dd, D_lat, lff, Rk.stream);
            }
          }
        }
        VX_CK(cudaEventRecord(Rk.stage_free[b], Rk.stream));
        if (Rk.is_ep_aux) ra_ran[r] = true;
        exec_vtq_batch(Rk, m, s3_st_up, s3_st_dn, s3_st_starts, s3_st_row, s3_st_w, s3_st_ff, s3_st_cell_nb,
                       ob, static_cast<int>(s3_st_row.size()));
        off_pos[r] += ob;
        buf_idx[r] ^= 1;
      }
      if (!any_work) break;
    }

    if (cpu_ran) {
      cpu_wait_guard.active = false;
      la_cpu_guard.active = false;
      const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      s3_cpu_runner.wait_and_rethrow();
      if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
      static const bool kZcCpuOutLa =
          (parse_m5_tristate_env("VX_M5_ZC_CPU_OUT", std::getenv("VX_M5_ZC_CPU_OUT")) == M5TriState::On);
      VX_CK(cudaSetDevice(RL.dev));
      if (kZcCpuOutLa && R <= 16 && RL.d_cpu_z_out_mapped[cpu_cp] != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out_mapped[cpu_cp], static_cast<int64_t>(R) * D_lat, RL.stream);
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cpu_cp], RL.stream));
        RL.cpu_h2d_inflight[cpu_cp] = true;
      } else {
        VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cpu_cp], z_out_bytes,
                              cudaMemcpyHostToDevice, RL.stream));
        VX_CK(cudaEventRecord(RL.cpu_h2d_done[cpu_cp], RL.stream));
        RL.cpu_h2d_inflight[cpu_cp] = true;
        kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
      }
    }
  }

  // Fold PCIe EP-Aux partial sums into their owning NVLink ranks in exact FP32 (zero overflow, zero host sync!).
  if (use_ep_aux) {
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      if (!ra_ran[ar]) continue;
      RankCtx& RA = ranks[static_cast<size_t>(ar)];
      RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
      VX_CK(cudaSetDevice(RA.dev));
      if (RA.ep_aux_p2p) {
        VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f32, RO.dev, RA.d_ar_buf, RA.dev, z_out_bytes, RA.stream));
        VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
      } else {
        VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_buf, z_out_bytes, cudaMemcpyDeviceToHost, RA.stream));
        VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
        VX_CK(cudaSetDevice(RO.dev));
        VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
        VX_CK(cudaMemcpyAsync(RA.d_ep_out_f32, RA.h_ep_z_out, z_out_bytes, cudaMemcpyHostToDevice, RO.copy_stream));
        VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
      }
    }
    if (!is_mtp && vx_profile_on && vxp.in_step) {
      vxp_rec_end(layer_idx, VxpGpuSlot::PCIeAux);
    }
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      RankCtx& RA = ranks[static_cast<size_t>(ar)];
      RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
      if (!ra_ran[ar]) {
        if (ra_has_input[ar] && !RA.ep_aux_p2p) {
          VX_CK(cudaSetDevice(RO.dev));
          VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_in_done, 0));
        }
        continue;
      }
      VX_CK(cudaSetDevice(RO.dev));
      VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_aux_p2p ? RA.ep_out_done : RA.ep_owner_out_done, 0));
      kern::launch_m5_add_inplace(RO.d_ar_buf, RA.d_ep_out_f32, static_cast<int64_t>(R) * D_lat, RO.stream);
    }
  }

  // Fold async 40GbE/RoCEv2 RemoteAux partial sum into RL.d_ar_buf (already waiting in pinned RAM under Lookahead!).
  if (remote_ran) {
    remote_wait_guard.active = false;
    la_remote_guard.active = false;
    bool resp_is_fp16 = false;
    std::string ra_err;
    if (!remote_aux->wait_and_receive(&resp_is_fp16, &ra_err)) {
      fail_device(-1, "mistral5: remote-aux EXEC failed at layer {} (session closed): {}", layer_idx, ra_err);
    }
    if (vx_profile_on && vxp.in_step) {
      vxp.cur_ra_send_us += remote_aux->last_rpc_send_us();
      vxp.cur_ra_wait_us += remote_aux->last_rpc_wait_us();
      vxp.cur_ra_worker_us += remote_aux->last_rpc_worker_us();
    }
    VX_CK(cudaSetDevice(RL.dev));
    const size_t ra_off_elems = static_cast<size_t>(remote_res_row_off) * static_cast<size_t>(D_lat);
    const size_t ra_elems = static_cast<size_t>(remote_res_rows) * static_cast<size_t>(D_lat);
    if (resp_is_fp16) {
      const size_t f16_bytes = ra_elems * sizeof(__half);
      VX_CK(cudaMemcpyAsync(RL.d_remote_z_out_f16, RL.h_remote_z_out[remote_rp], f16_bytes,
                            cudaMemcpyHostToDevice, RL.stream));
      VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
      RL.remote_h2d_inflight[remote_rp] = true;
      kern::launch_m5_add_f16_inplace(RL.d_ar_buf + ra_off_elems, RL.d_remote_z_out_f16,
                                      static_cast<int64_t>(ra_elems), RL.stream);
    } else {
      VX_CK(cudaMemcpyAsync(RL.d_remote_z_out, RL.h_remote_z_out[remote_rp], ra_elems * sizeof(float),
                            cudaMemcpyHostToDevice, RL.stream));
      VX_CK(cudaEventRecord(RL.remote_h2d_done[remote_rp], RL.stream));
      RL.remote_h2d_inflight[remote_rp] = true;
      kern::launch_m5_add_inplace(RL.d_ar_buf + ra_off_elems, RL.d_remote_z_out,
                                  static_cast<int64_t>(ra_elems), RL.stream);
    }
  }

  if (!is_mtp && vx_profile_on && vxp.in_step) {
    vxp_rec_end(layer_idx, VxpGpuSlot::LocalMoE);
  }

  // Step 6: Sequence-Parallel MoE Reduce-Scatter (Wave 3B: active on RemoteAux/S3 too!) or combined AllReduce!
  const auto s3_ta0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (sp_pf && !is_mtp && !det_reduce && (r_end - r_beg == 4) &&
      ((R * D_lat) & 31) == 0 && ((R * D) & 31) == 0) {
    sp_prefill_rs_moe_buf(r_beg, r_end, layer_idx, R);
    const int R_slice = R / 4;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
      const size_t row0 = static_cast<size_t>(Rk.s_rank) * static_cast<size_t>(R_slice);
      kern::launch_m5_rmsnorm(Rk.d_ar_buf + row0 * D_lat, m.routed_norm, rms_eps,
                              Rk.d_z_norm + row0 * D_lat, R_slice, D_lat, Rk.stream);
      launch_linear(Rk, m.routed_up, Rk.d_z_norm + row0 * D_lat, Rk.d_u_routed + row0 * D,
                    R_slice, D_lat, D, false, false);
    }
  } else {
    const bool moe_norm_fused = try_eager_fused_ar_moe_routed_norm(r_beg, r_end, stage_id, layer_idx, is_mtp, R);
    if (!moe_norm_fused) {
      allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
    }
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      if (!moe_norm_fused) {
        kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      }
      launch_linear(Rk, m.routed_up, Rk.d_z_norm, Rk.d_u_routed, R, D_lat, D, false, det_reduce);
    }
  }
  if (prof_s3_on) s3_prof.ar_ms += ms_since(s3_ta0);

  // Step 7: Enqueue non-blocking async hot-expert promotion onto persistent background promo_thread
  const auto s3_tp0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  bool queued_any = false;
  for (int r = r_beg; r < all_r_end; ++r) {
    const int cand_le = promo_cand_le[r];
    const int vic_slot = promo_vic_slot[r];
    const int vic_cls = promo_vic_cls[r];
    if (cand_le < 0 || vic_slot < 0) continue;
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const int old_exp = (vic_cls >= 0)
                            ? m.dyn_classes[static_cast<size_t>(vic_cls)].slot_exp[static_cast<size_t>(vic_slot)]
                            : m.slot_exp[static_cast<size_t>(vic_slot)];
    if (old_exp >= 0) {
      m.vram_slot[static_cast<size_t>(old_exp)] = -1;
      if (m.d_static_up_ptr && m.d_static_dn_ptr) {
        VX_CK(cudaSetDevice(Rk.dev));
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
  if (prof_s3_on) s3_prof.promo_ms += ms_since(s3_tp0);
}

}  // namespace vx::mistral5::vtq_mod
