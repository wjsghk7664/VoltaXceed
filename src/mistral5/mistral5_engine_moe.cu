// Mistral 5 Volta sm_70 engine TU (moe): Background S3 promotion worker, eager MQA/DSA, resident MoE, S3 CPU+VRAM hybrid MoE, and EP-Aux prefill.
#include "mistral5/mistral5_engine_impl.cuh"

namespace vx::mistral5 {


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
        std::memcpy(Rk.h_promo_raw_up, m.host_up_raw(job.cand_le), m.up_exp_bytes);
        std::memcpy(Rk.h_promo_raw_down, m.host_down_raw(job.cand_le), m.down_exp_bytes);
        ce = cudaSetDevice(Rk.dev);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(Rk.promo_stream, Rk.compute_done, 0);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(Rk.d_promo_raw_up, Rk.h_promo_raw_up, m.up_exp_bytes,
                               cudaMemcpyHostToDevice, Rk.promo_stream);
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(Rk.d_promo_raw_down, Rk.h_promo_raw_down, m.down_exp_bytes,
                               cudaMemcpyHostToDevice, Rk.promo_stream);
        }
        if (ce == cudaSuccess) {
          uint8_t* dst_up = m.d_up_slab + static_cast<size_t>(job.vic_slot) * m.up_exp_bytes;
          uint8_t* dst_dn = m.d_down_slab + static_cast<size_t>(job.vic_slot) * m.down_exp_bytes;
          kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, Rk.d_promo_raw_up, dst_up, exp_ff, D_lat, Rk.promo_stream);
          kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, Rk.d_promo_raw_down, dst_dn, D_lat, exp_ff, Rk.promo_stream);
          ce = cudaGetLastError();
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(Rk.promo_done, Rk.promo_stream);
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
    Rk.promo_moe->slot_exp[static_cast<size_t>(Rk.promo_slot)] = Rk.promo_le;
    ++s3_cache_promos;
  }
  Rk.promo_inflight = false;
  Rk.promo_moe = nullptr;
  Rk.promo_le = -1;
  Rk.promo_slot = -1;
  promo_gpu_recorded[Rk.rank].store(false, std::memory_order_relaxed);
}


// ---- Shared Sparse MQA + DSA Block (used by both trunk layers and MTP blk.0!) ----
void Mistral5Engine::Impl::run_mqa_dsa(int R, int max_kv_len, bool is_prefill_single, int pf_slot, int pf_pos0,
                 int n_kv_layers_unused, int kv_l, bool is_mtp, int r_beg, int r_end,
                 int stage_id) {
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
    void* idx_k_pool = is_mtp ? Rk.d_mtp_idx_k : Rk.d_idx_k;

    if (prof_on && r == s1_beg()) prof_begin();
    const bool det = det_mode();
    kern::launch_m5_linear(&Rk.cublas, m.attn_q.type, m.attn_q.ptr, Rk.d_x_mix, Rk.d_q_mqa,
                           R, Rk.Q_l * 256, D, D, Rk.Q_l * 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_k.type, m.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_v.type, m.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                           R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_layernorm(Rk.d_k_idx_raw, m.idx_k_norm_w, m.idx_k_norm_b, ln_eps,
                              Rk.d_k_idx, R, idx_D, Rk.stream);
    if (prof_on && r == s1_beg()) prof_end(prof.mqa_proj);

    if (prof_on && r == s1_beg()) prof_begin();
    kern::launch_m5_kv_append(Rk.d_k_mqa, Rk.d_v_mqa, Rk.d_k_idx,
                              kv_k_pool, kv_v_pool, idx_k_pool,
                              Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                              kv_is_f32, Rk.stream);

    const int32_t* sparse_ptr = nullptr;
    if (need_sparse) {
      ensure_dsa_scratch(Rk, R);
      kern::launch_m5_layernorm(Rk.d_x_mix, m.idx_q_norm_w, m.idx_q_norm_b, ln_eps,
                                Rk.d_q_ln, R, D, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_q_b.type, m.idx_q_b.ptr, Rk.d_q_ln, Rk.d_idx_q,
                             R, idx_H * idx_D, D, D, idx_H * idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_proj.type, m.idx_proj.ptr, Rk.d_x_mix, Rk.d_idx_w,
                             R, idx_H, D, D, idx_H, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_dsa_topk(Rk.d_idx_q, Rk.d_idx_w, idx_k_pool,
                               Rk.d_slot_ids, Rk.d_pos_ids, R, cfg.max_context, n_kv_layers, eff_kv_l,
                               idx_H, idx_D, idx_topk, kv_is_f32,
                               Rk.d_idx_scores, Rk.d_idx_topk, Rk.stream,
                               det, is_prefill_single, max_kv_len);
      sparse_ptr = Rk.d_idx_topk;
    }

    if (is_prefill_single && R > 64 && !det) {
      const size_t kv_eb = kv_is_f32 ? sizeof(float) : sizeof(__half);
      const size_t slot_off = (static_cast<size_t>(pf_slot) * n_kv_layers + eff_kv_l) * cfg.max_context * 256 * kv_eb;
      kern::launch_m5_mqa_prefill(Rk.d_q_mqa,
                                  static_cast<const uint8_t*>(kv_k_pool) + slot_off,
                                  static_cast<const uint8_t*>(kv_v_pool) + slot_off,
                                  sparse_ptr, idx_topk, R, pf_pos0, Rk.Q_l, kv_is_f32,
                                  Rk.d_attn_out, Rk.stream);
    } else {
      kern::launch_m5_mqa_decode(Rk.d_q_mqa, kv_k_pool, kv_v_pool,
                                 Rk.d_slot_ids, Rk.d_pos_ids, sparse_ptr, idx_topk,
                                 R, Rk.Q_l, cfg.max_context, n_kv_layers, eff_kv_l,
                                 max_kv_len, kv_is_f32, Rk.d_split_attn, Rk.d_attn_out, Rk.stream,
                                 det ? 1 : 0);
    }
    if (prof_on && r == s1_beg()) prof_end(prof.mqa_attn);

    if (prof_on && r == s1_beg()) prof_begin();
    kern::launch_m5_linear(&Rk.cublas, m.attn_output.type, m.attn_output.ptr, Rk.d_attn_out, Rk.d_ar_buf,
                           R, D, Rk.Q_l * 256, Rk.Q_l * 256, D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    if (prof_on && r == s1_beg()) prof_end(prof.mqa_proj);
  }
  allreduce_ar_buf(static_cast<int64_t>(R) * D, false, stage_id);
}


// ---- Single-Rank 100% GPU-Side Resident MoE (ZERO Host Sync, CUDA-Graph Safe!) ----
void Mistral5Engine::Impl::enqueue_resident_moe_routed_chunk(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                       int r0, int rb, bool use_det) {
  const float* x_sc_sub = Rk.d_x_sc + static_cast<size_t>(r0) * D;
  float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;

  if (prof_on && r == s1_beg()) prof_begin();
  kern::launch_m5_linear(&Rk.cublas, m.gate_inp.type, m.gate_inp.ptr, x_sc_sub, Rk.d_router_logits,
                         rb, E, D, D, E, false, cfg.exact_mode, use_det, nullptr, Rk.stream);
  kern::launch_m5_router_topk_bucket_resident(
      Rk.d_router_logits, m.exp_bias, rb, E, K_top,
      bias_in_logits, weights_norm, routed_scale,
      m.e0, m.E_l, D_lat,
      m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
      Rk.d_top_ids, Rk.d_top_w,
      Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
      Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, ar_sub, Rk.stream);
  if (prof_on && r == s1_beg()) prof_end(prof.moe_route);

  if (prof_on && r == s1_beg()) prof_begin();
  kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, x_sc_sub, Rk.d_z_in,
                         rb, D_lat, D, D, D_lat, false, cfg.exact_mode, use_det, Rk.d_q8_x, Rk.stream);
  const int ng_max = std::min(rb * K_top, m.E_l);
  const int cells_max = rb * K_top;
  const bool use_pf_f16 = !use_det && vtq_prefill_f16 && (rb >= 64) && ensure_vtq_f16_scratch(Rk);
  if (use_pf_f16) {
    kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, rb, D_lat, false, 0.0f, Rk.stream);
    kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, exp_ff,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
    kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, exp_ff, true, clamp_c,
                                    Rk.stream, Rk.d_exp_counts);
    kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, exp_ff, D_lat, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts);
  } else {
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
    kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                               z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
    const void* h_act = nullptr;
    if (cfg.exact_mode) {
      kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, exp_ff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts);
      h_act = Rk.d_exp_h_rot;
    } else {
      kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, clamp_c,
                                              Rk.stream, Rk.d_exp_counts);
      h_act = Rk.d_exp_hq;
    }
    if (use_det) {
      kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, false,
                                   Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                   h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast);
      kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                       ar_sub, Rk.stream, Rk.d_exp_counts);
    } else {
      kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, true,
                                   Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                   h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast);
    }
  }
  if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
}


void Mistral5Engine::Impl::enqueue_resident_moe_vtq_body(RankCtx& Rk, const MoeLayerWeights& m, int r,
                                   int r0, int rb, bool use_det, bool use_pf_f16) {
  float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
  const int ng_max = std::min(rb * K_top, m.E_l);
  const int cells_max = rb * K_top;
  if (use_pf_f16) {
    kern::launch_m5_moe_vtq_up_f16(m.vtype_up, ng_max, D_lat, exp_ff,
                                   Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                   Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts);
    kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, cells_max, exp_ff, true, clamp_c,
                                    Rk.stream, Rk.d_exp_counts);
    kern::launch_m5_moe_vtq_down_f16(m.vtype_down, ng_max, exp_ff, D_lat, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     Rk.d_exp_h_rot_f16, ar_sub, Rk.stream, Rk.d_exp_counts);
  } else {
    const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                       : static_cast<const void*>(Rk.d_z_xq);
    const bool decode_fast = use_det || (rb < vtq_grouped_min_r);
    kern::launch_m5_moe_vtq_up(m.vtype_up, ng_max, D_lat, exp_ff, cfg.exact_mode,
                               Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                               z_act, Rk.d_exp_h, Rk.stream, Rk.d_exp_counts, decode_fast);
    const void* h_act = nullptr;
    if (cfg.exact_mode) {
      kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, cells_max, exp_ff, true, clamp_c,
                                      Rk.stream, Rk.d_exp_counts);
      h_act = Rk.d_exp_h_rot;
    } else {
      kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, cells_max, exp_ff, clamp_c,
                                              Rk.stream, Rk.d_exp_counts);
      h_act = Rk.d_exp_hq;
    }
    if (use_det) {
      kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, false,
                                   Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                   h_act, Rk.d_exp_cell_out, Rk.stream, Rk.d_exp_counts, decode_fast);
      kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, cells_max, rb, D_lat,
                                       ar_sub, Rk.stream, Rk.d_exp_counts);
    } else {
      kern::launch_m5_moe_vtq_down(m.vtype_down, ng_max, exp_ff, D_lat, cfg.exact_mode, true,
                                   Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                   h_act, ar_sub, Rk.stream, Rk.d_exp_counts, decode_fast);
    }
  }
  (void)r;
}


void Mistral5Engine::Impl::enqueue_resident_moe_rank(int r, int R, int layer_idx, bool is_mtp, bool use_ll8, int& sync_id,
                               int ep_sid) {
  RankCtx& Rk = ranks[static_cast<size_t>(r)];
  const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
  const bool det_reduce = cfg.exact_mode || cfg.reproducible;
  const bool use_ep_aux_ring = (ep_aux && !is_mtp && use_ll8 && ep_sid >= 0);

  if (use_ep_aux_ring) {
    // Overlap-first order for Asymmetric TP4-NVLink + EP5-Asym (CUDA Graph):
    // 1) Router + routed_down + quant_act FIRST, immediately waking PCIe aux GPU via 7.5 KB Direct-PUSH!
    // 2) Run Shared Expert + local 100-expert VTQ while PCIe aux executes its 112-expert shard in parallel!
    // 3) Fold PCIe aux exact FP32 z_out (0 us wait!) -> 4x NVLink LL128_BF16 AllReduce!
    static_assert(sizeof(kern::VtqAct128) == 36 * sizeof(uint32_t), "VtqAct128 u32 stride mismatch");
    kern::launch_m5_linear(&Rk.cublas, m.gate_inp.type, m.gate_inp.ptr, Rk.d_x_sc, Rk.d_router_logits,
                           R, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, Rk.stream);
    kern::launch_m5_router_topk_bucket_resident(
        Rk.d_router_logits, m.exp_bias, R, E, K_top,
        bias_in_logits, weights_norm, routed_scale,
        m.e0, m.E_l, D_lat,
        m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
        Rk.d_top_ids, Rk.d_top_w,
        Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
        Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.d_ar_buf, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, Rk.d_x_sc, Rk.d_z_in,
                           R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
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
    // Shared Expert (hidden completely behind PCIe aux MoE!)
    kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                           R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                           R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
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
  } else {
    // 1. Shared Expert (writes directly to d_ar_buf + R * D_lat)
    if (prof_on && r == s1_beg()) prof_begin();
    kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                           R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                           R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);

    // 2. Routed Experts: slice cleanly whenever R * K_top exceeds scratch capacity (fixes chunk=2048 host-sync!)
    //    and keep <= 64-row sub-batches in reproducible/exact mode (P1-09)!
    if (det_reduce && (R > 64 || R * K_top > Rk.det_cells_cap)) {
      const int row_step = std::max(1, std::min(64, Rk.det_cells_cap / K_top));
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, true);
      }
    } else if (!det_reduce && R * K_top > Rk.max_cells_cap) {
      const int row_step = std::max(1, Rk.max_cells_cap / K_top);
      for (int r0 = 0; r0 < R; r0 += row_step) {
        const int rb = std::min(row_step, R - r0);
        enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, false);
      }
    } else {
      enqueue_resident_moe_routed_chunk(Rk, m, r, 0, R, det_reduce);
    }
  }

  // 3. Combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up (if inline!)
  if (use_ll8) {
    if (Rk.s_world > 1) {
      if (sync_id >= 256) {
        kern::launch_m5_bump_epoch(Rk.d_ll8_epoch, Rk.stream);
        sync_id = 0;
      }
      const int sid = sync_id++;
      kern::launch_m5_ll8_allreduce(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host, Rk.d_ll8_epoch, sid, ll8_stride,
                                    Rk.d_ar_buf, static_cast<int64_t>(R) * (D_lat + D), Rk.stream, ll8_pack_mode);
    }
    kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                           R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
  }
}


// ---- Shared Latent Shortcut MoE (used by both trunk MoE layers and MTP blk.0!) ----
// Produces d_u_routed [R, D] and u_shared at d_ar_buf + R * D_lat [R, D] on all ranks in [r_beg, r_end).
void Mistral5Engine::Impl::run_latent_moe(int R, int layer_idx, bool is_mtp, int r_beg, int r_end, int stage_id) {
  if (r_end < 0) r_end = tp_end();
  const bool det_reduce = cfg.exact_mode || cfg.reproducible;
  const bool use_ep_aux = (ep_aux && !is_mtp);
  // Fast Path: 100% GPU-side resident MoE (ZERO host sync, ZERO heap allocs, ZERO H2D copies!)
  bool layer_all_res = true;
  for (int r = r_beg; r < r_end; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool fits_cells = det_reduce ? (K_top <= Rk.det_cells_cap) : (K_top <= Rk.max_cells_cap);
    if (m.n_res < m.E_l || !fits_cells) {
      layer_all_res = false;
      break;
    }
  }
  if (layer_all_res && use_ep_aux) {
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      const RankCtx& RA = ranks[static_cast<size_t>(ar)];
      const MoeLayerWeights& m_aux = RA.layers[static_cast<size_t>(layer_idx)].moe;
      const bool fits_aux = det_reduce ? (K_top <= RA.det_cells_cap) : (K_top <= RA.max_cells_cap);
      if (m_aux.n_res < m_aux.E_l || !fits_aux) {
        layer_all_res = false;
        break;
      }
    }
  }
  if (layer_all_res) {
    st.expert_cells += static_cast<uint64_t>(R) * K_top;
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
        const bool aux_out_f16 = !det_reduce && (rb >= 64);
        const bool use_2slice_pipe = (all_aux_p2p && aux_pf_f16 && aux_out_f16 && rb >= 256);

        if (use_2slice_pipe) {
          // 2-Slice Async P2P Prefill Pipeline across all K PCIe aux GPUs in parallel!
          const int half = std::max(64, (rb / 2) & ~31);
          const int rem = rb - half;
          const size_t ids0_b = static_cast<size_t>(half) * K_top * sizeof(int32_t);
          const size_t w0_b = static_cast<size_t>(half) * K_top * sizeof(float);
          const size_t z0_b = static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(__half);
          const size_t ids1_b = static_cast<size_t>(rem) * K_top * sizeof(int32_t);
          const size_t w1_b = static_cast<size_t>(rem) * K_top * sizeof(float);
          const size_t z1_b = static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(__half);

          // Slice 0 on all NVLink owner ranks -> immediate parallel P2P kick to all K aux GPUs!
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& RO = ranks[static_cast<size_t>(r)];
            if (!RO.owns_ep_aux_peers) continue;
            const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_sub = RO.d_x_sc + static_cast<size_t>(r0) * D;
            VX_CK(cudaSetDevice(RO.dev));
            if (prof_on && r == s1_beg()) prof_begin();
            kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_sub, RO.d_router_logits,
                                   half, E, D, D, E, false, false, false, nullptr, RO.stream);
            kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, half, E, K_top,
                                        bias_in_logits, weights_norm, routed_scale,
                                        RO.d_top_ids, RO.d_top_w, RO.stream);
            kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_sub, RO.d_z_in,
                                   half, D_lat, D, D, D_lat, false, false, false, RO.d_q8_x, RO.stream);
            kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16, half, D_lat, false, 0.0f, RO.stream);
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
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& RO = ranks[static_cast<size_t>(r)];
            if (!RO.owns_ep_aux_peers) continue;
            const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
            const float* x_sc_s1 = RO.d_x_sc + static_cast<size_t>(r0 + half) * D;
            VX_CK(cudaSetDevice(RO.dev));
            kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_s1, RO.d_router_logits,
                                   rem, E, D, D, E, false, false, false, nullptr, RO.stream);
            kern::launch_m5_router_topk(RO.d_router_logits, m_o.exp_bias, rem, E, K_top,
                                        bias_in_logits, weights_norm, routed_scale,
                                        RO.d_top_ids + static_cast<size_t>(half) * K_top,
                                        RO.d_top_w + static_cast<size_t>(half) * K_top, RO.stream);
            kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_s1, RO.d_z_in,
                                   rem, D_lat, D, D, D_lat, false, false, false, RO.d_q8_x, RO.stream);
            kern::launch_m5_moe_vtq_rot_f16(RO.d_z_in, RO.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                            rem, D_lat, false, 0.0f, RO.stream);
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
            VX_CK(cudaSetDevice(RA.dev));
            VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done, 0));
            VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(half) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
            kern::launch_m5_moe_bucket_resident(
                RA.d_top_ids, RA.d_top_w, half, K_top, m_aux.e0, m_aux.E_l,
                m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
            {
              const int ng0 = std::min(half * K_top, m_aux.E_l);
              kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng0, D_lat, exp_ff,
                                             RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                             RA.d_z_rot_f16, RA.d_exp_h, RA.stream, RA.d_exp_counts);
              kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, half * K_top, exp_ff, true, clamp_c,
                                              RA.stream, RA.d_exp_counts);
              kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng0, exp_ff, D_lat, true,
                                               RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                               RA.d_exp_h_rot_f16, RA.d_ar_buf, RA.stream, RA.d_exp_counts);
            }
            kern::launch_m5_f32_to_f16(RA.d_ar_buf, RA.d_ar_f16[0], static_cast<int64_t>(half) * D_lat, RA.stream);
            VX_CK(cudaEventRecord(RA.compute_done, RA.stream));
            VX_CK(cudaStreamWaitEvent(RA.copy_stream, RA.compute_done, 0));
            VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16, RO.dev, RA.d_ar_f16[0], RA.dev, z0_b, RA.copy_stream));
            VX_CK(cudaEventRecord(RA.ep_out_done, RA.copy_stream));

            VX_CK(cudaStreamWaitEvent(RA.stream, RA.ep_owner_in_done2, 0));
            VX_CK(cudaMemsetAsync(RA.d_ar_buf + static_cast<size_t>(half) * D_lat, 0,
                                  static_cast<size_t>(rem) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
            kern::launch_m5_moe_bucket_resident(
                RA.d_top_ids + static_cast<size_t>(half) * K_top,
                RA.d_top_w + static_cast<size_t>(half) * K_top, rem, K_top, m_aux.e0, m_aux.E_l,
                m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
                RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
                RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
            {
              const int ng1 = std::min(rem * K_top, m_aux.E_l);
              kern::launch_m5_moe_vtq_up_f16(m_aux.vtype_up, ng1, D_lat, exp_ff,
                                             RA.d_exp_ptrs_up, RA.d_exp_starts, RA.d_exp_cell_row,
                                             RA.d_z_rot_f16 + static_cast<size_t>(half) * D_lat,
                                             RA.d_exp_h, RA.stream, RA.d_exp_counts);
              kern::launch_m5_moe_vtq_rot_f16(RA.d_exp_h, RA.d_exp_h_rot_f16, rem * K_top, exp_ff, true, clamp_c,
                                              RA.stream, RA.d_exp_counts);
              kern::launch_m5_moe_vtq_down_f16(m_aux.vtype_down, ng1, exp_ff, D_lat, true,
                                               RA.d_exp_ptrs_down, RA.d_exp_starts, RA.d_exp_cell_row, RA.d_exp_cell_w,
                                               RA.d_exp_h_rot_f16, RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                               RA.stream, RA.d_exp_counts);
            }
            kern::launch_m5_f32_to_f16(RA.d_ar_buf + static_cast<size_t>(half) * D_lat,
                                       RA.d_ar_f16[0] + static_cast<size_t>(half) * D_lat,
                                       static_cast<int64_t>(rem) * D_lat, RA.stream);
            VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16 + static_cast<size_t>(half) * D_lat, RO.dev,
                                      RA.d_ar_f16[0] + static_cast<size_t>(half) * D_lat, RA.dev, z1_b, RA.stream));
            VX_CK(cudaEventRecord(RA.ep_out_done2, RA.stream));
          }

          // Phase C: Shared Expert + full-batch local VTQ on NVLink clique (100% overlapped with all K aux GPUs!)
          if (r0 == 0) {
            for (int r = r_beg; r < r_end; ++r) {
              RankCtx& Rk = ranks[static_cast<size_t>(r)];
              VX_CK(cudaSetDevice(Rk.dev));
              const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
              if (prof_on && r == s1_beg()) prof_begin();
              kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                     R, Rk.SF_l, D, D, Rk.SF_l, false, false, false, Rk.d_q8_x, Rk.stream);
              kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
              kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h,
                                     Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                                     R, D, Rk.SF_l, Rk.SF_l, D, false, false, false, Rk.d_q8_x, Rk.stream);
              if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);
            }
          }
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            if (Rk.owns_ep_aux_peers) {
              float* ar_sub = Rk.d_ar_buf + static_cast<size_t>(r0) * D_lat;
              if (prof_on && r == s1_beg()) prof_begin();
              VX_CK(cudaMemsetAsync(ar_sub, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), Rk.stream));
              kern::launch_m5_moe_bucket_resident(
                  Rk.d_top_ids, Rk.d_top_w, rb, K_top, m.e0, m.E_l,
                  m.d_up_slab, m.up_exp_bytes, m.d_down_slab, m.down_exp_bytes,
                  Rk.d_exp_ptrs_up, Rk.d_exp_ptrs_down, Rk.d_exp_starts,
                  Rk.d_exp_cell_row, Rk.d_exp_cell_w, Rk.d_exp_counts, Rk.stream);
              enqueue_resident_moe_vtq_body(Rk, m, r, r0, rb, false, true);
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
            kern::launch_m5_add_f16_inplace(ar_sub, RA.d_ep_out_f16, static_cast<int64_t>(rb) * D_lat, RO.stream);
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
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& RO = ranks[static_cast<size_t>(r)];
          if (!RO.owns_ep_aux_peers) continue;
          const MoeLayerWeights& m_o = RO.layers[static_cast<size_t>(layer_idx)].moe;
          const float* x_sc_sub = RO.d_x_sc + static_cast<size_t>(r0) * D;
          float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
          VX_CK(cudaSetDevice(RO.dev));
          if (prof_on && r == s1_beg()) prof_begin();
          kern::launch_m5_linear(&RO.cublas, m_o.gate_inp.type, m_o.gate_inp.ptr, x_sc_sub, RO.d_router_logits,
                                 rb, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, RO.stream);
          kern::launch_m5_router_topk_bucket_resident(
              RO.d_router_logits, m_o.exp_bias, rb, E, K_top,
              bias_in_logits, weights_norm, routed_scale,
              m_o.e0, m_o.E_l, D_lat,
              m_o.d_up_slab, m_o.up_exp_bytes, m_o.d_down_slab, m_o.down_exp_bytes,
              RO.d_top_ids, RO.d_top_w,
              RO.d_exp_ptrs_up, RO.d_exp_ptrs_down, RO.d_exp_starts,
              RO.d_exp_cell_row, RO.d_exp_cell_w, RO.d_exp_counts, ar_sub, RO.stream);
          if (prof_on && r == s1_beg()) prof_end(prof.moe_route);
          kern::launch_m5_linear(&RO.cublas, m_o.routed_down.type, m_o.routed_down.ptr, x_sc_sub, RO.d_z_in,
                                 rb, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, RO.d_q8_x, RO.stream);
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
          VX_CK(cudaMemsetAsync(RA.d_ar_buf, 0, static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(float), RA.stream));
          kern::launch_m5_moe_bucket_resident(
              RA.d_top_ids, RA.d_top_w, rb, K_top, m_aux.e0, m_aux.E_l,
              m_aux.d_up_slab, m_aux.up_exp_bytes, m_aux.d_down_slab, m_aux.down_exp_bytes,
              RA.d_exp_ptrs_up, RA.d_exp_ptrs_down, RA.d_exp_starts,
              RA.d_exp_cell_row, RA.d_exp_cell_w, RA.d_exp_counts, RA.stream);
          enqueue_resident_moe_vtq_body(RA, m_aux, ar, 0, rb, det_reduce, aux_pf_f16);
          if (aux_out_f16) {
            const size_t out_b = static_cast<size_t>(rb) * static_cast<size_t>(D_lat) * sizeof(__half);
            kern::launch_m5_f32_to_f16(RA.d_ar_buf, RA.d_ar_f16[0], static_cast<int64_t>(rb) * D_lat, RA.stream);
            if (RA.ep_aux_p2p) {
              VX_CK(cudaMemcpyPeerAsync(RA.d_ep_out_f16, RO.dev, RA.d_ar_f16[0], RA.dev, out_b, RA.stream));
              VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
            } else {
              VX_CK(cudaMemcpyAsync(RA.h_ep_z_out, RA.d_ar_f16[0], out_b, cudaMemcpyDeviceToHost, RA.stream));
              VX_CK(cudaEventRecord(RA.ep_out_done, RA.stream));
              VX_CK(cudaSetDevice(RO.dev));
              VX_CK(cudaStreamWaitEvent(RO.copy_stream, RA.ep_out_done, 0));
              VX_CK(cudaMemcpyAsync(RA.d_ep_out_f16, RA.h_ep_z_out, out_b, cudaMemcpyHostToDevice, RO.copy_stream));
              VX_CK(cudaEventRecord(RA.ep_owner_out_done, RO.copy_stream));
            }
          } else {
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
        }

        // Phase C: In parallel with aux GPUs, execute Shared Expert (on r0 == 0) + local routed experts on NVLink clique!
        if (r0 == 0) {
          for (int r = r_beg; r < r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(layer_idx)].moe;
            if (prof_on && r == s1_beg()) prof_begin();
            kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                                   R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
            kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
            kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h,
                                   Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                                   R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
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
            enqueue_resident_moe_routed_chunk(Rk, m, r, r0, rb, det_reduce);
          }
        }

        // Phase D: Fold each aux GPU's z_out into its owning NVLink rank's d_ar_buf + r0 * D_lat!
        for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
          RankCtx& RA = ranks[static_cast<size_t>(ar)];
          RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
          float* ar_sub = RO.d_ar_buf + static_cast<size_t>(r0) * D_lat;
          VX_CK(cudaSetDevice(RO.dev));
          VX_CK(cudaStreamWaitEvent(RO.stream, RA.ep_aux_p2p ? RA.ep_out_done : RA.ep_owner_out_done, 0));
          if (aux_out_f16) {
            kern::launch_m5_add_f16_inplace(ar_sub, RA.d_ep_out_f16, static_cast<int64_t>(rb) * D_lat, RO.stream);
          } else {
            kern::launch_m5_add_inplace(ar_sub, RA.d_ep_out_f32, static_cast<int64_t>(rb) * D_lat, RO.stream);
          }
        }
      }
    } else {
      for (int r = r_beg; r < r_end; ++r) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
        int dummy_sid = 0;
        enqueue_resident_moe_rank(r, R, layer_idx, is_mtp, false, dummy_sid);
      }
    }
    allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (prof_on && r == s1_beg()) prof_begin();
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                             R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
      if (prof_on && r == s1_beg()) prof_end(prof.moe_vtq);
    }
    return;
  }

  if (use_ep_aux) {
    fail("mistral5: ep_aux requires 100% resident trunk experts (layer {} offloaded); set VX_M5_EP_AUX=0 for offloaded hybrid mode",
         layer_idx);
  }

  // S3 Offload Hybrid CPU+GPU + Dynamic LFU/LRU VRAM Cache Path:
  RankCtx& RL = ranks[static_cast<size_t>(r_beg)];
  const bool has_cpu_pool =
      (cpu_moe_enabled && cpu_moe != nullptr && RL.d_cpu_z_out != nullptr && RL.h_cpu_z_in != nullptr);
  const bool cpu_all_misses = has_cpu_pool && (det_reduce || R < kS3HybridMinR);
  const bool cpu_hybrid_prefill = has_cpu_pool && !det_reduce && (R >= kS3HybridMinR) && (prefill_cpu_pct > 0);
  const bool need_cpu_z_in = cpu_all_misses || cpu_hybrid_prefill;
  const bool allow_promo = dynamic_cache_enabled && !det_reduce && (R < kS3HybridMinR);

  // Step 1: Launch router + (if CPU MoE active) routed_down FIRST on stage lead rank RL, then enqueue non-blocking
  // tiny D2H on RL.copy_stream so GPU immediately moves on to Shared Expert while D2H flies!
  const size_t z_out_bytes = static_cast<size_t>(R) * static_cast<size_t>(D_lat) * sizeof(float);
  {
    VX_CK(cudaSetDevice(RL.dev));
    const MoeLayerWeights& m0 = is_mtp ? RL.mtp.moe : RL.layers[static_cast<size_t>(layer_idx)].moe;
    if (prof_on && r_beg == s1_beg()) prof_begin();
    kern::launch_m5_linear(&RL.cublas, m0.gate_inp.type, m0.gate_inp.ptr, RL.d_x_sc, RL.d_router_logits,
                           R, E, D, D, E, false, cfg.exact_mode, det_reduce, nullptr, RL.stream);
    kern::launch_m5_router_topk(RL.d_router_logits, m0.exp_bias, R, E, K_top,
                                bias_in_logits, weights_norm, routed_scale,
                                RL.d_top_ids, RL.d_top_w, RL.stream);
    if (need_cpu_z_in) {
      kern::launch_m5_linear(&RL.cublas, m0.routed_down.type, m0.routed_down.ptr, RL.d_x_sc, RL.d_z_in,
                             R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, RL.d_q8_x, RL.stream);
    }
    if (prof_on && r_beg == s1_beg()) prof_end(prof.moe_route);
    VX_CK(cudaEventRecord(RL.router_ready, RL.stream));
    VX_CK(cudaStreamWaitEvent(RL.copy_stream, RL.router_ready, 0));
    VX_CK(cudaMemcpyAsync(RL.h_top_ids, RL.d_top_ids, static_cast<size_t>(R) * K_top * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
    VX_CK(cudaMemcpyAsync(RL.h_top_w, RL.d_top_w, static_cast<size_t>(R) * K_top * sizeof(float),
                          cudaMemcpyDeviceToHost, RL.copy_stream));
    if (need_cpu_z_in) {
      VX_CK(cudaMemcpyAsync(RL.h_cpu_z_in, RL.d_z_in, z_out_bytes,
                            cudaMemcpyDeviceToHost, RL.copy_stream));
    }
    VX_CK(cudaEventRecord(RL.d2h_ready, RL.copy_stream));
  }

  // Step 2 (ZERO SYNC): While RL.copy_stream transfers top_ids/top_w/z_in, enqueue Shared Expert +
  // routed_down (ranks > r_beg) + z_in quantization on ALL stage ranks' compute streams!
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;

    if (prof_on && r == s1_beg()) prof_begin();
    VX_CK(cudaMemsetAsync(Rk.d_ar_buf, 0, z_out_bytes, Rk.stream));
    kern::launch_m5_linear(&Rk.cublas, m.sh_up.type, m.sh_up.ptr, Rk.d_x_ffn, Rk.d_ff_h,
                           R, Rk.SF_l, D, D, Rk.SF_l, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_clamped_relu2_inplace(Rk.d_ff_h, static_cast<int64_t>(R) * Rk.SF_l, clamp_c, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.sh_down.type, m.sh_down.ptr, Rk.d_ff_h, Rk.d_ar_buf + static_cast<size_t>(R) * D_lat,
                           R, D, Rk.SF_l, Rk.SF_l, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    if (prof_on && r == s1_beg()) prof_end(prof.moe_shared);

    if (r > r_beg || !need_cpu_z_in) {
      kern::launch_m5_linear(&Rk.cublas, m.routed_down.type, m.routed_down.ptr, Rk.d_x_sc, Rk.d_z_in,
                             R, D_lat, D, D, D_lat, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
    }
    const bool use_pf_f16_r = !det_reduce && vtq_prefill_f16 && (R >= 64) && ensure_vtq_f16_scratch(Rk);
    if (use_pf_f16_r) {
      kern::launch_m5_moe_vtq_rot_f16(Rk.d_z_in, Rk.d_z_rot_f16, R, D_lat, false, 0.0f, Rk.stream);
    } else if (cfg.exact_mode) {
      kern::launch_m5_moe_vtq_rot_f32(Rk.d_z_in, Rk.d_z_rot_f32, R, D_lat, false, 0.0f, Rk.stream);
    } else {
      kern::launch_m5_moe_vtq_quant_act(Rk.d_z_in, Rk.d_z_xq, R, D_lat, Rk.stream);
    }
  }

  // Step 3: Wait ONLY for RL.d2h_ready (NOT RL.stream!) so GPU keeps executing Shared Expert!
  const auto s3_t0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  VX_CK(cudaSetDevice(RL.dev));
  VX_CK(cudaEventSynchronize(RL.d2h_ready));
  const auto s3_t1 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (prof_s3_on) {
    s3_prof.d2h_ms += std::chrono::duration<double, std::milli>(s3_t1 - s3_t0).count();
    ++s3_prof.calls;
  }
  const int32_t* top_ids = RL.h_top_ids;
  const float* top_w = RL.h_top_w;
  st.expert_cells += static_cast<uint64_t>(R) * K_top;

  // Step 4: Reap completed background promotions + zero-allocation host bucketing + immediate GPU VRAM-hit launch!
  const bool decode_fast = det_reduce || (R < vtq_grouped_min_r);

  auto exec_vtq_batch = [&](RankCtx& Rk, const MoeLayerWeights& m,
                            const std::vector<uint64_t>& p_up, const std::vector<uint64_t>& p_dn,
                            const std::vector<int32_t>& starts, const std::vector<int32_t>& crow,
                            const std::vector<float>& cw, int ng, int n_cells) {
    if (ng <= 0 || n_cells <= 0) return;
    const int batch_cells_cap = det_reduce ? Rk.det_cells_cap : Rk.max_cells_cap;
    const bool use_pf_f16 = !det_reduce && vtq_prefill_f16 && (R >= 64) && Rk.d_z_rot_f16 && Rk.d_exp_h_rot_f16;
    const void* z_act = cfg.exact_mode ? static_cast<const void*>(Rk.d_z_rot_f32)
                                       : static_cast<const void*>(Rk.d_z_xq);

    auto run_sub_batch = [&](int sub_ng, int sub_cells) {
      if (use_pf_f16) {
        kern::launch_m5_moe_vtq_up_f16(m.vtype_up, sub_ng, D_lat, exp_ff,
                                       Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                       Rk.d_z_rot_f16, Rk.d_exp_h, Rk.stream);
        kern::launch_m5_moe_vtq_rot_f16(Rk.d_exp_h, Rk.d_exp_h_rot_f16, sub_cells, exp_ff, true, clamp_c, Rk.stream);
        kern::launch_m5_moe_vtq_down_f16(m.vtype_down, sub_ng, exp_ff, D_lat, true,
                                         Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                         Rk.d_exp_h_rot_f16, Rk.d_ar_buf, Rk.stream);
        return;
      }
      kern::launch_m5_moe_vtq_up(m.vtype_up, sub_ng, D_lat, exp_ff, cfg.exact_mode,
                                 Rk.d_exp_ptrs_up, Rk.d_exp_starts, Rk.d_exp_cell_row,
                                 z_act, Rk.d_exp_h, Rk.stream, nullptr, decode_fast);
      const void* h_act = nullptr;
      if (cfg.exact_mode) {
        kern::launch_m5_moe_vtq_rot_f32(Rk.d_exp_h, Rk.d_exp_h_rot, sub_cells, exp_ff, true, clamp_c, Rk.stream);
        h_act = Rk.d_exp_h_rot;
      } else {
        kern::launch_m5_moe_vtq_relu2_quant_act(Rk.d_exp_h, Rk.d_exp_hq, sub_cells, exp_ff, clamp_c, Rk.stream);
        h_act = Rk.d_exp_hq;
      }
      if (det_reduce) {
        kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, exp_ff, D_lat, cfg.exact_mode, false,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_exp_cell_out, Rk.stream, nullptr, decode_fast);
        kern::launch_m5_moe_reduce_cells(Rk.d_exp_cell_out, Rk.d_exp_cell_row, sub_cells, R, D_lat,
                                         Rk.d_ar_buf, Rk.stream);
      } else {
        kern::launch_m5_moe_vtq_down(m.vtype_down, sub_ng, exp_ff, D_lat, cfg.exact_mode, true,
                                     Rk.d_exp_ptrs_down, Rk.d_exp_starts, Rk.d_exp_cell_row, Rk.d_exp_cell_w,
                                     h_act, Rk.d_ar_buf, Rk.stream, nullptr, decode_fast);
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
          VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
          Rk.meta_inflight[mp] = true;
          run_sub_batch(1, cn);
        }
        g0 = g0 + 1;
        continue;
      }

      const int sub_ng = g1 - g0;
      const int sub_cells = starts[static_cast<size_t>(g1)] - c_base;
      const int mp = Rk.meta_parity;
      Rk.meta_parity ^= 1;
      if (Rk.meta_inflight[mp]) {
        VX_CK(cudaEventSynchronize(Rk.meta_done[mp]));
        Rk.meta_inflight[mp] = false;
      }
      std::memcpy(Rk.h_exp_ptrs_up[mp], p_up.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
      std::memcpy(Rk.h_exp_ptrs_down[mp], p_dn.data() + g0, static_cast<size_t>(sub_ng) * sizeof(uint64_t));
      for (int i = 0; i <= sub_ng; ++i) Rk.h_exp_starts[mp][i] = starts[static_cast<size_t>(g0 + i)] - c_base;
      std::memcpy(Rk.h_exp_cell_row[mp], crow.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(int32_t));
      std::memcpy(Rk.h_exp_cell_w[mp], cw.data() + c_base, static_cast<size_t>(sub_cells) * sizeof(float));

      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_up, Rk.h_exp_ptrs_up[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_ptrs_down, Rk.h_exp_ptrs_down[mp], static_cast<size_t>(sub_ng) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_starts, Rk.h_exp_starts[mp], static_cast<size_t>(sub_ng + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_row, Rk.h_exp_cell_row[mp], static_cast<size_t>(sub_cells) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaMemcpyAsync(Rk.d_exp_cell_w, Rk.h_exp_cell_w[mp], static_cast<size_t>(sub_cells) * sizeof(float),
                            cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.meta_done[mp], Rk.stream));
      Rk.meta_inflight[mp] = true;

      run_sub_batch(sub_ng, sub_cells);
      g0 = g1;
    }
  };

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
  for (int r = r_beg; r < r_end; ++r) {
    reap_rank_promo(ranks[static_cast<size_t>(r)], !allow_promo);
  }

  std::vector<int> rank_off_les[kMaxWorld];
  int promo_cand_le[kMaxWorld];
  int promo_vic_slot[kMaxWorld];
  for (int r = r_beg; r < r_end; ++r) {
    promo_cand_le[r] = -1;
    promo_vic_slot[r] = -1;
  }

  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const bool has_cache = !m.vram_slot.empty();
    if (has_cache) {
      ++m.cache_tick;
      if (allow_promo && (m.cache_tick & 4095u) == 0u) {
        for (int le = 0; le < m.E_l; ++le) m.exp_hits[static_cast<size_t>(le)] >>= 1;
      }
    }

    s3_res_up.clear();
    s3_res_dn.clear();
    s3_res_st.clear();
    s3_res_st.push_back(0);
    s3_res_row.clear();
    s3_res_w.clear();
    if (allow_promo && has_cache) s3_active_le.assign(static_cast<size_t>(m.E_l), 0u);

    for (int le = 0; le < m.E_l; ++le) {
      const int ge = m.e0 + le;
      const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
      if (cnt == 0) continue;
      if (has_cache) {
        m.exp_hits[static_cast<size_t>(le)] += 1u;
        m.exp_last_used[static_cast<size_t>(le)] = m.cache_tick;
        if (allow_promo) s3_active_le[static_cast<size_t>(le)] = 1u;
      }
      if (const uint8_t* du = m.dev_up(le)) {
        s3_cache_hits += static_cast<uint64_t>(cnt);
        s3_res_up.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du)));
        s3_res_dn.push_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.dev_down(le))));
        const int b = s3_e_off[static_cast<size_t>(ge)];
        for (int i = 0; i < cnt; ++i) {
          s3_res_row.push_back(s3_all_row[static_cast<size_t>(b + i)]);
          s3_res_w.push_back(s3_all_w[static_cast<size_t>(b + i)]);
        }
        s3_res_st.push_back(static_cast<int32_t>(s3_res_row.size()));
      } else {
        s3_cache_misses += static_cast<uint64_t>(cnt);
        rank_off_les[r].push_back(le);
      }
    }

    // Immediately dispatch VRAM-hit experts onto GPU stream BEFORE CPU MoE runs (full GPU/CPU overlap!)
    if (!s3_res_up.empty()) {
      exec_vtq_batch(Rk, m, s3_res_up, s3_res_dn, s3_res_st, s3_res_row, s3_res_w,
                     static_cast<int>(s3_res_up.size()), static_cast<int>(s3_res_row.size()));
    }

    // Select at most 1 LFU+LRU promotion candidate for async background copy AFTER CPU MoE finishes.
    if (allow_promo && has_cache && m.n_res > 0 && !Rk.promo_inflight && !rank_off_les[r].empty()) {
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
      const uint32_t promo_thresh = vic_empty ? 1u : ((vic_hits == 0u) ? 2u : (vic_hits + std::max<uint32_t>(3u, vic_hits / 2u)));
      if (best_le >= 0 && vic_slot >= 0 && best_hits >= promo_thresh) {
        promo_cand_le[r] = best_le;
        promo_vic_slot[r] = vic_slot;
        VX_CK(cudaEventRecord(Rk.compute_done, Rk.stream));
      }
    }
  }
  const auto s3_t2 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (prof_s3_on) s3_prof.hits_enq_ms += std::chrono::duration<double, std::milli>(s3_t2 - s3_t1).count();

  // Step 5: Execute all VRAM-missed experts via AVX2 CPU MoE (decode/verify & det) OR Hybrid CPU+PCIe (prefill)!
  if (cpu_all_misses) {
    s3_cpu_tasks.clear();
    for (int r = r_beg; r < r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
      for (int le : rank_off_les[r]) {
        const int ge = m.e0 + le;
        const int b = s3_e_off[static_cast<size_t>(ge)];
        const int cnt = s3_e_cnt[static_cast<size_t>(ge)];
        s3_cpu_tasks.push_back({m.host_up_raw(le), m.host_down_raw(le), m.vtype_up, m.vtype_down, b, b + cnt});
        st.expert_misses += 1;
        st.expert_miss_bytes += static_cast<uint64_t>(m.up_exp_bytes + m.down_exp_bytes);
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
                       R, D_lat, exp_ff, clamp_c, use_i8, det_reduce, RL.h_cpu_z_out[cp]);
      if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
      VX_CK(cudaSetDevice(RL.dev));
      VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cp], z_out_bytes,
                            cudaMemcpyHostToDevice, RL.stream));
      VX_CK(cudaEventRecord(RL.cpu_h2d_done[cp], RL.stream));
      RL.cpu_h2d_inflight[cp] = true;
      kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
    }
  } else {
    std::vector<int> gpu_off_les[kMaxWorld];
    s3_cpu_tasks.clear();
    if (cpu_hybrid_prefill) {
      struct MissItem {
        int r;
        int le;
        int ge;
        int cnt;
      };
      std::vector<MissItem> all_miss;
      for (int r = r_beg; r < r_end; ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        for (int le : rank_off_les[r]) {
          const int ge = m.e0 + le;
          all_miss.push_back({r, le, ge, s3_e_cnt[static_cast<size_t>(ge)]});
        }
      }
      std::sort(all_miss.begin(), all_miss.end(), [](const MissItem& a, const MissItem& b) {
        return a.cnt < b.cnt || (a.cnt == b.cnt && a.ge < b.ge);
      });
      const int n_miss = static_cast<int>(all_miss.size());
      // Empirically balanced topology- & CPU-core-scaled hybrid split for T=32 decode-once AVX2 CPU MoE:
      // - 60-core dual-socket: 1x PCIe -> 74% (max 10,500 cells); 2x Pure PCIe -> 60% (max 7,500 cells).
      // Scales linearly down on smaller hosts so CPU never bottlenecks GPU PCIe streaming.
      const int sw = r_end - r_beg;
      const double cpu_scale =
          std::clamp(static_cast<double>(cpu_moe ? cpu_moe->num_threads() : 0) / 60.0, 0.25, 1.0);
      const int auto_base_pct = (sw <= 1) ? 74 : 60;
      const int eff_cpu_pct = prefill_cpu_pct_explicit
                                  ? prefill_cpu_pct
                                  : std::clamp(static_cast<int>(std::lround(auto_base_pct * cpu_scale)), 0, 100);
      const int eff_max_cells =
          prefill_cpu_max_cells_explicit
              ? prefill_cpu_max_cells
              : std::max(1, static_cast<int>(std::lround(((sw <= 1) ? 10500.0 : 7500.0) * cpu_scale)));
      const int n_cpu_pct = std::clamp((n_miss * eff_cpu_pct + 50) / 100, 0, n_miss);
      int n_cpu = 0;
      if (prefill_cpu_pct_explicit && !prefill_cpu_max_cells_explicit) {
        n_cpu = n_cpu_pct;
      } else {
        int acc_cells = 0;
        while (n_cpu < n_cpu_pct &&
               (acc_cells == 0 || acc_cells + all_miss[static_cast<size_t>(n_cpu)].cnt <= eff_max_cells)) {
          if (eff_max_cells <= 0) break;
          acc_cells += all_miss[static_cast<size_t>(n_cpu)].cnt;
          ++n_cpu;
        }
      }
      for (int i = 0; i < n_cpu; ++i) {
        const auto& it = all_miss[static_cast<size_t>(i)];
        const RankCtx& Rk = ranks[static_cast<size_t>(it.r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const int b = s3_e_off[static_cast<size_t>(it.ge)];
        s3_cpu_tasks.push_back({m.host_up_raw(it.le), m.host_down_raw(it.le), m.vtype_up, m.vtype_down, b, b + it.cnt});
        st.expert_misses += 1;
        st.expert_miss_bytes += static_cast<uint64_t>(m.up_exp_bytes + m.down_exp_bytes);
      }
      // Push GPU-assigned experts in DESCENDING cell-count order so the heaviest HMMA batches run FIRST
      // and overlap 100% with subsequent PCIe H2D transfers (eliminating end-of-layer GPU compute tails!).
      for (int i = n_miss - 1; i >= n_cpu; --i) {
        gpu_off_les[all_miss[static_cast<size_t>(i)].r].push_back(all_miss[static_cast<size_t>(i)].le);
      }
    } else {
      for (int r = r_beg; r < r_end; ++r) gpu_off_les[r] = std::move(rank_off_les[r]);
    }

    int cpu_cp = -1;
    bool cpu_ran = false;
    struct AsyncCpuGuard {
      S3CpuAsyncRunner* runner = nullptr;
      bool active = false;
      ~AsyncCpuGuard() {
        if (active && runner) runner->wait_no_throw();
      }
    } cpu_wait_guard{&s3_cpu_runner, false};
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
      cj.exp_ff = exp_ff;
      cj.clamp_c = clamp_c;
      cj.use_i8 = use_i8;
      cj.det_reduce = det_reduce;
      cj.z_out = RL.h_cpu_z_out[cpu_cp];
      cpu_ran = true;
      cpu_wait_guard.active = true;
      s3_cpu_runner.submit(cj);
    }

    int off_pos[kMaxWorld] = {};
    int buf_idx[kMaxWorld] = {};
    for (int r = r_beg; r < r_end; ++r) {
      const MoeLayerWeights& m = is_mtp ? ranks[static_cast<size_t>(r)].mtp.moe
                                        : ranks[static_cast<size_t>(r)].layers[static_cast<size_t>(layer_idx)].moe;
      st.expert_misses += static_cast<uint64_t>(gpu_off_les[r].size());
      st.expert_miss_bytes += static_cast<uint64_t>(gpu_off_les[r].size()) * (m.up_exp_bytes + m.down_exp_bytes);
    }
    while (true) {
      bool any_work = false;
      for (int r = r_beg; r < r_end; ++r) {
        const int n_off = static_cast<int>(gpu_off_les[r].size());
        if (off_pos[r] >= n_off) continue;
        any_work = true;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
        const int cap = std::max(1, Rk.stage_slots_per_buf);
        const int o0 = off_pos[r];
        const int ob = std::min(cap, n_off - o0);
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
        for (int k = 0; k < ob; ++k) {
          const uint8_t* su = Rk.d_stage_raw_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
          const uint8_t* sd = Rk.d_stage_raw_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
          uint8_t* du = Rk.d_stage_up[b] + static_cast<size_t>(k) * m.up_exp_bytes;
          uint8_t* dd = Rk.d_stage_down[b] + static_cast<size_t>(k) * m.down_exp_bytes;
          kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_up, su, du, exp_ff, D_lat, Rk.stream);
          kern::launch_m5_moe_vtq_swizzle_raw_to_qp(m.vtype_down, sd, dd, D_lat, exp_ff, Rk.stream);
        }
        VX_CK(cudaEventRecord(Rk.stage_free[b], Rk.stream));
        exec_vtq_batch(Rk, m, s3_st_up, s3_st_dn, s3_st_starts, s3_st_row, s3_st_w,
                       ob, static_cast<int>(s3_st_row.size()));
        off_pos[r] += ob;
        buf_idx[r] ^= 1;
      }
      if (!any_work) break;
    }

    if (cpu_ran) {
      cpu_wait_guard.active = false;
      const auto s3_tc0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      s3_cpu_runner.wait_and_rethrow();
      if (prof_s3_on) s3_prof.cpu_ms += ms_since(s3_tc0);
      VX_CK(cudaSetDevice(RL.dev));
      VX_CK(cudaMemcpyAsync(RL.d_cpu_z_out, RL.h_cpu_z_out[cpu_cp], z_out_bytes,
                            cudaMemcpyHostToDevice, RL.stream));
      VX_CK(cudaEventRecord(RL.cpu_h2d_done[cpu_cp], RL.stream));
      RL.cpu_h2d_inflight[cpu_cp] = true;
      kern::launch_m5_add_inplace(RL.d_ar_buf, RL.d_cpu_z_out, static_cast<int64_t>(R) * D_lat, RL.stream);
    }
  }

  // Step 6: ONE combined AllReduce of [z_out_partial (R*768) | u_shared_partial (R*3072)] + routed_norm + routed_up!
  const auto s3_ta0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  allreduce_ar_buf(static_cast<int64_t>(R) * (D_lat + D), false, stage_id);
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    kern::launch_m5_rmsnorm(Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.routed_up.type, m.routed_up.ptr, Rk.d_z_norm, Rk.d_u_routed,
                           R, D, D_lat, D_lat, D, false, cfg.exact_mode, det_reduce, Rk.d_q8_x, Rk.stream);
  }
  if (prof_s3_on) s3_prof.ar_ms += ms_since(s3_ta0);

  // Step 7: Enqueue non-blocking async hot-expert promotion onto persistent background promo_thread
  const auto s3_tp0 = prof_s3_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  bool queued_any = false;
  for (int r = r_beg; r < r_end; ++r) {
    const int cand_le = promo_cand_le[r];
    const int vic_slot = promo_vic_slot[r];
    if (cand_le < 0 || vic_slot < 0) continue;
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    const int old_exp = m.slot_exp[static_cast<size_t>(vic_slot)];
    if (old_exp >= 0) m.vram_slot[static_cast<size_t>(old_exp)] = -1;
    m.slot_exp[static_cast<size_t>(vic_slot)] = -1;
    Rk.promo_inflight = true;
    Rk.promo_moe = &m;
    Rk.promo_le = cand_le;
    Rk.promo_slot = vic_slot;
    promo_gpu_recorded[r].store(false, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(promo_mu);
      promo_q.push_back({r, &m, cand_le, vic_slot});
    }
    queued_any = true;
  }
  if (queued_any) promo_cv.notify_one();
  if (prof_s3_on) s3_prof.promo_ms += ms_since(s3_tp0);
}

}  // namespace vx::mistral5
