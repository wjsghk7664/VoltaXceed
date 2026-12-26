// Mistral 5 Volta sm_70 engine TU (collectives): Multi-GPU collectives (LL8/LL128/P2P/Host AR), PP handoff, embedding gather, GPU logit shaping, and LM head.
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

namespace vx::mistral5::vtq_mod {


void Mistral5Engine::Impl::prof_begin() {
  if (!prof_on) return;
  const int pr = prof_rank();
  VX_CK(cudaSetDevice(ranks[static_cast<size_t>(pr)].dev));
  VX_CK(cudaEventRecord(prof_e0, ranks[static_cast<size_t>(pr)].stream));
}

void Mistral5Engine::Impl::prof_end(double& dst_ms) {
  if (!prof_on) return;
  const int pr = prof_rank();
  VX_CK(cudaSetDevice(ranks[static_cast<size_t>(pr)].dev));
  VX_CK(cudaEventRecord(prof_e1, ranks[static_cast<size_t>(pr)].stream));
  VX_CK(cudaEventSynchronize(prof_e1));
  float ms = 0.0f;
  VX_CK(cudaEventElapsedTime(&ms, prof_e0, prof_e1));
  dst_ms += static_cast<double>(ms);
}

void Mistral5Engine::Impl::prof_print(const char* tag) {
  if (!prof_on || prof.calls <= 0) return;
  const double d = static_cast<double>(prof.calls);
  const double vtq_tot = prof.moe_vtq + prof.moe_vtq_up + prof.moe_vtq_dn;
  const double tot = (prof.wide_res + prof.gdp_proj + prof.gdp_ssm + prof.mqa_proj + prof.mqa_attn +
                      prof.dense_ffn + prof.moe_route + prof.moe_shared + vtq_tot + prof.allreduce + prof.lm_head) / d;
  std::fprintf(stderr,
               "[m5-prof %-8s n=%d] tot=%.3fms | wide=%.3f gdp_p=%.3f gdp_s=%.3f mqa_p=%.3f mqa_a=%.3f "
               "dense=%.3f moe_r=%.3f moe_sh=%.3f moe_vtq=%.3f(up=%.3f dn=%.3f) ar=%.3f lm=%.3f\n",
               tag, prof.calls, tot,
               prof.wide_res / d, prof.gdp_proj / d, prof.gdp_ssm / d, prof.mqa_proj / d, prof.mqa_attn / d,
               prof.dense_ffn / d, prof.moe_route / d, prof.moe_shared / d, vtq_tot / d,
               prof.moe_vtq_up / d, prof.moe_vtq_dn / d,
               prof.allreduce / d, prof.lm_head / d);
  std::fflush(stderr);
  prof.reset();
}

void Mistral5Engine::Impl::vxp_init() {
  if (!vx_profile_on) return;
  vxp_destroy();
  vxp.max_layers = std::max(1, hp.n_layer);
  vxp.main_dev = ranks[static_cast<size_t>(s1_beg())].dev;
  vxp.aux_devs.clear();
  if (ep_aux) {
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      vxp.aux_devs.push_back(ranks[static_cast<size_t>(ar)].dev);
    }
  }
  const int n_slots = static_cast<int>(VxpGpuSlot::Count);
  const size_t total = static_cast<size_t>(vxp.max_layers) * static_cast<size_t>(n_slots);
  vxp.ev_beg.assign(total, nullptr);
  vxp.ev_end.assign(total, nullptr);
  vxp.ev_used.assign(total, 0u);
  VX_CK(cudaSetDevice(vxp.main_dev));
  for (int l = 0; l < vxp.max_layers; ++l) {
    for (int s = 0; s < n_slots; ++s) {
      if (s == static_cast<int>(VxpGpuSlot::PCIeAux)) continue;
      const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_slots) + static_cast<size_t>(s);
      VX_CK(cudaEventCreate(&vxp.ev_beg[idx]));
      VX_CK(cudaEventCreate(&vxp.ev_end[idx]));
    }
  }
  const size_t n_aux = vxp.aux_devs.size();
  if (n_aux > 0) {
    const size_t aux_total = static_cast<size_t>(vxp.max_layers) * n_aux;
    vxp.aux_ev_beg.assign(aux_total, nullptr);
    vxp.aux_ev_end.assign(aux_total, nullptr);
    vxp.aux_ev_used.assign(aux_total, 0u);
    for (size_t a = 0; a < n_aux; ++a) {
      VX_CK(cudaSetDevice(vxp.aux_devs[a]));
      for (int l = 0; l < vxp.max_layers; ++l) {
        const size_t aidx = static_cast<size_t>(l) * n_aux + a;
        VX_CK(cudaEventCreate(&vxp.aux_ev_beg[aidx]));
        VX_CK(cudaEventCreate(&vxp.aux_ev_end[aidx]));
      }
    }
  }
}

void Mistral5Engine::Impl::vxp_destroy() noexcept {
  if (vxp.main_dev >= 0 && !vxp.ev_beg.empty()) {
    (void)cudaSetDevice(vxp.main_dev);
    for (size_t idx = 0; idx < vxp.ev_beg.size(); ++idx) {
      if (vxp.ev_beg[idx]) { cudaEventDestroy(vxp.ev_beg[idx]); vxp.ev_beg[idx] = nullptr; }
      if (vxp.ev_end[idx]) { cudaEventDestroy(vxp.ev_end[idx]); vxp.ev_end[idx] = nullptr; }
    }
  }
  const size_t n_aux = vxp.aux_devs.size();
  if (n_aux > 0 && !vxp.aux_ev_beg.empty()) {
    for (size_t a = 0; a < n_aux; ++a) {
      (void)cudaSetDevice(vxp.aux_devs[a]);
      for (int l = 0; l < vxp.max_layers; ++l) {
        const size_t aidx = static_cast<size_t>(l) * n_aux + a;
        if (aidx < vxp.aux_ev_beg.size() && vxp.aux_ev_beg[aidx]) {
          cudaEventDestroy(vxp.aux_ev_beg[aidx]);
          vxp.aux_ev_beg[aidx] = nullptr;
        }
        if (aidx < vxp.aux_ev_end.size() && vxp.aux_ev_end[aidx]) {
          cudaEventDestroy(vxp.aux_ev_end[aidx]);
          vxp.aux_ev_end[aidx] = nullptr;
        }
      }
    }
  }
  vxp.ev_beg.clear();
  vxp.ev_end.clear();
  vxp.ev_used.clear();
  vxp.aux_ev_beg.clear();
  vxp.aux_ev_end.clear();
  vxp.aux_ev_used.clear();
  vxp.aux_devs.clear();
  vxp.max_layers = 0;
  vxp.main_dev = -1;
  vxp.in_step = false;
  vxp.cur_layer = -1;
}

void Mistral5Engine::Impl::vxp_begin_step(bool is_prefill) {
  if (!vx_profile_on) return;
  vxp.in_step = true;
  vxp.cur_is_prefill = is_prefill;
  vxp.cur_layer = -1;
  vxp.step_t0 = std::chrono::steady_clock::now();
  vxp.cur_ra_send_us = 0.0;
  vxp.cur_ra_wait_us = 0.0;
  vxp.cur_ra_worker_us = 0.0;
  vxp.cur_host_sync_us = 0.0;
  std::fill(vxp.ev_used.begin(), vxp.ev_used.end(), static_cast<uint8_t>(0u));
  std::fill(vxp.aux_ev_used.begin(), vxp.aux_ev_used.end(), static_cast<uint8_t>(0u));
}

void Mistral5Engine::Impl::vxp_rec_beg(int layer_idx, VxpGpuSlot slot) {
  if (!vx_profile_on || !vxp.in_step || layer_idx < 0 || layer_idx >= vxp.max_layers) return;
  if (slot == VxpGpuSlot::PCIeAux) {
    const size_t n_aux = vxp.aux_devs.size();
    if (!ep_aux || n_aux == 0) return;
    for (size_t a = 0; a < n_aux; ++a) {
      const size_t aidx = static_cast<size_t>(layer_idx) * n_aux + a;
      if (aidx >= vxp.aux_ev_beg.size() || !vxp.aux_ev_beg[aidx]) continue;
      RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg()) + a];
      VX_CK(cudaSetDevice(RA.dev));
      VX_CK(cudaEventRecord(vxp.aux_ev_beg[aidx], RA.stream));
      vxp.aux_ev_used[aidx] = 1u;
    }
    return;
  }
  const int n_slots = static_cast<int>(VxpGpuSlot::Count);
  const size_t idx = static_cast<size_t>(layer_idx) * static_cast<size_t>(n_slots) + static_cast<size_t>(slot);
  if (idx >= vxp.ev_beg.size() || !vxp.ev_beg[idx]) return;
  RankCtx& RL = ranks[static_cast<size_t>(s1_beg())];
  VX_CK(cudaSetDevice(RL.dev));
  VX_CK(cudaEventRecord(vxp.ev_beg[idx], RL.stream));
  vxp.ev_used[idx] = 1u;
}

void Mistral5Engine::Impl::vxp_rec_beg_aux_rank(int layer_idx, int ar) {
  if (!vx_profile_on || !vxp.in_step || !ep_aux || layer_idx < 0 || layer_idx >= vxp.max_layers) return;
  const int a_i = ar - ep_aux_beg();
  const size_t n_aux = vxp.aux_devs.size();
  if (a_i < 0 || static_cast<size_t>(a_i) >= n_aux) return;
  const size_t aidx = static_cast<size_t>(layer_idx) * n_aux + static_cast<size_t>(a_i);
  if (aidx >= vxp.aux_ev_beg.size() || !vxp.aux_ev_beg[aidx]) return;
  RankCtx& RA = ranks[static_cast<size_t>(ar)];
  VX_CK(cudaSetDevice(RA.dev));
  VX_CK(cudaEventRecord(vxp.aux_ev_beg[aidx], RA.stream));
  vxp.aux_ev_used[aidx] = 1u;
}

void Mistral5Engine::Impl::vxp_rec_end(int layer_idx, VxpGpuSlot slot) {
  if (!vx_profile_on || !vxp.in_step || layer_idx < 0 || layer_idx >= vxp.max_layers) return;
  if (slot == VxpGpuSlot::PCIeAux) {
    const size_t n_aux = vxp.aux_devs.size();
    if (!ep_aux || n_aux == 0) return;
    for (size_t a = 0; a < n_aux; ++a) {
      const size_t aidx = static_cast<size_t>(layer_idx) * n_aux + a;
      if (aidx >= vxp.aux_ev_end.size() || !vxp.aux_ev_end[aidx] || vxp.aux_ev_used[aidx] == 0u) continue;
      RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg()) + a];
      VX_CK(cudaSetDevice(RA.dev));
      VX_CK(cudaEventRecord(vxp.aux_ev_end[aidx], RA.stream));
      vxp.aux_ev_used[aidx] = 2u;
    }
    return;
  }
  const int n_slots = static_cast<int>(VxpGpuSlot::Count);
  const size_t idx = static_cast<size_t>(layer_idx) * static_cast<size_t>(n_slots) + static_cast<size_t>(slot);
  if (idx >= vxp.ev_end.size() || !vxp.ev_end[idx] || vxp.ev_used[idx] == 0u) return;
  RankCtx& RL = ranks[static_cast<size_t>(s1_beg())];
  VX_CK(cudaSetDevice(RL.dev));
  VX_CK(cudaEventRecord(vxp.ev_end[idx], RL.stream));
  vxp.ev_used[idx] = 2u;
}

void Mistral5Engine::Impl::vxp_rec_end_nothrow(int layer_idx, VxpGpuSlot slot) noexcept {
  if (!vx_profile_on || !vxp.in_step || layer_idx < 0 || layer_idx >= vxp.max_layers) return;
  if (slot == VxpGpuSlot::PCIeAux) {
    const size_t n_aux = vxp.aux_devs.size();
    if (!ep_aux || n_aux == 0) return;
    for (size_t a = 0; a < n_aux; ++a) {
      const size_t aidx = static_cast<size_t>(layer_idx) * n_aux + a;
      if (aidx >= vxp.aux_ev_end.size() || !vxp.aux_ev_end[aidx] || vxp.aux_ev_used[aidx] == 0u) continue;
      RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg()) + a];
      if (cudaSetDevice(RA.dev) == cudaSuccess && cudaEventRecord(vxp.aux_ev_end[aidx], RA.stream) == cudaSuccess) {
        vxp.aux_ev_used[aidx] = 2u;
      } else {
        (void)cudaGetLastError();
      }
    }
    return;
  }
  const int n_slots = static_cast<int>(VxpGpuSlot::Count);
  const size_t idx = static_cast<size_t>(layer_idx) * static_cast<size_t>(n_slots) + static_cast<size_t>(slot);
  if (idx >= vxp.ev_end.size() || !vxp.ev_end[idx] || vxp.ev_used[idx] == 0u) return;
  RankCtx& RL = ranks[static_cast<size_t>(s1_beg())];
  if (cudaSetDevice(RL.dev) == cudaSuccess && cudaEventRecord(vxp.ev_end[idx], RL.stream) == cudaSuccess) {
    vxp.ev_used[idx] = 2u;
  } else {
    (void)cudaGetLastError();
  }
}

void Mistral5Engine::Impl::vxp_print_acc(const char* tag, VxpAcc& acc) {
  if (acc.steps == 0) return;
  const double ns = static_cast<double>(acc.steps);
  const double nl = static_cast<double>(std::max<uint64_t>(1, acc.total_layers));
  const double nm = static_cast<double>(std::max<uint64_t>(1, acc.total_moe_layers));
  const double avg_r = static_cast<double>(acc.total_rows) / ns;
  const double avg_l = static_cast<double>(acc.total_layers) / ns;
  std::fprintf(stderr,
               "[m5-profile %-7s steps=%llu R=%.1f L=%.0f] step=%.1f us (%.1f us/L) | per_layer_us: "
               "Mixer=%.1f Dense=%.1f NVLink_AR=%.1f LocalMoE=%.1f PCIeAux=%.1f "
               "RemoteAux_Send=%.1f RemoteAux_Wait=%.1f RemoteAux_Worker=%.1f HostSync=%.1f | MTP_Draft=%.1f us/step\n",
               tag, static_cast<unsigned long long>(acc.steps), avg_r, avg_l,
               acc.step_wall_us / ns, acc.step_wall_us / nl,
               acc.mixer_us / nl, acc.dense_us / nl, acc.nvlink_ar_us / nl,
               acc.local_moe_us / nm, acc.pcie_aux_us / nm,
               acc.ra_send_us / nm, acc.ra_wait_us / nm, acc.ra_worker_us / nm,
               acc.host_sync_us / nl, acc.mtp_draft_us / ns);
  std::fprintf(stderr,
               "[m5-profile %-7s per_step_us] Mixer=%.1f Dense=%.1f NVLink_AR=%.1f LocalMoE=%.1f PCIeAux=%.1f "
               "RemoteAux_Send=%.1f RemoteAux_Wait=%.1f RemoteAux_Worker=%.1f MTP_Draft=%.1f HostSync=%.1f\n",
               tag,
               acc.mixer_us / ns, acc.dense_us / ns, acc.nvlink_ar_us / ns,
               acc.local_moe_us / ns, acc.pcie_aux_us / ns,
               acc.ra_send_us / ns, acc.ra_wait_us / ns, acc.ra_worker_us / ns,
               acc.mtp_draft_us / ns, acc.host_sync_us / ns);
  std::fflush(stderr);
  acc.reset();
}

void Mistral5Engine::Impl::vxp_finish_step(const char* tag, int R, int n_layers, int n_moe_layers, bool is_prefill) {
  if (!vx_profile_on || !vxp.in_step) return;
  vxp.in_step = false;
  const int n_slots = static_cast<int>(VxpGpuSlot::Count);
  const size_t n_aux = vxp.aux_devs.size();
  std::vector<uint8_t> aux_active(n_aux, 0u);
  if (ep_aux && n_aux > 0) {
    for (int l = 0; l < vxp.max_layers; ++l) {
      for (size_t a = 0; a < n_aux; ++a) {
        const size_t aidx = static_cast<size_t>(l) * n_aux + a;
        if (aidx < vxp.aux_ev_used.size() && vxp.aux_ev_used[aidx] == 2u) {
          aux_active[a] = 1u;
        }
      }
    }
  }
  if (vxp.main_dev >= 0) {
    RankCtx& RL = ranks[static_cast<size_t>(s1_beg())];
    VX_CK(cudaSetDevice(RL.dev));
    VX_CK(cudaStreamSynchronize(RL.stream));
  }
  for (size_t a = 0; a < n_aux; ++a) {
    if (!aux_active[a]) continue;
    RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg()) + a];
    VX_CK(cudaSetDevice(RA.dev));
    VX_CK(cudaStreamSynchronize(RA.stream));
  }
  const double wall_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - vxp.step_t0).count();

  VxpAcc& acc = is_prefill ? vxp.pf_acc : vxp.dec_acc;
  acc.step_wall_us += wall_us;
  acc.ra_send_us += vxp.cur_ra_send_us;
  acc.ra_wait_us += vxp.cur_ra_wait_us;
  acc.ra_worker_us += vxp.cur_ra_worker_us;
  acc.host_sync_us += vxp.cur_host_sync_us;
  if (!is_prefill) {
    acc.mtp_draft_us += vxp.pending_mtp_draft_us;
    vxp.pending_mtp_draft_us = 0.0;
  }
  acc.steps += 1;
  acc.total_layers += static_cast<uint64_t>(std::max(1, n_layers));
  acc.total_moe_layers += static_cast<uint64_t>(std::max(1, n_moe_layers));
  acc.total_rows += static_cast<uint64_t>(std::max(1, R));

  auto add_slot_us = [&](int l, VxpGpuSlot slot, double& dst) {
    const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_slots) + static_cast<size_t>(slot);
    if (idx >= vxp.ev_used.size() || vxp.ev_used[idx] != 2u) return;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, vxp.ev_beg[idx], vxp.ev_end[idx]) == cudaSuccess && ms >= 0.0f) {
      dst += static_cast<double>(ms) * 1000.0;
    } else {
      (void)cudaGetLastError();
    }
  };

  if (vxp.main_dev >= 0) {
    (void)cudaSetDevice(vxp.main_dev);
    for (int l = 0; l < vxp.max_layers; ++l) {
      add_slot_us(l, VxpGpuSlot::Mixer, acc.mixer_us);
      add_slot_us(l, VxpGpuSlot::Dense, acc.dense_us);
      add_slot_us(l, VxpGpuSlot::ArMix, acc.nvlink_ar_us);
      add_slot_us(l, VxpGpuSlot::ArFfn, acc.nvlink_ar_us);
      add_slot_us(l, VxpGpuSlot::LocalMoE, acc.local_moe_us);
    }
  }
  if (ep_aux && n_aux > 0) {
    // Take per-layer max across ALL PCIe aux GPUs so the critical-path straggler in 4+K rigs is always captured.
    std::vector<double> layer_max_aux_us(static_cast<size_t>(vxp.max_layers), 0.0);
    for (size_t a = 0; a < n_aux; ++a) {
      if (!aux_active[a]) continue;
      (void)cudaSetDevice(vxp.aux_devs[a]);
      for (int l = 0; l < vxp.max_layers; ++l) {
        const size_t aidx = static_cast<size_t>(l) * n_aux + a;
        if (aidx >= vxp.aux_ev_used.size() || vxp.aux_ev_used[aidx] != 2u) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, vxp.aux_ev_beg[aidx], vxp.aux_ev_end[aidx]) == cudaSuccess && ms >= 0.0f) {
          layer_max_aux_us[static_cast<size_t>(l)] =
              std::max(layer_max_aux_us[static_cast<size_t>(l)], static_cast<double>(ms) * 1000.0);
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    for (double us : layer_max_aux_us) acc.pcie_aux_us += us;
  }

  if (is_prefill || acc.steps >= 16) {
    vxp_print_acc(tag, acc);
  }
}

void Mistral5Engine::Impl::vxp_flush_all() {
  if (!vx_profile_on) return;
  if (vxp.pf_acc.steps > 0) vxp_print_acc("prefill", vxp.pf_acc);
  if (vxp.dec_acc.steps > 0) vxp_print_acc("decode", vxp.dec_acc);
}


bool Mistral5Engine::Impl::det_mode() const { return cfg.exact_mode || cfg.reproducible; }


// ---- Unified LL8 Eligibility & Pass-Boundary Epoch Management (P1-06) ----
bool Mistral5Engine::Impl::can_use_ll8(int64_t n_elems, int stage_id) const {
  if (pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
    const auto& st = *stages[static_cast<size_t>(stage_id)];
    return st.ll8_enabled && n_elems > 0 && static_cast<size_t>(n_elems) <= st.ll8_stride;
  }
  return ll8_enabled && n_elems > 0 && static_cast<size_t>(n_elems) <= ll8_stride;
}

M5CollectivePlan Mistral5Engine::Impl::plan_fused_ar(M5CollectiveOp op, int R, int stage_id) const {
  const int64_t need = (op == M5CollectiveOp::MoeRoutedNorm)
                           ? (static_cast<int64_t>(R) * (D_lat + D))
                           : (static_cast<int64_t>(R) * D);
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  const auto& topo = use_st ? stages[static_cast<size_t>(stage_id)]->topo : tp_topo;
  const bool st_ll8_en = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_enabled : ll8_enabled;
  const bool st_ll8_host = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_is_host : ll8_is_host;
  const int st_ll8_pm = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_pack_mode : ll8_pack_mode;
  const size_t st_ll8_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  const int st_n_bridge = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers.n_bridge : ll8_peers.n_bridge;
  if (!can_use_ll8(need, stage_id) || (st_ll8_stride & 3ULL) != 0ULL) {
    M5CollectivePlan fb{};
    fb.mode = (topo.world <= 1) ? M5FusedArMode::BypassSingleGpu : M5FusedArMode::FallbackUnfused;
    return fb;
  }
  const bool has_hier = (st_n_bridge > 0);
  return plan_m5_fused_collective(topo, op, R, D, D_lat, st_ll8_en, st_ll8_host,
                                  st_ll8_pm, det_mode(), has_hier, /*env_fused_on=*/fused_ar_enabled,
                                  /*force_ll8=*/ll128_force_ll8, /*allow_tail_ll16=*/tail_ll16_enabled);
}


void Mistral5Engine::Impl::begin_ll8_pass(int stage_id) {
  if (pp_multi) {
    if (stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size()) {
      PpStageDesc& st = *stages[static_cast<size_t>(stage_id)];
      if (!st.ll8_enabled) return;
      st.cur_sync_id = st.ll8_next_slot;
      for (int r = st.r_beg; r < st.r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_bump_ll8_epoch(st.ll8_peers, Rk.s_rank, Rk.s_world, st.ll8_is_host,
                                       Rk.d_ll8_epoch, st.ll8_stride, Rk.stream);
      }
    }
    return;
  }
  if (!ll8_enabled) return;
  cur_sync_id = ll8_next_slot;
  const int r_end = tp_end();
  for (int r = s1_beg(); r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    kern::launch_m5_bump_ll8_epoch(ll8_peers, Rk.s_rank, Rk.s_world, ll8_is_host,
                                   Rk.d_ll8_epoch, ll8_stride, Rk.stream);
  }
}

bool Mistral5Engine::Impl::try_eager_fused_ar_wide_res_to_ffn(int r_beg, int r_end, int stage_id, int l, int R) {
  if (pp_hybrid && stage_id == 0) return false;
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0 || R > kLl8MaxRows) return false;
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, stage_id);
  if (!plan.is_fused()) return false;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  const bool vxp_rec = (!pp_multi && vx_profile_on && vxp.in_step && l >= 0 && l < vxp.max_layers);
  if (vxp_rec) vxp_rec_beg(l, VxpGpuSlot::ArMix);
  if (!pp_multi) prof_begin();
  if (st_sync_id >= 256) begin_ll8_pass(stage_id);
  const int sid = st_sync_id++;
  st_next_slot = (sid + 1) & 3;
  st_eager_pend = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
    kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
        st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_streams,
        lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
        lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
        lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2], fnw, Rk.d_x_ffn,
        0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
  }
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(l, VxpGpuSlot::ArMix);
  return true;
}

bool Mistral5Engine::Impl::try_eager_fused_ar_wide_res_to_next(int r_beg, int r_end, int stage_id, int l,
                                                               bool is_ffn_wr, int R) {
  if (pp_hybrid && stage_id == 0) return false;
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0 || R > kLl8MaxRows) return false;
  const int next_l = l + 1;
  const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
  if (next_l >= l_end && next_l < hp.n_layer) return false;  // Intermediate stage boundary
  const bool next_is_moe =
      (next_l < l_end) && (ffn_kinds[static_cast<size_t>(next_l)] == model::FfnKind::MoE) &&
      ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.shortcut_moe &&
      (ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.sc_norm != nullptr);
  const M5CollectivePlan plan = plan_fused_ar(
      next_is_moe ? M5CollectiveOp::WideResDualNorm : M5CollectiveOp::WideResSingleNorm, R, stage_id);
  if (!plan.is_fused()) return false;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  const bool vxp_rec = (!pp_multi && vx_profile_on && vxp.in_step && l >= 0 && l < vxp.max_layers);
  const VxpGpuSlot vxp_slot = is_ffn_wr ? VxpGpuSlot::ArFfn : VxpGpuSlot::ArMix;
  if (vxp_rec) vxp_rec_beg(l, vxp_slot);
  if (!pp_multi) prof_begin();
  if (st_sync_id >= 256) begin_ll8_pass(stage_id);
  const int sid = st_sync_id++;
  st_next_slot = (sid + 1) & 3;
  st_eager_pend = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    const WideResWeights& wr = is_ffn_wr ? lw.ffn_wr : lw.attn_wr;
    if (next_l < l_end) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (next_is_moe) {
        kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
            st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc,
            rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
            st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
            Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
            Rk.d_ar_buf, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
            wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix,
            0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
      }
    } else {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
          Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
          Rk.d_ar_buf, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2],
          wr.write_w[0], wr.write_w[1], wr.write_w[2],
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final,
          0.0f, 0.0f, 0.0f, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
  }
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(l, vxp_slot);
  return true;
}

bool Mistral5Engine::Impl::try_eager_fused_ar_moe_routed_norm(int r_beg, int r_end, int stage_id,
                                                              int layer_idx, bool is_mtp, int R) {
  if (pp_hybrid && stage_id == 0) return false;
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0 || R > kLl8MaxRows) return false;
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::MoeRoutedNorm, R, stage_id);
  if (!plan.is_fused()) return false;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  const bool vxp_rec = (!pp_multi && !is_mtp && vx_profile_on && vxp.in_step && layer_idx >= 0 && layer_idx < vxp.max_layers);
  if (vxp_rec) vxp_rec_beg(layer_idx, VxpGpuSlot::ArFfn);
  if (!pp_multi) prof_begin();
  if (st_sync_id >= 256) begin_ll8_pass(stage_id);
  const int sid = st_sync_id++;
  st_next_slot = (sid + 1) & 3;
  st_eager_pend = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    const MoeLayerWeights& m = is_mtp ? Rk.mtp.moe : Rk.layers[static_cast<size_t>(layer_idx)].moe;
    kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
        st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, plan.ctas_per_row,
        Rk.d_ar_buf, m.routed_norm, rms_eps, Rk.d_z_norm, R, D_lat, D, Rk.stream);
  }
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(layer_idx, VxpGpuSlot::ArFfn);
  return true;
}

bool Mistral5Engine::Impl::try_eager_fused_ar_mtp_add2_norm(int r_beg, int r_end, int stage_id, int R) {
  if (pp_hybrid && stage_id == 0) return false;
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0 || R > kLl8MaxRows) return false;
  if (!ranks[static_cast<size_t>(r_beg)].mtp.shortcut_moe ||
      ranks[static_cast<size_t>(r_beg)].mtp.moe.sc_norm == nullptr) {
    return false;
  }
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::MtpAdd2RmsNorm, R, stage_id);
  if (!plan.is_fused()) return false;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  if (!pp_multi) prof_begin();
  if (st_sync_id >= 256) begin_ll8_pass(stage_id);
  const int sid = st_sync_id++;
  st_next_slot = (sid + 1) & 3;
  st_eager_pend = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
        st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_mtp_x, Rk.d_mtp_res,
        Rk.mtp.moe.ffn_norm, Rk.d_x_ffn,
        Rk.mtp.moe.sc_norm, Rk.d_x_sc, rms_eps, R, D, Rk.stream);
  }
  if (!pp_multi) prof_end(prof.allreduce);
  return true;
}

bool Mistral5Engine::Impl::try_eager_fused_ar_mtp_copy_norm(int r_beg, int r_end, int stage_id, int R) {
  if (pp_hybrid && stage_id == 0) return false;
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0 || R > kLl8MaxRows) return false;
  const M5CollectivePlan plan = plan_fused_ar(M5CollectiveOp::WideResSingleNorm, R, stage_id);
  if (!plan.is_fused()) return false;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  if (!pp_multi) prof_begin();
  if (st_sync_id >= 256) begin_ll8_pass(stage_id);
  const int sid = st_sync_id++;
  st_next_slot = (sid + 1) & 3;
  st_eager_pend = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    kern::launch_m5_ll16_bf16_ar_copy_rmsnorm(
        st_peers, Rk.s_rank, sw, plan.use_ll16_bf16,
        Rk.d_ll8_epoch, sid, st_stride, Rk.d_row_bars, plan.ctas_per_row,
        Rk.d_ar_buf, Rk.d_mtp_x, Rk.mtp.mqa.attn_norm, Rk.d_x_mix, rms_eps, R, D, Rk.stream);
  }
  if (!pp_multi) prof_end(prof.allreduce);
  return true;
}

void Mistral5Engine::Impl::enqueue_seg_route_shard_rank(
    RankCtx& Rk, const MoeLayerWeights& m, const float* x_in, int R,
    bool use_det, cudaStream_t s, void* q8_scratch, kern::CublasCtx* cb) {
  float* rl_dst = Rk.d_router_logits + m.e_rt0;
  float* z_dst = Rk.d_z_in + m.dlat_rt0;
  kern::launch_m5_linear(cb, m.gate_inp.type, m.gate_inp.ptr, x_in, rl_dst,
                         R, m.gate_inp.rows, m.gate_inp.cols, D, E, false, cfg.exact_mode, use_det, q8_scratch, s);
  if (m.gate_inp.lora_slot >= 0) {
    if (s == Rk.stream) {
      apply_lora(Rk, m.gate_inp.lora_slot, x_in, D, rl_dst, E, R);
    } else if (Rk.d_lora_scales && Rk.d_lora_tmp) {
      const auto& binds = Rk.lora_slots[static_cast<size_t>(m.gate_inp.lora_slot)];
      for (int r0 = 0; r0 < R; r0 += kLoraTileRows) {
        const int tile_r = std::min(kLoraTileRows, R - r0);
        for (const auto& b : binds) {
          kern::launch_m5_lora_add(b, x_in + static_cast<size_t>(r0) * D, D,
                                   rl_dst + static_cast<size_t>(r0) * E, E, tile_r, Rk.d_lora_tmp, Rk.d_lora_scales, s);
        }
      }
    }
  }
  kern::launch_m5_linear(cb, m.routed_down.type, m.routed_down.ptr, x_in, z_dst,
                         R, m.routed_down.rows, m.routed_down.cols, D, D_lat, false, cfg.exact_mode, use_det, q8_scratch, s);
  if (m.routed_down.lora_slot >= 0) {
    if (s == Rk.stream) {
      apply_lora(Rk, m.routed_down.lora_slot, x_in, D, z_dst, D_lat, R);
    } else if (Rk.d_lora_scales && Rk.d_lora_tmp) {
      const auto& binds = Rk.lora_slots[static_cast<size_t>(m.routed_down.lora_slot)];
      for (int r0 = 0; r0 < R; r0 += kLoraTileRows) {
        const int tile_r = std::min(kLoraTileRows, R - r0);
        for (const auto& b : binds) {
          kern::launch_m5_lora_add(b, x_in + static_cast<size_t>(r0) * D, D,
                                   z_dst + static_cast<size_t>(r0) * D_lat, D_lat, tile_r, Rk.d_lora_tmp, Rk.d_lora_scales, s);
        }
      }
    }
  }
}

void Mistral5Engine::Impl::allgather_seg_route(int r_beg, int r_end, int R, int stage_id) {
  const int sw = r_end - r_beg;
  if (sw <= 1 || R <= 0) return;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const bool st_is_host = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_is_host : ll8_is_host;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  const int64_t per_rank_elems = static_cast<int64_t>(R) * (E / sw + D_lat / sw);
  if (can_use_ll8(per_rank_elems, stage_id)) {
    if (st_sync_id >= 256) begin_ll8_pass(stage_id);
    const int sid = st_sync_id++;
    st_next_slot = (sid + 1) & 3;
    st_eager_pend = true;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_ll8_allgather_route_f32(
          st_peers, Rk.s_rank, sw, st_is_host, Rk.d_ll8_epoch, sid, st_stride,
          Rk.d_router_logits, E, Rk.d_z_in, D_lat, R, Rk.stream);
    }
    return;
  }
  const int p = st_ar_par;
  st_ar_par ^= 1;
  kern::PeerPtrs8 peer_rl{}, peer_z{};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (st_ar_in_use[p]) {
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
      }
    }
    peer_rl.ptr[Rk.s_rank] = Rk.d_router_logits;
    peer_z.ptr[Rk.s_rank] = Rk.d_z_in;
    VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
    }
    kern::launch_m5_p2p_allgather_route_f32(peer_rl, peer_z, Rk.s_rank, sw,
                                            Rk.d_router_logits, E, Rk.d_z_in, D_lat, R, Rk.stream);
    VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
  }
  st_ar_in_use[p] = true;
}


// ---- Multi-GPU AllReduce on RankCtx::d_ar_buf (n_elems contiguous floats) ----
// In pp_multi mode: runs strictly over stages[stage_id] using its own per-stage collective state!
// In pp_hybrid mode: stage_id == 0 is single-GPU (0 AllReduce!); stage_id == 1 runs over [s1_beg()..tp_end()).
// In ep_aux mode: runs strictly over the NVLink TP clique [0..tp_end()), excluding the PCIe MoE aux rank!
void Mistral5Engine::Impl::allreduce_ar_buf(int64_t n_elems, bool force_f32, int stage_id) {
  if (pp_hybrid && stage_id == 0) return;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  const int r_beg = use_st ? stages[static_cast<size_t>(stage_id)]->r_beg : s1_beg();
  const int r_end = use_st ? stages[static_cast<size_t>(stage_id)]->r_end : tp_end();
  const int sw = use_st ? stages[static_cast<size_t>(stage_id)]->s_world : s1_world();
  if (sw <= 1 || n_elems <= 0) return;
  int& st_sync_id = use_st ? stages[static_cast<size_t>(stage_id)]->cur_sync_id : cur_sync_id;
  int& st_next_slot = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_next_slot : ll8_next_slot;
  bool& st_eager_pend = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_eager_pending : ll8_eager_pending;
  const kern::Ll8Peers8& st_peers = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_peers : ll8_peers;
  const bool st_is_host = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_is_host : ll8_is_host;
  const int st_pack_mode = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_pack_mode : ll8_pack_mode;
  const size_t st_stride = use_st ? stages[static_cast<size_t>(stage_id)]->ll8_stride : ll8_stride;
  const bool st_p2p_all = use_st ? stages[static_cast<size_t>(stage_id)]->p2p_all : p2p_all;
  const bool st_p2p_nv = use_st ? stages[static_cast<size_t>(stage_id)]->p2p_nvlink : p2p_nvlink;
  const int st_p2p_root = use_st ? stages[static_cast<size_t>(stage_id)]->p2p_root : p2p_root;
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  bool& st_host_inflight = use_st ? stages[static_cast<size_t>(stage_id)]->host_ar_h2d_inflight : host_ar_h2d_inflight;
  const int vxp_l = (!pp_multi && vx_profile_on && vxp.in_step) ? vxp.cur_layer : -1;
  VxpGpuSlot vxp_ar_slot = VxpGpuSlot::ArMix;
  if (vxp_l >= 0 && vxp_l < vxp.max_layers) {
    const size_t mix_idx = static_cast<size_t>(vxp_l) * static_cast<size_t>(VxpGpuSlot::Count) +
                           static_cast<size_t>(VxpGpuSlot::ArMix);
    if (mix_idx < vxp.ev_used.size() && vxp.ev_used[mix_idx] != 0u) vxp_ar_slot = VxpGpuSlot::ArFfn;
    vxp_rec_beg(vxp_l, vxp_ar_slot);
  }
  struct VxpArScope {
    Impl* self;
    int l;
    VxpGpuSlot slot;
    bool active;
    void finish() {
      if (active && l >= 0) {
        active = false;
        self->vxp_rec_end(l, slot);
      }
    }
    ~VxpArScope() noexcept {
      if (active && l >= 0) {
        active = false;
        self->vxp_rec_end_nothrow(l, slot);
      }
    }
  } vxp_ar_guard{this, vxp_l, vxp_ar_slot, vxp_l >= 0};
  if (!pp_multi) prof_begin();
  if (can_use_ll8(n_elems, stage_id)) {
    if (st_sync_id >= 256) {
      begin_ll8_pass(stage_id);
    }
    const int sid = st_sync_id++;
    st_next_slot = (sid + 1) & 3;
    st_eager_pend = true;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_ll8_allreduce(st_peers, Rk.s_rank, sw, st_is_host, Rk.d_ll8_epoch, sid, st_stride,
                                    Rk.d_ar_buf, n_elems, Rk.stream, force_f32 ? 0 : st_pack_mode);
    }
    if (!pp_multi) prof_end(prof.allreduce);
    vxp_ar_guard.finish();
    return;
  }
  const bool use_f32 = force_f32 || cfg.exact_mode || cfg.reproducible;
  const int p = st_ar_par;
  st_ar_par ^= 1;

  if (st_p2p_all) {
    const bool use_1root = (!st_p2p_nv && sw >= 4);
    kern::PeerPtrs8 peers{};
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (st_ar_in_use[p]) {
        if (use_1root && r != st_p2p_root) {
          VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(st_p2p_root)].ar_done[p], 0));
        } else {
          for (int o = r_beg; o < r_end; ++o) {
            if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
          }
        }
      }
      if (use_f32) {
        if (!Rk.d_ar_f32[p]) {
          const size_t max_e = static_cast<size_t>(Rk.buf_rows) * (D_lat + D);
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], max_e * sizeof(float)));
        }
        VX_CK(cudaMemcpyAsync(Rk.d_ar_f32[p], Rk.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                              cudaMemcpyDeviceToDevice, Rk.stream));
        peers.ptr[Rk.s_rank] = Rk.d_ar_f32[p];
      } else {
        kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
        peers.ptr[Rk.s_rank] = Rk.d_ar_f16[p];
      }
      VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
    }
    if (use_1root) {
      RankCtx& Root = ranks[static_cast<size_t>(st_p2p_root)];
      VX_CK(cudaSetDevice(Root.dev));
      for (int o = r_beg; o < r_end; ++o) {
        if (o != st_p2p_root) VX_CK(cudaStreamWaitEvent(Root.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
      }
      if (use_f32) {
        kern::launch_m5_p2p_allreduce_f32(peers, Root.s_rank, sw, Root.d_ar_buf, n_elems, Root.stream);
        VX_CK(cudaMemcpyAsync(Root.d_ar_f32[p], Root.d_ar_buf, static_cast<size_t>(n_elems) * sizeof(float),
                              cudaMemcpyDeviceToDevice, Root.stream));
      } else {
        kern::launch_m5_p2p_allreduce_f16_root(peers, sw, Root.d_ar_buf, Root.d_ar_f16[p], n_elems, Root.stream);
      }
      VX_CK(cudaEventRecord(Root.ar_done[p], Root.stream));

      kern::PeerPtrs8 bcast_peer{};
      bcast_peer.ptr[0] = use_f32 ? static_cast<const void*>(Root.d_ar_f32[p])
                                  : static_cast<const void*>(Root.d_ar_f16[p]);
      for (int r = r_beg; r < r_end; ++r) {
        if (r == st_p2p_root) continue;
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaStreamWaitEvent(Rk.stream, Root.ar_done[p], 0));
        if (use_f32) {
          kern::launch_m5_p2p_allreduce_f32(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
        } else {
          kern::launch_m5_p2p_allreduce_f16(bcast_peer, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
        }
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      st_ar_in_use[p] = true;
      if (!pp_multi) prof_end(prof.allreduce);
      vxp_ar_guard.finish();
      return;
    }

    // Wave 6B Rank #9: 2-Stage NVLink Reduce-Scatter + AllGather FP16 AllReduce (2x less NVLink traffic in prefill!).
    if (st_p2p_nv && !use_f32 && rs_ag_ar_enabled && sw == 4 && n_elems >= 65536 && (n_elems & 31) == 0 &&
        ranks[static_cast<size_t>(r_beg)].d_ar_rs_f16[p] != nullptr) {
      kern::PeerPtrs8 rs_peers{};
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        rs_peers.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int o = r_beg; o < r_end; ++o) {
          if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
        }
        kern::launch_m5_p2p_rs_f16(peers, Rk.s_rank, sw, Rk.d_ar_buf, Rk.d_ar_rs_f16[p], n_elems, Rk.stream);
        VX_CK(cudaEventRecord(Rk.ar_rs_done[p], Rk.stream));
      }
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        for (int o = r_beg; o < r_end; ++o) {
          if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_rs_done[p], 0));
        }
        kern::launch_m5_p2p_ag_f16(rs_peers, Rk.s_rank, sw, Rk.d_ar_buf, n_elems, Rk.stream);
        VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
      }
      st_ar_in_use[p] = true;
      if (!pp_multi) prof_end(prof.allreduce);
      vxp_ar_guard.finish();
      return;
    }

    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
      }
      if (use_f32) {
        kern::launch_m5_p2p_allreduce_f32(peers, Rk.s_rank, sw, Rk.d_ar_buf, n_elems, Rk.stream);
      } else {
        kern::launch_m5_p2p_allreduce_f16(peers, Rk.s_rank, sw, Rk.d_ar_buf, n_elems, Rk.stream);
      }
      VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
    }
    st_ar_in_use[p] = true;
    if (!pp_multi) prof_end(prof.allreduce);
    vxp_ar_guard.finish();
    return;
  }

  // IOMMU-safe Host-pinned AllReduce (PCIe-only / mixed topologies)
  if (st_host_inflight) {
    for (int r = r_beg; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].host_ar_h2d_done));
    }
    st_host_inflight = false;
  }

  if (!use_f32) {
    bool can_pipe = (n_elems >= 262144);
    for (int r = r_beg; can_pipe && r < r_end; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      if (!Rk.d_ar_f16[1] || !Rk.copy_stream || !Rk.host_ar_ch_d2h[0]) can_pipe = false;
    }
    if (can_pipe) {
      // 8-Chunk Full-Duplex Pipelined DMA Prefill AllReduce:
      // D2H chunk c+1 on copy_stream overlaps with L3-hot CPU AVX2+F16C reduction of chunk c & H2D chunk c on stream!
      constexpr int kChunks = 8;
      uint16_t* bufs16[kMaxWorld] = {};
      const int64_t ch_step = ((n_elems + kChunks - 1) / kChunks + 255) & ~255LL;
      int n_ch = 0;
      for (int c = 0; c < kChunks; ++c) {
        if (static_cast<int64_t>(c) * ch_step < n_elems) ++n_ch;
      }
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[0], n_elems, Rk.stream);
        VX_CK(cudaEventRecord(Rk.ar_ready[0], Rk.stream));
        VX_CK(cudaStreamWaitEvent(Rk.copy_stream, Rk.ar_ready[0], 0));
        bufs16[Rk.s_rank] = reinterpret_cast<uint16_t*>(Rk.h_ar_buf);
        for (int c = 0; c < n_ch; ++c) {
          const int64_t off = static_cast<int64_t>(c) * ch_step;
          const int64_t cnt = std::min(ch_step, n_elems - off);
          VX_CK(cudaMemcpyAsync(bufs16[Rk.s_rank] + off, Rk.d_ar_f16[0] + off,
                                static_cast<size_t>(cnt) * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, Rk.copy_stream));
          VX_CK(cudaEventRecord(Rk.host_ar_ch_d2h[c], Rk.copy_stream));
        }
      }
      const auto hs_t0 = (!pp_multi && vx_profile_on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      for (int c = 0; c < n_ch; ++c) {
        const int64_t off = static_cast<int64_t>(c) * ch_step;
        const int64_t cnt = std::min(ch_step, n_elems - off);
        for (int r = r_beg; r < r_end; ++r) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
          VX_CK(cudaEventSynchronize(ranks[static_cast<size_t>(r)].host_ar_ch_d2h[c]));
        }
        uint16_t* c_ptrs[kMaxWorld] = {};
        for (int sr = 0; sr < sw; ++sr) c_ptrs[sr] = bufs16[sr] + off;
        m5_host_allreduce_f16(c_ptrs, sw, cnt, load_threads);
        for (int r = r_beg; r < r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK(cudaMemcpyAsync(Rk.d_ar_f16[1] + off, c_ptrs[0],
                                static_cast<size_t>(cnt) * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, Rk.stream));
        }
      }
      if (!pp_multi && vx_profile_on && vxp.in_step) {
        vxp.cur_host_sync_us +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
      }
      st_host_inflight = true;
      for (int r = r_beg; r < r_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK(cudaEventRecord(Rk.host_ar_h2d_done, Rk.stream));
        kern::PeerPtrs8 bp{};
        bp.ptr[0] = Rk.d_ar_f16[1];
        kern::launch_m5_p2p_allreduce_f16(bp, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
      }
      if (!pp_multi) prof_end(prof.allreduce);
      vxp_ar_guard.finish();
      return;
    }

    const size_t bytes16 = static_cast<size_t>(n_elems) * sizeof(uint16_t);
    uint16_t* bufs16[kMaxWorld] = {};
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[0], n_elems, Rk.stream);
      VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_f16[0], bytes16, cudaMemcpyDeviceToHost, Rk.stream));
      bufs16[Rk.s_rank] = reinterpret_cast<uint16_t*>(Rk.h_ar_buf);
    }
    const auto hs_t0 = (!pp_multi && vx_profile_on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int r = r_beg; r < r_end; ++r) {
      VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
      VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
    }
    m5_host_allreduce_f16(bufs16, sw, n_elems, load_threads);
    if (!pp_multi && vx_profile_on && vxp.in_step) {
      vxp.cur_host_sync_us +=
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hs_t0).count();
    }
    st_host_inflight = true;
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaMemcpyAsync(Rk.d_ar_f16[0], bufs16[0], bytes16, cudaMemcpyHostToDevice, Rk.stream));
      VX_CK(cudaEventRecord(Rk.host_ar_h2d_done, Rk.stream));
      kern::PeerPtrs8 bp{};
      bp.ptr[0] = Rk.d_ar_f16[0];
      kern::launch_m5_p2p_allreduce_f16(bp, 0, 1, Rk.d_ar_buf, n_elems, Rk.stream);
    }
    if (!pp_multi) prof_end(prof.allreduce);
    vxp_ar_guard.finish();
    return;
  }

  const size_t bytes = static_cast<size_t>(n_elems) * sizeof(float);
  float* bufs32[kMaxWorld] = {};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.h_ar_buf, Rk.d_ar_buf, bytes, cudaMemcpyDeviceToHost, Rk.stream));
    bufs32[Rk.s_rank] = Rk.h_ar_buf;
  }
  for (int r = r_beg; r < r_end; ++r) {
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
    VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
  }
  m5_host_allreduce_f32(bufs32, sw, n_elems, load_threads);
  st_host_inflight = true;
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_ar_buf, bufs32[0], bytes, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaEventRecord(Rk.host_ar_h2d_done, Rk.stream));
  }
  if (!pp_multi) prof_end(prof.allreduce);
  vxp_ar_guard.finish();
}

void Mistral5Engine::Impl::sp_prefill_ar_wide_res_to_ffn(int r_beg, int r_end, int l, int R, int stage_id) {
  const int sw = r_end - r_beg;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  const int p = st_ar_par;
  st_ar_par ^= 1;
  const bool vxp_rec = (!pp_multi && vx_profile_on && vxp.in_step && l >= 0 && l < vxp.max_layers);
  if (vxp_rec) vxp_rec_beg(l, VxpGpuSlot::ArMix);
  if (!pp_multi) prof_begin();
  const int64_t n_elems = static_cast<int64_t>(R) * D;
  kern::PeerPtrs8 in_peers{}, rs_peers{};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (st_ar_in_use[p]) {
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
      }
    }
    kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
    in_peers.ptr[Rk.s_rank] = Rk.d_ar_f16[p];
    rs_peers.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p];
    VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
    }
    const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    const float* fnw = (lw.ffn_kind == model::FfnKind::DenseReLU2) ? lw.dense.ffn_norm : lw.moe.ffn_norm;
    kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
        true, in_peers, Rk.s_rank, sw, nullptr, nullptr, Rk.d_streams,
        lw.attn_wr.ret_w[0], lw.attn_wr.ret_w[1], lw.attn_wr.ret_w[2],
        lw.attn_wr.write_w[0], lw.attn_wr.write_w[1], lw.attn_wr.write_w[2],
        lw.ffn_wr.read_w[0], lw.ffn_wr.read_w[1], lw.ffn_wr.read_w[2], fnw, Rk.d_x_ffn, Rk.d_ar_rs_f16[p],
        0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    VX_CK(cudaEventRecord(Rk.ar_rs_done[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_rs_done[p], 0));
    }
    kern::launch_m5_p2p_ag_f16(rs_peers, Rk.s_rank, sw, Rk.d_x_ffn, n_elems, Rk.stream);
    VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
  }
  st_ar_in_use[p] = true;
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(l, VxpGpuSlot::ArMix);
}

void Mistral5Engine::Impl::sp_prefill_ar_wide_res_to_next(int r_beg, int r_end, int l, bool is_ffn_wr, int R, int stage_id) {
  const int sw = r_end - r_beg;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  const int p = st_ar_par;
  st_ar_par ^= 1;
  const int next_l = l + 1;
  const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
  const bool next_is_moe =
      (next_l < l_end) && (ffn_kinds[static_cast<size_t>(next_l)] == model::FfnKind::MoE) &&
      ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.shortcut_moe &&
      (ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.sc_norm != nullptr);
  const bool vxp_rec = (!pp_multi && vx_profile_on && vxp.in_step && l >= 0 && l < vxp.max_layers);
  const VxpGpuSlot vxp_slot = is_ffn_wr ? VxpGpuSlot::ArFfn : VxpGpuSlot::ArMix;
  if (vxp_rec) vxp_rec_beg(l, vxp_slot);
  if (!pp_multi) prof_begin();
  const int64_t n_elems = static_cast<int64_t>(R) * D;
  const size_t slice_elems = static_cast<size_t>(R / sw) * static_cast<size_t>(D);
  kern::PeerPtrs8 in_peers{}, rs_peers_a{}, rs_peers_b{};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (st_ar_in_use[p]) {
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
      }
    }
    kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_elems, Rk.stream);
    in_peers.ptr[Rk.s_rank] = Rk.d_ar_f16[p];
    rs_peers_a.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p];
    rs_peers_b.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p] + slice_elems;
    VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
    }
    const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    const WideResWeights& wr = is_ffn_wr ? lw.ffn_wr : lw.attn_wr;
    if (next_l < l_end) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (next_is_moe) {
        kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
            true, in_peers, Rk.s_rank, sw, nullptr, nullptr, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix, Rk.d_ar_rs_f16[p],
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc, Rk.d_ar_rs_f16[p] + slice_elems,
            rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
            true, in_peers, Rk.s_rank, sw, nullptr, nullptr, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix, Rk.d_ar_rs_f16[p],
            0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, rms_eps, R, D, Rk.stream);
      }
    } else {
      kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
          true, in_peers, Rk.s_rank, sw, nullptr, nullptr, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final, Rk.d_ar_rs_f16[p],
          0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
    VX_CK(cudaEventRecord(Rk.ar_rs_done[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_rs_done[p], 0));
    }
    float* dst_a = (next_l < l_end) ? Rk.d_x_mix : Rk.d_h_final;
    kern::launch_m5_p2p_ag_f16(rs_peers_a, Rk.s_rank, sw, dst_a, n_elems, Rk.stream);
    if (next_is_moe) {
      kern::launch_m5_p2p_ag_f16(rs_peers_b, Rk.s_rank, sw, Rk.d_x_sc, n_elems, Rk.stream);
    }
    VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
  }
  st_ar_in_use[p] = true;
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(l, vxp_slot);
}

void Mistral5Engine::Impl::sp_prefill_rs_moe_buf(int r_beg, int r_end, int l, int R, int stage_id) {
  const int sw = r_end - r_beg;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  const int p = st_ar_par;
  st_ar_par ^= 1;
  const bool vxp_rec = (!pp_multi && vx_profile_on && vxp.in_step && l >= 0 && l < vxp.max_layers);
  if (vxp_rec) vxp_rec_beg(l, VxpGpuSlot::ArFfn);
  if (!pp_multi) prof_begin();
  const int64_t n_z = static_cast<int64_t>(R) * D_lat;
  const int64_t n_u = static_cast<int64_t>(R) * D;
  const int64_t n_tot = n_z + n_u;
  kern::PeerPtrs8 peers_z{}, peers_u{};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (st_ar_in_use[p]) {
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
      }
    }
    kern::launch_m5_f32_to_f16(Rk.d_ar_buf, Rk.d_ar_f16[p], n_tot, Rk.stream);
    peers_z.ptr[Rk.s_rank] = Rk.d_ar_f16[p];
    peers_u.ptr[Rk.s_rank] = Rk.d_ar_f16[p] + n_z;
    VX_CK(cudaEventRecord(Rk.ar_ready[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_ready[p], 0));
    }
    // Reduce-Scatter ONLY (no AllGather!): writes each rank's 1/sw row slice of z_routed & u_sh in place!
    kern::launch_m5_p2p_rs_f16(peers_z, Rk.s_rank, sw, Rk.d_ar_buf, Rk.d_ar_rs_f16[p], n_z, Rk.stream);
    kern::launch_m5_p2p_rs_f16(peers_u, Rk.s_rank, sw, Rk.d_ar_buf + n_z, Rk.d_ar_rs_f16[p], n_u, Rk.stream);
    VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
  }
  st_ar_in_use[p] = true;
  if (!pp_multi) prof_end(prof.allreduce);
  if (vxp_rec) vxp_rec_end(l, VxpGpuSlot::ArFfn);
}

void Mistral5Engine::Impl::sp_prefill_local_wide_res_to_next(int r_beg, int r_end, int l, int R, int stage_id) {
  const int sw = r_end - r_beg;
  const bool use_st = pp_multi && stage_id >= 0 && static_cast<size_t>(stage_id) < stages.size();
  int& st_ar_par = use_st ? stages[static_cast<size_t>(stage_id)]->ar_parity : ar_parity;
  bool* st_ar_in_use = use_st ? stages[static_cast<size_t>(stage_id)]->ar_buf_in_use : ar_buf_in_use;
  const int p = st_ar_par;
  st_ar_par ^= 1;
  const int next_l = l + 1;
  const int l_end = ranks[static_cast<size_t>(r_beg)].layer_end;
  const bool next_is_moe =
      (next_l < l_end) && (ffn_kinds[static_cast<size_t>(next_l)] == model::FfnKind::MoE) &&
      ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.shortcut_moe &&
      (ranks[static_cast<size_t>(r_beg)].layers[static_cast<size_t>(next_l)].moe.sc_norm != nullptr);
  if (!pp_multi) prof_begin();
  const int64_t n_elems = static_cast<int64_t>(R) * D;
  const size_t slice_elems = static_cast<size_t>(R / sw) * static_cast<size_t>(D);
  kern::PeerPtrs8 empty_peers{}, rs_peers_a{}, rs_peers_b{};
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (st_ar_in_use[p]) {
      for (int o = r_beg; o < r_end; ++o) {
        if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_done[p], 0));
      }
    }
    rs_peers_a.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p];
    rs_peers_b.ptr[Rk.s_rank] = Rk.d_ar_rs_f16[p] + slice_elems;
    const LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    const WideResWeights& wr = lw.ffn_wr;
    const float* u_sh = Rk.d_ar_buf + static_cast<size_t>(R) * D_lat;
    if (next_l < l_end) {
      const LayerWeights& nlw = Rk.layers[static_cast<size_t>(next_l)];
      const float* next_anorm = nlw.is_gdp ? nlw.gdp.attn_norm : nlw.mqa.attn_norm;
      if (next_is_moe) {
        kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
            false, empty_peers, Rk.s_rank, sw, Rk.d_u_routed, u_sh, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix, Rk.d_ar_rs_f16[p],
            nlw.sc_read_w[0], nlw.sc_read_w[1], nlw.sc_read_w[2], nlw.moe.sc_norm, Rk.d_x_sc, Rk.d_ar_rs_f16[p] + slice_elems,
            rms_eps, R, D, Rk.stream);
      } else {
        kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
            false, empty_peers, Rk.s_rank, sw, Rk.d_u_routed, u_sh, Rk.d_streams,
            wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
            nlw.attn_wr.read_w[0], nlw.attn_wr.read_w[1], nlw.attn_wr.read_w[2], next_anorm, Rk.d_x_mix, Rk.d_ar_rs_f16[p],
            0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, rms_eps, R, D, Rk.stream);
      }
    } else {
      kern::launch_m5_p2p_rs_wide_res_rmsnorm_f16(
          false, empty_peers, Rk.s_rank, sw, Rk.d_u_routed, u_sh, Rk.d_streams,
          wr.ret_w[0], wr.ret_w[1], wr.ret_w[2], wr.write_w[0], wr.write_w[1], wr.write_w[2],
          Rk.readout_w[0], Rk.readout_w[1], Rk.readout_w[2], Rk.output_norm, Rk.d_h_final, Rk.d_ar_rs_f16[p],
          0.0f, 0.0f, 0.0f, nullptr, nullptr, nullptr, rms_eps, R, D, Rk.stream);
    }
    VX_CK(cudaEventRecord(Rk.ar_rs_done[p], Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    for (int o = r_beg; o < r_end; ++o) {
      if (o != r) VX_CK(cudaStreamWaitEvent(Rk.stream, ranks[static_cast<size_t>(o)].ar_rs_done[p], 0));
    }
    float* dst_a = (next_l < l_end) ? Rk.d_x_mix : Rk.d_h_final;
    kern::launch_m5_p2p_ag_f16(rs_peers_a, Rk.s_rank, sw, dst_a, n_elems, Rk.stream);
    if (next_is_moe) {
      kern::launch_m5_p2p_ag_f16(rs_peers_b, Rk.s_rank, sw, Rk.d_x_sc, n_elems, Rk.stream);
    }
    VX_CK(cudaEventRecord(Rk.ar_done[p], Rk.stream));
  }
  st_ar_in_use[p] = true;
  if (!pp_multi) prof_end(prof.wide_res);
}


void Mistral5Engine::Impl::gather_embeddings_to_gpus(const std::vector<int32_t>& tokens, int r_beg, int r_end,
                               bool use_s1_buf) {
  if (r_end < 0) r_end = tp_end();
  const bool s1_buf = use_s1_buf && (h_emb_pinned_s1 != nullptr);
  float* emb_host = s1_buf ? h_emb_pinned_s1 : h_emb_pinned;
  // Wait ONLY on ranks that previously read this host buffer!
  const int sync_beg = s1_buf ? head_beg() : 0;
  const int sync_end = s1_buf ? head_end() : ((pp_hybrid || pp_multi) ? s0_end() : tp_end());
  for (int r = sync_beg; r < sync_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (Rk.emb_inflight) {
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaEventSynchronize(Rk.emb_done));
      Rk.emb_inflight = false;
    }
  }
  const int R = static_cast<int>(tokens.size());
  auto work = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      int32_t tok = tokens[static_cast<size_t>(r)];
      if (tok < 0 || tok >= V) tok = 0;
      const uint8_t* row_p = h_tok_embd + static_cast<size_t>(tok) * static_cast<size_t>(tok_embd_row_bytes);
      float* dst = emb_host + static_cast<size_t>(r) * D;
      if (tok_embd_type == static_cast<uint32_t>(GgmlType::F32)) {
        std::memcpy(dst, row_p, static_cast<size_t>(D) * sizeof(float));
      } else {
        quant::dequant_row(tok_embd_type, row_p, dst, D);
      }
    }
  };
  if (R >= 64 && load_threads > 1) {
    const int nt = std::min(load_threads, R / 32);
    run_parallel_slices(nt, [&](int t, int n) {
      work((t * R) / n, ((t + 1) * R) / n);
    });
  } else {
    work(0, R);
  }
  const size_t bytes = static_cast<size_t>(R) * D * sizeof(float);
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.d_emb, emb_host, bytes, cudaMemcpyHostToDevice, Rk.stream));
    VX_CK(cudaEventRecord(Rk.emb_done, Rk.stream));
    Rk.emb_inflight = true;
  }
  emb_inflight = true;
}


// ---- Zero-Sync PP Stage 0 -> Stage 1 Handoff (1x PCIe Push + 3x NVLink Fanout!) ----
// Non-pipelined direct handoff (used by Decode, Verify, MtpChainVerify, and single-chunk Prefill).
void Mistral5Engine::Impl::handoff_s0_to_s1_direct(int R) {
  if (!pp_hybrid || R <= 0) return;
  RankCtx& R0 = ranks[0];
  RankCtx& R1 = ranks[1];
  const int slice_cap = std::max(1, pp_buf_rows);
  for (int row0 = 0; row0 < R; row0 += slice_cap) {
    const int rb = std::min(slice_cap, R - row0);
    const size_t off_f = static_cast<size_t>(row0) * 3ULL * static_cast<size_t>(D);
    const size_t bytes = static_cast<size_t>(rb) * 3ULL * static_cast<size_t>(D) * sizeof(float);
    if (pp_p2p_handoff) {
      VX_CK(cudaSetDevice(R0.dev));
      if (pp_s1_read_inflight[0]) {
        for (int r = 1; r < W; ++r) {
          VX_CK(cudaStreamWaitEvent(R0.stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[0], 0));
        }
      }
      VX_CK(cudaMemcpyPeerAsync(R1.d_pp_streams[0], R1.dev, R0.d_streams + off_f, R0.dev, bytes, R0.stream));
      VX_CK(cudaEventRecord(R0.pp_s1_recv[0], R0.stream));
    } else {
      VX_CK(cudaSetDevice(R0.dev));
      if (pp_s1_read_inflight[0]) {
        VX_CK(cudaStreamWaitEvent(R0.stream, R1.pp_s1_recv[0], 0));
      }
      VX_CK(cudaMemcpyAsync(h_pp_streams[0], R0.d_streams + off_f, bytes, cudaMemcpyDeviceToHost, R0.stream));
      VX_CK(cudaEventRecord(R0.pp_s0_done[0], R0.stream));
      VX_CK(cudaSetDevice(R1.dev));
      VX_CK(cudaStreamWaitEvent(R1.copy_stream, R0.pp_s0_done[0], 0));
      if (pp_s1_read_inflight[0]) {
        for (int r = 1; r < W; ++r) {
          VX_CK(cudaStreamWaitEvent(R1.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[0], 0));
        }
      }
      VX_CK(cudaMemcpyAsync(R1.d_pp_streams[0], h_pp_streams[0], bytes, cudaMemcpyHostToDevice, R1.copy_stream));
      VX_CK(cudaEventRecord(R1.pp_s1_recv[0], R1.copy_stream));
    }
    cudaEvent_t recv_ev = pp_p2p_handoff ? R0.pp_s1_recv[0] : R1.pp_s1_recv[0];
    for (int r = 1; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamWaitEvent(Rk.stream, recv_ev, 0));
      if (r == 1) {
        VX_CK(cudaMemcpyAsync(R1.d_streams + off_f, R1.d_pp_streams[0], bytes,
                              cudaMemcpyDeviceToDevice, R1.stream));
      } else {
        VX_CK(cudaMemcpyPeerAsync(Rk.d_streams + off_f, Rk.dev, R1.d_pp_streams[0], R1.dev, bytes, Rk.stream));
      }
      VX_CK(cudaEventRecord(Rk.pp_s1_read_done[0], Rk.stream));
    }
    pp_s1_read_inflight[0] = true;
  }
}


// Double-buffered pipelined handoff on async copy_stream (overlaps R0 compute[k+1] || PCIe[k] || Stage 1 compute[k-1]!).
void Mistral5Engine::Impl::handoff_s0_to_s1_pipe(int R, int b, bool b_s0_used) {
  RankCtx& R0 = ranks[0];
  RankCtx& R1 = ranks[1];
  const size_t bytes = static_cast<size_t>(R) * 3ULL * static_cast<size_t>(D) * sizeof(float);
  // 1. Copy R0.d_streams -> R0.d_pp_streams[b] (0.02 ms local HBM D2D) so R0.stream immediately moves on to chunk k+1!
  VX_CK(cudaSetDevice(R0.dev));
  if (b_s0_used) {
    VX_CK(cudaStreamWaitEvent(R0.stream, R0.pp_s1_recv[b], 0));
  }
  VX_CK(cudaMemcpyAsync(R0.d_pp_streams[b], R0.d_streams, bytes, cudaMemcpyDeviceToDevice, R0.stream));
  VX_CK(cudaEventRecord(R0.pp_s0_done[b], R0.stream));

  // 2. Async PCIe transfer R0.d_pp_streams[b] -> R1.d_pp_streams[b] on copy_stream!
  if (pp_p2p_handoff) {
    VX_CK(cudaSetDevice(R0.dev));
    VX_CK(cudaStreamWaitEvent(R0.copy_stream, R0.pp_s0_done[b], 0));
    if (pp_s1_read_inflight[b]) {
      for (int r = 1; r < W; ++r) {
        VX_CK(cudaStreamWaitEvent(R0.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[b], 0));
      }
    }
    VX_CK(cudaMemcpyPeerAsync(R1.d_pp_streams[b], R1.dev, R0.d_pp_streams[b], R0.dev, bytes, R0.copy_stream));
    VX_CK(cudaEventRecord(R0.pp_s1_recv[b], R0.copy_stream));
  } else {
    VX_CK(cudaSetDevice(R0.dev));
    VX_CK(cudaStreamWaitEvent(R0.copy_stream, R0.pp_s0_done[b], 0));
    if (pp_s1_read_inflight[b]) {
      VX_CK(cudaStreamWaitEvent(R0.copy_stream, R1.pp_s1_recv[b], 0));
    }
    VX_CK(cudaMemcpyAsync(h_pp_streams[b], R0.d_pp_streams[b], bytes, cudaMemcpyDeviceToHost, R0.copy_stream));
    VX_CK(cudaEventRecord(R0.pp_s1_recv[b], R0.copy_stream));

    VX_CK(cudaSetDevice(R1.dev));
    VX_CK(cudaStreamWaitEvent(R1.copy_stream, R0.pp_s1_recv[b], 0));
    if (pp_s1_read_inflight[b]) {
      for (int r = 1; r < W; ++r) {
        VX_CK(cudaStreamWaitEvent(R1.copy_stream, ranks[static_cast<size_t>(r)].pp_s1_read_done[b], 0));
      }
    }
    VX_CK(cudaMemcpyAsync(R1.d_pp_streams[b], h_pp_streams[b], bytes, cudaMemcpyHostToDevice, R1.copy_stream));
    VX_CK(cudaEventRecord(R1.pp_s1_recv[b], R1.copy_stream));
  }

  // 3. Stage 1 NVLink fanout R1.d_pp_streams[b] -> Rk.d_streams (r = 1..W-1)
  cudaEvent_t recv_ev = pp_p2p_handoff ? R0.pp_s1_recv[b] : R1.pp_s1_recv[b];
  for (int r = 1; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamWaitEvent(Rk.stream, recv_ev, 0));
    if (r == 1) {
      VX_CK(cudaMemcpyAsync(R1.d_streams, R1.d_pp_streams[b], bytes, cudaMemcpyDeviceToDevice, R1.stream));
    } else {
      VX_CK(cudaMemcpyPeerAsync(Rk.d_streams, Rk.dev, R1.d_pp_streams[b], R1.dev, bytes, Rk.stream));
    }
    VX_CK(cudaEventRecord(Rk.pp_s1_read_done[b], Rk.stream));
  }
  pp_s1_read_inflight[b] = true;
}


// ---- Zero-Copy GPU Shape Helpers (Grammar Bitmask + <=64 Penalties + Per-Row 1/T + Global Top-K Merge) ----
void Mistral5Engine::Impl::prepare_gpu_shapes(const LogitShapeRow* shapes, int R, int row_off,
                                              bool& any_mask, bool& any_pen, bool& any_temp) {
  any_mask = false;
  any_pen = false;
  any_temp = false;
  if (!shapes || R <= 0) return;
  for (int i = 0; i < R; ++i) {
    const LogitShapeRow& sh = shapes[row_off + i];
    if (sh.has_mask()) any_mask = true;
    if (sh.has_penalties()) any_pen = true;
    if (sh.has_temperature()) any_temp = true;
  }
  if (any_mask) {
    for (int i = 0; i < R; ++i) {
      uint32_t* dst = h_mask_pinned + static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words);
      const LogitShapeRow& sh = shapes[row_off + i];
      if (sh.has_mask()) {
        const size_t copy_w = std::min(sh.mask_words.size(), static_cast<size_t>(mask_stride_words));
        std::memcpy(dst, sh.mask_words.data(), copy_w * sizeof(uint32_t));
        if (copy_w < static_cast<size_t>(mask_stride_words)) {
          std::memset(dst + copy_w, 0, (static_cast<size_t>(mask_stride_words) - copy_w) * sizeof(uint32_t));
        }
      } else {
        std::memset(dst, 0xFF, static_cast<size_t>(mask_stride_words) * sizeof(uint32_t));
      }
    }
  }
  if (any_pen) {
    for (int i = 0; i < R; ++i) {
      kern::M5PenaltyDesc& d = h_pen_pinned[i];
      d = {};
      const LogitShapeRow& sh = shapes[row_off + i];
      if (sh.has_penalties()) {
        const int n = static_cast<int>(std::min<size_t>({sh.pen_ids.size(), sh.pen_cnts.size(), 64}));
        d.n = n;
        d.repeat_penalty = sh.repeat_penalty;
        d.presence_penalty = sh.presence_penalty;
        d.frequency_penalty = sh.frequency_penalty;
        for (int k = 0; k < n; ++k) {
          d.ids[k] = sh.pen_ids[static_cast<size_t>(k)];
          d.cnts[k] = sh.pen_cnts[static_cast<size_t>(k)];
        }
      }
    }
  }
  if (any_temp && h_topk_inv_t_pinned) {
    for (int i = 0; i < R; ++i) {
      const LogitShapeRow& sh = shapes[row_off + i];
      h_topk_inv_t_pinned[i] = sh.has_temperature() ? (1.0f / sh.temperature) : 0.0f;
    }
  }
}


void Mistral5Engine::Impl::upload_rank_mask_slice(RankCtx& Rk, int R) {
  if (R <= 0 || Rk.V_l <= 0) return;
  const int w_beg = Rk.v0 >> 5;
  const int w_end = ((Rk.v0 + Rk.V_l - 1) >> 5) + 1;
  const int w_cnt = std::max(0, std::min(mask_stride_words, w_end) - w_beg);
  if (w_cnt <= 0) return;
  if (R == 1 || w_cnt == mask_stride_words) {
    VX_CK(cudaMemcpyAsync(Rk.d_mask_words + w_beg, h_mask_pinned + w_beg,
                          static_cast<size_t>(R == 1 ? w_cnt : R * mask_stride_words) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, Rk.stream));
  } else {
    for (int i = 0; i < R; ++i) {
      const size_t off = static_cast<size_t>(i) * static_cast<size_t>(mask_stride_words) + static_cast<size_t>(w_beg);
      VX_CK(cudaMemcpyAsync(Rk.d_mask_words + off, h_mask_pinned + off,
                            static_cast<size_t>(w_cnt) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, Rk.stream));
    }
  }
}


void Mistral5Engine::Impl::merge_global_topk_rows(int R, int K_fetch, int K_out, int row_off,
                            std::vector<TopKRow>& topk_out, std::vector<int32_t>& argmax_out,
                            bool has_stats) {
  static_assert(sizeof(kern::M5TopKStats) == sizeof(M5TopKShardStats), "M5TopKStats layout mismatch");
  const int r_beg = head_beg();
  const int r_end = head_end();
  const int sw = r_end - r_beg;
  const float* vals_ptrs[kMaxWorld] = {};
  const int32_t* ids_ptrs[kMaxWorld] = {};
  int32_t cnts[kMaxWorld] = {};
  M5TopKShardStats stats[kMaxWorld] = {};
  for (int i = 0; i < R; ++i) {
    bool all_stats_valid = has_stats;
    for (int r = r_beg; r < r_end; ++r) {
      const int s = r - r_beg;
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      vals_ptrs[s] = Rk.h_topk_vals + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
      ids_ptrs[s] = Rk.h_topk_ids + static_cast<size_t>(i) * static_cast<size_t>(K_fetch);
      cnts[s] = Rk.h_topk_cnt[i];
      if (has_stats && Rk.h_topk_stats) {
        std::memcpy(&stats[s], &Rk.h_topk_stats[i], sizeof(M5TopKShardStats));
      } else {
        all_stats_valid = false;
      }
    }
    merge_m5_topk_shards(sw, K_fetch, K_out, vals_ptrs, ids_ptrs, cnts,
                         all_stats_valid ? stats : nullptr,
                         topk_out[static_cast<size_t>(row_off + i)],
                         argmax_out[static_cast<size_t>(row_off + i)]);
  }
}

bool Mistral5Engine::Impl::fetch_last_lm_logits_row(int row_idx, std::vector<float>& out_logits) {
  if (remote_pp_active && !remote_pp_is_head && pp_client) {
    std::string err;
    return pp_client->fetch_last_lm_logits_row(row_idx, V, out_logits, &err);
  }
  if (row_idx < last_logits_r0 || row_idx >= last_logits_r1) return false;
  const int loc_i = row_idx - last_logits_r0;
  const int r_beg = head_beg();
  const int r_end = head_end();
  for (int r = r_beg; r < r_end; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (!Rk.d_logits || !Rk.h_logits_pinned || loc_i < 0 || loc_i >= Rk.logits_rows_cap) return false;
  }
  out_logits.resize(static_cast<size_t>(V));
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpyAsync(Rk.h_logits_pinned,
                          Rk.d_logits + static_cast<size_t>(loc_i) * static_cast<size_t>(Rk.V_l),
                          static_cast<size_t>(Rk.V_l) * sizeof(float),
                          cudaMemcpyDeviceToHost, Rk.stream));
  }
  for (int r = r_beg; r < r_end; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    std::memcpy(out_logits.data() + Rk.v0, Rk.h_logits_pinned,
                static_cast<size_t>(Rk.V_l) * sizeof(float));
  }
  return true;
}


// ---- Distributed Vocab-Sharded LM Head + Argmax / Shaped Top-K / Optional Full Logits Gather ----
void Mistral5Engine::Impl::run_lm_head(const float* const* h_in_per_rank, int n_rows, bool want_logits,
                 std::vector<int32_t>& argmax_out, std::vector<std::vector<float>>* logits_out,
                 int top_k, const LogitShapeRow* shapes,
                 std::vector<TopKRow>* topk_out,
                 std::vector<float>* argmax_prob_out) {
  last_logits_r0 = 0;
  last_logits_r1 = 0;
  argmax_out.assign(static_cast<size_t>(n_rows), -1);
  if (argmax_prob_out) argmax_prob_out->assign(static_cast<size_t>(n_rows), 1.0f);
  if (want_logits && logits_out) {
    logits_out->resize(static_cast<size_t>(n_rows));
    for (int i = 0; i < n_rows; ++i) (*logits_out)[static_cast<size_t>(i)].resize(static_cast<size_t>(V));
  }
  const int eff_topk = (!want_logits && top_k > 0 && topk_out != nullptr) ? std::min(top_k, kMaxGpuTopK) : 0;
  if (eff_topk > 0) topk_out->resize(static_cast<size_t>(n_rows));

  const int r_beg = head_beg();
  const int r_end = head_end();
  const bool det = det_mode();
  const int chunk_cap = std::min(ranks[static_cast<size_t>(r_beg)].logits_rows_cap, kLl8MaxRows);
  for (int r0 = 0; r0 < n_rows; r0 += chunk_cap) {
    const int rb = std::min(chunk_cap, n_rows - r0);
    bool any_mask = false, any_pen = false, any_temp = false;
    if (!want_logits && shapes) prepare_gpu_shapes(shapes, rb, r0, any_mask, any_pen, any_temp);
    const bool need_topk_or_pen = !want_logits && (eff_topk > 0 || any_pen);
    bool wrote_d_logits = false;

    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      if (any_mask) upload_rank_mask_slice(Rk, rb);
      if (any_pen) {
        VX_CK(cudaMemcpyAsync(Rk.d_pen_desc, h_pen_pinned,
                              static_cast<size_t>(rb) * sizeof(kern::M5PenaltyDesc),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (eff_topk > 0 && any_temp && Rk.d_topk_inv_t && h_topk_inv_t_pinned) {
        VX_CK(cudaMemcpyAsync(Rk.d_topk_inv_t, h_topk_inv_t_pinned,
                              static_cast<size_t>(rb) * sizeof(float),
                              cudaMemcpyHostToDevice, Rk.stream));
      }
      if (!pp_multi && prof_on && r == r_beg) prof_begin();
      const float* h_ptr = h_in_per_rank[r] + static_cast<size_t>(r0) * D;
      const uint32_t* mw = any_mask ? Rk.d_mask_words : nullptr;
      const int ms = any_mask ? mask_stride_words : 0;
      const bool want_zsum = (argmax_prob_out != nullptr);
      if (!want_logits && !need_topk_or_pen && Rk.lm_head.lora_slot < 0 &&
          Rk.lm_head.type == kern::kM5TypeQ8S && rb <= kLl8MaxRows &&
          kern::launch_m5_lm_head_q8s_argmax(Rk.lm_head.ptr, h_ptr, rb, Rk.V_l, Rk.v0, D,
                                             Rk.d_lm_blk_val, Rk.d_lm_blk_idx,
                                             Rk.d_argmax_val, Rk.d_argmax_idx, Rk.stream, mw, ms,
                                             want_zsum ? Rk.d_lm_blk_zsum : nullptr,
                                             want_zsum ? Rk.d_argmax_zsum : nullptr,
                                             Rk.d_q8_x, det)) {
        // Fused Row-Planar Q8S (or Hi+Lo dp4a) LM head + (optional masked) argmax + COMPUTE_ZSUM=want_zsum!
      } else {
        wrote_d_logits = true;
        launch_linear(Rk, Rk.lm_head, h_ptr, Rk.d_logits, rb, D, Rk.V_l, false, det);
        if (any_pen) {
          kern::launch_m5_apply_logit_penalties(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_pen_desc, Rk.stream);
        }
        if (eff_topk > 0) {
          const kern::M5TopKScratch tk_sc = Rk.topk_scratch();
          kern::launch_m5_logits_topk(Rk.d_logits, rb, Rk.V_l, Rk.v0, eff_topk, mw, ms,
                                      Rk.d_topk_vals, Rk.d_topk_ids, Rk.d_topk_cnt, Rk.stream,
                                      any_temp ? Rk.d_topk_inv_t : nullptr, Rk.d_topk_stats, &tk_sc);
        } else {
          kern::launch_m5_argmax(Rk.d_logits, rb, Rk.V_l, Rk.v0, Rk.d_argmax_val, Rk.d_argmax_idx,
                                 Rk.stream, mw, ms, want_zsum ? Rk.d_argmax_zsum : nullptr);
        }
      }
      if (!pp_multi && prof_on && r == r_beg) prof_end(prof.lm_head);
      if (eff_topk > 0) {
        VX_CK(cudaMemcpyAsync(Rk.h_topk_vals, Rk.d_topk_vals,
                              static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_topk_ids, Rk.d_topk_ids,
                              static_cast<size_t>(rb) * static_cast<size_t>(eff_topk) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_topk_cnt, Rk.d_topk_cnt,
                              static_cast<size_t>(rb) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        if (Rk.h_topk_stats && Rk.d_topk_stats) {
          VX_CK(cudaMemcpyAsync(Rk.h_topk_stats, Rk.d_topk_stats,
                                static_cast<size_t>(rb) * sizeof(kern::M5TopKStats),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
      } else {
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_val, Rk.d_argmax_val, static_cast<size_t>(rb) * sizeof(float),
                              cudaMemcpyDeviceToHost, Rk.stream));
        VX_CK(cudaMemcpyAsync(Rk.h_argmax_idx, Rk.d_argmax_idx, static_cast<size_t>(rb) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, Rk.stream));
        if (want_zsum) {
          VX_CK(cudaMemcpyAsync(Rk.h_argmax_zsum, Rk.d_argmax_zsum, static_cast<size_t>(rb) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
        }
      }
      if (want_logits && logits_out) {
        if (Rk.h_logits_pinned) {
          VX_CK(cudaMemcpyAsync(Rk.h_logits_pinned, Rk.d_logits,
                                static_cast<size_t>(rb) * static_cast<size_t>(Rk.V_l) * sizeof(float),
                                cudaMemcpyDeviceToHost, Rk.stream));
        } else {
          for (int i = 0; i < rb; ++i) {
            float* dst = (*logits_out)[static_cast<size_t>(r0 + i)].data() + Rk.v0;
            VX_CK(cudaMemcpyAsync(dst, Rk.d_logits + static_cast<size_t>(i) * Rk.V_l,
                                  static_cast<size_t>(Rk.V_l) * sizeof(float), cudaMemcpyDeviceToHost, Rk.stream));
          }
        }
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      VX_CK(cudaSetDevice(Rk.dev));
      VX_CK(cudaStreamSynchronize(Rk.stream));
      if (want_logits && logits_out && Rk.h_logits_pinned) {
        for (int i = 0; i < rb; ++i) {
          std::memcpy((*logits_out)[static_cast<size_t>(r0 + i)].data() + Rk.v0,
                      Rk.h_logits_pinned + static_cast<size_t>(i) * static_cast<size_t>(Rk.V_l),
                      static_cast<size_t>(Rk.V_l) * sizeof(float));
        }
      }
    }
    if (wrote_d_logits) {
      last_logits_r0 = r0;
      last_logits_r1 = r0 + rb;
    } else {
      last_logits_r0 = 0;
      last_logits_r1 = 0;
    }
    if (pp_multi && !stages.empty()) {
      stages.back()->ll8_eager_pending = false;
    } else {
      ll8_eager_pending = false;
    }
    if (eff_topk > 0) {
      merge_global_topk_rows(rb, eff_topk, eff_topk, r0, *topk_out, argmax_out, /*has_stats=*/true);
    } else {
      for (int i = 0; i < rb; ++i) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = V;
        for (int r = r_beg; r < r_end; ++r) {
          const float v = ranks[static_cast<size_t>(r)].h_argmax_val[i];
          const int32_t id = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
          if (id >= 0 && (best_id >= V || v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
          }
        }
        argmax_out[static_cast<size_t>(r0 + i)] = (best_id < V) ? best_id : -1;
        if (argmax_prob_out && best_id < V && std::isfinite(best_v)) {
          double z_tot = 0.0;
          for (int r = r_beg; r < r_end; ++r) {
            const float rv = ranks[static_cast<size_t>(r)].h_argmax_val[i];
            const int32_t rid = ranks[static_cast<size_t>(r)].h_argmax_idx[i];
            const float rz = ranks[static_cast<size_t>(r)].h_argmax_zsum[i];
            if (rid >= 0 && std::isfinite(rv) && rz > 0.0f) {
              z_tot += static_cast<double>(rz) * std::exp(static_cast<double>(rv - best_v));
            }
          }
          (*argmax_prob_out)[static_cast<size_t>(r0 + i)] =
              (z_tot > 0.0 && std::isfinite(z_tot)) ? static_cast<float>(std::clamp(1.0 / z_tot, 0.0, 1.0)) : 1.0f;
        }
      }
    }
  }
}


void Mistral5Engine::Impl::apply_lora(RankCtx& Rk, int slot, const float* x, int ldx,
                                      float* y, int ldy, int R) {
  if (slot < 0 || static_cast<size_t>(slot) >= Rk.lora_slots.size() || R <= 0 ||
      !Rk.d_lora_scales || !Rk.d_lora_tmp) {
    return;
  }
  const auto& binds = Rk.lora_slots[static_cast<size_t>(slot)];
  if (binds.empty()) return;
  for (int r0 = 0; r0 < R; r0 += kLoraTileRows) {
    const int tile_r = std::min(kLoraTileRows, R - r0);
    const float* xt = x + static_cast<size_t>(r0) * static_cast<size_t>(ldx);
    float* yt = y + static_cast<size_t>(r0) * static_cast<size_t>(ldy);
    for (const auto& b : binds) {
      kern::launch_m5_lora_add(b, xt, ldx, yt, ldy, tile_r, Rk.d_lora_tmp, Rk.d_lora_scales, Rk.stream);
    }
  }
}


void Mistral5Engine::Impl::launch_linear(RankCtx& Rk, const DevMatrix& W, const float* X, float* Y,
                                         int R, int ld_x, int ld_y, bool add_to_y, bool det,
                                         bool use_q8_scratch) {
  kern::launch_m5_linear(&Rk.cublas, W.type, W.ptr, X, Y, R, W.rows, W.cols, ld_x, ld_y,
                         add_to_y, cfg.exact_mode, det, use_q8_scratch ? Rk.d_q8_x : nullptr, Rk.stream);
  if (W.lora_slot >= 0) apply_lora(Rk, W.lora_slot, X, ld_x, Y, ld_y, R);
}


void Mistral5Engine::Impl::enqueue_gdp_qkv_ab(RankCtx& Rk, const GdpLayerWeights& g, int R, bool det) {
  const int conv_C = Rk.H_l * 704;
  if (g.qkv_ab_fused) {
    kern::M5SplitOut4 outs{};
    outs.y[0] = Rk.d_qkv;    outs.ld[0] = conv_C;      outs.end_m[0] = conv_C;
    outs.y[1] = Rk.d_z_gate; outs.ld[1] = Rk.H_l * 64; outs.end_m[1] = Rk.H_l * 768;
    outs.y[2] = Rk.d_a_buf;  outs.ld[2] = Rk.H_l;      outs.end_m[2] = Rk.H_l * 769;
    outs.y[3] = Rk.d_b_buf;  outs.ld[3] = Rk.H_l * 3;  outs.end_m[3] = Rk.H_l * 772;
    kern::launch_m5_linear_split4(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                  outs, 4, R, Rk.H_l * 772, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  } else if (g.qkv_gate_fused && g.ab_fused && g.qkv_w.type == kern::kM5TypeQ8S) {
    kern::M5SplitOut4 oq{};
    oq.y[0] = Rk.d_qkv;    oq.ld[0] = conv_C;      oq.end_m[0] = conv_C;
    oq.y[1] = Rk.d_z_gate; oq.ld[1] = Rk.H_l * 64; oq.end_m[1] = Rk.H_l * 768;
    kern::M5SplitOut4 of{};
    of.y[0] = Rk.d_a_buf;  of.ld[0] = Rk.H_l;      of.end_m[0] = Rk.H_l;
    of.y[1] = Rk.d_b_buf;  of.ld[1] = Rk.H_l * 3;  of.end_m[1] = Rk.H_l * 4;
    kern::launch_m5_linear_q8s_plus_float(&Rk.cublas,
                                          g.qkv_w.ptr, Rk.H_l * 768, oq, 2,
                                          g.ab_w.type, g.ab_w.ptr, Rk.H_l * 4, of, 2,
                                          Rk.d_x_mix, R, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  } else {
    if (g.qkv_gate_fused) {
      kern::launch_m5_linear_split2(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix,
                                    Rk.d_qkv, conv_C, Rk.d_z_gate, Rk.H_l * 64,
                                    R, conv_C, Rk.H_l * 768, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      if (g.qkv_fused) {
        kern::launch_m5_linear(&Rk.cublas, g.qkv_w.type, g.qkv_w.ptr, Rk.d_x_mix, Rk.d_qkv,
                               R, conv_C, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      } else {
        kern::launch_m5_linear(&Rk.cublas, g.attn_q.type, g.attn_q.ptr, Rk.d_x_mix, Rk.d_qkv,
                               R, Rk.H_l * 128, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        kern::launch_m5_linear(&Rk.cublas, g.attn_k.type, g.attn_k.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 128,
                               R, Rk.H_l * 384, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
        kern::launch_m5_linear(&Rk.cublas, g.attn_v.type, g.attn_v.ptr, Rk.d_x_mix, Rk.d_qkv + Rk.H_l * 512,
                               R, Rk.H_l * 192, D, D, conv_C, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      }
      kern::launch_m5_linear(&Rk.cublas, g.attn_gate.type, g.attn_gate.ptr, Rk.d_x_mix, Rk.d_z_gate,
                             R, Rk.H_l * 64, D, D, Rk.H_l * 64, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    }
    if (g.ab_fused) {
      kern::launch_m5_linear_split2(&Rk.cublas, g.ab_w.type, g.ab_w.ptr, Rk.d_x_mix,
                                    Rk.d_a_buf, Rk.H_l, Rk.d_b_buf, Rk.H_l * 3,
                                    R, Rk.H_l, Rk.H_l * 4, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      kern::launch_m5_linear(&Rk.cublas, g.ssm_alpha.type, g.ssm_alpha.ptr, Rk.d_x_mix, Rk.d_a_buf,
                             R, Rk.H_l, D, D, Rk.H_l, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, g.ssm_beta.type, g.ssm_beta.ptr, Rk.d_x_mix, Rk.d_b_buf,
                             R, Rk.H_l * 3, D, D, Rk.H_l * 3, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    }
  }
  if (g.lora_q >= 0) apply_lora(Rk, g.lora_q, Rk.d_x_mix, D, Rk.d_qkv, conv_C, R);
  if (g.lora_k >= 0) apply_lora(Rk, g.lora_k, Rk.d_x_mix, D, Rk.d_qkv + Rk.H_l * 128, conv_C, R);
  if (g.lora_v >= 0) apply_lora(Rk, g.lora_v, Rk.d_x_mix, D, Rk.d_qkv + Rk.H_l * 512, conv_C, R);
  if (g.lora_gate >= 0) apply_lora(Rk, g.lora_gate, Rk.d_x_mix, D, Rk.d_z_gate, Rk.H_l * 64, R);
  if (g.lora_alpha >= 0) apply_lora(Rk, g.lora_alpha, Rk.d_x_mix, D, Rk.d_a_buf, Rk.H_l, R);
  if (g.lora_beta >= 0) apply_lora(Rk, g.lora_beta, Rk.d_x_mix, D, Rk.d_b_buf, Rk.H_l * 3, R);
}


void Mistral5Engine::Impl::enqueue_mqa_qkv_idx(RankCtx& Rk, const MqaLayerWeights& m, int R, bool det, bool kv_only) {
  const int q_rows = Rk.Q_l * 256;
  if (kv_only) {
    if (m.qkv_idx_fused) {
      kern::M5SplitOut4 outs{};
      outs.y[0] = Rk.d_k_mqa;     outs.ld[0] = 256;   outs.end_m[0] = 256;
      outs.y[1] = Rk.d_v_mqa;     outs.ld[1] = 256;   outs.end_m[1] = 512;
      outs.y[2] = Rk.d_k_idx_raw; outs.ld[2] = idx_D; outs.end_m[2] = 512 + idx_D;
      kern::launch_m5_linear_split4(&Rk.cublas, m.qkv_w.type, m.qkv_w.ptr, Rk.d_x_mix,
                                    outs, 3, R, 512 + idx_D, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else if (m.qkv_fused && m.qkv_w.type == kern::kM5TypeQ8S) {
      kern::M5SplitOut4 oq{};
      oq.y[0] = Rk.d_k_mqa; oq.ld[0] = 256; oq.end_m[0] = 256;
      oq.y[1] = Rk.d_v_mqa; oq.ld[1] = 256; oq.end_m[1] = 512;
      kern::M5SplitOut4 of{};
      of.y[0] = Rk.d_k_idx_raw; of.ld[0] = idx_D; of.end_m[0] = idx_D;
      kern::launch_m5_linear_q8s_plus_float(&Rk.cublas,
                                            m.qkv_w.ptr, 512, oq, 2,
                                            m.idx_k.type, m.idx_k.ptr, idx_D, of, 1,
                                            Rk.d_x_mix, R, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else if (m.qkv_fused) {
      kern::launch_m5_linear_split2(&Rk.cublas, m.qkv_w.type, m.qkv_w.ptr, Rk.d_x_mix,
                                    Rk.d_k_mqa, 256, Rk.d_v_mqa, 256,
                                    R, 256, 512, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                             R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    } else {
      kern::launch_m5_linear(&Rk.cublas, m.attn_k.type, m.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.attn_v.type, m.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                             R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
      kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                             R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    }
    if (m.lora_k >= 0) apply_lora(Rk, m.lora_k, Rk.d_x_mix, D, Rk.d_k_mqa, 256, R);
    if (m.lora_v >= 0) apply_lora(Rk, m.lora_v, Rk.d_x_mix, D, Rk.d_v_mqa, 256, R);
    if (m.lora_idx_k >= 0) apply_lora(Rk, m.lora_idx_k, Rk.d_x_mix, D, Rk.d_k_idx_raw, idx_D, R);
    return;
  }

  if (m.qkv_idx_fused) {
    kern::M5SplitOut4 outs{};
    outs.y[0] = Rk.d_k_mqa;     outs.ld[0] = 256;    outs.end_m[0] = 256;
    outs.y[1] = Rk.d_v_mqa;     outs.ld[1] = 256;    outs.end_m[1] = 512;
    outs.y[2] = Rk.d_k_idx_raw; outs.ld[2] = idx_D;  outs.end_m[2] = 512 + idx_D;
    outs.y[3] = Rk.d_q_mqa;     outs.ld[3] = q_rows; outs.end_m[3] = 512 + idx_D + q_rows;
    kern::launch_m5_linear_split4(&Rk.cublas, m.qkv_w.type, m.qkv_w.ptr, Rk.d_x_mix,
                                  outs, 4, R, 512 + idx_D + q_rows, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  } else if (m.qkv_fused && m.qkv_w.type == kern::kM5TypeQ8S) {
    kern::M5SplitOut4 oq{};
    oq.y[0] = Rk.d_k_mqa; oq.ld[0] = 256;    oq.end_m[0] = 256;
    oq.y[1] = Rk.d_v_mqa; oq.ld[1] = 256;    oq.end_m[1] = 512;
    oq.y[2] = Rk.d_q_mqa; oq.ld[2] = q_rows; oq.end_m[2] = 512 + q_rows;
    kern::M5SplitOut4 of{};
    of.y[0] = Rk.d_k_idx_raw; of.ld[0] = idx_D; of.end_m[0] = idx_D;
    kern::launch_m5_linear_q8s_plus_float(&Rk.cublas,
                                          m.qkv_w.ptr, 512 + q_rows, oq, 3,
                                          m.idx_k.type, m.idx_k.ptr, idx_D, of, 1,
                                          Rk.d_x_mix, R, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  } else if (m.qkv_fused) {
    kern::M5SplitOut4 oq{};
    oq.y[0] = Rk.d_k_mqa; oq.ld[0] = 256;    oq.end_m[0] = 256;
    oq.y[1] = Rk.d_v_mqa; oq.ld[1] = 256;    oq.end_m[1] = 512;
    oq.y[2] = Rk.d_q_mqa; oq.ld[2] = q_rows; oq.end_m[2] = 512 + q_rows;
    kern::launch_m5_linear_split4(&Rk.cublas, m.qkv_w.type, m.qkv_w.ptr, Rk.d_x_mix,
                                  oq, 3, R, 512 + q_rows, D, D, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                           R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  } else {
    kern::launch_m5_linear(&Rk.cublas, m.attn_q.type, m.attn_q.ptr, Rk.d_x_mix, Rk.d_q_mqa,
                           R, q_rows, D, D, q_rows, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_k.type, m.attn_k.ptr, Rk.d_x_mix, Rk.d_k_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.attn_v.type, m.attn_v.ptr, Rk.d_x_mix, Rk.d_v_mqa,
                           R, 256, D, D, 256, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
    kern::launch_m5_linear(&Rk.cublas, m.idx_k.type, m.idx_k.ptr, Rk.d_x_mix, Rk.d_k_idx_raw,
                           R, idx_D, D, D, idx_D, false, cfg.exact_mode, det, Rk.d_q8_x, Rk.stream);
  }
  if (m.lora_q >= 0) apply_lora(Rk, m.lora_q, Rk.d_x_mix, D, Rk.d_q_mqa, q_rows, R);
  if (m.lora_k >= 0) apply_lora(Rk, m.lora_k, Rk.d_x_mix, D, Rk.d_k_mqa, 256, R);
  if (m.lora_v >= 0) apply_lora(Rk, m.lora_v, Rk.d_x_mix, D, Rk.d_v_mqa, 256, R);
  if (m.lora_idx_k >= 0) apply_lora(Rk, m.lora_idx_k, Rk.d_x_mix, D, Rk.d_k_idx_raw, idx_D, R);
}


void Mistral5Engine::Impl::trace_streams_row0(const char* tag, int stage_id) {
  if (!trace_on) return;
  RankCtx& RL = ranks[static_cast<size_t>((pp_hybrid && stage_id == 1) ? s1_beg() : 0)];
  VX_CK(cudaSetDevice(RL.dev));
  kern::launch_m5_stream_trace(RL.d_streams, D, RL.d_trace7, RL.stream);
  float h7[7] = {};
  VX_CK(cudaMemcpyAsync(h7, RL.d_trace7, sizeof(h7), cudaMemcpyDeviceToHost, RL.stream));
  VX_CK(cudaStreamSynchronize(RL.stream));
  std::printf("[m5-trace] %-7s s_l2=[%.4f, %.4f, %.4f] s0_head4=[%.6f, %.6f, %.6f, %.6f]\n",
              tag, h7[0], h7[1], h7[2], h7[3], h7[4], h7[5], h7[6]);
  std::fflush(stdout);
}

}  // namespace vx::mistral5::vtq_mod
