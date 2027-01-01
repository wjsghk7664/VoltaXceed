// Mistral 5 Volta sm_70 engine TU (load): Device/topology initialization, weight/expert loading, scratch sizing, slot lifecycle, and teardown.
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

#include "gpu/engine.h"
#include "plan/super_chunk_policy.h"
#include "platform/ram_probe.h"

namespace vx::mistral5::vtq_mod {

namespace {

uint64_t compute_m5_usable_vram_after_wddm(int dev, size_t vf, size_t vt,
                                           double vram_margin_gb, uint64_t lazy_res_b) {
  size_t eff_free = vf;
#if defined(_WIN32)
  double eff_margin_b = std::max(0.25, vram_margin_gb) * 1e9;
#else
  double eff_margin_b = std::max(0.08, vram_margin_gb) * 1e9;
#endif
#if defined(_WIN32)
  double wddm_clamped_off = 0.0;
  if (vt > 0) {
    int tcc = 0;
    (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev);
    if (!tcc) {
      const size_t raw_free = eff_free;
      const size_t wddm_cap = gpu::wddm_proc_cap_bytes(vt, false);
      const size_t used_est = (vt > eff_free) ? (vt - eff_free) : 0;
      const size_t cap_left = (wddm_cap > used_est) ? (wddm_cap - used_est) : 0;
      eff_free = std::min(eff_free, cap_left);
      if (raw_free > eff_free) wddm_clamped_off = static_cast<double>(raw_free - eff_free);
    }
  }
  if (wddm_clamped_off > 0.0) {
    double wddm_post_mb = 256.0;
    if (const char* s_pm = std::getenv("VX_WDDM_POST_MARGIN_MB"); s_pm && *s_pm) {
      const double pm = std::atof(s_pm);
      if (std::isfinite(pm) && pm > 0.0 && pm <= 1e6) wddm_post_mb = pm;
    }
    eff_margin_b = std::max(wddm_post_mb * 1e6, eff_margin_b - wddm_clamped_off);
  }
#else
  (void)dev;
  (void)vt;
#endif
  const uint64_t total_margin = static_cast<uint64_t>(eff_margin_b) + lazy_res_b;
  return (static_cast<uint64_t>(eff_free) > total_margin)
             ? (static_cast<uint64_t>(eff_free) - total_margin)
             : 0ULL;
}

}  // namespace

void Mistral5Engine::Impl::init(bool allow_ep_aux) {
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!hp.is_mistral5()) fail("mistral5: model architecture '{}' is not mistral5", hp.arch);
  if (hp.n_layer < 1 || hp.n_layer > 256) {
    fail("mistral5: block_count {} out of supported range [1..256]", hp.n_layer);
  }
  if (static_cast<int>(kinds.size()) != hp.n_layer || static_cast<int>(ffn_kinds.size()) != hp.n_layer) {
    fail("mistral5: layer kind arrays ({}, {}) do not match block_count {}",
         kinds.size(), ffn_kinds.size(), hp.n_layer);
  }

  D = hp.n_embd;
  V = hp.effective_vocab();
  D_lat = hp.moe_latent_dim > 0 ? hp.moe_latent_dim : D;
  E = hp.n_expert > 0 ? hp.n_expert : 512;
  K_top = hp.n_expert_used > 0 ? hp.n_expert_used : 10;
  exp_ff = hp.expert_ff > 0 ? hp.expert_ff : 4096;
  shared_ff = hp.shared_ff > 0 ? hp.shared_ff : 4096;
  dense_ff = hp.dense_ff > 0 ? hp.dense_ff : 12288;
  H_gdp = hp.ssm_dt_rank > 0 ? hp.ssm_dt_rank : 24;
  H_q = hp.n_head > 0 ? hp.n_head : 16;
  idx_H = hp.indexer_heads > 0 ? hp.indexer_heads : 4;
  idx_D = hp.indexer_key_length > 0 ? hp.indexer_key_length : 128;
  idx_topk = hp.indexer_top_k > 0 ? hp.indexer_top_k : 2048;
  rms_eps = hp.rms_eps > 0.0 ? static_cast<float>(hp.rms_eps) : 1e-5f;
  ln_eps = hp.norm_eps > 0.0 ? static_cast<float>(hp.norm_eps) : 1e-6f;
  clamp_c = static_cast<float>(hp.relu_sqr_clamp);
  routed_scale = static_cast<float>(hp.routed_scale);
  max_forget = static_cast<float>(hp.wide_res_max_forget);
  decay_min = static_cast<float>(hp.ssm_decay_min);
  weights_norm = hp.expert_weights_norm;
  bias_in_logits = hp.expert_bias_in_logits;

  if (cfg.exact_mode) cfg.kv_mode = KvMode::F32;
  if (!kv_mode_supported_for_mistral5(cfg.kv_mode)) {
    fail("mistral5: KV mode '{}' is not supported (supported: f16, f32, i8, k16v8)", kv_mode_name(cfg.kv_mode));
  }
  kv_mode = cfg.kv_mode;

  // Multi-Stage Hybrid TP x PP & 2-Node RoCEv2 PP configuration (primary or remote worker head/tail)
  is_remote_tail = cfg.pp_tail.active && !cfg.pp_tail.is_head;
  is_remote_head = cfg.pp_tail.active && cfg.pp_tail.is_head;
  pp_mb_cap = 512;
  pp_mb_explicit = false;
  pp_force_fp32_wire = false;
  if (const char* mb_e = std::getenv("VX_M5_PP_MB"); mb_e && *mb_e) {
    std::string lo = mb_e;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo != "auto") {
      const int v = std::atoi(mb_e);
      if (v >= 64) {
        pp_mb_cap = std::clamp(v, 64, 2048);
        pp_mb_explicit = true;
      }
    }
  }
  if (const char* fp32_e = std::getenv("VX_M5_PP_FP32"); fp32_e && *fp32_e && std::atoi(fp32_e) != 0) {
    pp_force_fp32_wire = true;
  }
  bool env_pp_enable = false;
  bool env_pp_pure = false;
  if (const char* ppe = std::getenv("VX_M5_PP"); ppe && *ppe) {
    std::string lo = ppe;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo == "pure" || lo == "1gpu" || lo == "pure_pp") {
      env_pp_enable = true;
      env_pp_pure = true;
    } else if (lo == "1" || lo == "on" || lo == "true" || lo == "hybrid") {
      env_pp_enable = true;
    }
  }
  const std::string local_stages_env = std::getenv("VX_M5_PP_STAGES") ? std::string(std::getenv("VX_M5_PP_STAGES")) : std::string();
  const std::string remote_stages_env =
      std::getenv("VX_M5_PP_REMOTE_STAGES") ? std::string(std::getenv("VX_M5_PP_REMOTE_STAGES")) : std::string();
  const std::string cuts_env = std::getenv("VX_M5_PP_CUTS") ? std::string(std::getenv("VX_M5_PP_CUTS")) : std::string();
  if (!local_stages_env.empty()) env_pp_enable = true;

  if (is_remote_worker()) {
    pp_multi = true;
    remote_pp_active = false;
    remote_pp_is_head = false;
    pp_mb_cap = std::clamp(cfg.pp_tail.mb_rows, 64, 2048);
    pp_mb_explicit = true;
    cfg.devices.clear();
    for (const auto& grp : cfg.pp_tail.stage_gpus) {
      for (int gid : grp) cfg.devices.push_back(gid);
    }
  } else {
    remote_pp_active = !cfg.pp_peer.empty();
    const bool want_pp = remote_pp_active || cfg.pp_enable || env_pp_enable;
    if (want_pp && (!cfg.remote_aux.empty())) {
      fail("mistral5: --pp-peer / multi-stage PP cannot be combined with --remote-aux");
    }
    if (want_pp && (parse_m5_tristate_env("VX_M5_PP_HYBRID", std::getenv("VX_M5_PP_HYBRID")) == M5TriState::On)) {
      fail("mistral5: --pp-peer / multi-stage PP cannot be combined with legacy VX_M5_PP_HYBRID=1");
    }
    pp_multi = want_pp && (remote_pp_active || cfg.devices.size() >= 2);
  }
  const bool pp_pure_1gpu = cfg.pp_pure_1gpu || env_pp_pure;

  if (cfg.devices.empty()) cfg.devices = {0};
  W = static_cast<int>(cfg.devices.size());
  if (W < 1 || W > kMaxWorld) fail("mistral5: device count {} out of supported range [1..{}]", W, kMaxWorld);
  cfg.max_requests = std::max(1, cfg.max_requests);
  // Honor logical --max-context >= 2 without silently raising small explicit limits (e.g. 32 -> 64).
  cfg.max_context = std::max(2, cfg.max_context);
  cfg.max_rows = std::max(16, cfg.max_rows);
  cfg.prefill_chunk = std::clamp(cfg.prefill_chunk, 64, 4096);

  const char* trace_env = std::getenv("VX_M5_TRACE");
  trace_on = cfg.trace_layers || (trace_env && *trace_env && std::atoi(trace_env) != 0);
  const char* prof_env = std::getenv("VX_M5_PROF");
  prof_on = (prof_env && *prof_env && std::atoi(prof_env) != 0);
  vx_profile_on = m5_profile_enabled_env();
  const auto ll128_opt = parse_m5_auto_nonneg_int_env("VX_M5_LL128", std::getenv("VX_M5_LL128"));
  const char* ll8_fp32_env = std::getenv("VX_M5_LL8_FP32");
  const char* ll8_bf16_env = std::getenv("VX_M5_LL8_BF16");
  const char* ll8_q16_env = std::getenv("VX_M5_LL8_Q16");
  const char* ll8_f16_env = std::getenv("VX_M5_LL8_F16");
  if (!det_mode()) {
    if (ll8_fp32_env && *ll8_fp32_env && std::atoi(ll8_fp32_env) != 0) {
      ll8_pack_mode = 0;
    } else if (ll8_q16_env && *ll8_q16_env && std::atoi(ll8_q16_env) != 0) {
      ll8_pack_mode = 2;
    } else if (ll8_f16_env && *ll8_f16_env && std::atoi(ll8_f16_env) != 0) {
      ll8_pack_mode = 1;
    } else if (ll8_bf16_env && *ll8_bf16_env && std::atoi(ll8_bf16_env) == 0) {
      ll8_pack_mode = 0;
    } else if (ll128_opt.has_value() && *ll128_opt == 0) {
      ll8_pack_mode = 3;
      ll128_force_ll8 = true;
    } else {
      // Default in non-deterministic mode: Volta NVLink 128B LL128_BF16 on 4x NVLink (KL=0.0 vs LL8_BF16,
      // 2.13 B/elem), automatically falling back to Striped Hierarchical LL8_BF16 (8x less PCIe) on hybrid/PCIe!
      ll8_pack_mode = 4;
    }
  } else if (!cfg.exact_mode) {
    // Audit-only deterministic LL8 compressed modes (for reproducible KL comparison vs FP32).
    if (ll128_opt.has_value() && *ll128_opt == 2) {
      ll8_pack_mode = 4;
    } else if (ll8_bf16_env && *ll8_bf16_env && std::atoi(ll8_bf16_env) == 2) {
      ll8_pack_mode = 3;
    } else if (ll8_f16_env && *ll8_f16_env && std::atoi(ll8_f16_env) == 2) {
      ll8_pack_mode = 1;
    }
  }
  if (const char* vgm = std::getenv("VX_M5_VTQ_GROUPED_MIN_R"); vgm && *vgm) {
    vtq_grouped_min_r = std::max(2, std::atoi(vgm));
  }
  fused_ar_enabled = (parse_m5_tristate_env("VX_M5_FUSED_AR", std::getenv("VX_M5_FUSED_AR")) != M5TriState::Off);
  tail_ll16_enabled = (parse_m5_tristate_env("VX_M5_TAIL_LL16", std::getenv("VX_M5_TAIL_LL16")) != M5TriState::Off);
  fused_gdp_conv_enabled = !det_mode() &&
                           (parse_m5_tristate_env("VX_M5_FUSED_GDP_CONV", std::getenv("VX_M5_FUSED_GDP_CONV")) != M5TriState::Off);
  tp_seg_route_enabled = !det_mode() &&
                         (parse_m5_tristate_env("VX_M5_TP_SEG_ROUTE", std::getenv("VX_M5_TP_SEG_ROUTE")) != M5TriState::Off);
  tp_mtp_proj_enabled = !det_mode() &&
                        (parse_m5_tristate_env("VX_M5_TP_MTP_PROJ", std::getenv("VX_M5_TP_MTP_PROJ")) != M5TriState::Off);
  rs_ag_ar_enabled = !det_mode() &&
                     (parse_m5_tristate_env("VX_M5_RS_AG_AR", std::getenv("VX_M5_RS_AG_AR")) != M5TriState::Off);
  // Wave 3B: Default OFF (opt-in via VX_M5_PREFILL_2SLICE=1) — single full-chunk RoCEv2 RPC
  // halves epyc2 VTQ weight streaming and avoids blocking NVLink ranks 1..3 launch (+1–6% across 4K–32K).
  prefill_2slice_enabled = !det_mode() &&
                           (parse_m5_tristate_env("VX_M5_PREFILL_2SLICE", std::getenv("VX_M5_PREFILL_2SLICE")) == M5TriState::On);
  fused_mtp_enabled = (parse_m5_tristate_env("VX_M5_FUSED_MTP", std::getenv("VX_M5_FUSED_MTP")) != M5TriState::Off);
  router_f16 = !det_mode() &&
               (parse_m5_tristate_env("VX_M5_ROUTER_F32", std::getenv("VX_M5_ROUTER_F32")) != M5TriState::On);
  const char* vtq_pf_f16_env = std::getenv("VX_M5_VTQ_PF_F16");
  vtq_prefill_f16 = !det_mode() && !(vtq_pf_f16_env && *vtq_pf_f16_env && std::atoi(vtq_pf_f16_env) == 0);
  cpu_moe_enabled = (parse_m5_tristate_env("VX_M5_CPU_MOE", std::getenv("VX_M5_CPU_MOE")) != M5TriState::Off);
  if (const char* cmi = std::getenv("VX_M5_CPU_MOE_I8"); cmi && *cmi) {
    cpu_moe_i8 = (std::atoi(cmi) != 0);
  }
  dynamic_cache_enabled = (parse_m5_tristate_env("VX_M5_DYN_CACHE", std::getenv("VX_M5_DYN_CACHE")) != M5TriState::Off);
  sc_lookahead_enabled = (parse_m5_tristate_env("VX_M5_SC_LOOKAHEAD", std::getenv("VX_M5_SC_LOOKAHEAD")) != M5TriState::Off);
  ra_balance_enabled = (parse_m5_tristate_env("VX_M5_RA_BALANCE", std::getenv("VX_M5_RA_BALANCE")) != M5TriState::Off);
  if (const char* cs = std::getenv("VX_M5_CACHE_STATS"); cs && *cs) {
    cache_stats_on = (std::atoi(cs) != 0);
  }
  if (const char* ps3 = std::getenv("VX_M5_PROF_S3"); ps3 && *ps3) {
    prof_s3_on = (std::atoi(ps3) != 0);
  }
  if (const auto pcp = parse_m5_auto_nonneg_int_env("VX_M5_PREFILL_CPU_PCT", std::getenv("VX_M5_PREFILL_CPU_PCT"))) {
    prefill_cpu_pct = std::clamp(*pcp, 0, 100);
    prefill_cpu_pct_explicit = true;
  }
  if (const auto pmc =
          parse_m5_auto_nonneg_int_env("VX_M5_PREFILL_CPU_MAX_CELLS", std::getenv("VX_M5_PREFILL_CPU_MAX_CELLS"))) {
    prefill_cpu_max_cells = *pmc;
    prefill_cpu_max_cells_explicit = true;
  }

  const unsigned hw = std::thread::hardware_concurrency();
  load_threads = cfg.load_threads > 0 ? cfg.load_threads : static_cast<int>(std::clamp<unsigned>(hw ? hw : 4, 1, 16));

  // Count layer types
  n_gdp = 0;
  n_mqa = 0;
  n_moe = 0;
  int n_dense_cnt = 0;
  for (int l = 0; l < hp.n_layer; ++l) {
    if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) ++n_gdp;
    else ++n_mqa;
    if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) ++n_moe;
    else if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::DenseReLU2) ++n_dense_cnt;
  }

  // Auto-discover or open MTP sidecar GGUF before validating MTP-dependent kernel bounds.
  // When live DFlash2 is enabled (VX_DFLASH2_MODEL) and --drafter was not explicitly set,
  // skip auto-loading mistral5_mtp (unless VX_M5_KEEP_MTP=1) to save ~380 MB/GPU and skip MTP KV warmup.
  const bool draft_allowed = (cfg.draft_depth > 0 && cfg.drafter_path != "none" && cfg.drafter_path != "off");
  const char* allow_d2_repro_env = std::getenv("VX_M5_ALLOW_D2_REPRO");
  const bool allow_d2_repro = (allow_d2_repro_env && *allow_d2_repro_env && std::atoi(allow_d2_repro_env) != 0);
  d2_want_live = !pp_multi && spec::dflash2::live_enabled() && !cfg.exact_mode && (!cfg.reproducible || allow_d2_repro) && draft_allowed;
  const bool d2_want_tap = !pp_multi && !d2_want_live && spec::dflash2::tap_dump_enabled();
  const auto d2_model_env = platform::env_utf8("VX_DFLASH2_MODEL");
  const bool d2_is_dmtp_ckpt = d2_want_live && d2_model_env && !d2_model_env->empty() &&
                               spec::dflash2::checkpoint_is_dmtp(*d2_model_env);
  const char* keep_mtp_env = std::getenv("VX_M5_KEEP_MTP");
  const bool keep_mtp_with_d2 = d2_is_dmtp_ckpt || (keep_mtp_env && *keep_mtp_env && std::atoi(keep_mtp_env) != 0);
  const bool adaptive_mtp_on =
      !cfg.draft_depth_explicit && !cfg.exact_mode && !cfg.reproducible && !d2_want_live &&
      (cfg.draft_depth >= kM5AdaptiveMtpBaseDepth) &&
      m5_adaptive_mtp_enabled_from_env(std::getenv("VX_M5_ADAPTIVE_MTP"));
  max_verify_chain = (d2_want_live || cfg.draft_depth > 3)
                         ? kMaxVerifyChainD2
                         : (adaptive_mtp_on ? kMaxVerifyChainAdaptiveMtp : kMaxVerifyChainMtp);

  std::string resolved_mtp;
  if (draft_allowed && !is_remote_head && (!d2_want_live || !cfg.drafter_path.empty() || keep_mtp_with_d2)) {
    if (!cfg.drafter_path.empty()) {
      resolved_mtp = cfg.drafter_path;
    } else if (!hp.mtp_file.empty() && !mf->shards().empty()) {
      const auto dir = mf->shards()[0].path.parent_path();
      const auto cand = dir / platform::utf8_path(hp.mtp_file);
      if (std::filesystem::exists(cand)) resolved_mtp = platform::path_to_utf8(cand);
    }
    if (!resolved_mtp.empty()) {
      try {
        auto opened = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(platform::utf8_path(resolved_mtp)));
        const auto* ma = opened->kv("general.architecture");
        if (ma && ma->as_string() == "mistral5_mtp") {
          mtp_mf = std::move(opened);
        } else {
          std::fprintf(stderr, "mistral5: note: ignoring drafter '%s' (arch is not mistral5_mtp)\n",
                       resolved_mtp.c_str());
          resolved_mtp.clear();
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "mistral5: note: could not open MTP drafter '%s': %s\n",
                     resolved_mtp.c_str(), e.what());
        resolved_mtp.clear();
      }
    }
  }

  // Validate all model metadata bounds against fixed CUDA kernel array & sharding assumptions (P1-04)
  if (D < 4 || (D % 4) != 0) fail("mistral5: embedding_length {} must be >= 4 and divisible by 4", D);
  if (V < W) fail("mistral5: vocab size {} must be >= device count {}", V, W);
  if (hp.hc_count != 3) {
    fail("mistral5: unsupported wide_residual.stream_count={} (supported: 3)", hp.hc_count);
  }
  if (n_gdp > 0) {
    if (hp.ssm_conv_kernel != 4) {
      fail("mistral5: unsupported ssm.conv_kernel={} (supported: 4)", hp.ssm_conv_kernel);
    }
    if (hp.ssm_state != 128) {
      fail("mistral5: unsupported ssm.state_size={} (supported: 128)", hp.ssm_state);
    }
    if (hp.gdp_householder != 3) {
      fail("mistral5: unsupported gdp.householder_count={} (supported: 3)", hp.gdp_householder);
    }
    if (H_gdp < 1 || H_gdp > 512) {
      fail("mistral5: unsupported ssm.time_step_rank={} (supported: [1..512])", H_gdp);
    }
    if (hp.ssm_group > 0 && hp.ssm_group != H_gdp) {
      fail("mistral5: unsupported ssm.group_count={} (must equal ssm.time_step_rank={})", hp.ssm_group, H_gdp);
    }
    if (hp.ssm_inner > 0 && hp.ssm_inner != H_gdp * 64) {
      fail("mistral5: unsupported ssm.inner_size={} (must equal ssm.time_step_rank * 64 = {})",
           hp.ssm_inner, H_gdp * 64);
    }
    if (H_gdp < W) {
      fail("mistral5: ssm.time_step_rank {} must be >= device count {}", H_gdp, W);
    }
  }
  if (n_mqa > 0 || mtp_mf) {
    if (H_q < 1 || H_q > 32) {
      fail("mistral5: unsupported attention.head_count={} (supported: [1..32])", H_q);
    }
    if (hp.n_head_kv > 1) {
      fail("mistral5: unsupported attention.head_count_kv={} (supported: 1 for MQA)", hp.n_head_kv);
    }
    for (int l = 0; l < static_cast<int>(hp.head_count_kv_arr.size()); ++l) {
      const int kvh = hp.head_count_kv_arr[static_cast<size_t>(l)];
      if (kvh != 0 && kvh != 1) {
        fail("mistral5: layer {} has unsupported attention.head_count_kv={} (supported: 0 or 1)", l, kvh);
      }
    }
    if (hp.key_length != 256 || hp.value_length != 256) {
      fail("mistral5: unsupported MQA key_length={} value_length={} (supported: 256)",
           hp.key_length, hp.value_length);
    }
    if (idx_H < 1 || idx_H > 8) {
      fail("mistral5: unsupported attention.indexer.head_count={} (supported: [1..8])", idx_H);
    }
    if (idx_D != 128) {
      fail("mistral5: unsupported attention.indexer.key_length={} (supported: 128)", idx_D);
    }
    if (idx_topk < 1 || idx_topk > 262144) {
      fail("mistral5: unsupported attention.indexer.top_k={} (supported: [1..262144])", idx_topk);
    }
    if (H_q < W) {
      fail("mistral5: attention.head_count {} must be >= device count {}", H_q, W);
    }
  }
  if (n_dense_cnt > 0) {
    if (dense_ff < 32 || (dense_ff % 32) != 0) {
      fail("mistral5: feed_forward_length {} must be >= 32 and divisible by 32", dense_ff);
    }
    if ((dense_ff / 32) < W) {
      fail("mistral5: feed_forward_length {} too small to shard across {} devices", dense_ff, W);
    }
  }
  if (n_moe > 0 || mtp_mf) {
    if (E < 1 || E > 512) {
      fail("mistral5: unsupported expert_count={} (supported: [1..512])", E);
    }
    if (K_top < 1 || K_top > 32 || K_top > E) {
      fail("mistral5: unsupported expert_used_count={} for expert_count={} (supported: [1..min(32, E)])", K_top, E);
    }
    if (exp_ff < 128 || (exp_ff % 128) != 0) {
      fail("mistral5: expert_feed_forward_length {} must be >= 128 and divisible by 128", exp_ff);
    }
    if (D_lat < 128 || (D_lat % 128) != 0) {
      fail("mistral5: expert_latent_length {} must be >= 128 and divisible by 128", D_lat);
    }
    if (shared_ff < 32 || (shared_ff % 32) != 0) {
      fail("mistral5: expert_shared_feed_forward_length {} must be >= 32 and divisible by 32", shared_ff);
    }
    if ((shared_ff / 32) < W) {
      fail("mistral5: expert_shared_feed_forward_length {} too small to shard across {} devices", shared_ff, W);
    }
    if (E < W) {
      fail("mistral5: expert_count {} must be >= device count {}", E, W);
    }
  }

  // Bind host token_embd table (stays in mmap, zero VRAM; optional only on remote PP tail without MTP)
  const auto* te = find_role(*mf, "", "token_embd", !is_remote_tail || (mtp_mf != nullptr));
  if (te) {
    if (te->type != static_cast<uint32_t>(GgmlType::F32) && !quant::dequant_supported(te->type)) {
      fail("mistral5: unsupported token_embd type {} ({}) for '{}'", ggml_type_name(te->type), te->type, te->name);
    }
    h_tok_embd = mf->tensor_data(*te);
    tok_embd_type = te->type;
    tok_embd_row_bytes = row_bytes_checked(te->type, D, "token_embd");
    if (static_cast<uint64_t>(V) * tok_embd_row_bytes > te->nbytes) {
      fail("mistral5: token_embd '{}' byte size {} too small for vocab {} x dim {}",
           te->name, te->nbytes, V, D);
    }
  }

  // ---- Multi-Stage Hybrid TP x PP & 2-Node RoCEv2 PP Planning (runs remote PpAssign in parallel!) ----
  struct PpAssignBg {
    std::thread th;
    bool ok = true;
    M5PpAssignAck ack{};
    std::string report;
    std::string err;
    ~PpAssignBg() {
      if (th.joinable()) th.join();
    }
  } pp_assign_bg;

  std::vector<int> dev_order = cfg.devices;
  const bool pp_opt_in = (parse_m5_tristate_env("VX_M5_PP_HYBRID", std::getenv("VX_M5_PP_HYBRID")) == M5TriState::On);
  const M5TriState ep_aux_state = parse_m5_tristate_env("VX_M5_EP_AUX", std::getenv("VX_M5_EP_AUX"));
  ep_aux_explicit_on = (ep_aux_state == M5TriState::On);
  const bool has_remote_aux_cfg = !cfg.remote_aux.empty();
  if (has_remote_aux_cfg) {
    if (pp_opt_in) {
      fail("mistral5: --remote-aux cannot be combined with VX_M5_PP_HYBRID=1; unset VX_M5_PP_HYBRID");
    }
  }

  if (pp_multi) {
    stages.clear();
    pp_full_plan_stages.clear();
    auto add_local_stage = [&](int sid, const std::vector<int>& gids, int lb, int le, bool owns_h) {
      auto st_p = std::make_unique<PpStageDesc>();
      st_p->stage_id = sid;
      st_p->r_beg = static_cast<int>(dev_order.size());
      st_p->s_world = static_cast<int>(gids.size());
      st_p->r_end = st_p->r_beg + st_p->s_world;
      st_p->layer_beg = lb;
      st_p->layer_end = le;
      st_p->owns_head = owns_h;
      int gb = 0, ng = 0, mb = 0, nm = 0;
      for (int l = 0; l < hp.n_layer; ++l) {
        const bool g = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
        if (l < lb) {
          if (g) ++gb;
          else ++mb;
        } else if (l < le) {
          if (g) ++ng;
          else ++nm;
        }
      }
      st_p->gdp_beg = gb;
      st_p->n_gdp_local = ng;
      st_p->mqa_beg = mb;
      st_p->n_mqa_local = nm;
      for (int gid : gids) dev_order.push_back(gid);
      stages.push_back(std::move(st_p));
    };

    if (is_remote_worker()) {
      const size_t ns = cfg.pp_tail.stage_gpus.size();
      if (ns == 0 || ns != cfg.pp_tail.stage_layer_begs.size() || ns != cfg.pp_tail.stage_layer_ends.size()) {
        fail("mistral5: invalid pp_tail stage specification");
      }
      dev_order.clear();
      for (size_t s = 0; s < ns; ++s) {
        const int lb = cfg.pp_tail.stage_layer_begs[s];
        const int le = cfg.pp_tail.stage_layer_ends[s];
        add_local_stage(static_cast<int>(s), cfg.pp_tail.stage_gpus[s], lb, le, !is_remote_head && (le == hp.n_layer));
      }
    } else {
      const M5PpNodeTopology local_topo = probe_local_pp_topology(cfg.devices);
      std::vector<M5PpStageSpec> local_st =
          group_m5_node_stages(local_topo, pp_pure_1gpu, local_stages_env, /*is_remote_node=*/false);
      if (!remote_pp_active && local_st.size() < 2u && local_stages_env.empty() && W >= 2) {
        local_st = group_m5_node_stages(local_topo, /*pure_pp_1gpu=*/true, {}, /*is_remote_node=*/false);
      }
      if (local_st.empty()) {
        fail("mistral5: invalid local PP stage grouping (check VX_M5_PP_STAGES='{}')", local_stages_env);
      }

      std::vector<M5PpStageSpec> remote_st;
      if (remote_pp_active) {
        std::string host;
        uint16_t port = kM5PpDefaultPort;
        if (!parse_m5_pp_peer_spec(cfg.pp_peer, &host, &port)) {
          fail("mistral5: invalid --pp-peer '{}' (expected HOST:PORT)", cfg.pp_peer);
        }
        pp_client = std::make_unique<M5PpClient>();
        const M5CheckpointFingerprint fp = compute_m5_checkpoint_fingerprint(*mf, hp);
        M5PpHelloReq hreq{};
        hreq.proto_ver = kM5PpProtoVer;
        hreq.n_layer = hp.n_layer;
        hreq.n_embd = D;
        hreq.n_vocab = V;
        hreq.max_context = cfg.max_context;
        hreq.max_requests = cfg.max_requests;
        hreq.mb_rows = pp_mb_cap;
        hreq.kv_mode = static_cast<uint32_t>(kv_mode);
        hreq.flags = (cfg.exact_mode ? kM5PpFlagExact : 0u) | (cfg.reproducible ? kM5PpFlagDet : 0u);
        hreq.checkpoint_fp_lo = fp.lo;
        hreq.checkpoint_fp_hi = fp.hi;
        M5PpHelloAck hack{};
        std::string herr;
        if (!pp_client->connect_and_hello(host, port, hreq, &hack, &herr)) {
          fail("mistral5: --pp-peer handshake with '{}' failed: {}", cfg.pp_peer, herr);
        }
        remote_pp_has_mtp = draft_allowed && (hack.has_mtp != 0);
        M5PpNodeTopology rtopo{};
        rtopo.node_id = 1;
        rtopo.strict_iommu = (hack.strict_iommu != 0);
        const int rng = std::clamp(hack.n_gpus, 0, kM5PpMaxNodeGpus);
        rtopo.gpus.resize(static_cast<size_t>(rng));
        rtopo.nvlink_adj.assign(static_cast<size_t>(rng), std::vector<uint8_t>(static_cast<size_t>(rng), 0u));
        rtopo.p2p_adj.assign(static_cast<size_t>(rng), std::vector<uint8_t>(static_cast<size_t>(rng), 0u));
        for (int i = 0; i < rng; ++i) {
          rtopo.gpus[static_cast<size_t>(i)] = {hack.gpu_ids[i], hack.sm_arch[i], hack.total_bytes[i], hack.free_bytes[i]};
          for (int j = 0; j < rng; ++j) {
            if (i == j) continue;
            if ((hack.nvlink_mask[i] & (1u << j)) != 0u) rtopo.nvlink_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
            if ((hack.p2p_mask[i] & (1u << j)) != 0u) rtopo.p2p_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
          }
        }
        remote_st = group_m5_node_stages(rtopo, pp_pure_1gpu, remote_stages_env, /*is_remote_node=*/true);
        if (remote_st.empty()) {
          fail("mistral5: invalid remote PP stage grouping on {} (check VX_M5_PP_REMOTE_STAGES='{}')",
               cfg.pp_peer, remote_stages_env);
        }
      }

      uint64_t lm_head_b = 0ULL;
      const std::vector<M5PpLayerDesc> ldescs = build_pp_layer_descs(lm_head_b);
      M5PpPlanParams ppar{};
      ppar.n_embd = D;
      ppar.d_lat = D_lat;
      ppar.n_expert = E;
      ppar.k_top = K_top;
      ppar.max_exp_ff = exp_ff;
      ppar.h_gdp = H_gdp;
      ppar.h_q = H_q;
      ppar.dense_ff = dense_ff;
      ppar.shared_ff = shared_ff;
      ppar.n_vocab = V;
      ppar.n_slots = cfg.max_requests;
      ppar.max_context = cfg.max_context;
      ppar.mb_rows = pp_mb_cap;
      ppar.idx_topk = idx_topk;
      ppar.lm_head_bytes = lm_head_b;
      const uint64_t idx_eb_p = kv_is_f32() ? 4ULL : 2ULL;
      ppar.kv_bytes_per_mqa_tok =
          kv_k_span_bytes(kv_mode, 256ULL) + kv_k_scale_span_bytes(kv_mode, 256ULL) +
          kv_v_span_bytes(kv_mode, 256ULL) + kv_v_scale_span_bytes(kv_mode, 256ULL) +
          128ULL * idx_eb_p;
      ppar.vram_margin_bytes = static_cast<uint64_t>(std::max(0.08, cfg.vram_margin_gb) * 1e9);
      ppar.exact_mode = cfg.exact_mode;
      ppar.det_mode = det_mode();
      ppar.has_remote_peer = remote_pp_active;
      ppar.is_vtq_nm = is_gguf_vtq_w_dn_neuron_major(*mf);
      ppar.kv_ram_policy = static_cast<uint8_t>(detail::resolve_m5_kv_ram_policy(cfg));

      std::vector<int> exp_cuts;
      if (!cuts_env.empty()) {
        if (!parse_m5_pp_cuts_spec(cuts_env, exp_cuts)) {
          fail("mistral5: invalid VX_M5_PP_CUTS='{}' (expected ascending comma-separated layer indices)", cuts_env);
        }
      }

      uint64_t local_mtp_bytes = 0ULL;
      uint64_t local_mtp_rep_bytes = 0ULL;
      if (mtp_mf) {
        for (const auto* t : mtp_mf->tensors()) {
          local_mtp_bytes += t->nbytes;
          const std::string& tn = t->name;
          const bool sharded_mtp =
              (tn.find("ffn_up_exps") != std::string::npos) ||
              (tn.find("ffn_down_exps") != std::string::npos) ||
              (tn.find("attn_q.") != std::string::npos) ||
              (tn.find("attn_output.") != std::string::npos) ||
              (tn.find("ffn_up_shexp") != std::string::npos) ||
              (tn.find("ffn_down_shexp") != std::string::npos) ||
              (tn.find("mtp.proj.") != std::string::npos);
          if (!sharded_mtp) local_mtp_rep_bytes += t->nbytes;
        }
      }

      auto fill_ver_rows = [&](M5PpPlanParams& pp_cfg) {
        if (pp_cfg.mtp_bytes > 0ULL) {
          const int chain_cap_p = (max_verify_chain > 8) ? 4 : 16;
          const int mv_ch_p = std::min(cfg.max_requests, chain_cap_p);
          const int want_vr_p = (max_verify_chain > 8)
                                    ? (mv_ch_p * max_verify_chain)
                                    : std::max(max_verify_chain, std::min(kLl8MaxRows, mv_ch_p * 4));
          pp_cfg.max_ver_rows = std::min(pp_mb_cap, want_vr_p);
        } else {
          pp_cfg.max_ver_rows = 0;
        }
      };

      // Topology-adaptive 2-node pipeline direction:
      // Place the terminal stage (lm_head + MTP drafter) on whichever node's terminal stage has higher
      // bandwidth (e.g., NVLink4 TP=4 on primary vs 1x32G TP=1 on remote -> Remote Head -> Local NV4 Tail!).
      remote_pp_is_head = false;
      M5PpPlanResult pres{};
      if (remote_pp_active) {
        const M5TriState rh_env =
            parse_m5_tristate_env("VX_M5_PP_REMOTE_HEAD", std::getenv("VX_M5_PP_REMOTE_HEAD"));
        auto stage_term_bw = [](const M5PpStageSpec& s) -> double {
          return static_cast<double>(std::max<size_t>(1, s.gpu_ids.size())) * (s.has_nvlink ? 1.5 : 1.0);
        };
        const bool auto_want_rh = (stage_term_bw(local_st.back()) > stage_term_bw(remote_st.back()) + 1e-6);
        const bool try_rh = (rh_env == M5TriState::On) || (rh_env == M5TriState::Auto && auto_want_rh);
        if (try_rh) {
          M5PpPlanParams rh_ppar = ppar;
          rh_ppar.mtp_bytes = (draft_allowed && mtp_mf) ? local_mtp_bytes : 0ULL;
          rh_ppar.mtp_replicated_bytes = (draft_allowed && mtp_mf) ? local_mtp_rep_bytes : 0ULL;
          fill_ver_rows(rh_ppar);
          // Evaluate both natural remote stage order (e.g. [TP2-host, TP1-32G] so thin early layers run on TP2
          // and fat mid layers fill TP1-32G in fewer layers!) and reversed order, picking the lowest decode latency.
          auto eval_rh_order = [&](const std::vector<M5PpStageSpec>& rem_ord) -> M5PpPlanResult {
            std::vector<M5PpStageSpec> rh_all;
            rh_all.reserve(rem_ord.size() + local_st.size());
            for (const auto& s : rem_ord) rh_all.push_back(s);
            for (const auto& s : local_st) rh_all.push_back(s);
            return plan_m5_pp_layer_cuts(rh_all, ldescs, rh_ppar, exp_cuts);
          };
          M5PpPlanResult rh_best = eval_rh_order(remote_st);
          if (remote_stages_env.empty() && remote_st.size() > 1u) {
            std::vector<M5PpStageSpec> rev_rem = remote_st;
            std::reverse(rev_rem.begin(), rev_rem.end());
            M5PpPlanResult rh_rev = eval_rh_order(rev_rem);
            if (rh_rev.feasible &&
                (!rh_best.feasible ||
                 rh_rev.decode_sum_ms + 0.05 < rh_best.decode_sum_ms ||
                 (std::fabs(rh_rev.decode_sum_ms - rh_best.decode_sum_ms) <= 0.05 &&
                  rh_rev.bottleneck_ms < rh_best.bottleneck_ms))) {
              rh_best = std::move(rh_rev);
            }
          }
          if (rh_best.feasible) {
            remote_pp_is_head = true;
            remote_pp_has_mtp = false;  // MTP runs 100% locally on primary NVLink4 tail!
            pres = std::move(rh_best);
          } else if (rh_env == M5TriState::On) {
            fail("mistral5: VX_M5_PP_REMOTE_HEAD=1 DP planner failed across {} stage(s): {}",
                 remote_st.size() + local_st.size(), rh_best.error);
          }
        }
      }

      if (!remote_pp_is_head) {
        if (remote_pp_active) {
          // Remote worker owns tail & MTP; drop local MTP handle on primary.
          mtp_mf.reset();
          resolved_mtp.clear();
          ppar.mtp_bytes = (remote_pp_has_mtp && pp_client) ? pp_client->caps().mtp_total_bytes : 0ULL;
        } else {
          ppar.mtp_bytes = local_mtp_bytes;
          ppar.mtp_replicated_bytes = local_mtp_rep_bytes;
        }
        fill_ver_rows(ppar);
        std::vector<M5PpStageSpec> all_st;
        all_st.reserve(local_st.size() + remote_st.size());
        for (const auto& s : local_st) all_st.push_back(s);
        for (const auto& s : remote_st) all_st.push_back(s);
        pres = plan_m5_pp_layer_cuts(all_st, ldescs, ppar, exp_cuts);
        if (!pres.feasible) {
          fail("mistral5: PP layer-cut planner failed across {} stage(s): {}", all_st.size(), pres.error);
        }
      }
      pp_full_plan_stages = pres.stages;
#if !defined(_WIN32)
      // When the exact DP planner verified a 100% All-VRAM multi-stage fit on Linux, match the runtime
      // expert-loader margin to the planner's tightest stage headroom (down to the safe 0.08 GB Linux floor,
      // which still keeps full lazy_prefill_scratch_reserve_bytes intact) so tight stages never trigger an
      // unnecessary 1-2% S3 spill cascade.
      {
        uint64_t min_slack = std::numeric_limits<uint64_t>::max();
        for (const auto& ps : pres.stages) {
          const uint64_t slack =
              (ps.min_gpu_free_bytes > ps.est_total_vram_bytes) ? (ps.min_gpu_free_bytes - ps.est_total_vram_bytes) : 0ULL;
          min_slack = std::min(min_slack, slack);
        }
        const uint64_t cur_margin_b = static_cast<uint64_t>(std::max(0.08, cfg.vram_margin_gb) * 1e9);
        if (pres.used_relaxed_margin || min_slack < cur_margin_b + (512ULL << 20)) {
          const double eff_margin_gb = std::max(0.08, static_cast<double>(pres.effective_margin_bytes) / 1e9);
          cfg.vram_margin_gb = std::min(cfg.vram_margin_gb, std::min(eff_margin_gb, 0.08));
        }
      }
#endif

      dev_order.clear();
      const size_t n_loc = local_st.size();
      const size_t n_rem = pres.stages.size() - n_loc;
      const size_t loc_off = remote_pp_is_head ? n_rem : 0u;
      for (size_t s = 0; s < n_loc; ++s) {
        const auto& ps = pres.stages[loc_off + s];
        const bool owns_h = ((!remote_pp_active || remote_pp_is_head) && s + 1 == n_loc);
        add_local_stage(static_cast<int>(s), ps.gpu_ids, ps.layer_beg, ps.layer_end, owns_h);
      }

      if (remote_pp_active) {
        const size_t rem_off = remote_pp_is_head ? 0u : n_loc;
        const bool rem_needs_ver = remote_pp_is_head ? (mtp_mf != nullptr) : remote_pp_has_mtp;
        M5PpAssignReq areq{};
        areq.layer_beg = pres.stages[rem_off].layer_beg;
        areq.layer_end = pres.stages[rem_off + n_rem - 1u].layer_end;
        areq.n_stages = static_cast<int32_t>(n_rem);
        areq.max_context = cfg.max_context;
        areq.max_requests = cfg.max_requests;
        areq.max_rows = cfg.max_rows;
        areq.mb_rows = pp_mb_cap;
        areq.kv_mode = static_cast<uint32_t>(kv_mode);
        const KvRamPolicy pp_kvr = detail::resolve_m5_kv_ram_policy(cfg);
        areq.flags = (cfg.exact_mode ? kM5PpFlagExact : 0u) | (cfg.reproducible ? kM5PpFlagDet : 0u) |
                     (remote_pp_is_head ? kM5PpFlagRemoteHead : 0u) |
                     (rem_needs_ver ? kM5PpFlagWantMtp : 0u) |
                     ((rem_needs_ver && adaptive_mtp_on) ? kM5PpFlagAdaptiveMtp : 0u) |
                     ((pp_kvr == KvRamPolicy::ForceOn) ? kM5PpFlagKvRamForceOn : 0u) |
                     ((pp_kvr == KvRamPolicy::ForceOff) ? kM5PpFlagKvRamForceOff : 0u);
        areq.load_threads = cfg.load_threads;
        areq.vram_margin_gb = cfg.vram_margin_gb;
        areq.expert_vram_gb = cfg.expert_vram_gb;
        areq.draft_depth = rem_needs_ver ? cfg.draft_depth : 0;
        areq.max_verify_chain = max_verify_chain;
        for (size_t rs = 0; rs < n_rem; ++rs) {
          const auto& ps = pres.stages[rem_off + rs];
          auto& sw = areq.stages[rs];
          sw.layer_beg = ps.layer_beg;
          sw.layer_end = ps.layer_end;
          sw.n_gpus = static_cast<int32_t>(ps.gpu_ids.size());
          for (size_t gi = 0; gi < ps.gpu_ids.size() && gi < static_cast<size_t>(kM5PpMaxGpusPerStage); ++gi) {
            sw.gpu_ids[gi] = ps.gpu_ids[gi];
          }
        }
        pp_assign_bg.th = std::thread([this, areq, &pp_assign_bg]() {
          pp_assign_bg.ok =
              pp_client->assign(areq, &pp_assign_bg.ack, &pp_assign_bg.report, &pp_assign_bg.err);
        });
      }
    }
    W = static_cast<int>(dev_order.size());
  }

  const bool ep_aux_allow = !pp_multi && allow_ep_aux && (ep_aux_state != M5TriState::Off);
  if (!pp_multi && W >= 3 && (pp_opt_in || ep_aux_allow) && hp.n_layer >= 4) {
    std::vector<std::vector<uint8_t>> nv_adj(static_cast<size_t>(W), std::vector<uint8_t>(static_cast<size_t>(W), 0u));
    for (int i = 0; i < W; ++i) {
      for (int j = 0; j < W; ++j) {
        if (i == j) continue;
        int can = 0, nat = 0;
        if (cudaDeviceCanAccessPeer(&can, cfg.devices[static_cast<size_t>(i)],
                                    cfg.devices[static_cast<size_t>(j)]) == cudaSuccess &&
            can &&
            cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported,
                                      cfg.devices[static_cast<size_t>(i)],
                                      cfg.devices[static_cast<size_t>(j)]) == cudaSuccess &&
            nat > 0) {
          nv_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
        }
      }
    }
    const M5HybridTopology htopo = detect_m5_nvlink_pcie_hybrid(W, nv_adj);
    if (htopo.valid()) {
      if (pp_opt_in && htopo.pcie_idx.size() == 1 && !d2_want_live && !d2_want_tap) {
        pp_hybrid = true;
        dev_order.clear();
        dev_order.push_back(cfg.devices[static_cast<size_t>(htopo.pcie_idx[0])]);
        for (int idx : htopo.nv_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
        int def_split = (hp.n_layer == 40) ? 8 : std::max(1, hp.n_layer / W);
        if (const char* ps = std::getenv("VX_M5_PP_SPLIT"); ps && *ps) {
          def_split = std::clamp(std::atoi(ps), 1, hp.n_layer - 1);
        }
        pp_split = def_split;
        if (const char* pc = std::getenv("VX_M5_PP_CHUNK"); pc && *pc) {
          pp_prefill_chunk = std::clamp(std::atoi(pc), 64, 4096);
        }
      } else if (ep_aux_allow && n_moe > 0 && E >= W) {
        // Fast-path pre-check: if auto-selected and explicit --expert-vram-gb cannot possibly hold
        // 100% of trunk experts across all W GPUs, skip ep_aux immediately to use standard TP+EP S3.
        bool skip_auto_ep_aux = false;
        if (!ep_aux_explicit_on && !has_remote_aux_cfg && cfg.expert_vram_gb >= 0.0) {
          uint64_t total_trunk_exp_bytes = 0;
          for (int l = 0; l < hp.n_layer; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              const std::string pfx = std::format("blk.{}.", l);
              if (const auto* tu = find_role(*mf, pfx, "ffn_up_exps", false)) total_trunk_exp_bytes += tu->nbytes;
              if (const auto* td = find_role(*mf, pfx, "ffn_down_exps", false)) total_trunk_exp_bytes += td->nbytes;
            }
          }
          const double max_cap_bytes = static_cast<double>(W) * cfg.expert_vram_gb * 1e9;
          if (total_trunk_exp_bytes > 0 && max_cap_bytes < static_cast<double>(total_trunk_exp_bytes)) {
            std::fprintf(stderr,
                         "mistral5: note: auto ep_aux skipped (--expert-vram-gb=%.2f x %d GPUs = %.2f GB < %.2f GB trunk experts); "
                         "using standard TP+EP S3 offload\n",
                         cfg.expert_vram_gb, W, max_cap_bytes / 1e9,
                         static_cast<double>(total_trunk_exp_bytes) / 1e9);
            skip_auto_ep_aux = true;
          }
        }
        if (!skip_auto_ep_aux) {
          ep_aux = true;
          ep_aux_count = static_cast<int>(htopo.pcie_idx.size());
          const int n_nv = static_cast<int>(htopo.nv_idx.size());
          dev_order.clear();
          for (int idx : htopo.nv_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
          for (int idx : htopo.pcie_idx) dev_order.push_back(cfg.devices[static_cast<size_t>(idx)]);
          int def_aux = default_m5_ep_aux_exps(E, n_nv, ep_aux_count);
          if (const auto ep_aux_exps_opt =
                  parse_m5_auto_positive_int_env("VX_M5_EP_AUX_EXPS", std::getenv("VX_M5_EP_AUX_EXPS"))) {
            def_aux = *ep_aux_exps_opt;
            ep_aux_exps_explicit = true;
          }
          const int min_aux = ep_aux_count;
          const int max_aux = std::max(ep_aux_count, E - n_nv);
          ep_aux_exps = std::clamp(def_aux, min_aux, max_aux);
          if (ep_aux_exps_explicit && ep_aux_exps != def_aux) {
            std::fprintf(stderr,
                         "mistral5: note: VX_M5_EP_AUX_EXPS=%d clamped to valid range [%d, %d] for %d+%d (E=%d)\n",
                         def_aux, min_aux, max_aux, n_nv, ep_aux_count, E);
          }
        }
      }
    }
  }

  int n_gdp_s0 = 0, n_mqa_s0 = 0;
  if (pp_hybrid) {
    for (int l = 0; l < pp_split; ++l) {
      if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) ++n_gdp_s0;
      else ++n_mqa_s0;
    }
  }

  // Wave 6B Rank #7: VRAM-slack-gated prefill_chunk upgrade (512 -> 1024; honors VX_M5_PREFILL_CHUNK; safe 512 fallback!).
  // In pp_multi mode, size activation buffers strictly to pp_mb_cap (default 512) to maximize weight/KV headroom!
  if (pp_multi) {
    cfg.prefill_chunk = pp_mb_cap;
  } else {
    const auto pc_env_opt = parse_m5_auto_positive_int_env("VX_M5_PREFILL_CHUNK", std::getenv("VX_M5_PREFILL_CHUNK"));
    const int pc_env = pc_env_opt.has_value() ? *pc_env_opt : 0;
    const int n_nv_probe = pp_hybrid ? (W - 1) : (ep_aux ? (W - ep_aux_count) : W);
    const int n_aux_probe = ep_aux ? ep_aux_count : 0;
    uint64_t min_nv_free = UINT64_MAX;
    uint64_t min_aux_free = UINT64_MAX;
    const int nv_beg_probe = pp_hybrid ? 1 : 0;
    for (int r = 0; r < W; ++r) {
      size_t vf = 0, vt = 0;
      const int dev = dev_order[static_cast<size_t>(r)];
      if (cudaSetDevice(dev) == cudaSuccess &&
          cudaMemGetInfo(&vf, &vt) == cudaSuccess) {
        const uint64_t usable_vf =
            compute_m5_usable_vram_after_wddm(dev, vf, vt, cfg.vram_margin_gb, 0ULL);
        if (ep_aux && r >= n_nv_probe) min_aux_free = std::min<uint64_t>(min_aux_free, usable_vf);
        else if (r >= nv_beg_probe) min_nv_free = std::min<uint64_t>(min_nv_free, usable_vf);
      } else {
        (void)cudaGetLastError();
      }
    }
    if (min_nv_free == UINT64_MAX) min_nv_free = 0ULL;
    if (min_aux_free == UINT64_MAX) min_aux_free = 0ULL;
    uint64_t est_model_tot = 0ULL;
    uint64_t est_dense_tot = 0ULL;
    for (const auto* t : mf->tensors()) {
      if (!t) continue;
      est_model_tot += t->nbytes;
      const std::string_view nm = t->name;
      if (nm.find("ffn_up_exps") == std::string_view::npos &&
          nm.find("ffn_down_exps") == std::string_view::npos) {
        est_dense_tot += t->nbytes;
      }
    }
    const uint64_t n_nv_u64 = static_cast<uint64_t>(std::max(1, n_nv_probe));
    const uint64_t est_per_nv = (n_nv_probe > 0) ? (est_model_tot / n_nv_u64) : est_model_tot;
    const uint64_t est_nv_slack = (min_nv_free > est_per_nv) ? (min_nv_free - est_per_nv) : 0ULL;
    const uint64_t est_dense_per_nv = (n_nv_probe > 0) ? ((est_dense_tot + n_nv_u64 - 1ULL) / n_nv_u64) : est_dense_tot;
    const uint64_t kv_bytes_per_tok_layer =
        (kv_mode == KvMode::F32) ? (512ULL * 4ULL)
        : (kv_mode == KvMode::F16) ? (512ULL * 2ULL)
        : (kv_mode == KvMode::Int8) ? (512ULL + 16ULL)
        : (256ULL * 2ULL + 256ULL + 8ULL);  // K16V8
    const uint64_t est_h_l =
        static_cast<uint64_t>(std::max(1, (H_gdp + std::max(1, n_nv_probe) - 1) / std::max(1, n_nv_probe)));
    const KvRamPolicy pre_kvr = detail::resolve_m5_kv_ram_policy(cfg);
    uint64_t est_mqa_kv_per_nv =
        static_cast<uint64_t>(cfg.max_requests) *
        static_cast<uint64_t>(n_mqa) * static_cast<uint64_t>(cfg.max_context) *
        (kv_bytes_per_tok_layer + static_cast<uint64_t>(idx_D) * 2ULL);
    if (pre_kvr == KvRamPolicy::ForceOn && min_nv_free > 0ULL) {
      est_mqa_kv_per_nv = std::min<uint64_t>(est_mqa_kv_per_nv, min_nv_free / static_cast<uint64_t>(50));
    } else if (pre_kvr == KvRamPolicy::Auto && est_nv_slack == 0ULL && min_nv_free > 0ULL) {
      est_mqa_kv_per_nv = std::min<uint64_t>(est_mqa_kv_per_nv, (min_nv_free * static_cast<uint64_t>(6)) / static_cast<uint64_t>(100));
    }
    const uint64_t est_kv_per_nv =
        est_mqa_kv_per_nv +
        static_cast<uint64_t>(cfg.max_requests) *
            static_cast<uint64_t>(n_gdp) * est_h_l * (64ULL * 64ULL * 4ULL + 704ULL * 4ULL * 4ULL);
    const uint64_t avail_after_dense_kv =
        (min_nv_free > est_dense_per_nv + est_kv_per_nv)
            ? (min_nv_free - est_dense_per_nv - est_kv_per_nv)
            : 0ULL;
    auto est_chunk_scratch_bytes = [&](int chunk_rows) -> uint64_t {
      const uint64_t br_u = static_cast<uint64_t>(std::max(cfg.max_rows, chunk_rows));
      const int nv_div = std::max(1, n_nv_probe);
      const uint64_t q_l = static_cast<uint64_t>(std::max(1, (H_q + nv_div - 1) / nv_div));
      const uint64_t f_l = static_cast<uint64_t>(std::max(1, (dense_ff + nv_div - 1) / nv_div));
      const uint64_t sf_l = static_cast<uint64_t>(std::max(1, (shared_ff + nv_div - 1) / nv_div));
      const uint64_t d_mult = mtp_mf ? 14ULL : 10ULL;
      const uint64_t ar_mult = (n_nv_probe > 1) ? ((cfg.exact_mode || cfg.reproducible) ? 16ULL : 8ULL) : 4ULL;
      const uint64_t max_k = std::max<uint64_t>({static_cast<uint64_t>(D), f_l, sf_l, q_l * 256ULL,
                                                 mtp_mf ? (2ULL * static_cast<uint64_t>(D)) : 0ULL});
      const uint64_t row_bytes =
          d_mult * static_cast<uint64_t>(D) * 4ULL +
          est_h_l * 1540ULL * 4ULL +
          q_l * 770ULL * 4ULL +
          std::max(f_l, sf_l) * 4ULL +
          static_cast<uint64_t>(D_lat + D) * ar_mult +
          ((max_k + 31ULL) / 32ULL) * 36ULL +
          static_cast<uint64_t>(E + 2 * K_top + 2 * D_lat + 2 * idx_D + idx_H * (idx_D + 1) + 512) * 4ULL +
          static_cast<uint64_t>(D_lat) * 4ULL +
          static_cast<uint64_t>(K_top) * 12ULL;
      // Add 256 MiB fixed scratch overhead (144 MiB d_exp_h cap + logits/top-k/context misc).
      return br_u * row_bytes + (256ULL << 20);
    };

    if (pc_env > 0) {
      cfg.prefill_chunk = std::clamp(pc_env, 64, 4096);
    } else if (!cfg.prefill_chunk_explicit) {
      const M5PrefillChunkDecision pc_dec = choose_m5_prefill_chunk(
          cfg.prefill_chunk, pc_env, cfg.exact_mode, pp_hybrid, has_remote_aux_cfg,
          n_nv_probe, n_aux_probe, min_nv_free, min_aux_free, est_nv_slack);
      cfg.prefill_chunk = pc_dec.chunk;
      // Offloading >= 20 GiB GPUs (e.g., 2x RTX 6000 / 4090 / 3090 / 5090 / A100 running 422B VTQ) stream ~100 GB
      // of cold experts per prefill chunk; upgrading 512 -> 2048 cuts cold-expert PCIe+CPU sweeps 4.0x for ~2% VRAM cost!
      if (!cfg.prefill_chunk_explicit && pc_env == 0 && !cfg.exact_mode && !pp_hybrid && !has_remote_aux_cfg &&
          cfg.prefill_chunk == 512 && est_nv_slack == 0ULL && min_nv_free >= (20ULL << 30)) {
        cfg.prefill_chunk = 2048;
      }
      // SuperChunk-Auto: when ample VRAM slack exists above weights (> 2 GiB) and user did not pass an
      // explicit chunk override, scale prefill_chunk cleanly by hardware M_ridge * E / K_top within slack!
      if (!cfg.prefill_chunk_explicit && pc_env == 0 && !cfg.exact_mode && !pp_hybrid && !has_remote_aux_cfg &&
          est_nv_slack >= (2ULL << 30) && n_nv_probe > 0) {
        cudaDeviceProp p0{};
        (void)cudaGetDeviceProperties(&p0, dev_order[static_cast<size_t>(nv_beg_probe)]);
        vx::plan::SuperChunkPlanInput sc_in{};
        sc_in.cc_major = p0.major;
        sc_in.cc_minor = p0.minor;
        sc_in.sm_count = p0.multiProcessorCount;
        sc_in.vram_total_bytes = static_cast<uint64_t>(p0.totalGlobalMem);
        sc_in.vram_free_bytes = est_nv_slack;
        sc_in.integrated = (p0.integrated != 0);
        sc_in.weight_bpw = 4.0;
        sc_in.n_experts = std::max(1, hp.n_expert);
        sc_in.top_k = std::max(1, hp.n_expert_used);
        sc_in.per_token_ws_bytes = 256ULL * 1024ULL;
        sc_in.vram_reserve_bytes = 1ULL << 30;
        sc_in.free_vram_fraction = 0.25;
        sc_in.min_chunk = std::max(1024, cfg.prefill_chunk);
        sc_in.max_chunk = std::min(cfg.max_context, 4096);
        sc_in.align = 512;
        const int sc_chunk = vx::plan::plan_moe_super_chunk(sc_in).chunk;
        if (sc_chunk > cfg.prefill_chunk) cfg.prefill_chunk = sc_chunk;
      }
      // Cycle 4B (VoltaXceed #82): Workload-aware S3 offload auto prefill_chunk policy for W >= 1 (16 GiB+ cards).
      // - Dedicated `vx-prefill` (prefill_only): upgrade to 4096 when post-dense/KV VRAM headroom fits scratch + 2 GiB,
      //   else 2048 when it fits scratch + 1 GiB (never OOMs on 16 GiB V100).
      // - Interactive serve/bench (!prefill_only) on 1-2x16 GiB offloading: upgrade 512 -> 2048 when >= 4 GiB remains
      //   after scratch for resident experts (4x fewer cold-expert sweeps for ~0.9 GiB/GPU), while keeping 4x16 GiB at 512.
      const bool offload_16g_eligible =
          !cfg.prefill_chunk_explicit && pc_env == 0 && !cfg.exact_mode && !pp_hybrid && !has_remote_aux_cfg &&
          W >= 1 && min_nv_free >= (14ULL << 30) &&
          (!ep_aux || min_aux_free >= (14ULL << 30)) &&
          est_model_tot > min_nv_free * n_nv_u64;
      if (offload_16g_eligible && cfg.prefill_only && cfg.prefill_chunk < 4096) {
        if (cfg.max_context > 2048 && avail_after_dense_kv >= est_chunk_scratch_bytes(4096) + (2ULL << 30)) {
          cfg.prefill_chunk = 4096;
        } else if (cfg.prefill_chunk < 2048 && cfg.max_context > 512 &&
                   avail_after_dense_kv >= est_chunk_scratch_bytes(2048) + (1ULL << 30)) {
          cfg.prefill_chunk = 2048;
        }
      } else if (offload_16g_eligible && !cfg.prefill_only && cfg.prefill_chunk == 512 && n_nv_probe <= 2 &&
                 cfg.max_context > 512 && avail_after_dense_kv >= est_chunk_scratch_bytes(2048) + (4ULL << 30)) {
        cfg.prefill_chunk = 2048;
      }
    }
  }

  // Initialize CUDA devices, streams, P2P NVLink access
  ranks.resize(static_cast<size_t>(W));
  const int buf_rows = std::max(cfg.max_rows, cfg.prefill_chunk);
  pp_buf_rows = pp_multi ? buf_rows
                         : (pp_hybrid ? std::min(buf_rows, std::max({pp_prefill_chunk, 1024, cfg.max_rows})) : 0);
  mask_stride_words = (V + 31) >> 5;
  VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
  if (pp_hybrid || (pp_multi && mtp_mf != nullptr)) {
    VX_CK_ALLOC(cudaHostAlloc(&h_emb_pinned_s1, static_cast<size_t>(buf_rows) * D * sizeof(float), cudaHostAllocPortable));
  }
  if (pp_hybrid) {
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_sids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_pids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_ch[p], 3 * sizeof(int32_t), cudaHostAllocPortable));
    }
  }
  VX_CK_ALLOC(cudaHostAlloc(&h_warmup_emb_pinned, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_warmup_meta_pinned, static_cast<size_t>(3 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_mtp_pos_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_mtp_root_tok_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_meta_pinned, static_cast<size_t>(5 * kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_mask_pinned,
                            static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t),
                            cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_pen_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc),
                            cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&h_topk_inv_t_pinned, static_cast<size_t>(kLl8MaxRows) * sizeof(float),
                            cudaHostAllocPortable));

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    Rk.rank = r;
    Rk.dev = dev_order[static_cast<size_t>(r)];
    Rk.buf_rows = buf_rows;
    if (pp_multi) {
      int my_s = 0;
      for (size_t s = 0; s < stages.size(); ++s) {
        if (r >= stages[s]->r_beg && r < stages[s]->r_end) {
          my_s = static_cast<int>(s);
          break;
        }
      }
      const PpStageDesc& st_d = *stages[static_cast<size_t>(my_s)];
      Rk.stage = my_s;
      Rk.s_rank = r - st_d.r_beg;
      Rk.s_world = st_d.s_world;
      Rk.layer_beg = st_d.layer_beg;
      Rk.layer_end = st_d.layer_end;
      Rk.gdp_beg = st_d.gdp_beg;
      Rk.n_gdp_local = st_d.n_gdp_local;
      Rk.mqa_beg = st_d.mqa_beg;
      Rk.n_mqa_local = st_d.n_mqa_local;
      Rk.owns_head_and_mtp = st_d.owns_head;
    } else if (pp_hybrid) {
      if (r == 0) {
        Rk.stage = 0;
        Rk.s_rank = 0;
        Rk.s_world = 1;
        Rk.layer_beg = 0;
        Rk.layer_end = pp_split;
        Rk.gdp_beg = 0;
        Rk.n_gdp_local = n_gdp_s0;
        Rk.mqa_beg = 0;
        Rk.n_mqa_local = n_mqa_s0;
        Rk.owns_head_and_mtp = false;
      } else {
        Rk.stage = 1;
        Rk.s_rank = r - 1;
        Rk.s_world = W - 1;
        Rk.layer_beg = pp_split;
        Rk.layer_end = hp.n_layer;
        Rk.gdp_beg = n_gdp_s0;
        Rk.n_gdp_local = n_gdp - n_gdp_s0;
        Rk.mqa_beg = n_mqa_s0;
        Rk.n_mqa_local = n_mqa - n_mqa_s0;
        Rk.owns_head_and_mtp = true;
      }
    } else if (ep_aux) {
      const int n_nv = tp_end();
      if (r >= n_nv) {
        const int aux_i = r - n_nv;
        Rk.is_ep_aux = true;
        Rk.ep_owner_rank = aux_i % n_nv;
        Rk.ep_owner_dev = dev_order[static_cast<size_t>(Rk.ep_owner_rank)];
        ranks[static_cast<size_t>(Rk.ep_owner_rank)].owns_ep_aux_peers = true;
        Rk.stage = 0;
        Rk.s_rank = 0;
        Rk.s_world = 1;
        Rk.layer_beg = 0;
        Rk.layer_end = hp.n_layer;
        Rk.gdp_beg = 0;
        Rk.n_gdp_local = 0;
        Rk.mqa_beg = 0;
        Rk.n_mqa_local = 0;
        Rk.owns_head_and_mtp = false;
      } else {
        Rk.is_ep_aux = false;
        Rk.stage = 0;
        Rk.s_rank = r;
        Rk.s_world = n_nv;
        Rk.layer_beg = 0;
        Rk.layer_end = hp.n_layer;
        Rk.gdp_beg = 0;
        Rk.n_gdp_local = n_gdp;
        Rk.mqa_beg = 0;
        Rk.n_mqa_local = n_mqa;
        Rk.owns_head_and_mtp = true;
      }
    } else {
      Rk.stage = 0;
      Rk.s_rank = r;
      Rk.s_world = W;
      Rk.layer_beg = 0;
      Rk.layer_end = hp.n_layer;
      Rk.gdp_beg = 0;
      Rk.n_gdp_local = n_gdp;
      Rk.mqa_beg = 0;
      Rk.n_mqa_local = n_mqa;
      Rk.owns_head_and_mtp = true;
    }
    VX_CK(cudaSetDevice(Rk.dev));
    Rk.dev_initialized = true;
    VX_CK(vx_fd::create_prio_stream(&Rk.stream, true));
    VX_CK(cudaStreamCreateWithFlags(&Rk.copy_stream, cudaStreamNonBlocking));
    VX_CK(cudaStreamCreateWithFlags(&Rk.pp_tx_stream, cudaStreamNonBlocking));
    VX_CK(cudaStreamCreateWithFlags(&Rk.promo_stream, cudaStreamNonBlocking));
    VX_CK(cudaStreamCreateWithFlags(&Rk.route_stream, cudaStreamNonBlocking));
    if (!Rk.is_ep_aux) {
      VX_CK(cudaStreamCreateWithFlags(&Rk.shared_stream, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&Rk.shared_start, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.shared_done, cudaEventDisableTiming));
    }
    for (int p = 0; p < 2; ++p) {
      VX_CK(cudaEventCreateWithFlags(&Rk.ar_ready[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ar_rs_done[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.ar_done[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.copy_done[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.stage_free[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.h2d_stage_done[p], cudaEventDisableTiming));
      Rk.h2d_stage_inflight[p] = false;
      VX_CK(cudaEventCreateWithFlags(&Rk.meta_done[p], cudaEventDisableTiming));
      Rk.meta_inflight[p] = false;
      VX_CK(cudaEventCreateWithFlags(&Rk.cpu_h2d_done[p], cudaEventDisableTiming));
      Rk.cpu_h2d_inflight[p] = false;
      VX_CK(cudaEventCreateWithFlags(&Rk.remote_h2d_done[p], cudaEventDisableTiming));
      Rk.remote_h2d_inflight[p] = false;
      VX_CK(cudaEventCreateWithFlags(&Rk.pp_s0_done[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_recv[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_read_done[p], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&Rk.pp_meta_done[p], cudaEventDisableTiming));
    }
    Rk.meta_parity = 0;
    Rk.zc_meta_pos = 0;
    for (int s = 0; s < RankCtx::kZcMetaSlots; ++s) {
      VX_CK(cudaEventCreateWithFlags(&Rk.zc_meta_done[s], cudaEventDisableTiming));
      Rk.zc_meta_inflight[s] = false;
    }
    Rk.cpu_out_parity = 0;
    Rk.remote_out_parity = 0;
    VX_CK(cudaEventCreateWithFlags(&Rk.sc_ready, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.router_ready, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.d2h_ready, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.promo_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.compute_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.emb_done, cudaEventDisableTiming));
    Rk.emb_inflight = false;
    VX_CK(cudaEventCreateWithFlags(&Rk.warmup_h2d_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.host_ar_h2d_done, cudaEventDisableTiming));
    for (int ci = 0; ci < 8; ++ci) {
      VX_CK(cudaEventCreateWithFlags(&Rk.host_ar_ch_d2h[ci], cudaEventDisableTiming));
    }
    VX_CK(cudaEventCreateWithFlags(&Rk.pp_s1_mtp_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.ep_in_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.ep_out_done, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.ep_in_ready2, cudaEventDisableTiming));
    VX_CK(cudaEventCreateWithFlags(&Rk.ep_out_done2, cudaEventDisableTiming));
    kern::cublas_init(Rk.cublas, Rk.dev, Rk.stream);

    // Compute TP+EP shard slices within this rank's pipeline/TP group (s_rank / s_world)
    if (Rk.is_ep_aux) {
      Rk.h0 = Rk.H_l = Rk.q0 = Rk.Q_l = Rk.f0 = Rk.F_l = Rk.sf0 = Rk.SF_l = Rk.v0 = Rk.V_l = 0;
      const int aux_i = r - ep_aux_beg();
      const int E_tp = E - ep_aux_exps;
      Rk.e0 = E_tp + (aux_i * ep_aux_exps) / ep_aux_count;
      Rk.E_l = E_tp + ((aux_i + 1) * ep_aux_exps) / ep_aux_count - Rk.e0;
    } else {
      const int sr = Rk.s_rank;
      const int sw = Rk.s_world;
      Rk.h0 = (sr * H_gdp) / sw;
      Rk.H_l = ((sr + 1) * H_gdp) / sw - Rk.h0;
      Rk.q0 = (sr * H_q) / sw;
      Rk.Q_l = ((sr + 1) * H_q) / sw - Rk.q0;
      const int f_q = ((dense_ff % 128) == 0 && (dense_ff / 128) >= sw) ? 128 : 32;
      const int f_blks = dense_ff / f_q;
      Rk.f0 = ((sr * f_blks) / sw) * f_q;
      Rk.F_l = (((sr + 1) * f_blks) / sw) * f_q - Rk.f0;
      const int sf_q = ((shared_ff % 128) == 0 && (shared_ff / 128) >= sw) ? 128 : 32;
      const int sf_blks = shared_ff / sf_q;
      Rk.sf0 = ((sr * sf_blks) / sw) * sf_q;
      Rk.SF_l = (((sr + 1) * sf_blks) / sw) * sf_q - Rk.sf0;
      const int E_tp = ep_aux ? (E - ep_aux_exps) : E;
      Rk.e0 = (sr * E_tp) / sw;
      Rk.E_l = ((sr + 1) * E_tp) / sw - Rk.e0;
      if (Rk.owns_head_and_mtp) {
        Rk.v0 = (sr * V) / sw;
        Rk.V_l = ((sr + 1) * V) / sw - Rk.v0;
      } else {
        Rk.v0 = 0;
        Rk.V_l = 0;
      }
    }
  }

  // Probe and enable P2P access across primary TP group (or per-stage in pp_multi mode)!
  const int ar_beg = s1_beg();
  const int ar_end = tp_end();
  const int ar_w = s1_world();
  p2p_all = (!pp_multi && ar_w > 1);
  p2p_nvlink = (!pp_multi && ar_w > 1);
  p2p_root = ar_beg;
  const M5TriState p2p_state = parse_m5_tristate_env("VX_M5_P2P", std::getenv("VX_M5_P2P"));
  const bool p2p_force_pcie = (p2p_state == M5TriState::On);
  const bool p2p_disabled = (p2p_state == M5TriState::Off);
  if (p2p_disabled) {
    p2p_all = false;
    p2p_nvlink = false;
  }
  const char* lb_env_early = std::getenv("CUDA_LAUNCH_BLOCKING");
  const bool launch_blocking_early = (lb_env_early && *lb_env_early && std::atoi(lb_env_early) != 0);
  const char* ll8_env_early = std::getenv("VX_M5_LL8");
  const bool ll8_env_on_early = !(ll8_env_early && *ll8_env_early && std::atoi(ll8_env_early) == 0);
  if (pp_multi) {
    init_stage_collectives_and_handoffs(p2p_disabled, p2p_force_pcie, launch_blocking_early, ll8_env_on_early);
    p2p_all = false;
    p2p_nvlink = false;
    for (const auto& sp : stages) {
      if (sp->p2p_all) p2p_all = true;
      if (sp->p2p_nvlink) p2p_nvlink = true;
    }
  }
  int nv_deg_per_rank[kMaxWorld] = {};
  int best_nv_deg = -1;
  if (p2p_all) {
    for (int i = ar_beg; i < ar_end && p2p_all; ++i) {
      int nv_deg = 0;
      for (int j = ar_beg; j < ar_end && p2p_all; ++j) {
        if (i == j) continue;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, ranks[static_cast<size_t>(i)].dev, ranks[static_cast<size_t>(j)].dev) !=
                cudaSuccess ||
            !can) {
          p2p_all = false;
          p2p_nvlink = false;
          break;
        }
        int native_atomic = 0;
        if (cudaDeviceGetP2PAttribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                                      ranks[static_cast<size_t>(i)].dev,
                                      ranks[static_cast<size_t>(j)].dev) == cudaSuccess &&
            native_atomic > 0) {
          ++nv_deg;
        } else {
          p2p_nvlink = false;
        }
      }
      nv_deg_per_rank[i] = nv_deg;
      if (nv_deg > best_nv_deg) {
        best_nv_deg = nv_deg;
        p2p_root = i;
      }
    }
    if (p2p_all && !p2p_nvlink && !p2p_force_pcie && host_iommu_strict_pcie()) {
      p2p_all = false;
    }
    if (p2p_all) {
      for (int i = ar_beg; i < ar_end && p2p_all; ++i) {
        VX_CK(cudaSetDevice(ranks[static_cast<size_t>(i)].dev));
        for (int j = ar_beg; j < ar_end && p2p_all; ++j) {
          if (i == j) continue;
          const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[static_cast<size_t>(j)].dev, 0);
          if (pe == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
          } else if (pe != cudaSuccess) {
            (void)cudaGetLastError();
            p2p_all = false;
            p2p_nvlink = false;
          }
        }
      }
    }
  }
  // LL128_BF16 relies on NVLink 2.0 32B-sector write ordering across a verified 4-GPU NVLink clique;
  // downgrade to LL8_BF16 on PCIe P2P or non-4-GPU worlds so load_report matches runtime.
  if (ll8_pack_mode == 4 && !(p2p_nvlink && ar_w == 4)) {
    ll8_pack_mode = 3;
  }
  // Separately probe bidirectional P2P & initialize Direct-PUSH rings for each NVLink-owner <-> PCIe-aux pair!
  if (ep_aux) {
    ep_in_stride = static_cast<size_t>(2 * kLl8MaxRows * K_top + kLl8MaxRows * (D_lat >> 7) * 36 + 64);
    ep_out_stride = static_cast<size_t>(kLl8MaxRows * D_lat + 64);
    const size_t in_bytes = 4ULL * ep_in_stride * sizeof(uint2);
    const size_t out_bytes = 4ULL * ep_out_stride * sizeof(uint2);
    const uint32_t init_ep = 1u;
    for (int r = 0; r < tp_end(); ++r) {
      RankCtx& RO = ranks[static_cast<size_t>(r)];
      if (!RO.owns_ep_aux_peers) continue;
      VX_CK(cudaSetDevice(RO.dev));
      VX_CK_ALLOC(cudaMalloc(&RO.d_ep_epoch, sizeof(uint32_t)));
      VX_CK(cudaMemcpy(RO.d_ep_epoch, &init_ep, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      RankCtx& RA = ranks[static_cast<size_t>(ar)];
      RankCtx& RO = ranks[static_cast<size_t>(RA.ep_owner_rank)];
      RA.ep_aux_p2p = false;
      if (!p2p_disabled && (!host_iommu_strict_pcie() || p2p_force_pcie)) {
        int can0a = 0, cana0 = 0;
        if (cudaDeviceCanAccessPeer(&can0a, RO.dev, RA.dev) == cudaSuccess && can0a &&
            cudaDeviceCanAccessPeer(&cana0, RA.dev, RO.dev) == cudaSuccess && cana0) {
          bool ok = true;
          VX_CK(cudaSetDevice(RO.dev));
          cudaError_t pe = cudaDeviceEnablePeerAccess(RA.dev, 0);
          if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
          else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
          if (ok) {
            VX_CK(cudaSetDevice(RA.dev));
            pe = cudaDeviceEnablePeerAccess(RO.dev, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
          }
          RA.ep_aux_p2p = ok;
        }
      }
      VX_CK(cudaSetDevice(RO.dev));
      VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_f32, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_f16, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half)));
      VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_in_done, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_in_done2, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&RA.ep_owner_out_done, cudaEventDisableTiming));

      VX_CK(cudaSetDevice(RA.dev));
      VX_CK_ALLOC(cudaMalloc(&RA.d_ep_epoch, sizeof(uint32_t)));
      VX_CK(cudaMemcpy(RA.d_ep_epoch, &init_ep, sizeof(uint32_t), cudaMemcpyHostToDevice));
      if (RA.ep_aux_p2p) {
        RA.ep_aux_ring_is_host = false;
        RA.owns_ep_ring = true;
        VX_CK(cudaSetDevice(RA.dev));
        VX_CK_ALLOC(cudaMalloc(&RA.d_ep_in_ring, in_bytes));
        VX_CK(cudaMemset(RA.d_ep_in_ring, 0, in_bytes));
        VX_CK(cudaSetDevice(RO.dev));
        VX_CK_ALLOC(cudaMalloc(&RA.d_ep_out_ring, out_bytes));
        VX_CK(cudaMemset(RA.d_ep_out_ring, 0, out_bytes));
        RA.d_ep_in_ring_tx = RA.d_ep_in_ring;
        RA.d_ep_out_ring_tx = RA.d_ep_out_ring;
      } else {
        cudaDeviceProp p0{}, pa{};
        if (cudaGetDeviceProperties(&p0, RO.dev) != cudaSuccess || !p0.canMapHostMemory ||
            cudaGetDeviceProperties(&pa, RA.dev) != cudaSuccess || !pa.canMapHostMemory) {
          if (!ep_aux_explicit_on) {
            throw EpAuxFallbackSignal{
                std::format("ep_aux host ring requires canMapHostMemory on GPU {} and GPU {}", RO.dev, RA.dev)};
          }
          fail("mistral5: ep_aux host ring requires canMapHostMemory on GPU {} and GPU {}; set VX_M5_EP_AUX=0",
               RO.dev, RA.dev);
        }
        RA.ep_aux_ring_is_host = true;
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_in_ring, in_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_out_ring, out_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(RA.h_ep_in_ring, 0, in_bytes);
        std::memset(RA.h_ep_out_ring, 0, out_bytes);
        VX_CK(cudaSetDevice(RA.dev));
        void* dp_in_ra = nullptr;
        void* dp_out_ra = nullptr;
        VX_CK(cudaHostGetDevicePointer(&dp_in_ra, RA.h_ep_in_ring, 0));
        VX_CK(cudaHostGetDevicePointer(&dp_out_ra, RA.h_ep_out_ring, 0));
        RA.d_ep_in_ring = static_cast<uint2*>(dp_in_ra);
        RA.d_ep_out_ring_tx = static_cast<uint2*>(dp_out_ra);
        VX_CK(cudaSetDevice(RO.dev));
        void* dp_in_ro = nullptr;
        void* dp_out_ro = nullptr;
        VX_CK(cudaHostGetDevicePointer(&dp_in_ro, RA.h_ep_in_ring, 0));
        VX_CK(cudaHostGetDevicePointer(&dp_out_ro, RA.h_ep_out_ring, 0));
        RA.d_ep_in_ring_tx = static_cast<uint2*>(dp_in_ro);
        RA.d_ep_out_ring = static_cast<uint2*>(dp_out_ro);
        RA.owns_ep_ring = false;
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_top_ids, static_cast<size_t>(buf_rows) * K_top * sizeof(int32_t), cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_top_w, static_cast<size_t>(buf_rows) * K_top * sizeof(float), cudaHostAllocPortable));
        const size_t max_z_in_b = std::max(
            static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float),
            static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat >> 7) * sizeof(kern::VtqAct128));
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_z_in, max_z_in_b, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&RA.h_ep_z_out, static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float), cudaHostAllocPortable));
      }
    }
  }
  // Separately probe bidirectional P2P handoff between Stage 0 (ranks[0]) and Stage 1 lead (ranks[1]).
  pp_p2p_handoff = false;
  if (pp_hybrid && !p2p_disabled && (!host_iommu_strict_pcie() || p2p_force_pcie)) {
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, ranks[0].dev, ranks[1].dev) == cudaSuccess && can01 &&
        cudaDeviceCanAccessPeer(&can10, ranks[1].dev, ranks[0].dev) == cudaSuccess && can10) {
      bool ok = true;
      VX_CK(cudaSetDevice(ranks[0].dev));
      cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[1].dev, 0);
      if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
      else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
      if (ok) {
        VX_CK(cudaSetDevice(ranks[1].dev));
        pe = cudaDeviceEnablePeerAccess(ranks[0].dev, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
      }
      pp_p2p_handoff = ok;
    }
  }
  if (pp_hybrid && !pp_p2p_handoff) {
    const size_t pp_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_streams[p], pp_bytes, cudaHostAllocPortable));
    }
  }

  // Load optional --lora adapters on host before per-rank weight upload & slicing
  lora_set.clear();
  lora_max_rank = 0;
  if (!cfg.lora_specs.empty()) {
    for (const auto& sp : cfg.lora_specs) {
      if (sp.empty()) continue;
      (void)lora_set.load(lora::parse_lora_spec(sp));
    }
    if (lora_set.empty()) {
      fail("mistral5: --lora specifications loaded 0 valid adapter tensor pairs");
    }
    for (const auto& pr : lora_set.pairs()) {
      lora_max_rank = std::max(lora_max_rank, pr.rank);
    }
  }
  std::vector<uint8_t> lora_matched(lora_set.pairs().size(), 0u);

  // Load dense weights, allocate per-slot states & scratch, then load routed VTQ experts with S3 VRAM/RAM split.
  uint64_t total_exp_bytes_all = 0;
  uint64_t total_res_bytes_all = 0;
  bool any_offload = false;

  for (int r = 0; r < W; ++r) {
    load_rank_dense_and_scratch(ranks[static_cast<size_t>(r)], lora_matched);
  }

  // Fail fast if any --lora adapter tensor did not bind to a supported Mistral 5 linear weight.
  if (!lora_set.empty()) {
    std::string unmatched;
    int n_unmatched = 0;
    for (size_t i = 0; i < lora_set.pairs().size(); ++i) {
      if (!lora_matched[i]) {
        const auto& pr = lora_set.pairs()[i];
        const auto& ad = lora_set.adapters()[static_cast<size_t>(pr.adapter_idx)];
        if (n_unmatched < 6) {
          if (!unmatched.empty()) unmatched += ", ";
          unmatched += std::format("{}:{} [{}x{},r={}]", ad.name, pr.base_tensor, pr.out_dim, pr.in_dim, pr.rank);
        }
        ++n_unmatched;
      }
    }
    if (n_unmatched > 0) {
      fail("mistral5: --lora adapter contains {} unsupported or unmatched tensor(s) for mistral5 ({}{}); "
           "verify adapter targets supported mistral5 dense/attention/gdp/shared/router/lm_head projections",
           n_unmatched, unmatched, n_unmatched > 6 ? ", ..." : "");
    }
  }

  // Initialize Zero-Fence LL8 Direct-PUSH AllReduce rings (NVLink P2P VRAM or Mapped Host-RAM for PCIe/mixed!)
  if (fused_mtp_enabled && mtp_mf && h_tok_embd &&
      (tok_embd_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
       tok_embd_type == static_cast<uint32_t>(GgmlType::F16) ||
       tok_embd_type == static_cast<uint32_t>(GgmlType::BF16) ||
       tok_embd_type == static_cast<uint32_t>(GgmlType::F32))) {
    const int map_end = pp_multi ? W : ar_end;
    bool all_map = true;
    for (int r = 0; r < map_end; ++r) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
        all_map = false;
      }
    }
    const size_t total_emb_bytes = static_cast<size_t>(V) * static_cast<size_t>(tok_embd_row_bytes);
    if (all_map && cudaHostAlloc(&h_tok_embd_pinned, total_emb_bytes,
                                 cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
      std::memcpy(h_tok_embd_pinned, h_tok_embd, total_emb_bytes);
      bool dev_ok = true;
      for (int r = 0; r < map_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, h_tok_embd_pinned, 0) != cudaSuccess || !dp) {
          (void)cudaGetLastError();
          dev_ok = false;
          break;
        }
        Rk.d_tok_embd = static_cast<const uint8_t*>(dp);
      }
      if (dev_ok) {
        gpu_emb_ready = true;
      } else {
        for (int r = 0; r < map_end; ++r) ranks[static_cast<size_t>(r)].d_tok_embd = nullptr;
        cudaFreeHost(h_tok_embd_pinned);
        h_tok_embd_pinned = nullptr;
      }
    } else {
      (void)cudaGetLastError();
    }
  }
  const char* lb_env = std::getenv("CUDA_LAUNCH_BLOCKING");
  const bool launch_blocking = (lb_env && *lb_env && std::atoi(lb_env) != 0);
  const char* ll8_env = std::getenv("VX_M5_LL8");
  const bool ll8_want = !pp_multi && (ar_w > 1) && !launch_blocking && !(ll8_env && *ll8_env && std::atoi(ll8_env) == 0);
  if (launch_blocking && (ar_w > 1 || ep_aux)) {
    std::fprintf(stderr,
                 "mistral5: note: CUDA_LAUNCH_BLOCKING=1 detected on multi-GPU; disabling spin-wait LL8/LL16 "
                 "collectives & multi-GPU CUDA graphs (using event-synchronized P2P/eager paths)\n");
  }
  if (ll8_want) {
    ll8_stride = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D_lat + D);
    const size_t ring_bytes = 4ULL * static_cast<size_t>(ar_w) * ll8_stride * sizeof(uint2);
    const size_t ring_total_bytes = ring_bytes + kern::kM5Ll8WrapBarBytes;
    // Cross-NUMA non-NVLink SYS pairs (e.g., dual-socket Intel UPI PCIe 3.0): host-mapped LL8
    // is ~2x faster than PCIe P2P spin-wait for small decode/verify AllReduce (R <= 32), while
    // keeping p2p_all = true for large prefill transfers!
    bool prefer_host_ll8 = false;
    if (p2p_all && !p2p_nvlink && ar_w >= 2) {
      const char* lh_env = std::getenv("VX_M5_LL8_HOST");
      if (lh_env && *lh_env) {
        prefer_host_ll8 = (std::atoi(lh_env) != 0);
      } else {
        const int n0 = detect_cuda_gpu_numa_node(ranks[static_cast<size_t>(ar_beg)].dev);
        for (int r = ar_beg + 1; r < ar_end; ++r) {
          const int nr = detect_cuda_gpu_numa_node(ranks[static_cast<size_t>(r)].dev);
          if (n0 >= 0 && nr >= 0 && nr != n0) {
            prefer_host_ll8 = true;
            break;
          }
        }
      }
    }
    if (p2p_all && !prefer_host_ll8) {
      ll8_enabled = true;
      ll8_is_host = false;
      for (int r = ar_beg; r < ar_end; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        VX_CK(cudaSetDevice(Rk.dev));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_ring, ring_total_bytes));
        Rk.owns_ll8_ring = true;
        VX_CK(cudaMemset(Rk.d_ll8_ring, 0, ring_total_bytes));
        ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
      }
      const char* hier_env = std::getenv("VX_M5_LL8_HIER");
      const int hier_mode = (hier_env && *hier_env) ? std::atoi(hier_env) : 1;
      if (!pp_hybrid && !ep_aux && ar_w >= 3 && best_nv_deg >= 1 && hier_mode != 0 && (!p2p_nvlink || hier_mode >= 2)) {
        int nb = 0;
        for (int r = ar_beg; r < ar_end; ++r) {
          if (nv_deg_per_rank[r] == best_nv_deg) {
            ll8_peers.bridges[nb++] = static_cast<uint8_t>(ranks[static_cast<size_t>(r)].s_rank);
          }
        }
        if (nb >= 2 && (nb < ar_w || hier_mode >= 2)) {
          ll8_peers.n_bridge = nb;
        }
      }
    } else {
      bool all_map = true;
      for (int r = ar_beg; r < ar_end; ++r) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
          all_map = false;
        }
      }
      if (all_map && cudaHostAlloc(&h_ll8_ring, ring_total_bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
        std::memset(h_ll8_ring, 0, ring_total_bytes);
        ll8_enabled = true;
        ll8_is_host = true;
        for (int r = ar_beg; r < ar_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          void* dev_p = nullptr;
          VX_CK(cudaHostGetDevicePointer(&dev_p, h_ll8_ring, 0));
          Rk.d_ll8_ring = static_cast<uint2*>(dev_p);
          Rk.owns_ll8_ring = false;
          ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
  }

  // Populate primary TP group ExecTopologyDesc for Pillar 2C topology-adaptive fused collectives.
  tp_topo = {};
  tp_topo.rank = 0;
  tp_topo.world = ar_w;
  tp_topo.is_hybrid_clique = (ep_aux || pp_hybrid);
  {
    int min_sm = 0;
    int min_cc = 70;
    for (int r = ar_beg; r < ar_end; ++r) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) == cudaSuccess) {
        const int sm = prop.multiProcessorCount;
        const int cc = prop.major * 10 + prop.minor;
        min_sm = (min_sm == 0) ? sm : std::min(min_sm, sm);
        min_cc = (r == ar_beg) ? cc : std::min(min_cc, cc);
      }
    }
    tp_topo.sm_count = (min_sm > 0) ? min_sm : 80;
    tp_topo.arch_cc = min_cc;
    tp_topo.numa_node = detect_cuda_gpu_numa_node(ranks[static_cast<size_t>(ar_beg)].dev);
    if (ar_w <= 1) {
      tp_topo.link_kind = multi::CommLinkKind::SingleGpu;
    } else if (p2p_nvlink && p2p_all && !ll8_is_host) {
      tp_topo.link_kind = multi::CommLinkKind::NvLinkMesh;
    } else if (p2p_all && !ll8_is_host) {
      tp_topo.link_kind = multi::CommLinkKind::PcieP2P;
    } else {
      tp_topo.link_kind = multi::CommLinkKind::HostMailbox;
    }
  }

  // Initialize DFlash2 block-diffusion session (and/or D2TAP02 tap buffer) BEFORE loading routed experts
  // so co-resident mode automatically accounts for DFlash2 VRAM inside load_rank_experts().
  if (d2_want_live || d2_want_tap) {
    d2_tap_row_layers = spec::dflash2::tap_dump_enabled() ? (spec::dflash2::kNumTapLayers + 1)
                                                          : spec::dflash2::kNumTapLayers;
    d_dflash2_tap_buf = spec::dflash2::alloc_tap_buffer(ranks[0].dev, buf_rows, D);
    std::vector<int> d2_peers;
    if (p2p_all) {
      for (int r = ar_beg; r < ar_end; ++r) d2_peers.push_back(ranks[static_cast<size_t>(r)].dev);
    } else {
      d2_peers.push_back(ranks[0].dev);
    }
    dflash2_sess = spec::dflash2::create_session(
        *mf, ranks[0].dev, D, V, cfg.max_requests, cfg.max_context, hp.n_layer,
        /*model_hint_override=*/{}, static_cast<int>(d2_peers.size()),
        /*draft_plan=*/{}, d2_peers);
    if (dflash2_sess) {
      d2_tap_cfg = spec::dflash2::session_tap_config(dflash2_sess);
      d2_active = d2_want_live;
      d2_tap_only = d2_want_tap;
      d2_tap_dump = spec::dflash2::tap_dump_enabled();
    } else if (d_dflash2_tap_buf) {
      spec::dflash2::free_tap_buffer(ranks[0].dev, d_dflash2_tap_buf);
      d_dflash2_tap_buf = nullptr;
    }
  }

  // Allocate per-rank MQA/MTP KV caches (Flat VRAM or Paged Hybrid VRAM + Zero-Copy Mapped Pinned RAM)
  // AFTER dense weights, scratch, LL8 rings, and DFlash2 are allocated and BEFORE ep_aux balancing and
  // expert residency packing so expert loaders see exact post-KV VRAM headroom.
  allocate_all_ranks_kv_cache();

  // Dynamic VRAM-aware ep_aux_exps balancing + auto-fallback verification:
  // If NVLink ranks are tighter than default (e.g. --mode exact, long --ctx, or high --max-requests)
  // while PCIe aux has spare VRAM, shift trunk experts onto PCIe aux. When any trunk MoE layer is
  // ragged (per-expert ffn_exp_ff), partition [0..E) by exact cumulative expert bytes across NVLink
  // + PCIe aux ranks instead of uniform expert count. If 100% trunk residency still cannot fit
  // across all W GPUs, transparently fall back to standard TP+EP S3 offload unless VX_M5_EP_AUX=1.
  if (ep_aux) {
    bool any_ragged_trunk = false;
    std::vector<uint64_t> exp_total_bytes(static_cast<size_t>(E), 0ULL);
    std::vector<uint64_t> layer_pair_bytes;
    uint64_t bytes_per_trunk_exp = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        const MoeLayerWeights& m0 = ranks[0].layers[static_cast<size_t>(l)].moe;
        if (m0.is_ragged) any_ragged_trunk = true;
        const uint64_t l_pair_b = static_cast<uint64_t>(m0.up_exp_bytes + m0.down_exp_bytes);
        layer_pair_bytes.push_back(l_pair_b);
        bytes_per_trunk_exp += l_pair_b;
        for (int ge = 0; ge < E; ++ge) {
          exp_total_bytes[static_cast<size_t>(ge)] +=
              (m0.gguf_up_off[static_cast<size_t>(ge + 1)] - m0.gguf_up_off[static_cast<size_t>(ge)]) +
              (m0.gguf_dn_off[static_cast<size_t>(ge + 1)] - m0.gguf_dn_off[static_cast<size_t>(ge)]);
        }
      }
    }
    auto rank_exp_budget = [&](const RankCtx& Rk) -> uint64_t {
      // Unified effective expert budget: includes WDDM/margin/lazy-scratch, --expert-vram-gb cap,
      // and RemoteAux lead-rank buffer reserve so initial sharding matches 3-tier placement byte-for-byte.
      uint64_t b = compute_rank_base_exp_budget(Rk);
      if (Rk.mtp.loaded) {
        const MoeLayerWeights& mm = Rk.mtp.moe;
        const uint64_t mtp_b =
            (mm.gguf_up_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_up_off[static_cast<size_t>(mm.e0)]) +
            (mm.gguf_dn_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_dn_off[static_cast<size_t>(mm.e0)]);
        b = (b > mtp_b) ? (b - mtp_b) : 0ULL;
      }
      return b;
    };
    if (any_ragged_trunk) {
      std::vector<uint64_t> pref(static_cast<size_t>(E + 1), 0ULL);
      for (int ge = 0; ge < E; ++ge) {
        pref[static_cast<size_t>(ge + 1)] = pref[static_cast<size_t>(ge)] + exp_total_bytes[static_cast<size_t>(ge)];
      }
      const uint64_t tot_trunk_b = pref[static_cast<size_t>(E)];
      if (tot_trunk_b > 0) {
        std::vector<uint64_t> nv_bud(static_cast<size_t>(ar_w), 0ULL);
        uint64_t sum_nv_bud = 0;
        for (int r = 0; r < ar_w; ++r) {
          nv_bud[static_cast<size_t>(r)] = rank_exp_budget(ranks[static_cast<size_t>(ar_beg + r)]);
          sum_nv_bud += nv_bud[static_cast<size_t>(r)];
        }
        std::vector<uint64_t> aux_bud(static_cast<size_t>(ep_aux_count), 0ULL);
        uint64_t sum_aux_bud = 0;
        for (int a = 0; a < ep_aux_count; ++a) {
          aux_bud[static_cast<size_t>(a)] = rank_exp_budget(ranks[static_cast<size_t>(ep_aux_beg() + a)]);
          sum_aux_bud += aux_bud[static_cast<size_t>(a)];
        }

        auto partition_range_by_bytes = [&](int range_beg, int range_end,
                                            const std::vector<uint64_t>& weights,
                                            std::vector<int>& out_e0, std::vector<int>& out_el) {
          const int n = static_cast<int>(weights.size());
          out_e0.assign(static_cast<size_t>(n), range_beg);
          out_el.assign(static_cast<size_t>(n), 0);
          uint64_t w_sum = 0;
          for (uint64_t wv : weights) w_sum += wv;
          const uint64_t base_b = pref[static_cast<size_t>(range_beg)];
          const uint64_t span_b = pref[static_cast<size_t>(range_end)] - base_b;
          int cur = range_beg;
          uint64_t w_acc = 0;
          for (int i = 0; i < n; ++i) {
            out_e0[static_cast<size_t>(i)] = cur;
            const int rem_ranks = n - 1 - i;
            const int max_end = range_end - rem_ranks;
            if (i == n - 1) {
              out_el[static_cast<size_t>(i)] = range_end - cur;
              cur = range_end;
              break;
            }
            w_acc += weights[static_cast<size_t>(i)];
            const uint64_t target_b =
                (w_sum > 0)
                    ? (base_b + static_cast<uint64_t>((static_cast<double>(span_b) * static_cast<double>(w_acc)) /
                                                      static_cast<double>(w_sum)))
                    : (base_b + (span_b * static_cast<uint64_t>(i + 1)) / static_cast<uint64_t>(n));
            int nxt = std::max(cur + 1, std::min(max_end, cur + 1));
            while (nxt < max_end && pref[static_cast<size_t>(nxt)] < target_b) ++nxt;
            if (nxt > cur + 1 && pref[static_cast<size_t>(nxt)] - target_b >
                                     target_b - pref[static_cast<size_t>(nxt - 1)]) {
              --nxt;
            }
            out_el[static_cast<size_t>(i)] = nxt - cur;
            cur = nxt;
          }
        };

        const bool ep_aux_s3_en =
            (parse_m5_tristate_env("VX_M5_EP_AUX_S3", std::getenv("VX_M5_EP_AUX_S3")) != M5TriState::Off);
        const bool use_prop_budget =
            (sum_nv_bud + sum_aux_bud) > 0 &&
            (has_remote_aux_cfg || (ep_aux_s3_en && tot_trunk_b > (sum_nv_bud + sum_aux_bud)));
        std::vector<int> nv_e0, nv_el, aux_e0, aux_el;
        int split_e = E - ep_aux_exps;
        if (!ep_aux_exps_explicit) {
          uint64_t target_aux_b = 0;
          if (use_prop_budget) {
            // S3 / 3-tier NVLink + PCIe EP-Aux: partition [0..E) proportionally to usable local
            // expert VRAM so PCIe EP-Aux (0 dense/KV/MTP overhead!) fills 100% of its HBM2!
            target_aux_b = static_cast<uint64_t>(
                (static_cast<double>(tot_trunk_b) * static_cast<double>(sum_aux_bud)) /
                static_cast<double>(sum_nv_bud + sum_aux_bud));
          } else {
            // Single-server 100% local ep_aux: default share, shifting onto aux if NVLink is tighter.
            const double def_aux_frac =
                static_cast<double>(default_m5_ep_aux_exps(E, ar_w, ep_aux_count)) / static_cast<double>(E);
            target_aux_b = static_cast<uint64_t>(static_cast<double>(tot_trunk_b) * def_aux_frac);
            if (tot_trunk_b > sum_nv_bud) {
              target_aux_b = std::max(target_aux_b, tot_trunk_b - sum_nv_bud);
            }
            target_aux_b = std::min(target_aux_b, sum_aux_bud);
          }
          const uint64_t target_nv_b = (tot_trunk_b > target_aux_b) ? (tot_trunk_b - target_aux_b) : 0ULL;
          int s = ar_w;
          const int max_s = E - ep_aux_count;
          while (s < max_s && pref[static_cast<size_t>(s)] < target_nv_b) ++s;
          split_e = std::clamp(s, ar_w, max_s);
        } else {
          split_e = std::clamp(E - ep_aux_exps, ar_w, E - ep_aux_count);
        }
        const std::vector<uint64_t> nv_w = use_prop_budget ? nv_bud : std::vector<uint64_t>(static_cast<size_t>(ar_w), 1ULL);
        partition_range_by_bytes(0, split_e, nv_w, nv_e0, nv_el);
        partition_range_by_bytes(split_e, E, aux_bud, aux_e0, aux_el);

        bool fits = true;
        uint64_t max_nv_need = 0, max_aux_need = 0;
        for (int r = 0; r < ar_w; ++r) {
          const uint64_t need = pref[static_cast<size_t>(nv_e0[static_cast<size_t>(r)] + nv_el[static_cast<size_t>(r)])] -
                                pref[static_cast<size_t>(nv_e0[static_cast<size_t>(r)])];
          max_nv_need = std::max(max_nv_need, need);
          if (need > nv_bud[static_cast<size_t>(r)]) fits = false;
        }
        for (int a = 0; a < ep_aux_count; ++a) {
          const uint64_t need = pref[static_cast<size_t>(aux_e0[static_cast<size_t>(a)] + aux_el[static_cast<size_t>(a)])] -
                                pref[static_cast<size_t>(aux_e0[static_cast<size_t>(a)])];
          max_aux_need = std::max(max_aux_need, need);
          if (need > aux_bud[static_cast<size_t>(a)]) fits = false;
        }

        ep_aux_exps = E - split_e;
        for (int r = 0; r < ar_w; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(ar_beg + r)];
          Rk.e0 = nv_e0[static_cast<size_t>(r)];
          Rk.E_l = nv_el[static_cast<size_t>(r)];
          for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              Rk.layers[static_cast<size_t>(l)].moe.e0 = Rk.e0;
              Rk.layers[static_cast<size_t>(l)].moe.E_l = Rk.E_l;
            }
          }
        }
        for (int a = 0; a < ep_aux_count; ++a) {
          RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
          RA.e0 = aux_e0[static_cast<size_t>(a)];
          RA.E_l = aux_el[static_cast<size_t>(a)];
          for (int l = RA.layer_beg; l < RA.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              RA.layers[static_cast<size_t>(l)].moe.e0 = RA.e0;
              RA.layers[static_cast<size_t>(l)].moe.E_l = RA.E_l;
            }
          }
        }
        if (!fits && !ep_aux_explicit_on && !has_remote_aux_cfg && !ep_aux_s3_en) {
          throw EpAuxFallbackSignal{
              std::format("auto ragged ep_aux {}+{} requires {:.2f}/{:.2f} GB on NVLink/aux GPUs (total budget {:.2f}/{:.2f} GB)",
                          ar_w, ep_aux_count,
                          static_cast<double>(max_nv_need) / 1e9, static_cast<double>(max_aux_need) / 1e9,
                          static_cast<double>(sum_nv_bud) / 1e9, static_cast<double>(sum_aux_bud) / 1e9)};
        }
      }
    } else if (bytes_per_trunk_exp > 0) {
      int min_nv_cap = E;
      std::vector<uint64_t> nv_bud(static_cast<size_t>(ar_w), 0);
      for (int r = 0; r < ar_w; ++r) {
        const uint64_t b = rank_exp_budget(ranks[static_cast<size_t>(ar_beg + r)]);
        nv_bud[static_cast<size_t>(r)] = b;
        min_nv_cap = std::min(min_nv_cap, static_cast<int>(b / bytes_per_trunk_exp));
      }
      std::vector<int> aux_caps(static_cast<size_t>(ep_aux_count), 0);
      std::vector<uint64_t> aux_bud(static_cast<size_t>(ep_aux_count), 0);
      int64_t total_aux_cap = 0;
      for (int a = 0; a < ep_aux_count; ++a) {
        const RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
        const uint64_t b = rank_exp_budget(RA);
        aux_bud[static_cast<size_t>(a)] = b;
        aux_caps[static_cast<size_t>(a)] = static_cast<int>(b / bytes_per_trunk_exp);
        total_aux_cap += aux_caps[static_cast<size_t>(a)];
      }
      const bool ep_aux_s3_en =
          (parse_m5_tristate_env("VX_M5_EP_AUX_S3", std::getenv("VX_M5_EP_AUX_S3")) != M5TriState::Off);
      M5EpAuxShardPlan splan =
          has_remote_aux_cfg
              ? plan_m5_ep_aux_shards_proportional(E, nv_bud, aux_bud,
                                                   ep_aux_exps_explicit ? ep_aux_exps : -1,
                                                   layer_pair_bytes)
              : plan_m5_ep_aux_shards(E, ar_w, min_nv_cap, aux_caps, ep_aux_exps, ep_aux_exps_explicit);
      if (!splan.fits && !has_remote_aux_cfg && ep_aux_s3_en) {
        splan = plan_m5_ep_aux_shards_proportional(E, nv_bud, aux_bud,
                                                   ep_aux_exps_explicit ? ep_aux_exps : -1,
                                                   layer_pair_bytes);
      }
      if (!splan.nv_e0.empty() && !splan.aux_e0.empty()) {
        ep_aux_exps = splan.total_aux_exps;
        for (int r = 0; r < ar_w; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(ar_beg + r)];
          Rk.e0 = splan.nv_e0[static_cast<size_t>(r)];
          Rk.E_l = splan.nv_el[static_cast<size_t>(r)];
          for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              Rk.layers[static_cast<size_t>(l)].moe.e0 = Rk.e0;
              Rk.layers[static_cast<size_t>(l)].moe.E_l = Rk.E_l;
            }
          }
        }
        for (int a = 0; a < ep_aux_count; ++a) {
          RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
          RA.e0 = splan.aux_e0[static_cast<size_t>(a)];
          RA.E_l = splan.aux_el[static_cast<size_t>(a)];
          for (int l = RA.layer_beg; l < RA.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              RA.layers[static_cast<size_t>(l)].moe.e0 = RA.e0;
              RA.layers[static_cast<size_t>(l)].moe.E_l = RA.E_l;
            }
          }
        }
      }
      if (!splan.fits && !ep_aux_explicit_on && !has_remote_aux_cfg && !ep_aux_s3_en) {
        throw EpAuxFallbackSignal{
            std::format("auto ep_aux {}+{} requires {}/{} resident experts on NVLink/aux GPUs (VRAM capacity {}/{})",
                        ar_w, ep_aux_count, splan.nv_max_exps, ep_aux_exps, min_nv_cap, total_aux_cap)};
      }
    }
  }

  if (!cfg.remote_aux.empty()) {
    load_all_ranks_with_remote_aux(total_exp_bytes_all, total_res_bytes_all, remote_res_bytes_all, any_offload);
  } else {
    const bool par_load =
        (W > 1) && (parse_m5_tristate_env("VX_M5_PAR_LOAD", std::getenv("VX_M5_PAR_LOAD")) == M5TriState::On);
    if (par_load) {
      std::vector<uint64_t> r_exp(static_cast<size_t>(W), 0ULL);
      std::vector<uint64_t> r_res(static_cast<size_t>(W), 0ULL);
      std::vector<std::exception_ptr> r_exc(static_cast<size_t>(W));
      std::vector<std::thread> lths;
      lths.reserve(static_cast<size_t>(W));
      for (int r = 0; r < W; ++r) {
        lths.emplace_back([&, r]() {
          try {
            load_rank_experts(ranks[static_cast<size_t>(r)], r_exp[static_cast<size_t>(r)],
                              r_res[static_cast<size_t>(r)]);
          } catch (...) {
            r_exc[static_cast<size_t>(r)] = std::current_exception();
          }
        });
      }
      for (auto& th : lths) th.join();
      for (int r = 0; r < W; ++r) {
        if (r_exc[static_cast<size_t>(r)]) std::rethrow_exception(r_exc[static_cast<size_t>(r)]);
        total_exp_bytes_all += r_exp[static_cast<size_t>(r)];
        total_res_bytes_all += r_res[static_cast<size_t>(r)];
        if (r_res[static_cast<size_t>(r)] < r_exp[static_cast<size_t>(r)]) any_offload = true;
      }
    } else {
      for (int r = 0; r < W; ++r) {
        uint64_t rank_exp = 0, rank_res = 0;
        load_rank_experts(ranks[static_cast<size_t>(r)], rank_exp, rank_res);
        total_exp_bytes_all += rank_exp;
        total_res_bytes_all += rank_res;
        if (rank_res < rank_exp) any_offload = true;
      }
    }
  }
  if (pp_multi && remote_pp_active) {
    if (pp_assign_bg.th.joinable()) pp_assign_bg.th.join();
    if (!pp_assign_bg.ok) {
      fail("mistral5: --pp-peer ASSIGN failed on {}: {}", cfg.pp_peer, pp_assign_bg.err);
    }
    pp_remote_gpus = pp_assign_bg.ack.n_gpus;
    pp_remote_stages = pp_assign_bg.ack.n_stages;
    pp_remote_report = pp_assign_bg.report;
    remote_pp_has_mtp = !remote_pp_is_head && (pp_assign_bg.ack.has_mtp != 0);
    remote_pp_mtp_graphs = !remote_pp_is_head && (pp_assign_bg.ack.mtp_graphs != 0);
    remote_pp_max_ver_chains = pp_assign_bg.ack.max_ver_chains;
    remote_pp_max_ver_rows = pp_assign_bg.ack.max_ver_rows;
    if (pp_assign_bg.ack.all_vram == 0) any_offload = true;
  }

  const bool ep_aux_s3_post_en =
      (parse_m5_tristate_env("VX_M5_EP_AUX_S3", std::getenv("VX_M5_EP_AUX_S3")) != M5TriState::Off);
  if (ep_aux && !remote_aux_active && !ep_aux_s3_post_en) {
    for (int r = 0; r < W; ++r) {
      const RankCtx& Rk = ranks[static_cast<size_t>(r)];
      for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
        if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
          const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
          if (!m.is_all_resident()) {
            if (!ep_aux_explicit_on) {
              throw EpAuxFallbackSignal{
                  std::format("auto ep_aux GPU {} layer {} fit {}/{} experts (aux_exps={})",
                              Rk.dev, l, m.n_res, m.E_l, ep_aux_exps)};
            }
            fail("mistral5: ep_aux requires 100% resident trunk experts (GPU {} layer {} fit {}/{} with aux_exps={}); "
                 "reduce --ctx/--slots or set VX_M5_EP_AUX=0 for S3 offload",
                 Rk.dev, l, m.n_res, m.E_l, ep_aux_exps);
          }
        }
      }
    }
  }

  if (any_offload || remote_aux_active) {
    const size_t z_buf_bytes = static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(float);
    const size_t z_f16_bytes = static_cast<size_t>(buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half);
    const size_t q8_route_bytes = std::max<size_t>(
        static_cast<size_t>(buf_rows) * static_cast<size_t>((D + 31) / 32) * size_t{36},
        m5_hilo_x_scratch_bytes(kLl8MaxRows, D));
    std::vector<int> leads_vec;
    if (pp_multi) {
      for (const auto& sp : stages) leads_vec.push_back(sp->r_beg);
    } else {
      leads_vec.push_back(0);
      if (pp_hybrid) leads_vec.push_back(s1_beg());
    }
    if (any_offload && cpu_moe_enabled && !cpu_moe) {
      cpu_moe = std::make_unique<M5CpuMoePool>(detect_cuda_gpu_numa_node(ranks[0].dev));
    }
    for (int lr : leads_vec) {
      if (lr < 0 || lr >= W) continue;
      RankCtx& RL = ranks[static_cast<size_t>(lr)];
      VX_CK(cudaSetDevice(RL.dev));
      if ((any_offload && cpu_moe_enabled) || remote_aux_active) {
        VX_CK_ALLOC(cudaMalloc(&RL.d_q8_x_route, q8_route_bytes));
        VX_CK_ALLOC(cudaHostAlloc(&RL.h_cpu_z_in, z_buf_bytes, cudaHostAllocPortable));
        // Concurrent prefill cuBLAS on RL.route_stream is opt-in (VX_M5_ROUTE_CUBLAS=1) to preserve 39 MiB VRAM
        // on lead GPU 0 and avoid Volta multi-stream dual-cuBLAS contention during saturated 16K/32K prefill;
        // R < 16 decode/verify pure-GEMV RL.route_stream remains 100% active without RL.route_cublas!
        const bool want_route_cb =
            (parse_m5_tristate_env("VX_M5_ROUTE_CUBLAS", std::getenv("VX_M5_ROUTE_CUBLAS")) == M5TriState::On);
        if (want_route_cb && !det_mode() && RL.route_stream && RL.cublas.usable) {
          kern::cublas_init(RL.route_cublas, RL.dev, RL.route_stream);
        }
      }
      if (any_offload && cpu_moe_enabled) {
        VX_CK_ALLOC(cudaMalloc(&RL.d_cpu_z_out, z_buf_bytes));
        for (int p = 0; p < 2; ++p) {
          VX_CK_ALLOC(cudaHostAlloc(&RL.h_cpu_z_out[p], z_buf_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
          RL.d_cpu_z_out_mapped[p] = nullptr;
          if (cudaHostGetDevicePointer(&RL.d_cpu_z_out_mapped[p], RL.h_cpu_z_out[p], 0) != cudaSuccess) {
            (void)cudaGetLastError();
            RL.d_cpu_z_out_mapped[p] = nullptr;
          }
        }
      }
      if (remote_aux_active) {
        VX_CK_ALLOC(cudaMalloc(&RL.d_remote_z_out, z_buf_bytes));
        VX_CK_ALLOC(cudaMalloc(&RL.d_remote_z_out_f16, z_f16_bytes));
        VX_CK_ALLOC(cudaHostAlloc(&RL.h_remote_z_out[0], z_buf_bytes, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaHostAlloc(&RL.h_remote_z_out[1], z_buf_bytes, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaMalloc(&RL.d_z_in_f16, z_f16_bytes));
        VX_CK_ALLOC(cudaHostAlloc(&RL.h_z_in_f16, z_f16_bytes, cudaHostAllocPortable));
        VX_CK_ALLOC(cudaMalloc(&RL.d_z_in_f16_ovf, sizeof(uint32_t)));
        VX_CK_ALLOC(cudaHostAlloc(&RL.h_z_in_f16_ovf, sizeof(uint32_t), cudaHostAllocPortable));
      }
    }
    if (any_offload) {
      if (cpu_moe_enabled) s3_cpu_runner.start();
      std::vector<int> copy_cpus = cpu_moe ? cpu_moe->reserved_cpus() : std::vector<int>{};
#if defined(__linux__)
      // With only 2-3 reserved cores the copy workers would share one CPU; add the SMT siblings of those cores.
      if (copy_cpus.size() >= 2 && copy_cpus.size() < 4) {
        const size_t n0 = copy_cpus.size();
        for (size_t i = 0; i < n0; ++i) {
          char path[96];
          std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", copy_cpus[i]);
          if (FILE* f = std::fopen(path, "r")) {
            int a = -1, b = -1;
            if (std::fscanf(f, "%d%*[,-]%d", &a, &b) == 2) copy_cpus.push_back(a == copy_cpus[i] ? b : a);
            std::fclose(f);
          }
        }
      }
#endif
      s3_copy_pool.start(3, copy_cpus);
      start_promo_worker();
    }
  }

  // Wave 6A Rank #2: Optional load-time GPU Row-Planar Q4S private drafter lm_head (1.89x faster drafter LM head,
  // 100% lossless because Target verify ALWAYS uses full Q8S Rk.lm_head!). Auto-enabled when VRAM slack allows.
  draft_q4_head_ready = false;
  {
    const M5TriState q4_st = parse_m5_tristate_env("VX_M5_DRAFT_Q4_HEAD", std::getenv("VX_M5_DRAFT_Q4_HEAD"));
    if (q4_st != M5TriState::Off && mtp_mf != nullptr && !det_mode() && (D % 256) == 0) {
      bool all_fit = true;
      for (int r = head_beg(); r < head_end(); ++r) {
        const RankCtx& Rk = ranks[static_cast<size_t>(r)];
        if (!Rk.owns_head_and_mtp || Rk.lm_head.type != kern::kM5TypeQ8S || Rk.lm_head.lora_slot >= 0 || Rk.V_l <= 0) {
          all_fit = false;
          break;
        }
        VX_CK(cudaSetDevice(Rk.dev));
        size_t vf = 0, vt = 0;
        VX_CK(cudaMemGetInfo(&vf, &vt));
        const size_t q4_b = static_cast<size_t>(Rk.V_l) * m5_q4s_row_bytes(D);
        const size_t min_need = q4_b + lazy_prefill_scratch_reserve_bytes(Rk) + (256ULL << 20);
        if (vf < min_need) {
          all_fit = false;
          break;
        }
      }
      if (all_fit) {
        bool alloc_ok = true;
        for (int r = head_beg(); r < head_end(); ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          const size_t q4_b = static_cast<size_t>(Rk.V_l) * m5_q4s_row_bytes(D);
          if (cudaMalloc(&Rk.draft_lm_head_q4.ptr, q4_b) != cudaSuccess) {
            (void)cudaGetLastError();
            alloc_ok = false;
            break;
          }
          Rk.draft_lm_head_q4.type = kern::kM5TypeQ4S;
          Rk.draft_lm_head_q4.rows = Rk.V_l;
          Rk.draft_lm_head_q4.cols = D;
          Rk.draft_lm_head_q4.bytes = q4_b;
          Rk.draft_lm_head_q4.lora_slot = -1;
          kern::launch_m5_quant_q8s_to_q4s(Rk.lm_head.ptr, Rk.draft_lm_head_q4.ptr, Rk.V_l, D, Rk.stream);
        }
        if (alloc_ok) {
          for (int r = head_beg(); r < head_end(); ++r) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
            VX_CK(cudaStreamSynchronize(ranks[static_cast<size_t>(r)].stream));
          }
          draft_q4_head_ready = true;
        } else {
          for (int r = head_beg(); r < head_end(); ++r) {
            VX_CK(cudaSetDevice(ranks[static_cast<size_t>(r)].dev));
            free_dev_mat(ranks[static_cast<size_t>(r)].draft_lm_head_q4);
          }
        }
      }
    }
  }

  all_resident = !any_offload && !remote_aux_active;
  mtp_all_resident = (mtp_mf != nullptr);
  for (int r = head_beg(); r < head_end() && mtp_all_resident; ++r) {
    const MoeLayerWeights& mm = ranks[static_cast<size_t>(r)].mtp.moe;
    if (!mm.is_all_resident()) mtp_all_resident = false;
  }
  const bool graph_want = (parse_m5_tristate_env("VX_M5_GRAPH", std::getenv("VX_M5_GRAPH")) != M5TriState::Off);
  const bool seg_graph_want = (parse_m5_tristate_env("VX_M5_SEG_GRAPHS", std::getenv("VX_M5_SEG_GRAPHS")) != M5TriState::Off);
  const bool stage1_graph_ok = !pp_multi && (s1_world() == 1 || ll8_enabled) && !(launch_blocking && (W > 1 || ep_aux));
  const bool head_graph_ok =
      !pp_multi ? stage1_graph_ok
                : (!stages.empty() && (stages.back()->s_world == 1 || stages.back()->ll8_enabled) &&
                   !(launch_blocking && stages.back()->s_world > 1));
  graphs_enabled = graph_want && all_resident && !trace_on && !prof_on && !vx_profile_on && !cfg.exact_mode && stage1_graph_ok;
  mtp_graphs_enabled =
      graph_want && mtp_all_resident && !trace_on && !prof_on && !cfg.exact_mode && head_graph_ok;
  pp_stage_graphs_enabled =
      pp_multi && graph_want && !trace_on && !prof_on && !vx_profile_on && !cfg.exact_mode && !launch_blocking;
  const bool seg_s3_want =
      any_offload && cpu_moe_enabled && !remote_aux_active &&
      (parse_m5_tristate_env("VX_M5_SEG_S3", std::getenv("VX_M5_SEG_S3")) != M5TriState::Off);
  seg_s3_enabled =
      graph_want && seg_graph_want && seg_s3_want &&
      !pp_hybrid && !trace_on && !prof_on && !vx_profile_on && !det_mode() && stage1_graph_ok;
  seg_graphs_enabled =
      seg_s3_enabled ||
      (graph_want && seg_graph_want && remote_all_vram_2server && remote_aux_active && !pp_hybrid &&
       !trace_on && !prof_on && !vx_profile_on && !det_mode() && stage1_graph_ok);
  if (prof_on) {
    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(prof_rank())].dev));
    VX_CK(cudaEventCreate(&prof_e0));
    VX_CK(cudaEventCreate(&prof_e1));
  }
  if (!pp_multi && vx_profile_on) {
    vxp_init();
  }
  if (pp_multi) {
    start_pp_workers();
  }

  slots.resize(static_cast<size_t>(cfg.max_requests));

  // Populate EngineInfo
  st.load_s = ms_since(t_load0) * 1e-3;
  info.n_vocab = V;
  info.n_layer = hp.n_layer;
  info.n_embd = D;
  info.max_requests = cfg.max_requests;
  info.max_context = cfg.max_context;
  info.max_rows = cfg.max_rows;
  info.prefill_chunk = cfg.prefill_chunk;
  info.world_size = W;
  info.has_mtp = (mtp_mf != nullptr) || remote_pp_has_mtp;
  info.mtp_graphs = mtp_graphs_enabled || remote_pp_mtp_graphs;
  info.mtp_depth = info.has_mtp
                       ? (remote_pp_has_mtp ? pp_assign_bg.ack.mtp_depth : std::clamp(cfg.draft_depth, 0, 15))
                       : 0;
  info.mtp_max_adaptive_depth =
      info.has_mtp
          ? (remote_pp_has_mtp ? pp_assign_bg.ack.mtp_max_adaptive_depth
                               : (adaptive_mtp_on ? std::max(info.mtp_depth, kM5AdaptiveMtpMaxDepth) : info.mtp_depth))
          : 0;
  info.has_dflash2 = d2_active;
  info.has_dflash2_tap_dump = d2_tap_dump;
  info.is_dmtp = d2_active && info.has_mtp && dflash2_sess && spec::dflash2::is_dmtp(dflash2_sess);
  int d2_blk = info.is_dmtp ? 8 : 16;
  if (const char* bs = std::getenv("VX_DFLASH2_BLOCK"); bs && *bs) {
    d2_blk = std::clamp(std::atoi(bs), 2, 16);
  }
  info.dflash2_block = d2_active ? d2_blk : 0;
  info.drafter_path = d2_active
                          ? (platform::env_utf8("VX_DFLASH2_MODEL").value_or(resolved_mtp))
                          : resolved_mtp;
  info.offloading = any_offload;
  info.tp_ep = (W > 1);
  info.p2p_nvlink = p2p_nvlink;
  info.has_remote_pp = remote_pp_active;
  const uint64_t total_vram_res_all = total_res_bytes_all + remote_res_bytes_all;
  info.expert_residency = total_exp_bytes_all > 0
                              ? static_cast<double>(total_vram_res_all) / static_cast<double>(total_exp_bytes_all)
                              : 1.0;
  if (dflash2_sess) {
    spec::dflash2::set_offload_coverage(dflash2_sess, info.expert_residency);
  }
  info.kv_mode = cfg.kv_mode;
  const uint64_t idx_eb = kv_is_f32() ? 4ULL : 2ULL;
  const uint64_t mqa_layers_tot = static_cast<uint64_t>(n_mqa + (info.has_mtp ? 1 : 0));
  const uint64_t per_layer_kv_tok =
      kv_k_span_bytes(kv_mode, 256ULL) + kv_k_scale_span_bytes(kv_mode, 256ULL) +
      kv_v_span_bytes(kv_mode, 256ULL) + kv_v_scale_span_bytes(kv_mode, 256ULL) +
      128ULL * idx_eb;
  info.kv_bytes_per_token = mqa_layers_tot * per_layer_kv_tok;
  info.kv_vram_bytes = 0ULL;
  info.kv_ram_bytes = 0ULL;
  info.kv_vram_pages = 0;
  info.kv_ram_pages = 0;
  info.kv_paged = false;
  info.kv_idx_in_vram = true;
  uint64_t rep_kv_vram_b = 0ULL;
  uint64_t rep_kv_ram_b = 0ULL;
  int n_paged_kv_ranks = 0;
  for (int r = 0; r < W; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    info.kv_vram_bytes += Rk.kv_vram_bytes;
    info.kv_ram_bytes += Rk.kv_ram_bytes;
    if (Rk.kv_pool.enabled) {
      info.kv_paged = true;
      if (!Rk.kv_pool.idx_in_vram) info.kv_idx_in_vram = false;
      if (n_paged_kv_ranks == 0) {
        info.kv_vram_pages = Rk.kv_pool.usable_vram_pages;
        info.kv_ram_pages = Rk.kv_pool.usable_ram_pages;
        rep_kv_vram_b = Rk.kv_vram_bytes;
        rep_kv_ram_b = Rk.kv_ram_bytes;
      } else {
        info.kv_vram_pages = std::min(info.kv_vram_pages, Rk.kv_pool.usable_vram_pages);
        info.kv_ram_pages = std::min(info.kv_ram_pages, Rk.kv_pool.usable_ram_pages);
      }
      ++n_paged_kv_ranks;
    }
  }
  info.snapshot_bytes = static_cast<uint64_t>(n_gdp) *
                        (static_cast<uint64_t>(H_gdp) * 64ULL * 128ULL + 3ULL * static_cast<uint64_t>(H_gdp) * 704ULL) *
                        sizeof(float);

  std::string devs_s;
  for (int i = 0; i < W; ++i) {
    if (i) devs_s += ",";
    devs_s += std::to_string(ranks[static_cast<size_t>(i)].dev);
  }
  const char* fused_mtp_tag = can_fused_mtp_verify()
                                  ? "on"
                                  : (can_fused_mtp_draft()
                                         ? "draft"
                                         : (remote_pp_has_mtp ? (remote_pp_mtp_graphs ? "remote-draft" : "remote") : "off"));
  const std::string draft_tag = info.is_dmtp
                                    ? std::format("dmtp(B={}+mtp={})", info.dflash2_block, info.mtp_depth)
                                    : (d2_active
                                           ? std::format("dflash2(B={}{})", info.dflash2_block,
                                                         info.has_mtp ? std::format("+mtp={}", info.mtp_depth) : "")
                                           : (info.has_mtp
                                                  ? ((info.mtp_max_adaptive_depth > info.mtp_depth)
                                                         ? std::format("depth={}..{}(adaptive,fused={})",
                                                                       info.mtp_depth, info.mtp_max_adaptive_depth,
                                                                       fused_mtp_tag)
                                                         : std::format("depth={}(fused={})", info.mtp_depth,
                                                                       fused_mtp_tag))
                                                  : std::string("off")));
  const char* ll8_sfx = (ll8_pack_mode == 4)
                            ? ((p2p_nvlink && s1_world() == 4) ? "-ll128-bf16" : "-bf16")
                            : ((ll8_pack_mode == 3)
                                   ? "-bf16"
                                   : ((ll8_pack_mode == 2) ? "-q16" : (ll8_pack_mode == 1 ? "-f16" : "")));
  const char* ll8_hier_sfx = (!ll8_is_host && ll8_peers.n_bridge > 0) ? "-hier" : "";
  const std::string ll8_tag = ll8_enabled
                                  ? std::format("{}{}{}", ll8_is_host ? "host" : (p2p_nvlink ? "nvlink" : "p2p"),
                                                ll8_hier_sfx, ll8_sfx)
                                  : std::string("off");
  std::string pp_tag;
  if (pp_multi) {
    std::string st_desc;
    const auto& disp_st = !pp_full_plan_stages.empty() ? pp_full_plan_stages : std::vector<M5PpStageSpec>{};
    if (!disp_st.empty()) {
      for (size_t i = 0; i < disp_st.size(); ++i) {
        if (i) st_desc += (disp_st[i].node_id != disp_st[i - 1].node_id) ? " || " : " -> ";
        const auto& s = disp_st[i];
        st_desc += std::format("S{}(N{}:TP{}{},L{}-{})", i, s.node_id, s.gpu_ids.size(),
                               s.has_nvlink ? "nv" : (s.gpu_ids.size() > 1 ? (s.has_p2p ? "p2p" : "host") : ""),
                               s.layer_beg, s.layer_end - 1);
      }
    } else {
      for (size_t i = 0; i < stages.size(); ++i) {
        if (i) st_desc += " -> ";
        const auto& s = *stages[i];
        st_desc += std::format("S{}(TP{}{},L{}-{})", i, s.s_world,
                               s.p2p_nvlink ? "nv" : (s.s_world > 1 ? (s.p2p_all ? "p2p" : "host") : ""),
                               s.layer_beg, s.layer_end - 1);
      }
    }
    if (remote_pp_active && pp_client) {
      pp_tag = std::format(", pp_multi=[{}], mb={}, peer={}({}, {} GPUs, wire={})",
                           st_desc, pp_mb_cap, pp_client->peer_label(), pp_client->transport_name(),
                           pp_remote_gpus, (!det_mode() && !pp_force_fp32_wire) ? "fp16" : "fp32");
    } else if (is_remote_tail) {
      pp_tag = std::format(", pp_tail=[{}], mb={}", st_desc, pp_mb_cap);
    } else {
      pp_tag = std::format(", pp_multi=[{}], mb={}", st_desc, pp_mb_cap);
    }
  } else if (pp_hybrid) {
    pp_tag = std::format(", pp=1+{}(split={},mc={},handoff={})",
                         s1_world(), pp_split, pp_prefill_chunk, pp_p2p_handoff ? "p2p" : "pinned");
  } else if (ep_aux) {
    int p2p_cnt = 0;
    for (int ar = ep_aux_beg(); ar < ep_aux_end(); ++ar) {
      if (ranks[static_cast<size_t>(ar)].ep_aux_p2p) ++p2p_cnt;
    }
    const std::string p2p_s = (p2p_cnt == 0)
                                  ? std::string("host")
                                  : ((ep_aux_count == 1) ? std::string("1")
                                                         : std::format("{}/{}", p2p_cnt, ep_aux_count));
    pp_tag = std::format(", ep_aux={}+{}(aux_exps={},p2p={})",
                         s1_world(), ep_aux_count, ep_aux_exps, p2p_s);
  }
  std::string s3_tag;
  if (any_offload) {
    if (cpu_moe) {
      std::string ns;
      const auto& nn = cpu_moe->numa_nodes();
      for (size_t i = 0; i < nn.size(); ++i) {
        if (i) ns += ",";
        ns += std::to_string(nn[i]);
      }
      const int auto_pf_base = (s1_world() <= 1) ? 74 : ((cpu_moe->num_threads() >= 48) ? 80 : 60);
      const int banner_pf_pct = prefill_cpu_pct_explicit
                                    ? prefill_cpu_pct
                                    : static_cast<int>(std::lround(
                                          static_cast<double>(auto_pf_base) *
                                          std::clamp(static_cast<double>(cpu_moe->num_threads()) / 60.0, 0.25, 1.0)));
      const bool la_active = sc_lookahead_enabled && !det_mode() && !trace_on && !prof_on;
      s3_tag = std::format(", s3_cpu={}t(numa=[{}],i8={},pf={}%,la={}), cache={}, mtp_res={}",
                           cpu_moe->num_threads(), ns, (cpu_moe_i8 && !cfg.exact_mode) ? 1 : 0, banner_pf_pct,
                           la_active ? "on" : "off",
                           (dynamic_cache_enabled && !det_mode()) ? "lfu+lru" : "static",
                           mtp_all_resident ? (mtp_graphs_enabled ? "100%+graph" : "100%") : "offload");
    } else {
      s3_tag = std::format(", s3_cpu=off, cache={}, mtp_res={}",
                           (dynamic_cache_enabled && !det_mode()) ? "lfu+lru" : "static",
                           mtp_all_resident ? (mtp_graphs_enabled ? "100%+graph" : "100%") : "offload");
    }
  }
  const std::string lora_tag =
      lora_set.empty() ? std::string() : std::format(", lora={}", lora_set.adapters().size());
  std::string ra_tag;
  if (remote_aux_active && remote_aux) {
    const bool la_active = sc_lookahead_enabled && !det_mode() && !trace_on && !prof_on;
    const double ra_pct = total_exp_bytes_all > 0
                              ? 100.0 * static_cast<double>(remote_res_bytes_all) / static_cast<double>(total_exp_bytes_all)
                              : 0.0;
    ra_tag = std::format(", remote_aux={}({}, {} GPUs, {:.2f} GB / {:.1f}%, {}, la={}, mtp_res={})",
                         remote_aux->peer_label(), remote_aux->transport_name(), remote_aux->caps().n_gpus,
                         static_cast<double>(remote_res_bytes_all) / 1e9, ra_pct,
                         remote_all_vram_2server ? "100% 2-server all-VRAM" : "hybrid+S3",
                         la_active ? "on" : "off",
                         mtp_all_resident ? (mtp_graphs_enabled ? "100%+graph" : "100%") : "offload");
  }
  std::string pf_f16_tag;
  if (!det_mode() && vtq_prefill_f16) {
    int pf_f16_ok = 0;
    for (int r = 0; r < W; ++r) {
      RankCtx& Rk = ranks[static_cast<size_t>(r)];
      const bool need_h_rot = !Rk.all_local_moe_nm || any_offload || remote_aux_active;
      if (ensure_vtq_f16_scratch(Rk, need_h_rot)) ++pf_f16_ok;
    }
    pf_f16_tag = std::format(", pf_f16={}/{}", pf_f16_ok, W);
  }
  const std::string wdn_tag = trunk_w_dn_neuron_major ? ", w_dn=vtq-nm" : "";
  info.load_report = std::format(
      "mistral5: loaded {} layers ({} GDP + {} MQA/DSA, {} MoE + {} Dense + {} None) on {} GPU(s) [{}] "
      "(p2p={}, ll8={}, graph={}, kv={}, exact={}, experts={:.1f}% VRAM [{:.2f}/{:.2f} GB], mtp={}{}{}{}{}{}{}) in {:.2f} s\n",
      hp.n_layer, n_gdp, n_mqa, n_moe, hp.n_dense_ffn_layer, hp.n_mixer_only_layer,
      W, devs_s, p2p_nvlink ? "nvlink" : (p2p_all ? "pcie" : (W > 1 ? "host" : "single")),
      ll8_tag,
      graphs_enabled ? "on"
                     : (pp_stage_graphs_enabled
                            ? ((mtp_graphs_enabled || remote_pp_mtp_graphs) ? "pp-stage+mtp" : "pp-stage")
                            : (seg_s3_enabled ? (mtp_graphs_enabled ? "seg-s3+mtp" : "seg-s3")
                                              : (seg_graphs_enabled ? (mtp_graphs_enabled ? "seg-2srv+mtp" : "seg-2srv")
                                                                    : (mtp_graphs_enabled ? "mtp-only" : "off")))),
      kv_mode_name(cfg.kv_mode), cfg.exact_mode ? "on" : "off",
      100.0 * info.expert_residency,
      static_cast<double>(total_vram_res_all) / 1e9,
      static_cast<double>(total_exp_bytes_all) / 1e9,
      draft_tag,
      wdn_tag,
      pf_f16_tag,
      pp_tag,
      ra_tag,
      s3_tag,
      lora_tag,
      st.load_s);
  if (info.kv_paged) {
    const char* kv_tag = (info.kv_vram_pages == 0 && info.kv_ram_pages > 0)
                             ? "[KV-RAM]"
                             : ((info.kv_ram_pages > 0) ? "[KV-HYBRID]" : "[KV-PAGED]");
    const char* idx_tier_s = info.kv_idx_in_vram
                                 ? "VRAM"
                                 : ((info.kv_vram_pages == 0) ? "RAM" : "hybrid");
    const double dsa_cap_mib =
        static_cast<double>(dsa_score_rows(std::max(cfg.max_rows, cfg.prefill_chunk)) *
                            static_cast<size_t>(cfg.max_context) * sizeof(float)) /
        (1024.0 * 1024.0);
    info.load_report += std::format(
        "mistral5: {} vram_pages={} ({} tok, {:.1f} MiB/rank), ram_pages={} ({} tok, {:.1f} MiB/rank), "
        "idx_tier={}, d_idx_scores_cap={:.1f} MiB (slice={})\n",
        kv_tag,
        info.kv_vram_pages, static_cast<int64_t>(info.kv_vram_pages) * kern::kM5KvPage,
        static_cast<double>(rep_kv_vram_b) / (1024.0 * 1024.0),
        info.kv_ram_pages, static_cast<int64_t>(info.kv_ram_pages) * kern::kM5KvPage,
        static_cast<double>(rep_kv_ram_b) / (1024.0 * 1024.0),
        idx_tier_s, dsa_cap_mib, dsa_slice_rows());
  }
}


void Mistral5Engine::Impl::invalidate_graph_cache() {
  if (graph_cache.empty() && seg_graph_cache.empty()) return;
  int saved_dev = -1;
  const bool has_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
  for (size_t r = 0; r < ranks.size(); ++r) {
    if (ranks[r].dev_initialized) {
      (void)cudaSetDevice(ranks[r].dev);
      if (ranks[r].stream) (void)cudaStreamSynchronize(ranks[r].stream);
      if (ranks[r].route_stream) (void)cudaStreamSynchronize(ranks[r].route_stream);
      if (ranks[r].shared_stream) (void)cudaStreamSynchronize(ranks[r].shared_stream);
    }
  }
  for (auto& [k, e] : graph_cache) {
    (void)k;
    for (size_t r = 0; r < ranks.size() && r < static_cast<size_t>(kMaxWorld); ++r) {
      if (e.exec[r]) {
        if (ranks[r].dev_initialized) (void)cudaSetDevice(ranks[r].dev);
        cudaGraphExecDestroy(e.exec[r]);
        e.exec[r] = nullptr;
      }
    }
  }
  graph_cache.clear();
  auto destroy_exec_on = [&](size_t r, cudaGraphExec_t& ex) {
    if (ex) {
      if (r < ranks.size() && ranks[r].dev_initialized) (void)cudaSetDevice(ranks[r].dev);
      cudaGraphExecDestroy(ex);
      ex = nullptr;
    }
  };
  for (auto& [k, e] : seg_graph_cache) {
    (void)k;
    for (size_t r = 0; r < ranks.size() && r < static_cast<size_t>(kMaxWorld); ++r) {
      destroy_exec_on(r, e.init[r]);
    }
    for (auto& seg : e.moe_segs) {
      destroy_exec_on(0, seg.route_rl);
      for (size_t r = 0; r < ranks.size() && r < static_cast<size_t>(kMaxWorld); ++r) {
        destroy_exec_on(r, seg.route[r]);
        destroy_exec_on(r, seg.mix[r]);
        destroy_exec_on(r, seg.moe_local[r]);
        destroy_exec_on(r, seg.mix_moe[r]);
        destroy_exec_on(r, seg.post[r]);
      }
    }
  }
  seg_graph_cache.clear();
  warmup_h2d_inflight = false;
  if (has_saved) (void)cudaSetDevice(saved_dev);
}


Mistral5Engine::Impl::~Impl() {
  stop_pp_workers();
  if (vx_profile_on) {
    vxp_flush_all();
    vxp_destroy();
  }
  invalidate_graph_cache();
  bool tap_safe_free = true;
  if (dflash2_sess) {
    tap_safe_free = spec::dflash2::destroy_session(dflash2_sess);
    dflash2_sess = nullptr;
  }
  if (d_dflash2_tap_buf && tap_safe_free && !ranks.empty() && ranks[0].dev_initialized) {
    spec::dflash2::free_tap_buffer(ranks[0].dev, d_dflash2_tap_buf);
    d_dflash2_tap_buf = nullptr;
  }
  if (prof_e0 || prof_e1) {
    const int pr = prof_rank();
    if (static_cast<size_t>(pr) < ranks.size() && ranks[static_cast<size_t>(pr)].dev_initialized) {
      (void)cudaSetDevice(ranks[static_cast<size_t>(pr)].dev);
    }
    if (prof_e0) {
      cudaEventDestroy(prof_e0);
      prof_e0 = nullptr;
    }
    if (prof_e1) {
      cudaEventDestroy(prof_e1);
      prof_e1 = nullptr;
    }
  }
  if (cache_stats_on && (s3_cache_hits + s3_cache_misses) > 0) {
    const double tot = static_cast<double>(s3_cache_hits + s3_cache_misses);
    std::fprintf(stderr,
                 "[m5-s3-cache] hits=%llu misses=%llu hit_rate=%.2f%% promos=%llu\n",
                 static_cast<unsigned long long>(s3_cache_hits),
                 static_cast<unsigned long long>(s3_cache_misses),
                 100.0 * static_cast<double>(s3_cache_hits) / tot,
                 static_cast<unsigned long long>(s3_cache_promos));
  }
  stop_promo_worker();
  s3_cpu_runner.shutdown();
  s3_copy_pool.shutdown();
  if (remote_aux) {
    if (prof_s3_on && remote_aux->stats().exec_calls > 0) {
      const auto& rs = remote_aux->stats();
      std::fprintf(stderr,
                   "[m5-remote-aux %s] exec_calls=%llu cells=%llu tx=%.2f MB rx=%.2f MB avg_wait=%.3f ms\n",
                   remote_aux->peer_label().c_str(),
                   static_cast<unsigned long long>(rs.exec_calls),
                   static_cast<unsigned long long>(rs.exec_cells),
                   static_cast<double>(rs.tx_bytes) / 1e6,
                   static_cast<double>(rs.rx_bytes) / 1e6,
                   rs.total_wait_ms / static_cast<double>(rs.exec_calls));
    }
    remote_aux->shutdown();
    remote_aux.reset();
  }
  if (prof_s3_on && s3_prof.calls > 0) {
    const double n = static_cast<double>(s3_prof.calls);
    std::fprintf(stderr,
                 "[m5-s3-prof calls=%llu] per_layer_ms: d2h=%.3f hits_enq=%.3f cpu=%.3f stage_copy=%.3f ar=%.3f promo=%.3f (tot=%.3f ms/layer)\n",
                 static_cast<unsigned long long>(s3_prof.calls),
                 s3_prof.d2h_ms / n, s3_prof.hits_enq_ms / n, s3_prof.cpu_ms / n,
                 s3_prof.stage_copy_ms / n, s3_prof.ar_ms / n, s3_prof.promo_ms / n,
                 (s3_prof.d2h_ms + s3_prof.hits_enq_ms + s3_prof.cpu_ms + s3_prof.stage_copy_ms + s3_prof.ar_ms + s3_prof.promo_ms) / n);
  }
  for (auto& Rk : ranks) {
    if (Rk.dev_initialized) {
      (void)cudaSetDevice(Rk.dev);
      (void)cudaDeviceSynchronize();
    }
  }
  // Free owner-device ep_aux resources on their exact owning CUDA devices before per-rank teardown.
  for (auto& Rk : ranks) {
    if (Rk.is_ep_aux && Rk.ep_owner_dev >= 0) {
      (void)cudaSetDevice(Rk.ep_owner_dev);
      if (Rk.owns_ep_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_ring));
      else Rk.d_ep_out_ring = nullptr;
      free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_f32));
      free_dev(reinterpret_cast<void*&>(Rk.d_ep_out_f16));
      if (Rk.ep_owner_in_done) { cudaEventDestroy(Rk.ep_owner_in_done); Rk.ep_owner_in_done = nullptr; }
      if (Rk.ep_owner_in_done2) { cudaEventDestroy(Rk.ep_owner_in_done2); Rk.ep_owner_in_done2 = nullptr; }
      if (Rk.ep_owner_out_done) { cudaEventDestroy(Rk.ep_owner_out_done); Rk.ep_owner_out_done = nullptr; }
    }
  }
  for (auto& Rk : ranks) destroy_rank(Rk);
  free_pp_multi_resources();
  if (pp_client) {
    pp_client->shutdown();
    pp_client.reset();
  }
  cpu_moe.reset();
  if (h_ll8_ring) {
    cudaFreeHost(h_ll8_ring);
    h_ll8_ring = nullptr;
  }
  if (h_emb_pinned) {
    cudaFreeHost(h_emb_pinned);
    h_emb_pinned = nullptr;
  }
  if (h_emb_pinned_s1) {
    cudaFreeHost(h_emb_pinned_s1);
    h_emb_pinned_s1 = nullptr;
  }
  for (int p = 0; p < 2; ++p) {
    if (h_pp_streams[p]) { cudaFreeHost(h_pp_streams[p]); h_pp_streams[p] = nullptr; }
    if (h_pp_sids[p]) { cudaFreeHost(h_pp_sids[p]); h_pp_sids[p] = nullptr; }
    if (h_pp_pids[p]) { cudaFreeHost(h_pp_pids[p]); h_pp_pids[p] = nullptr; }
    if (h_pp_ch[p]) { cudaFreeHost(h_pp_ch[p]); h_pp_ch[p] = nullptr; }
  }
  if (h_warmup_emb_pinned) {
    cudaFreeHost(h_warmup_emb_pinned);
    h_warmup_emb_pinned = nullptr;
  }
  if (h_warmup_meta_pinned) {
    cudaFreeHost(h_warmup_meta_pinned);
    h_warmup_meta_pinned = nullptr;
  }
  if (h_mtp_pos_pinned) {
    cudaFreeHost(h_mtp_pos_pinned);
    h_mtp_pos_pinned = nullptr;
  }
  if (h_mtp_root_tok_pinned) {
    cudaFreeHost(h_mtp_root_tok_pinned);
    h_mtp_root_tok_pinned = nullptr;
  }
  if (h_tok_embd_pinned) {
    cudaFreeHost(h_tok_embd_pinned);
    h_tok_embd_pinned = nullptr;
  }
  if (h_meta_pinned) {
    cudaFreeHost(h_meta_pinned);
    h_meta_pinned = nullptr;
  }
  if (h_mask_pinned) {
    cudaFreeHost(h_mask_pinned);
    h_mask_pinned = nullptr;
  }
  if (h_pen_pinned) {
    cudaFreeHost(h_pen_pinned);
    h_pen_pinned = nullptr;
  }
  if (h_topk_inv_t_pinned) {
    cudaFreeHost(h_topk_inv_t_pinned);
    h_topk_inv_t_pinned = nullptr;
  }
  (void)cudaGetLastError();
}


void Mistral5Engine::Impl::destroy_rank(RankCtx& Rk) {
  if (!Rk.dev_initialized) return;
  (void)cudaSetDevice(Rk.dev);
  (void)cudaDeviceSynchronize();
  kern::cublas_destroy(Rk.route_cublas);
  kern::cublas_destroy(Rk.cublas);

  auto free_mqa = [&](MqaLayerWeights& m) {
    free_dev(reinterpret_cast<void*&>(m.attn_norm));
    free_dev_mat(m.qkv_w);
    free_dev_mat(m.attn_q);
    free_dev_mat(m.attn_k);
    free_dev_mat(m.attn_v);
    free_dev_mat(m.attn_output);
    free_dev_mat(m.idx_q_b);
    free_dev_mat(m.idx_k);
    free_dev_mat(m.idx_proj);
    free_dev(reinterpret_cast<void*&>(m.idx_q_norm_w));
    free_dev(reinterpret_cast<void*&>(m.idx_q_norm_b));
    free_dev(reinterpret_cast<void*&>(m.idx_k_norm_w));
    free_dev(reinterpret_cast<void*&>(m.idx_k_norm_b));
    m.qkv_fused = false;
    m.qkv_idx_fused = false;
  };
  auto free_moe = [&](MoeLayerWeights& m) {
    free_dev(reinterpret_cast<void*&>(m.ffn_norm));
    free_dev(reinterpret_cast<void*&>(m.sc_norm));
    free_dev_mat(m.gate_inp);
    free_dev(reinterpret_cast<void*&>(m.exp_bias));
    free_dev_mat(m.routed_down);
    free_dev(reinterpret_cast<void*&>(m.routed_norm));
    free_dev_mat(m.routed_up);
    free_dev_mat(m.sh_up);
    free_dev_mat(m.sh_down);
    free_dev(reinterpret_cast<void*&>(m.d_up_slab));
    free_dev(reinterpret_cast<void*&>(m.d_down_slab));
    free_dev(reinterpret_cast<void*&>(m.d_dyn_up_slab));
    free_dev(reinterpret_cast<void*&>(m.d_dyn_dn_slab));
    free_dev(reinterpret_cast<void*&>(m.d_exp_ff_loc));
    free_dev(reinterpret_cast<void*&>(m.d_vram_up_off));
    free_dev(reinterpret_cast<void*&>(m.d_vram_dn_off));
    free_dev(reinterpret_cast<void*&>(m.d_static_up_ptr));
    free_dev(reinterpret_cast<void*&>(m.d_static_dn_ptr));
    if (m.h_up_raw) {
      M5CpuMoePool::free_numa_interleaved(m.h_up_raw, m.h_up_raw_bytes);
      m.h_up_raw = nullptr;
      m.h_up_raw_bytes = 0;
    }
    if (m.h_down_raw) {
      M5CpuMoePool::free_numa_interleaved(m.h_down_raw, m.h_down_raw_bytes);
      m.h_down_raw = nullptr;
      m.h_down_raw_bytes = 0;
    }
    m.exp_ff_all.clear();
    m.gguf_up_off.clear();
    m.gguf_dn_off.clear();
    m.exp_prior_pop.clear();
    m.h_up_off.clear();
    m.h_dn_off.clear();
    m.static_up_off.clear();
    m.static_dn_off.clear();
    m.dyn_classes.clear();
    m.exp_dyn_class.clear();
    m.vram_slot.clear();
    m.slot_exp.clear();
    m.exp_hits.clear();
    m.exp_last_used.clear();
    m.exp_numa.clear();
    m.remote_exp.clear();
    m.has_remote = false;
    m.cache_tick = 0;
    m.is_ragged = false;
    m.all_live_resident = false;
  };

  for (auto& lw : Rk.layers) {
    free_dev(reinterpret_cast<void*&>(lw.gdp.attn_norm));
    free_dev_mat(lw.gdp.qkv_w);
    free_dev_mat(lw.gdp.attn_q);
    free_dev_mat(lw.gdp.attn_k);
    free_dev_mat(lw.gdp.attn_v);
    free_dev_mat(lw.gdp.attn_gate);
    free_dev_mat(lw.gdp.ssm_out);
    free_dev_mat(lw.gdp.ab_w);
    free_dev_mat(lw.gdp.ssm_alpha);
    free_dev_mat(lw.gdp.ssm_beta);
    free_dev(reinterpret_cast<void*&>(lw.gdp.conv_w));
    free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_a));
    free_dev(reinterpret_cast<void*&>(lw.gdp.dt_bias));
    free_dev(reinterpret_cast<void*&>(lw.gdp.ssm_norm));
    free_mqa(lw.mqa);
    free_dev(reinterpret_cast<void*&>(lw.dense.ffn_norm));
    free_dev_mat(lw.dense.ffn_up);
    free_dev_mat(lw.dense.ffn_down);
    free_moe(lw.moe);
  }
  free_dev(reinterpret_cast<void*&>(Rk.output_norm));
  free_dev_mat(Rk.lm_head);
  free_dev_mat(Rk.draft_lm_head_q4);
  free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_e));
  free_dev(reinterpret_cast<void*&>(Rk.mtp.norm_h));
  free_dev_mat(Rk.mtp.proj);
  free_mqa(Rk.mtp.mqa);
  free_moe(Rk.mtp.moe);
  free_dev(reinterpret_cast<void*&>(Rk.mtp.final_norm));
  Rk.mtp.loaded = false;

  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S));
  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv));
  free_dev(Rk.d_kv_k);
  free_dev(Rk.d_kv_v);
  free_dev(reinterpret_cast<void*&>(Rk.d_kv_k_scale));
  free_dev(reinterpret_cast<void*&>(Rk.d_kv_v_scale));
  free_dev(Rk.d_idx_k);
  free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_final));
  free_dev(reinterpret_cast<void*&>(Rk.d_slot_h_mtp));
  free_dev(Rk.d_mtp_kv_k);
  free_dev(Rk.d_mtp_kv_v);
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_kv_k_scale));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_kv_v_scale));
  free_dev(Rk.d_mtp_idx_k);
  auto free_host_mapped = [](void*& hp) {
    if (hp) {
      (void)cudaFreeHost(hp);
      hp = nullptr;
    }
  };
  free_host_mapped(Rk.h_kv_k_ram);
  free_host_mapped(Rk.h_kv_v_ram);
  free_host_mapped(reinterpret_cast<void*&>(Rk.h_kv_k_scale_ram));
  free_host_mapped(reinterpret_cast<void*&>(Rk.h_kv_v_scale_ram));
  free_host_mapped(Rk.h_idx_k_ram);
  Rk.d_kv_k_ram = nullptr;
  Rk.d_kv_v_ram = nullptr;
  Rk.d_kv_k_scale_ram = nullptr;
  Rk.d_kv_v_scale_ram = nullptr;
  Rk.d_idx_k_ram = nullptr;
  free_host_mapped(Rk.h_mtp_kv_k_ram);
  free_host_mapped(Rk.h_mtp_kv_v_ram);
  free_host_mapped(reinterpret_cast<void*&>(Rk.h_mtp_kv_k_scale_ram));
  free_host_mapped(reinterpret_cast<void*&>(Rk.h_mtp_kv_v_scale_ram));
  free_host_mapped(Rk.h_mtp_idx_k_ram);
  Rk.d_mtp_kv_k_ram = nullptr;
  Rk.d_mtp_kv_v_ram = nullptr;
  Rk.d_mtp_kv_k_scale_ram = nullptr;
  Rk.d_mtp_kv_v_scale_ram = nullptr;
  Rk.d_mtp_idx_k_ram = nullptr;
  free_dev(reinterpret_cast<void*&>(Rk.kv_pool.d_bt));
  if (Rk.kv_pool.h_bt) {
    (void)cudaFreeHost(Rk.kv_pool.h_bt);
    Rk.kv_pool.h_bt = nullptr;
  }
  Rk.kv_pool.enabled = false;
  Rk.kv_vram_bytes = 0ULL;
  Rk.kv_ram_bytes = 0ULL;
  for (auto& slot_binds : Rk.lora_slots) {
    for (auto& b : slot_binds) {
      void* pa = const_cast<float*>(b.a);
      void* pb = const_cast<float*>(b.b);
      free_dev(pa);
      free_dev(pb);
      b.a = nullptr;
      b.b = nullptr;
    }
  }
  Rk.lora_slots.clear();
  free_dev(reinterpret_cast<void*&>(Rk.d_lora_scales));
  free_dev(reinterpret_cast<void*&>(Rk.d_lora_tmp));
  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_S_ver));
  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_conv_ver));
  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_qkv_ver));
  free_dev(reinterpret_cast<void*&>(Rk.d_h_final_ver));

  free_dev(reinterpret_cast<void*&>(Rk.d_emb));
  free_dev(reinterpret_cast<void*&>(Rk.d_streams));
  free_dev(reinterpret_cast<void*&>(Rk.d_x_mix));
  free_dev(reinterpret_cast<void*&>(Rk.d_x_sc));
  free_dev(reinterpret_cast<void*&>(Rk.d_x_ffn));
  free_dev(reinterpret_cast<void*&>(Rk.d_qkv));
  free_dev(reinterpret_cast<void*&>(Rk.d_qkv_conv));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_gate));
  free_dev(reinterpret_cast<void*&>(Rk.d_a_buf));
  free_dev(reinterpret_cast<void*&>(Rk.d_b_buf));
  free_dev(reinterpret_cast<void*&>(Rk.d_u_gdp));
  free_dev(reinterpret_cast<void*&>(Rk.d_q_mqa));
  free_dev(reinterpret_cast<void*&>(Rk.d_k_mqa));
  free_dev(reinterpret_cast<void*&>(Rk.d_v_mqa));
  free_dev(reinterpret_cast<void*&>(Rk.d_attn_out));
  free_dev(reinterpret_cast<void*&>(Rk.d_k_idx_raw));
  free_dev(reinterpret_cast<void*&>(Rk.d_k_idx));
  free_dev(reinterpret_cast<void*&>(Rk.d_q_ln));
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_q));
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_w));
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores));
  Rk.idx_scores_cap = 0;
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
  Rk.idx_topk_cap = 0;
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores_graph));
  free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk_graph));
  free_dev(reinterpret_cast<void*&>(Rk.d_split_attn));
  free_dev(reinterpret_cast<void*&>(Rk.d_ff_h));
  free_dev(reinterpret_cast<void*&>(Rk.d_router_logits));
  free_dev(reinterpret_cast<void*&>(Rk.d_top_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_top_w));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_in));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_norm));
  free_dev(reinterpret_cast<void*&>(Rk.d_u_routed));
  free_dev(reinterpret_cast<void*&>(Rk.d_h_final));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_cat));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_x));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_res));
  free_dev(reinterpret_cast<void*&>(Rk.d_ar_buf));
  for (int p = 0; p < 2; ++p) {
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_f16[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_rs_f16[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_ar_f32[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_stage_up[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_stage_down[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_stage_raw_up[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_stage_raw_down[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_pp_streams[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_pp_out[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_pp_f16[p]));
    free_dev(reinterpret_cast<void*&>(Rk.d_pp_ovf[p]));
  }
  free_dev(reinterpret_cast<void*&>(Rk.d_promo_raw_up));
  free_dev(reinterpret_cast<void*&>(Rk.d_promo_raw_down));
  free_dev(reinterpret_cast<void*&>(Rk.d_cpu_z_out));
  free_dev(reinterpret_cast<void*&>(Rk.d_remote_z_out));
  free_dev(reinterpret_cast<void*&>(Rk.d_remote_z_out_f16));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_in_f16));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_in_f16_ovf));
  if (Rk.h_z_in_f16) { cudaFreeHost(Rk.h_z_in_f16); Rk.h_z_in_f16 = nullptr; }
  if (Rk.h_z_in_f16_ovf) { cudaFreeHost(Rk.h_z_in_f16_ovf); Rk.h_z_in_f16_ovf = nullptr; }
  Rk.promo_inflight = false;
  Rk.promo_moe = nullptr;
  Rk.promo_le = -1;
  Rk.promo_slot = -1;
  Rk.promo_cls = -1;
  free_dev(Rk.d_q8_x);
  free_dev(Rk.d_q8_x_route);
  free_dev(Rk.d_q8_x_shared);
  free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
  Rk.wy_ws_floats = 0;
  free_dev(reinterpret_cast<void*&>(Rk.d_z_xq));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f32));
  free_dev(reinterpret_cast<void*&>(Rk.d_z_rot_f16));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_h));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_hq));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_h_rot_f16));
  Rk.vtq_f16_z_tried = false;
  Rk.vtq_f16_tried = false;
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_out));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_up));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_ptrs_down));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_starts));
  free_dev(reinterpret_cast<void*&>(Rk.d_cold_starts));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_row));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_w));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_counts));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_ff_active));
  free_dev(reinterpret_cast<void*&>(Rk.d_exp_cell_nb));
  if (Rk.owns_ll8_ring) free_dev(reinterpret_cast<void*&>(Rk.d_ll8_ring));
  else Rk.d_ll8_ring = nullptr;
  Rk.owns_ll8_ring = false;
  free_dev(reinterpret_cast<void*&>(Rk.d_ll8_epoch));
  free_dev(reinterpret_cast<void*&>(Rk.d_row_bars));
  free_dev(reinterpret_cast<void*&>(Rk.d_gdp_norm_bar));
  if (Rk.owns_ep_ring) {
    free_dev(reinterpret_cast<void*&>(Rk.d_ep_in_ring));
  } else {
    Rk.d_ep_in_ring = nullptr;
  }
  Rk.d_ep_out_ring = nullptr;
  Rk.d_ep_in_ring_tx = nullptr;
  Rk.d_ep_out_ring_tx = nullptr;
  Rk.owns_ep_ring = false;
  free_dev(reinterpret_cast<void*&>(Rk.d_ep_epoch));
  Rk.d_ep_out_f32 = nullptr;
  Rk.d_ep_out_f16 = nullptr;
  if (Rk.h_ep_in_ring) { cudaFreeHost(Rk.h_ep_in_ring); Rk.h_ep_in_ring = nullptr; }
  if (Rk.h_ep_out_ring) { cudaFreeHost(Rk.h_ep_out_ring); Rk.h_ep_out_ring = nullptr; }
  if (Rk.h_ep_top_ids) { cudaFreeHost(Rk.h_ep_top_ids); Rk.h_ep_top_ids = nullptr; }
  if (Rk.h_ep_top_w) { cudaFreeHost(Rk.h_ep_top_w); Rk.h_ep_top_w = nullptr; }
  if (Rk.h_ep_z_in) { cudaFreeHost(Rk.h_ep_z_in); Rk.h_ep_z_in = nullptr; }
  if (Rk.h_ep_z_out) { cudaFreeHost(Rk.h_ep_z_out); Rk.h_ep_z_out = nullptr; }
  free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_val));
  free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_idx));
  free_dev(reinterpret_cast<void*&>(Rk.d_lm_blk_zsum));
  free_dev(reinterpret_cast<void*&>(Rk.d_slot_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_pos_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_chain_slots));
  free_dev(reinterpret_cast<void*&>(Rk.d_chain_offs));
  free_dev(reinterpret_cast<void*&>(Rk.d_chain_lens));
  free_dev(reinterpret_cast<void*&>(Rk.d_emb_ver));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_pos_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_root_tok));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_chain_toks));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_chain_probs));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_root_pos));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_seed));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_params));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_n));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_toks));
  free_dev(reinterpret_cast<void*&>(Rk.d_mtp_sampled_probs));
  Rk.d_tok_embd = nullptr;
  free_dev(reinterpret_cast<void*&>(Rk.d_logits));
  free_dev(reinterpret_cast<void*&>(Rk.d_argmax_val));
  free_dev(reinterpret_cast<void*&>(Rk.d_argmax_idx));
  free_dev(reinterpret_cast<void*&>(Rk.d_argmax_zsum));
  free_dev(reinterpret_cast<void*&>(Rk.d_mask_words));
  free_dev(reinterpret_cast<void*&>(Rk.d_pen_desc));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_vals));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_cnt));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_inv_t));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_stats));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_part_vals));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_part_ids));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_part_cnt));
  free_dev(reinterpret_cast<void*&>(Rk.d_topk_part_stats));
  free_dev(reinterpret_cast<void*&>(Rk.d_trace7));

  if (Rk.h_top_ids) { cudaFreeHost(Rk.h_top_ids); Rk.h_top_ids = nullptr; }
  if (Rk.h_top_w) { cudaFreeHost(Rk.h_top_w); Rk.h_top_w = nullptr; }
  if (Rk.h_ar_buf) { cudaFreeHost(Rk.h_ar_buf); Rk.h_ar_buf = nullptr; }
  if (Rk.h_argmax_val) { cudaFreeHost(Rk.h_argmax_val); Rk.h_argmax_val = nullptr; }
  if (Rk.h_argmax_idx) { cudaFreeHost(Rk.h_argmax_idx); Rk.h_argmax_idx = nullptr; }
  if (Rk.h_argmax_zsum) { cudaFreeHost(Rk.h_argmax_zsum); Rk.h_argmax_zsum = nullptr; }
  if (Rk.h_mtp_chain_toks) { cudaFreeHost(Rk.h_mtp_chain_toks); Rk.h_mtp_chain_toks = nullptr; }
  if (Rk.h_mtp_chain_probs) { cudaFreeHost(Rk.h_mtp_chain_probs); Rk.h_mtp_chain_probs = nullptr; }
  if (Rk.h_mtp_sampled_n) { cudaFreeHost(Rk.h_mtp_sampled_n); Rk.h_mtp_sampled_n = nullptr; }
  if (Rk.h_mtp_sampled_toks) { cudaFreeHost(Rk.h_mtp_sampled_toks); Rk.h_mtp_sampled_toks = nullptr; }
  if (Rk.h_mtp_sampled_probs) { cudaFreeHost(Rk.h_mtp_sampled_probs); Rk.h_mtp_sampled_probs = nullptr; }
  if (Rk.h_topk_vals) { cudaFreeHost(Rk.h_topk_vals); Rk.h_topk_vals = nullptr; }
  if (Rk.h_topk_ids) { cudaFreeHost(Rk.h_topk_ids); Rk.h_topk_ids = nullptr; }
  if (Rk.h_topk_cnt) { cudaFreeHost(Rk.h_topk_cnt); Rk.h_topk_cnt = nullptr; }
  if (Rk.h_topk_stats) { cudaFreeHost(Rk.h_topk_stats); Rk.h_topk_stats = nullptr; }
  if (Rk.h_logits_pinned) { cudaFreeHost(Rk.h_logits_pinned); Rk.h_logits_pinned = nullptr; }
  if (Rk.h_promo_ptrs) { cudaFreeHost(Rk.h_promo_ptrs); Rk.h_promo_ptrs = nullptr; }
  if (Rk.h_zc_meta) { cudaFreeHost(Rk.h_zc_meta); Rk.h_zc_meta = nullptr; }
  free_dev(reinterpret_cast<void*&>(Rk.d_zc_meta));
  for (int s = 0; s < RankCtx::kZcMetaSlots; ++s) {
    if (Rk.zc_meta_done[s]) { cudaEventDestroy(Rk.zc_meta_done[s]); Rk.zc_meta_done[s] = nullptr; }
    Rk.zc_meta_inflight[s] = false;
  }
  for (int p = 0; p < 2; ++p) {
    if (Rk.h_exp_ptrs_up[p]) { cudaFreeHost(Rk.h_exp_ptrs_up[p]); Rk.h_exp_ptrs_up[p] = nullptr; }
    if (Rk.h_exp_ptrs_down[p]) { cudaFreeHost(Rk.h_exp_ptrs_down[p]); Rk.h_exp_ptrs_down[p] = nullptr; }
    if (Rk.h_exp_starts[p]) { cudaFreeHost(Rk.h_exp_starts[p]); Rk.h_exp_starts[p] = nullptr; }
    if (Rk.h_exp_counts[p]) { cudaFreeHost(Rk.h_exp_counts[p]); Rk.h_exp_counts[p] = nullptr; }
    if (Rk.h_exp_cell_row[p]) { cudaFreeHost(Rk.h_exp_cell_row[p]); Rk.h_exp_cell_row[p] = nullptr; }
    if (Rk.h_exp_cell_w[p]) { cudaFreeHost(Rk.h_exp_cell_w[p]); Rk.h_exp_cell_w[p] = nullptr; }
    if (Rk.h_exp_ff_active[p]) { cudaFreeHost(Rk.h_exp_ff_active[p]); Rk.h_exp_ff_active[p] = nullptr; }
    if (Rk.h_exp_cell_nb[p]) { cudaFreeHost(Rk.h_exp_cell_nb[p]); Rk.h_exp_cell_nb[p] = nullptr; }
    if (Rk.h_stage_raw_up[p]) { cudaFreeHost(Rk.h_stage_raw_up[p]); Rk.h_stage_raw_up[p] = nullptr; }
    if (Rk.h_stage_raw_down[p]) { cudaFreeHost(Rk.h_stage_raw_down[p]); Rk.h_stage_raw_down[p] = nullptr; }
    if (Rk.h_cpu_z_out[p]) { cudaFreeHost(Rk.h_cpu_z_out[p]); Rk.h_cpu_z_out[p] = nullptr; }
    if (Rk.h_remote_z_out[p]) { cudaFreeHost(Rk.h_remote_z_out[p]); Rk.h_remote_z_out[p] = nullptr; }
    if (Rk.ar_ready[p]) { cudaEventDestroy(Rk.ar_ready[p]); Rk.ar_ready[p] = nullptr; }
    if (Rk.ar_rs_done[p]) { cudaEventDestroy(Rk.ar_rs_done[p]); Rk.ar_rs_done[p] = nullptr; }
    if (Rk.ar_done[p]) { cudaEventDestroy(Rk.ar_done[p]); Rk.ar_done[p] = nullptr; }
    if (Rk.copy_done[p]) { cudaEventDestroy(Rk.copy_done[p]); Rk.copy_done[p] = nullptr; }
    if (Rk.stage_free[p]) { cudaEventDestroy(Rk.stage_free[p]); Rk.stage_free[p] = nullptr; }
    if (Rk.h2d_stage_done[p]) { cudaEventDestroy(Rk.h2d_stage_done[p]); Rk.h2d_stage_done[p] = nullptr; }
    Rk.h2d_stage_inflight[p] = false;
    if (Rk.meta_done[p]) { cudaEventDestroy(Rk.meta_done[p]); Rk.meta_done[p] = nullptr; }
    Rk.meta_inflight[p] = false;
    Rk.d_cpu_z_out_mapped[p] = nullptr;
    if (Rk.cpu_h2d_done[p]) { cudaEventDestroy(Rk.cpu_h2d_done[p]); Rk.cpu_h2d_done[p] = nullptr; }
    Rk.cpu_h2d_inflight[p] = false;
    if (Rk.remote_h2d_done[p]) { cudaEventDestroy(Rk.remote_h2d_done[p]); Rk.remote_h2d_done[p] = nullptr; }
    Rk.remote_h2d_inflight[p] = false;
    if (Rk.pp_s0_done[p]) { cudaEventDestroy(Rk.pp_s0_done[p]); Rk.pp_s0_done[p] = nullptr; }
    if (Rk.pp_s1_recv[p]) { cudaEventDestroy(Rk.pp_s1_recv[p]); Rk.pp_s1_recv[p] = nullptr; }
    if (Rk.pp_s1_read_done[p]) { cudaEventDestroy(Rk.pp_s1_read_done[p]); Rk.pp_s1_read_done[p] = nullptr; }
    if (Rk.pp_meta_done[p]) { cudaEventDestroy(Rk.pp_meta_done[p]); Rk.pp_meta_done[p] = nullptr; }
  }
  if (Rk.pp_s1_mtp_done) { cudaEventDestroy(Rk.pp_s1_mtp_done); Rk.pp_s1_mtp_done = nullptr; }
  if (Rk.ep_in_done) { cudaEventDestroy(Rk.ep_in_done); Rk.ep_in_done = nullptr; }
  if (Rk.ep_out_done) { cudaEventDestroy(Rk.ep_out_done); Rk.ep_out_done = nullptr; }
  if (Rk.ep_in_ready2) { cudaEventDestroy(Rk.ep_in_ready2); Rk.ep_in_ready2 = nullptr; }
  if (Rk.ep_out_done2) { cudaEventDestroy(Rk.ep_out_done2); Rk.ep_out_done2 = nullptr; }
  if (Rk.h_promo_raw_up) { cudaFreeHost(Rk.h_promo_raw_up); Rk.h_promo_raw_up = nullptr; }
  if (Rk.h_promo_raw_down) { cudaFreeHost(Rk.h_promo_raw_down); Rk.h_promo_raw_down = nullptr; }
  if (Rk.h_cpu_z_in) { cudaFreeHost(Rk.h_cpu_z_in); Rk.h_cpu_z_in = nullptr; }
  if (Rk.sc_ready) { cudaEventDestroy(Rk.sc_ready); Rk.sc_ready = nullptr; }
  if (Rk.router_ready) { cudaEventDestroy(Rk.router_ready); Rk.router_ready = nullptr; }
  if (Rk.d2h_ready) { cudaEventDestroy(Rk.d2h_ready); Rk.d2h_ready = nullptr; }
  if (Rk.promo_done) { cudaEventDestroy(Rk.promo_done); Rk.promo_done = nullptr; }
  if (Rk.compute_done) { cudaEventDestroy(Rk.compute_done); Rk.compute_done = nullptr; }
  if (Rk.emb_done) { cudaEventDestroy(Rk.emb_done); Rk.emb_done = nullptr; }
  if (Rk.warmup_h2d_done) { cudaEventDestroy(Rk.warmup_h2d_done); Rk.warmup_h2d_done = nullptr; }
  if (Rk.host_ar_h2d_done) { cudaEventDestroy(Rk.host_ar_h2d_done); Rk.host_ar_h2d_done = nullptr; }
  for (int ci = 0; ci < 8; ++ci) {
    if (Rk.host_ar_ch_d2h[ci]) { cudaEventDestroy(Rk.host_ar_ch_d2h[ci]); Rk.host_ar_ch_d2h[ci] = nullptr; }
  }
  if (Rk.shared_start) { cudaEventDestroy(Rk.shared_start); Rk.shared_start = nullptr; }
  if (Rk.shared_done) { cudaEventDestroy(Rk.shared_done); Rk.shared_done = nullptr; }
  if (Rk.stream) { cudaStreamDestroy(Rk.stream); Rk.stream = nullptr; }
  if (Rk.copy_stream) { cudaStreamDestroy(Rk.copy_stream); Rk.copy_stream = nullptr; }
  if (Rk.pp_tx_stream) { cudaStreamDestroy(Rk.pp_tx_stream); Rk.pp_tx_stream = nullptr; }
  if (Rk.promo_stream) { cudaStreamDestroy(Rk.promo_stream); Rk.promo_stream = nullptr; }
  if (Rk.route_stream) { cudaStreamDestroy(Rk.route_stream); Rk.route_stream = nullptr; }
  if (Rk.shared_stream) { cudaStreamDestroy(Rk.shared_stream); Rk.shared_stream = nullptr; }
  Rk.dev_initialized = false;
  (void)cudaGetLastError();
}


int Mistral5Engine::Impl::bind_lora_slice(RankCtx& Rk, const std::string& base_name, bool is_col_slice,
                                          int off, int len, int full_rows, int full_cols,
                                          std::vector<uint8_t>& matched) {
  if (lora_set.empty() || Rk.is_ep_aux) return -1;
  const auto pids = lora_set.find_pairs(base_name);
  if (pids.empty()) return -1;
  std::vector<kern::M5LoraBinding> binds;
  binds.reserve(pids.size());
  auto cleanup_binds = [&]() {
    for (auto& b : binds) {
      void* pa = const_cast<float*>(b.a);
      void* pb = const_cast<float*>(b.b);
      free_dev(pa);
      free_dev(pb);
      b.a = nullptr;
      b.b = nullptr;
    }
  };
  try {
    for (int pid : pids) {
      const auto& pr = lora_set.pairs()[static_cast<size_t>(pid)];
      const auto& ad = lora_set.adapters()[static_cast<size_t>(pr.adapter_idx)];
      if (pr.out_dim != full_rows || pr.in_dim != full_cols) {
        fail("mistral5: LoRA adapter '{}' tensor '{}' shape mismatch: adapter is [out={}, in={}], model expects [{}, {}]",
             ad.name, base_name, pr.out_dim, pr.in_dim, full_rows, full_cols);
      }
      const int span_dim = is_col_slice ? full_cols : full_rows;
      if (off < 0 || len <= 0 || off + len > span_dim) {
        fail("mistral5: LoRA adapter '{}' tensor '{}' slice [{}, +{}) exceeds dim {}",
             ad.name, base_name, off, len, span_dim);
      }
      std::vector<float> a_loc;
      std::vector<float> b_loc;
      int loc_in = 0;
      int loc_out = 0;
      if (!is_col_slice) {
        // Row-sharded (or replicated): full A [rank, full_cols], sliced B [len, rank]
        loc_in = full_cols;
        loc_out = len;
        a_loc = pr.a;
        b_loc.resize(static_cast<size_t>(len) * static_cast<size_t>(pr.rank));
        std::memcpy(b_loc.data(),
                    pr.b.data() + static_cast<size_t>(off) * static_cast<size_t>(pr.rank),
                    b_loc.size() * sizeof(float));
      } else {
        // Col-sharded: sliced A [rank, len], full B [full_rows, rank] (AllReduce sums partials!)
        loc_in = len;
        loc_out = full_rows;
        a_loc.resize(static_cast<size_t>(pr.rank) * static_cast<size_t>(len));
        for (int k = 0; k < pr.rank; ++k) {
          std::memcpy(a_loc.data() + static_cast<size_t>(k) * static_cast<size_t>(len),
                      pr.a.data() + static_cast<size_t>(k) * static_cast<size_t>(full_cols) + static_cast<size_t>(off),
                      static_cast<size_t>(len) * sizeof(float));
        }
        b_loc = pr.b;
      }
      float* d_a = upload_f32_slice(a_loc, 0, static_cast<int>(a_loc.size()));
      float* d_b = nullptr;
      try {
        d_b = upload_f32_slice(b_loc, 0, static_cast<int>(b_loc.size()));
      } catch (...) {
        free_dev(reinterpret_cast<void*&>(d_a));
        throw;
      }
      kern::M5LoraBinding bind{};
      bind.a = d_a;
      bind.b = d_b;
      bind.rank = pr.rank;
      bind.in_dim = loc_in;
      bind.out_dim = loc_out;
      bind.adapter_idx = pr.adapter_idx;
      bind.alpha_scale = pr.alpha_scale;
      binds.push_back(bind);
      matched[static_cast<size_t>(pid)] = 1u;
    }
  } catch (...) {
    cleanup_binds();
    throw;
  }
  const int slot = static_cast<int>(Rk.lora_slots.size());
  Rk.lora_slots.push_back(std::move(binds));
  return slot;
}


bool Mistral5Engine::Impl::set_lora_scale(const std::string& name_or_idx, float scale) {
  std::lock_guard<std::mutex> lk(lora_mu);
  const auto& ads = lora_set.adapters();
  if (ads.empty() || !std::isfinite(scale)) return false;
  int target_idx = -1;
  char* end = nullptr;
  const long parsed = std::strtol(name_or_idx.c_str(), &end, 10);
  if (end && end != name_or_idx.c_str() && *end == '\0' &&
      parsed >= 0 && static_cast<size_t>(parsed) < ads.size()) {
    target_idx = static_cast<int>(parsed);
  } else {
    for (size_t i = 0; i < ads.size(); ++i) {
      if (ads[i].name == name_or_idx || ads[i].path == name_or_idx) {
        target_idx = static_cast<int>(i);
        break;
      }
    }
  }
  if (target_idx < 0) return false;
  std::vector<float> h_sc(ads.size());
  for (size_t i = 0; i < ads.size(); ++i) h_sc[i] = ads[i].scale;
  h_sc[static_cast<size_t>(target_idx)] = scale;
  // Upload to ALL non-aux ranks BEFORE mutating host lora_set so a CUDA error preserves consistency.
  int saved_dev = -1;
  const bool has_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
  for (auto& Rk : ranks) {
    if (Rk.is_ep_aux || !Rk.d_lora_scales) continue;
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaMemcpy(Rk.d_lora_scales, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  if (has_saved) (void)cudaSetDevice(saved_dev);
  return lora_set.set_scale(target_idx, scale);
}


std::vector<lora::AdapterInfo> Mistral5Engine::Impl::lora_adapters() const {
  std::lock_guard<std::mutex> lk(lora_mu);
  return lora_set.adapters();
}


void Mistral5Engine::Impl::load_mqa_block(const gguf::ModelFiles& src_mf, const std::string& pfx,
                    RankCtx& Rk, MqaLayerWeights& m, std::vector<uint8_t>& lora_matched) {
  m.attn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "attn_norm"), 0, D);
  const auto* tq = find_role(src_mf, pfx, "attn_q");
  const auto* tk = find_role(src_mf, pfx, "attn_k");
  const auto* tv = find_role(src_mf, pfx, "attn_v");
  const auto* ti = find_role(src_mf, pfx, "indexer.attn_k");
  require_linear_type(tq, "mqa attn_q");
  require_linear_type(tk, "mqa attn_k");
  require_linear_type(tv, "mqa attn_v");
  require_linear_type(ti, "mqa indexer.attn_k");

  // Pack [attn_k (256) | attn_v (256) | (idx_k (idx_D) if same type) | attn_q (Q_l*256)] into m.qkv_w
  // so BOTH full MQA (1 launch for k+v+idx_k+q) AND MTP KV warmup (prefix [k+v(+idx_k)] in 1 launch!) share 0 extra VRAM!
  if (tk->type == tv->type && tk->type == tq->type) {
    m.qkv_fused = true;
    m.qkv_idx_fused = (ti->type == tk->type);
    const uint64_t rb = row_bytes_checked(tk->type, D, "mqa_qkv");
    if (256ULL * rb > tk->nbytes || 256ULL * rb > tv->nbytes ||
        static_cast<uint64_t>(Rk.q0 + Rk.Q_l) * 256ULL * rb > tq->nbytes ||
        (m.qkv_idx_fused && static_cast<uint64_t>(idx_D) * rb > ti->nbytes)) {
      fail("mistral5: MQA QKV/idx_k tensor byte size too small in '{}'", pfx);
    }
    const size_t k_b = 256ULL * static_cast<size_t>(rb);
    const size_t v_b = 256ULL * static_cast<size_t>(rb);
    const size_t i_b = m.qkv_idx_fused ? (static_cast<size_t>(idx_D) * static_cast<size_t>(rb)) : 0ULL;
    const size_t q_b = static_cast<size_t>(Rk.Q_l * 256) * static_cast<size_t>(rb);
    m.qkv_w.type = tk->type;
    m.qkv_w.rows = 512 + (m.qkv_idx_fused ? idx_D : 0) + Rk.Q_l * 256;
    m.qkv_w.cols = D;
    m.qkv_w.bytes = k_b + v_b + i_b + q_b;
    if (tk->type == static_cast<uint32_t>(GgmlType::Q8_0) && (D & 127) == 0) {
      std::vector<uint8_t> raw(m.qkv_w.bytes), q8s(m.qkv_w.bytes);
      std::memcpy(raw.data(), src_mf.tensor_data(*tk), k_b);
      std::memcpy(raw.data() + k_b, src_mf.tensor_data(*tv), v_b);
      if (m.qkv_idx_fused) std::memcpy(raw.data() + k_b + v_b, src_mf.tensor_data(*ti), i_b);
      std::memcpy(raw.data() + k_b + v_b + i_b,
                  src_mf.tensor_data(*tq) + static_cast<size_t>(Rk.q0 * 256) * static_cast<size_t>(rb), q_b);
      pack_q8_0_to_q8s(raw.data(), q8s.data(), m.qkv_w.rows, D, load_threads);
      VX_CK_ALLOC(cudaMalloc(&m.qkv_w.ptr, m.qkv_w.bytes));
      VX_CK(cudaMemcpy(m.qkv_w.ptr, q8s.data(), m.qkv_w.bytes, cudaMemcpyHostToDevice));
      m.qkv_w.type = kern::kM5TypeQ8S;
    } else {
      VX_CK_ALLOC(cudaMalloc(&m.qkv_w.ptr, m.qkv_w.bytes));
      uint8_t* dst = static_cast<uint8_t*>(m.qkv_w.ptr);
      VX_CK(cudaMemcpy(dst, src_mf.tensor_data(*tk), k_b, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dst + k_b, src_mf.tensor_data(*tv), v_b, cudaMemcpyHostToDevice));
      if (m.qkv_idx_fused) {
        VX_CK(cudaMemcpy(dst + k_b + v_b, src_mf.tensor_data(*ti), i_b, cudaMemcpyHostToDevice));
      }
      VX_CK(cudaMemcpy(dst + k_b + v_b + i_b,
                       src_mf.tensor_data(*tq) + static_cast<size_t>(Rk.q0 * 256) * static_cast<size_t>(rb),
                       q_b, cudaMemcpyHostToDevice));
    }
    if (!m.qkv_idx_fused) {
      m.idx_k = upload_row_slice(src_mf, ti, 0, idx_D, D, "indexer.attn_k");
    }
  } else {
    m.qkv_fused = false;
    m.qkv_idx_fused = false;
    m.attn_q = upload_row_slice(src_mf, tq, Rk.q0 * 256, Rk.Q_l * 256, D, "attn_q");
    m.attn_k = upload_row_slice(src_mf, tk, 0, 256, D, "attn_k");
    m.attn_v = upload_row_slice(src_mf, tv, 0, 256, D, "attn_v");
    m.idx_k = upload_row_slice(src_mf, ti, 0, idx_D, D, "indexer.attn_k");
  }
  m.lora_q = bind_lora_slice(Rk, pfx + "attn_q", false, Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, lora_matched);
  m.lora_k = bind_lora_slice(Rk, pfx + "attn_k", false, 0, 256, 256, D, lora_matched);
  m.lora_v = bind_lora_slice(Rk, pfx + "attn_v", false, 0, 256, 256, D, lora_matched);
  m.lora_idx_k = bind_lora_slice(Rk, pfx + "indexer.attn_k", false, 0, idx_D, idx_D, D, lora_matched);
  m.attn_output = upload_col_slice(src_mf, find_role(src_mf, pfx, "attn_output"),
                                   Rk.q0 * 256, Rk.Q_l * 256, H_q * 256, D, "attn_output");
  m.attn_output.lora_slot = bind_lora_slice(Rk, pfx + "attn_output", true, Rk.q0 * 256, Rk.Q_l * 256, D, H_q * 256, lora_matched);
  m.idx_q_b = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.attn_q_b"),
                               0, idx_H * idx_D, D, "indexer.attn_q_b");
  m.idx_q_b.lora_slot = bind_lora_slice(Rk, pfx + "indexer.attn_q_b", false, 0, idx_H * idx_D, idx_H * idx_D, D, lora_matched);
  m.idx_proj = upload_row_slice(src_mf, find_role(src_mf, pfx, "indexer.proj"),
                                0, idx_H, D, "indexer.proj");
  m.idx_proj.lora_slot = bind_lora_slice(Rk, pfx + "indexer.proj", false, 0, idx_H, idx_H, D, lora_matched);
  if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm", "indexer.attn_q_norm"}, false)) {
    m.idx_q_norm_w = upload_f32_tensor(src_mf, t, 0, D);
  }
  if (const auto* t = find_role_any(src_mf, pfx, {"indexer.q_norm.bias", "indexer.attn_q_norm.bias"}, false)) {
    m.idx_q_norm_b = upload_f32_tensor(src_mf, t, 0, D);
  }
  if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm", "indexer.attn_k_norm"}, false)) {
    m.idx_k_norm_w = upload_f32_tensor(src_mf, t, 0, idx_D);
  }
  if (const auto* t = find_role_any(src_mf, pfx, {"indexer.k_norm.bias", "indexer.attn_k_norm.bias"}, false)) {
    m.idx_k_norm_b = upload_f32_tensor(src_mf, t, 0, idx_D);
  }
}


void Mistral5Engine::Impl::load_moe_dense_part(const gguf::ModelFiles& src_mf, const std::string& pfx,
                         RankCtx& Rk, MoeLayerWeights& m, std::vector<uint8_t>& lora_matched,
                         bool is_mtp, int layer_idx) {
  std::vector<float> bias_host;
  if (!Rk.is_ep_aux) {
    m.ffn_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_norm"), 0, D);
    if (!is_mtp || m.shortcut_moe) {
      m.sc_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_shortcut_norm"), 0, D);
    }
    // Wave 6A Rank #3: TP-4 sharded SegRoute (gate_inp + routed_down) reclaims -404 MB/GPU on NVLink cliques!
    const bool shard_rt = tp_seg_route_enabled && !is_mtp && !pp_hybrid &&
                          m5_can_tp_shard_seg_route(Rk.s_world, Rk.is_ep_aux, det_mode(),
                                                    stage_p2p_nvlink(Rk.stage), E, D_lat);
    m.route_tp_sharded = shard_rt;
    m.e_rt0 = shard_rt ? ((Rk.s_rank * E) / Rk.s_world) : 0;
    m.e_rt_l = shard_rt ? ((((Rk.s_rank + 1) * E) / Rk.s_world) - m.e_rt0) : E;
    m.dlat_rt0 = shard_rt ? ((Rk.s_rank * D_lat) / Rk.s_world) : 0;
    m.dlat_rt_l = shard_rt ? ((((Rk.s_rank + 1) * D_lat) / Rk.s_world) - m.dlat_rt0) : D_lat;
    m.gate_inp = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_gate_inp"), m.e_rt0, m.e_rt_l, D, "ffn_gate_inp",
                                  load_threads, router_f16);
    m.gate_inp.lora_slot = bind_lora_slice(Rk, pfx + "ffn_gate_inp", false, m.e_rt0, m.e_rt_l, E, D, lora_matched);
    if (const auto* tb = find_role_any(src_mf, pfx, {"exp_probs_b.bias", "ffn_exp_probs_b.bias"}, false)) {
      bias_host = dequant_tensor_f32_host(src_mf, tb);
      if (static_cast<int>(bias_host.size()) < E) {
        fail("mistral5: tensor '{}' has {} elements, expected >= {}", tb->name, bias_host.size(), E);
      }
      m.exp_bias = upload_f32_slice(bias_host, 0, E);
    }
    m.routed_down = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_down"), m.dlat_rt0, m.dlat_rt_l, D, "ffn_routed_down");
    m.routed_down.lora_slot = bind_lora_slice(Rk, pfx + "ffn_routed_down", false, m.dlat_rt0, m.dlat_rt_l, D_lat, D, lora_matched);
    m.routed_norm = upload_f32_tensor(src_mf, find_role(src_mf, pfx, "ffn_routed_norm"), 0, D_lat);
    m.routed_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_routed_up"), 0, D, D_lat, "ffn_routed_up");
    m.routed_up.lora_slot = bind_lora_slice(Rk, pfx + "ffn_routed_up", false, 0, D, D, D_lat, lora_matched);
    m.sh_up = upload_row_slice(src_mf, find_role(src_mf, pfx, "ffn_up_shexp"), Rk.sf0, Rk.SF_l, D, "ffn_up_shexp");
    m.sh_up.lora_slot = bind_lora_slice(Rk, pfx + "ffn_up_shexp", false, Rk.sf0, Rk.SF_l, shared_ff, D, lora_matched);
    m.sh_down = upload_col_slice(src_mf, find_role(src_mf, pfx, "ffn_down_shexp"),
                                 Rk.sf0, Rk.SF_l, shared_ff, D, "ffn_down_shexp");
    m.sh_down.lora_slot = bind_lora_slice(Rk, pfx + "ffn_down_shexp", true, Rk.sf0, Rk.SF_l, D, shared_ff, lora_matched);
  }
  m.exp_prior_pop.assign(static_cast<size_t>(E), 1.0f);
  if (static_cast<int>(bias_host.size()) >= E) {
    for (int e = 0; e < E; ++e) {
      m.exp_prior_pop[static_cast<size_t>(e)] = std::max(1e-4f, host_sigmoid(bias_host[static_cast<size_t>(e)]));
    }
  }
  const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
  const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
  if (!quant::vtq::is_vtq(static_cast<int>(tu->type)) || !quant::vtq::is_vtq(static_cast<int>(td->type))) {
    fail("mistral5: routed experts must be VTQ types 64..69 (got up={}, down={})",
         ggml_type_name(tu->type), ggml_type_name(td->type));
  }
  m.vtype_up = static_cast<int>(tu->type);
  m.vtype_down = static_cast<int>(td->type);
  m.w_dn_neuron_major = is_gguf_vtq_w_dn_neuron_major(src_mf);
  if (!is_mtp && m.w_dn_neuron_major) trunk_w_dn_neuron_major = true;
  m.up_row_bytes = static_cast<size_t>(D_lat >> 7) * static_cast<size_t>(quant::vtq::block_bytes(m.vtype_up));
  m.dn_blk_bytes = static_cast<size_t>(D_lat) * static_cast<size_t>(quant::vtq::block_bytes(m.vtype_down));

  if (const auto* teff = find_role(src_mf, pfx, "ffn_exp_ff", false)) {
    if (teff->type != static_cast<uint32_t>(GgmlType::I32)) {
      fail("mistral5: '{}' must have type I32 (got {})", teff->name, ggml_type_name(teff->type));
    }
    if (teff->n_elems != static_cast<uint64_t>(E) ||
        teff->nbytes < static_cast<uint64_t>(E) * sizeof(int32_t)) {
      fail("mistral5: '{}' must have {} I32 elements (got {} elems, {} bytes)",
           teff->name, E, teff->n_elems, teff->nbytes);
    }
    m.exp_ff_all.resize(static_cast<size_t>(E));
    std::memcpy(m.exp_ff_all.data(), src_mf.tensor_data(*teff), static_cast<size_t>(E) * sizeof(int32_t));
    int min_ff = std::numeric_limits<int>::max();
    int max_ff = 0;
    for (int e = 0; e < E; ++e) {
      const int32_t ffe = m.exp_ff_all[static_cast<size_t>(e)];
      if (ffe < 0 || ffe > 262144 || (ffe % 128) != 0) {
        fail("mistral5: '{}'[{}] = {} must be in [0..262144] and divisible by 128", teff->name, e, ffe);
      }
      min_ff = std::min(min_ff, static_cast<int>(ffe));
      max_ff = std::max(max_ff, static_cast<int>(ffe));
    }
    m.layer_max_ff = max_ff;
    m.is_ragged = (min_ff != max_ff) || (min_ff == 0);
  } else {
    int eff = exp_ff;
    if (!is_mtp && layer_idx >= 0 && static_cast<size_t>(layer_idx) < hp.exp_ff_lengths.size() &&
        hp.exp_ff_lengths[static_cast<size_t>(layer_idx)] >= 0) {
      eff = hp.exp_ff_lengths[static_cast<size_t>(layer_idx)];
    } else if (is_mtp) {
      bool found_kv = false;
      if (const auto* kv_eff = src_mf.kv("mistral5_mtp.expert_feed_forward_length")) {
        if (kv_eff->is_int()) {
          eff = static_cast<int>(kv_eff->as_int());
          found_kv = true;
        } else if (kv_eff->type == gguf::ValueType::ARRAY && !kv_eff->ints.empty()) {
          eff = static_cast<int>(kv_eff->ints[0]);
          found_kv = true;
        }
      }
      if (!found_kv && m.up_row_bytes > 0 && E > 0) {
        const uint64_t denom = static_cast<uint64_t>(E) * static_cast<uint64_t>(m.up_row_bytes);
        if (denom > 0 && (tu->nbytes % denom) == 0) {
          const uint64_t inferred = tu->nbytes / denom;
          if (inferred <= 262144ULL && (inferred % 128ULL) == 0) {
            eff = static_cast<int>(inferred);
          }
        }
      }
    }
    if (eff < 0 || eff > 262144 || (eff % 128) != 0) {
      fail("mistral5: '{}' expert_feed_forward_length {} must be in [0..262144] and divisible by 128", pfx, eff);
    }
    m.exp_ff_all.assign(static_cast<size_t>(E), eff);
    m.layer_max_ff = eff;
    m.is_ragged = (eff == 0);
  }

  m.up_exp_bytes = static_cast<size_t>(m.layer_max_ff) * m.up_row_bytes;
  m.down_exp_bytes = static_cast<size_t>(m.layer_max_ff >> 7) * m.dn_blk_bytes;
  m.gguf_up_off.assign(static_cast<size_t>(E + 1), 0ULL);
  m.gguf_dn_off.assign(static_cast<size_t>(E + 1), 0ULL);
  for (int e = 0; e < E; ++e) {
    const int ffe = m.exp_ff_all[static_cast<size_t>(e)];
    m.gguf_up_off[static_cast<size_t>(e + 1)] =
        m.gguf_up_off[static_cast<size_t>(e)] + static_cast<uint64_t>(ffe) * static_cast<uint64_t>(m.up_row_bytes);
    m.gguf_dn_off[static_cast<size_t>(e + 1)] =
        m.gguf_dn_off[static_cast<size_t>(e)] + static_cast<uint64_t>(ffe >> 7) * static_cast<uint64_t>(m.dn_blk_bytes);
  }
  if (m.gguf_up_off[static_cast<size_t>(E)] > tu->nbytes) {
    fail("mistral5: routed expert tensor '{}' byte size {} too small (need {} bytes for {} experts)",
         tu->name, tu->nbytes, m.gguf_up_off[static_cast<size_t>(E)], E);
  }
  if (m.gguf_dn_off[static_cast<size_t>(E)] > td->nbytes) {
    fail("mistral5: routed expert tensor '{}' byte size {} too small (need {} bytes for {} experts)",
         td->name, td->nbytes, m.gguf_dn_off[static_cast<size_t>(E)], E);
  }
  if (is_mtp && ep_aux) {
    // Keep 100% of MTP blk.0 experts on NVLink clique (ZERO PCIe during MTP drafting!)
    m.e0 = (Rk.s_rank * E) / Rk.s_world;
    m.E_l = ((Rk.s_rank + 1) * E) / Rk.s_world - m.e0;
  } else {
    m.e0 = Rk.e0;
    m.E_l = Rk.E_l;
  }
}


void Mistral5Engine::Impl::load_rank_dense_and_scratch(RankCtx& Rk, std::vector<uint8_t>& lora_matched) {
  VX_CK(cudaSetDevice(Rk.dev));
  Rk.layers.resize(static_cast<size_t>(hp.n_layer));
  if (Rk.is_ep_aux) {
    // Pure Routed-MoE Co-Processor rank: ZERO dense weights, ZERO GDP/MQA/KV/LM/MTP!
    Rk.max_exp_ff = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
      lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
      lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
      if (lw.ffn_kind == model::FfnKind::MoE) {
        load_moe_dense_part(*mf, std::format("blk.{}.", l), Rk, lw.moe, lora_matched, false, l);
        Rk.max_exp_ff = std::max(Rk.max_exp_ff, lw.moe.layer_max_ff);
      }
    }
    if (Rk.max_exp_ff <= 0) Rk.max_exp_ff = std::max(128, exp_ff);
    const int br = Rk.buf_rows;
    if (mtp_mf || d2_want_live) {
      const int chain_cap = (max_verify_chain > 8) ? (W >= 4 ? 4 : (W >= 2 ? 2 : 1)) : 16;
      Rk.max_ver_chains = std::min(cfg.max_requests, chain_cap);
      const int want_ver_rows = (max_verify_chain > 8)
                                    ? (Rk.max_ver_chains * max_verify_chain)
                                    : std::max(max_verify_chain, std::min(kLl8MaxRows, Rk.max_ver_chains * 4));
      Rk.max_ver_rows = std::min(br, want_ver_rows);
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[0], static_cast<size_t>(br) * D_lat * sizeof(__half)));
    size_t vf_aux = 0, vt_aux = 0;
    VX_CK(cudaMemGetInfo(&vf_aux, &vt_aux));
    int cap_limit = (br > 1024 && W >= 4) ? 20480 : 10240;
    if (vt_aux <= (20ULL << 30) || Rk.max_exp_ff > 4096) {
      const int byte_cap = std::max(
          std::max(64 * K_top, 1024),
          static_cast<int>((128ULL << 20) / (static_cast<size_t>(Rk.max_exp_ff) * sizeof(float))));
      cap_limit = std::min(cap_limit, byte_cap);
    }
    Rk.max_cells_cap = std::min(br * K_top, cap_limit);
    Rk.bucket_cells_cap = std::max(Rk.max_cells_cap, br * K_top);
    Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::VtqAct128)));
    if (cfg.exact_mode) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * Rk.max_exp_ff * sizeof(float)));
    }
    Rk.exp_h_bytes = static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(Rk.max_exp_ff) * sizeof(float);
    Rk.max_cells_cap_f32 = Rk.max_cells_cap;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, Rk.exp_h_bytes));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * (Rk.max_exp_ff >> 7) * sizeof(kern::VtqAct128)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(E) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(E + 1) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_cold_starts, static_cast<size_t>(2 * E) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ff_active, static_cast<size_t>(E) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_nb, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(int32_t)));
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_up[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_down[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_starts[p], static_cast<size_t>(E + 1) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_counts[p], 2 * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_row[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_w[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(float), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ff_active[p], static_cast<size_t>(E) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_nb[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
    }
    const size_t zc_bytes = static_cast<size_t>(RankCtx::kZcMetaSlots) * sizeof(RankCtx::ZcMetaSlot);
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_zc_meta, zc_bytes, cudaHostAllocPortable));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_zc_meta, zc_bytes));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_ptrs,
                              static_cast<size_t>(RankCtx::kPromoPtrSlots) * 2u * sizeof(uint64_t),
                              cudaHostAllocPortable));
    Rk.promo_ptr_pos = 0;
    return;
  }
  if (!lora_set.empty()) {
    std::vector<float> h_sc;
    h_sc.reserve(lora_set.adapters().size());
    for (const auto& ad : lora_set.adapters()) h_sc.push_back(ad.scale);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_lora_scales, h_sc.size() * sizeof(float)));
    VX_CK(cudaMemcpy(Rk.d_lora_scales, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (lora_max_rank > 0) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_lora_tmp,
                             static_cast<size_t>(kLoraTileRows) * static_cast<size_t>(lora_max_rank) * sizeof(float)));
    }
  }
  int gdp_i = 0, mqa_i = 0;

  for (int l = 0; l < hp.n_layer; ++l) {
    LayerWeights& lw = Rk.layers[static_cast<size_t>(l)];
    lw.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
    lw.ffn_kind = ffn_kinds[static_cast<size_t>(l)];
    if (l < Rk.layer_beg || l >= Rk.layer_end) continue;
    const std::string pfx = std::format("blk.{}.", l);
    lw.mixer_idx = lw.is_gdp ? gdp_i++ : mqa_i++;
    lw.attn_wr = precompute_wide_res(*mf, pfx, "attn", max_forget);

    if (lw.is_gdp) {
      GdpLayerWeights& g = lw.gdp;
      g.attn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "attn_norm"), 0, D);
      const auto* tq = find_role(*mf, pfx, "attn_q");
      const auto* tk = find_role(*mf, pfx, "attn_k");
      const auto* tv = find_role(*mf, pfx, "attn_v");
      const auto* tg = find_role(*mf, pfx, "attn_gate");
      const auto* ta = find_role(*mf, pfx, "ssm_alpha");
      const auto* tb = find_role(*mf, pfx, "ssm_beta");
      require_linear_type(tq, "gdp attn_q");
      require_linear_type(tk, "gdp attn_k");
      require_linear_type(tv, "gdp attn_v");
      require_linear_type(tg, "gdp attn_gate");
      require_linear_type(ta, "gdp ssm_alpha");
      require_linear_type(tb, "gdp ssm_beta");
      if (tq->type == tk->type && tq->type == tv->type) {
        g.qkv_fused = true;
        g.qkv_gate_fused = (tq->type == tg->type);
        g.qkv_ab_fused = g.qkv_gate_fused && (tq->type == ta->type) && (tq->type == tb->type);
        const uint64_t rb = row_bytes_checked(tq->type, D, "gdp_qkv");
        if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 128ULL * rb > tq->nbytes ||
            static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 384ULL * rb > tk->nbytes ||
            static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 192ULL * rb > tv->nbytes ||
            (g.qkv_gate_fused && static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 64ULL * rb > tg->nbytes) ||
            (g.qkv_ab_fused && (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb > ta->nbytes ||
                                static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 3ULL * rb > tb->nbytes))) {
          fail("mistral5: GDP QKV/gate/ab tensor byte size too small in layer {}", l);
        }
        const size_t q_b = static_cast<size_t>(Rk.H_l * 128) * static_cast<size_t>(rb);
        const size_t k_b = static_cast<size_t>(Rk.H_l * 384) * static_cast<size_t>(rb);
        const size_t v_b = static_cast<size_t>(Rk.H_l * 192) * static_cast<size_t>(rb);
        const size_t g_b = g.qkv_gate_fused ? static_cast<size_t>(Rk.H_l * 64) * static_cast<size_t>(rb) : 0ULL;
        const size_t a_b = g.qkv_ab_fused ? static_cast<size_t>(Rk.H_l) * static_cast<size_t>(rb) : 0ULL;
        const size_t b_b = g.qkv_ab_fused ? static_cast<size_t>(Rk.H_l * 3) * static_cast<size_t>(rb) : 0ULL;
        g.qkv_w.type = tq->type;
        g.qkv_w.rows = Rk.H_l * (g.qkv_ab_fused ? 772 : (g.qkv_gate_fused ? 768 : 704));
        g.qkv_w.cols = D;
        g.qkv_w.bytes = q_b + k_b + v_b + g_b + a_b + b_b;
        if (tq->type == static_cast<uint32_t>(GgmlType::Q8_0) && (D & 127) == 0) {
          std::vector<uint8_t> raw(g.qkv_w.bytes), q8s(g.qkv_w.bytes);
          std::memcpy(raw.data(), mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb), q_b);
          std::memcpy(raw.data() + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb), k_b);
          std::memcpy(raw.data() + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb), v_b);
          if (g.qkv_gate_fused) {
            std::memcpy(raw.data() + q_b + k_b + v_b,
                        mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb), g_b);
          }
          if (g.qkv_ab_fused) {
            std::memcpy(raw.data() + q_b + k_b + v_b + g_b,
                        mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb), a_b);
            std::memcpy(raw.data() + q_b + k_b + v_b + g_b + a_b,
                        mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb), b_b);
          }
          pack_q8_0_to_q8s(raw.data(), q8s.data(), g.qkv_w.rows, D, load_threads);
          VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
          VX_CK(cudaMemcpy(g.qkv_w.ptr, q8s.data(), g.qkv_w.bytes, cudaMemcpyHostToDevice));
          g.qkv_w.type = kern::kM5TypeQ8S;
        } else {
          VX_CK_ALLOC(cudaMalloc(&g.qkv_w.ptr, g.qkv_w.bytes));
          uint8_t* dst = static_cast<uint8_t*>(g.qkv_w.ptr);
          VX_CK(cudaMemcpy(dst, mf->tensor_data(*tq) + static_cast<size_t>(Rk.h0 * 128) * static_cast<size_t>(rb),
                           q_b, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(dst + q_b, mf->tensor_data(*tk) + static_cast<size_t>(Rk.h0 * 384) * static_cast<size_t>(rb),
                           k_b, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(dst + q_b + k_b, mf->tensor_data(*tv) + static_cast<size_t>(Rk.h0 * 192) * static_cast<size_t>(rb),
                           v_b, cudaMemcpyHostToDevice));
          if (g.qkv_gate_fused) {
            VX_CK(cudaMemcpy(dst + q_b + k_b + v_b,
                             mf->tensor_data(*tg) + static_cast<size_t>(Rk.h0 * 64) * static_cast<size_t>(rb),
                             g_b, cudaMemcpyHostToDevice));
          }
          if (g.qkv_ab_fused) {
            VX_CK(cudaMemcpy(dst + q_b + k_b + v_b + g_b,
                             mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb),
                             a_b, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(dst + q_b + k_b + v_b + g_b + a_b,
                             mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb),
                             b_b, cudaMemcpyHostToDevice));
          }
        }
      } else {
        g.qkv_fused = false;
        g.qkv_gate_fused = false;
        g.qkv_ab_fused = false;
        g.attn_q = upload_row_slice(*mf, tq, Rk.h0 * 128, Rk.H_l * 128, D, "attn_q");
        g.attn_k = upload_row_slice(*mf, tk, Rk.h0 * 384, Rk.H_l * 384, D, "attn_k");
        g.attn_v = upload_row_slice(*mf, tv, Rk.h0 * 192, Rk.H_l * 192, D, "attn_v");
      }
      if (!g.qkv_gate_fused) {
        g.attn_gate = upload_row_slice(*mf, tg, Rk.h0 * 64, Rk.H_l * 64, D, "attn_gate");
      }
      g.lora_q = bind_lora_slice(Rk, pfx + "attn_q", false, Rk.h0 * 128, Rk.H_l * 128, H_gdp * 128, D, lora_matched);
      g.lora_k = bind_lora_slice(Rk, pfx + "attn_k", false, Rk.h0 * 384, Rk.H_l * 384, H_gdp * 384, D, lora_matched);
      g.lora_v = bind_lora_slice(Rk, pfx + "attn_v", false, Rk.h0 * 192, Rk.H_l * 192, H_gdp * 192, D, lora_matched);
      g.lora_gate = bind_lora_slice(Rk, pfx + "attn_gate", false, Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, lora_matched);
      g.ssm_out = upload_col_slice(*mf, find_role(*mf, pfx, "ssm_out"),
                                   Rk.h0 * 64, Rk.H_l * 64, H_gdp * 64, D, "ssm_out");
      g.ssm_out.lora_slot = bind_lora_slice(Rk, pfx + "ssm_out", true, Rk.h0 * 64, Rk.H_l * 64, D, H_gdp * 64, lora_matched);
      if (g.qkv_ab_fused) {
        g.ab_fused = false;
      } else if (ta->type == tb->type) {
        g.ab_fused = true;
        const uint64_t rb = row_bytes_checked(ta->type, D, "gdp_ab");
        if (static_cast<uint64_t>(Rk.h0 + Rk.H_l) * rb > ta->nbytes ||
            static_cast<uint64_t>(Rk.h0 + Rk.H_l) * 3ULL * rb > tb->nbytes) {
          fail("mistral5: GDP alpha/beta tensor byte size too small in layer {}", l);
        }
        const size_t a_b = static_cast<size_t>(Rk.H_l) * static_cast<size_t>(rb);
        const size_t b_b = static_cast<size_t>(Rk.H_l * 3) * static_cast<size_t>(rb);
        g.ab_w.type = ta->type;
        g.ab_w.rows = Rk.H_l * 4;
        g.ab_w.cols = D;
        g.ab_w.bytes = a_b + b_b;
        if (ta->type == static_cast<uint32_t>(GgmlType::Q8_0) && (D & 127) == 0) {
          std::vector<uint8_t> raw(g.ab_w.bytes), q8s(g.ab_w.bytes);
          std::memcpy(raw.data(), mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb), a_b);
          std::memcpy(raw.data() + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb), b_b);
          pack_q8_0_to_q8s(raw.data(), q8s.data(), g.ab_w.rows, D, load_threads);
          VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
          VX_CK(cudaMemcpy(g.ab_w.ptr, q8s.data(), g.ab_w.bytes, cudaMemcpyHostToDevice));
          g.ab_w.type = kern::kM5TypeQ8S;
        } else {
          VX_CK_ALLOC(cudaMalloc(&g.ab_w.ptr, g.ab_w.bytes));
          uint8_t* dst = static_cast<uint8_t*>(g.ab_w.ptr);
          VX_CK(cudaMemcpy(dst, mf->tensor_data(*ta) + static_cast<size_t>(Rk.h0) * static_cast<size_t>(rb),
                           a_b, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(dst + a_b, mf->tensor_data(*tb) + static_cast<size_t>(Rk.h0 * 3) * static_cast<size_t>(rb),
                           b_b, cudaMemcpyHostToDevice));
        }
      } else {
        g.ab_fused = false;
        g.ssm_alpha = upload_row_slice(*mf, ta, Rk.h0, Rk.H_l, D, "ssm_alpha");
        g.ssm_beta = upload_row_slice(*mf, tb, Rk.h0 * 3, Rk.H_l * 3, D, "ssm_beta");
      }
      g.lora_alpha = bind_lora_slice(Rk, pfx + "ssm_alpha", false, Rk.h0, Rk.H_l, H_gdp, D, lora_matched);
      g.lora_beta = bind_lora_slice(Rk, pfx + "ssm_beta", false, Rk.h0 * 3, Rk.H_l * 3, H_gdp * 3, D, lora_matched);

      // Shard conv1d weights [4, 16896] into [4, H_l * 704] matching [q_local, k_local, v_local]
      const auto* tc = find_role(*mf, pfx, "ssm_conv1d");
      const auto conv_full = dequant_tensor_f32_host(*mf, tc);
      const int full_C = H_gdp * 704;
      if (conv_full.size() < static_cast<size_t>(full_C) * 4) {
        fail("mistral5: '{}' has {} elements, expected at least {}", tc->name, conv_full.size(),
             static_cast<size_t>(full_C) * 4);
      }
      std::vector<float> conv_local(static_cast<size_t>(Rk.H_l * 704) * 4, 0.0f);
      const bool transposed = (tc->shape.size() >= 2 && tc->shape[0] != 4 && tc->shape[1] == 4);
      auto get_cw = [&](int ch, int k) -> float {
        return transposed ? conv_full[static_cast<size_t>(k) * full_C + ch]
                          : conv_full[static_cast<size_t>(ch) * 4 + k];
      };
      int dst_c = 0;
      for (int i = 0; i < Rk.H_l * 128; ++i, ++dst_c)
        for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(Rk.h0 * 128 + i, k);
      for (int i = 0; i < Rk.H_l * 384; ++i, ++dst_c)
        for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 128 + Rk.h0 * 384 + i, k);
      for (int i = 0; i < Rk.H_l * 192; ++i, ++dst_c)
        for (int k = 0; k < 4; ++k) conv_local[static_cast<size_t>(dst_c) * 4 + k] = get_cw(H_gdp * 512 + Rk.h0 * 192 + i, k);
      g.conv_w = upload_f32_slice(conv_local, 0, static_cast<int>(conv_local.size()));

      g.ssm_a = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_a"), Rk.h0, Rk.H_l);
      g.dt_bias = upload_f32_tensor(*mf, find_role(*mf, pfx, "ssm_dt.bias"), Rk.h0, Rk.H_l);
      const auto* tsn = find_role(*mf, pfx, "ssm_norm");
      const auto sn_full = dequant_tensor_f32_host(*mf, tsn);
      if (static_cast<int>(sn_full.size()) == 64) {
        std::vector<float> sn_rep(static_cast<size_t>(Rk.H_l) * 64);
        for (int h = 0; h < Rk.H_l; ++h)
          std::memcpy(sn_rep.data() + static_cast<size_t>(h) * 64, sn_full.data(), 64 * sizeof(float));
        g.ssm_norm = upload_f32_slice(sn_rep, 0, Rk.H_l * 64);
      } else if (sn_full.size() >= static_cast<size_t>(H_gdp) * 64) {
        g.ssm_norm = upload_f32_slice(sn_full, Rk.h0 * 64, Rk.H_l * 64);
      } else {
        fail("mistral5: '{}' has {} elements, expected 64 or {}", tsn->name, sn_full.size(), H_gdp * 64);
      }
    } else {
      load_mqa_block(*mf, pfx, Rk, lw.mqa, lora_matched);
    }

    if (lw.ffn_kind == model::FfnKind::DenseReLU2) {
      lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
      lw.dense.ffn_norm = upload_f32_tensor(*mf, find_role(*mf, pfx, "ffn_norm"), 0, D);
      lw.dense.ffn_up = upload_row_slice(*mf, find_role(*mf, pfx, "ffn_up"), Rk.f0, Rk.F_l, D, "ffn_up");
      lw.dense.ffn_up.lora_slot = bind_lora_slice(Rk, pfx + "ffn_up", false, Rk.f0, Rk.F_l, dense_ff, D, lora_matched);
      lw.dense.ffn_down = upload_col_slice(*mf, find_role(*mf, pfx, "ffn_down"),
                                           Rk.f0, Rk.F_l, dense_ff, D, "ffn_down");
      lw.dense.ffn_down.lora_slot = bind_lora_slice(Rk, pfx + "ffn_down", true, Rk.f0, Rk.F_l, D, dense_ff, lora_matched);
    } else if (lw.ffn_kind == model::FfnKind::MoE) {
      lw.ffn_wr = precompute_wide_res(*mf, pfx, "ffn", max_forget);
      const auto sc_raw = dequant_tensor_f32_host(*mf, find_role(*mf, pfx, "ffn_shortcut_wide_res_read"));
      if (sc_raw.size() < 3) fail("mistral5: '{}ffn_shortcut_wide_res_read' has {} elements, expected >= 3", pfx, sc_raw.size());
      for (int s = 0; s < 3; ++s) lw.sc_read_w[s] = host_sigmoid(sc_raw[static_cast<size_t>(s)]);
      load_moe_dense_part(*mf, pfx, Rk, lw.moe, lora_matched, false, l);
      Rk.max_exp_ff = std::max(Rk.max_exp_ff, lw.moe.layer_max_ff);
    }
  }

  // Global readout, vocab-sharded LM head, and optional MTP sidecar (Stage 1 / owns_head_and_mtp ONLY!)
  if (Rk.owns_head_and_mtp) {
    Rk.output_norm = upload_f32_tensor(*mf, find_role(*mf, "", "output_norm"), 0, D);
    const auto ro_raw = dequant_tensor_f32_host(*mf, find_role(*mf, "", "wide_res_readout"));
    if (ro_raw.size() < 3) fail("mistral5: 'wide_res_readout' has {} elements, expected >= 3", ro_raw.size());
    for (int s = 0; s < 3; ++s) Rk.readout_w[s] = host_sigmoid(ro_raw[static_cast<size_t>(s)]);
    const auto* t_out = find_role(*mf, "", "output", false);
    if (!t_out) t_out = find_role(*mf, "", "token_embd");
    Rk.lm_head = upload_row_slice(*mf, t_out, Rk.v0, Rk.V_l, D, "output");
    Rk.lm_head.lora_slot = bind_lora_slice(Rk, "output", false, Rk.v0, Rk.V_l, V, D, lora_matched);

    if (mtp_mf) {
      Rk.mtp.loaded = true;
      bool mtp_sc = true;
      if (const auto* kv_sc = mtp_mf->kv("mistral5_mtp.shortcut_moe")) {
        if (kv_sc->is_int()) mtp_sc = (kv_sc->as_int() != 0);
      }
      if (!find_role(*mtp_mf, "mtp.blk.0.", "ffn_shortcut_norm", false)) {
        mtp_sc = false;
      }
      Rk.mtp.shortcut_moe = mtp_sc;
      Rk.mtp.moe.shortcut_moe = mtp_sc;
      Rk.mtp.norm_e = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_e"), 0, D);
      Rk.mtp.norm_h = upload_f32_tensor(*mtp_mf, find_role(*mtp_mf, "", "mtp.norm_h"), 0, D);
      // Wave 6A Rank #2: TP-4 column-sharded mtp.proj [D, 2*D/s_world] (-50.5 MB/GPU, 4x faster MTP proj!).
      const bool shard_proj = tp_mtp_proj_enabled && !pp_hybrid &&
                              m5_can_tp_shard_mtp_proj(Rk.s_world, det_mode(), stage_p2p_nvlink(Rk.stage), D);
      Rk.mtp.proj_tp_sharded = shard_proj;
      if (shard_proj) {
        const int tot_c = 2 * D;
        Rk.mtp.proj_c0 = (Rk.s_rank * tot_c) / Rk.s_world;
        Rk.mtp.proj_nc = (((Rk.s_rank + 1) * tot_c) / Rk.s_world) - Rk.mtp.proj_c0;
        Rk.mtp.proj = upload_col_slice(*mtp_mf, find_role(*mtp_mf, "", "mtp.proj"),
                                       Rk.mtp.proj_c0, Rk.mtp.proj_nc, tot_c, D, "mtp.proj");
        Rk.mtp.proj.lora_slot = bind_lora_slice(Rk, "mtp.proj", true, Rk.mtp.proj_c0, Rk.mtp.proj_nc, D, tot_c, lora_matched);
      } else {
        Rk.mtp.proj_c0 = 0;
        Rk.mtp.proj_nc = 2 * D;
        Rk.mtp.proj = upload_row_slice(*mtp_mf, find_role(*mtp_mf, "", "mtp.proj"), 0, D, 2 * D, "mtp.proj");
        Rk.mtp.proj.lora_slot = bind_lora_slice(Rk, "mtp.proj", false, 0, D, D, 2 * D, lora_matched);
      }
      load_mqa_block(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.mqa, lora_matched);
      load_moe_dense_part(*mtp_mf, "mtp.blk.0.", Rk, Rk.mtp.moe, lora_matched, true, -1);
      Rk.max_exp_ff = std::max(Rk.max_exp_ff, Rk.mtp.moe.layer_max_ff);
      Rk.mtp.final_norm = upload_f32_tensor(*mtp_mf, find_role_any(*mtp_mf, "", {"mtp.norm", "output_norm"}), 0, D);
    }
  }

  // Allocate per-slot non-KV state pools (MQA/MTP KV caches are allocated in allocate_all_ranks_kv_cache()).
  if (Rk.n_gdp_local > 0) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S, static_cast<size_t>(cfg.max_requests) * Rk.n_gdp_local * Rk.H_l * 64 * 128 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv, static_cast<size_t>(cfg.max_requests) * Rk.n_gdp_local * 3 * Rk.H_l * 704 * sizeof(float)));
  }
  if (Rk.owns_head_and_mtp) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_final, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_h_mtp, static_cast<size_t>(cfg.max_requests) * D * sizeof(float)));
  }
  if (mtp_mf || remote_pp_has_mtp || d2_want_live || (is_remote_head && cfg.draft_depth > 0)) {
    // Speculative verify temporary state snapshots use flat row index `chain_offs[ci] + t` (0..max_ver_rows-1).
    // Eliminates unused (max_ver_chains * max_verify_chain) padding (saves 176 MB/GPU at C=16 -> 100% VRAM + graph=on!).
    const int chain_cap = (max_verify_chain > 8) ? (W >= 4 ? 4 : (W >= 2 ? 2 : 1)) : 16;
    Rk.max_ver_chains = std::min(cfg.max_requests, chain_cap);
    const int want_ver_rows = (max_verify_chain > 8)
                                  ? (Rk.max_ver_chains * max_verify_chain)
                                  : std::max(max_verify_chain, std::min(kLl8MaxRows, Rk.max_ver_chains * 4));
    Rk.max_ver_rows = std::min(Rk.buf_rows, want_ver_rows);
    if (Rk.n_gdp_local > 0) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_S_ver,
                             static_cast<size_t>(Rk.max_ver_rows) * Rk.n_gdp_local * Rk.H_l * 64 * 128 * sizeof(float)));
      // Frontier A9: Pin recurrent GDP state (Rk.d_gdp_S, ~18 MiB) in A100 40 MiB persisting L2 cache
      // so streaming 422B MoE expert weights never evict hot GDP states across 36 GDP layers!
      {
        int cc_maj_l2 = 0, max_persist_l2 = 0, max_win_l2 = 0;
        (void)cudaDeviceGetAttribute(&cc_maj_l2, cudaDevAttrComputeCapabilityMajor, Rk.dev);
        (void)cudaDeviceGetAttribute(&max_persist_l2, cudaDevAttrMaxPersistingL2CacheSize, Rk.dev);
        (void)cudaDeviceGetAttribute(&max_win_l2, cudaDevAttrMaxAccessPolicyWindowSize, Rk.dev);
        if (cc_maj_l2 >= 8 && max_persist_l2 > 0 && max_win_l2 > 0 && Rk.stream != nullptr && Rk.d_gdp_S != nullptr) {
          const size_t gdp_s_bytes =
              static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64ULL * 128ULL * sizeof(float);
          const size_t want_persist = std::min<size_t>(static_cast<size_t>(max_persist_l2), 16ULL << 20);
          if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want_persist) == cudaSuccess) {
            cudaStreamAttrValue sattr{};
            sattr.accessPolicyWindow.base_ptr = Rk.d_gdp_S;
            sattr.accessPolicyWindow.num_bytes =
                std::min<size_t>(static_cast<size_t>(max_win_l2), std::min<size_t>(gdp_s_bytes, want_persist));
            sattr.accessPolicyWindow.hitRatio = 1.0f;
            sattr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            sattr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            (void)cudaStreamSetAttribute(Rk.stream, cudaStreamAttributeAccessPolicyWindow, &sattr);
          }
          (void)cudaGetLastError();
        }
      }
      if (fused_gdp_conv_enabled && !det_mode()) {
        // Wave 6A Rank #6: compact 1x raw qkv_in verify pool (3x smaller than 3x conv_ver_pool, saves 9 MB/GPU!).
        VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_qkv_ver,
                               static_cast<size_t>(Rk.max_ver_rows) * Rk.n_gdp_local * Rk.H_l * 704 * sizeof(float)));
      } else {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_conv_ver,
                               static_cast<size_t>(Rk.max_ver_rows) * Rk.n_gdp_local * 3 * Rk.H_l * 704 * sizeof(float)));
      }
    }
    if (Rk.owns_head_and_mtp) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final_ver,
                             static_cast<size_t>(Rk.max_ver_rows) * D * sizeof(float)));
    }
  }

  // Determine whether this rank has any local DenseReLU2 layers or non-NM MoE layers
  {
    bool any_moe = false;
    bool all_nm = true;
    bool any_dense = false;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::DenseReLU2) {
        any_dense = true;
      } else if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        any_moe = true;
        if (!Rk.layers[static_cast<size_t>(l)].moe.w_dn_neuron_major) all_nm = false;
      }
    }
    if (Rk.mtp.loaded) {
      any_moe = true;
      if (!Rk.mtp.moe.w_dn_neuron_major) all_nm = false;
    }
    Rk.all_local_moe_nm = any_moe && all_nm;
    Rk.has_dense_ffn_local = any_dense;
  }

  // Allocate activation scratch buffers
  const int br = Rk.buf_rows;
  if (!pp_multi || (Rk.stage == 0 && pp_owns_entry()) || (Rk.owns_head_and_mtp && mtp_mf)) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_emb, static_cast<size_t>(br) * D * sizeof(float)));
  }
  VX_CK_ALLOC(cudaMalloc(&Rk.d_streams, static_cast<size_t>(br) * 3 * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_x_mix, static_cast<size_t>(br) * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_x_sc, static_cast<size_t>(br) * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_x_ffn, static_cast<size_t>(br) * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_qkv_conv, static_cast<size_t>(br) * Rk.H_l * 704 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_z_gate, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_a_buf, static_cast<size_t>(br) * Rk.H_l * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_b_buf, static_cast<size_t>(br) * Rk.H_l * 3 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_u_gdp, static_cast<size_t>(br) * Rk.H_l * 64 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_q_mqa, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_k_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_v_mqa, static_cast<size_t>(br) * 256 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_attn_out, static_cast<size_t>(br) * Rk.Q_l * 256 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx_raw, static_cast<size_t>(br) * idx_D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_k_idx, static_cast<size_t>(br) * idx_D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_q_ln, static_cast<size_t>(br) * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_q, static_cast<size_t>(br) * idx_H * idx_D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_w, static_cast<size_t>(br) * idx_H * sizeof(float)));
  // Pre-allocate fixed-address graph-only DSA scratch for kLl8MaxRows when sparse attention can trigger
  // and table stays within the 64 MiB cap (larger contexts allocate lazily in ensure_dsa_graph_scratch).
  if (!pp_multi && (Rk.n_mqa_local > 0 || (Rk.owns_head_and_mtp && mtp_mf)) && cfg.max_context > idx_topk) {
    const size_t sc_b = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context) * sizeof(float);
    const size_t tk_b = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk) * sizeof(int32_t);
    if (sc_b <= (64ULL << 20)) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores_graph, sc_b));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk_graph, tk_b));
      VX_CK(cudaMemset(Rk.d_idx_topk_graph, 0, tk_b));
    }
  }
  const size_t split_attn_slots = std::max<size_t>(static_cast<size_t>(std::max(cfg.max_rows, 64)) * 16ULL,
                                                   static_cast<size_t>(br));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_split_attn, split_attn_slots * static_cast<size_t>(Rk.Q_l) * 258ULL * sizeof(float)));
  const int eff_f_l = Rk.has_dense_ffn_local ? Rk.F_l : 0;
  const int ff_h_cols = std::max(1, std::max(eff_f_l, Rk.SF_l));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_ff_h, static_cast<size_t>(br) * static_cast<size_t>(ff_h_cols) * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_router_logits, static_cast<size_t>(br) * E * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_top_w, static_cast<size_t>(br) * K_top * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_z_in, static_cast<size_t>(br) * D_lat * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_z_norm, static_cast<size_t>(br) * D_lat * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_u_routed, static_cast<size_t>(br) * D * sizeof(float)));
  if (Rk.owns_head_and_mtp) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_h_final, static_cast<size_t>(br) * D * sizeof(float)));
    if (mtp_mf) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_cat, static_cast<size_t>(br) * 2 * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_x, static_cast<size_t>(br) * D * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_res, static_cast<size_t>(br) * D * sizeof(float)));
    }
  }
  if (pp_hybrid && (Rk.rank == 0 || Rk.rank == s1_beg())) {
    const size_t pp_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_streams[p], pp_bytes));
    }
  } else if (pp_multi) {
    // Split RX (s_rank == 0) and TX (s_rank == s_world - 1) staging buffers on multi-GPU stages so
    // lead GPU 0 does not carry both incoming and outgoing PP double-buffers (+66..99 MiB headroom!).
    const size_t pp_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
    const bool need_in = (Rk.s_rank == 0) && (Rk.stage > 0);
    const bool need_out = (Rk.s_rank == Rk.s_world - 1) &&
                          ((Rk.stage + 1 < static_cast<int>(stages.size())) || !pp_owns_exit());
    for (int p = 0; p < 2; ++p) {
      if (need_in) VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_streams[p], pp_bytes));
      if (need_out) VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_out[p], pp_bytes));
    }
  }
  if (pp_multi) {
    const size_t pp_f16_bytes = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(__half);
    const bool need_tx_f16 = !pp_owns_exit() && !stages.empty() && (Rk.rank == stages.back()->tx_rank());
    const bool need_rx_f16 = !pp_owns_entry() && !stages.empty() && (Rk.stage == 0) &&
                             (Rk.s_rank == 0 || !stages[0]->p2p_all);
    if (need_tx_f16 || need_rx_f16) {
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_f16[p], pp_f16_bytes));
        if (need_tx_f16) VX_CK_ALLOC(cudaMalloc(&Rk.d_pp_ovf[p], sizeof(uint32_t)));
      }
    }
  }
  const size_t ar_elems = static_cast<size_t>(br) * (D_lat + D);
  VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_buf, ar_elems * sizeof(float)));
  if (Rk.s_world > 1) {
    const size_t rs_elems = std::max(
        (ar_elems + static_cast<size_t>(Rk.s_world) - 1ULL) / static_cast<size_t>(Rk.s_world),
        (static_cast<size_t>(br) * static_cast<size_t>(D) * 2ULL + static_cast<size_t>(Rk.s_world) - 1ULL) /
            static_cast<size_t>(Rk.s_world));
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f16[p], ar_elems * sizeof(__half)));
      if (stage_p2p_nvlink(Rk.stage) && rs_ag_ar_enabled && Rk.s_world == 4) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_rs_f16[p], rs_elems * sizeof(__half)));
      }
      if (cfg.exact_mode || cfg.reproducible) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_ar_f32[p], ar_elems * sizeof(float)));
      }
    }
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_ar_buf, ar_elems * sizeof(float), cudaHostAllocPortable));
  }
  const int mtp_k_q8 = (Rk.owns_head_and_mtp && mtp_mf) ? (2 * D) : 0;
  const int max_k_q8 = std::max({D, eff_f_l, Rk.SF_l, Rk.Q_l * 256, mtp_k_q8});
  const size_t q8_x_bytes = std::max<size_t>(
      static_cast<size_t>(br) * static_cast<size_t>((max_k_q8 + 31) / 32) * size_t{36},
      m5_hilo_x_scratch_bytes(kLl8MaxRows, max_k_q8));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_q8_x, q8_x_bytes));
  if (!Rk.is_ep_aux) {
    const int max_k_sh = std::max(D, Rk.SF_l);
    const size_t q8_sh_bytes = std::max<size_t>(
        static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>((max_k_sh + 31) / 32) * size_t{36},
        m5_hilo_x_scratch_bytes(kLl8MaxRows, max_k_sh));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_q8_x_shared, q8_sh_bytes));
  }

  // MoE grouped VTQ scratch: on all-VTQ_NM stages in fast prefill mode, d_exp_h stores pre-activated FP16
  // (2 B/elem instead of 4 B/elem), halving both HBM traffic and VRAM (70 MiB @ mb=512, 105 MiB @ mb=768,
  // 140 MiB @ mb=1024 in 1 single pass on 16 GiB V100s!). For R<=64 decode/verify it still fits FP32 (<=18 MiB).
  if (Rk.max_exp_ff <= 0) Rk.max_exp_ff = std::max(128, exp_ff);
  const char* res_cb_env = std::getenv("VX_M5_RES_CUBLAS");
  const bool force_res_cublas = (res_cb_env && res_cb_env[0] == '1' && res_cb_env[1] == '\0');
  const char* hf16_env = std::getenv("VX_M5_VTQ_NM_HF16");
  const bool want_nm_hf16 = !(hf16_env && hf16_env[0] == '0' && hf16_env[1] == '\0');
  Rk.exp_h_is_f16_prefill = Rk.all_local_moe_nm && !det_mode() && vtq_prefill_f16 && !force_res_cublas &&
                            want_nm_hf16 && kern::m5_vtq_bm64_enabled() &&
                            ((Rk.max_exp_ff & 63) == 0) && ((D_lat & 127) == 0);
  const size_t h_elem_bytes = Rk.exp_h_is_f16_prefill ? sizeof(__half) : sizeof(float);
  size_t vf_sc = 0, vt_sc = 0;
  VX_CK(cudaMemGetInfo(&vf_sc, &vt_sc));
  int cap_limit = (!pp_hybrid && br > 1024 && Rk.s_world >= 4) ? 20480 : 10240;
  if (vt_sc <= (20ULL << 30)) {
    const int byte_cap = std::max(
        std::max(64 * K_top, 1024),
        static_cast<int>((144ULL << 20) / (static_cast<size_t>(Rk.max_exp_ff) * h_elem_bytes)));
    cap_limit = std::min(cap_limit, byte_cap);
  } else if (Rk.max_exp_ff > 4096) {
    const int byte_cap = std::max(
        std::max(64 * K_top, 1024),
        static_cast<int>((288ULL << 20) / (static_cast<size_t>(Rk.max_exp_ff) * h_elem_bytes)));
    cap_limit = std::min(cap_limit, byte_cap);
  }
  Rk.max_cells_cap = std::min(br * K_top, cap_limit);
  Rk.bucket_cells_cap = std::max(Rk.max_cells_cap, br * K_top);
  Rk.det_cells_cap = std::min(Rk.max_cells_cap, 64 * K_top);
  VX_CK_ALLOC(cudaMalloc(&Rk.d_z_xq, static_cast<size_t>(br) * (D_lat >> 7) * sizeof(kern::VtqAct128)));
  if (cfg.exact_mode) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f32, static_cast<size_t>(br) * D_lat * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h_rot, static_cast<size_t>(Rk.max_cells_cap) * Rk.max_exp_ff * sizeof(float)));
  }
  const size_t h_prefill_bytes = static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(Rk.max_exp_ff) * h_elem_bytes;
  const size_t h_decode_bytes =
      static_cast<size_t>(std::min(Rk.max_cells_cap, 64 * K_top)) * static_cast<size_t>(Rk.max_exp_ff) * sizeof(float);
  Rk.exp_h_bytes = std::max(h_prefill_bytes, h_decode_bytes);
  Rk.max_cells_cap_f32 = std::max(
      1, static_cast<int>(Rk.exp_h_bytes / (static_cast<size_t>(std::max(1, Rk.max_exp_ff)) * sizeof(float))));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_h, Rk.exp_h_bytes));
  if (Rk.exp_h_is_f16_prefill) {
    // Eagerly allocate tiny ~1.5 MiB d_z_rot_f16 so FusedRelu2F16 prefill never fails lazily on tight VRAM!
    VX_CK_ALLOC(cudaMalloc(&Rk.d_z_rot_f16, static_cast<size_t>(br) * static_cast<size_t>(D_lat) * sizeof(__half)));
    Rk.vtq_f16_z_tried = true;
  }
  if (!Rk.all_local_moe_nm) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_hq, static_cast<size_t>(Rk.max_cells_cap) * (Rk.max_exp_ff >> 7) * sizeof(kern::VtqAct128)));
  }
  if (det_mode()) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_out, static_cast<size_t>(Rk.det_cells_cap) * D_lat * sizeof(float)));
  }
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_up, static_cast<size_t>(E) * sizeof(uint64_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ptrs_down, static_cast<size_t>(E) * sizeof(uint64_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_starts, static_cast<size_t>(E + 1) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_cold_starts, static_cast<size_t>(2 * E) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_row, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_w, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_counts, 2 * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_ff_active, static_cast<size_t>(E) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_exp_cell_nb, static_cast<size_t>(Rk.bucket_cells_cap) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_epoch, sizeof(uint32_t)));
  const uint32_t init_ll8_epoch = 1u;
  VX_CK(cudaMemcpy(Rk.d_ll8_epoch, &init_ll8_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_row_bars, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5RowBar)));
  VX_CK(cudaMemset(Rk.d_row_bars, 0, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5RowBar)));
  if (Rk.n_gdp_local > 0) {
    const size_t gdp_bar_bytes =
        static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(std::max(1, Rk.H_l)) * sizeof(kern::M5GdpNormBar);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_gdp_norm_bar, gdp_bar_bytes));
    VX_CK(cudaMemset(Rk.d_gdp_norm_bar, 0, gdp_bar_bytes));
  }
  VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_val, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_idx, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_lm_blk_zsum, static_cast<size_t>(kLl8MaxRows) * 1024 * sizeof(float)));

  VX_CK_ALLOC(cudaMalloc(&Rk.d_slot_ids, static_cast<size_t>(br) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_pos_ids, static_cast<size_t>(br) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_slots, static_cast<size_t>(br) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_offs, static_cast<size_t>(br) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_chain_lens, static_cast<size_t>(br) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_emb_ver, static_cast<size_t>(kLl8MaxRows) * D * sizeof(float)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_pos_ids, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_root_tok, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_chain_toks, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_chain_probs, static_cast<size_t>(kLl8MaxRows) * sizeof(float)));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_chain_toks, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_chain_probs, static_cast<size_t>(kLl8MaxRows) * sizeof(float), cudaHostAllocPortable));
  if (Rk.owns_head_and_mtp && mtp_mf) {
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_root_pos, sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_seed, sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_params, 4 * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_n, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_toks, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_sampled_probs, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(double)));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_sampled_n, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_sampled_toks, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_mtp_sampled_probs, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(double), cudaHostAllocPortable));
  }

  // Logits & zero-copy GPU Top-K / grammar / penalty scratch (Stage 1 / owns_head_and_mtp ONLY!)
  if (Rk.owns_head_and_mtp) {
    Rk.logits_rows_cap = std::min(br, kLl8MaxRows);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_logits, static_cast<size_t>(Rk.logits_rows_cap) * Rk.V_l * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_val, static_cast<size_t>(br) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_argmax_zsum, static_cast<size_t>(br) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_mask_words,
                           static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(mask_stride_words) * sizeof(uint32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_pen_desc, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5PenaltyDesc)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_inv_t, static_cast<size_t>(kLl8MaxRows) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_stats, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5TopKStats)));
    const size_t tk_slots = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(kern::kM5TopKParts);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_part_vals, tk_slots * static_cast<size_t>(kMaxGpuTopK) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_part_ids, tk_slots * static_cast<size_t>(kMaxGpuTopK) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_part_cnt, tk_slots * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_topk_part_stats, tk_slots * sizeof(kern::M5TopKStats)));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_stats, static_cast<size_t>(kLl8MaxRows) * sizeof(kern::M5TopKStats),
                              cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_logits_pinned,
                              static_cast<size_t>(Rk.logits_rows_cap) * static_cast<size_t>(Rk.V_l) * sizeof(float),
                              cudaHostAllocPortable));
  }
  VX_CK_ALLOC(cudaMalloc(&Rk.d_trace7, 7 * sizeof(float)));

  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_ids, static_cast<size_t>(br) * K_top * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_top_w, static_cast<size_t>(br) * K_top * sizeof(float), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_val, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_idx, static_cast<size_t>(br) * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_argmax_zsum, static_cast<size_t>(br) * sizeof(float), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_vals, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(float), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_ids, static_cast<size_t>(kLl8MaxRows) * kMaxGpuTopK * sizeof(int32_t), cudaHostAllocPortable));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_topk_cnt, static_cast<size_t>(kLl8MaxRows) * sizeof(int32_t), cudaHostAllocPortable));
  for (int p = 0; p < 2; ++p) {
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_up[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ptrs_down[p], static_cast<size_t>(E) * sizeof(uint64_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_starts[p], static_cast<size_t>(E + 1) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_counts[p], 2 * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_row[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_w[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(float), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_ff_active[p], static_cast<size_t>(E) * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_exp_cell_nb[p], static_cast<size_t>(Rk.max_cells_cap) * sizeof(int32_t), cudaHostAllocPortable));
  }
  const size_t zc_bytes = static_cast<size_t>(RankCtx::kZcMetaSlots) * sizeof(RankCtx::ZcMetaSlot);
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_zc_meta, zc_bytes, cudaHostAllocPortable));
  VX_CK_ALLOC(cudaMalloc(&Rk.d_zc_meta, zc_bytes));
  VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_ptrs,
                            static_cast<size_t>(RankCtx::kPromoPtrSlots) * 2u * sizeof(uint64_t),
                            cudaHostAllocPortable));
  Rk.promo_ptr_pos = 0;
}


void Mistral5Engine::Impl::swizzle_experts_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                              MoeLayerWeights& m, int le_beg, int le_count,
                              uint8_t* dst_up, uint8_t* dst_down) {
  if (le_count <= 0 || m.layer_max_ff <= 0) return;
  const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
  const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
  const uint8_t* src_up_base = src_mf.tensor_data(*tu);
  const uint8_t* src_dn_base = src_mf.tensor_data(*td);
  const int lff = m.layer_max_ff;
  const int nt = std::min(load_threads, le_count);
  auto worker = [&](int tid) {
    for (int i = tid; i < le_count; i += nt) {
      const int ge = m.e0 + le_beg + i;
      const uint8_t* su = src_up_base + m.gguf_up_off[static_cast<size_t>(ge)];
      const uint8_t* sd = src_dn_base + m.gguf_dn_off[static_cast<size_t>(ge)];
      uint8_t* du = dst_up + static_cast<size_t>(i) * m.up_exp_bytes;
      uint8_t* dd = dst_down + static_cast<size_t>(i) * m.down_exp_bytes;
      const int nb_up = D_lat >> 7;
      const int nb_dn = lff >> 7;
      const int64_t rs_up = static_cast<int64_t>(nb_up) * quant::vtq::block_bytes(m.vtype_up);
      const int64_t rs_dn = static_cast<int64_t>(nb_dn) * quant::vtq::block_bytes(m.vtype_down);
      quant::vtq::pack_vtq_matrix_qp(m.vtype_up, su, rs_up, du, lff, nb_up);
      if (m.w_dn_neuron_major) {
        m5_pack_vtq_nm_to_qp_host(m.vtype_down, sd, dd, lff, D_lat >> 7);
      } else {
        quant::vtq::pack_vtq_matrix_qp(m.vtype_down, sd, rs_dn, dd, D_lat, nb_dn);
      }
    }
  };
  run_parallel_slices(nt, [&](int tid, int /*n*/) { worker(tid); });
}


void Mistral5Engine::Impl::swizzle_experts_list_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                                   const MoeLayerWeights& m, const std::vector<int>& les,
                                   const std::vector<uint64_t>& dst_up_offs,
                                   const std::vector<uint64_t>& dst_dn_offs,
                                   uint8_t* dst_up, uint8_t* dst_down) {
  const int n_items = static_cast<int>(les.size());
  if (n_items <= 0) return;
  const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
  const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
  const uint8_t* src_up_base = src_mf.tensor_data(*tu);
  const uint8_t* src_dn_base = src_mf.tensor_data(*td);
  const int nb_up = D_lat >> 7;
  const int64_t rs_up = static_cast<int64_t>(nb_up) * quant::vtq::block_bytes(m.vtype_up);
  const int nt = std::min(load_threads, n_items);
  auto worker = [&](int tid) {
    for (int i = tid; i < n_items; i += nt) {
      const int le = les[static_cast<size_t>(i)];
      const int ffe = m.exp_ff_loc(le);
      if (ffe <= 0) continue;
      const int ge = m.e0 + le;
      const uint8_t* su = src_up_base + m.gguf_up_off[static_cast<size_t>(ge)];
      const uint8_t* sd = src_dn_base + m.gguf_dn_off[static_cast<size_t>(ge)];
      uint8_t* du = dst_up + dst_up_offs[static_cast<size_t>(i)];
      uint8_t* dd = dst_down + dst_dn_offs[static_cast<size_t>(i)];
      const int nb_dn = ffe >> 7;
      const int64_t rs_dn = static_cast<int64_t>(nb_dn) * quant::vtq::block_bytes(m.vtype_down);
      quant::vtq::pack_vtq_matrix_qp(m.vtype_up, su, rs_up, du, ffe, nb_up);
      if (m.w_dn_neuron_major) {
        m5_pack_vtq_nm_to_qp_host(m.vtype_down, sd, dd, ffe, D_lat >> 7);
      } else {
        quant::vtq::pack_vtq_matrix_qp(m.vtype_down, sd, rs_dn, dd, D_lat, nb_dn);
      }
    }
  };
  run_parallel_slices(nt, [&](int tid, int /*n*/) { worker(tid); });
}


void Mistral5Engine::Impl::copy_experts_raw_parallel(const gguf::ModelFiles& src_mf, const std::string& pfx,
                               const MoeLayerWeights& m, uint8_t* dst_up, uint8_t* dst_down,
                               int target_numa_node) {
  if (m.E_l <= 0) return;
  const auto* tu = find_role(src_mf, pfx, "ffn_up_exps");
  const auto* td = find_role(src_mf, pfx, "ffn_down_exps");
  const uint64_t u_base = m.gguf_up_off[static_cast<size_t>(m.e0)];
  const uint64_t d_base = m.gguf_dn_off[static_cast<size_t>(m.e0)];
  const uint8_t* src_up = src_mf.tensor_data(*tu) + u_base;
  const uint8_t* src_dn = src_mf.tensor_data(*td) + d_base;
  const int nt = std::min(load_threads, m.E_l);
  auto worker = [&](int tid, int n) {
    M5ScopedNumaPin numa_pin(target_numa_node);
    const int e_beg = (tid * m.E_l) / n;
    const int e_end = ((tid + 1) * m.E_l) / n;
    if (e_beg >= e_end) return;
    const uint64_t u0 = m.gguf_up_off[static_cast<size_t>(m.e0 + e_beg)] - u_base;
    const uint64_t u1 = m.gguf_up_off[static_cast<size_t>(m.e0 + e_end)] - u_base;
    const uint64_t d0 = m.gguf_dn_off[static_cast<size_t>(m.e0 + e_beg)] - d_base;
    const uint64_t d1 = m.gguf_dn_off[static_cast<size_t>(m.e0 + e_end)] - d_base;
    if (u1 > u0) std::memcpy(dst_up + u0, src_up + u0, static_cast<size_t>(u1 - u0));
    if (d1 > d0) std::memcpy(dst_down + d0, src_dn + d0, static_cast<size_t>(d1 - d0));
#if defined(__linux__)
    // The copy is in RAM now: unmap the file pages just read. They stay in the page cache, but the kernel can reclaim
    // them at once instead of counting tens of GB as recently used by this process.
    auto drop_src_pages = [](const uint8_t* p, uint64_t len) {
      const uintptr_t pg = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
      const uintptr_t a0 = (reinterpret_cast<uintptr_t>(p) + pg - 1u) & ~(pg - 1u);
      const uintptr_t a1 = (reinterpret_cast<uintptr_t>(p) + static_cast<uintptr_t>(len)) & ~(pg - 1u);
      if (a1 > a0) (void)::madvise(reinterpret_cast<void*>(a0), static_cast<size_t>(a1 - a0), MADV_DONTNEED);
    };
    drop_src_pages(src_up + u0, u1 - u0);
    drop_src_pages(src_dn + d0, d1 - d0);
#endif
  };
  run_parallel_slices(nt, worker);
}


void Mistral5Engine::Impl::upload_full_resident_moe_layer(RankCtx& Rk, const gguf::ModelFiles& src_mf,
                                                          const std::string& pfx, MoeLayerWeights& m,
                                                          std::vector<uint8_t>& tmp_up,
                                                          std::vector<uint8_t>& tmp_dn,
                                                          uint64_t& out_res_bytes) {
  VX_CK(cudaSetDevice(Rk.dev));
  m.all_live_resident = true;
  m.has_remote = false;
  m.remote_exp.clear();
  m.n_res = m.E_l;
  if (!m.is_ragged) {
    if (m.E_l > 0 && m.layer_max_ff > 0) {
      const size_t ub = static_cast<size_t>(m.E_l) * m.up_exp_bytes;
      const size_t db = static_cast<size_t>(m.E_l) * m.down_exp_bytes;
      tmp_up.resize(ub);
      tmp_dn.resize(db);
      swizzle_experts_parallel(src_mf, pfx, m, 0, m.E_l, tmp_up.data(), tmp_dn.data());
      VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
      VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
      VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), ub, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), db, cudaMemcpyHostToDevice));
      out_res_bytes += ub + db;
    }
    return;
  }
  // Compact zero-fragmentation VRAM slabs + device lookup tables for 100%-resident ragged layers (CUDA-Graph safe!).
  m.static_up_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);
  m.static_dn_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);
  std::vector<int32_t> h_ff_loc(static_cast<size_t>(m.E_l), 0);
  std::vector<int> live_les;
  std::vector<uint64_t> live_uoffs;
  std::vector<uint64_t> live_doffs;
  live_les.reserve(static_cast<size_t>(m.E_l));
  live_uoffs.reserve(static_cast<size_t>(m.E_l));
  live_doffs.reserve(static_cast<size_t>(m.E_l));
  uint64_t ub = 0, db = 0;
  for (int le = 0; le < m.E_l; ++le) {
    const int ffe = m.exp_ff_loc(le);
    h_ff_loc[static_cast<size_t>(le)] = ffe;
    if (ffe <= 0) continue;
    m.static_up_off[static_cast<size_t>(le)] = ub;
    m.static_dn_off[static_cast<size_t>(le)] = db;
    live_les.push_back(le);
    live_uoffs.push_back(ub);
    live_doffs.push_back(db);
    ub += static_cast<uint64_t>(m.exp_up_bytes_loc(le));
    db += static_cast<uint64_t>(m.exp_dn_bytes_loc(le));
  }
  if (ub > 0 && db > 0) {
    tmp_up.resize(static_cast<size_t>(ub));
    tmp_dn.resize(static_cast<size_t>(db));
    swizzle_experts_list_parallel(src_mf, pfx, m, live_les, live_uoffs, live_doffs,
                                  tmp_up.data(), tmp_dn.data());
    VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, static_cast<size_t>(ub)));
    VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, static_cast<size_t>(db)));
    VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), static_cast<size_t>(ub), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), static_cast<size_t>(db), cudaMemcpyHostToDevice));
    out_res_bytes += ub + db;
  }
  if (m.E_l > 0) {
    VX_CK_ALLOC(cudaMalloc(&m.d_exp_ff_loc, static_cast<size_t>(m.E_l) * sizeof(int32_t)));
    VX_CK_ALLOC(cudaMalloc(&m.d_vram_up_off, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&m.d_vram_dn_off, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
    VX_CK(cudaMemcpy(m.d_exp_ff_loc, h_ff_loc.data(), static_cast<size_t>(m.E_l) * sizeof(int32_t),
                     cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(m.d_vram_up_off, m.static_up_off.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t),
                     cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(m.d_vram_dn_off, m.static_dn_off.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t),
                     cudaMemcpyHostToDevice));
  }
}

void Mistral5Engine::Impl::load_rank_experts(RankCtx& Rk, uint64_t& out_total_bytes, uint64_t& out_res_bytes) {
  VX_CK(cudaSetDevice(Rk.dev));
  struct MoeRef {
    const gguf::ModelFiles* src_mf;
    std::string pfx;
    MoeLayerWeights* m;
    bool is_mtp;
  };
  std::vector<MoeRef> refs;
  for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
    if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
      refs.push_back({mf, std::format("blk.{}.", l), &Rk.layers[static_cast<size_t>(l)].moe, false});
    }
  }
  int mtp_ref_idx = -1;
  if (Rk.mtp.loaded) {
    mtp_ref_idx = static_cast<int>(refs.size());
    refs.push_back({mtp_mf.get(), "mtp.blk.0.", &Rk.mtp.moe, true});
  }
  if (refs.empty()) return;

  const int n_refs = static_cast<int>(refs.size());
  size_t max_up_b = 0, max_dn_b = 0;
  uint64_t total_need = 0;
  std::vector<uint64_t> ref_up_b(static_cast<size_t>(n_refs), 0ULL);
  std::vector<uint64_t> ref_dn_b(static_cast<size_t>(n_refs), 0ULL);
  bool any_ragged_or_nonunif = false;
  int first_ff = -1;
  uint64_t first_pair_b = 0ULL;
  for (int i = 0; i < n_refs; ++i) {
    const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
    max_up_b = std::max(max_up_b, m.up_exp_bytes);
    max_dn_b = std::max(max_dn_b, m.down_exp_bytes);
    const uint64_t ub = m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_up_off[static_cast<size_t>(m.e0)];
    const uint64_t db = m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_dn_off[static_cast<size_t>(m.e0)];
    ref_up_b[static_cast<size_t>(i)] = ub;
    ref_dn_b[static_cast<size_t>(i)] = db;
    total_need += ub + db;
    if (m.is_ragged) any_ragged_or_nonunif = true;
    if (first_ff < 0) first_ff = m.layer_max_ff;
    else if (m.layer_max_ff != first_ff) any_ragged_or_nonunif = true;
    const uint64_t pair_b = static_cast<uint64_t>(m.up_exp_bytes) + static_cast<uint64_t>(m.down_exp_bytes);
    if (pair_b > 0ULL) {
      if (first_pair_b == 0ULL) first_pair_b = pair_b;
      else if (pair_b != first_pair_b) any_ragged_or_nonunif = true;
    }
  }
  out_total_bytes = total_need;

  size_t vram_free = 0, vram_total = 0;
  VX_CK(cudaMemGetInfo(&vram_free, &vram_total));
  const uint64_t lazy_res_b = static_cast<uint64_t>(lazy_prefill_scratch_reserve_bytes(Rk));
  uint64_t budget = compute_m5_usable_vram_after_wddm(Rk.dev, vram_free, vram_total, cfg.vram_margin_gb, lazy_res_b);
  if (cfg.expert_vram_gb >= 0.0) {
    const uint64_t cap = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
    budget = std::min(budget, cap);
  }

  const bool need_offload = (total_need > budget);
  M5CpuMoePool* rank_cpu_moe = nullptr;
  if (need_offload) {
    rank_cpu_moe = ensure_cpu_moe(ranks[0].dev, cfg.prefill_only);
    const size_t stage_up_one = std::max<size_t>(max_up_b, 256ULL);
    const size_t stage_dn_one = std::max<size_t>(max_dn_b, 256ULL);
    // Double-buffered raw+swizzled staging pool for S3 prefill streaming + 1-expert async promotion buffer
    // + lead-rank d_cpu_z_out & d_q8_x_route reserve!
    int per_buf = 8;
    while (per_buf > 2 &&
           static_cast<uint64_t>(4 * per_buf + 1) * (stage_up_one + stage_dn_one) >
               std::max<uint64_t>(budget / 4, 32ULL << 20)) {
      per_buf /= 2;
    }
    Rk.stage_slots_per_buf = per_buf;
    const size_t sb_u = static_cast<size_t>(per_buf) * stage_up_one;
    const size_t sb_d = static_cast<size_t>(per_buf) * stage_dn_one;
    Rk.stage_up_buf_bytes = sb_u;
    Rk.stage_dn_buf_bytes = sb_d;
    uint64_t route_cb_res = 0ULL;
    if (!det_mode() && Rk.cublas.usable && (Rk.s_rank == 0)) {
      const int eff_pf_rows = (pp_hybrid || pp_multi) ? std::min(Rk.buf_rows, pp_buf_rows) : Rk.buf_rows;
      route_cb_res =
          static_cast<uint64_t>(std::max(E, D_lat)) * static_cast<uint64_t>(D) * sizeof(__half) +
          static_cast<uint64_t>(eff_pf_rows) * static_cast<uint64_t>(D) * sizeof(__half) +
          (16ULL << 20);
    }
    const uint64_t cpu_z_res =
        (Rk.s_rank == 0)
            ? (static_cast<uint64_t>(Rk.buf_rows) * static_cast<uint64_t>(D_lat) * sizeof(float) +
               static_cast<uint64_t>(Rk.buf_rows) * static_cast<uint64_t>((D + 31) / 32) * 36ULL +
               route_cb_res)
            : 0ULL;
    const uint64_t stage_b =
        static_cast<uint64_t>(4 * per_buf + 1) * (stage_up_one + stage_dn_one) + cpu_z_res;
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_up[p], sb_u));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down[p], sb_d));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_up[p], sb_u));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_down[p], sb_d));
      // Write-Combined pinned staging bypasses CPU cache RFO traffic (~2x higher streaming write BW!).
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_up[p], sb_u, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_down[p], sb_d, cudaHostAllocPortable | cudaHostAllocWriteCombined));
    }
    VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_up, stage_up_one));
    VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_down, stage_dn_one));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_up, stage_up_one, cudaHostAllocPortable | cudaHostAllocWriteCombined));
    VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_down, stage_dn_one, cudaHostAllocPortable | cudaHostAllocWriteCombined));
    budget = (budget > stage_b) ? (budget - stage_b) : 0ULL;
  }

  std::vector<uint8_t> tmp_up;
  std::vector<uint8_t> tmp_dn;
  const std::vector<int> empty_nodes;
  const std::vector<int>& numa_nodes = rank_cpu_moe ? rank_cpu_moe->numa_nodes() : empty_nodes;
  out_res_bytes = 0;

  auto upload_full_resident_layer = [&](const MoeRef& rf) {
    upload_full_resident_moe_layer(Rk, *rf.src_mf, rf.pfx, *rf.m, tmp_up, tmp_dn, out_res_bytes);
  };

  if (!need_offload) {
    for (int i = 0; i < n_refs; ++i) upload_full_resident_layer(refs[static_cast<size_t>(i)]);
    return;
  }

  // Case A: Uniform checkpoints (100% backward-compatible Nano-95B S3 slot distribution!)
  if (!any_ragged_or_nonunif) {
    const uint64_t per_exp_pair = max_up_b + max_dn_b;
    std::vector<int> res_per_ref(static_cast<size_t>(n_refs), 0);
    uint64_t rem_budget = budget;
    int n_trunk = n_refs;
    if (mtp_ref_idx >= 0) {
      const MoeLayerWeights& mm = *refs[static_cast<size_t>(mtp_ref_idx)].m;
      const uint64_t mtp_need = ref_up_b[static_cast<size_t>(mtp_ref_idx)] + ref_dn_b[static_cast<size_t>(mtp_ref_idx)];
      if (rem_budget >= mtp_need + (2ULL << 30)) {
        res_per_ref[static_cast<size_t>(mtp_ref_idx)] = mm.E_l;
        rem_budget -= mtp_need;
        --n_trunk;
      }
    }
    const uint64_t slots_avail = (per_exp_pair > 0 && n_trunk > 0) ? (rem_budget / per_exp_pair) : 0ULL;
    const int base = (n_trunk > 0) ? static_cast<int>(slots_avail / static_cast<uint64_t>(n_trunk)) : 0;
    const int extra = (n_trunk > 0) ? static_cast<int>(slots_avail % static_cast<uint64_t>(n_trunk)) : 0;
    int ti = 0;
    for (int i = 0; i < n_refs; ++i) {
      if (i == mtp_ref_idx && res_per_ref[static_cast<size_t>(i)] > 0) continue;
      const int want = base + (ti < extra ? 1 : 0);
      res_per_ref[static_cast<size_t>(i)] = std::min(refs[static_cast<size_t>(i)].m->E_l, want);
      ++ti;
    }

    for (int i = 0; i < n_refs; ++i) {
      MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
      m.n_res = res_per_ref[static_cast<size_t>(i)];
      const int n_off = m.E_l - m.n_res;
      m.all_live_resident = (n_off == 0);

      if (m.n_res > 0) {
        const size_t ub = static_cast<size_t>(m.n_res) * m.up_exp_bytes;
        const size_t db = static_cast<size_t>(m.n_res) * m.down_exp_bytes;
        tmp_up.resize(ub);
        tmp_dn.resize(db);
        swizzle_experts_parallel(*refs[static_cast<size_t>(i)].src_mf, refs[static_cast<size_t>(i)].pfx,
                                 m, 0, m.n_res, tmp_up.data(), tmp_dn.data());
        VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, ub));
        VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, db));
        VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), ub, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), db, cudaMemcpyHostToDevice));
        out_res_bytes += ub + db;
      }
      if (n_off > 0) {
        m.vram_slot.assign(static_cast<size_t>(m.E_l), -1);
        m.slot_exp.assign(static_cast<size_t>(m.n_res), -1);
        m.exp_hits.assign(static_cast<size_t>(m.E_l), 0u);
        m.exp_last_used.assign(static_cast<size_t>(m.E_l), 0u);
        m.cache_tick = 0;
        for (int le = 0; le < m.n_res; ++le) {
          m.vram_slot[static_cast<size_t>(le)] = le;
          m.slot_exp[static_cast<size_t>(le)] = le;
        }
        m.h_up_raw_bytes = static_cast<size_t>(m.E_l) * m.up_exp_bytes;
        m.h_down_raw_bytes = static_cast<size_t>(m.E_l) * m.down_exp_bytes;
        int tgt_nd = -1;
        const M5TriState nb_env = parse_m5_tristate_env("VX_M5_NUMA_BAND", std::getenv("VX_M5_NUMA_BAND"));
        const bool numa_band_en =
            (numa_nodes.size() >= 2 && m.E_l >= 2) &&
            (nb_env == M5TriState::On || (nb_env == M5TriState::Auto && cfg.prefill_only));
        const std::vector<std::vector<int>> empty_pkgs;
        const auto& pkg_groups = rank_cpu_moe ? rank_cpu_moe->package_numa_groups() : empty_pkgs;
        const bool sock_band_en =
            !numa_band_en && (pkg_groups.size() >= 2 && m.E_l >= 2) &&
            (parse_m5_tristate_env("VX_M5_SOCKET_BAND", std::getenv("VX_M5_SOCKET_BAND")) != M5TriState::Off);
        if (!numa_band_en && !sock_band_en) {
          // With one rank all offloaded experts belong to it: spread them over the nodes, one node may be too small for them.
          tgt_nd = (numa_nodes.empty() || W == 1)
                       ? -1
                       : numa_nodes[static_cast<size_t>((m.E_l > 0) ? (m.e0 / m.E_l) : 0) % numa_nodes.size()];
          m.host_numa_node = static_cast<int8_t>(tgt_nd);
          const std::vector<int> bind_nds = (tgt_nd >= 0) ? std::vector<int>{tgt_nd} : numa_nodes;
          m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, bind_nds);
          m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, bind_nds);
        } else {
          m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, numa_nodes);
          m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, numa_nodes);
          if (numa_band_en) {
            const int n_nd = static_cast<int>(numa_nodes.size());
            m.exp_numa.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
            for (int b = 0; b < n_nd; ++b) {
              const int le0 = (b * m.E_l) / n_nd;
              const int le1 = ((b + 1) * m.E_l) / n_nd;
              if (le1 <= le0) continue;
              const int nd = numa_nodes[static_cast<size_t>((b + i + Rk.rank) % n_nd)];
              M5CpuMoePool::bind_numa_range(m.h_up_raw, static_cast<size_t>(le0) * m.up_exp_bytes,
                                            static_cast<size_t>(le1 - le0) * m.up_exp_bytes, nd);
              M5CpuMoePool::bind_numa_range(m.h_down_raw, static_cast<size_t>(le0) * m.down_exp_bytes,
                                            static_cast<size_t>(le1 - le0) * m.down_exp_bytes, nd);
              for (int le = le0; le < le1; ++le) m.exp_numa[static_cast<size_t>(le)] = static_cast<int8_t>(nd);
            }
          } else {
            const int n_pkg = static_cast<int>(pkg_groups.size());
            m.exp_numa.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
            for (int b = 0; b < n_pkg; ++b) {
              const int le0 = (b * m.E_l) / n_pkg;
              const int le1 = ((b + 1) * m.E_l) / n_pkg;
              if (le1 <= le0) continue;
              const auto& grp = pkg_groups[static_cast<size_t>((b + i + Rk.rank) % n_pkg)];
              M5CpuMoePool::bind_numa_interleaved_range(m.h_up_raw, static_cast<size_t>(le0) * m.up_exp_bytes,
                                                        static_cast<size_t>(le1 - le0) * m.up_exp_bytes, grp);
              M5CpuMoePool::bind_numa_interleaved_range(m.h_down_raw, static_cast<size_t>(le0) * m.down_exp_bytes,
                                                        static_cast<size_t>(le1 - le0) * m.down_exp_bytes, grp);
              const int8_t tag_nd = static_cast<int8_t>(grp[0]);
              for (int le = le0; le < le1; ++le) m.exp_numa[static_cast<size_t>(le)] = tag_nd;
            }
          }
        }
        copy_experts_raw_parallel(*refs[static_cast<size_t>(i)].src_mf, refs[static_cast<size_t>(i)].pfx,
                                  m, m.h_up_raw, m.h_down_raw, tgt_nd);
      }
    }
    return;
  }

  // Case B: Ragged / Non-Uniform Offload (Upgrade 1: Global Popularity-per-Byte Waterfill Static Packing
  //         + Upgrade 2: Size-Class Bucketed Dynamic S3 Cache with Hits-per-Byte Eviction!)
  uint64_t rem_budget = budget;
  std::vector<uint8_t> ref_full_static(static_cast<size_t>(n_refs), 0u);
  if (mtp_ref_idx >= 0) {
    const uint64_t mtp_need = ref_up_b[static_cast<size_t>(mtp_ref_idx)] + ref_dn_b[static_cast<size_t>(mtp_ref_idx)];
    if (mtp_need == 0 || rem_budget >= mtp_need + (1ULL << 30)) {
      ref_full_static[static_cast<size_t>(mtp_ref_idx)] = 1u;
      rem_budget -= mtp_need;
    }
  }

  const bool want_dyn = dynamic_cache_enabled && !det_mode() && rem_budget > 0;
  const double dyn_frac = want_dyn ? 0.18 : 0.0;

  // Upgrade 1: Global Byte-Density (Hit / Byte = prior_pop / pair_bytes) static waterfill +
  // byte-density-weighted dynamic S3 cache budgeting across all non-reserved (ref_i, le) live experts.
  std::vector<M5LocalOffloadItem> off_items;
  std::vector<std::vector<uint8_t>> static_pick(static_cast<size_t>(n_refs));
  for (int i = 0; i < n_refs; ++i) {
    const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
    static_pick[static_cast<size_t>(i)].assign(static_cast<size_t>(m.E_l), 0u);
    if (ref_full_static[static_cast<size_t>(i)]) continue;
    for (int le = 0; le < m.E_l; ++le) {
      const int ffe = m.exp_ff_loc(le);
      if (ffe <= 0) continue;
      const uint64_t pb = static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
      if (pb == 0ULL) continue;
      M5LocalOffloadItem it{};
      it.layer_idx = i;
      it.local_exp = le;
      it.pair_bytes = pb;
      it.prior_pop = m.exp_prior_pop[static_cast<size_t>(m.e0 + le)];
      off_items.push_back(it);
    }
  }
  const M5LocalOffloadPlan off_plan =
      plan_m5_local_offload_by_byte_density(off_items, n_refs, rem_budget, dyn_frac);
  for (size_t k = 0; k < off_items.size(); ++k) {
    if (off_plan.static_pick[k]) {
      static_pick[static_cast<size_t>(off_items[k].layer_idx)][static_cast<size_t>(off_items[k].local_exp)] = 1u;
    }
  }

  // Compute remaining offloaded live experts per layer for Upgrade 2 dynamic size-class allocation.
  std::vector<std::vector<int>> off_les_per_ref(static_cast<size_t>(n_refs));
  for (int i = 0; i < n_refs; ++i) {
    if (ref_full_static[static_cast<size_t>(i)]) continue;
    const MoeLayerWeights& m = *refs[static_cast<size_t>(i)].m;
    for (int le = 0; le < m.E_l; ++le) {
      if (m.exp_ff_loc(le) <= 0 || static_pick[static_cast<size_t>(i)][static_cast<size_t>(le)]) continue;
      off_les_per_ref[static_cast<size_t>(i)].push_back(le);
    }
  }

  uint64_t rem_dyn_budget = off_plan.dyn_total_budget;
  uint64_t dyn_carry = 0ULL;
  for (int i = 0; i < n_refs; ++i) {
    const MoeRef& rf = refs[static_cast<size_t>(i)];
    MoeLayerWeights& m = *rf.m;
    if (ref_full_static[static_cast<size_t>(i)] || off_les_per_ref[static_cast<size_t>(i)].empty()) {
      upload_full_resident_layer(rf);
      continue;
    }

    // Offloaded layer under Upgrade 1 + Upgrade 2 uses unified ragged static + size-class dynamic lookup!
    m.is_ragged = true;
    m.all_live_resident = false;
    m.static_up_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);
    m.static_dn_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);
    m.vram_slot.assign(static_cast<size_t>(m.E_l), -1);
    m.exp_dyn_class.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
    m.exp_hits.assign(static_cast<size_t>(m.E_l), 0u);
    m.exp_last_used.assign(static_cast<size_t>(m.E_l), 0u);
    m.cache_tick = 0;

    // 1) Compact zero-fragmentation static slab (d_up_slab / d_down_slab)
    std::vector<int> st_les;
    std::vector<uint64_t> st_uoffs, st_doffs;
    uint64_t st_ub = 0, st_db = 0;
    for (int le = 0; le < m.E_l; ++le) {
      if (!static_pick[static_cast<size_t>(i)][static_cast<size_t>(le)]) continue;
      m.static_up_off[static_cast<size_t>(le)] = st_ub;
      m.static_dn_off[static_cast<size_t>(le)] = st_db;
      st_les.push_back(le);
      st_uoffs.push_back(st_ub);
      st_doffs.push_back(st_db);
      st_ub += static_cast<uint64_t>(m.exp_up_bytes_loc(le));
      st_db += static_cast<uint64_t>(m.exp_dn_bytes_loc(le));
    }
    if (st_ub > 0 && st_db > 0) {
      tmp_up.resize(static_cast<size_t>(st_ub));
      tmp_dn.resize(static_cast<size_t>(st_db));
      swizzle_experts_list_parallel(*rf.src_mf, rf.pfx, m, st_les, st_uoffs, st_doffs,
                                    tmp_up.data(), tmp_dn.data());
      VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, static_cast<size_t>(st_ub)));
      VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, static_cast<size_t>(st_db)));
      VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), static_cast<size_t>(st_ub), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), static_cast<size_t>(st_db), cudaMemcpyHostToDevice));
      out_res_bytes += st_ub + st_db;
    }

    // 2) Upgrade 2: Size-class bucketed dynamic cache slab (d_dyn_up_slab / d_dyn_dn_slab),
    //    weighted across layers by offloaded byte-density (Hit / Byte).
    int dyn_slots_tot = 0;
    const uint64_t planned_layer_dyn =
        (static_cast<size_t>(i) < off_plan.layer_dyn_budget.size())
            ? off_plan.layer_dyn_budget[static_cast<size_t>(i)]
            : 0ULL;
    uint64_t layer_dyn_bud = 0ULL;
    if (want_dyn && rem_dyn_budget > 0ULL) {
      layer_dyn_bud = std::min(rem_dyn_budget, planned_layer_dyn + dyn_carry);
    }
    uint64_t spent_layer_dyn = 0ULL;

    if (layer_dyn_bud > 0 && m.layer_max_ff > 0) {
      int raw_caps[4] = {};
      if (m.layer_max_ff <= 4096) {
        raw_caps[0] = 512; raw_caps[1] = 1024; raw_caps[2] = 2048; raw_caps[3] = m.layer_max_ff;
      } else {
        raw_caps[0] = 1024; raw_caps[1] = 2048; raw_caps[2] = 4096; raw_caps[3] = m.layer_max_ff;
      }
      std::vector<int> caps;
      for (int c = 0; c < 4; ++c) {
        const int v = std::min(raw_caps[c], m.layer_max_ff);
        if (caps.empty() || v > caps.back()) caps.push_back(v);
      }
      const size_t n_caps = caps.size();
      std::vector<std::vector<int>> b_les(n_caps);
      std::vector<int> b_max_ff(n_caps, 0);
      std::vector<uint64_t> b_off_bytes(n_caps, 0ULL);
      for (int le : off_les_per_ref[static_cast<size_t>(i)]) {
        const int ffe = m.exp_ff_loc(le);
        size_t bi = n_caps - 1;
        for (size_t c = 0; c < n_caps; ++c) {
          if (ffe <= caps[c]) { bi = c; break; }
        }
        b_les[bi].push_back(le);
        b_max_ff[bi] = std::max(b_max_ff[bi], ffe);
        b_off_bytes[bi] += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
      }

      struct TempBucket {
        int max_ff = 0;
        size_t slot_up_b = 0;
        size_t slot_dn_b = 0;
        uint64_t off_b = 0;
        int n_slots = 0;
        std::vector<int> les;
      };
      std::vector<TempBucket> buckets;
      uint64_t tot_b_off = 0;
      for (size_t c = 0; c < n_caps; ++c) {
        if (b_les[c].empty() || b_max_ff[c] <= 0) continue;
        TempBucket tb{};
        tb.max_ff = b_max_ff[c];
        tb.slot_up_b = static_cast<size_t>(tb.max_ff) * m.up_row_bytes;
        tb.slot_dn_b = static_cast<size_t>(tb.max_ff >> 7) * m.dn_blk_bytes;
        tb.off_b = b_off_bytes[c];
        tb.les = std::move(b_les[c]);
        tot_b_off += tb.off_b;
        buckets.push_back(std::move(tb));
      }

      uint64_t used_layer_dyn = 0;
      if (!buckets.empty() && tot_b_off > 0) {
        for (auto& tb : buckets) {
          const uint64_t sp = static_cast<uint64_t>(tb.slot_up_b + tb.slot_dn_b);
          if (sp == 0) continue;
          const uint64_t share = static_cast<uint64_t>(
              (static_cast<double>(layer_dyn_bud) * static_cast<double>(tb.off_b)) /
              static_cast<double>(tot_b_off));
          int ns = static_cast<int>(share / sp);
          ns = std::min(ns, static_cast<int>(tb.les.size()));
          if (ns > 0 && used_layer_dyn + static_cast<uint64_t>(ns) * sp <= layer_dyn_bud) {
            tb.n_slots = ns;
            used_layer_dyn += static_cast<uint64_t>(ns) * sp;
          }
        }
        // Greedy top-up with leftover layer dynamic budget (smallest slot bytes first for max hit rate per byte!).
        bool added = true;
        while (added) {
          added = false;
          int best_bi = -1;
          uint64_t best_sp = std::numeric_limits<uint64_t>::max();
          for (int bi = 0; bi < static_cast<int>(buckets.size()); ++bi) {
            const auto& tb = buckets[static_cast<size_t>(bi)];
            const uint64_t sp = static_cast<uint64_t>(tb.slot_up_b + tb.slot_dn_b);
            if (tb.n_slots < static_cast<int>(tb.les.size()) && sp > 0 &&
                used_layer_dyn + sp <= layer_dyn_bud && sp < best_sp) {
              best_sp = sp;
              best_bi = bi;
            }
          }
          if (best_bi >= 0) {
            buckets[static_cast<size_t>(best_bi)].n_slots += 1;
            used_layer_dyn += best_sp;
            added = true;
          }
        }
      }

      size_t dyn_ub = 0, dyn_db = 0;
      std::vector<int> dyn_init_les;
      std::vector<uint64_t> dyn_init_uoffs, dyn_init_doffs;
      for (auto& tb : buckets) {
        if (tb.n_slots <= 0) continue;
        const int cls_idx = static_cast<int>(m.dyn_classes.size());
        MoeLayerWeights::DynSizeClass dc{};
        dc.max_ff = tb.max_ff;
        dc.slot_up_bytes = tb.slot_up_b;
        dc.slot_dn_bytes = tb.slot_dn_b;
        dc.up_base_off = dyn_ub;
        dc.dn_base_off = dyn_db;
        dc.n_slots = tb.n_slots;
        dc.slot_exp.assign(static_cast<size_t>(tb.n_slots), -1);
        dyn_ub += static_cast<size_t>(tb.n_slots) * tb.slot_up_b;
        dyn_db += static_cast<size_t>(tb.n_slots) * tb.slot_dn_b;
        dyn_slots_tot += tb.n_slots;

        // Assign all offloaded experts in this bucket to cls_idx and pre-populate top tb.n_slots by pop/byte.
        std::sort(tb.les.begin(), tb.les.end(), [&](int a, int b) {
          const double sa = static_cast<double>(m.exp_prior_pop[static_cast<size_t>(m.e0 + a)]) /
                            static_cast<double>(m.exp_pair_bytes_loc(a));
          const double sb = static_cast<double>(m.exp_prior_pop[static_cast<size_t>(m.e0 + b)]) /
                            static_cast<double>(m.exp_pair_bytes_loc(b));
          return sa > sb || (sa == sb && a < b);
        });
        for (int le : tb.les) {
          m.exp_dyn_class[static_cast<size_t>(le)] = static_cast<int8_t>(cls_idx);
        }
        for (int s = 0; s < tb.n_slots; ++s) {
          const int le = tb.les[static_cast<size_t>(s)];
          dc.slot_exp[static_cast<size_t>(s)] = le;
          m.vram_slot[static_cast<size_t>(le)] = s;
          dyn_init_les.push_back(le);
          dyn_init_uoffs.push_back(dc.up_base_off + static_cast<size_t>(s) * dc.slot_up_bytes);
          dyn_init_doffs.push_back(dc.dn_base_off + static_cast<size_t>(s) * dc.slot_dn_bytes);
        }
        m.dyn_classes.push_back(std::move(dc));
      }

      if (dyn_ub > 0 && dyn_db > 0) {
        tmp_up.assign(dyn_ub, 0u);
        tmp_dn.assign(dyn_db, 0u);
        swizzle_experts_list_parallel(*rf.src_mf, rf.pfx, m, dyn_init_les, dyn_init_uoffs, dyn_init_doffs,
                                      tmp_up.data(), tmp_dn.data());
        VX_CK_ALLOC(cudaMalloc(&m.d_dyn_up_slab, dyn_ub));
        VX_CK_ALLOC(cudaMalloc(&m.d_dyn_dn_slab, dyn_db));
        VX_CK(cudaMemcpy(m.d_dyn_up_slab, tmp_up.data(), dyn_ub, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_dyn_dn_slab, tmp_dn.data(), dyn_db, cudaMemcpyHostToDevice));
        out_res_bytes += dyn_ub + dyn_db;
        spent_layer_dyn = static_cast<uint64_t>(dyn_ub + dyn_db);
        rem_dyn_budget = (rem_dyn_budget > spent_layer_dyn) ? (rem_dyn_budget - spent_layer_dyn) : 0ULL;
      }
    }
    dyn_carry = (layer_dyn_bud > spent_layer_dyn) ? (layer_dyn_bud - spent_layer_dyn) : 0ULL;

    m.n_res = static_cast<int>(st_les.size()) + dyn_slots_tot;

    // 3) Copy compact local canonical raw VTQ weights into NUMA-interleaved host RAM.
    m.h_up_off.resize(static_cast<size_t>(m.E_l + 1), 0ULL);
    m.h_dn_off.resize(static_cast<size_t>(m.E_l + 1), 0ULL);
    const uint64_t u_base = m.gguf_up_off[static_cast<size_t>(m.e0)];
    const uint64_t d_base = m.gguf_dn_off[static_cast<size_t>(m.e0)];
    for (int le = 0; le <= m.E_l; ++le) {
      m.h_up_off[static_cast<size_t>(le)] = m.gguf_up_off[static_cast<size_t>(m.e0 + le)] - u_base;
      m.h_dn_off[static_cast<size_t>(le)] = m.gguf_dn_off[static_cast<size_t>(m.e0 + le)] - d_base;
    }
    m.h_up_raw_bytes = static_cast<size_t>(m.h_up_off[static_cast<size_t>(m.E_l)]);
    m.h_down_raw_bytes = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(m.E_l)]);
    if (m.h_up_raw_bytes > 0 && m.h_down_raw_bytes > 0) {
      int tgt_nd = -1;
      const M5TriState nb_env = parse_m5_tristate_env("VX_M5_NUMA_BAND", std::getenv("VX_M5_NUMA_BAND"));
      const bool numa_band_en =
          (numa_nodes.size() >= 2 && m.E_l >= 2) &&
          (nb_env == M5TriState::On || (nb_env == M5TriState::Auto && cfg.prefill_only));
      const std::vector<std::vector<int>> empty_pkgs;
      const auto& pkg_groups = rank_cpu_moe ? rank_cpu_moe->package_numa_groups() : empty_pkgs;
      const bool sock_band_en =
          !numa_band_en && (pkg_groups.size() >= 2 && m.E_l >= 2) &&
          (parse_m5_tristate_env("VX_M5_SOCKET_BAND", std::getenv("VX_M5_SOCKET_BAND")) != M5TriState::Off);
      if (!numa_band_en && !sock_band_en) {
        // With one rank all offloaded experts belong to it: spread them over the nodes, one node may be too small for them.
        tgt_nd = (numa_nodes.empty() || W == 1)
                     ? -1
                     : numa_nodes[static_cast<size_t>((m.E_l > 0) ? (m.e0 / m.E_l) : 0) % numa_nodes.size()];
        m.host_numa_node = static_cast<int8_t>(tgt_nd);
        const std::vector<int> bind_nds = (tgt_nd >= 0) ? std::vector<int>{tgt_nd} : numa_nodes;
        m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, bind_nds);
        m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, bind_nds);
      } else {
        m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, numa_nodes);
        m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, numa_nodes);
        if (numa_band_en) {
          const int n_nd = static_cast<int>(numa_nodes.size());
          m.exp_numa.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
          for (int b = 0; b < n_nd; ++b) {
            const int le0 = (b * m.E_l) / n_nd;
            const int le1 = ((b + 1) * m.E_l) / n_nd;
            if (le1 <= le0) continue;
            const int nd = numa_nodes[static_cast<size_t>((b + i + Rk.rank) % n_nd)];
            const size_t u0 = static_cast<size_t>(m.h_up_off[static_cast<size_t>(le0)]);
            const size_t u1 = static_cast<size_t>(m.h_up_off[static_cast<size_t>(le1)]);
            const size_t d0 = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(le0)]);
            const size_t d1 = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(le1)]);
            if (u1 > u0) M5CpuMoePool::bind_numa_range(m.h_up_raw, u0, u1 - u0, nd);
            if (d1 > d0) M5CpuMoePool::bind_numa_range(m.h_down_raw, d0, d1 - d0, nd);
            for (int le = le0; le < le1; ++le) m.exp_numa[static_cast<size_t>(le)] = static_cast<int8_t>(nd);
          }
        } else {
          const int n_pkg = static_cast<int>(pkg_groups.size());
          m.exp_numa.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
          for (int b = 0; b < n_pkg; ++b) {
            const int le0 = (b * m.E_l) / n_pkg;
            const int le1 = ((b + 1) * m.E_l) / n_pkg;
            if (le1 <= le0) continue;
            const auto& grp = pkg_groups[static_cast<size_t>((b + i + Rk.rank) % n_pkg)];
            const size_t u0 = static_cast<size_t>(m.h_up_off[static_cast<size_t>(le0)]);
            const size_t u1 = static_cast<size_t>(m.h_up_off[static_cast<size_t>(le1)]);
            const size_t d0 = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(le0)]);
            const size_t d1 = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(le1)]);
            if (u1 > u0) M5CpuMoePool::bind_numa_interleaved_range(m.h_up_raw, u0, u1 - u0, grp);
            if (d1 > d0) M5CpuMoePool::bind_numa_interleaved_range(m.h_down_raw, d0, d1 - d0, grp);
            const int8_t tag_nd = static_cast<int8_t>(grp[0]);
            for (int le = le0; le < le1; ++le) m.exp_numa[static_cast<size_t>(le)] = tag_nd;
          }
        }
      }
      copy_experts_raw_parallel(*rf.src_mf, rf.pfx, m, m.h_up_raw, m.h_down_raw, tgt_nd);
    }
  }

  // Cycle 4A: Upload compact live GPU pointer table (~4 KB/layer) for every trunk MoE layer so
  // Local S3 + EP-Aux Segmented CUDA Graphs (`seg-s3`) can execute GPU-side bucketing & Direct-PUSH
  // PCIeAux inside pre-captured graphs while staying 100% coherent with live LFU+LRU promotions!
  VX_CK(cudaSetDevice(Rk.dev));
  for (const auto& rf : refs) {
    if (rf.is_mtp) continue;
    MoeLayerWeights& m = *rf.m;
    if (m.E_l <= 0 || m.all_live_resident || m.d_static_up_ptr != nullptr) continue;
    std::vector<uint64_t> h_sup(static_cast<size_t>(m.E_l), 0ULL);
    std::vector<uint64_t> h_sdn(static_cast<size_t>(m.E_l), 0ULL);
    std::vector<int32_t> h_eff(static_cast<size_t>(m.E_l), 0);
    for (int le = 0; le < m.E_l; ++le) {
      const uint8_t* du = m.dev_up(le);
      const uint8_t* dd = m.dev_down(le);
      const int ffe = m.exp_ff_loc(le);
      h_eff[static_cast<size_t>(le)] = ffe;
      if (du != nullptr && dd != nullptr && ffe > 0) {
        h_sup[static_cast<size_t>(le)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(du));
        h_sdn[static_cast<size_t>(le)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dd));
      }
    }
    VX_CK_ALLOC(cudaMalloc(&m.d_static_up_ptr, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
    VX_CK_ALLOC(cudaMalloc(&m.d_static_dn_ptr, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
    VX_CK(cudaMemcpy(m.d_static_up_ptr, h_sup.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(m.d_static_dn_ptr, h_sdn.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    if (m.d_exp_ff_loc == nullptr) {
      VX_CK_ALLOC(cudaMalloc(&m.d_exp_ff_loc, static_cast<size_t>(m.E_l) * sizeof(int32_t)));
      VX_CK(cudaMemcpy(m.d_exp_ff_loc, h_eff.data(), static_cast<size_t>(m.E_l) * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
  }
}


uint64_t Mistral5Engine::Impl::compute_rank_remote_aux_lead_reserve(int r) const {
  if (cfg.remote_aux.empty() || r < 0 || r >= W) return 0ULL;
  if (!(r == 0 || (pp_hybrid && r == s1_beg()))) return 0ULL;
  const RankCtx& Rk = ranks[static_cast<size_t>(r)];
  uint64_t route_cb_res = 0ULL;
  if (!det_mode() && Rk.cublas.usable) {
    const int eff_pf_rows = pp_hybrid ? std::min(Rk.buf_rows, pp_buf_rows) : Rk.buf_rows;
    const uint64_t max_w = static_cast<uint64_t>(std::max(E, D_lat)) * static_cast<uint64_t>(D) * sizeof(__half);
    const uint64_t max_x = static_cast<uint64_t>(eff_pf_rows) * static_cast<uint64_t>(D) * sizeof(__half);
    route_cb_res = max_w + max_x + (16ULL << 20);
  }
  return static_cast<uint64_t>(Rk.buf_rows) * static_cast<uint64_t>(D_lat) *
             (sizeof(float) * 2ULL + sizeof(__half) * 2ULL) +
         static_cast<uint64_t>(Rk.buf_rows) * static_cast<uint64_t>((D + 31) / 32) * 36ULL +
         route_cb_res;
}

uint64_t Mistral5Engine::Impl::compute_rank_base_exp_budget(const RankCtx& Rk, uint64_t* out_phys_bud) const {
  VX_CK(cudaSetDevice(Rk.dev));
  size_t vf = 0, vt = 0;
  VX_CK(cudaMemGetInfo(&vf, &vt));
  const uint64_t lazy_res_b = static_cast<uint64_t>(lazy_prefill_scratch_reserve_bytes(Rk));
  const uint64_t phys_usable = compute_m5_usable_vram_after_wddm(Rk.dev, vf, vt, cfg.vram_margin_gb, lazy_res_b);
  const uint64_t lead_ra_res = compute_rank_remote_aux_lead_reserve(Rk.rank);
  // Reserve private Q4S drafter lm_head budget (~208 MB/GPU on Flash-422B) when RemoteAux is active so
  // 3-tier placement leaves guaranteed slack without ever evicting experts on tight single-server offload!
  uint64_t q4_head_res = 0ULL;
  if (!cfg.remote_aux.empty() && mtp_mf != nullptr && !det_mode() && Rk.owns_head_and_mtp &&
      Rk.lm_head.type == kern::kM5TypeQ8S && Rk.lm_head.lora_slot < 0 && (D % 256) == 0 &&
      parse_m5_tristate_env("VX_M5_DRAFT_Q4_HEAD", std::getenv("VX_M5_DRAFT_Q4_HEAD")) != M5TriState::Off) {
    q4_head_res = static_cast<uint64_t>(Rk.V_l) * static_cast<uint64_t>(m5_q4s_row_bytes(D));
  }
  const uint64_t total_extra_res = lead_ra_res + q4_head_res;
  if (out_phys_bud) {
    *out_phys_bud = (phys_usable > total_extra_res) ? (phys_usable - total_extra_res) : 0ULL;
  }
  uint64_t raw_bud = phys_usable;
  if (cfg.expert_vram_gb >= 0.0) {
    const uint64_t cap = static_cast<uint64_t>(cfg.expert_vram_gb * 1e9);
    raw_bud = std::min(raw_bud, cap);
  }
  return (raw_bud > total_extra_res) ? (raw_bud - total_extra_res) : 0ULL;
}


void Mistral5Engine::Impl::load_all_ranks_with_remote_aux(uint64_t& out_total_bytes, uint64_t& out_local_res_bytes,
                                                          uint64_t& out_remote_res_bytes,
                                                          bool& out_any_local_ram_offload) {
  out_total_bytes = 0;
  out_local_res_bytes = 0;
  out_remote_res_bytes = 0;
  out_any_local_ram_offload = false;
  remote_aux_active = false;
  remote_res_count_all = 0;
  remote_all_vram_2server = false;

  std::string ra_host;
  uint16_t ra_port = kM5RaDefaultPort;
  if (!parse_m5_remote_aux_spec(cfg.remote_aux, &ra_host, &ra_port, kM5RaDefaultPort)) {
    fail("mistral5: invalid --remote-aux spec '{}' (expected HOST[:PORT])", cfg.remote_aux);
  }
  remote_aux = std::make_unique<M5RemoteAuxClient>();
  M5RaHelloAck hello_ack{};
  std::string ra_err;
  const M5CheckpointFingerprint ck_fp = compute_m5_checkpoint_fingerprint(*mf, hp);
  if (!remote_aux->connect_and_hello(ra_host, ra_port, hp.n_layer, n_moe, E, D_lat, ranks[0].buf_rows, clamp_c,
                                     ck_fp, &hello_ack, &ra_err)) {
    remote_aux.reset();
    fail("mistral5: failed to connect to --remote-aux {}: {}", cfg.remote_aux, ra_err);
  }
  std::vector<uint64_t> worker_gpu_budgets(static_cast<size_t>(hello_ack.n_gpus), 0ULL);
  for (int g = 0; g < hello_ack.n_gpus; ++g) {
    worker_gpu_budgets[static_cast<size_t>(g)] = hello_ack.usable_bytes[g];
  }

  // Step 1 & 2: Compute pre-MTP physical VRAM availability + --expert-vram-gb cap + MTP sizes BEFORE
  // locking in MTP residency or uploading MTP experts so candidate shard selection can jointly optimize
  // trunk + MTP VRAM residency (preventing temporary pre-selector shards from prematurely offloading MTP).
  std::vector<uint8_t> tmp_up, tmp_dn;
  std::vector<uint64_t> raw_bud_per_rank(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> phys_bud_per_rank(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> lead_res_per_rank(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> rank_mtp_b(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> rank_trunk_b(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> local_bud_all_vram(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> local_bud_with_offload(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> rank_stage_b(static_cast<size_t>(W), 0ULL);
  std::vector<size_t> rank_max_up_b(static_cast<size_t>(W), 0ULL);
  std::vector<size_t> rank_max_dn_b(static_cast<size_t>(W), 0ULL);
  std::vector<uint8_t> rank_has_mtp_offload(static_cast<size_t>(W), 0u);
  bool any_mtp_offload = false;
  std::vector<M5PlacementExpert> trunk_exps;

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    raw_bud_per_rank[static_cast<size_t>(r)] = compute_rank_base_exp_budget(Rk, &phys_bud_per_rank[static_cast<size_t>(r)]);
    lead_res_per_rank[static_cast<size_t>(r)] = compute_rank_remote_aux_lead_reserve(r);

    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
      rank_max_up_b[static_cast<size_t>(r)] = std::max(rank_max_up_b[static_cast<size_t>(r)], m.up_exp_bytes);
      rank_max_dn_b[static_cast<size_t>(r)] = std::max(rank_max_dn_b[static_cast<size_t>(r)], m.down_exp_bytes);
      for (int le = 0; le < m.E_l; ++le) {
        const int ffe = m.exp_ff_loc(le);
        const uint64_t ub = static_cast<uint64_t>(m.exp_up_bytes_loc(le));
        const uint64_t db = static_cast<uint64_t>(m.exp_dn_bytes_loc(le));
        out_total_bytes += ub + db;
        rank_trunk_b[static_cast<size_t>(r)] += ub + db;
        M5PlacementExpert pe{};
        pe.rank = r;
        pe.layer = l;
        pe.local_exp = le;
        pe.global_exp = m.e0 + le;
        pe.exp_ff = ffe;
        pe.vtype_up = m.vtype_up;
        pe.vtype_dn = m.vtype_down;
        pe.up_bytes = ub;
        pe.dn_bytes = db;
        pe.prior_pop = m.exp_prior_pop[static_cast<size_t>(m.e0 + le)];
        trunk_exps.push_back(pe);
      }
    }

    if (Rk.mtp.loaded) {
      const MoeLayerWeights& mm = Rk.mtp.moe;
      rank_max_up_b[static_cast<size_t>(r)] = std::max(rank_max_up_b[static_cast<size_t>(r)], mm.up_exp_bytes);
      rank_max_dn_b[static_cast<size_t>(r)] = std::max(rank_max_dn_b[static_cast<size_t>(r)], mm.down_exp_bytes);
      const uint64_t mtp_b =
          (mm.gguf_up_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_up_off[static_cast<size_t>(mm.e0)]) +
          (mm.gguf_dn_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_dn_off[static_cast<size_t>(mm.e0)]);
      rank_mtp_b[static_cast<size_t>(r)] = mtp_b;
      out_total_bytes += mtp_b;
    }
  }

  // Step 3: Global popularity-per-byte 3-tier placement + MTP residency decision across ALL local ranks +
  // RemoteAux GPUs + Local RAM. For uniform-within-layer ep_aux configs, evaluate all candidate shard plans
  // (including average-layer-cost, exact per-layer, tight-MTP-preserving, Hamilton, legacy, pre-lead, and
  // initial shards across both loader per-rank prior_pop and uniform router prior_pop) jointly with MTP
  // residency before finalizing MTP upload/offload.
  const double dyn_frac = (dynamic_cache_enabled && !det_mode()) ? 0.18 : 0.0;
  M5ThreeTierPlan plan;
  bool re_sharded_uniform = false;
  if (ep_aux && !pp_hybrid && ep_aux_count > 0 && tp_end() >= 2) {
    bool any_ragged_trunk = false;
    std::vector<M5ThreeTierLayerSpec> layer_specs;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      const MoeLayerWeights& m0 = ranks[0].layers[static_cast<size_t>(l)].moe;
      if (m0.is_ragged) {
        any_ragged_trunk = true;
        break;
      }
      M5ThreeTierLayerSpec ls{};
      ls.layer = l;
      ls.exp_ff = m0.layer_max_ff;
      ls.vtype_up = m0.vtype_up;
      ls.vtype_dn = m0.vtype_down;
      ls.up_bytes = static_cast<uint64_t>(m0.up_exp_bytes);
      ls.dn_bytes = static_cast<uint64_t>(m0.down_exp_bytes);
      ls.prior_pop = m0.exp_prior_pop;
      layer_specs.push_back(std::move(ls));
    }
    if (!any_ragged_trunk && !layer_specs.empty()) {
      M5ThreeTierShardOptions sopts{};
      sopts.rank_mtp_bytes = rank_mtp_b;
      sopts.rank_max_up_bytes.assign(rank_max_up_b.begin(), rank_max_up_b.end());
      sopts.rank_max_dn_bytes.assign(rank_max_dn_b.begin(), rank_max_dn_b.end());
      sopts.rank_lead_ra_reserve = lead_res_per_rank;
      sopts.initial_shards.nv_e0.resize(static_cast<size_t>(tp_end()));
      sopts.initial_shards.nv_el.resize(static_cast<size_t>(tp_end()));
      for (int r = 0; r < tp_end(); ++r) {
        sopts.initial_shards.nv_e0[static_cast<size_t>(r)] = ranks[static_cast<size_t>(r)].e0;
        sopts.initial_shards.nv_el[static_cast<size_t>(r)] = ranks[static_cast<size_t>(r)].E_l;
      }
      sopts.initial_shards.aux_e0.resize(static_cast<size_t>(ep_aux_count));
      sopts.initial_shards.aux_el.resize(static_cast<size_t>(ep_aux_count));
      for (int a = 0; a < ep_aux_count; ++a) {
        sopts.initial_shards.aux_e0[static_cast<size_t>(a)] = ranks[static_cast<size_t>(ep_aux_beg() + a)].e0;
        sopts.initial_shards.aux_el[static_cast<size_t>(a)] = ranks[static_cast<size_t>(ep_aux_beg() + a)].E_l;
      }

      M5ThreeTierShardChoice choice = select_best_m5_3tier_shard_plan(
          E, tp_end(), ep_aux_count, ep_aux_exps_explicit ? ep_aux_exps : -1,
          layer_specs, raw_bud_per_rank, {}, dyn_frac, worker_gpu_budgets, sopts);
      if (!choice.shards.nv_el.empty() && !choice.shards.aux_el.empty() &&
          choice.experts.size() == choice.placement.tier.size() && !choice.experts.empty() &&
          static_cast<int>(choice.rank_mtp_offload.size()) == W) {
        if (!choice.feasible) {
          remote_aux->shutdown();
          remote_aux.reset();
          const std::string reason =
              !choice.stage_feasible
                  ? std::format("infeasible 3-tier ep_aux VRAM/S3-staging budget on rank {} "
                                "(need {:.2f} MiB > {:.2f} MiB available)",
                                choice.overcommit_rank,
                                static_cast<double>(choice.overcommit_need) / (1024.0 * 1024.0),
                                static_cast<double>(choice.overcommit_budget) / (1024.0 * 1024.0))
                  : std::format("infeasible 3-tier ep_aux plan (0 RemoteAux experts assigned with {} LocalRam experts)",
                                choice.placement.local_ram_count);
          if (!ep_aux_explicit_on) {
            throw EpAuxFallbackSignal{reason};
          }
          fail("mistral5: {} (reduce --ctx/--slots or unset VX_M5_EP_AUX=1)", reason);
        }
        ep_aux_exps = choice.shards.total_aux_exps;
        for (int r = 0; r < tp_end(); ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          Rk.e0 = choice.shards.nv_e0[static_cast<size_t>(r)];
          Rk.E_l = choice.shards.nv_el[static_cast<size_t>(r)];
          for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              Rk.layers[static_cast<size_t>(l)].moe.e0 = Rk.e0;
              Rk.layers[static_cast<size_t>(l)].moe.E_l = Rk.E_l;
            }
          }
        }
        for (int a = 0; a < ep_aux_count; ++a) {
          RankCtx& RA = ranks[static_cast<size_t>(ep_aux_beg() + a)];
          RA.e0 = choice.shards.aux_e0[static_cast<size_t>(a)];
          RA.E_l = choice.shards.aux_el[static_cast<size_t>(a)];
          for (int l = RA.layer_beg; l < RA.layer_end; ++l) {
            if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
              RA.layers[static_cast<size_t>(l)].moe.e0 = RA.e0;
              RA.layers[static_cast<size_t>(l)].moe.E_l = RA.E_l;
            }
          }
        }
        trunk_exps = std::move(choice.experts);
        plan = std::move(choice.placement);
        rank_has_mtp_offload = std::move(choice.rank_mtp_offload);
        local_bud_all_vram = std::move(choice.local_bud_all_vram);
        local_bud_with_offload = std::move(choice.local_bud_with_offload);
        rank_stage_b = std::move(choice.rank_stage_bytes);
        any_mtp_offload = !choice.mtp_all_resident;
        re_sharded_uniform = true;
      }
    }
  }
  if (!re_sharded_uniform) {
    const std::vector<uint64_t>& check_buds = ep_aux ? raw_bud_per_rank : phys_bud_per_rank;
    std::vector<uint8_t> rank_cannot_stage(static_cast<size_t>(W), 0u);
    bool any_cannot_stage = false;
    for (int r = 0; r < W; ++r) {
      const size_t ru = static_cast<size_t>(r);
      if (ranks[ru].mtp.loaded && !m5_mtp_fits_resident(raw_bud_per_rank[ru], rank_mtp_b[ru], rank_trunk_b[ru])) {
        rank_has_mtp_offload[ru] = 1u;
        any_mtp_offload = true;
      }
      const uint64_t bud = m5_post_mtp_budget(raw_bud_per_rank[ru], rank_mtp_b[ru], rank_has_mtp_offload[ru] != 0u);
      const uint64_t stage_b = m5_compute_s3_stage_bytes(bud, rank_max_up_b[ru], rank_max_dn_b[ru]);
      rank_stage_b[ru] = stage_b;
      local_bud_with_offload[ru] = (bud > stage_b) ? (bud - stage_b) : 0ULL;
      local_bud_all_vram[ru] = rank_has_mtp_offload[ru] ? local_bud_with_offload[ru] : bud;
      const uint64_t mtp_res_b = (rank_has_mtp_offload[ru] == 0u) ? rank_mtp_b[ru] : 0ULL;
      if (check_buds[ru] < mtp_res_b + stage_b) {
        rank_cannot_stage[ru] = 1u;
        any_cannot_stage = true;
      }
    }
    plan = plan_m5_3tier_experts(trunk_exps, local_bud_all_vram, local_bud_with_offload, dyn_frac, worker_gpu_budgets);
    M5ThreeTierFeasibility feas = m5_check_3tier_plan_feasible(
        W, trunk_exps, plan, check_buds, rank_mtp_b, rank_has_mtp_offload, rank_stage_b);
    if (!feas.stage_feasible && any_cannot_stage) {
      for (bool preserve_static : {true, false}) {
        for (bool ffd_cs : {false, true}) {
          M5ThreeTierPlan alt = plan_m5_3tier_experts(
              trunk_exps, local_bud_all_vram, local_bud_with_offload, dyn_frac, worker_gpu_budgets,
              &rank_cannot_stage, ffd_cs, preserve_static);
          const M5ThreeTierFeasibility alt_feas = m5_check_3tier_plan_feasible(
              W, trunk_exps, alt, check_buds, rank_mtp_b, rank_has_mtp_offload, rank_stage_b);
          if ((alt_feas.feasible && !feas.feasible) || (alt_feas.stage_feasible && !feas.stage_feasible)) {
            plan = std::move(alt);
            feas = alt_feas;
          }
          if (feas.feasible) break;
        }
        if (feas.feasible) break;
      }
    }
    if (!feas.stage_feasible || (ep_aux && !feas.loadable)) {
      remote_aux->shutdown();
      remote_aux.reset();
      const std::string reason =
          !feas.stage_feasible
              ? std::format("infeasible 3-tier VRAM/S3-staging budget on rank {} "
                            "(need {:.2f} MiB > {:.2f} MiB available)",
                            feas.overcommit_rank,
                            static_cast<double>(feas.overcommit_need) / (1024.0 * 1024.0),
                            static_cast<double>(feas.overcommit_budget) / (1024.0 * 1024.0))
              : std::format("infeasible 3-tier ep_aux plan (0 RemoteAux experts assigned with {} LocalRam experts)",
                            plan.local_ram_count);
      if (ep_aux && !ep_aux_explicit_on) {
        throw EpAuxFallbackSignal{reason};
      }
      fail("mistral5: {} (reduce --ctx/--slots or unset VX_M5_EP_AUX=1)", reason);
    }
  }

  // Wave 2.1 + 3-Tier Equalizer: post-placement rebalancing on 100% 2-server All-VRAM plans.
  // Step 0 drains any local rank exceeding its post-workspace safe budget (d_exp_h/d_exp_hq + 2 MiB slab rounding +
  //   static tables + runtime workspace) into RemoteAux FIRST to prevent OOM on tightly-packed PCIeAux GPUs.
  // Step 1 drains 4x NVLink LocalMoE FIRST (weighted 3.5x vs PCIeAux) into remaining spare RemoteAux worker VRAM.
  // Step 2 equalizes 4x NVLink -> 2x PCIeAux strictly within 0.98 * rebalance_budgets[ar] (up to VX_M5_RA_NV_TO_AUX_MAX).
  // Keeps plan_m5_3tier_experts() / select_best_m5_3tier_shard_plan() 100% untouched.
  std::vector<int32_t> reassigned_rank(trunk_exps.size(), -1);
  std::vector<uint8_t> rank_widened(static_cast<size_t>(W), 0u);
  std::vector<uint8_t> rank_rebalanced(static_cast<size_t>(W), 0u);
  if (ra_balance_enabled && plan.all_vram_2server && plan.local_ram_count == 0u &&
      plan.remote_vram_count > 0u && !worker_gpu_budgets.empty()) {
    uint32_t max_nv_to_aux = 360u;
    if (const char* ev = std::getenv("VX_M5_RA_NV_TO_AUX_MAX"); ev && *ev) {
      const int v = std::atoi(ev);
      max_nv_to_aux = (v <= 0) ? 0u : static_cast<uint32_t>(std::min(v, 4096));
    }
    const bool have_local_buds = (static_cast<int>(local_bud_all_vram.size()) == W);
    std::vector<uint64_t> rebalance_budgets(static_cast<size_t>(W), 0ULL);
    if (have_local_buds) {
      for (int r = 0; r < W; ++r) {
        const size_t ru = static_cast<size_t>(r);
        const RankCtx& Rk = ranks[ru];
        uint64_t n_moe_rank = 0ULL;
        for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
          if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) ++n_moe_rank;
        }
        const uint64_t eff_ff = static_cast<uint64_t>(Rk.max_exp_ff > 0 ? Rk.max_exp_ff : std::max(128, exp_ff));
        const uint64_t cells_cap = static_cast<uint64_t>(std::max(0, Rk.max_cells_cap));
        // Step 5 allocates 2 slabs/layer (up + down, 2 MiB CUDA VMM rounding each) + 3 static pointer/ff tables
        // + runtime cuBLASLt/SegGraph scratch. PCIeAux ranks lack dense/KV/DSA/WY cushion, so reserve full
        // d_exp_h + d_exp_hq + slab/table/runtime headroom (floor 384 MiB/GPU) before Step 1/2 equalization.
        const uint64_t slab_frag_b = n_moe_rank * 2ULL * (2ULL << 20);
        const uint64_t static_tbl_b =
            n_moe_rank * static_cast<uint64_t>(E) * (2ULL * sizeof(uint64_t) + sizeof(int32_t)) + (16ULL << 20);
        uint64_t post_res_b = slab_frag_b + static_tbl_b + (64ULL << 20);
        if (Rk.is_ep_aux) {
          const uint64_t d_exp_h_b = cells_cap * eff_ff * sizeof(float);
          const uint64_t d_exp_hq_b = cells_cap * (eff_ff >> 7) * sizeof(kern::VtqAct128);
          post_res_b = std::max<uint64_t>(384ULL << 20,
                                          d_exp_h_b + d_exp_hq_b + slab_frag_b + static_tbl_b + (128ULL << 20));
        }
        const uint64_t phys_post_mtp =
            m5_post_mtp_budget(phys_bud_per_rank[ru], rank_mtp_b[ru], rank_has_mtp_offload[ru] != 0u);
        const uint64_t safe_phys = (phys_post_mtp > post_res_b) ? (phys_post_mtp - post_res_b) : 0ULL;
        rebalance_budgets[ru] = std::min(local_bud_all_vram[ru], safe_phys);
      }
    }
    const bool allow_nv_to_aux = (ep_aux && ep_aux_count > 0 && !pp_hybrid && E <= 512 &&
                                  have_local_buds && max_nv_to_aux > 0u);
    const M5RemoteRebalanceStats rb_st = rebalance_m5_3tier_remote_first(
        trunk_exps, plan, worker_gpu_budgets, tp_end(), ep_aux ? ep_aux_count : 0,
        0.985, 0.58, 3.5,
        have_local_buds ? &rebalance_budgets : nullptr,
        allow_nv_to_aux ? &reassigned_rank : nullptr,
        allow_nv_to_aux ? max_nv_to_aux : 0u);
    if (rb_st.moved_nv_to_aux > 0u) {
      for (size_t i = 0; i < trunk_exps.size(); ++i) {
        const int32_t dst_r = reassigned_rank[i];
        if (dst_r >= 0 && dst_r < W && dst_r != trunk_exps[i].rank) {
          rank_rebalanced[static_cast<size_t>(trunk_exps[i].rank)] = 1u;
          rank_rebalanced[static_cast<size_t>(dst_r)] = 1u;
          rank_widened[static_cast<size_t>(dst_r)] = 1u;
        }
      }
      for (int r = 0; r < W; ++r) {
        if (!rank_widened[static_cast<size_t>(r)]) continue;
        RankCtx& RA = ranks[static_cast<size_t>(r)];
        RA.e0 = 0;
        RA.E_l = E;
        for (int l = RA.layer_beg; l < RA.layer_end; ++l) {
          if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
          MoeLayerWeights& m = RA.layers[static_cast<size_t>(l)].moe;
          m.e0 = 0;
          m.E_l = E;
          m.is_ragged = true;
          m.exp_ff_all.assign(static_cast<size_t>(E), 0);
        }
      }
    }
    if (rb_st.moved_count > 0u || rb_st.moved_nv_to_aux > 0u || rb_st.swapped_cross_layer > 0u) {
      const double cp_red_pct =
          (rb_st.crit_path_before > 1e-6)
              ? (100.0 * (rb_st.crit_path_before - rb_st.crit_path_after) / rb_st.crit_path_before)
              : 0.0;
      std::fprintf(stderr,
                   "mistral5: 3-tier rebalance moved %u experts (%.2f GB, %u NVLink + %u PCIeAux, %u over-budget relief) -> RemoteAux "
                   "(%.2f -> %.2f / %.2f GB), %u experts (%.2f GB) NVLink -> PCIeAux, %u cross-layer swaps "
                   "(crit-path %.2f -> %.2f GB-eq, -%.1f%%)\n",
                   rb_st.moved_count,
                   static_cast<double>(rb_st.moved_bytes) / 1e9,
                   rb_st.moved_from_nv,
                   rb_st.moved_from_aux,
                   rb_st.moved_overbudget,
                   static_cast<double>(rb_st.remote_bytes_before) / 1e9,
                   static_cast<double>(rb_st.remote_bytes_after) / 1e9,
                   static_cast<double>(rb_st.remote_budget_total) / 1e9,
                   rb_st.moved_nv_to_aux,
                   static_cast<double>(rb_st.moved_nv_to_aux_bytes) / 1e9,
                   rb_st.swapped_cross_layer,
                   rb_st.crit_path_before / 1e9,
                   rb_st.crit_path_after / 1e9,
                   cp_red_pct);
    }
  }

  // Organize tier assignments by (rank, layer, le) and build RemoteAux ASSIGN list + global remote lookup table.
  layer_is_remote_global.assign(static_cast<size_t>(hp.n_layer), {});
  for (int l = 0; l < hp.n_layer; ++l) {
    if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
      layer_is_remote_global[static_cast<size_t>(l)].assign(static_cast<size_t>(E), 0u);
    }
  }
  std::vector<std::vector<std::vector<M5ExpertTier>>> tier_grid(
      static_cast<size_t>(W), std::vector<std::vector<M5ExpertTier>>(static_cast<size_t>(hp.n_layer)));
  for (int r = 0; r < W; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE) {
        tier_grid[static_cast<size_t>(r)][static_cast<size_t>(l)].assign(
            static_cast<size_t>(Rk.layers[static_cast<size_t>(l)].moe.E_l), M5ExpertTier::Dead);
      }
    }
  }
  std::vector<M5RaAssignEntry> ra_entries;
  ra_entries.reserve(plan.remote_vram_count);
  for (size_t i = 0; i < trunk_exps.size(); ++i) {
    const auto& e = trunk_exps[i];
    const int32_t re_r = (i < reassigned_rank.size()) ? reassigned_rank[i] : -1;
    const int dst_r = (re_r >= 0 && re_r < W) ? re_r : e.rank;
    const int dst_le = rank_widened[static_cast<size_t>(dst_r)] ? e.global_exp : e.local_exp;
    tier_grid[static_cast<size_t>(dst_r)][static_cast<size_t>(e.layer)][static_cast<size_t>(dst_le)] = plan.tier[i];
    if (rank_widened[static_cast<size_t>(dst_r)]) {
      MoeLayerWeights& md = ranks[static_cast<size_t>(dst_r)].layers[static_cast<size_t>(e.layer)].moe;
      if (e.global_exp >= 0 && static_cast<size_t>(e.global_exp) < md.exp_ff_all.size()) {
        md.exp_ff_all[static_cast<size_t>(e.global_exp)] = e.exp_ff;
      }
      if (e.exp_ff > md.layer_max_ff) {
        md.layer_max_ff = e.exp_ff;
        md.up_exp_bytes = static_cast<size_t>(e.exp_ff) * md.up_row_bytes;
        md.down_exp_bytes = static_cast<size_t>(e.exp_ff >> 7) * md.dn_blk_bytes;
      }
    }
    if (dst_r != e.rank) {
      MoeLayerWeights& ms = ranks[static_cast<size_t>(e.rank)].layers[static_cast<size_t>(e.layer)].moe;
      if (e.global_exp >= 0 && static_cast<size_t>(e.global_exp) < ms.exp_ff_all.size()) {
        ms.exp_ff_all[static_cast<size_t>(e.global_exp)] = 0;
      }
      ms.is_ragged = true;
    }
    if (plan.tier[i] == M5ExpertTier::RemoteAux) {
      if (e.layer >= 0 && e.layer < hp.n_layer && e.global_exp >= 0 && e.global_exp < E &&
          !layer_is_remote_global[static_cast<size_t>(e.layer)].empty()) {
        layer_is_remote_global[static_cast<size_t>(e.layer)][static_cast<size_t>(e.global_exp)] = 1u;
      }
      ra_entries.push_back({e.layer, e.global_exp, e.exp_ff, e.vtype_up, e.vtype_dn, plan.remote_gpu[i]});
    }
  }

  // Step 4: Dispatch ASSIGN to RemoteAux worker concurrently while primary swizzles & uploads local VRAM slabs!
  bool ra_assign_ok = true;
  std::string ra_assign_err;
  M5RaAssignAck assign_ack{};
  struct AssignThreadGuard {
    std::thread th;
    ~AssignThreadGuard() {
      if (th.joinable()) th.join();
    }
  } ra_th;
  if (!ra_entries.empty()) {
    ra_th.th = std::thread([&]() {
      ra_assign_ok = remote_aux->assign_experts(ra_entries, plan.remote_vram_bytes, &assign_ack, &ra_assign_err);
    });
  }

  // Step 5: Upload local VRAM slabs (and local S3 overflow RAM + dynamic cache when !plan.all_vram_2server or MTP offloads).
  M5CpuMoePool* rank_cpu_moe = (!plan.all_vram_2server || any_mtp_offload)
                                   ? ensure_cpu_moe(ranks[0].dev, false)
                                   : cpu_moe.get();
  const std::vector<int> empty_nodes;
  const std::vector<int>& numa_nodes = rank_cpu_moe ? rank_cpu_moe->numa_nodes() : empty_nodes;

  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    if (Rk.mtp.loaded && rank_has_mtp_offload[static_cast<size_t>(r)] == 0u) {
      upload_full_resident_moe_layer(Rk, *mtp_mf, "mtp.blk.0.", Rk.mtp.moe, tmp_up, tmp_dn, out_local_res_bytes);
    }
    bool rank_has_ram_overflow = (rank_has_mtp_offload[static_cast<size_t>(r)] != 0u);
    uint64_t rank_static_used = 0;
    uint64_t rank_ram_bytes_all = 0;
    std::vector<uint64_t> layer_ram_bytes(static_cast<size_t>(hp.n_layer), 0ULL);
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
      const auto& tg = tier_grid[static_cast<size_t>(r)][static_cast<size_t>(l)];
      for (int le = 0; le < m.E_l; ++le) {
        if (tg[static_cast<size_t>(le)] == M5ExpertTier::LocalVram) {
          rank_static_used += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
        } else if (tg[static_cast<size_t>(le)] == M5ExpertTier::LocalRam) {
          rank_has_ram_overflow = true;
          const uint64_t pb = static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
          layer_ram_bytes[static_cast<size_t>(l)] += pb;
          rank_ram_bytes_all += pb;
        }
      }
    }

    uint64_t rem_dyn_budget = 0;
    if (rank_has_ram_overflow) {
      const size_t ru = static_cast<size_t>(r);
      const size_t stage_up_one = std::max<size_t>(rank_max_up_b[ru], 256ULL);
      const size_t stage_dn_one = std::max<size_t>(rank_max_dn_b[ru], 256ULL);
      const uint64_t post_mtp_bud =
          m5_post_mtp_budget(raw_bud_per_rank[ru], rank_mtp_b[ru], rank_has_mtp_offload[ru] != 0u);
      int per_buf = 8;
      (void)m5_compute_s3_stage_bytes(post_mtp_bud, stage_up_one, stage_dn_one, &per_buf);
      Rk.stage_slots_per_buf = per_buf;
      const size_t sb_u = static_cast<size_t>(per_buf) * stage_up_one;
      const size_t sb_d = static_cast<size_t>(per_buf) * stage_dn_one;
      Rk.stage_up_buf_bytes = sb_u;
      Rk.stage_dn_buf_bytes = sb_d;
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_up[p], sb_u));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_down[p], sb_d));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_up[p], sb_u));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_stage_raw_down[p], sb_d));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_up[p], sb_u, cudaHostAllocPortable | cudaHostAllocWriteCombined));
        VX_CK_ALLOC(cudaHostAlloc(&Rk.h_stage_raw_down[p], sb_d, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      }
      VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_up, stage_up_one));
      VX_CK_ALLOC(cudaMalloc(&Rk.d_promo_raw_down, stage_dn_one));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_up, stage_up_one, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      VX_CK_ALLOC(cudaHostAlloc(&Rk.h_promo_raw_down, stage_dn_one, cudaHostAllocPortable | cudaHostAllocWriteCombined));
      if (dynamic_cache_enabled && !det_mode() && local_bud_with_offload[static_cast<size_t>(r)] > rank_static_used) {
        rem_dyn_budget = local_bud_with_offload[static_cast<size_t>(r)] - rank_static_used;
      }
    }

    uint64_t rem_ram_bytes_all = rank_ram_bytes_all;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
      const std::string pfx = std::format("blk.{}.", l);
      const auto& tg = tier_grid[static_cast<size_t>(r)][static_cast<size_t>(l)];
      int n_remote = 0, n_ram = 0;
      for (int le = 0; le < m.E_l; ++le) {
        if (tg[static_cast<size_t>(le)] == M5ExpertTier::RemoteAux) ++n_remote;
        else if (tg[static_cast<size_t>(le)] == M5ExpertTier::LocalRam) ++n_ram;
      }
      if (n_remote == 0 && n_ram == 0 && rank_rebalanced[static_cast<size_t>(r)] == 0u) {
        upload_full_resident_moe_layer(Rk, *mf, pfx, m, tmp_up, tmp_dn, out_local_res_bytes);
        continue;
      }

      // Unified ragged static slab + RemoteAux map + optional Upgrade 2 dynamic cache for LocalRam overflow.
      m.is_ragged = true;
      m.all_live_resident = false;
      m.has_remote = (n_remote > 0);
      m.remote_exp.assign(static_cast<size_t>(m.E_l), 0u);
      m.static_up_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);
      m.static_dn_off.assign(static_cast<size_t>(m.E_l), MoeLayerWeights::kNoOff);

      std::vector<int> st_les;
      std::vector<uint64_t> st_uoffs, st_doffs;
      std::vector<int> ram_les;
      uint64_t st_ub = 0, st_db = 0;
      for (int le = 0; le < m.E_l; ++le) {
        const M5ExpertTier t = tg[static_cast<size_t>(le)];
        if (t == M5ExpertTier::LocalVram) {
          m.static_up_off[static_cast<size_t>(le)] = st_ub;
          m.static_dn_off[static_cast<size_t>(le)] = st_db;
          st_les.push_back(le);
          st_uoffs.push_back(st_ub);
          st_doffs.push_back(st_db);
          st_ub += static_cast<uint64_t>(m.exp_up_bytes_loc(le));
          st_db += static_cast<uint64_t>(m.exp_dn_bytes_loc(le));
        } else if (t == M5ExpertTier::RemoteAux) {
          m.remote_exp[static_cast<size_t>(le)] = 1u;
        } else if (t == M5ExpertTier::LocalRam) {
          ram_les.push_back(le);
        }
      }
      if (st_ub > 0 && st_db > 0) {
        tmp_up.resize(static_cast<size_t>(st_ub));
        tmp_dn.resize(static_cast<size_t>(st_db));
        swizzle_experts_list_parallel(*mf, pfx, m, st_les, st_uoffs, st_doffs, tmp_up.data(), tmp_dn.data());
        VX_CK_ALLOC(cudaMalloc(&m.d_up_slab, static_cast<size_t>(st_ub)));
        VX_CK_ALLOC(cudaMalloc(&m.d_down_slab, static_cast<size_t>(st_db)));
        VX_CK(cudaMemcpy(m.d_up_slab, tmp_up.data(), static_cast<size_t>(st_ub), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_down_slab, tmp_dn.data(), static_cast<size_t>(st_db), cudaMemcpyHostToDevice));
        out_local_res_bytes += st_ub + st_db;
      }

      // Wave 2.2: Upload compact static GPU pointer & ff table (~2.5 KB/layer) for 0-H2D GPU-side bucketing
      // on 2-server All-VRAM layers (ram_les.empty()). Entries for RemoteAux or Dead experts are 0ULL.
      if (ram_les.empty() && m.E_l > 0) {
        std::vector<uint64_t> h_sup(static_cast<size_t>(m.E_l), 0ULL);
        std::vector<uint64_t> h_sdn(static_cast<size_t>(m.E_l), 0ULL);
        std::vector<int32_t> h_eff(static_cast<size_t>(m.E_l), 0);
        for (int le = 0; le < m.E_l; ++le) {
          const uint64_t uo = m.static_up_off[static_cast<size_t>(le)];
          const uint64_t dn_o = m.static_dn_off[static_cast<size_t>(le)];
          if (uo != MoeLayerWeights::kNoOff && dn_o != MoeLayerWeights::kNoOff &&
              m.d_up_slab != nullptr && m.d_down_slab != nullptr) {
            const int ffe = m.exp_ff_loc(le);
            if (ffe > 0) {
              h_sup[static_cast<size_t>(le)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.d_up_slab + uo));
              h_sdn[static_cast<size_t>(le)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(m.d_down_slab + dn_o));
              h_eff[static_cast<size_t>(le)] = ffe;
            }
          }
        }
        VX_CK_ALLOC(cudaMalloc(&m.d_static_up_ptr, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
        VX_CK_ALLOC(cudaMalloc(&m.d_static_dn_ptr, static_cast<size_t>(m.E_l) * sizeof(uint64_t)));
        VX_CK_ALLOC(cudaMalloc(&m.d_exp_ff_loc, static_cast<size_t>(m.E_l) * sizeof(int32_t)));
        VX_CK(cudaMemcpy(m.d_static_up_ptr, h_sup.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_static_dn_ptr, h_sdn.data(), static_cast<size_t>(m.E_l) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(m.d_exp_ff_loc, h_eff.data(), static_cast<size_t>(m.E_l) * sizeof(int32_t), cudaMemcpyHostToDevice));
      }

      int dyn_slots_tot = 0;
      if (!ram_les.empty()) {
        m.vram_slot.assign(static_cast<size_t>(m.E_l), -1);
        m.exp_dyn_class.assign(static_cast<size_t>(m.E_l), static_cast<int8_t>(-1));
        m.exp_hits.assign(static_cast<size_t>(m.E_l), 0u);
        m.exp_last_used.assign(static_cast<size_t>(m.E_l), 0u);
        m.cache_tick = 0;

        const uint64_t my_ram_b = layer_ram_bytes[static_cast<size_t>(l)];
        uint64_t layer_dyn_bud = 0;
        if (rem_dyn_budget > 0 && rem_ram_bytes_all > 0 && my_ram_b > 0) {
          layer_dyn_bud = static_cast<uint64_t>(
              (static_cast<double>(rem_dyn_budget) * static_cast<double>(my_ram_b)) /
              static_cast<double>(rem_ram_bytes_all));
          layer_dyn_bud = std::min(layer_dyn_bud, rem_dyn_budget);
        }
        rem_ram_bytes_all = (rem_ram_bytes_all >= my_ram_b) ? (rem_ram_bytes_all - my_ram_b) : 0ULL;

        if (layer_dyn_bud > 0 && m.layer_max_ff > 0) {
          int raw_caps[4] = {};
          if (m.layer_max_ff <= 4096) {
            raw_caps[0] = 512; raw_caps[1] = 1024; raw_caps[2] = 2048; raw_caps[3] = m.layer_max_ff;
          } else {
            raw_caps[0] = 1024; raw_caps[1] = 2048; raw_caps[2] = 4096; raw_caps[3] = m.layer_max_ff;
          }
          std::vector<int> caps;
          for (int c = 0; c < 4; ++c) {
            const int v = std::min(raw_caps[c], m.layer_max_ff);
            if (caps.empty() || v > caps.back()) caps.push_back(v);
          }
          const size_t n_caps = caps.size();
          std::vector<std::vector<int>> b_les(n_caps);
          std::vector<int> b_max_ff(n_caps, 0);
          std::vector<uint64_t> b_off_b(n_caps, 0ULL);
          for (int le : ram_les) {
            const int ffe = m.exp_ff_loc(le);
            size_t bi = n_caps - 1;
            for (size_t c = 0; c < n_caps; ++c) {
              if (ffe <= caps[c]) { bi = c; break; }
            }
            b_les[bi].push_back(le);
            b_max_ff[bi] = std::max(b_max_ff[bi], ffe);
            b_off_b[bi] += static_cast<uint64_t>(m.exp_pair_bytes_loc(le));
          }
          size_t dyn_ub = 0, dyn_db = 0;
          std::vector<int> dyn_init_les;
          std::vector<uint64_t> dyn_init_uoffs, dyn_init_doffs;
          uint64_t used_layer_dyn = 0;
          for (size_t c = 0; c < n_caps; ++c) {
            if (b_les[c].empty() || b_max_ff[c] <= 0 || my_ram_b == 0) continue;
            const size_t su = static_cast<size_t>(b_max_ff[c]) * m.up_row_bytes;
            const size_t sd = static_cast<size_t>(b_max_ff[c] >> 7) * m.dn_blk_bytes;
            const uint64_t sp = static_cast<uint64_t>(su + sd);
            if (sp == 0) continue;
            const uint64_t share = static_cast<uint64_t>(
                (static_cast<double>(layer_dyn_bud) * static_cast<double>(b_off_b[c])) / static_cast<double>(my_ram_b));
            int ns = std::min(static_cast<int>(share / sp), static_cast<int>(b_les[c].size()));
            while (ns > 0 && used_layer_dyn + static_cast<uint64_t>(ns) * sp > layer_dyn_bud) --ns;
            if (ns <= 0) continue;
            used_layer_dyn += static_cast<uint64_t>(ns) * sp;
            const int cls_idx = static_cast<int>(m.dyn_classes.size());
            MoeLayerWeights::DynSizeClass dc{};
            dc.max_ff = b_max_ff[c];
            dc.slot_up_bytes = su;
            dc.slot_dn_bytes = sd;
            dc.up_base_off = dyn_ub;
            dc.dn_base_off = dyn_db;
            dc.n_slots = ns;
            dc.slot_exp.assign(static_cast<size_t>(ns), -1);
            dyn_ub += static_cast<size_t>(ns) * su;
            dyn_db += static_cast<size_t>(ns) * sd;
            dyn_slots_tot += ns;
            for (int le : b_les[c]) m.exp_dyn_class[static_cast<size_t>(le)] = static_cast<int8_t>(cls_idx);
            for (int s = 0; s < ns; ++s) {
              const int le = b_les[c][static_cast<size_t>(s)];
              dc.slot_exp[static_cast<size_t>(s)] = le;
              m.vram_slot[static_cast<size_t>(le)] = s;
              dyn_init_les.push_back(le);
              dyn_init_uoffs.push_back(dc.up_base_off + static_cast<size_t>(s) * dc.slot_up_bytes);
              dyn_init_doffs.push_back(dc.dn_base_off + static_cast<size_t>(s) * dc.slot_dn_bytes);
            }
            m.dyn_classes.push_back(std::move(dc));
          }
          if (dyn_ub > 0 && dyn_db > 0) {
            tmp_up.assign(dyn_ub, 0u);
            tmp_dn.assign(dyn_db, 0u);
            swizzle_experts_list_parallel(*mf, pfx, m, dyn_init_les, dyn_init_uoffs, dyn_init_doffs,
                                          tmp_up.data(), tmp_dn.data());
            VX_CK_ALLOC(cudaMalloc(&m.d_dyn_up_slab, dyn_ub));
            VX_CK_ALLOC(cudaMalloc(&m.d_dyn_dn_slab, dyn_db));
            VX_CK(cudaMemcpy(m.d_dyn_up_slab, tmp_up.data(), dyn_ub, cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(m.d_dyn_dn_slab, tmp_dn.data(), dyn_db, cudaMemcpyHostToDevice));
            out_local_res_bytes += dyn_ub + dyn_db;
            const uint64_t spent = static_cast<uint64_t>(dyn_ub + dyn_db);
            rem_dyn_budget = (rem_dyn_budget > spent) ? (rem_dyn_budget - spent) : 0ULL;
          }
        }

        // Copy raw canonical VTQ weights into NUMA-interleaved host RAM for LocalRam overflow layers.
        m.h_up_off.resize(static_cast<size_t>(m.E_l + 1), 0ULL);
        m.h_dn_off.resize(static_cast<size_t>(m.E_l + 1), 0ULL);
        const uint64_t u_base = m.gguf_up_off[static_cast<size_t>(m.e0)];
        const uint64_t d_base = m.gguf_dn_off[static_cast<size_t>(m.e0)];
        for (int le = 0; le <= m.E_l; ++le) {
          m.h_up_off[static_cast<size_t>(le)] = m.gguf_up_off[static_cast<size_t>(m.e0 + le)] - u_base;
          m.h_dn_off[static_cast<size_t>(le)] = m.gguf_dn_off[static_cast<size_t>(m.e0 + le)] - d_base;
        }
        m.h_up_raw_bytes = static_cast<size_t>(m.h_up_off[static_cast<size_t>(m.E_l)]);
        m.h_down_raw_bytes = static_cast<size_t>(m.h_dn_off[static_cast<size_t>(m.E_l)]);
        if (m.h_up_raw_bytes > 0 && m.h_down_raw_bytes > 0) {
          const int tgt_nd = numa_nodes.empty()
                                 ? -1
                                 : numa_nodes[static_cast<size_t>((m.E_l > 0) ? (m.e0 / m.E_l) : 0) % numa_nodes.size()];
          m.host_numa_node = static_cast<int8_t>(tgt_nd);
          const std::vector<int> bind_nds = (tgt_nd >= 0) ? std::vector<int>{tgt_nd} : numa_nodes;
          m.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_up_raw_bytes, bind_nds);
          m.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(m.h_down_raw_bytes, bind_nds);
          copy_experts_raw_parallel(*mf, pfx, m, m.h_up_raw, m.h_down_raw, tgt_nd);
        }
      }
      m.n_res = static_cast<int>(st_les.size()) + dyn_slots_tot;
    }

    if (rank_has_mtp_offload[static_cast<size_t>(r)] != 0u && Rk.mtp.loaded) {
      MoeLayerWeights& mm = Rk.mtp.moe;
      mm.is_ragged = true;
      mm.all_live_resident = false;
      mm.has_remote = false;
      mm.remote_exp.clear();
      mm.n_res = 0;
      mm.static_up_off.assign(static_cast<size_t>(mm.E_l), MoeLayerWeights::kNoOff);
      mm.static_dn_off.assign(static_cast<size_t>(mm.E_l), MoeLayerWeights::kNoOff);
      mm.vram_slot.assign(static_cast<size_t>(mm.E_l), -1);
      mm.exp_dyn_class.assign(static_cast<size_t>(mm.E_l), static_cast<int8_t>(-1));
      mm.exp_hits.assign(static_cast<size_t>(mm.E_l), 0u);
      mm.exp_last_used.assign(static_cast<size_t>(mm.E_l), 0u);
      mm.cache_tick = 0;
      mm.h_up_off.resize(static_cast<size_t>(mm.E_l + 1), 0ULL);
      mm.h_dn_off.resize(static_cast<size_t>(mm.E_l + 1), 0ULL);
      const uint64_t u_base = mm.gguf_up_off[static_cast<size_t>(mm.e0)];
      const uint64_t d_base = mm.gguf_dn_off[static_cast<size_t>(mm.e0)];
      for (int le = 0; le <= mm.E_l; ++le) {
        mm.h_up_off[static_cast<size_t>(le)] = mm.gguf_up_off[static_cast<size_t>(mm.e0 + le)] - u_base;
        mm.h_dn_off[static_cast<size_t>(le)] = mm.gguf_dn_off[static_cast<size_t>(mm.e0 + le)] - d_base;
      }
      mm.h_up_raw_bytes = static_cast<size_t>(mm.h_up_off[static_cast<size_t>(mm.E_l)]);
      mm.h_down_raw_bytes = static_cast<size_t>(mm.h_dn_off[static_cast<size_t>(mm.E_l)]);
      if (mm.h_up_raw_bytes > 0 && mm.h_down_raw_bytes > 0) {
        const int tgt_nd = numa_nodes.empty()
                               ? -1
                               : numa_nodes[static_cast<size_t>((mm.E_l > 0) ? (mm.e0 / mm.E_l) : 0) % numa_nodes.size()];
        mm.host_numa_node = static_cast<int8_t>(tgt_nd);
        const std::vector<int> bind_nds = (tgt_nd >= 0) ? std::vector<int>{tgt_nd} : numa_nodes;
        mm.h_up_raw = M5CpuMoePool::alloc_numa_interleaved(mm.h_up_raw_bytes, bind_nds);
        mm.h_down_raw = M5CpuMoePool::alloc_numa_interleaved(mm.h_down_raw_bytes, bind_nds);
        copy_experts_raw_parallel(*mtp_mf, "mtp.blk.0.", mm, mm.h_up_raw, mm.h_down_raw, tgt_nd);
      }
    }
  }

  // Step 6: Join RemoteAux worker ASSIGN completion.
  if (ra_th.th.joinable()) ra_th.th.join();
  if (!ra_assign_ok) {
    remote_aux->shutdown();
    remote_aux.reset();
    fail("mistral5: remote-aux ASSIGN failed on {}: {}", cfg.remote_aux, ra_assign_err);
  }
  out_any_local_ram_offload = (plan.local_ram_count != 0) || any_mtp_offload;
  if (ra_entries.empty()) {
    if (out_any_local_ram_offload) {
      std::fprintf(stderr,
                   "mistral5: note: --remote-aux worker accepted 0 experts (%u trunk expert(s)%s remain in local RAM S3 offload); "
                   "closing idle --remote-aux connection\n",
                   plan.local_ram_count, any_mtp_offload ? " + MTP" : "");
    } else {
      std::fprintf(stderr, "mistral5: note: local VRAM fits 100%% of experts; closing idle --remote-aux connection\n");
    }
    remote_aux->shutdown();
    remote_aux.reset();
    return;
  }

  remote_aux_active = true;
  remote_res_count_all = plan.remote_vram_count;
  remote_all_vram_2server = plan.all_vram_2server && !any_mtp_offload;
  out_remote_res_bytes = plan.remote_vram_bytes;
}


void Mistral5Engine::Impl::ensure_dsa_graph_scratch(RankCtx& Rk) {
  VX_CK(cudaSetDevice(Rk.dev));
  if (!Rk.d_idx_scores_graph) {
    const size_t n = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores_graph, n * sizeof(float)));
  }
  if (!Rk.d_idx_topk_graph) {
    const size_t n = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk);
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk_graph, n * sizeof(int32_t)));
    VX_CK(cudaMemset(Rk.d_idx_topk_graph, 0, n * sizeof(int32_t)));
  }
}


void Mistral5Engine::Impl::ensure_dsa_scratch(RankCtx& Rk, int R) {
  const size_t need_scores = dsa_score_rows(R) * static_cast<size_t>(cfg.max_context);
  const size_t need_idx = static_cast<size_t>(R) * static_cast<size_t>(idx_topk);
  const bool grow_scores = (!Rk.d_idx_scores || Rk.idx_scores_cap < need_scores);
  const bool grow_idx = (!Rk.d_idx_topk || Rk.idx_topk_cap < need_idx);
  if (!grow_scores && !grow_idx) return;
  invalidate_graph_cache();
  VX_CK(cudaSetDevice(Rk.dev));
  VX_CK(cudaStreamSynchronize(Rk.stream));
  if (grow_scores) {
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_scores));
    Rk.idx_scores_cap = 0;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_scores, need_scores * sizeof(float)));
    Rk.idx_scores_cap = need_scores;
  }
  if (grow_idx) {
    free_dev(reinterpret_cast<void*&>(Rk.d_idx_topk));
    Rk.idx_topk_cap = 0;
    VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_topk, need_idx * sizeof(int32_t)));
    VX_CK(cudaMemset(Rk.d_idx_topk, 0, need_idx * sizeof(int32_t)));
    Rk.idx_topk_cap = need_idx;
  }
}


void Mistral5Engine::Impl::ensure_wy_scratch(RankCtx& Rk, int T) {
  const size_t need = kern::m5_gdp_wy_workspace_floats(T, Rk.H_l);
  if (Rk.d_wy_ws && Rk.wy_ws_floats >= need) return;
  invalidate_graph_cache();
  VX_CK(cudaSetDevice(Rk.dev));
  VX_CK(cudaStreamSynchronize(Rk.stream));
  free_dev(reinterpret_cast<void*&>(Rk.d_wy_ws));
  Rk.wy_ws_floats = 0;
  VX_CK_ALLOC(cudaMalloc(&Rk.d_wy_ws, need * sizeof(float)));
  Rk.wy_ws_floats = need;
}


size_t Mistral5Engine::Impl::lazy_prefill_scratch_reserve_bytes(const RankCtx& Rk) const {
  size_t reserve = 0;
  const int eff_pf_rows = pp_hybrid ? std::min(Rk.buf_rows, pp_buf_rows) : Rk.buf_rows;
  const int eff_max_ff = (Rk.max_exp_ff > 0) ? Rk.max_exp_ff : exp_ff;
  // Reserve optional FP16 prefill VTQ rotation buffers so tight VRAM packing never starves HMMA/cuBLAS prefill!
  // On 100%-resident W_dn neuron-major (VTQ-NM) checkpoints without RemoteAux, only d_z_rot_f16 (1.5 MiB) is needed.
  if (!det_mode() && vtq_prefill_f16) {
    if (!Rk.d_z_rot_f16) {
      reserve += static_cast<size_t>(Rk.buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half);
    }
    const bool need_h_rot_res = !Rk.all_local_moe_nm || !cfg.remote_aux.empty();
    if (need_h_rot_res && !Rk.d_exp_h_rot_f16) {
      reserve += static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(eff_max_ff) * sizeof(__half);
    }
  }
  if (Rk.is_ep_aux) {
    if (!det_mode() && Rk.cublas.usable) {
      const size_t w_vtq = std::min<size_t>(static_cast<size_t>(eff_max_ff) * static_cast<size_t>(D_lat),
                                            16ULL * 1024ULL * 1024ULL);
      if (w_vtq > Rk.cublas.w_cap) reserve += (w_vtq - Rk.cublas.w_cap) * sizeof(__half);
      const size_t x_vtq = 512ULL * static_cast<size_t>(D_lat);
      if (x_vtq > Rk.cublas.x_cap) reserve += (x_vtq - Rk.cublas.x_cap) * sizeof(__half);
      const size_t o_vtq = 512ULL * static_cast<size_t>(D_lat);
      if (o_vtq > Rk.cublas.moe_out_cap) reserve += (o_vtq - Rk.cublas.moe_out_cap) * sizeof(float);
    }
    return reserve;
  }
  if ((Rk.n_mqa_local > 0 || (Rk.owns_head_and_mtp && mtp_mf)) && cfg.max_context > idx_topk) {
    const size_t max_scores = dsa_score_rows(eff_pf_rows) * static_cast<size_t>(cfg.max_context);
    if (max_scores > Rk.idx_scores_cap) {
      reserve += (max_scores - Rk.idx_scores_cap) * sizeof(float);
    }
    const size_t max_topk = static_cast<size_t>(eff_pf_rows) * static_cast<size_t>(idx_topk);
    if (max_topk > Rk.idx_topk_cap) {
      reserve += (max_topk - Rk.idx_topk_cap) * sizeof(int32_t);
    }
    if (!pp_multi) {
      const size_t g_sc_b = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(cfg.max_context) * sizeof(float);
      if (g_sc_b <= (64ULL << 20)) {
        if (!Rk.d_idx_scores_graph) reserve += g_sc_b;
        if (!Rk.d_idx_topk_graph) {
          reserve += static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(idx_topk) * sizeof(int32_t);
        }
      }
    }
  }
  if (Rk.n_gdp_local > 0) {
    const size_t max_wy = kern::m5_gdp_wy_workspace_floats(eff_pf_rows, Rk.H_l);
    if (max_wy > Rk.wy_ws_floats) {
      reserve += (max_wy - Rk.wy_ws_floats) * sizeof(float);
    }
  }
  if (!det_mode() && Rk.cublas.usable) {
    // Reserve cuBLAS lazy FP16 dequant tile (capped at 64 MB = 32M halves) + x_f16 + moe_out_f32 scratch.
    constexpr size_t kMaxWF16Elems = 32ULL * 1024ULL * 1024ULL;
    if (kMaxWF16Elems > Rk.cublas.w_cap) {
      reserve += (kMaxWF16Elems - Rk.cublas.w_cap) * sizeof(__half);
    }
    const int eff_f_cb = Rk.has_dense_ffn_local ? Rk.F_l : 0;
    const int mtp_k_cb = (Rk.owns_head_and_mtp && mtp_mf) ? (2 * D) : 0;
    const int max_k_cb = std::max({D, eff_f_cb, Rk.SF_l, Rk.Q_l * 256, mtp_k_cb});
    const size_t max_x_f16 = static_cast<size_t>(eff_pf_rows) * static_cast<size_t>(max_k_cb);
    if (max_x_f16 > Rk.cublas.x_cap) {
      reserve += (max_x_f16 - Rk.cublas.x_cap) * sizeof(__half);
    }
    const size_t o_vtq = 512ULL * static_cast<size_t>(D_lat);
    if (o_vtq > Rk.cublas.moe_out_cap) {
      reserve += (o_vtq - Rk.cublas.moe_out_cap) * sizeof(float);
    }
  }
  return reserve;
}


bool Mistral5Engine::Impl::ensure_vtq_f16_scratch(RankCtx& Rk, bool need_h_rot) {
  if (Rk.d_z_rot_f16 && (!need_h_rot || Rk.d_exp_h_rot_f16)) return true;
  VX_CK(cudaSetDevice(Rk.dev));
  if (!Rk.d_z_rot_f16) {
    if (Rk.vtq_f16_z_tried) return false;
    Rk.vtq_f16_z_tried = true;
    const size_t z_bytes = static_cast<size_t>(Rk.buf_rows) * static_cast<size_t>(D_lat) * sizeof(__half);
    const size_t need_free = (32ULL << 20) + lazy_prefill_scratch_reserve_bytes(Rk);
    size_t vfree = 0, vtot = 0;
    if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess || vfree < need_free) {
      (void)cudaGetLastError();
      return false;
    }
    if (cudaMalloc(&Rk.d_z_rot_f16, z_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      Rk.d_z_rot_f16 = nullptr;
      return false;
    }
  }
  if (!need_h_rot) return true;
  if (Rk.d_exp_h_rot_f16) return true;
  if (Rk.vtq_f16_tried) return false;
  Rk.vtq_f16_tried = true;
  const int eff_max_ff = (Rk.max_exp_ff > 0) ? Rk.max_exp_ff : exp_ff;
  const size_t h_bytes = static_cast<size_t>(Rk.max_cells_cap) * static_cast<size_t>(eff_max_ff) * sizeof(__half);
  const size_t need_free = (32ULL << 20) + std::max(h_bytes, lazy_prefill_scratch_reserve_bytes(Rk));
  size_t vfree = 0, vtot = 0;
  if (cudaMemGetInfo(&vfree, &vtot) != cudaSuccess || vfree < need_free) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaMalloc(&Rk.d_exp_h_rot_f16, h_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    Rk.d_exp_h_rot_f16 = nullptr;
    return false;
  }
  return true;
}


// ---- Multi-Stage PP Topology Probe, Layer Descriptors & Per-Stage Collectives ----
std::vector<M5PpLayerDesc> Mistral5Engine::Impl::build_pp_layer_descs(uint64_t& out_lm_head_bytes) const {
  out_lm_head_bytes = 0ULL;
  if (const auto* t_out = find_role(*mf, "", "output", false)) {
    out_lm_head_bytes = t_out->nbytes;
  } else if (const auto* t_emb = find_role(*mf, "", "token_embd", false)) {
    out_lm_head_bytes = t_emb->nbytes;
  }
  std::vector<M5PpLayerDesc> out(static_cast<size_t>(hp.n_layer));
  auto add_b = [&](const std::string& pfx, const char* role, uint64_t& dst) {
    if (const auto* t = find_role(*mf, pfx, role, false)) dst += t->nbytes;
  };
  for (int l = 0; l < hp.n_layer; ++l) {
    M5PpLayerDesc& ld = out[static_cast<size_t>(l)];
    ld.layer_idx = l;
    ld.is_gdp = (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN);
    ld.is_moe = (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::MoE);
    ld.is_dense = (ffn_kinds[static_cast<size_t>(l)] == model::FfnKind::DenseReLU2);
    const std::string pfx = std::format("blk.{}.", l);
    if (ld.is_gdp) {
      add_b(pfx, "attn_norm", ld.replicated_dense_bytes);
      add_b(pfx, "attn_q", ld.sharded_dense_bytes);
      add_b(pfx, "attn_k", ld.sharded_dense_bytes);
      add_b(pfx, "attn_v", ld.sharded_dense_bytes);
      add_b(pfx, "attn_gate", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_out", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_alpha", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_beta", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_conv1d", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_a", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_dt.bias", ld.sharded_dense_bytes);
      add_b(pfx, "ssm_norm", ld.sharded_dense_bytes);
    } else {
      add_b(pfx, "attn_norm", ld.replicated_dense_bytes);
      add_b(pfx, "attn_q", ld.sharded_dense_bytes);
      add_b(pfx, "attn_output", ld.sharded_dense_bytes);
      add_b(pfx, "attn_k", ld.replicated_dense_bytes);
      add_b(pfx, "attn_v", ld.replicated_dense_bytes);
      add_b(pfx, "indexer.attn_q_b", ld.replicated_dense_bytes);
      add_b(pfx, "indexer.attn_k", ld.replicated_dense_bytes);
      add_b(pfx, "indexer.proj", ld.replicated_dense_bytes);
    }
    if (ld.is_dense) {
      add_b(pfx, "ffn_norm", ld.replicated_dense_bytes);
      add_b(pfx, "ffn_up", ld.sharded_dense_bytes);
      add_b(pfx, "ffn_down", ld.sharded_dense_bytes);
    } else if (ld.is_moe) {
      add_b(pfx, "ffn_norm", ld.replicated_dense_bytes);
      add_b(pfx, "ffn_shortcut_norm", ld.replicated_dense_bytes);
      add_b(pfx, "ffn_routed_norm", ld.replicated_dense_bytes);
      add_b(pfx, "ffn_routed_up", ld.replicated_dense_bytes);
      uint64_t gate_b = 0ULL;
      if (const auto* tg = find_role(*mf, pfx, "ffn_gate_inp", false)) {
        gate_b = (router_f16 && tg->type == static_cast<uint32_t>(GgmlType::F32)) ? (tg->nbytes / 2ULL) : tg->nbytes;
      }
      uint64_t rdn_b = 0ULL;
      if (const auto* tr = find_role(*mf, pfx, "ffn_routed_down", false)) rdn_b = tr->nbytes;
      ld.seg_route_bytes = gate_b + rdn_b;
      ld.replicated_dense_bytes += ld.seg_route_bytes;
      add_b(pfx, "ffn_up_shexp", ld.sharded_dense_bytes);
      add_b(pfx, "ffn_down_shexp", ld.sharded_dense_bytes);
      add_b(pfx, "ffn_up_exps", ld.exp_bytes);
      add_b(pfx, "ffn_down_exps", ld.exp_bytes);
    }
  }
  return out;
}

M5PpNodeTopology Mistral5Engine::Impl::probe_local_pp_topology(const std::vector<int>& devs) const {
  M5PpNodeTopology topo{};
  topo.node_id = 0;
  topo.strict_iommu = host_iommu_strict_pcie();
  const int n = static_cast<int>(devs.size());
  topo.gpus.resize(static_cast<size_t>(n));
  topo.nvlink_adj.assign(static_cast<size_t>(n), std::vector<uint8_t>(static_cast<size_t>(n), 0u));
  topo.p2p_adj.assign(static_cast<size_t>(n), std::vector<uint8_t>(static_cast<size_t>(n), 0u));
  for (int i = 0; i < n; ++i) {
    const int dev = devs[static_cast<size_t>(i)];
    VX_CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    VX_CK(cudaGetDeviceProperties(&prop, dev));
    size_t vf = 0, vt = 0;
    VX_CK(cudaMemGetInfo(&vf, &vt));
    topo.gpus[static_cast<size_t>(i)] = {dev, prop.major * 10 + prop.minor,
                                         static_cast<uint64_t>(vt), static_cast<uint64_t>(vf)};
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int can = 0, nat = 0;
      if (cudaDeviceCanAccessPeer(&can, devs[static_cast<size_t>(i)], devs[static_cast<size_t>(j)]) == cudaSuccess &&
          can) {
        topo.p2p_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
        if (cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported,
                                      devs[static_cast<size_t>(i)], devs[static_cast<size_t>(j)]) == cudaSuccess &&
            nat > 0) {
          topo.nvlink_adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1u;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
  }
  return topo;
}

void Mistral5Engine::Impl::init_stage_collectives_and_handoffs(bool p2p_disabled, bool p2p_force_pcie,
                                                               bool launch_blocking, bool ll8_env_on) {
  const bool strict_io = host_iommu_strict_pcie();
  const size_t pp_bytes32 = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(float);
  const size_t pp_bytes16 = static_cast<size_t>(pp_buf_rows) * 3ULL * static_cast<size_t>(D) * sizeof(__half);

  // 1. Per-stage P2P / NVLink / LL8 ring initialization + per-stage pinned metadata
  for (size_t si = 0; si < stages.size(); ++si) {
    PpStageDesc& st = *stages[si];
    st.p2p_all = (!p2p_disabled && st.s_world > 1);
    st.p2p_nvlink = (!p2p_disabled && st.s_world > 1);
    st.p2p_root = st.r_beg;
    st.ll8_pack_mode = ll8_pack_mode;

    if (st.p2p_all) {
      for (int i = st.r_beg; i < st.r_end && st.p2p_all; ++i) {
        for (int j = st.r_beg; j < st.r_end && st.p2p_all; ++j) {
          if (i == j) continue;
          int can = 0;
          if (cudaDeviceCanAccessPeer(&can, ranks[static_cast<size_t>(i)].dev,
                                      ranks[static_cast<size_t>(j)].dev) != cudaSuccess ||
              !can) {
            st.p2p_all = false;
            st.p2p_nvlink = false;
            break;
          }
          int nat = 0;
          if (cudaDeviceGetP2PAttribute(&nat, cudaDevP2PAttrNativeAtomicSupported,
                                        ranks[static_cast<size_t>(i)].dev,
                                        ranks[static_cast<size_t>(j)].dev) != cudaSuccess ||
              nat <= 0) {
            st.p2p_nvlink = false;
          }
        }
      }
      if (st.p2p_all && !st.p2p_nvlink && !p2p_force_pcie && strict_io) {
        st.p2p_all = false;
      }
      if (st.p2p_all) {
        for (int i = st.r_beg; i < st.r_end && st.p2p_all; ++i) {
          VX_CK(cudaSetDevice(ranks[static_cast<size_t>(i)].dev));
          for (int j = st.r_beg; j < st.r_end && st.p2p_all; ++j) {
            if (i == j) continue;
            const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks[static_cast<size_t>(j)].dev, 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (pe != cudaSuccess) {
              (void)cudaGetLastError();
              st.p2p_all = false;
              st.p2p_nvlink = false;
            }
          }
        }
      }
    }
    if (st.ll8_pack_mode == 4 && !(st.p2p_nvlink && st.s_world == 4)) {
      st.ll8_pack_mode = 3;
    }

    // Per-stage LL8 ring (zero cross-stage sharing!)
    const bool st_ll8_want = (st.s_world > 1) && !launch_blocking && ll8_env_on;
    if (st_ll8_want) {
      st.ll8_stride = static_cast<size_t>(kLl8MaxRows) * static_cast<size_t>(D_lat + D);
      const size_t ring_bytes = 4ULL * static_cast<size_t>(st.s_world) * st.ll8_stride * sizeof(uint2);
      const size_t ring_total = ring_bytes + kern::kM5Ll8WrapBarBytes;
      if (st.p2p_all) {
        st.ll8_enabled = true;
        st.ll8_is_host = false;
        for (int r = st.r_beg; r < st.r_end; ++r) {
          RankCtx& Rk = ranks[static_cast<size_t>(r)];
          VX_CK(cudaSetDevice(Rk.dev));
          VX_CK_ALLOC(cudaMalloc(&Rk.d_ll8_ring, ring_total));
          Rk.owns_ll8_ring = true;
          VX_CK(cudaMemset(Rk.d_ll8_ring, 0, ring_total));
          st.ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
        }
      } else {
        bool all_map = true;
        for (int r = st.r_beg; r < st.r_end; ++r) {
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) != cudaSuccess || !prop.canMapHostMemory) {
            all_map = false;
          }
        }
        if (all_map && cudaHostAlloc(&st.h_ll8_ring, ring_total, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
          std::memset(st.h_ll8_ring, 0, ring_total);
          st.ll8_enabled = true;
          st.ll8_is_host = true;
          for (int r = st.r_beg; r < st.r_end; ++r) {
            RankCtx& Rk = ranks[static_cast<size_t>(r)];
            VX_CK(cudaSetDevice(Rk.dev));
            void* dp = nullptr;
            VX_CK(cudaHostGetDevicePointer(&dp, st.h_ll8_ring, 0));
            Rk.d_ll8_ring = static_cast<uint2*>(dp);
            Rk.owns_ll8_ring = false;
            st.ll8_peers.ptr[Rk.s_rank] = Rk.d_ll8_ring;
          }
        } else {
          (void)cudaGetLastError();
        }
      }
    }

    st.topo = {};
    st.topo.rank = 0;
    st.topo.world = st.s_world;
    st.topo.is_hybrid_clique = true;
    int min_sm = 0, min_cc = 70;
    for (int r = st.r_beg; r < st.r_end; ++r) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, ranks[static_cast<size_t>(r)].dev) == cudaSuccess) {
        min_sm = (min_sm == 0) ? prop.multiProcessorCount : std::min(min_sm, prop.multiProcessorCount);
        min_cc = (r == st.r_beg) ? (prop.major * 10 + prop.minor) : std::min(min_cc, prop.major * 10 + prop.minor);
      }
    }
    st.topo.sm_count = (min_sm > 0) ? min_sm : 80;
    st.topo.arch_cc = min_cc;
    st.topo.numa_node = detect_cuda_gpu_numa_node(ranks[static_cast<size_t>(st.r_beg)].dev);
    if (st.s_world <= 1) st.topo.link_kind = multi::CommLinkKind::SingleGpu;
    else if (st.p2p_nvlink && st.p2p_all && !st.ll8_is_host) st.topo.link_kind = multi::CommLinkKind::NvLinkMesh;
    else if (st.p2p_all && !st.ll8_is_host) st.topo.link_kind = multi::CommLinkKind::PcieP2P;
    else st.topo.link_kind = multi::CommLinkKind::HostMailbox;

    VX_CK(cudaSetDevice(ranks[static_cast<size_t>(st.r_beg)].dev));
    for (int p = 0; p < 2; ++p) {
      VX_CK(cudaEventCreate(&st.prof_beg[p]));
      VX_CK(cudaEventCreate(&st.prof_end[p]));
      st.prof_inflight[p] = false;
      VX_CK_ALLOC(cudaHostAlloc(&st.h_meta_sids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&st.h_meta_pids[p], static_cast<size_t>(pp_buf_rows) * sizeof(int32_t), cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&st.h_meta_ch[p], 3 * sizeof(int32_t), cudaHostAllocPortable));
    }
  }

  // 2. Inter-stage handoff probing (stage s tx_rank -> stage s + 1 r_beg)
  for (size_t si = 0; si + 1 < stages.size(); ++si) {
    PpStageDesc& st = *stages[si];
    PpStageDesc& nxt = *stages[si + 1];
    const RankCtx& L0 = ranks[static_cast<size_t>(st.tx_rank())];
    const RankCtx& L1 = ranks[static_cast<size_t>(nxt.r_beg)];
    st.next_handoff_p2p = false;
    // Only use direct P2P handoff when both leads allow P2P AND downstream stage supports P2P fanout (or s_world==1).
    const bool nxt_can_fanout = (nxt.s_world == 1 || nxt.p2p_all);
    if (nxt_can_fanout && !p2p_disabled && (!strict_io || p2p_force_pcie)) {
      int can01 = 0, can10 = 0;
      if (cudaDeviceCanAccessPeer(&can01, L0.dev, L1.dev) == cudaSuccess && can01 &&
          cudaDeviceCanAccessPeer(&can10, L1.dev, L0.dev) == cudaSuccess && can10) {
        bool ok = true;
        VX_CK(cudaSetDevice(L0.dev));
        cudaError_t pe = cudaDeviceEnablePeerAccess(L1.dev, 0);
        if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
        if (ok) {
          VX_CK(cudaSetDevice(L1.dev));
          pe = cudaDeviceEnablePeerAccess(L0.dev, 0);
          if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
          else if (pe != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
        }
        st.next_handoff_p2p = ok;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!st.next_handoff_p2p) {
      for (int p = 0; p < 2; ++p) {
        VX_CK_ALLOC(cudaHostAlloc(&st.h_handoff[p], pp_bytes32, cudaHostAllocPortable));
      }
    }
  }

  // 3. Remote PP TX / RX pinned double buffers
  if (!pp_owns_exit()) {
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_tx_f16[p], pp_bytes16, cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_tx_f32[p], pp_bytes32, cudaHostAllocPortable));
      VX_CK_ALLOC(cudaHostAlloc(&h_pp_tx_ovf[p], sizeof(uint32_t), cudaHostAllocPortable));
    }
  }
  if (!pp_owns_entry()) {
    for (int p = 0; p < 2; ++p) {
      VX_CK_ALLOC(cudaHostAlloc(&h_tail_rx[p], pp_bytes32, cudaHostAllocPortable));
    }
  }
}

void Mistral5Engine::Impl::free_pp_multi_resources() noexcept {
  for (auto& sp : stages) {
    if (!sp) continue;
    if (sp->r_beg >= 0 && static_cast<size_t>(sp->r_beg) < ranks.size() &&
        ranks[static_cast<size_t>(sp->r_beg)].dev_initialized) {
      (void)cudaSetDevice(ranks[static_cast<size_t>(sp->r_beg)].dev);
    }
    for (int p = 0; p < 2; ++p) {
      if (sp->prof_beg[p]) { cudaEventDestroy(sp->prof_beg[p]); sp->prof_beg[p] = nullptr; }
      if (sp->prof_end[p]) { cudaEventDestroy(sp->prof_end[p]); sp->prof_end[p] = nullptr; }
      sp->prof_inflight[p] = false;
    }
    if (sp->h_ll8_ring) { cudaFreeHost(sp->h_ll8_ring); sp->h_ll8_ring = nullptr; }
    for (int p = 0; p < 2; ++p) {
      if (sp->h_handoff[p]) { cudaFreeHost(sp->h_handoff[p]); sp->h_handoff[p] = nullptr; }
      if (sp->h_meta_sids[p]) { cudaFreeHost(sp->h_meta_sids[p]); sp->h_meta_sids[p] = nullptr; }
      if (sp->h_meta_pids[p]) { cudaFreeHost(sp->h_meta_pids[p]); sp->h_meta_pids[p] = nullptr; }
      if (sp->h_meta_ch[p]) { cudaFreeHost(sp->h_meta_ch[p]); sp->h_meta_ch[p] = nullptr; }
    }
  }
  for (int p = 0; p < 2; ++p) {
    if (h_pp_tx_f16[p]) { cudaFreeHost(h_pp_tx_f16[p]); h_pp_tx_f16[p] = nullptr; }
    if (h_pp_tx_f32[p]) { cudaFreeHost(h_pp_tx_f32[p]); h_pp_tx_f32[p] = nullptr; }
    if (h_pp_tx_ovf[p]) { cudaFreeHost(h_pp_tx_ovf[p]); h_pp_tx_ovf[p] = nullptr; }
    if (h_tail_rx[p]) { cudaFreeHost(h_tail_rx[p]); h_tail_rx[p] = nullptr; }
  }
}

// ---- Paged Hybrid VRAM + Mapped Pinned RAM KV Cache Allocation & Page Lifecycle ----

void Mistral5Engine::Impl::allocate_all_ranks_kv_cache() {
  const size_t k_row_b = static_cast<size_t>(kv_k_span_bytes(kv_mode, 256ULL));
  const size_t v_row_b = static_cast<size_t>(kv_v_span_bytes(kv_mode, 256ULL));
  const size_t ks_row_b = static_cast<size_t>(kv_k_scale_span_bytes(kv_mode, 256ULL));
  const size_t vs_row_b = static_cast<size_t>(kv_v_scale_span_bytes(kv_mode, 256ULL));
  const size_t idx_eb = kv_is_f32() ? sizeof(float) : sizeof(__half);
  const size_t idx_row_b = 128ULL * idx_eb;
  const uint64_t kv_tok_b = static_cast<uint64_t>(k_row_b + v_row_b + ks_row_b + vs_row_b);
  const int32_t max_pages = (cfg.max_context + kern::kM5KvPage - 1) >> kern::kM5KvPageShift;
  const int32_t full_static_pages = cfg.max_requests * max_pages;
  KvRamPolicy eff_policy = detail::resolve_m5_kv_ram_policy(cfg);
  double eff_kv_ram_gb = cfg.kv_ram_gb;
  if (!cfg.kv_ram_gb_explicit && eff_kv_ram_gb < 0.0 && eff_policy != KvRamPolicy::ForceOff) {
    if (const char* e = std::getenv("VX_KV_RAM_GB"); e && *e) {
      if (auto parsed = tier::parse_optional_gb_or_auto(e, "VX_KV_RAM_GB")) {
        if (*parsed == 0.0) {
          if (eff_policy != KvRamPolicy::ForceOn) {
            eff_kv_ram_gb = 0.0;
            eff_policy = KvRamPolicy::ForceOff;
          }
        } else {
          eff_kv_ram_gb = *parsed;
          eff_policy = KvRamPolicy::ForceOn;
        }
      }
    }
  }
  if (eff_kv_ram_gb == 0.0) {
    eff_policy = KvRamPolicy::ForceOff;
  } else if (eff_kv_ram_gb > 0.0 && eff_policy != KvRamPolicy::ForceOff) {
    eff_policy = KvRamPolicy::ForceOn;
  }

  // Honor explicit tuning fields AND environment vars (VX_KV_POOL_PAGES / VX_KV_RAM_PAGES / VX_KV_BUDGET_MB)
  // even when Mistral5Config is constructed programmatically outside parse_mistral5_config().
  bool eff_pool_pages_set = cfg.kv_pool_pages_set;
  int32_t eff_pool_pages = cfg.kv_pool_pages;
  if (!eff_pool_pages_set) {
    if (const char* e = std::getenv("VX_KV_POOL_PAGES"); e && *e) {
      eff_pool_pages_set = true;
      eff_pool_pages = std::max(0, std::atoi(e));
    }
  }
  bool eff_ram_pages_set = cfg.kv_ram_pages_set && cfg.kv_ram_pages > 0;
  int32_t eff_ram_pages = eff_ram_pages_set ? cfg.kv_ram_pages : 0;
  if (!eff_ram_pages_set) {
    if (const char* e = std::getenv("VX_KV_RAM_PAGES"); e && *e) {
      const int32_t parsed = std::max(0, std::atoi(e));
      if (parsed > 0) {
        eff_ram_pages_set = true;
        eff_ram_pages = parsed;
      }
    }
  }
  int64_t eff_vram_mb = cfg.kv_vram_mb;
  if (eff_vram_mb <= 0) {
    if (const char* e = std::getenv("VX_KV_BUDGET_MB"); e && *e) {
      eff_vram_mb = std::max<int64_t>(0, std::atoll(e));
    }
  }
  const bool has_explicit_vram_override = eff_pool_pages_set || (eff_vram_mb > 0);

  // Step 1: Probe per-rank free VRAM, total VRAM, host-mapping capability, and exact expert weight bytes.
  std::vector<uint64_t> rank_usable_vram(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> rank_total_vram(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> rank_exp_bytes(static_cast<size_t>(W), 0ULL);
  std::vector<uint8_t> rank_can_map(static_cast<size_t>(W), 0u);
  std::vector<uint8_t> rank_has_kv(static_cast<size_t>(W), 0u);
  int n_kv_ranks = 0;
  uint64_t sum_usable_vram = 0ULL;
  uint64_t sum_exp_bytes = 0ULL;
  for (int r = 0; r < W; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));
    size_t vf = 0, vt = 0;
    if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) {
      (void)cudaGetLastError();
      vf = 0;
      vt = 0;
    }
    const uint64_t lazy_res = static_cast<uint64_t>(lazy_prefill_scratch_reserve_bytes(Rk));
    rank_usable_vram[static_cast<size_t>(r)] =
        compute_m5_usable_vram_after_wddm(Rk.dev, vf, vt, cfg.vram_margin_gb, lazy_res);
    rank_total_vram[static_cast<size_t>(r)] = static_cast<uint64_t>(vt);
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, Rk.dev) == cudaSuccess && can_map != 0) {
      rank_can_map[static_cast<size_t>(r)] = 1u;
    } else {
      (void)cudaGetLastError();
    }
    uint64_t eb = 0ULL;
    for (int l = Rk.layer_beg; l < Rk.layer_end; ++l) {
      if (ffn_kinds[static_cast<size_t>(l)] != model::FfnKind::MoE) continue;
      const MoeLayerWeights& m = Rk.layers[static_cast<size_t>(l)].moe;
      if (m.E_l > 0 && static_cast<size_t>(m.e0 + m.E_l) < m.gguf_up_off.size() &&
          static_cast<size_t>(m.e0 + m.E_l) < m.gguf_dn_off.size()) {
        eb += (m.gguf_up_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_up_off[static_cast<size_t>(m.e0)]) +
              (m.gguf_dn_off[static_cast<size_t>(m.e0 + m.E_l)] - m.gguf_dn_off[static_cast<size_t>(m.e0)]);
      }
    }
    if (Rk.mtp.loaded) {
      const MoeLayerWeights& mm = Rk.mtp.moe;
      if (mm.E_l > 0 && static_cast<size_t>(mm.e0 + mm.E_l) < mm.gguf_up_off.size() &&
          static_cast<size_t>(mm.e0 + mm.E_l) < mm.gguf_dn_off.size()) {
        eb += (mm.gguf_up_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_up_off[static_cast<size_t>(mm.e0)]) +
              (mm.gguf_dn_off[static_cast<size_t>(mm.e0 + mm.E_l)] - mm.gguf_dn_off[static_cast<size_t>(mm.e0)]);
      }
    }
    rank_exp_bytes[static_cast<size_t>(r)] = eb;
    sum_usable_vram += rank_usable_vram[static_cast<size_t>(r)];
    sum_exp_bytes += eb;
    const bool has_kv = !Rk.is_ep_aux && (Rk.n_mqa_local > 0 || (Rk.owns_head_and_mtp && mtp_mf));
    if (has_kv) {
      rank_has_kv[static_cast<size_t>(r)] = 1u;
      ++n_kv_ranks;
    }
  }
  if (n_kv_ranks == 0) return;

  // Step 2: Estimate S3 host-offload expert bytes so mapped pinned KV never starves host RAM or OOM-kills.
  uint64_t est_s3_host_exp_bytes = 0ULL;
  if (cfg.remote_aux.empty()) {
    if (!ep_aux || sum_exp_bytes > sum_usable_vram) {
      for (int r = 0; r < W; ++r) {
        if (rank_exp_bytes[static_cast<size_t>(r)] > rank_usable_vram[static_cast<size_t>(r)]) {
          est_s3_host_exp_bytes += rank_exp_bytes[static_cast<size_t>(r)];
        }
      }
    }
  }
  const uint64_t avail_ram = platform::ram_probe().avail;
  const uint64_t ram_reserve = std::max<uint64_t>(3ULL << 30, avail_ram / 4ULL);
  uint64_t host_kv_budget_total =
      (avail_ram > est_s3_host_exp_bytes + ram_reserve) ? (avail_ram - est_s3_host_exp_bytes - ram_reserve) : 0ULL;
  const bool has_kv_ram_gb_cap =
      (eff_kv_ram_gb == 0.0) || (std::isfinite(eff_kv_ram_gb) && eff_kv_ram_gb > 0.0);
  if (eff_kv_ram_gb == 0.0) {
    host_kv_budget_total = 0ULL;
  } else if (std::isfinite(eff_kv_ram_gb) && eff_kv_ram_gb > 0.0) {
    const uint64_t cap_bytes = static_cast<uint64_t>(std::min(eff_kv_ram_gb, 1e6) * 1e9);
    host_kv_budget_total = std::min(host_kv_budget_total, cap_bytes);
  }
  const uint64_t host_kv_budget_per_rank =
      host_kv_budget_total / static_cast<uint64_t>(std::max(1, n_kv_ranks));

  // Helper to cleanly free partially allocated mapped pinned RAM KV buffers on OOM backoff.
  auto free_rank_kv_ram = [](RankCtx& Rk) noexcept {
    auto fh = [](void*& hp) noexcept {
      if (hp) {
        (void)cudaFreeHost(hp);
        hp = nullptr;
      }
    };
    fh(Rk.h_kv_k_ram);
    fh(Rk.h_kv_v_ram);
    fh(reinterpret_cast<void*&>(Rk.h_kv_k_scale_ram));
    fh(reinterpret_cast<void*&>(Rk.h_kv_v_scale_ram));
    fh(Rk.h_idx_k_ram);
    Rk.d_kv_k_ram = nullptr;
    Rk.d_kv_v_ram = nullptr;
    Rk.d_kv_k_scale_ram = nullptr;
    Rk.d_kv_v_scale_ram = nullptr;
    Rk.d_idx_k_ram = nullptr;
    fh(Rk.h_mtp_kv_k_ram);
    fh(Rk.h_mtp_kv_v_ram);
    fh(reinterpret_cast<void*&>(Rk.h_mtp_kv_k_scale_ram));
    fh(reinterpret_cast<void*&>(Rk.h_mtp_kv_v_scale_ram));
    fh(Rk.h_mtp_idx_k_ram);
    Rk.d_mtp_kv_k_ram = nullptr;
    Rk.d_mtp_kv_v_ram = nullptr;
    Rk.d_mtp_kv_k_scale_ram = nullptr;
    Rk.d_mtp_kv_v_scale_ram = nullptr;
    Rk.d_mtp_idx_k_ram = nullptr;
  };

  auto alloc_mapped_slab = [](void*& h_ptr, void*& d_ptr, size_t bytes) noexcept -> bool {
    h_ptr = nullptr;
    d_ptr = nullptr;
    if (bytes == 0) return true;
    if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
      (void)cudaGetLastError();
      h_ptr = nullptr;
      return false;
    }
    if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      (void)cudaFreeHost(h_ptr);
      h_ptr = nullptr;
      d_ptr = nullptr;
      return false;
    }
    return true;
  };

  // Step 3: Decide per-rank KV tiering (Flat VRAM vs Paged Hybrid VRAM+RAM vs Pure RAM) and allocate.
  for (int r = 0; r < W; ++r) {
    if (!rank_has_kv[static_cast<size_t>(r)]) continue;
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    VX_CK(cudaSetDevice(Rk.dev));

    const uint64_t n_trunk_l = static_cast<uint64_t>(std::max(0, Rk.n_mqa_local));
    const uint64_t n_mtp_l = (Rk.owns_head_and_mtp && mtp_mf) ? 1ULL : 0ULL;
    const uint64_t n_tot_l = n_trunk_l + n_mtp_l;
    if (n_tot_l == 0ULL) continue;

    const uint64_t kv_page_b = n_tot_l * static_cast<uint64_t>(kern::kM5KvPage) * kv_tok_b;
    const uint64_t idx_page_b = n_tot_l * static_cast<uint64_t>(kern::kM5KvPage) * static_cast<uint64_t>(idx_row_b);
    const uint64_t full_page_b = kv_page_b + idx_page_b;
    const uint64_t full_static_flat_b =
        static_cast<uint64_t>(cfg.max_requests) * static_cast<uint64_t>(cfg.max_context) * n_tot_l *
        (kv_tok_b + static_cast<uint64_t>(idx_row_b));
    const uint64_t bt_bytes =
        static_cast<uint64_t>(cfg.max_requests) * static_cast<uint64_t>(max_pages) * sizeof(int32_t);
    const uint64_t usable_vram = rank_usable_vram[static_cast<size_t>(r)];
    const uint64_t total_vram = rank_total_vram[static_cast<size_t>(r)];
    const uint64_t exp_b = rank_exp_bytes[static_cast<size_t>(r)];
    const bool can_map = (rank_can_map[static_cast<size_t>(r)] != 0u);
    const bool can_ram_kv = can_map && (host_kv_budget_per_rank >= full_page_b * 2ULL);

    bool use_paged = false;
    int32_t usable_vram_pg = 0;
    int32_t usable_ram_pg = 0;
    bool idx_in_vram = true;

    if (eff_policy == KvRamPolicy::ForceOff) {
      if (!has_explicit_vram_override) {
        use_paged = false;
      } else {
        use_paged = true;
        if (eff_pool_pages_set) {
          usable_vram_pg = std::clamp<int32_t>(eff_pool_pages, 1, full_static_pages);
        } else {
          const uint64_t bud_b = static_cast<uint64_t>(eff_vram_mb) << 20;
          const uint64_t fit = (bud_b > bt_bytes + full_page_b) ? ((bud_b - bt_bytes) / full_page_b - 1ULL) : 1ULL;
          usable_vram_pg = static_cast<int32_t>(std::clamp<uint64_t>(fit, 1ULL, static_cast<uint64_t>(full_static_pages)));
        }
        usable_ram_pg = 0;
        idx_in_vram = true;
      }
    } else if (eff_policy == KvRamPolicy::ForceOn) {
      if (!can_map) {
        std::fprintf(stderr,
                     "mistral5: warning: --kv-ram requested on GPU %d without cudaDevAttrCanMapHostMemory; "
                     "falling back to VRAM KV\n",
                     Rk.dev);
        use_paged = false;
      } else {
        use_paged = true;
        if (eff_pool_pages_set) {
          usable_vram_pg = std::clamp<int32_t>(eff_pool_pages, 0, full_static_pages);
        } else if (eff_vram_mb > 0) {
          const uint64_t bud_b = static_cast<uint64_t>(eff_vram_mb) << 20;
          const uint64_t fit = (bud_b > bt_bytes + full_page_b) ? ((bud_b - bt_bytes) / full_page_b - 1ULL) : 0ULL;
          usable_vram_pg = static_cast<int32_t>(std::min<uint64_t>(fit, static_cast<uint64_t>(full_static_pages)));
        } else {
          // Default --kv-ram: keep a lean hot VRAM ring (<= 2% VRAM, 64..128 pages = 4K..8K tok) so
          // short/medium prompts run at full HBM speed while 95%+ of long-ctx KV lives in mapped RAM!
          // Drop to pure 0 B VRAM KV when VRAM is too tight for even 16 hot pages + sink.
          if (usable_vram < bt_bytes + 17ULL * full_page_b) {
            usable_vram_pg = 0;
          } else {
            const uint64_t cap_2pct = std::max<uint64_t>(total_vram / 50ULL, usable_vram / 50ULL);
            const uint64_t fit_2pct = (cap_2pct > full_page_b) ? (cap_2pct / full_page_b - 1ULL) : 0ULL;
            int32_t hot_pg = static_cast<int32_t>(std::clamp<uint64_t>(fit_2pct, 64ULL, 128ULL));
            if (full_static_pages <= 64) {
              hot_pg = std::min<int32_t>(hot_pg, std::max<int32_t>(0, full_static_pages / 2));
            } else {
              hot_pg = std::min<int32_t>(hot_pg, full_static_pages - 1);
            }
            usable_vram_pg = hot_pg;
          }
        }
        // Never exceed usable_vram with hot VRAM pages.
        if (usable_vram_pg > 0) {
          const uint64_t max_vram_fit =
              (usable_vram > bt_bytes + full_page_b) ? ((usable_vram - bt_bytes) / full_page_b - 1ULL) : 0ULL;
          usable_vram_pg = static_cast<int32_t>(std::min<uint64_t>(static_cast<uint64_t>(usable_vram_pg), max_vram_fit));
        }
        const int32_t alloc_vram_try = (usable_vram_pg > 0) ? (usable_vram_pg + 1) : 0;
        const int32_t want_ram_pg = eff_ram_pages_set
                                        ? std::max<int32_t>(0, eff_ram_pages)
                                        : std::max<int32_t>(0, full_static_pages - usable_vram_pg);
        if (alloc_vram_try == 0) {
          idx_in_vram = false;
        } else {
          const uint64_t tot_idx_b = static_cast<uint64_t>(alloc_vram_try + want_ram_pg) * idx_page_b;
          const uint64_t vram_kv_only_b = static_cast<uint64_t>(alloc_vram_try) * kv_page_b;
          const uint64_t idx_cap_b = (usable_vram * 2ULL) / 100ULL;
          idx_in_vram = (tot_idx_b <= idx_cap_b) &&
                        (vram_kv_only_b + tot_idx_b + bt_bytes + exp_b <= usable_vram);
        }
        const uint64_t ram_page_b = idx_in_vram ? kv_page_b : full_page_b;
        const uint64_t sink_ram_extra = (alloc_vram_try == 0) ? 1ULL : 0ULL;
        const uint64_t max_fit_ram_pg =
            (host_kv_budget_per_rank > sink_ram_extra * ram_page_b)
                ? (host_kv_budget_per_rank / ram_page_b - sink_ram_extra)
                : 0ULL;
        if (eff_ram_pages_set && !has_kv_ram_gb_cap) {
          usable_ram_pg = want_ram_pg;
        } else {
          usable_ram_pg = static_cast<int32_t>(std::min<uint64_t>(static_cast<uint64_t>(want_ram_pg), max_fit_ram_pg));
        }
      }
    } else {
      // Auto policy (default):
      // Stay 100% Legacy Flat VRAM when full static KV + 100% of rank experts + lazy scratch + margin all fit!
      const bool fits_all_flat = (usable_vram >= full_static_flat_b + exp_b);
      if (fits_all_flat && !has_explicit_vram_override && !(eff_ram_pages_set && eff_ram_pages > 0)) {
        use_paged = false;
      } else if (!can_ram_kv && !has_explicit_vram_override) {
        if (usable_vram >= full_static_flat_b) {
          use_paged = false;
        } else {
          use_paged = true;
          const uint64_t fit_v =
              (usable_vram > bt_bytes + full_page_b) ? ((usable_vram - bt_bytes) / full_page_b - 1ULL) : 1ULL;
          usable_vram_pg = static_cast<int32_t>(std::clamp<uint64_t>(fit_v, 1ULL, static_cast<uint64_t>(full_static_pages)));
          usable_ram_pg = 0;
          idx_in_vram = true;
        }
      } else {
        // Expert offload active OR full KV would starve experts / OOM: auto-enable Paged Hybrid VRAM+RAM KV!
        use_paged = true;
        const int32_t min_hot_pg = std::min<int32_t>(64, max_pages);
        const uint64_t vram_share_cap = (usable_vram * 6ULL) / 100ULL;
        if (eff_pool_pages_set) {
          usable_vram_pg = std::clamp<int32_t>(eff_pool_pages, 0, full_static_pages);
        } else if (eff_vram_mb > 0) {
          const uint64_t bud_b = static_cast<uint64_t>(eff_vram_mb) << 20;
          const uint64_t fit = (bud_b > bt_bytes + full_page_b) ? ((bud_b - bt_bytes) / full_page_b - 1ULL) : 0ULL;
          usable_vram_pg = static_cast<int32_t>(std::min<uint64_t>(fit, static_cast<uint64_t>(full_static_pages)));
        } else {
          uint64_t hot_budget_b = vram_share_cap;
          if (usable_vram > exp_b) {
            // Experts can fit 100% in VRAM if we keep KV hot ring within spare headroom above experts!
            const uint64_t spare_above_exp = usable_vram - exp_b;
            hot_budget_b = std::min(vram_share_cap, spare_above_exp);
          } else {
            // True S3 expert offload: keep a lean hot VRAM ring (min_hot_pg..128 pages <= 6% VRAM)
            // so short/medium prompts run at full HBM speed while freeing max VRAM for routed experts.
            const uint64_t lean_cap_b =
                static_cast<uint64_t>(std::min<int32_t>(128, max_pages) + 1) * full_page_b + bt_bytes;
            hot_budget_b = std::min(vram_share_cap, lean_cap_b);
          }
          const uint64_t min_hot_b = static_cast<uint64_t>(min_hot_pg + 1) * full_page_b + bt_bytes;
          if (hot_budget_b < min_hot_b && usable_vram >= min_hot_b) {
            hot_budget_b = min_hot_b;
          }
          const uint64_t fit_v =
              (hot_budget_b > bt_bytes + full_page_b) ? ((hot_budget_b - bt_bytes) / full_page_b - 1ULL) : 0ULL;
          usable_vram_pg = static_cast<int32_t>(std::min<uint64_t>(fit_v, static_cast<uint64_t>(full_static_pages)));
        }
        if (usable_vram_pg > 0) {
          const uint64_t max_vram_fit =
              (usable_vram > bt_bytes + full_page_b) ? ((usable_vram - bt_bytes) / full_page_b - 1ULL) : 0ULL;
          usable_vram_pg = static_cast<int32_t>(std::min<uint64_t>(static_cast<uint64_t>(usable_vram_pg), max_vram_fit));
        }
        // If auto hot VRAM already covers 100% of static pages without overrides, stay legacy flat (zero overhead).
        if (usable_vram_pg >= full_static_pages && !has_explicit_vram_override &&
            !(eff_ram_pages_set && eff_ram_pages > 0)) {
          use_paged = false;
        } else {
          const int32_t alloc_vram_try = (usable_vram_pg > 0) ? (usable_vram_pg + 1) : 0;
          const int32_t want_ram_pg = eff_ram_pages_set
                                          ? std::max<int32_t>(0, eff_ram_pages)
                                          : std::max<int32_t>(0, full_static_pages - usable_vram_pg);
          if (alloc_vram_try == 0) {
            idx_in_vram = false;
          } else {
            const uint64_t tot_idx_b = static_cast<uint64_t>(alloc_vram_try + want_ram_pg) * idx_page_b;
            const uint64_t vram_kv_only_b = static_cast<uint64_t>(alloc_vram_try) * kv_page_b;
            idx_in_vram = (tot_idx_b <= vram_share_cap) &&
                          (vram_kv_only_b + tot_idx_b + bt_bytes + exp_b <= usable_vram);
          }
          const uint64_t ram_page_b = idx_in_vram ? kv_page_b : full_page_b;
          const uint64_t sink_ram_extra = (alloc_vram_try == 0) ? 1ULL : 0ULL;
          const uint64_t max_fit_ram_pg =
              (host_kv_budget_per_rank > sink_ram_extra * ram_page_b)
                  ? (host_kv_budget_per_rank / ram_page_b - sink_ram_extra)
                  : 0ULL;
          usable_ram_pg = (eff_ram_pages_set && !has_kv_ram_gb_cap)
                              ? want_ram_pg
                              : static_cast<int32_t>(std::min<uint64_t>(static_cast<uint64_t>(want_ram_pg), max_fit_ram_pg));
          if (usable_ram_pg == 0 && !has_explicit_vram_override && usable_vram >= full_static_flat_b) {
            use_paged = false;
          }
        }
      }
    }

    if (!use_paged) {
      // Legacy contiguous flat VRAM allocation: [max_requests, n_kv_layers, max_context, ...]
      uint64_t flat_b = 0ULL;
      if (Rk.n_mqa_local > 0) {
        const size_t n_toks = static_cast<size_t>(cfg.max_requests) * static_cast<size_t>(Rk.n_mqa_local) *
                              static_cast<size_t>(cfg.max_context);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k, n_toks * k_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v, n_toks * v_row_b));
        if (ks_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k_scale, n_toks * ks_row_b));
        if (vs_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v_scale, n_toks * vs_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_k, n_toks * idx_row_b));
        flat_b += static_cast<uint64_t>(n_toks) * (kv_tok_b + static_cast<uint64_t>(idx_row_b));
      }
      if (Rk.owns_head_and_mtp && mtp_mf) {
        const size_t n_mtoks = static_cast<size_t>(cfg.max_requests) * static_cast<size_t>(cfg.max_context);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k, n_mtoks * k_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v, n_mtoks * v_row_b));
        if (ks_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k_scale, n_mtoks * ks_row_b));
        if (vs_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v_scale, n_mtoks * vs_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_idx_k, n_mtoks * idx_row_b));
        flat_b += static_cast<uint64_t>(n_mtoks) * (kv_tok_b + static_cast<uint64_t>(idx_row_b));
      }
      Rk.kv_vram_bytes = flat_b;
      Rk.kv_ram_bytes = 0ULL;
      Rk.flat_kv_ctx_stride = cfg.max_context;
      continue;
    }

    // Paged / Hybrid allocation with graceful cudaHostAlloc partial-backoff if pinned RAM is tight.
    int32_t alloc_vram_pg = (usable_vram_pg > 0) ? (usable_vram_pg + 1) : 0;
    int32_t sink_ram_extra = (alloc_vram_pg == 0) ? 1 : 0;
    int32_t alloc_ram_pg = (usable_ram_pg > 0) ? (usable_ram_pg + sink_ram_extra) : 0;

    if (alloc_ram_pg > 0) {
      bool ram_ok = false;
      for (int attempt = 0; attempt < 4 && usable_ram_pg > 0; ++attempt) {
        alloc_ram_pg = usable_ram_pg + sink_ram_extra;
        const size_t r_tok_trunk =
            static_cast<size_t>(alloc_ram_pg) * static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        const size_t r_tok_mtp =
            static_cast<size_t>(alloc_ram_pg) * static_cast<size_t>(n_mtp_l) * static_cast<size_t>(kern::kM5KvPage);
        void* ks_h = nullptr;
        void* ks_d = nullptr;
        void* vs_h = nullptr;
        void* vs_d = nullptr;
        void* mks_h = nullptr;
        void* mks_d = nullptr;
        void* mvs_h = nullptr;
        void* mvs_d = nullptr;
        bool ok = true;
        if (r_tok_trunk > 0) {
          ok = ok && alloc_mapped_slab(Rk.h_kv_k_ram, Rk.d_kv_k_ram, r_tok_trunk * k_row_b);
          ok = ok && alloc_mapped_slab(Rk.h_kv_v_ram, Rk.d_kv_v_ram, r_tok_trunk * v_row_b);
          if (ks_row_b > 0) ok = ok && alloc_mapped_slab(ks_h, ks_d, r_tok_trunk * ks_row_b);
          if (vs_row_b > 0) ok = ok && alloc_mapped_slab(vs_h, vs_d, r_tok_trunk * vs_row_b);
          Rk.h_kv_k_scale_ram = static_cast<__half*>(ks_h);
          Rk.d_kv_k_scale_ram = static_cast<__half*>(ks_d);
          Rk.h_kv_v_scale_ram = static_cast<__half*>(vs_h);
          Rk.d_kv_v_scale_ram = static_cast<__half*>(vs_d);
          if (!idx_in_vram) ok = ok && alloc_mapped_slab(Rk.h_idx_k_ram, Rk.d_idx_k_ram, r_tok_trunk * idx_row_b);
        }
        if (r_tok_mtp > 0) {
          ok = ok && alloc_mapped_slab(Rk.h_mtp_kv_k_ram, Rk.d_mtp_kv_k_ram, r_tok_mtp * k_row_b);
          ok = ok && alloc_mapped_slab(Rk.h_mtp_kv_v_ram, Rk.d_mtp_kv_v_ram, r_tok_mtp * v_row_b);
          if (ks_row_b > 0) ok = ok && alloc_mapped_slab(mks_h, mks_d, r_tok_mtp * ks_row_b);
          if (vs_row_b > 0) ok = ok && alloc_mapped_slab(mvs_h, mvs_d, r_tok_mtp * vs_row_b);
          Rk.h_mtp_kv_k_scale_ram = static_cast<__half*>(mks_h);
          Rk.d_mtp_kv_k_scale_ram = static_cast<__half*>(mks_d);
          Rk.h_mtp_kv_v_scale_ram = static_cast<__half*>(mvs_h);
          Rk.d_mtp_kv_v_scale_ram = static_cast<__half*>(mvs_d);
          if (!idx_in_vram) ok = ok && alloc_mapped_slab(Rk.h_mtp_idx_k_ram, Rk.d_mtp_idx_k_ram, r_tok_mtp * idx_row_b);
        }
        if (ok) {
          ram_ok = true;
          break;
        }
        free_rank_kv_ram(Rk);
        usable_ram_pg /= 2;
      }
      if (!ram_ok) {
        free_rank_kv_ram(Rk);
        usable_ram_pg = 0;
        alloc_ram_pg = 0;
        if (alloc_vram_pg == 0) {
          fail("mistral5: failed to allocate mapped pinned host RAM for KV cache on rank {} (GPU {})", r, Rk.dev);
        }
      }
    }

    if (alloc_vram_pg == 0 && alloc_ram_pg == 0) {
      fail("mistral5: insufficient VRAM and host RAM for KV cache on rank {} (GPU {})", r, Rk.dev);
    }

    const int32_t idx_vram_pg = idx_in_vram ? (alloc_vram_pg + alloc_ram_pg) : alloc_vram_pg;
    uint64_t vram_alloc_b = 0ULL;
    uint64_t ram_alloc_b = 0ULL;

    if (Rk.n_mqa_local > 0) {
      if (alloc_vram_pg > 0) {
        const size_t vt_tr =
            static_cast<size_t>(alloc_vram_pg) * static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k, vt_tr * k_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v, vt_tr * v_row_b));
        if (ks_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_k_scale, vt_tr * ks_row_b));
        if (vs_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_kv_v_scale, vt_tr * vs_row_b));
        vram_alloc_b += static_cast<uint64_t>(vt_tr) * kv_tok_b;
      }
      if (idx_vram_pg > 0) {
        const size_t it_tr =
            static_cast<size_t>(idx_vram_pg) * static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_idx_k, it_tr * idx_row_b));
        vram_alloc_b += static_cast<uint64_t>(it_tr) * static_cast<uint64_t>(idx_row_b);
      }
      if (alloc_ram_pg > 0) {
        const size_t rt_tr =
            static_cast<size_t>(alloc_ram_pg) * static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        ram_alloc_b += static_cast<uint64_t>(rt_tr) * (kv_tok_b + (idx_in_vram ? 0ULL : static_cast<uint64_t>(idx_row_b)));
      }
    }
    if (Rk.owns_head_and_mtp && mtp_mf) {
      if (alloc_vram_pg > 0) {
        const size_t vt_m = static_cast<size_t>(alloc_vram_pg) * static_cast<size_t>(kern::kM5KvPage);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k, vt_m * k_row_b));
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v, vt_m * v_row_b));
        if (ks_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_k_scale, vt_m * ks_row_b));
        if (vs_row_b > 0) VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_kv_v_scale, vt_m * vs_row_b));
        vram_alloc_b += static_cast<uint64_t>(vt_m) * kv_tok_b;
      }
      if (idx_vram_pg > 0) {
        const size_t it_m = static_cast<size_t>(idx_vram_pg) * static_cast<size_t>(kern::kM5KvPage);
        VX_CK_ALLOC(cudaMalloc(&Rk.d_mtp_idx_k, it_m * idx_row_b));
        vram_alloc_b += static_cast<uint64_t>(it_m) * static_cast<uint64_t>(idx_row_b);
      }
      if (alloc_ram_pg > 0) {
        const size_t rt_m = static_cast<size_t>(alloc_ram_pg) * static_cast<size_t>(kern::kM5KvPage);
        ram_alloc_b += static_cast<uint64_t>(rt_m) * (kv_tok_b + (idx_in_vram ? 0ULL : static_cast<uint64_t>(idx_row_b)));
      }
    }

    const size_t bt_cnt = static_cast<size_t>(cfg.max_requests) * static_cast<size_t>(max_pages);
    // Register pointers directly on Rk.kv_pool so cleanup_rank() frees them on any exception.
    VX_CK_ALLOC(cudaHostAlloc(&Rk.kv_pool.h_bt, bt_cnt * sizeof(int32_t), cudaHostAllocPortable));
    VX_CK_ALLOC(cudaMalloc(&Rk.kv_pool.d_bt, bt_cnt * sizeof(int32_t)));
    Rk.kv_pool.init(cfg.max_requests, cfg.max_context, alloc_vram_pg, alloc_ram_pg, idx_in_vram,
                    Rk.kv_pool.h_bt, Rk.kv_pool.d_bt);
    VX_CK(cudaMemcpy(Rk.kv_pool.d_bt, Rk.kv_pool.h_bt, bt_cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
    vram_alloc_b += bt_cnt * sizeof(int32_t);

    // Zero the single reserved sink page so unmapped slots never contain garbage/NaNs.
    const int32_t spg = Rk.kv_pool.sink_page;
    if (alloc_vram_pg > 0) {
      if (Rk.n_mqa_local > 0) {
        const size_t p_toks = static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        const size_t p_off = static_cast<size_t>(spg) * p_toks;
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_kv_k) + p_off * k_row_b, 0, p_toks * k_row_b));
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_kv_v) + p_off * v_row_b, 0, p_toks * v_row_b));
        if (Rk.d_kv_k_scale) VX_CK(cudaMemset(reinterpret_cast<uint8_t*>(Rk.d_kv_k_scale) + p_off * ks_row_b, 0, p_toks * ks_row_b));
        if (Rk.d_kv_v_scale) VX_CK(cudaMemset(reinterpret_cast<uint8_t*>(Rk.d_kv_v_scale) + p_off * vs_row_b, 0, p_toks * vs_row_b));
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_idx_k) + p_off * idx_row_b, 0, p_toks * idx_row_b));
      }
      if (Rk.owns_head_and_mtp && mtp_mf) {
        const size_t p_toks = static_cast<size_t>(kern::kM5KvPage);
        const size_t p_off = static_cast<size_t>(spg) * p_toks;
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_mtp_kv_k) + p_off * k_row_b, 0, p_toks * k_row_b));
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_mtp_kv_v) + p_off * v_row_b, 0, p_toks * v_row_b));
        if (Rk.d_mtp_kv_k_scale) VX_CK(cudaMemset(reinterpret_cast<uint8_t*>(Rk.d_mtp_kv_k_scale) + p_off * ks_row_b, 0, p_toks * ks_row_b));
        if (Rk.d_mtp_kv_v_scale) VX_CK(cudaMemset(reinterpret_cast<uint8_t*>(Rk.d_mtp_kv_v_scale) + p_off * vs_row_b, 0, p_toks * vs_row_b));
        VX_CK(cudaMemset(static_cast<uint8_t*>(Rk.d_mtp_idx_k) + p_off * idx_row_b, 0, p_toks * idx_row_b));
      }
    } else if (alloc_ram_pg > 0) {
      // Pure all-RAM mode: sink_page == 0 lives at offset 0 of the mapped host buffers.
      if (Rk.n_mqa_local > 0) {
        const size_t p_toks = static_cast<size_t>(n_trunk_l) * static_cast<size_t>(kern::kM5KvPage);
        std::memset(Rk.h_kv_k_ram, 0, p_toks * k_row_b);
        std::memset(Rk.h_kv_v_ram, 0, p_toks * v_row_b);
        if (Rk.h_kv_k_scale_ram) std::memset(Rk.h_kv_k_scale_ram, 0, p_toks * ks_row_b);
        if (Rk.h_kv_v_scale_ram) std::memset(Rk.h_kv_v_scale_ram, 0, p_toks * vs_row_b);
        if (Rk.h_idx_k_ram) std::memset(Rk.h_idx_k_ram, 0, p_toks * idx_row_b);
      }
      if (Rk.owns_head_and_mtp && mtp_mf) {
        const size_t p_toks = static_cast<size_t>(kern::kM5KvPage);
        std::memset(Rk.h_mtp_kv_k_ram, 0, p_toks * k_row_b);
        std::memset(Rk.h_mtp_kv_v_ram, 0, p_toks * v_row_b);
        if (Rk.h_mtp_kv_k_scale_ram) std::memset(Rk.h_mtp_kv_k_scale_ram, 0, p_toks * ks_row_b);
        if (Rk.h_mtp_kv_v_scale_ram) std::memset(Rk.h_mtp_kv_v_scale_ram, 0, p_toks * vs_row_b);
        if (Rk.h_mtp_idx_k_ram) std::memset(Rk.h_mtp_idx_k_ram, 0, p_toks * idx_row_b);
      }
    }

    Rk.kv_vram_bytes = vram_alloc_b;
    Rk.kv_ram_bytes = ram_alloc_b;
  }

  // Reconcile effective single-request context capacity when RAM backoff or tight host budgets
  // shrank the allocated paged pool below max_pages (never advertise unreachable max_context).
  int32_t min_paged_usable = std::numeric_limits<int32_t>::max();
  for (int r = 0; r < W; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (!Rk.kv_pool.enabled) continue;
    min_paged_usable = std::min(min_paged_usable, Rk.kv_pool.total_usable_pages());
  }
  if (min_paged_usable != std::numeric_limits<int32_t>::max() && min_paged_usable < max_pages) {
    const int32_t cap_tokens = min_paged_usable * kern::kM5KvPage;
    if (!cfg.max_context_explicit && !cfg.pp_tail.active && !remote_pp_active && cap_tokens >= kern::kM5KvPage) {
      std::fprintf(stderr,
                   "mistral5: warning: paged KV pool yielded %d usable page(s) (%d tok) < auto --ctx %d; "
                   "clamping max_context to %d\n",
                   min_paged_usable, cap_tokens, cfg.max_context, cap_tokens);
      cfg.max_context = cap_tokens;
    } else {
      fail("mistral5: allocated paged KV pool capacity ({} tokens = {} pages across VRAM+RAM) cannot fit "
           "requested --ctx {}; lower --ctx, reduce --slots, adjust VX_KV_POOL_PAGES/VX_KV_RAM_PAGES, or free host RAM",
           cap_tokens, min_paged_usable, cfg.max_context);
    }
  }
}

void Mistral5Engine::Impl::ensure_kv_pages(int slot, int end_pos) {
  if (slot < 0 || slot >= cfg.max_requests || end_pos <= 0) return;
  if (end_pos > cfg.max_context) {
    fail_request(slot,
                 "mistral5: KV request end_pos {} exceeds engine max_context {} (slot {})",
                 end_pos, cfg.max_context, slot);
  }
  std::lock_guard<std::mutex> lk(kv_pool_mu);
  const int32_t clamped_end = static_cast<int32_t>(end_pos);
  bool any_work = false;
  for (int r = 0; r < W; ++r) {
    const RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (!Rk.kv_pool.enabled) continue;
    const int32_t miss = Rk.kv_pool.pages_needed(slot, clamped_end);
    if (miss > Rk.kv_pool.free_page_count()) {
      fail_request(slot,
                   "mistral5: KV page pool exhausted on rank {} (slot {}, end_pos {}, need {} page(s), free {}/{})",
                   r, slot, clamped_end, miss, Rk.kv_pool.free_page_count(), Rk.kv_pool.total_usable_pages());
    }
    if (miss > 0 || Rk.kv_pool.has_dirty(slot)) any_work = true;
  }
  if (!any_work) return;
  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (!Rk.kv_pool.enabled) continue;
    if (!Rk.kv_pool.ensure_pages(slot, clamped_end)) {
      fail_request(slot, "mistral5: KV page pool allocation failed on rank {} (slot {}, end_pos {})",
                   r, slot, clamped_end);
    }
    if (Rk.kv_pool.has_dirty(slot)) {
      VX_CK(cudaSetDevice(Rk.dev));
      Rk.kv_pool.sync_dirty_h2d(slot, Rk.stream);
    }
  }
}

void Mistral5Engine::Impl::release_kv_pages(int slot, int32_t from_page) {
  if (slot < 0 || slot >= cfg.max_requests) return;
  std::lock_guard<std::mutex> lk(kv_pool_mu);
  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (!Rk.kv_pool.enabled) continue;
    if (!Rk.kv_pool.has_mapped_pages(slot, from_page)) continue;
    VX_CK(cudaSetDevice(Rk.dev));
    VX_CK(cudaStreamSynchronize(Rk.stream));
    Rk.kv_pool.release_slot(slot, from_page);
    Rk.kv_pool.sync_dirty_h2d(slot, Rk.stream);
  }
}

// ---- Slot Lifecycle ----
int Mistral5Engine::Impl::open_slot() {
  flush_pending_head_commits();
  for (int s = 0; s < cfg.max_requests; ++s) {
    if (!slots[static_cast<size_t>(s)].active) {
      if (remote_pp_active && pp_client) {
        std::string err;
        if (!pp_client->open_slot(s, &err)) {
          fail_device(-1, "mistral5: --pp-peer open_slot({}) failed: {}", s, err);
        }
      }
      release_kv_pages(s, 0);
      slots[static_cast<size_t>(s)] = {true, 0, 0, 0, false, false};
      for (int r = 0; r < W; ++r) {
        RankCtx& Rk = ranks[static_cast<size_t>(r)];
        if (Rk.n_gdp_local <= 0) continue;
        VX_CK(cudaSetDevice(Rk.dev));
        const size_t s_bytes = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128 * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704 * sizeof(float);
        VX_CK(cudaMemsetAsync(Rk.d_gdp_S + static_cast<size_t>(s) * Rk.n_gdp_local * Rk.H_l * 64 * 128, 0, s_bytes, Rk.stream));
        VX_CK(cudaMemsetAsync(Rk.d_gdp_conv + static_cast<size_t>(s) * Rk.n_gdp_local * 3 * Rk.H_l * 704, 0, c_bytes, Rk.stream));
      }
      if (dflash2_sess) spec::dflash2::reset_req(dflash2_sess, s);
      return s;
    }
  }
  return -1;
}


void Mistral5Engine::Impl::close_slot(int slot) {
  flush_pending_head_commits();
  if (slot >= 0 && slot < cfg.max_requests) {
    if (remote_pp_active && pp_client) {
      std::string err;
      (void)pp_client->close_slot(slot, &err);
    }
    release_kv_pages(slot, 0);
    slots[static_cast<size_t>(slot)] = {false, 0, 0, 0, false, false};
    if (dflash2_sess) spec::dflash2::reset_req(dflash2_sess, slot);
  }
}

void Mistral5Engine::Impl::pp_tail_open_slot(int slot) {
  if (slot < 0 || slot >= cfg.max_requests) {
    fail_request(slot, "mistral5: pp_tail_open_slot invalid slot {}", slot);
  }
  release_kv_pages(slot, 0);
  slots[static_cast<size_t>(slot)] = {true, 0, 0, 0, false, false};
  for (int r = 0; r < W; ++r) {
    RankCtx& Rk = ranks[static_cast<size_t>(r)];
    if (Rk.n_gdp_local <= 0) continue;
    VX_CK(cudaSetDevice(Rk.dev));
    const size_t s_bytes = static_cast<size_t>(Rk.n_gdp_local) * Rk.H_l * 64 * 128 * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(Rk.n_gdp_local) * 3 * Rk.H_l * 704 * sizeof(float);
    VX_CK(cudaMemsetAsync(Rk.d_gdp_S + static_cast<size_t>(slot) * Rk.n_gdp_local * Rk.H_l * 64 * 128, 0, s_bytes, Rk.stream));
    VX_CK(cudaMemsetAsync(Rk.d_gdp_conv + static_cast<size_t>(slot) * Rk.n_gdp_local * 3 * Rk.H_l * 704, 0, c_bytes, Rk.stream));
  }
}

void Mistral5Engine::Impl::pp_tail_close_slot(int slot) {
  if (slot >= 0 && slot < cfg.max_requests) {
    release_kv_pages(slot, 0);
    slots[static_cast<size_t>(slot)] = {false, 0, 0, 0, false, false};
  }
}

}  // namespace vx::mistral5::vtq_mod
