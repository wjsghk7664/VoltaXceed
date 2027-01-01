// Mistral 5 / NemoChonk Volta sm_70 execution engine Pimpl entry point.
// Implementation is split across modular TUs (mistral5_engine_{load,collectives,moe,decode,spec}.cu).
#include "mistral5/vtq_mod/mistral5_engine_impl.cuh"

#include <random>

namespace vx::mistral5::vtq_mod {

// ---- Mistral5Engine Pimpl forwarding ----

Mistral5Engine::Mistral5Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Mistral5Config& cfg) {
  try {
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/true);
  } catch (const Impl::EpAuxFallbackSignal& sig) {
    std::fprintf(stderr, "mistral5: note: %s; falling back to standard TP+EP S3 offload\n", sig.reason.c_str());
    impl_.reset();
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/false);
  } catch (const vx::ResourceExhaustedError& oom) {
    if (!impl_ || !impl_->ep_aux || impl_->ep_aux_explicit_on) throw;
    std::fprintf(stderr,
                 "mistral5: note: auto ep_aux initialization ran out of VRAM (%s); "
                 "falling back to standard TP+EP S3 offload\n",
                 oom.what());
    impl_.reset();
    impl_ = std::make_unique<Impl>(mf, mb, cfg);
    impl_->init(/*allow_ep_aux=*/false);
  }
}

Mistral5Engine::~Mistral5Engine() = default;

const EngineInfo& Mistral5Engine::info() const { return impl_->info; }
EngineStats Mistral5Engine::stats() const { return impl_->st; }
void Mistral5Engine::reset_stats() {
  const double ls = impl_->st.load_s;
  impl_->st = {};
  impl_->st.load_s = ls;
}

int Mistral5Engine::open_slot() { return impl_->open_slot(); }
void Mistral5Engine::close_slot(int slot) { impl_->close_slot(slot); }
int Mistral5Engine::position(int slot) const {
  if (slot < 0 || slot >= impl_->cfg.max_requests) return 0;
  return impl_->slots[static_cast<size_t>(slot)].pos;
}

void Mistral5Engine::prefill(int slot, const std::vector<int32_t>& tokens, bool want_last_logits,
                             std::vector<float>* logits_out, int32_t* argmax_out,
                             bool want_all_logits, std::vector<std::vector<float>>* all_logits_out) {
  impl_->prefill(slot, tokens, want_last_logits, logits_out, argmax_out, want_all_logits, all_logits_out);
}

void Mistral5Engine::decode_batch(const std::vector<StepRowIn>& rows, StepOut& out) {
  impl_->decode_batch(rows, out);
}

bool Mistral5Engine::can_draft(int slot) const {
  if (slot < 0 || slot >= impl_->cfg.max_requests) return false;
  const auto& sm = impl_->slots[static_cast<size_t>(slot)];
  if (!sm.active || !sm.has_h_final || sm.pos <= 0) return false;
  const bool d2_ok = impl_->d2_active && !sm.d2_invalid;
  const bool mtp_ok = (impl_->mtp_mf != nullptr || impl_->remote_pp_has_mtp) && (impl_->info.mtp_depth > 0);
  return d2_ok || mtp_ok;
}

bool Mistral5Engine::has_dflash2() const { return impl_->d2_active; }
bool Mistral5Engine::has_dmtp() const { return impl_->info.is_dmtp; }

int Mistral5Engine::max_verify_chains() const {
  if (impl_->ranks.empty()) return 0;
  if (impl_->remote_pp_active && (impl_->remote_pp_has_mtp || impl_->remote_pp_is_head) &&
      impl_->remote_pp_max_ver_chains > 0) {
    return std::min(impl_->ranks[static_cast<size_t>(impl_->head_beg())].max_ver_chains,
                    impl_->remote_pp_max_ver_chains);
  }
  return impl_->ranks[static_cast<size_t>(impl_->head_beg())].max_ver_chains;
}

int Mistral5Engine::max_verify_rows() const {
  if (impl_->ranks.empty()) return 0;
  if (impl_->remote_pp_active && (impl_->remote_pp_has_mtp || impl_->remote_pp_is_head) &&
      impl_->remote_pp_max_ver_rows > 0) {
    return std::min(impl_->ranks[static_cast<size_t>(impl_->head_beg())].max_ver_rows,
                    impl_->remote_pp_max_ver_rows);
  }
  return impl_->ranks[static_cast<size_t>(impl_->head_beg())].max_ver_rows;
}

float Mistral5Engine::dmtp_min_t1_p(bool is_relaxed) const {
  return impl_->dmtp_min_t1_p(is_relaxed);
}

void Mistral5Engine::dmtp_note_skip_low_t1() {
  impl_->dmtp_note_skip_low_t1();
}

bool Mistral5Engine::dmtp_kick_async(int slot, int32_t root_token, int32_t t1_token) {
  return impl_->dmtp_kick_async(slot, root_token, t1_token);
}

bool Mistral5Engine::dmtp_propose_chain(int slot, int32_t root_token, int32_t t1_token, float t1_prob,
                                        int cap, int32_t eos_token, bool is_relaxed,
                                        std::vector<int32_t>& out_ext_tokens,
                                        std::vector<float>& out_ext_q,
                                        std::vector<int32_t>* out_topi,
                                        bool return_all_raw) {
  return impl_->dmtp_propose_chain(slot, root_token, t1_token, t1_prob, cap, eos_token, is_relaxed,
                                   out_ext_tokens, out_ext_q, out_topi, return_all_raw);
}

bool Mistral5Engine::dflash2_draft_batch(const std::vector<DFlash2DraftReq>& reqs,
                                         std::vector<std::vector<int32_t>>& out_tokens,
                                         std::vector<std::vector<float>>& out_q,
                                         std::vector<uint8_t>& out_handled,
                                         std::vector<std::vector<int32_t>>* out_topi) {
  return impl_->dflash2_draft_batch(reqs, out_tokens, out_q, out_handled, out_topi);
}

std::string Mistral5Engine::dflash2_stats_report() const {
  return impl_->dflash2_sess ? spec::dflash2::stats_report(impl_->dflash2_sess) : std::string{};
}

void Mistral5Engine::mtp_draft_batch(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                     bool use_trunk_h, bool want_logits,
                                     std::vector<std::vector<float>>& logits_out,
                                     std::vector<int32_t>& argmax_out,
                                     std::vector<float>* argmax_prob_out) {
  impl_->mtp_draft_batch(slots, tokens, use_trunk_h, want_logits, logits_out, argmax_out, argmax_prob_out);
}

void Mistral5Engine::mtp_draft_batch_shaped(const std::vector<int>& slots, const std::vector<int32_t>& tokens,
                                            bool use_trunk_h, int top_k,
                                            const std::vector<LogitShapeRow>& shapes,
                                            std::vector<TopKRow>& topk_out,
                                            std::vector<int32_t>& argmax_out,
                                            std::vector<float>* argmax_prob_out) {
  impl_->mtp_draft_batch_shaped(slots, tokens, use_trunk_h, top_k, shapes, topk_out, argmax_out, argmax_prob_out);
}

bool Mistral5Engine::mtp_draft_chain_greedy(int slot, int32_t root_token, int depth,
                                            std::vector<int32_t>& draft_toks_out,
                                            std::vector<float>* draft_probs_out) {
  return impl_->mtp_draft_chain_greedy(slot, root_token, depth, draft_toks_out, draft_probs_out);
}

bool Mistral5Engine::mtp_draft_chain_sampled(int slot, int32_t root_token, int depth,
                                             int32_t root_pos, uint64_t seed,
                                             float temperature, int top_k, float top_p, float min_p,
                                             std::vector<int32_t>& draft_toks_out,
                                             std::vector<std::vector<int32_t>>& dist_toks_out,
                                             std::vector<std::vector<double>>& dist_probs_out) {
  return impl_->mtp_draft_chain_sampled(slot, root_token, depth, root_pos, seed,
                                        temperature, top_k, top_p, min_p,
                                        draft_toks_out, dist_toks_out, dist_probs_out);
}

bool Mistral5Engine::mtp_chain_and_verify_greedy(int slot, int32_t root_token, int depth, int verify_top_k,
                                                 std::vector<int32_t>& draft_toks_out, ChainVerifyOut& vout) {
  return impl_->mtp_chain_and_verify_greedy(slot, root_token, depth, verify_top_k, draft_toks_out, vout);
}

bool Mistral5Engine::mtp_chain_and_verify_greedy_batch(const std::vector<int>& slots,
                                                       const std::vector<int32_t>& root_tokens,
                                                       int depth, int verify_top_k,
                                                       std::vector<std::vector<int32_t>>& draft_toks_out,
                                                       std::vector<ChainVerifyOut>& vout) {
  return impl_->mtp_chain_and_verify_greedy_batch(slots, root_tokens, depth, verify_top_k, draft_toks_out, vout);
}

void Mistral5Engine::verify_chains(const std::vector<ChainVerifyIn>& chains, std::vector<ChainVerifyOut>& out) {
  impl_->verify_chains(chains, out);
}

bool Mistral5Engine::fetch_last_lm_logits_row(int row_idx, std::vector<float>& out_logits) {
  return impl_->fetch_last_lm_logits_row(row_idx, out_logits);
}

void Mistral5Engine::commit_chains(const std::vector<ChainCommitIn>& commits) {
  impl_->commit_chains(commits);
}

int64_t Mistral5Engine::snapshot_slot(int slot) { return impl_->snapshot_slot(slot); }
bool Mistral5Engine::restore_slot(int64_t snap_id, int slot) { return impl_->restore_slot(snap_id, slot); }
void Mistral5Engine::drop_snapshot(int64_t snap_id) { impl_->snaps.erase(snap_id); }
int Mistral5Engine::snapshot_position(int64_t snap_id) const {
  auto it = impl_->snaps.find(snap_id);
  return it == impl_->snaps.end() ? -1 : it->second.pos;
}
uint64_t Mistral5Engine::snapshot_host_bytes(int64_t snap_id) const {
  return impl_->snapshot_host_bytes(snap_id);
}
bool Mistral5Engine::compute_embedding(const std::vector<int32_t>& tokens, std::vector<float>& out_vec,
                                       std::string& err) {
  return impl_->compute_embedding(tokens, out_vec, err);
}
bool Mistral5Engine::set_lora_scale(const std::string& name_or_idx, float scale) {
  return impl_->set_lora_scale(name_or_idx, scale);
}
std::vector<lora::AdapterInfo> Mistral5Engine::lora_adapters() const {
  return impl_->lora_adapters();
}
int Mistral5Engine::run_kcheck() { return impl_->run_kcheck(); }

void Mistral5Engine::pp_tail_open_slot(int slot) { impl_->pp_tail_open_slot(slot); }
void Mistral5Engine::pp_tail_close_slot(int slot) { impl_->pp_tail_close_slot(slot); }
void Mistral5Engine::pp_tail_begin_wave(int slot) { impl_->pp_tail_begin_wave(slot); }
void Mistral5Engine::pp_tail_submit_mb(int slot, int pos0, int cb, const void* streams_data, bool is_f16,
                                       bool is_final, bool want_last_logits, bool want_argmax,
                                       bool want_all_logits, const int32_t* tokens) {
  impl_->pp_tail_submit_mb(slot, pos0, cb, streams_data, is_f16, is_final, want_last_logits,
                           want_argmax, want_all_logits, tokens);
}
void Mistral5Engine::pp_tail_finish_wave(int32_t* argmax_out, std::vector<float>* last_logits_out,
                                         std::vector<std::vector<float>>* all_logits_out,
                                         std::vector<float>* stage_ms_out) {
  impl_->pp_tail_finish_wave(argmax_out, last_logits_out, all_logits_out, stage_ms_out);
}
void Mistral5Engine::pp_tail_decode_batch(const std::vector<StepRowIn>& rows,
                                          const std::vector<int32_t>& pos_ids,
                                          const void* streams_data, bool is_f16, StepOut& out) {
  impl_->pp_tail_decode_batch(rows, pos_ids, streams_data, is_f16, out);
}
void Mistral5Engine::pp_tail_verify_chains(const std::vector<ChainVerifyIn>& chains,
                                           const std::vector<int32_t>& pos_ids,
                                           const std::vector<int32_t>& ch_slots,
                                           const std::vector<int32_t>& ch_offs,
                                           const std::vector<int32_t>& ch_lens,
                                           const void* streams_data, bool is_f16,
                                           std::vector<ChainVerifyOut>& out) {
  impl_->pp_tail_verify_chains(chains, pos_ids, ch_slots, ch_offs, ch_lens, streams_data, is_f16, out);
}
void Mistral5Engine::pp_tail_commit_chains(const std::vector<ChainCommitIn>& commits) {
  impl_->pp_tail_commit_chains(commits);
}
void Mistral5Engine::pp_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                                          const PpHeadMbCallback& on_mb) {
  impl_->pp_head_prefill_wave(slot, pos0, tokens, n_tokens, mb_rows, on_mb);
}
void Mistral5Engine::pp_head_decode_batch(const std::vector<int32_t>& slots, const std::vector<int32_t>& pos_ids,
                                          const std::vector<int32_t>& tokens,
                                          std::vector<uint8_t>& out_streams, bool& out_is_f16) {
  impl_->pp_head_decode_batch(slots, pos_ids, tokens, out_streams, out_is_f16);
}
void Mistral5Engine::pp_head_verify_chains(const std::vector<int32_t>& tokens, const std::vector<int32_t>& pos_ids,
                                           const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                                           const std::vector<int32_t>& ch_lens,
                                           std::vector<uint8_t>& out_streams, bool& out_is_f16) {
  impl_->pp_head_verify_chains(tokens, pos_ids, ch_slots, ch_offs, ch_lens, out_streams, out_is_f16);
}
void Mistral5Engine::pp_head_commit_chains(const std::vector<ChainCommitIn>& commits) {
  impl_->pp_head_commit_chains(commits);
}

namespace {

inline uint16_t kcheck_f32_to_bf16_rn(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline float kcheck_bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint32_t kcheck_f32x2_to_bf16x2(float a, float b) {
  return static_cast<uint32_t>(kcheck_f32_to_bf16_rn(a)) |
         (static_cast<uint32_t>(kcheck_f32_to_bf16_rn(b)) << 16);
}

inline uint16_t kcheck_ll16_seq16(uint32_t seq32) {
  const uint32_t ep = seq32 >> 8;
  const uint32_t ep_nz = (ep == 0u) ? 1u : ep;
  const uint32_t ep8 = ((ep_nz - 1u) % 255u) + 1u;
  return static_cast<uint16_t>((ep8 << 8) | (seq32 & 0xFFu));
}

inline double kcheck_max_rel_err(const std::vector<float>& got, const std::vector<double>& ref, int& n_nonfin) {
  n_nonfin = 0;
  double mx = 0.0;
  const size_t n = std::min(got.size(), ref.size());
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) {
      ++n_nonfin;
      continue;
    }
    const double err = std::abs(static_cast<double>(got[i]) - ref[i]) / std::max(1.0, std::abs(ref[i]));
    if (err > mx) mx = err;
  }
  return mx;
}

}  // namespace

int run_m5_synthetic_kcheck(int device) {
  int fails = 0;
  auto report = [&](bool ok, const char* name, double max_err, int nonfin) {
    if (!ok) ++fails;
    std::printf("  [%s] m5-rowbar %-46s max_rel=%.3e nonfin=%d\n",
                ok ? "PASS" : "FAIL", name, max_err, nonfin);
  };

  if (cudaSetDevice(device) != cudaSuccess) {
    std::printf("  [FAIL] m5-rowbar cudaSetDevice(%d) failed\n", device);
    return 1;
  }

  constexpr int kWorld = 4;
  constexpr int kMaxR = 6;
  constexpr int kMaxD = 5632;
  constexpr int kDLat = 1536;
  constexpr size_t kLl8Stride = 65536ULL;  // lower half: 32768 u2s (> 6*(1536+5632)/2 = 21504); upper half: 16384 u4s
  constexpr size_t kRingU2 = 4ULL * static_cast<size_t>(kWorld) * kLl8Stride;
  constexpr size_t kMaxAr = static_cast<size_t>(kMaxR) * static_cast<size_t>(kDLat + kMaxD);
  constexpr size_t kMaxStreams = static_cast<size_t>(kMaxR) * 3ULL * static_cast<size_t>(kMaxD);
  constexpr size_t kMaxOut = static_cast<size_t>(kMaxR) * static_cast<size_t>(kMaxD);
  constexpr uint32_t kEpoch = 2u;
  constexpr float kEps = 1e-5f;

  uint2* d_ring_self = nullptr;
  uint2* d_ring_sink = nullptr;
  uint32_t* d_epoch = nullptr;
  kern::M5RowBar* d_row_bars = nullptr;
  float* d_ar = nullptr;
  float* d_streams = nullptr;
  float* d_nwa = nullptr;
  float* d_nwb = nullptr;
  float* d_out_a = nullptr;
  float* d_out_b = nullptr;
  float* d_mtp_x = nullptr;
  float* d_mtp_res = nullptr;

  auto cleanup = [&]() {
    if (d_mtp_res) (void)cudaFree(d_mtp_res);
    if (d_mtp_x) (void)cudaFree(d_mtp_x);
    if (d_out_b) (void)cudaFree(d_out_b);
    if (d_out_a) (void)cudaFree(d_out_a);
    if (d_nwb) (void)cudaFree(d_nwb);
    if (d_nwa) (void)cudaFree(d_nwa);
    if (d_streams) (void)cudaFree(d_streams);
    if (d_ar) (void)cudaFree(d_ar);
    if (d_row_bars) (void)cudaFree(d_row_bars);
    if (d_epoch) (void)cudaFree(d_epoch);
    if (d_ring_sink) (void)cudaFree(d_ring_sink);
    if (d_ring_self) (void)cudaFree(d_ring_self);
  };

  auto alloc_ok = [&]() -> bool {
    if (cudaMalloc(&d_ring_self, kRingU2 * sizeof(uint2)) != cudaSuccess) return false;
    if (cudaMalloc(&d_ring_sink, kRingU2 * sizeof(uint2)) != cudaSuccess) return false;
    if (cudaMalloc(&d_epoch, sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_row_bars, static_cast<size_t>(kMaxR) * sizeof(kern::M5RowBar)) != cudaSuccess) return false;
    if (cudaMalloc(&d_ar, kMaxAr * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_streams, kMaxStreams * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_nwa, static_cast<size_t>(kMaxD) * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_nwb, static_cast<size_t>(kMaxD) * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_out_a, kMaxOut * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_out_b, kMaxOut * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_mtp_x, kMaxOut * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_mtp_res, kMaxOut * sizeof(float)) != cudaSuccess) return false;
    if (cudaMemset(d_ring_self, 0, kRingU2 * sizeof(uint2)) != cudaSuccess) return false;
    if (cudaMemset(d_ring_sink, 0, kRingU2 * sizeof(uint2)) != cudaSuccess) return false;
    if (cudaMemset(d_row_bars, 0, static_cast<size_t>(kMaxR) * sizeof(kern::M5RowBar)) != cudaSuccess) return false;
    if (cudaMemcpy(d_epoch, &kEpoch, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
  };

  if (!alloc_ok()) {
    std::printf("  [FAIL] m5-rowbar device allocation failed (%s)\n", cudaGetErrorString(cudaGetLastError()));
    cleanup();
    return 1;
  }

  kern::Ll8Peers8 peers{};
  peers.ptr[0] = d_ring_self;
  peers.ptr[1] = d_ring_sink;
  peers.ptr[2] = d_ring_sink;
  peers.ptr[3] = d_ring_sink;

  std::mt19937 rng(0x5EED422Bu);
  std::uniform_real_distribution<float> dist_x(-0.75f, 0.75f);
  std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

  // Helper: populate peers 1..3 packets in d_ring_self for a given (sync_id, n_elems, use_ll16)
  // and return the exact BF16-quantized 4-rank sum in FP64 (rank 0..3 fixed order).
  auto stage_peers = [&](int sync_id, size_t n_elems, bool use_ll16,
                         const std::vector<float>& r0, std::vector<double>& ref_sum) -> bool {
    const uint32_t seq = (kEpoch << 8) | static_cast<uint32_t>(sync_id & 0xFF);
    const int slot = sync_id & 3;
    std::vector<std::vector<float>> peers_f(kWorld);
    peers_f[0] = r0;
    for (int pr = 1; pr < kWorld; ++pr) {
      peers_f[pr].resize(n_elems);
      for (size_t i = 0; i < n_elems; ++i) peers_f[pr][i] = dist_x(rng);
    }
    ref_sum.assign(n_elems, 0.0);
    for (size_t i = 0; i < n_elems; ++i) {
      double s = 0.0;
      for (int pr = 0; pr < kWorld; ++pr) {
        s += static_cast<double>(kcheck_bf16_to_f32(kcheck_f32_to_bf16_rn(peers_f[pr][i])));
      }
      ref_sum[i] = s;
    }

    if (use_ll16) {
      const size_t stride_u4 = kLl8Stride >> 1;
      const size_t half_u4 = stride_u4 >> 1;
      const size_t slot_base_u4 = static_cast<size_t>(slot) * static_cast<size_t>(kWorld) * stride_u4;
      const size_t n_pkts = n_elems / 6ULL;
      const uint16_t seq16 = kcheck_ll16_seq16(seq);
      const unsigned long long seq16_hi = static_cast<unsigned long long>(seq16) << 48;
      std::vector<uint4> h_pkts(n_pkts);
      for (int pr = 1; pr < kWorld; ++pr) {
        for (size_t p = 0; p < n_pkts; ++p) {
          const size_t loc = p * 6ULL;
          const uint32_t q01 = kcheck_f32x2_to_bf16x2(peers_f[pr][loc + 0], peers_f[pr][loc + 1]);
          const uint32_t q23 = kcheck_f32x2_to_bf16x2(peers_f[pr][loc + 2], peers_f[pr][loc + 3]);
          const uint32_t q45 = kcheck_f32x2_to_bf16x2(peers_f[pr][loc + 4], peers_f[pr][loc + 5]);
          const unsigned long long lo = static_cast<unsigned long long>(q01) |
                                        (static_cast<unsigned long long>(q23 & 0xFFFFu) << 32) | seq16_hi;
          const unsigned long long hi = static_cast<unsigned long long>(q23 >> 16) |
                                        (static_cast<unsigned long long>(q45) << 16) | seq16_hi;
          h_pkts[p] = make_uint4(static_cast<unsigned int>(lo & 0xFFFFFFFFULL),
                                 static_cast<unsigned int>(lo >> 32),
                                 static_cast<unsigned int>(hi & 0xFFFFFFFFULL),
                                 static_cast<unsigned int>(hi >> 32));
        }
        uint4* dst_u4 = reinterpret_cast<uint4*>(d_ring_self) + slot_base_u4 +
                        static_cast<size_t>(pr) * stride_u4 + half_u4;
        if (cudaMemcpy(dst_u4, h_pkts.data(), n_pkts * sizeof(uint4), cudaMemcpyHostToDevice) != cudaSuccess) {
          return false;
        }
      }
    } else {
      const size_t slot_base_u2 = static_cast<size_t>(slot) * static_cast<size_t>(kWorld) * kLl8Stride;
      const size_t n_pkts = n_elems >> 1;
      std::vector<uint2> h_pkts(n_pkts);
      for (int pr = 1; pr < kWorld; ++pr) {
        for (size_t p = 0; p < n_pkts; ++p) {
          const uint32_t b2 = kcheck_f32x2_to_bf16x2(peers_f[pr][p * 2], peers_f[pr][p * 2 + 1]);
          h_pkts[p] = make_uint2(b2, seq);
        }
        uint2* dst_u2 = d_ring_self + slot_base_u2 + static_cast<size_t>(pr) * kLl8Stride;
        if (cudaMemcpy(dst_u2, h_pkts.data(), n_pkts * sizeof(uint2), cudaMemcpyHostToDevice) != cudaSuccess) {
          return false;
        }
      }
    }
    return true;
  };

  // Subtests 1, 2, 3, 6: Fused LL8/LL16 AllReduce + WideResWrite + [Dual]ReadRMSNorm
  // Reuses d_row_bars across back-to-back sync_ids (0, 1, 2, 5) to verify self-resetting RowBar!
  auto run_wide_res_case = [&](const char* name, int D, int C, int R, bool use_ll16, bool dual, int sid) {
    const size_t n_ar = static_cast<size_t>(R) * static_cast<size_t>(D);
    const size_t n_st = static_cast<size_t>(R) * 3ULL * static_cast<size_t>(D);
    std::vector<float> h_ar(n_ar), h_st(n_st), h_nwa(static_cast<size_t>(D)), h_nwb(static_cast<size_t>(D));
    for (float& v : h_ar) v = dist_x(rng);
    for (float& v : h_st) v = dist_x(rng);
    for (float& v : h_nwa) v = dist_w(rng);
    for (float& v : h_nwb) v = dist_w(rng);

    std::vector<double> ref_sum;
    if (!stage_peers(sid, n_ar, use_ll16, h_ar, ref_sum)) {
      report(false, name, 1.0, 1);
      return;
    }
    if (cudaMemcpy(d_ar, h_ar.data(), n_ar * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_streams, h_st.data(), n_st * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_nwa, h_nwa.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_nwb, h_nwb.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_out_a, 0xCD, n_ar * sizeof(float)) != cudaSuccess ||
        cudaMemset(d_out_b, 0xCD, n_ar * sizeof(float)) != cudaSuccess) {
      report(false, name, 1.0, 1);
      return;
    }

    const float ret0 = 0.85f, ret1 = 0.90f, ret2 = 0.95f;
    const float wr0 = 0.45f, wr1 = -0.35f, wr2 = 0.25f;
    const float r0a = 0.60f, r1a = 0.30f, r2a = -0.10f;
    const float r0b = -0.20f, r1b = 0.50f, r2b = 0.70f;

    kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
        peers, /*rank=*/0, kWorld, use_ll16, d_epoch, sid, kLl8Stride, d_row_bars, C,
        d_ar, d_streams, ret0, ret1, ret2, wr0, wr1, wr2,
        r0a, r1a, r2a, d_nwa, d_out_a,
        dual ? r0b : 0.0f, dual ? r1b : 0.0f, dual ? r2b : 0.0f,
        dual ? d_nwb : nullptr, dual ? d_out_b : nullptr,
        kEps, R, D, nullptr);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
      report(false, name, 1.0, 1);
      return;
    }

    std::vector<float> got_st(n_st), got_a(n_ar), got_b(dual ? n_ar : 0ULL);
    if (cudaMemcpy(got_st.data(), d_streams, n_st * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(got_a.data(), d_out_a, n_ar * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        (dual && cudaMemcpy(got_b.data(), d_out_b, n_ar * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)) {
      report(false, name, 1.0, 1);
      return;
    }

    std::vector<double> ref_st(n_st), ref_a(n_ar), ref_b(dual ? n_ar : 0ULL);
    for (int r = 0; r < R; ++r) {
      double ss_a = 0.0, ss_b = 0.0;
      std::vector<double> va_row(static_cast<size_t>(D)), vb_row(dual ? static_cast<size_t>(D) : 0ULL);
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
        const size_t sb = static_cast<size_t>(r) * 3ULL * static_cast<size_t>(D);
        const double u = ref_sum[idx];
        const double a = static_cast<double>(ret0) * static_cast<double>(h_st[sb + static_cast<size_t>(d)]) +
                         static_cast<double>(wr0) * u;
        const double b = static_cast<double>(ret1) * static_cast<double>(h_st[sb + static_cast<size_t>(D + d)]) +
                         static_cast<double>(wr1) * u;
        const double c = static_cast<double>(ret2) * static_cast<double>(h_st[sb + static_cast<size_t>(2 * D + d)]) +
                         static_cast<double>(wr2) * u;
        ref_st[sb + static_cast<size_t>(d)] = a;
        ref_st[sb + static_cast<size_t>(D + d)] = b;
        ref_st[sb + static_cast<size_t>(2 * D + d)] = c;
        const double va = static_cast<double>(r0a) * a + static_cast<double>(r1a) * b + static_cast<double>(r2a) * c;
        va_row[static_cast<size_t>(d)] = va;
        ss_a += va * va;
        if (dual) {
          const double vb = static_cast<double>(r0b) * a + static_cast<double>(r1b) * b + static_cast<double>(r2b) * c;
          vb_row[static_cast<size_t>(d)] = vb;
          ss_b += vb * vb;
        }
      }
      const double inv_a = 1.0 / std::sqrt(ss_a / static_cast<double>(D) + static_cast<double>(kEps));
      const double inv_b = dual ? (1.0 / std::sqrt(ss_b / static_cast<double>(D) + static_cast<double>(kEps))) : 0.0;
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
        ref_a[idx] = va_row[static_cast<size_t>(d)] * inv_a * static_cast<double>(h_nwa[static_cast<size_t>(d)]);
        if (dual) {
          ref_b[idx] = vb_row[static_cast<size_t>(d)] * inv_b * static_cast<double>(h_nwb[static_cast<size_t>(d)]);
        }
      }
    }

    int nf_st = 0, nf_a = 0, nf_b = 0;
    double mx = kcheck_max_rel_err(got_st, ref_st, nf_st);
    mx = std::max(mx, kcheck_max_rel_err(got_a, ref_a, nf_a));
    if (dual) mx = std::max(mx, kcheck_max_rel_err(got_b, ref_b, nf_b));
    const int nf = nf_st + nf_a + nf_b;
    report(nf == 0 && mx < 1e-4, name, mx, nf);
  };

  run_wide_res_case("WideResSingle D=5632 C=11 R=6 LL8 (blk.0)", 5632, 11, 6, false, false, 0);
  run_wide_res_case("WideResDual   D=5632 C=11 R=6 LL8 (reuse)", 5632, 11, 6, false, true,  1);
  run_wide_res_case("WideResSingle D=5632 C=11 R=1 LL8",         5632, 11, 1, false, false, 2);

  // Subtest 4: Fused MoE AllReduce([z_out (R*D_lat) | u_sh (R*D)]) + routed_norm(z_out -> z_norm_out)
  {
    const char* name = "MoeRoutedNorm D=5632 D_lat=1536 C_u=11 R=6";
    constexpr int R = 6, D = 5632, C_u = 11, sid = 3;
    const size_t n_z = static_cast<size_t>(R) * static_cast<size_t>(kDLat);
    const size_t n_u = static_cast<size_t>(R) * static_cast<size_t>(D);
    const size_t n_tot = n_z + n_u;
    std::vector<float> h_ar(n_tot), h_nw(static_cast<size_t>(kDLat));
    for (float& v : h_ar) v = dist_x(rng);
    for (float& v : h_nw) v = dist_w(rng);
    std::vector<double> ref_sum;
    bool ok_io = stage_peers(sid, n_tot, false, h_ar, ref_sum) &&
                 cudaMemcpy(d_ar, h_ar.data(), n_tot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(d_nwa, h_nw.data(), static_cast<size_t>(kDLat) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemset(d_out_a, 0xCD, n_z * sizeof(float)) == cudaSuccess;
    if (ok_io) {
      kern::launch_m5_ll16_bf16_ar_moe_routed_norm(
          peers, /*rank=*/0, kWorld, /*use_ll16=*/false, d_epoch, sid, kLl8Stride, C_u,
          d_ar, d_nwa, kEps, d_out_a, R, kDLat, D, nullptr);
      ok_io = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok_io) {
      report(false, name, 1.0, 1);
    } else {
      std::vector<float> got_z(n_z), got_u(n_u);
      ok_io = cudaMemcpy(got_z.data(), d_out_a, n_z * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(got_u.data(), d_ar + n_z, n_u * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      std::vector<double> ref_z(n_z), ref_u(n_u);
      for (int r = 0; r < R; ++r) {
        double ss = 0.0;
        for (int d = 0; d < kDLat; ++d) {
          const double v = ref_sum[static_cast<size_t>(r) * static_cast<size_t>(kDLat) + static_cast<size_t>(d)];
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kDLat) + static_cast<double>(kEps));
        for (int d = 0; d < kDLat; ++d) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(kDLat) + static_cast<size_t>(d);
          ref_z[idx] = ref_sum[idx] * inv * static_cast<double>(h_nw[static_cast<size_t>(d)]);
        }
      }
      for (size_t i = 0; i < n_u; ++i) ref_u[i] = ref_sum[n_z + i];
      int nf_z = 0, nf_u = 0;
      const double mx = std::max(kcheck_max_rel_err(got_z, ref_z, nf_z),
                                 kcheck_max_rel_err(got_u, ref_u, nf_u));
      const int nf = nf_z + nf_u;
      report(ok_io && nf == 0 && mx < 1e-4, name, mx, nf);
    }
  }

  // Subtest 5: Fused MTP AllReduce + add2 + dual RMSNorm
  {
    const char* name = "MtpAdd2RmsNorm D=5632 C=11 R=4 LL8";
    constexpr int R = 4, D = 5632, C = 11, sid = 4;
    const size_t n = static_cast<size_t>(R) * static_cast<size_t>(D);
    std::vector<float> h_ar(n), h_mx(n), h_nwa(static_cast<size_t>(D)), h_nwb(static_cast<size_t>(D));
    for (float& v : h_ar) v = dist_x(rng);
    for (float& v : h_mx) v = dist_x(rng);
    for (float& v : h_nwa) v = dist_w(rng);
    for (float& v : h_nwb) v = dist_w(rng);
    std::vector<double> ref_sum;
    bool ok_io = stage_peers(sid, n, false, h_ar, ref_sum) &&
                 cudaMemcpy(d_ar, h_ar.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(d_mtp_x, h_mx.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(d_nwa, h_nwa.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(d_nwb, h_nwb.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemset(d_mtp_res, 0xCD, n * sizeof(float)) == cudaSuccess &&
                 cudaMemset(d_out_a, 0xCD, n * sizeof(float)) == cudaSuccess &&
                 cudaMemset(d_out_b, 0xCD, n * sizeof(float)) == cudaSuccess;
    if (ok_io) {
      kern::launch_m5_ll16_bf16_ar_add2_rmsnorm(
          peers, /*rank=*/0, kWorld, /*use_ll16=*/false, d_epoch, sid, kLl8Stride, d_row_bars, C,
          d_ar, d_mtp_x, d_mtp_res, d_nwa, d_out_a, d_nwb, d_out_b, kEps, R, D, nullptr);
      ok_io = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok_io) {
      report(false, name, 1.0, 1);
    } else {
      std::vector<float> got_res(n), got_a(n), got_b(n);
      ok_io = cudaMemcpy(got_res.data(), d_mtp_res, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(got_a.data(), d_out_a, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(got_b.data(), d_out_b, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      std::vector<double> ref_res(n), ref_a(n), ref_b(n);
      for (int r = 0; r < R; ++r) {
        double ss_a = 0.0, ss_b = 0.0;
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
          const double mxv = static_cast<double>(h_mx[idx]);
          const double rv = mxv + ref_sum[idx];
          ref_res[idx] = rv;
          ss_a += rv * rv;
          ss_b += mxv * mxv;
        }
        const double inv_a = 1.0 / std::sqrt(ss_a / static_cast<double>(D) + static_cast<double>(kEps));
        const double inv_b = 1.0 / std::sqrt(ss_b / static_cast<double>(D) + static_cast<double>(kEps));
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
          ref_a[idx] = ref_res[idx] * inv_a * static_cast<double>(h_nwa[static_cast<size_t>(d)]);
          ref_b[idx] = static_cast<double>(h_mx[idx]) * inv_b * static_cast<double>(h_nwb[static_cast<size_t>(d)]);
        }
      }
      int nf_r = 0, nf_a = 0, nf_b = 0;
      double mx = kcheck_max_rel_err(got_res, ref_res, nf_r);
      mx = std::max(mx, kcheck_max_rel_err(got_a, ref_a, nf_a));
      mx = std::max(mx, kcheck_max_rel_err(got_b, ref_b, nf_b));
      const int nf = nf_r + nf_a + nf_b;
      report(ok_io && nf == 0 && mx < 1e-4, name, mx, nf);
    }
  }

  // Subtest 6: Nano-95B LL16 upper-half ring dual-read RowBar
  run_wide_res_case("WideResDual   D=3072 C=16 R=4 LL16 (Nano)", 3072, 16, 4, true, true, 5);

  // Subtest 7: 2-Stage 32-CTA Parallel m5_logits_topk (V_local=65536, R=4, K=128, T=0.7) vs exact CPU FP64!
  // Row 0: peaked unmasked; Row 1: heavy ties spanning multiple parts (verifies exact lowest-id tie-breaking!);
  // Row 2: sparse grammar mask (total_valid < K_req); Row 3: all-masked (total_valid == 0).
  {
    const char* name = "TopK32Stage   V=65536 R=4 K=128 T=0.7";
    constexpr int R = 4, Vl = 65536, v0 = 65536, K = 128;
    constexpr int kMaskWords = (v0 + Vl + 31) / 32;
    float* d_lg = nullptr;
    uint32_t* d_mw = nullptr;
    float* d_invt = nullptr;
    float* d_ov = nullptr;
    int32_t* d_oi = nullptr;
    int32_t* d_oc = nullptr;
    kern::M5TopKStats* d_st = nullptr;
    float* d_pv = nullptr;
    int32_t* d_pi = nullptr;
    int32_t* d_pc = nullptr;
    kern::M5TopKStats* d_ps = nullptr;
    auto free_tk = [&]() {
      if (d_ps) (void)cudaFree(d_ps);
      if (d_pc) (void)cudaFree(d_pc);
      if (d_pi) (void)cudaFree(d_pi);
      if (d_pv) (void)cudaFree(d_pv);
      if (d_st) (void)cudaFree(d_st);
      if (d_oc) (void)cudaFree(d_oc);
      if (d_oi) (void)cudaFree(d_oi);
      if (d_ov) (void)cudaFree(d_ov);
      if (d_invt) (void)cudaFree(d_invt);
      if (d_mw) (void)cudaFree(d_mw);
      if (d_lg) (void)cudaFree(d_lg);
    };
    bool ok = cudaMalloc(&d_lg, static_cast<size_t>(R) * Vl * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_mw, static_cast<size_t>(R) * kMaskWords * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&d_invt, static_cast<size_t>(R) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_ov, static_cast<size_t>(R) * K * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_oi, static_cast<size_t>(R) * K * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_oc, static_cast<size_t>(R) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_st, static_cast<size_t>(R) * sizeof(kern::M5TopKStats)) == cudaSuccess &&
              cudaMalloc(&d_pv, static_cast<size_t>(R) * kern::kM5TopKParts * K * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_pi, static_cast<size_t>(R) * kern::kM5TopKParts * K * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_pc, static_cast<size_t>(R) * kern::kM5TopKParts * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_ps, static_cast<size_t>(R) * kern::kM5TopKParts * sizeof(kern::M5TopKStats)) == cudaSuccess;
    if (!ok) {
      report(false, name, 1.0, 1);
      free_tk();
    } else {
      std::vector<float> h_lg(static_cast<size_t>(R) * Vl);
      std::vector<uint32_t> h_mw(static_cast<size_t>(R) * kMaskWords, 0xFFFFFFFFu);
      std::vector<float> h_invt(R, 1.0f / 0.7f);
      std::uniform_real_distribution<float> d_z(-10.0f, 2.0f);
      for (int i = 0; i < Vl; ++i) {
        h_lg[static_cast<size_t>(0 * Vl + i)] = d_z(rng);
        h_lg[static_cast<size_t>(1 * Vl + i)] = d_z(rng);
        h_lg[static_cast<size_t>(2 * Vl + i)] = d_z(rng);
        h_lg[static_cast<size_t>(3 * Vl + i)] = d_z(rng);
      }
      // Row 0: inject 40 hot tokens across parts
      for (int k = 0; k < 40; ++k) h_lg[static_cast<size_t>((k * 1613) % Vl)] = 10.0f - 0.11f * static_cast<float>(k);
      // Row 1: inject 300 identical boundary ties (5.5f) + 20 strictly higher (7.0f) across all 32 parts!
      for (int k = 0; k < 20; ++k) h_lg[static_cast<size_t>(Vl + ((k * 3191 + 7) % Vl))] = 7.0f;
      for (int k = 0; k < 300; ++k) h_lg[static_cast<size_t>(Vl + ((k * 211 + 13) % Vl))] = 5.5f;
      // Row 2: allow only 19 tokens (< K)
      std::fill(h_mw.begin() + 2 * kMaskWords, h_mw.begin() + 3 * kMaskWords, 0u);
      for (int k = 0; k < 19; ++k) {
        const int g = v0 + k * 3331 + 5;
        h_mw[static_cast<size_t>(2 * kMaskWords + (g >> 5))] |= (1u << (g & 31));
      }
      // Row 3: all masked out (0 valid)
      std::fill(h_mw.begin() + 3 * kMaskWords, h_mw.begin() + 4 * kMaskWords, 0u);

      ok = cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_mw, h_mw.data(), h_mw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_invt, h_invt.data(), h_invt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
      if (ok) {
        kern::M5TopKScratch sc{d_pv, d_pi, d_pc, d_ps};
        kern::launch_m5_logits_topk(d_lg, R, Vl, v0, K, d_mw, kMaskWords, d_ov, d_oi, d_oc, nullptr, d_invt, d_st, &sc);
        ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
      }
      std::vector<float> got_v(static_cast<size_t>(R) * K);
      std::vector<int32_t> got_i(static_cast<size_t>(R) * K);
      std::vector<int32_t> got_c(R);
      std::vector<kern::M5TopKStats> got_st(R);
      if (ok) {
        ok = cudaMemcpy(got_v.data(), d_ov, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(got_i.data(), d_oi, got_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(got_c.data(), d_oc, got_c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(got_st.data(), d_st, got_st.size() * sizeof(kern::M5TopKStats), cudaMemcpyDeviceToHost) == cudaSuccess;
      }
      double max_z_err = 0.0;
      int bad_rows = 0;
      if (ok) {
        for (int r = 0; r < R; ++r) {
          std::vector<std::pair<float, int32_t>> ref;
          float ref_mr = -std::numeric_limits<float>::infinity();
          float ref_ms = -std::numeric_limits<float>::infinity();
          for (int i = 0; i < Vl; ++i) {
            const int g = v0 + i;
            if (((h_mw[static_cast<size_t>(r * kMaskWords + (g >> 5))] >> (g & 31)) & 1u) == 0u) continue;
            const float z = h_lg[static_cast<size_t>(r * Vl + i)];
            if (!std::isfinite(z)) continue;
            ref.emplace_back(z, g);
            if (z > ref_mr) ref_mr = z;
            const float sc = z * h_invt[static_cast<size_t>(r)];
            if (sc > ref_ms) ref_ms = sc;
          }
          double ref_z = 0.0;
          for (const auto& kv : ref) {
            const float del = kv.first * h_invt[static_cast<size_t>(r)] - ref_ms;
            if (del >= -745.2f) ref_z += std::exp(static_cast<double>(del));
          }
          auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
          };
          std::sort(ref.begin(), ref.end(), cmp);
          const int exp_c = std::min<int>(K, static_cast<int>(ref.size()));
          ref.resize(static_cast<size_t>(exp_c));
          std::vector<std::pair<float, int32_t>> got;
          if (got_c[static_cast<size_t>(r)] != exp_c ||
              got_st[static_cast<size_t>(r)].total_valid != static_cast<int32_t>(
                  (r == 3) ? 0 : (r == 2 ? 19 : Vl))) {
            ++bad_rows;
            continue;
          }
          for (int k = 0; k < exp_c; ++k) {
            got.emplace_back(got_v[static_cast<size_t>(r * K + k)], got_i[static_cast<size_t>(r * K + k)]);
          }
          std::sort(got.begin(), got.end(), cmp);
          if (got != ref) {
            ++bad_rows;
            continue;
          }
          if (exp_c > 0) {
            const double zerr = std::abs(got_st[static_cast<size_t>(r)].z_sum - ref_z) / std::max(1.0, ref_z);
            max_z_err = std::max(max_z_err, zerr);
            if (got_st[static_cast<size_t>(r)].max_raw != ref_mr ||
                got_st[static_cast<size_t>(r)].max_scaled != ref_ms ||
                zerr > 1e-6) {
              ++bad_rows;
            }
          } else if (got_st[static_cast<size_t>(r)].z_sum != 0.0) {
            ++bad_rows;
          }
        }
      }
      report(ok && bad_rows == 0, name, max_z_err, bad_rows);
      free_tk();
    }
  }

  // Subtest 8: Wave 3.1 Volta HMMA.884 MQA Prefill (Dense Q_l=8 T=16 & Sparse Q_l=11 T=8 topk=70) vs FP64 CPU ref!
  {
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
      const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
      const uint32_t e = (h >> 10) & 0x1Fu;
      const uint32_t m = h & 0x03FFu;
      uint32_t u = 0;
      if (e == 0) {
        if (m == 0) u = s;
        else {
          uint32_t em = m;
          int exp = -14;
          while ((em & 0x0400u) == 0u) { em <<= 1; --exp; }
          em &= 0x03FFu;
          u = s | (static_cast<uint32_t>(exp + 127) << 23) | (em << 13);
        }
      } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
      } else {
        u = s | ((e + 112u) << 23) | (m << 13);
      }
      float out = 0.0f;
      std::memcpy(&out, &u, sizeof(out));
      return out;
    };
    auto run_mqa_case = [&](const char* name, int Q_l, int T, int pos0, int topk, bool sparse) {
      const int max_kv = pos0 + T;
      const size_t q_n = static_cast<size_t>(T) * static_cast<size_t>(Q_l) * 256ULL;
      const size_t kv_n = static_cast<size_t>(max_kv) * 256ULL;
      const size_t si_n = sparse ? (static_cast<size_t>(T) * static_cast<size_t>(topk)) : 0ULL;
      std::vector<float> h_q(q_n);
      std::vector<uint16_t> h_k16(kv_n), h_v16(kv_n);
      std::vector<int32_t> h_sidx(si_n);
      std::uniform_real_distribution<float> dq(-1.2f, 1.2f);
      for (float& v : h_q) v = dq(rng);
      for (size_t i = 0; i < kv_n; ++i) {
        h_k16[i] = host_f32_to_f16(dq(rng));
        h_v16[i] = host_f32_to_f16(dq(rng));
      }
      if (sparse) {
        for (int t = 0; t < T; ++t) {
          const int kv_len = pos0 + t + 1;
          for (int j = 0; j < topk; ++j) {
            h_sidx[static_cast<size_t>(t * topk + j)] = (j * 3 + t * 5) % kv_len;
          }
        }
      }
      float* d_q = nullptr;
      __half* d_k = nullptr;
      __half* d_v = nullptr;
      int32_t* d_si = nullptr;
      float* d_o = nullptr;
      auto free_mqa = [&]() {
        if (d_o) (void)cudaFree(d_o);
        if (d_si) (void)cudaFree(d_si);
        if (d_v) (void)cudaFree(d_v);
        if (d_k) (void)cudaFree(d_k);
        if (d_q) (void)cudaFree(d_q);
      };
      bool ok = cudaMalloc(&d_q, q_n * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_k, kv_n * sizeof(__half)) == cudaSuccess &&
                cudaMalloc(&d_v, kv_n * sizeof(__half)) == cudaSuccess &&
                cudaMalloc(&d_o, q_n * sizeof(float)) == cudaSuccess &&
                (!sparse || cudaMalloc(&d_si, si_n * sizeof(int32_t)) == cudaSuccess);
      if (ok) {
        ok = cudaMemcpy(d_q, h_q.data(), q_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_k, h_k16.data(), kv_n * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_v, h_v16.data(), kv_n * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
             (!sparse || cudaMemcpy(d_si, h_sidx.data(), si_n * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess) &&
             cudaMemset(d_o, 0xCD, q_n * sizeof(float)) == cudaSuccess;
      }
      if (ok) {
        kern::launch_m5_mqa_prefill(d_q, d_k, d_v, nullptr, nullptr, d_si, topk, T, pos0, Q_l,
                                    KvMode::F16, d_o, nullptr);
        ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
      }
      std::vector<float> got(q_n);
      if (ok) {
        ok = cudaMemcpy(got.data(), d_o, q_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      }
      double max_err = 0.0;
      int n_nonfin = 0;
      if (ok) {
        for (int t = 0; t < T; ++t) {
          const int kv_len = pos0 + t + 1;
          const bool use_sp = sparse && (kv_len > topk);
          const int eff_len = use_sp ? topk : kv_len;
          for (int qh = 0; qh < Q_l; ++qh) {
            const float* qp = h_q.data() + (static_cast<size_t>(t) * static_cast<size_t>(Q_l) + static_cast<size_t>(qh)) * 256ULL;
            std::vector<double> scores(static_cast<size_t>(eff_len), 0.0);
            double mx = -1e300;
            for (int j = 0; j < eff_len; ++j) {
              const int p = use_sp ? h_sidx[static_cast<size_t>(t * topk + j)] : j;
              double dot = 0.0;
              for (int d = 0; d < 256; ++d) {
                const double qv = static_cast<double>(f16_bits_to_f32(host_f32_to_f16(qp[d])));
                const double kv = static_cast<double>(f16_bits_to_f32(h_k16[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
                dot += qv * kv;
              }
              scores[static_cast<size_t>(j)] = dot * 0.0625;
              if (scores[static_cast<size_t>(j)] > mx) mx = scores[static_cast<size_t>(j)];
            }
            double sum_w = 0.0;
            std::vector<double> w(static_cast<size_t>(eff_len), 0.0);
            for (int j = 0; j < eff_len; ++j) {
              w[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - mx);
              sum_w += w[static_cast<size_t>(j)];
            }
            for (int d = 0; d < 256; ++d) {
              double ref = 0.0;
              for (int j = 0; j < eff_len; ++j) {
                const int p = use_sp ? h_sidx[static_cast<size_t>(t * topk + j)] : j;
                ref += w[static_cast<size_t>(j)] *
                       static_cast<double>(f16_bits_to_f32(h_v16[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
              }
              ref /= sum_w;
              const float gv = got[(static_cast<size_t>(t) * static_cast<size_t>(Q_l) + static_cast<size_t>(qh)) * 256ULL + static_cast<size_t>(d)];
              if (!std::isfinite(gv)) {
                ++n_nonfin;
              } else {
                max_err = std::max(max_err, std::abs(static_cast<double>(gv) - ref));
              }
            }
          }
        }
      }
      report(ok && n_nonfin == 0 && max_err < 3e-3, name, max_err, n_nonfin);
      free_mqa();
    };
    run_mqa_case("MqaPrefillHmma Dense Q=8 T=16",   8, 16,  64,  0, false);
    run_mqa_case("MqaPrefillHmma Sparse Q=11 T=8", 11,  8, 200, 70, true);
  }

  // Subtest 9: Wave 3.2 High-Occ DSA <8,8> (25.3 KB) + 2-Scan SMEM Radix Top-K (fast path + b1>2048 fallback)
  {
    const char* name = "DsaPrefillHmma8 IDX_H=8 Q_TILE=8";
    constexpr int R = 32, kMaxCtx = 4352, kIdxH = 8, kIdxD = 128, kTopK = 2048;
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
      const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
      const uint32_t e = (h >> 10) & 0x1Fu;
      const uint32_t m = h & 0x03FFu;
      uint32_t u = 0;
      if (e == 0) {
        if (m == 0) u = s;
        else {
          uint32_t em = m;
          int exp = -14;
          while ((em & 0x0400u) == 0u) { em <<= 1; --exp; }
          em &= 0x03FFu;
          u = s | (static_cast<uint32_t>(exp + 127) << 23) | (em << 13);
        }
      } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
      } else {
        u = s | ((e + 112u) << 23) | (m << 13);
      }
      float out = 0.0f;
      std::memcpy(&out, &u, sizeof(out));
      return out;
    };
    auto ord_u32_to_f32 = [](uint32_t u) -> float {
      const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
      float f = 0.0f;
      std::memcpy(&f, &bits, sizeof(f));
      return f;
    };
    std::vector<float> h_q(static_cast<size_t>(R) * kIdxH * kIdxD);
    std::vector<float> h_w(static_cast<size_t>(R) * kIdxH);
    std::vector<uint16_t> h_k16(static_cast<size_t>(kMaxCtx) * kIdxD);
    std::vector<int32_t> h_slot(R, 0);
    std::vector<int32_t> h_pos(R, 0);
    std::uniform_real_distribution<float> dq(-1.0f, 1.0f);
    for (float& v : h_q) v = dq(rng);
    for (float& v : h_w) v = dq(rng);
    for (uint16_t& v : h_k16) v = host_f32_to_f16(dq(rng));
    for (int r = 0; r < 30; ++r) h_pos[static_cast<size_t>(r)] = 2500 + r * 60;
    // Row 30: all-zero weights -> 3501 identical 0.0f scores (forces b1_cnt > 2048 global fallback + tie-break [0..2047]!)
    h_pos[30] = 3500;
    for (int ih = 0; ih < kIdxH; ++ih) h_w[30 * kIdxH + ih] = 0.0f;
    // Row 31: kv_len <= topk (1501 <= 2048, exercises early-skip!)
    h_pos[31] = 1500;

    float* d_q = nullptr;
    float* d_w = nullptr;
    __half* d_k = nullptr;
    int32_t* d_sl = nullptr;
    int32_t* d_ps = nullptr;
    float* d_sc = nullptr;
    int32_t* d_out = nullptr;
    auto free_dsa = [&]() {
      if (d_out) (void)cudaFree(d_out);
      if (d_sc) (void)cudaFree(d_sc);
      if (d_ps) (void)cudaFree(d_ps);
      if (d_sl) (void)cudaFree(d_sl);
      if (d_k) (void)cudaFree(d_k);
      if (d_w) (void)cudaFree(d_w);
      if (d_q) (void)cudaFree(d_q);
    };
    bool ok = cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_k, h_k16.size() * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_sl, h_slot.size() * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_ps, h_pos.size() * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_sc, static_cast<size_t>(R) * kMaxCtx * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_out, static_cast<size_t>(R) * kTopK * sizeof(int32_t)) == cudaSuccess;
    if (ok) {
      ok = cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_k, h_k16.data(), h_k16.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_sl, h_slot.data(), h_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_ps, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(d_sc, 0, static_cast<size_t>(R) * kMaxCtx * sizeof(float)) == cudaSuccess &&
           cudaMemset(d_out, 0xFF, static_cast<size_t>(R) * kTopK * sizeof(int32_t)) == cudaSuccess;
    }
    if (ok) {
      kern::launch_m5_dsa_topk(d_q, d_w, d_k, d_sl, d_ps, R, kMaxCtx, 1, 0, kIdxH, kIdxD, kTopK, false,
                               d_sc, d_out, nullptr, false, true, 4250);
      ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    }
    std::vector<uint32_t> got_keys(static_cast<size_t>(R) * kMaxCtx);
    std::vector<int32_t> got_idx(static_cast<size_t>(R) * kTopK);
    if (ok) {
      ok = cudaMemcpy(got_keys.data(), d_sc, got_keys.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(got_idx.data(), d_out, got_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    double max_sc_err = 0.0;
    int bad = 0;
    if (ok) {
      constexpr double kWScale = 0.03125;  // 1 / sqrt(8 * 128)
      // Spot-check exact HMMA scores on rows 0, 7, 8, 15, 29, 30 across all keys, and verify 100% top-k set on ALL 31 rows!
      const int check_sc_rows[6] = {0, 7, 8, 15, 29, 30};
      for (int ri = 0; ri < 6; ++ri) {
        const int r = check_sc_rows[ri];
        const int kv_len = h_pos[static_cast<size_t>(r)] + 1;
        for (int s = 0; s < kv_len; ++s) {
          double tot = 0.0;
          for (int ih = 0; ih < kIdxH; ++ih) {
            double dot = 0.0;
            for (int d = 0; d < kIdxD; ++d) {
              const float q16 = f16_bits_to_f32(host_f32_to_f16(
                  h_q[(static_cast<size_t>(r) * kIdxH + static_cast<size_t>(ih)) * kIdxD + static_cast<size_t>(d)]));
              const float k16 = f16_bits_to_f32(h_k16[static_cast<size_t>(s) * kIdxD + static_cast<size_t>(d)]);
              dot += static_cast<double>(q16) * static_cast<double>(k16);
            }
            tot += static_cast<double>(h_w[static_cast<size_t>(r * kIdxH + ih)]) * kWScale * std::max(0.0, dot);
          }
          const float got_f = ord_u32_to_f32(got_keys[static_cast<size_t>(r) * kMaxCtx + static_cast<size_t>(s)]);
          if (!std::isfinite(got_f)) {
            ++bad;
          } else {
            max_sc_err = std::max(max_sc_err, std::abs(static_cast<double>(got_f) - tot));
          }
        }
      }
      for (int r = 0; r <= 30; ++r) {
        const int kv_len = h_pos[static_cast<size_t>(r)] + 1;
        std::vector<std::pair<uint32_t, int32_t>> ref_k(static_cast<size_t>(kv_len));
        for (int s = 0; s < kv_len; ++s) {
          ref_k[static_cast<size_t>(s)] = {got_keys[static_cast<size_t>(r) * kMaxCtx + static_cast<size_t>(s)], s};
        }
        std::sort(ref_k.begin(), ref_k.end(), [](const auto& a, const auto& b) {
          return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        std::vector<int32_t> ref_set(kTopK), got_set(kTopK);
        for (int j = 0; j < kTopK; ++j) {
          ref_set[static_cast<size_t>(j)] = ref_k[static_cast<size_t>(j)].second;
          got_set[static_cast<size_t>(j)] = got_idx[static_cast<size_t>(r) * kTopK + static_cast<size_t>(j)];
        }
        std::sort(ref_set.begin(), ref_set.end());
        std::sort(got_set.begin(), got_set.end());
        if (got_set != ref_set) ++bad;
      }
    }
    report(ok && bad == 0 && max_sc_err < 1e-2, name, max_sc_err, bad);
    free_dsa();
  }

  // Subtest 10: 16K-scale DSA <8,8> (k_splits=4, R=512 full 3-CTA/SM Volta saturation, 64+ b1_cnt>2048 heavy-tie
  // rows across distinct buckets + repeated launches to expose any SMEM hist WAR race) + Sparse HMMA MQA Prefill!
  {
    const char* name = "DsaMqaPrefill16K R=512 kv=12800 ks=4";
    constexpr int R = 512, kPos0 = 12288, kMaxCtx = 12800, kIdxH = 8, kIdxD = 128, kTopK = 2048, kQl = 8;
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
      const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
      const uint32_t e = (h >> 10) & 0x1Fu;
      const uint32_t m = h & 0x03FFu;
      uint32_t u = 0;
      if (e == 0) {
        if (m == 0) u = s;
        else {
          uint32_t em = m;
          int exp = -14;
          while ((em & 0x0400u) == 0u) { em <<= 1; --exp; }
          em &= 0x03FFu;
          u = s | (static_cast<uint32_t>(exp + 127) << 23) | (em << 13);
        }
      } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
      } else {
        u = s | ((e + 112u) << 23) | (m << 13);
      }
      float out = 0.0f;
      std::memcpy(&out, &u, sizeof(out));
      return out;
    };
    std::vector<float> h_qi(static_cast<size_t>(R) * kIdxH * kIdxD);
    std::vector<float> h_wi(static_cast<size_t>(R) * kIdxH);
    std::vector<uint16_t> h_ik16(static_cast<size_t>(kMaxCtx) * kIdxD);
    std::vector<float> h_qm(static_cast<size_t>(R) * kQl * 256ULL);
    std::vector<uint16_t> h_km16(static_cast<size_t>(kMaxCtx) * 256ULL);
    std::vector<uint16_t> h_vm16(static_cast<size_t>(kMaxCtx) * 256ULL);
    std::vector<int32_t> h_slot(R, 0);
    std::vector<int32_t> h_pos(R, 0);
    std::uniform_real_distribution<float> dq(-1.0f, 1.0f);
    for (float& v : h_qi) v = dq(rng);
    for (float& v : h_wi) v = dq(rng);
    for (uint16_t& v : h_ik16) v = host_f32_to_f16(dq(rng));
    for (float& v : h_qm) v = dq(rng);
    for (size_t i = 0; i < h_km16.size(); ++i) {
      h_km16[i] = host_f32_to_f16(dq(rng));
      h_vm16[i] = host_f32_to_f16(dq(rng));
    }
    for (int r = 0; r < R; ++r) h_pos[static_cast<size_t>(r)] = kPos0 + r;
    // Force 64 rows (every 8th row: 6, 14, 22, ..., 510) to all-zero w_idx -> >12,288 exact 0.0f ties (b1_cnt > 2048
    // global fallback across 64 concurrent CTAs -> exposes missing __syncthreads() before hist[] zeroing immediately!)
    // plus 32 near-zero tiny-weight rows (r % 16 == 3) exercising mixed tie buckets.
    for (int r = 6; r < R; r += 8) {
      for (int ih = 0; ih < kIdxH; ++ih) h_wi[static_cast<size_t>(r) * kIdxH + ih] = 0.0f;
    }
    for (int r = 3; r < R; r += 16) {
      for (int ih = 0; ih < kIdxH; ++ih) h_wi[static_cast<size_t>(r) * kIdxH + ih] = 1e-6f;
    }

    float* d_qi = nullptr;
    float* d_wi = nullptr;
    __half* d_ik = nullptr;
    float* d_qm = nullptr;
    __half* d_km = nullptr;
    __half* d_vm = nullptr;
    int32_t* d_sl = nullptr;
    int32_t* d_ps = nullptr;
    float* d_sc = nullptr;
    int32_t* d_idx = nullptr;
    float* d_ao = nullptr;
    auto free_16k = [&]() {
      if (d_ao) (void)cudaFree(d_ao);
      if (d_idx) (void)cudaFree(d_idx);
      if (d_sc) (void)cudaFree(d_sc);
      if (d_ps) (void)cudaFree(d_ps);
      if (d_sl) (void)cudaFree(d_sl);
      if (d_vm) (void)cudaFree(d_vm);
      if (d_km) (void)cudaFree(d_km);
      if (d_qm) (void)cudaFree(d_qm);
      if (d_ik) (void)cudaFree(d_ik);
      if (d_wi) (void)cudaFree(d_wi);
      if (d_qi) (void)cudaFree(d_qi);
    };
    bool ok = cudaMalloc(&d_qi, h_qi.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_wi, h_wi.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_ik, h_ik16.size() * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_qm, h_qm.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_km, h_km16.size() * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_vm, h_vm16.size() * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_sl, h_slot.size() * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_ps, h_pos.size() * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_sc, static_cast<size_t>(R) * kMaxCtx * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_idx, static_cast<size_t>(R) * kTopK * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_ao, h_qm.size() * sizeof(float)) == cudaSuccess;
    if (ok) {
      ok = cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_ik, h_ik16.data(), h_ik16.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_qm, h_qm.data(), h_qm.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_km, h_km16.data(), h_km16.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_vm, h_vm16.data(), h_vm16.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_sl, h_slot.data(), h_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_ps, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(d_sc, 0, static_cast<size_t>(R) * kMaxCtx * sizeof(float)) == cudaSuccess &&
           cudaMemset(d_idx, 0xEF, static_cast<size_t>(R) * kTopK * sizeof(int32_t)) == cudaSuccess &&
           cudaMemset(d_ao, 0xCD, h_qm.size() * sizeof(float)) == cudaSuccess;
    }
    if (ok) {
      for (int rep = 0; rep < 4 && ok; ++rep) {
        kern::launch_m5_dsa_topk(d_qi, d_wi, d_ik, d_sl, d_ps, R, kMaxCtx, 1, 0, kIdxH, kIdxD, kTopK, false,
                                 d_sc, d_idx, nullptr, false, true, kMaxCtx);
      }
      kern::launch_m5_mqa_prefill(d_qm, d_km, d_vm, nullptr, nullptr, d_idx, kTopK, R, kPos0, kQl,
                                  KvMode::F16, d_ao, nullptr);
      ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    }
    std::vector<int32_t> got_idx(static_cast<size_t>(R) * kTopK);
    std::vector<float> got_ao(h_qm.size());
    if (ok) {
      ok = cudaMemcpy(got_idx.data(), d_idx, got_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(got_ao.data(), d_ao, got_ao.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    double max_err = 0.0;
    int bad = 0;
    if (ok) {
      for (int r = 0; r < R; ++r) {
        const int kv_len = h_pos[static_cast<size_t>(r)] + 1;
        const bool is_zero_row = (r >= 6 && ((r - 6) % 8 == 0));
        for (int j = 0; j < kTopK; ++j) {
          const int32_t p = got_idx[static_cast<size_t>(r) * kTopK + static_cast<size_t>(j)];
          if (p < 0 || p >= kv_len) ++bad;
          if (is_zero_row && p != j) ++bad;
        }
      }
      const int chk_rows[4] = {0, 3, 30, 511};
      for (int ci = 0; ci < 4; ++ci) {
        const int t = chk_rows[ci];
        for (int qh = 0; qh < kQl; ++qh) {
          const float* qp = h_qm.data() + (static_cast<size_t>(t) * kQl + static_cast<size_t>(qh)) * 256ULL;
          std::vector<double> sc(kTopK, 0.0);
          double mx = -1e300;
          for (int j = 0; j < kTopK; ++j) {
            const int p = got_idx[static_cast<size_t>(t) * kTopK + static_cast<size_t>(j)];
            if (p < 0 || p >= kMaxCtx) continue;
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) {
              dot += static_cast<double>(f16_bits_to_f32(host_f32_to_f16(qp[d]))) *
                     static_cast<double>(f16_bits_to_f32(h_km16[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
            }
            sc[static_cast<size_t>(j)] = dot * 0.0625;
            if (sc[static_cast<size_t>(j)] > mx) mx = sc[static_cast<size_t>(j)];
          }
          double sum_w = 0.0;
          std::vector<double> w(kTopK, 0.0);
          for (int j = 0; j < kTopK; ++j) {
            w[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
            sum_w += w[static_cast<size_t>(j)];
          }
          for (int d = 0; d < 256; ++d) {
            double ref = 0.0;
            for (int j = 0; j < kTopK; ++j) {
              const int p = got_idx[static_cast<size_t>(t) * kTopK + static_cast<size_t>(j)];
              if (p < 0 || p >= kMaxCtx) continue;
              ref += w[static_cast<size_t>(j)] *
                     static_cast<double>(f16_bits_to_f32(h_vm16[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
            }
            ref /= sum_w;
            const float gv = got_ao[(static_cast<size_t>(t) * kQl + static_cast<size_t>(qh)) * 256ULL + static_cast<size_t>(d)];
            if (!std::isfinite(gv)) ++bad;
            else max_err = std::max(max_err, std::abs(static_cast<double>(gv) - ref));
          }
        }
      }
    }
    report(ok && bad == 0 && max_err < 3e-3, name, max_err, bad);
    free_16k();
  }

  // Subtest 11: Sparse R=1 Decode (slot=1, kv_len=4096, fixed_sp=8, 0xDEADBEEF-poisoned idx) Eager + CUDA Graph Replay!
  {
    const char* name = "DsaMqaSparseDecodeR1Graph slot=1";
    constexpr int kSlots = 2, kSlot = 1, kKvL = 2, kL = 1, kMaxCtx = 4160, kIdxH = 8, kIdxD = 128, kTopK = 2048, kQl = 8;
    constexpr int kSp = 8;
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
      const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
      const uint32_t e = (h >> 10) & 0x1Fu;
      const uint32_t m = h & 0x03FFu;
      uint32_t u = 0;
      if (e == 0) {
        if (m == 0) u = s;
        else {
          uint32_t em = m;
          int exp = -14;
          while ((em & 0x0400u) == 0u) { em <<= 1; --exp; }
          em &= 0x03FFu;
          u = s | (static_cast<uint32_t>(exp + 127) << 23) | (em << 13);
        }
      } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
      } else {
        u = s | ((e + 112u) << 23) | (m << 13);
      }
      float out = 0.0f;
      std::memcpy(&out, &u, sizeof(out));
      return out;
    };
    const size_t pool_toks = static_cast<size_t>(kSlots) * kKvL * kMaxCtx;
    const size_t active_base = (static_cast<size_t>(kSlot) * kKvL + kL) * kMaxCtx;
    std::vector<float> h_qi(static_cast<size_t>(kIdxH) * kIdxD);
    std::vector<float> h_wi(kIdxH);
    std::vector<float> h_qm(static_cast<size_t>(kQl) * 256ULL);
    std::vector<uint16_t> h_ik_slot(static_cast<size_t>(kMaxCtx) * kIdxD);
    std::vector<uint16_t> h_km_slot(static_cast<size_t>(kMaxCtx) * 256ULL);
    std::vector<uint16_t> h_vm_slot(static_cast<size_t>(kMaxCtx) * 256ULL);
    std::uniform_real_distribution<float> dq(-1.0f, 1.0f);
    for (float& v : h_qi) v = dq(rng);
    for (float& v : h_wi) v = dq(rng);
    for (float& v : h_qm) v = dq(rng);
    for (uint16_t& v : h_ik_slot) v = host_f32_to_f16(dq(rng));
    for (size_t i = 0; i < h_km_slot.size(); ++i) {
      h_km_slot[i] = host_f32_to_f16(dq(rng));
      h_vm_slot[i] = host_f32_to_f16(dq(rng));
    }

    float* d_qi = nullptr;
    float* d_wi = nullptr;
    float* d_qm = nullptr;
    __half* d_ik = nullptr;
    __half* d_km = nullptr;
    __half* d_vm = nullptr;
    int32_t* d_sl = nullptr;
    int32_t* d_ps = nullptr;
    float* d_sc = nullptr;
    int32_t* d_idx = nullptr;
    float* d_sp = nullptr;
    float* d_ao = nullptr;
    cudaStream_t st = nullptr;
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t gx = nullptr;
    auto free_dec = [&]() {
      if (gx) (void)cudaGraphExecDestroy(gx);
      if (gr) (void)cudaGraphDestroy(gr);
      if (st) (void)cudaStreamDestroy(st);
      if (d_ao) (void)cudaFree(d_ao);
      if (d_sp) (void)cudaFree(d_sp);
      if (d_idx) (void)cudaFree(d_idx);
      if (d_sc) (void)cudaFree(d_sc);
      if (d_ps) (void)cudaFree(d_ps);
      if (d_sl) (void)cudaFree(d_sl);
      if (d_vm) (void)cudaFree(d_vm);
      if (d_km) (void)cudaFree(d_km);
      if (d_ik) (void)cudaFree(d_ik);
      if (d_qm) (void)cudaFree(d_qm);
      if (d_wi) (void)cudaFree(d_wi);
      if (d_qi) (void)cudaFree(d_qi);
    };
    bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMalloc(&d_qi, h_qi.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_wi, h_wi.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_qm, h_qm.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_ik, pool_toks * kIdxD * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_km, pool_toks * 256ULL * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_vm, pool_toks * 256ULL * sizeof(__half)) == cudaSuccess &&
              cudaMalloc(&d_sl, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_ps, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_sc, static_cast<size_t>(kMaxCtx) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_idx, static_cast<size_t>(kTopK) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_sp, static_cast<size_t>(kSp) * kQl * 258ULL * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_ao, h_qm.size() * sizeof(float)) == cudaSuccess;
    if (ok) {
      const int32_t sl_v = kSlot;
      ok = cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_qm, h_qm.data(), h_qm.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(d_ik, 0, pool_toks * kIdxD * sizeof(__half)) == cudaSuccess &&
           cudaMemset(d_km, 0, pool_toks * 256ULL * sizeof(__half)) == cudaSuccess &&
           cudaMemset(d_vm, 0, pool_toks * 256ULL * sizeof(__half)) == cudaSuccess &&
           cudaMemcpy(d_ik + active_base * kIdxD, h_ik_slot.data(), h_ik_slot.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_km + active_base * 256ULL, h_km_slot.data(), h_km_slot.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_vm + active_base * 256ULL, h_vm_slot.data(), h_vm_slot.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_sl, &sl_v, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    double max_err = 0.0;
    int bad = 0;
    auto verify_step = [&](int32_t cur_pos) {
      std::vector<int32_t> got_idx(kTopK);
      std::vector<float> got_ao(h_qm.size());
      if (cudaMemcpy(got_idx.data(), d_idx, got_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(got_ao.data(), d_ao, got_ao.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        ok = false;
        return;
      }
      const int kv_len = cur_pos + 1;
      for (int j = 0; j < kTopK; ++j) {
        if (got_idx[static_cast<size_t>(j)] < 0 || got_idx[static_cast<size_t>(j)] >= kv_len) ++bad;
      }
      for (int qh = 0; qh < kQl; ++qh) {
        const float* qp = h_qm.data() + static_cast<size_t>(qh) * 256ULL;
        std::vector<double> sc(kTopK, 0.0);
        double mx = -1e300;
        for (int j = 0; j < kTopK; ++j) {
          const int p = got_idx[static_cast<size_t>(j)];
          if (p < 0 || p >= kv_len) continue;
          double dot = 0.0;
          for (int d = 0; d < 256; ++d) {
            dot += static_cast<double>(qp[d]) *
                   static_cast<double>(f16_bits_to_f32(h_km_slot[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
          }
          sc[static_cast<size_t>(j)] = dot * 0.0625;
          if (sc[static_cast<size_t>(j)] > mx) mx = sc[static_cast<size_t>(j)];
        }
        double sum_w = 0.0;
        std::vector<double> w(kTopK, 0.0);
        for (int j = 0; j < kTopK; ++j) {
          w[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
          sum_w += w[static_cast<size_t>(j)];
        }
        for (int d = 0; d < 256; ++d) {
          double ref = 0.0;
          for (int j = 0; j < kTopK; ++j) {
            const int p = got_idx[static_cast<size_t>(j)];
            if (p < 0 || p >= kv_len) continue;
            ref += w[static_cast<size_t>(j)] *
                   static_cast<double>(f16_bits_to_f32(h_vm_slot[static_cast<size_t>(p) * 256ULL + static_cast<size_t>(d)]));
          }
          ref /= sum_w;
          const float gv = got_ao[static_cast<size_t>(qh) * 256ULL + static_cast<size_t>(d)];
          if (!std::isfinite(gv)) ++bad;
          else max_err = std::max(max_err, std::abs(static_cast<double>(gv) - ref));
        }
      }
    };
    // 1. Eager run from 0xEF-poisoned d_idx at pos=4088.
    if (ok) {
      const int32_t p0 = 4088;
      ok = cudaMemcpy(d_ps, &p0, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(d_idx, 0xEF, static_cast<size_t>(kTopK) * sizeof(int32_t)) == cudaSuccess;
      if (ok) {
        kern::launch_m5_dsa_topk(d_qi, d_wi, d_ik, d_sl, d_ps, 1, kMaxCtx, kKvL, kL, kIdxH, kIdxD, kTopK, false,
                                 d_sc, d_idx, st);
        kern::launch_m5_mqa_decode(d_qm, d_km, d_vm, nullptr, nullptr, d_sl, d_ps, d_idx, kTopK,
                                   1, kQl, kMaxCtx, kKvL, kL, kTopK, KvMode::F16, d_sp, d_ao, st, kSp);
        ok = (cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess);
      }
      if (ok) verify_step(p0);
    }
    // 2. Capture & replay 4 advancing sparse decode steps (pos=4092..4095) from re-poisoned d_idx!
    if (ok) {
      ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      if (ok) {
        kern::launch_m5_dsa_topk(d_qi, d_wi, d_ik, d_sl, d_ps, 1, kMaxCtx, kKvL, kL, kIdxH, kIdxD, kTopK, false,
                                 d_sc, d_idx, st);
        kern::launch_m5_mqa_decode(d_qm, d_km, d_vm, nullptr, nullptr, d_sl, d_ps, d_idx, kTopK,
                                   1, kQl, kMaxCtx, kKvL, kL, kTopK, KvMode::F16, d_sp, d_ao, st, kSp);
        ok = (cudaStreamEndCapture(st, &gr) == cudaSuccess &&
              cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess);
      }
      for (int32_t cur_pos = 4092; ok && cur_pos <= 4095; ++cur_pos) {
        ok = cudaMemcpyAsync(d_ps, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess &&
             cudaMemsetAsync(d_idx, 0xEF, static_cast<size_t>(kTopK) * sizeof(int32_t), st) == cudaSuccess &&
             cudaGraphLaunch(gx, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
        if (ok) verify_step(cur_pos);
      }
    }
    report(ok && bad == 0 && max_err < 3e-3, name, max_err, bad);
    free_dec();
  }

  // Subtest 9 (Wave 6A Rank #5): Tail-guarded LL16-BF16 RowBar D=5632 C=11 R=4 (86 uint4 pkts/CTA, 4 zero-padded tail lanes)!
  {
    const char* name = "WideResDual   D=5632 C=11 R=4 TailLL16";
    constexpr int D = 5632, C = 11, R = 4, sid = 6;
    constexpr int elems_cta = D / C;  // 512
    constexpr size_t pkts_cta = (static_cast<size_t>(elems_cta) + 5ULL) / 6ULL;  // 86
    const size_t n_ar = static_cast<size_t>(R) * static_cast<size_t>(D);
    const size_t n_st = static_cast<size_t>(R) * 3ULL * static_cast<size_t>(D);
    std::vector<float> h_ar(n_ar), h_st(n_st), h_nwa(static_cast<size_t>(D)), h_nwb(static_cast<size_t>(D));
    for (float& v : h_ar) v = dist_x(rng);
    for (float& v : h_st) v = dist_x(rng);
    for (float& v : h_nwa) v = dist_w(rng);
    for (float& v : h_nwb) v = dist_w(rng);

    std::vector<std::vector<float>> peers_f(kWorld);
    peers_f[0] = h_ar;
    for (int pr = 1; pr < kWorld; ++pr) {
      peers_f[pr].resize(n_ar);
      for (size_t i = 0; i < n_ar; ++i) peers_f[pr][i] = dist_x(rng);
    }
    std::vector<double> ref_sum(n_ar, 0.0);
    for (size_t i = 0; i < n_ar; ++i) {
      double s = 0.0;
      for (int pr = 0; pr < kWorld; ++pr) {
        s += static_cast<double>(kcheck_bf16_to_f32(kcheck_f32_to_bf16_rn(peers_f[pr][i])));
      }
      ref_sum[i] = s;
    }

    const uint32_t seq = (kEpoch << 8) | static_cast<uint32_t>(sid & 0xFF);
    const int slot = sid & 3;
    const size_t stride_u4 = kLl8Stride >> 1;
    const size_t half_u4 = stride_u4 >> 1;
    const size_t slot_base_u4 = static_cast<size_t>(slot) * static_cast<size_t>(kWorld) * stride_u4;
    const size_t tot_pkts = static_cast<size_t>(R) * static_cast<size_t>(C) * pkts_cta;
    const uint16_t seq16 = kcheck_ll16_seq16(seq);
    const unsigned long long seq16_hi = static_cast<unsigned long long>(seq16) << 48;
    bool ok_io = true;
    std::vector<uint4> h_pkts(tot_pkts);
    for (int pr = 1; pr < kWorld && ok_io; ++pr) {
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          const size_t ebase = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(c * elems_cta);
          const size_t pbase = (static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)) * pkts_cta;
          for (size_t p = 0; p < pkts_cta; ++p) {
            auto load_e = [&](int k) -> float {
              const int loc = static_cast<int>(p * 6ULL) + k;
              return (loc < elems_cta) ? peers_f[pr][ebase + static_cast<size_t>(loc)] : 0.0f;
            };
            const uint32_t q01 = kcheck_f32x2_to_bf16x2(load_e(0), load_e(1));
            const uint32_t q23 = kcheck_f32x2_to_bf16x2(load_e(2), load_e(3));
            const uint32_t q45 = kcheck_f32x2_to_bf16x2(load_e(4), load_e(5));
            const unsigned long long lo = static_cast<unsigned long long>(q01) |
                                          (static_cast<unsigned long long>(q23 & 0xFFFFu) << 32) | seq16_hi;
            const unsigned long long hi = static_cast<unsigned long long>(q23 >> 16) |
                                          (static_cast<unsigned long long>(q45) << 16) | seq16_hi;
            h_pkts[pbase + p] = make_uint4(static_cast<unsigned int>(lo & 0xFFFFFFFFULL),
                                           static_cast<unsigned int>(lo >> 32),
                                           static_cast<unsigned int>(hi & 0xFFFFFFFFULL),
                                           static_cast<unsigned int>(hi >> 32));
          }
        }
      }
      uint4* dst_u4 = reinterpret_cast<uint4*>(d_ring_self) + slot_base_u4 +
                      static_cast<size_t>(pr) * stride_u4 + half_u4;
      ok_io = (cudaMemcpy(dst_u4, h_pkts.data(), tot_pkts * sizeof(uint4), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    const float ret0 = 0.85f, ret1 = 0.90f, ret2 = 0.95f;
    const float wr0 = 0.45f, wr1 = -0.35f, wr2 = 0.25f;
    const float r0a = 0.60f, r1a = 0.30f, r2a = -0.10f;
    const float r0b = -0.20f, r1b = 0.50f, r2b = 0.70f;
    ok_io = ok_io &&
            cudaMemcpy(d_ar, h_ar.data(), n_ar * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_streams, h_st.data(), n_st * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_nwa, h_nwa.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_nwb, h_nwb.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemset(d_out_a, 0xCD, n_ar * sizeof(float)) == cudaSuccess &&
            cudaMemset(d_out_b, 0xCD, n_ar * sizeof(float)) == cudaSuccess;
    if (ok_io) {
      kern::launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
          peers, /*rank=*/0, kWorld, /*use_ll16=*/true, d_epoch, sid, kLl8Stride, d_row_bars, C,
          d_ar, d_streams, ret0, ret1, ret2, wr0, wr1, wr2,
          r0a, r1a, r2a, d_nwa, d_out_a,
          r0b, r1b, r2b, d_nwb, d_out_b, kEps, R, D, nullptr);
      ok_io = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok_io) {
      report(false, name, 1.0, 1);
    } else {
      std::vector<float> got_st(n_st), got_a(n_ar), got_b(n_ar);
      ok_io = cudaMemcpy(got_st.data(), d_streams, n_st * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(got_a.data(), d_out_a, n_ar * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(got_b.data(), d_out_b, n_ar * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
      std::vector<double> ref_st(n_st), ref_a(n_ar), ref_b(n_ar);
      for (int r = 0; r < R; ++r) {
        double ss_a = 0.0, ss_b = 0.0;
        std::vector<double> va_row(static_cast<size_t>(D)), vb_row(static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
          const size_t sb = static_cast<size_t>(r) * 3ULL * static_cast<size_t>(D);
          const double u = ref_sum[idx];
          const double a = static_cast<double>(ret0) * static_cast<double>(h_st[sb + static_cast<size_t>(d)]) +
                           static_cast<double>(wr0) * u;
          const double b = static_cast<double>(ret1) * static_cast<double>(h_st[sb + static_cast<size_t>(D + d)]) +
                           static_cast<double>(wr1) * u;
          const double c = static_cast<double>(ret2) * static_cast<double>(h_st[sb + static_cast<size_t>(2 * D + d)]) +
                           static_cast<double>(wr2) * u;
          ref_st[sb + static_cast<size_t>(d)] = a;
          ref_st[sb + static_cast<size_t>(D + d)] = b;
          ref_st[sb + static_cast<size_t>(2 * D + d)] = c;
          const double va = static_cast<double>(r0a) * a + static_cast<double>(r1a) * b + static_cast<double>(r2a) * c;
          const double vb = static_cast<double>(r0b) * a + static_cast<double>(r1b) * b + static_cast<double>(r2b) * c;
          va_row[static_cast<size_t>(d)] = va;
          vb_row[static_cast<size_t>(d)] = vb;
          ss_a += va * va;
          ss_b += vb * vb;
        }
        const double inv_a = 1.0 / std::sqrt(ss_a / static_cast<double>(D) + static_cast<double>(kEps));
        const double inv_b = 1.0 / std::sqrt(ss_b / static_cast<double>(D) + static_cast<double>(kEps));
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d);
          ref_a[idx] = va_row[static_cast<size_t>(d)] * inv_a * static_cast<double>(h_nwa[static_cast<size_t>(d)]);
          ref_b[idx] = vb_row[static_cast<size_t>(d)] * inv_b * static_cast<double>(h_nwb[static_cast<size_t>(d)]);
        }
      }
      int nf_st = 0, nf_a = 0, nf_b = 0;
      double mx = kcheck_max_rel_err(got_st, ref_st, nf_st);
      mx = std::max(mx, kcheck_max_rel_err(got_a, ref_a, nf_a));
      mx = std::max(mx, kcheck_max_rel_err(got_b, ref_b, nf_b));
      const int nf = nf_st + nf_a + nf_b;
      report(ok_io && nf == 0 && mx < 1e-4, name, mx, nf);
    }
  }

  // Subtest 10 (Wave 6A Rank #6): Fused GDP conv_verify+dvsplit+commit_all vs reference conv_verify+chain_fused!
  {
    const char* name = "GdpConvChainFused H=8 R=4 vs Ref (bit-exact)";
    constexpr int H_l = 8, conv_C = H_l * 704, n_gdp = 2, gdp_l = 1, max_ch = 4, R = 4, n_acc = 3;
    const size_t S_elems = static_cast<size_t>(n_gdp) * H_l * 64ULL * 128ULL;
    const size_t C_elems = static_cast<size_t>(n_gdp) * 3ULL * conv_C;
    std::vector<float> h_qkv(static_cast<size_t>(R) * conv_C), h_cw(static_cast<size_t>(conv_C) * 4ULL);
    std::vector<float> h_z(static_cast<size_t>(R) * H_l * 64ULL), h_a(static_cast<size_t>(R) * H_l);
    std::vector<float> h_b(static_cast<size_t>(R) * H_l * 3ULL), h_sa(H_l), h_dtb(H_l), h_sn(H_l * 64ULL);
    std::vector<float> h_S0(S_elems), h_C0(C_elems);
    for (float& v : h_qkv) v = dist_x(rng);
    for (float& v : h_cw) v = dist_x(rng) * 0.25f;
    for (float& v : h_z) v = dist_x(rng);
    for (float& v : h_a) v = dist_x(rng);
    for (float& v : h_b) v = dist_x(rng);
    for (float& v : h_sa) v = -0.5f;
    for (float& v : h_dtb) v = -1.0f;
    for (float& v : h_sn) v = dist_w(rng);
    for (float& v : h_S0) v = dist_x(rng) * 0.1f;
    for (float& v : h_C0) v = dist_x(rng);

    float *dq = nullptr, *dcw = nullptr, *dz = nullptr, *da = nullptr, *db = nullptr;
    float *dsa = nullptr, *ddtb = nullptr, *dsn = nullptr;
    float *dS_ref = nullptr, *dSv_ref = nullptr, *dC_ref = nullptr, *dCv_ref = nullptr, *dq_conv = nullptr, *du_ref = nullptr;
    float *dS_fus = nullptr, *dSv_fus = nullptr, *dC_fus = nullptr, *dqv_fus = nullptr, *du_fus = nullptr;
    int32_t *d_cs = nullptr, *d_co = nullptr, *d_cl = nullptr;
    kern::M5GdpNormBar* d_bar = nullptr;
    auto free_gdp = [&]() {
      auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      f(dq); f(dcw); f(dz); f(da); f(db); f(dsa); f(ddtb); f(dsn);
      f(dS_ref); f(dSv_ref); f(dC_ref); f(dCv_ref); f(dq_conv); f(du_ref);
      f(dS_fus); f(dSv_fus); f(dC_fus); f(dqv_fus); f(du_fus);
      f(d_cs); f(d_co); f(d_cl); f(d_bar);
    };
    bool ok = cudaMalloc(&dq, h_qkv.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dcw, h_cw.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dz, h_z.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&da, h_a.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&db, h_b.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dsa, h_sa.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&ddtb, h_dtb.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dsn, h_sn.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dS_ref, S_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dSv_ref, static_cast<size_t>(max_ch) * S_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dC_ref, C_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dCv_ref, static_cast<size_t>(max_ch) * C_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dq_conv, h_qkv.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&du_ref, h_z.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dS_fus, S_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dSv_fus, static_cast<size_t>(max_ch) * S_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dC_fus, C_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dqv_fus, static_cast<size_t>(max_ch) * n_gdp * conv_C * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&du_fus, h_z.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_cs, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_co, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_cl, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_bar, static_cast<size_t>(R * H_l) * sizeof(kern::M5GdpNormBar)) == cudaSuccess;
    const int32_t cs0 = 0, co0 = 0, cl0 = R;
    if (ok) {
      ok = cudaMemcpy(dq, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dcw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dz, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(da, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(db, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dsa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(ddtb, h_dtb.data(), h_dtb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dsn, h_sn.data(), h_sn.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dS_ref, h_S0.data(), S_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dS_fus, h_S0.data(), S_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dC_ref, h_C0.data(), C_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(dC_fus, h_C0.data(), C_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_cs, &cs0, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_co, &co0, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d_cl, &cl0, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemset(d_bar, 0, static_cast<size_t>(R * H_l) * sizeof(kern::M5GdpNormBar)) == cudaSuccess;
    }
    double max_err = 0.0;
    int bad = 0;
    if (ok) {
      // Run reference verify + commit for both layers (gdp_l = 0 and 1)
      for (int gl = 0; gl < n_gdp; ++gl) {
        kern::launch_m5_gdp_conv_verify(dq, dcw, dC_ref, dCv_ref, d_cs, d_co, d_cl, 1, max_ch, n_gdp, gl, conv_C, dq_conv, nullptr);
        kern::launch_m5_gdp_chain_fused(dq_conv, dz, da, db, dsa, ddtb, dsn, kEps, 0.0f, H_l,
                                        dS_ref, dSv_ref, d_cs, d_co, d_cl, 1, max_ch, n_gdp, gl, false, du_ref, nullptr, R, d_bar);
        kern::launch_m5_gdp_conv_chain_fused(dq, dcw, dC_fus, dqv_fus, dz, da, db, dsa, ddtb, dsn, kEps, 0.0f, H_l,
                                             dS_fus, dSv_fus, d_cs, d_co, d_cl, 1, max_ch, n_gdp, gl, false, du_fus, nullptr, R, d_bar);
      }
      // Commit n_acc = 3: reference D2D from dCv_ref[n_acc-1] vs fused launch_m5_gdp_conv_commit_all!
      ok = cudaMemcpy(dC_ref, dCv_ref + static_cast<size_t>(n_acc - 1) * C_elems, C_elems * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess;
      kern::launch_m5_gdp_conv_commit_all(dC_fus, dqv_fus, 0, 0, n_acc, n_gdp, conv_C, nullptr);
      ok = ok && (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
      if (ok) {
        std::vector<float> gu_ref(h_z.size()), gu_fus(h_z.size()), gC_ref(C_elems), gC_fus(C_elems);
        ok = cudaMemcpy(gu_ref.data(), du_ref, h_z.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gu_fus.data(), du_fus, h_z.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gC_ref.data(), dC_ref, C_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gC_fus.data(), dC_fus, C_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (size_t i = 0; i < gu_ref.size(); ++i) {
          const double e = std::abs(static_cast<double>(gu_ref[i]) - static_cast<double>(gu_fus[i]));
          if (!std::isfinite(gu_fus[i])) ++bad;
          else max_err = std::max(max_err, e);
        }
        for (size_t i = 0; i < C_elems; ++i) {
          if (std::memcmp(&gC_ref[i], &gC_fus[i], sizeof(float)) != 0) ++bad;
        }
      }
    }
    (void)gdp_l;
    report(ok && bad == 0 && max_err < 1e-5, name, max_err, bad);
    free_gdp();
  }

  // Subtest 11 (Wave 6A/6A.1): Default Planar Q8S FP32 + Opt-In Hi+Lo dp4a + Vectorized uint2 0-I2F Q4S GEMV & LM Head!
  {
    const char* name = "PlanarQ8S FP32/HiLo & uint2 Q4S K=768";
    constexpr int R = 4, M = 128, K = 768;  // K=768 exercises BOTH 512-elem uint2 main loop AND 256-elem Q4S tail!
    const size_t q8s_row_b = static_cast<size_t>(K) + static_cast<size_t>(K / 32) * 2ULL;
    const size_t q4s_row_b = static_cast<size_t>(K / 2) + static_cast<size_t>(K / 32) * 2ULL;
    std::vector<uint8_t> h_w(static_cast<size_t>(M) * q8s_row_b, 0u);
    std::vector<float> h_x(static_cast<size_t>(R) * K);
    for (float& v : h_x) v = dist_x(rng);
    for (int m = 0; m < M; ++m) {
      int8_t* qs = reinterpret_cast<int8_t*>(h_w.data() + static_cast<size_t>(m) * q8s_row_b);
      __half* ds = reinterpret_cast<__half*>(h_w.data() + static_cast<size_t>(m) * q8s_row_b + K);
      for (int b = 0; b < K / 32; ++b) {
        ds[b] = __float2half(0.01f + 0.005f * static_cast<float>((m + b) & 7));
        for (int j = 0; j < 32; ++j) {
          qs[b * 32 + j] = static_cast<int8_t>(((m * 17 + b * 31 + j * 13) % 201) - 100);
        }
      }
    }
    uint8_t *dw8 = nullptr, *dw4 = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_fast = nullptr, *dy_hilo = nullptr, *dy_q4 = nullptr;
    float *d_bv = nullptr, *d_mv1 = nullptr, *d_mv4 = nullptr;
    int32_t *d_bi = nullptr, *d_mi1 = nullptr, *d_mi4 = nullptr;
    void* dq8x = nullptr;
    auto free_q = [&]() {
      auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      f(dw8); f(dw4); f(dx); f(dy_ref); f(dy_fast); f(dy_hilo); f(dy_q4);
      f(d_bv); f(d_mv1); f(d_mv4); f(d_bi); f(d_mi1); f(d_mi4); f(dq8x);
    };
    bool ok = cudaMalloc(&dw8, h_w.size()) == cudaSuccess &&
              cudaMalloc(&dw4, static_cast<size_t>(M) * q4s_row_b) == cudaSuccess &&
              cudaMalloc(&dx, h_x.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_ref, static_cast<size_t>(R * M) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_fast, static_cast<size_t>(R * M) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_hilo, static_cast<size_t>(R * M) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_q4, static_cast<size_t>(R * M) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_bv, static_cast<size_t>(R) * 1024ULL * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_bi, static_cast<size_t>(R) * 1024ULL * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_mv1, sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_mi1, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_mv4, static_cast<size_t>(R) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_mi4, static_cast<size_t>(R) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&dq8x, static_cast<size_t>(R) * (K / 32) * 80ULL) == cudaSuccess &&
              cudaMemcpy(dw8, h_w.data(), h_w.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    double fast_l2_rel = 0.0;
    double fast_r2_l2_rel = 0.0;
    double l2_rel = 0.0;
    double max_rms_rel = 0.0;
    double mx = 0.0;
    double q4_exact_rel = 0.0;
    int nf = 0;
    if (ok) {
      // 1) Exact KS=1 FP32 Q8S ref; 2) Default fast Planar Q8S (R=4 HMMA.884 auto-dispatch + R=2 FP32 GEMV); 3) Opt-in 15-bit Hi+Lo dp4a.
      kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_ref, R, M, K, K, M, false, true, true, nullptr, nullptr, false);
      kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_fast, R, M, K, K, M, false, false, false, dq8x, nullptr, false);
      kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_hilo, R, M, K, K, M, false, false, false, dq8x, nullptr, true);
      // 4) Q4S quant + uint2 0-I2F GEMV + Q4S fused LM head argmax at R=1 (drafter hot path) and R=4!
      kern::launch_m5_quant_q8s_to_q4s(dw8, dw4, M, K, nullptr);
      kern::launch_m5_linear(nullptr, kern::kM5TypeQ4S, dw4, dx, dy_q4, R, M, K, K, M, false, false, false, nullptr, nullptr, false);
      const bool lm1_ok = kern::launch_m5_lm_head_q4s_argmax(dw4, dx, 1, M, 1000, K, d_bv, d_bi, d_mv1, d_mi1, nullptr);
      const bool lm4_ok = kern::launch_m5_lm_head_q4s_argmax(dw4, dx, R, M, 1000, K, d_bv, d_bi, d_mv4, d_mi4, nullptr);
      ok = lm1_ok && lm4_ok && (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
      if (ok) {
        std::vector<float> gr(R * M), gf(R * M), gf2(2 * M), gh(R * M), g4(R * M);
        std::vector<uint8_t> h_w4(static_cast<size_t>(M) * q4s_row_b);
        float mv1 = 0.0f, mv4[R] = {};
        int32_t mi1 = -1, mi4[R] = {};
        ok = cudaMemcpy(gr.data(), dy_ref, gr.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gf.data(), dy_fast, gf.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gh.data(), dy_hilo, gh.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(g4.data(), dy_q4, g4.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(h_w4.data(), dw4, h_w4.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&mv1, d_mv1, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&mi1, d_mi1, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(mv4, d_mv4, sizeof(mv4), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(mi4, d_mi4, sizeof(mi4), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
          // Also check R=2 FP32 fast Planar Q8S path (below HMMA R>=3 threshold -> FP32 < 1e-5!).
          kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_fast, 2, M, K, K, M, false, false, false, dq8x, nullptr, false);
          ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(gf2.data(), dy_fast, gf2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        std::vector<double> rd(gr.begin(), gr.end());
        mx = kcheck_max_rel_err(gh, rd, nf);
        double ref_sq = 0.0, ref2_sq = 0.0, diff_fast_sq = 0.0, diff_fast2_sq = 0.0, diff_hilo_sq = 0.0, diff_q4_sq = 0.0, max_abs_hilo = 0.0;
        int nf4 = 0;
        for (size_t i = 0; i < rd.size(); ++i) {
          const double r = rd[i];
          ref_sq += r * r;
          if (i < gf2.size()) {
            ref2_sq += r * r;
            if (!std::isfinite(gf2[i])) {
              ++nf4;
            } else {
              const double df2 = static_cast<double>(gf2[i]) - r;
              diff_fast2_sq += df2 * df2;
            }
          }
          if (!std::isfinite(gf[i])) {
            ++nf4;
          } else {
            const double df = static_cast<double>(gf[i]) - r;
            diff_fast_sq += df * df;
          }
          if (std::isfinite(gh[i])) {
            const double d = std::abs(static_cast<double>(gh[i]) - r);
            diff_hilo_sq += d * d;
            if (d > max_abs_hilo) max_abs_hilo = d;
          }
          if (!std::isfinite(g4[i])) {
            ++nf4;
          } else {
            const double d4 = static_cast<double>(g4[i]) - r;
            diff_q4_sq += d4 * d4;
          }
        }
        // Verify GPU uint2 0-I2F Q4S GEMV + Q4S LM-head argmax match exact host-dequantized Q4S to < 1e-5!
        double q4_ref_sq = 0.0, q4_err_sq = 0.0;
        bool q4_am_ok = true;
        for (int r_i = 0; r_i < R; ++r_i) {
          float best_v = -1e30f;
          int32_t best_m = -1;
          for (int m_i = 0; m_i < M; ++m_i) {
            const uint8_t* w4r = h_w4.data() + static_cast<size_t>(m_i) * q4s_row_b;
            const __half* d4s = reinterpret_cast<const __half*>(w4r + (K / 2));
            double acc = 0.0;
            for (int b = 0; b < K / 32; ++b) {
              const double sd = static_cast<double>(__half2float(d4s[b]));
              double bdot = 0.0;
              for (int j = 0; j < 16; ++j) {
                const uint8_t pk = w4r[b * 16 + j];
                const double w_lo = static_cast<double>(static_cast<int>(pk & 0x0Fu) - 8);
                const double w_hi = static_cast<double>(static_cast<int>((pk >> 4) & 0x0Fu) - 8);
                bdot += w_lo * static_cast<double>(h_x[static_cast<size_t>(r_i) * K + b * 32 + j * 2]);
                bdot += w_hi * static_cast<double>(h_x[static_cast<size_t>(r_i) * K + b * 32 + j * 2 + 1]);
              }
              acc += sd * bdot;
            }
            const float gv = g4[static_cast<size_t>(r_i) * M + m_i];
            q4_ref_sq += acc * acc;
            const double e = static_cast<double>(gv) - acc;
            q4_err_sq += e * e;
            if (best_m < 0 || gv > best_v) {
              best_v = gv;
              best_m = m_i;
            }
          }
          // R=4 Q4S LM head uses Volta FP16 HMMA.884 Tensor Cores -> allow FP16 rounding tolerance (2e-3) while requiring exact argmax!
          if (mi4[r_i] != 1000 + best_m || std::abs(mv4[r_i] - best_v) > 2e-3f * std::max(1.0f, std::abs(best_v))) {
            q4_am_ok = false;
          }
          if (r_i == 0 && (mi1 != 1000 + best_m || std::abs(mv1 - best_v) > 1e-4f * std::max(1.0f, std::abs(best_v)))) {
            q4_am_ok = false;
          }
        }
        nf += nf4;
        const double ref_l2 = std::sqrt(std::max(1e-12, ref_sq));
        const double ref_rms = std::sqrt(std::max(1e-12, ref_sq / static_cast<double>(rd.size())));
        fast_l2_rel = std::sqrt(diff_fast_sq) / ref_l2;
        fast_r2_l2_rel = std::sqrt(diff_fast2_sq) / std::sqrt(std::max(1e-12, ref2_sq));
        l2_rel = std::sqrt(diff_hilo_sq) / ref_l2;
        max_rms_rel = max_abs_hilo / ref_rms;
        const double q4_l2_rel = std::sqrt(diff_q4_sq) / ref_l2;
        q4_exact_rel = std::sqrt(q4_err_sq) / std::sqrt(std::max(1e-12, q4_ref_sq));
        if (!q4_am_ok || q4_l2_rel > 0.15 || q4_exact_rel > 1e-5 || fast_l2_rel > 5e-4 || fast_r2_l2_rel > 1e-5) ok = false;
        std::printf("  [info] m5-rowbar %-46s fast_r4=%.3e fast_r2=%.3e hilo_l2=%.3e q4_exact=%.3e q4_l2=%.3e mx=%.3e q4_am=%d\n",
                    name, fast_l2_rel, fast_r2_l2_rel, l2_rel, q4_exact_rel, q4_l2_rel, mx, q4_am_ok ? 1 : 0);
      }
    }
    report(ok && nf == 0 && fast_l2_rel < 5e-4 && fast_r2_l2_rel < 1e-5 && l2_rel < 3e-5 && max_rms_rel < 1e-4 && q4_exact_rel < 1e-5,
           name, std::max(max_rms_rel, q4_exact_rel), nf);
    free_q();
  }

  // Subtest 12 (Wave 6C-1 Pillar 1): Volta sm_70 HMMA.884 Tensor Core Q8S GEMM across R in {4, 6, 8},
  // Split-K KS in {1, 2, 4, 8}, M5SplitOut4, add_to_y=true, and extreme outlier activations (1e4 / 1e-4 / zero chunk)!
  {
    const char* name = "HMMA.884 Q8S R=4,6,8 + SplitOut4 + Outliers";
    constexpr int kMaxR = 8;
    constexpr int M = 384;
    constexpr int K = 1536;  // 12 tiles of 128 elems
    const size_t q8s_row_b = static_cast<size_t>(K) + static_cast<size_t>(K / 32) * 2ULL;
    std::vector<uint8_t> h_w(static_cast<size_t>(M) * q8s_row_b, 0u);
    std::vector<float> h_x(static_cast<size_t>(kMaxR) * K, 0.0f);
    for (int r_i = 0; r_i < kMaxR; ++r_i) {
      // Row 5 = extreme large outlier (1e4), Row 6 = tiny subnormal-risk (1e-4), Row 7 = zero middle tile!
      const float r_scale = (r_i == 5) ? 1.0e4f : ((r_i == 6) ? 1.0e-4f : 1.0f);
      for (int c = 0; c < K; ++c) {
        if (r_i == 7 && c >= 256 && c < 384) {
          h_x[static_cast<size_t>(r_i) * K + c] = 0.0f;
        } else {
          h_x[static_cast<size_t>(r_i) * K + c] = dist_x(rng) * r_scale;
        }
      }
    }
    for (int m = 0; m < M; ++m) {
      int8_t* qs = reinterpret_cast<int8_t*>(h_w.data() + static_cast<size_t>(m) * q8s_row_b);
      __half* ds = reinterpret_cast<__half*>(h_w.data() + static_cast<size_t>(m) * q8s_row_b + K);
      for (int b = 0; b < K / 32; ++b) {
        ds[b] = __float2half(0.004f + 0.003f * static_cast<float>((m + b) & 7));
        for (int j = 0; j < 32; ++j) {
          qs[b * 32 + j] = static_cast<int8_t>(((m * 23 + b * 19 + j * 11) % 201) - 100);
        }
      }
    }
    uint8_t* dw8 = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_hm = nullptr, *dy_s0 = nullptr, *dy_s1 = nullptr;
    auto free_h = [&]() {
      auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      f(dw8); f(dx); f(dy_ref); f(dy_hm); f(dy_s0); f(dy_s1);
    };
    constexpr int M0 = 224, LD0 = 256, LD1 = 192;
    bool ok = cudaMalloc(&dw8, h_w.size()) == cudaSuccess &&
              cudaMalloc(&dx, h_x.size() * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_ref, static_cast<size_t>(kMaxR) * M * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_hm, static_cast<size_t>(kMaxR) * M * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_s0, static_cast<size_t>(kMaxR) * LD0 * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dy_s1, static_cast<size_t>(kMaxR) * LD1 * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(dw8, h_w.data(), h_w.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    double worst_l2 = 0.0;
    double worst_rms = 0.0;
    int nf = 0;
    if (ok) {
      const int test_rs[3] = {4, 6, 8};
      const int test_ks[4] = {1, 2, 4, 8};
      std::vector<float> h_ref(static_cast<size_t>(kMaxR) * M);
      std::vector<float> h_hm(static_cast<size_t>(kMaxR) * M);
      for (int ri = 0; ri < 3 && ok; ++ri) {
        const int R = test_rs[ri];
        kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_ref, R, M, K, K, M, false, true, true, nullptr, nullptr, false);
        ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
              cudaMemcpy(h_ref.data(), dy_ref, static_cast<size_t>(R * M) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int ki = 0; ki < 4 && ok; ++ki) {
          const int ks = test_ks[ki];
          const bool test_add = (ri == 1 && ki == 2);
          if (test_add) {
            std::vector<float> bias(static_cast<size_t>(R * M), 1.5f);
            ok = cudaMemcpy(dy_hm, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
          }
          kern::M5SplitOut4 o1{};
          o1.y[0] = dy_hm; o1.ld[0] = M; o1.end_m[0] = M;
          kern::launch_m5_gemm_q8s_hmma_direct(dw8, dx, o1, R, M, K, K, test_add, ks, nullptr);
          ok = ok && (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                      cudaMemcpy(h_hm.data(), dy_hm, static_cast<size_t>(R * M) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
          if (!ok) break;
          // Check per-row L2 & RMS so tiny 1e-4 row 6 and huge 1e4 row 5 are each validated at their own scale!
          for (int r_i = 0; r_i < R; ++r_i) {
            double r_sq = 0.0, d_sq = 0.0, mx_a = 0.0;
            for (int m_i = 0; m_i < M; ++m_i) {
              const size_t idx = static_cast<size_t>(r_i) * M + m_i;
              const double ref_v = static_cast<double>(h_ref[idx]) + (test_add ? 1.5 : 0.0);
              const float gv = h_hm[idx];
              r_sq += ref_v * ref_v;
              if (!std::isfinite(gv)) {
                ++nf;
              } else {
                const double e = std::abs(static_cast<double>(gv) - ref_v);
                d_sq += e * e;
                if (e > mx_a) mx_a = e;
              }
            }
            const double rl2 = std::sqrt(std::max(1e-30, r_sq));
            const double rrms = std::sqrt(std::max(1e-30, r_sq / static_cast<double>(M)));
            worst_l2 = std::max(worst_l2, std::sqrt(d_sq) / rl2);
            worst_rms = std::max(worst_rms, mx_a / rrms);
          }
        }
      }
      // Verify M5SplitOut4 multi-output scatter at R=6, KS=8!
      if (ok) {
        constexpr int R = 6;
        kern::launch_m5_linear(nullptr, kern::kM5TypeQ8S, dw8, dx, dy_ref, R, M, K, K, M, false, true, true, nullptr, nullptr, false);
        kern::M5SplitOut4 o2{};
        o2.y[0] = dy_s0; o2.ld[0] = LD0; o2.end_m[0] = M0;
        o2.y[1] = dy_s1; o2.ld[1] = LD1; o2.end_m[1] = M;
        kern::launch_m5_gemm_q8s_hmma_direct(dw8, dx, o2, R, M, K, K, false, 8, nullptr);
        std::vector<float> s0(static_cast<size_t>(R) * LD0), s1(static_cast<size_t>(R) * LD1);
        ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
              cudaMemcpy(h_ref.data(), dy_ref, static_cast<size_t>(R * M) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(s0.data(), dy_s0, s0.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(s1.data(), dy_s1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r_i = 0; r_i < R && ok; ++r_i) {
          double r_sq = 0.0, d_sq = 0.0;
          for (int m_i = 0; m_i < M; ++m_i) {
            const double ref_v = static_cast<double>(h_ref[static_cast<size_t>(r_i) * M + m_i]);
            const float gv = (m_i < M0) ? s0[static_cast<size_t>(r_i) * LD0 + m_i]
                                        : s1[static_cast<size_t>(r_i) * LD1 + (m_i - M0)];
            r_sq += ref_v * ref_v;
            if (!std::isfinite(gv)) ++nf;
            else {
              const double e = static_cast<double>(gv) - ref_v;
              d_sq += e * e;
            }
          }
          worst_l2 = std::max(worst_l2, std::sqrt(d_sq) / std::sqrt(std::max(1e-30, r_sq)));
        }
      }
      std::printf("  [info] m5-rowbar %-46s worst_l2=%.3e worst_rms=%.3e nonfin=%d\n",
                  name, worst_l2, worst_rms, nf);
    }
    report(ok && nf == 0 && worst_l2 < 5e-4 && worst_rms < 2e-3, name, worst_l2, nf);
    free_h();
  }

  // Subtest 13 (Wave 6C-2): Neuron-Major VTQ_NM W_dn fused ReLU^2 50% zero-skip sparse kernel + cuBLAS NM Down!
  // Verifies VTQ_T3, VTQ_T3P5, VTQ_T4 across D_lat in {1536, 768}, ragged ff_g in {4096, 2048, 4096, 0 (dead)},
  // cnt in {1 (50% sparse), 2 (~75% union), 4, 1 (dead)}, AtomicOut in {true (KS=4), false (KS=1)}, and cuBLAS nc=64!
  {
    const char* name = "VTQ_NM W_dn Sparse+HMMA+MultiGrp (T2P5/T3/T3P5/T4)";
    constexpr int kLff = 4096;
    constexpr int kNg = 4;
    constexpr int kR = 4;
    constexpr int kCells = 8;  // g0:1, g1:2, g2:4, g3:1 (dead ff=0)
    constexpr float kClampC = 16.0f;
    const int g_ff_h[kNg] = {4096, 2048, 4096, 0};
    const int starts_h[kNg + 1] = {0, 1, 3, 7, 8};
    const int crow_h[kCells] = {0, 1, 2, 0, 1, 2, 3, 3};
    const float cw_h[kCells] = {0.42f, 0.31f, 0.55f, 0.27f, 0.19f, 0.63f, 0.35f, 0.50f};
    const int test_vtypes[4] = {quant::vtq::kVTQ_T2P5, quant::vtq::kVTQ_T3, quant::vtq::kVTQ_T3P5, quant::vtq::kVTQ_T4};
    const int test_dlats[2] = {1536, 768};

    // Generate 50%-sparse ReLU^2 hidden activations h_in [kCells, kLff]: ~50% negative (exact ReLU^2 zero)!
    std::vector<float> h_in(static_cast<size_t>(kCells) * kLff, 0.0f);
    for (int c = 0; c < kCells; ++c) {
      for (int n = 0; n < kLff; ++n) {
        h_in[static_cast<size_t>(c) * kLff + n] = dist_x(rng) * 3.0f;
      }
    }

    auto fill_canon_vtq = [&](std::vector<uint8_t>& buf, int vtype, int ff_e, int d_lat, uint32_t seed) {
      const int bb = quant::vtq::block_bytes(vtype);
      const int nb_out = d_lat >> 7;
      const size_t n_blks = static_cast<size_t>(ff_e) * static_cast<size_t>(nb_out);
      buf.resize(n_blks * static_cast<size_t>(bb));
      uint32_t st = seed;
      auto nx = [&]() -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return st;
      };
      for (size_t b = 0; b < n_blks; ++b) {
        uint8_t* p = buf.data() + b * static_cast<size_t>(bb);
        const float d = 0.004f + 0.0015f * static_cast<float>(nx() & 7u);
        const uint16_t dh = host_f32_to_f16(d);
        p[0] = static_cast<uint8_t>(dh & 0xFFu);
        p[1] = static_cast<uint8_t>(dh >> 8);
        for (int i = 2; i < bb; ++i) p[i] = static_cast<uint8_t>(nx() & 0xFFu);
      }
    };

    auto dequant_canon_block_dispatch = [](int vtype, const uint8_t* blk, float y[128]) {
      switch (vtype) {
        case quant::vtq::kVTQ_T2P5: quant::vtq::dequant_block<quant::vtq::kVTQ_T2P5>(blk, y); break;
        case quant::vtq::kVTQ_T3:   quant::vtq::dequant_block<quant::vtq::kVTQ_T3>(blk, y); break;
        case quant::vtq::kVTQ_T3P5: quant::vtq::dequant_block<quant::vtq::kVTQ_T3P5>(blk, y); break;
        case quant::vtq::kVTQ_T4:   quant::vtq::dequant_block<quant::vtq::kVTQ_T4>(blk, y); break;
        default: std::memset(y, 0, 128 * sizeof(float)); break;
      }
    };

    bool ok = true;
    double worst_sparse_fast_rel = 0.0;
    double worst_sparse_det_rel = 0.0;
    double worst_hmma_rel = 0.0;
    double worst_cublas_rel = 0.0;
    int nf = 0;

    for (int vi = 0; vi < 4 && ok; ++vi) {
      const int vt = test_vtypes[vi];
      const int bb = quant::vtq::block_bytes(vt);
      const int d_lat = test_dlats[vi == 2 ? 1 : 0];  // T2P5/T3/T4 @ D_lat=1536, T3P5 @ D_lat=768 (partial-valid warps!)
      const int nb_out = d_lat >> 7;
      const size_t nm_row_b = static_cast<size_t>(nb_out) * static_cast<size_t>(bb);

      std::vector<uint8_t> hw[3];
      for (int g = 0; g < 3; ++g) {
        fill_canon_vtq(hw[g], vt, g_ff_h[g], d_lat, 0x9E3779B9u + static_cast<uint32_t>(vi * 17 + g * 131));
      }

      // Exact host FP32 reference: per-cell output AND row-summed output!
      std::vector<double> ref_cell(static_cast<size_t>(kCells) * d_lat, 0.0);
      std::vector<double> ref_row(static_cast<size_t>(kR) * d_lat, 0.0);
      for (int g = 0; g < kNg; ++g) {
        const int ff_g = g_ff_h[g];
        if (ff_g <= 0) continue;
        for (int ec = starts_h[g]; ec < starts_h[g + 1]; ++ec) {
          const float* hr = h_in.data() + static_cast<size_t>(ec) * kLff;
          double* co = ref_cell.data() + static_cast<size_t>(ec) * d_lat;
          for (int n = 0; n < ff_g; ++n) {
            const float a = m5_clamped_relu2_host(hr[n], kClampC);
            if (a <= 0.0f) continue;
            const uint8_t* wrow = hw[g].data() + static_cast<size_t>(n) * nm_row_b;
            for (int bo = 0; bo < nb_out; ++bo) {
              float w128[128];
              dequant_canon_block_dispatch(vt, wrow + static_cast<size_t>(bo) * bb, w128);
              for (int j = 0; j < 128; ++j) {
                co[bo * 128 + j] += static_cast<double>(a) * static_cast<double>(w128[j]);
              }
            }
          }
          const int rd = crow_h[ec];
          const double w = static_cast<double>(cw_h[ec]);
          for (int d = 0; d < d_lat; ++d) {
            co[d] *= w;
            ref_row[static_cast<size_t>(rd) * d_lat + d] += co[d];
          }
        }
      }

      uint8_t* dw[3] = {};
      uint8_t* dw_raw_tmp = nullptr;
      uint64_t* d_ptrs = nullptr;
      int32_t *d_starts = nullptr, *d_crow = nullptr, *d_gff = nullptr;
      float *d_cw = nullptr, *d_hin = nullptr, *d_z_atom = nullptr, *d_z_cell = nullptr;
      auto free_nm = [&]() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (int g = 0; g < 3; ++g) f(dw[g]);
        f(dw_raw_tmp); f(d_ptrs); f(d_starts); f(d_crow); f(d_gff); f(d_cw); f(d_hin); f(d_z_atom); f(d_z_cell);
      };
      // Pack NM_QP on host AND verify GPU swizzler produces bit-identical bytes!
      std::vector<uint8_t> hw_qp[3];
      for (int g = 0; g < 3; ++g) {
        hw_qp[g].resize(hw[g].size());
        m5_pack_vtq_nm_to_qp_host(vt, hw[g].data(), hw_qp[g].data(), g_ff_h[g], nb_out);
      }
      ok = cudaMalloc(&dw[0], hw[0].size()) == cudaSuccess &&
           cudaMalloc(&dw[1], hw[1].size()) == cudaSuccess &&
           cudaMalloc(&dw[2], hw[2].size()) == cudaSuccess &&
           cudaMalloc(&dw_raw_tmp, hw[2].size()) == cudaSuccess &&
           cudaMalloc(&d_ptrs, kNg * sizeof(uint64_t)) == cudaSuccess &&
           cudaMalloc(&d_starts, (kNg + 1) * sizeof(int32_t)) == cudaSuccess &&
           cudaMalloc(&d_crow, kCells * sizeof(int32_t)) == cudaSuccess &&
           cudaMalloc(&d_gff, kNg * sizeof(int32_t)) == cudaSuccess &&
           cudaMalloc(&d_cw, kCells * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&d_hin, h_in.size() * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&d_z_atom, static_cast<size_t>(kR) * d_lat * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&d_z_cell, static_cast<size_t>(kCells) * d_lat * sizeof(float)) == cudaSuccess;
      uint64_t ptrs_h[kNg] = {
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dw[0])),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dw[1])),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dw[2])),
          0ULL};
      if (ok) {
        // Upload expert 0 & 1 via host packer, expert 2 via GPU launch_m5_moe_vtq_swizzle_nm_row and verify bit-exact parity!
        ok = cudaMemcpy(dw[0], hw_qp[0].data(), hw_qp[0].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dw[1], hw_qp[1].data(), hw_qp[1].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dw_raw_tmp, hw[2].data(), hw[2].size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_ptrs, ptrs_h, sizeof(ptrs_h), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_starts, starts_h, sizeof(starts_h), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_crow, crow_h, sizeof(crow_h), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_gff, g_ff_h, sizeof(g_ff_h), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_cw, cw_h, sizeof(cw_h), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_hin, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(d_z_atom, 0, static_cast<size_t>(kR) * d_lat * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_z_cell, 0xCD, static_cast<size_t>(kCells) * d_lat * sizeof(float)) == cudaSuccess;
        if (ok) {
          kern::launch_m5_moe_vtq_swizzle_nm_row(vt, dw_raw_tmp, dw[2], g_ff_h[2], d_lat, nullptr);
          std::vector<uint8_t> gpu_qp2(hw[2].size(), 0u);
          ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(gpu_qp2.data(), dw[2], gpu_qp2.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                std::memcmp(gpu_qp2.data(), hw_qp[2].data(), gpu_qp2.size()) == 0);
        }
      }
      if (ok) {
        // 1) AtomicOut=true, decode_fast=true (v3 double-buffered LDG.E.64 + HFMA2 sparse decode)
        kern::launch_m5_moe_vtq_nm_down(vt, kNg, kLff, d_lat, kClampC, true,
                                        d_ptrs, d_starts, d_crow, d_cw, d_hin, d_z_atom, nullptr, nullptr, true, d_gff);
        // 2) AtomicOut=false (KS=1, exact FP32 deterministic cell_out)
        kern::launch_m5_moe_vtq_nm_down(vt, kNg, kLff, d_lat, kClampC, false,
                                        d_ptrs, d_starts, d_crow, d_cw, d_hin, d_z_cell, nullptr, nullptr, true, d_gff);
        ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
      }
      if (ok) {
        std::vector<float> g_atom(static_cast<size_t>(kR) * d_lat);
        std::vector<float> g_cell(static_cast<size_t>(kCells) * d_lat);
        ok = cudaMemcpy(g_atom.data(), d_z_atom, g_atom.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(g_cell.data(), d_z_cell, g_cell.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
          auto rel_err_vec = [&](const std::vector<float>& got, const std::vector<double>& ref) -> double {
            double r_sq = 0.0, d_sq = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
              r_sq += ref[i] * ref[i];
              if (!std::isfinite(got[i])) {
                ++nf;
              } else {
                const double e = static_cast<double>(got[i]) - ref[i];
                d_sq += e * e;
              }
            }
            return std::sqrt(d_sq) / std::sqrt(std::max(1e-24, r_sq));
          };
          worst_sparse_fast_rel = std::max(worst_sparse_fast_rel, rel_err_vec(g_atom, ref_row));
          worst_sparse_det_rel  = std::max(worst_sparse_det_rel,  rel_err_vec(g_cell, ref_cell));
          // Dead expert g3 (cell 7) MUST have exact zeros in deterministic cell_out!
          for (int d = 0; d < d_lat; ++d) {
            if (g_cell[static_cast<size_t>(7) * d_lat + d] != 0.0f) ok = false;
          }
          // 2b) AtomicOut=true, decode_fast=false (v3 Volta HMMA.884 .col.col prefill/grouped kernel!)
          if (ok) {
            ok = cudaMemset(d_z_atom, 0, static_cast<size_t>(kR) * d_lat * sizeof(float)) == cudaSuccess;
            if (ok) {
              kern::launch_m5_moe_vtq_nm_down(vt, kNg, kLff, d_lat, kClampC, true,
                                              d_ptrs, d_starts, d_crow, d_cw, d_hin, d_z_atom, nullptr, nullptr, false, d_gff);
              ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(g_atom.data(), d_z_atom, g_atom.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
              if (ok) worst_hmma_rel = std::max(worst_hmma_rel, rel_err_vec(g_atom, ref_row));
            }
          }
        }
      }

      // 3) Prefill cuBLAS NM Down test on VTQ_T3 @ D_lat=1536, ff_e=2048, ld_h=4096, nc=64!
      if (ok && vt == quant::vtq::kVTQ_T3) {
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        kern::CublasCtx cb{};
        kern::cublas_init(cb, cur_dev, nullptr);
        if (cb.usable) {
          constexpr int kNcCb = 64;
          constexpr int kRCb = 8;
          constexpr int kFfCb = 2048;
          std::vector<float> h_cb(static_cast<size_t>(kNcCb) * kLff, 0.0f);
          std::vector<int32_t> r_cb(kNcCb);
          std::vector<float> w_cb(kNcCb);
          for (int c = 0; c < kNcCb; ++c) {
            r_cb[c] = c % kRCb;
            w_cb[c] = 0.15f + 0.05f * static_cast<float>(c & 7);
            for (int n = 0; n < kFfCb; ++n) h_cb[static_cast<size_t>(c) * kLff + n] = dist_x(rng) * 2.5f;
          }
          std::vector<double> ref_cb(static_cast<size_t>(kRCb) * d_lat, 0.0);
          // Pre-decode hw[1] (ff_e=2048) once for fast host reference
          std::vector<float> w_dec(static_cast<size_t>(kFfCb) * d_lat);
          for (int n = 0; n < kFfCb; ++n) {
            const uint8_t* wrow = hw[1].data() + static_cast<size_t>(n) * nm_row_b;
            for (int bo = 0; bo < nb_out; ++bo) {
              dequant_canon_block_dispatch(vt, wrow + static_cast<size_t>(bo) * bb,
                                           w_dec.data() + static_cast<size_t>(n) * d_lat + bo * 128);
            }
          }
          for (int c = 0; c < kNcCb; ++c) {
            const float* hr = h_cb.data() + static_cast<size_t>(c) * kLff;
            double* dst = ref_cb.data() + static_cast<size_t>(r_cb[c]) * d_lat;
            const double wc = static_cast<double>(w_cb[c]);
            for (int n = 0; n < kFfCb; ++n) {
              const float a = m5_clamped_relu2_host(hr[n], kClampC);
              if (a <= 0.0f) continue;
              const double aw = static_cast<double>(a) * wc;
              const float* wn = w_dec.data() + static_cast<size_t>(n) * d_lat;
              for (int d = 0; d < d_lat; ++d) dst[d] += aw * static_cast<double>(wn[d]);
            }
          }
          float *d_hcb = nullptr, *d_wcb = nullptr, *d_zcb = nullptr;
          int32_t* d_rcb = nullptr;
          bool cb_ok = cudaMalloc(&d_hcb, h_cb.size() * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_rcb, r_cb.size() * sizeof(int32_t)) == cudaSuccess &&
                       cudaMalloc(&d_wcb, w_cb.size() * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_zcb, static_cast<size_t>(kRCb) * d_lat * sizeof(float)) == cudaSuccess &&
                       cudaMemcpy(d_hcb, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_rcb, r_cb.data(), r_cb.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_wcb, w_cb.data(), w_cb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemset(d_zcb, 0, static_cast<size_t>(kRCb) * d_lat * sizeof(float)) == cudaSuccess;
          if (cb_ok) {
            int done_c = 0;
            cb_ok = kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                        &cb, vt, dw[1], kFfCb, d_lat, d_hcb, kLff, kClampC,
                        d_rcb, d_wcb, kNcCb, d_zcb, nullptr, &done_c) &&
                    (done_c == kNcCb) &&
                    (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
          }
          if (cb_ok) {
            std::vector<float> g_cb(static_cast<size_t>(kRCb) * d_lat);
            cb_ok = cudaMemcpy(g_cb.data(), d_zcb, g_cb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            if (cb_ok) {
              double r_sq = 0.0, d_sq = 0.0;
              for (size_t i = 0; i < g_cb.size(); ++i) {
                r_sq += ref_cb[i] * ref_cb[i];
                if (!std::isfinite(g_cb[i])) ++nf;
                else {
                  const double e = static_cast<double>(g_cb[i]) - ref_cb[i];
                  d_sq += e * e;
                }
              }
              worst_cublas_rel = std::sqrt(d_sq) / std::sqrt(std::max(1e-24, r_sq));
            }
          }
          if (d_zcb) (void)cudaFree(d_zcb);
          if (d_wcb) (void)cudaFree(d_wcb);
          if (d_rcb) (void)cudaFree(d_rcb);
          if (d_hcb) (void)cudaFree(d_hcb);
          if (!cb_ok) ok = false;
        }
        kern::cublas_destroy(cb);
      }

      free_nm();
    }

    // 4) Wave 6C-2.2 Multi-Group (ng=140 > 128) + Multi-Tile (nc=48 > 32) s_meta barrier stress test!
    // Exercises BOTH g_cur looping (> gridDim.y=128) AND c0_cur looping (> 32 cells) on HMMA & Sparse kernels!
    if (ok) {
      constexpr int kMVt = quant::vtq::kVTQ_T3;
      constexpr int kMDlat = 1536;
      constexpr int kMNb = kMDlat >> 7;
      constexpr int kMBb = 50;
      constexpr int kMFf = 512;
      constexpr int kMNg = 140;
      constexpr int kMR = 16;
      std::vector<uint8_t> hw_m;
      fill_canon_vtq(hw_m, kMVt, kMFf, kMDlat, 0xCAFEBABEu);
      std::vector<uint8_t> hw_mqp(hw_m.size());
      m5_pack_vtq_nm_to_qp_host(kMVt, hw_m.data(), hw_mqp.data(), kMFf, kMNb);
      std::vector<float> wm_dec(static_cast<size_t>(kMFf) * kMDlat);
      const size_t m_row_b = static_cast<size_t>(kMNb) * kMBb;
      for (int n = 0; n < kMFf; ++n) {
        for (int bo = 0; bo < kMNb; ++bo) {
          dequant_canon_block_dispatch(kMVt, hw_m.data() + static_cast<size_t>(n) * m_row_b + static_cast<size_t>(bo) * kMBb,
                                       wm_dec.data() + static_cast<size_t>(n) * kMDlat + bo * 128);
        }
      }
      std::vector<int32_t> m_starts(kMNg + 1, 0);
      for (int g = 0; g < kMNg; ++g) {
        const int nc = (g == 0 || g == 135) ? 48 : ((g % 3 == 0) ? 2 : 1);
        m_starts[g + 1] = m_starts[g] + nc;
      }
      const int m_cells = m_starts[kMNg];
      std::vector<int32_t> m_crow(m_cells), m_gff(kMNg, kMFf);
      std::vector<float> m_cw(m_cells), m_hin(static_cast<size_t>(m_cells) * kMFf);
      for (int c = 0; c < m_cells; ++c) {
        m_crow[c] = c % kMR;
        m_cw[c] = 0.08f + 0.03f * static_cast<float>(c & 7);
        for (int n = 0; n < kMFf; ++n) m_hin[static_cast<size_t>(c) * kMFf + n] = dist_x(rng) * 2.5f;
      }
      std::vector<double> m_ref(static_cast<size_t>(kMR) * kMDlat, 0.0);
      for (int c = 0; c < m_cells; ++c) {
        const float* hr = m_hin.data() + static_cast<size_t>(c) * kMFf;
        double* dst = m_ref.data() + static_cast<size_t>(m_crow[c]) * kMDlat;
        const double wc = static_cast<double>(m_cw[c]);
        for (int n = 0; n < kMFf; ++n) {
          const float a = m5_clamped_relu2_host(hr[n], kClampC);
          if (a <= 0.0f) continue;
          const double aw = static_cast<double>(a) * wc;
          const float* wn = wm_dec.data() + static_cast<size_t>(n) * kMDlat;
          for (int d = 0; d < kMDlat; ++d) dst[d] += aw * static_cast<double>(wn[d]);
        }
      }
      uint8_t* dm_w = nullptr;
      uint64_t* dm_ptrs = nullptr;
      int32_t *dm_starts = nullptr, *dm_crow = nullptr, *dm_gff = nullptr;
      float *dm_cw = nullptr, *dm_hin = nullptr, *dm_z = nullptr;
      bool mok = cudaMalloc(&dm_w, hw_mqp.size()) == cudaSuccess &&
                 cudaMalloc(&dm_ptrs, kMNg * sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&dm_starts, (kMNg + 1) * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&dm_crow, m_cells * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&dm_gff, kMNg * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&dm_cw, m_cells * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&dm_hin, m_hin.size() * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&dm_z, static_cast<size_t>(kMR) * kMDlat * sizeof(float)) == cudaSuccess;
      if (mok) {
        std::vector<uint64_t> m_ptrs(kMNg, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dm_w)));
        mok = cudaMemcpy(dm_w, hw_mqp.data(), hw_mqp.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_ptrs, m_ptrs.data(), m_ptrs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_starts, m_starts.data(), m_starts.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_crow, m_crow.data(), m_crow.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_gff, m_gff.data(), m_gff.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_cw, m_cw.data(), m_cw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dm_hin, m_hin.data(), m_hin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
      }
      auto eval_m = [&](bool dec_fast, double& dst_rel) {
        if (!mok) return;
        mok = cudaMemset(dm_z, 0, static_cast<size_t>(kMR) * kMDlat * sizeof(float)) == cudaSuccess;
        if (!mok) return;
        kern::launch_m5_moe_vtq_nm_down(kMVt, kMNg, kMFf, kMDlat, kClampC, true,
                                        dm_ptrs, dm_starts, dm_crow, dm_cw, dm_hin, dm_z, nullptr, nullptr, dec_fast, dm_gff);
        std::vector<float> got(static_cast<size_t>(kMR) * kMDlat);
        mok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
               cudaMemcpy(got.data(), dm_z, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        if (!mok) return;
        double r_sq = 0.0, d_sq = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
          r_sq += m_ref[i] * m_ref[i];
          if (!std::isfinite(got[i])) ++nf;
          else {
            const double e = static_cast<double>(got[i]) - m_ref[i];
            d_sq += e * e;
          }
        }
        dst_rel = std::max(dst_rel, std::sqrt(d_sq) / std::sqrt(std::max(1e-24, r_sq)));
      };
      eval_m(false, worst_hmma_rel);        // HMMA ng=140>128 + nc=48>32!
      eval_m(true,  worst_sparse_fast_rel); // Sparse ng=140>128 + nc=48>32!
      if (dm_z) (void)cudaFree(dm_z);
      if (dm_hin) (void)cudaFree(dm_hin);
      if (dm_cw) (void)cudaFree(dm_cw);
      if (dm_gff) (void)cudaFree(dm_gff);
      if (dm_crow) (void)cudaFree(dm_crow);
      if (dm_starts) (void)cudaFree(dm_starts);
      if (dm_ptrs) (void)cudaFree(dm_ptrs);
      if (dm_w) (void)cudaFree(dm_w);
      if (!mok) ok = false;
    }
    std::printf("  [info] m5-rowbar %-46s det_l2=%.3e fast_l2=%.3e hmma_l2=%.3e cublas_l2=%.3e nonfin=%d\n",
                name, worst_sparse_det_rel, worst_sparse_fast_rel, worst_hmma_rel, worst_cublas_rel, nf);
    report(ok && nf == 0 && worst_sparse_det_rel < 1e-5 && worst_sparse_fast_rel < 5e-4 &&
               worst_hmma_rel < 2e-3 && worst_cublas_rel < 2e-3,
           name, std::max(std::max(worst_sparse_det_rel, worst_sparse_fast_rel),
                          std::max(worst_hmma_rel, worst_cublas_rel)), nf);

    // Optional head-to-head Volta V100 micro-benchmark (VX_KCHECK_BENCH=1): Output-Major vs VTQ_NM v3!
    const char* eb = std::getenv("VX_KCHECK_BENCH");
    if (ok && eb && std::atoi(eb) != 0) {
      constexpr int kBNg = 16;
      constexpr int kBFf = 3584;
      constexpr int kBDLat = 1536;
      constexpr int kBVt = quant::vtq::kVTQ_T3;
      constexpr int kMaxNc = 48;
      constexpr int kMaxCells = kBNg * kMaxNc;
      constexpr int kBR = 64;
      constexpr int kWarm = 10;
      constexpr int kIters = 50;
      const size_t exp_bytes = m5_vtq_nm_down_exp_bytes(quant::vtq::block_bytes(kBVt), kBFf, kBDLat);

      std::vector<uint8_t> h_slab(static_cast<size_t>(kBNg) * exp_bytes, 0x3Au);
      // Fill realistic valid FP16 scales in both layouts
      {
        const uint16_t dh = host_f32_to_f16(0.005f);
        for (size_t off = 0; off + 2 <= h_slab.size(); off += 50) {
          h_slab[off] = static_cast<uint8_t>(dh & 0xFFu);
          h_slab[off + 1] = static_cast<uint8_t>(dh >> 8);
        }
      }
      // Independent ~50% negative (ReLU^2 zero) per (cell, neuron): ~50% active (cnt=1), ~75% union (cnt=2), ~93.75% union (cnt=4)
      std::vector<float> h_act(static_cast<size_t>(kMaxCells) * kBFf);
      uint32_t b_rng = 0x51A7BEEFu;
      for (size_t i = 0; i < h_act.size(); ++i) {
        b_rng ^= b_rng << 13; b_rng ^= b_rng >> 17; b_rng ^= b_rng << 5;
        h_act[i] = ((b_rng & 1u) == 0u) ? -1.25f : (0.5f + 0.25f * static_cast<float>((b_rng >> 1) & 7u));
      }

      uint8_t *d_slab = nullptr, *d_slab_nm = nullptr;
      uint64_t *d_bptrs = nullptr, *d_bptrs_nm = nullptr;
      int32_t *d_bstarts = nullptr, *d_bcrow = nullptr;
      float *d_bcw = nullptr, *d_bh = nullptr, *d_bz = nullptr;
      kern::VtqAct128* d_bhq = nullptr;
      __half* d_bhf16 = nullptr;
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      int cur_dev = 0;
      (void)cudaGetDevice(&cur_dev);
      kern::CublasCtx cb{};
      kern::cublas_init(cb, cur_dev, nullptr);

      bool bok = cudaMalloc(&d_slab, h_slab.size()) == cudaSuccess &&
                 cudaMalloc(&d_slab_nm, h_slab.size()) == cudaSuccess &&
                 cudaMalloc(&d_bptrs, kBNg * sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&d_bptrs_nm, kBNg * sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&d_bstarts, (kBNg + 1) * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&d_bcrow, kMaxCells * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&d_bcw, kMaxCells * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&d_bh, h_act.size() * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&d_bz, static_cast<size_t>(kBR) * kBDLat * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&d_bhq, static_cast<size_t>(kMaxCells) * (kBFf >> 7) * sizeof(kern::VtqAct128)) == cudaSuccess &&
                 cudaMalloc(&d_bhf16, static_cast<size_t>(kMaxCells) * kBFf * sizeof(__half)) == cudaSuccess &&
                 cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess;
      if (bok) {
        std::vector<uint64_t> ptrs_b(kBNg), ptrs_nm(kBNg);
        for (int g = 0; g < kBNg; ++g) {
          ptrs_b[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab + static_cast<size_t>(g) * exp_bytes));
          ptrs_nm[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab_nm + static_cast<size_t>(g) * exp_bytes));
        }
        bok = cudaMemcpy(d_slab, h_slab.data(), h_slab.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_bptrs, ptrs_b.data(), kBNg * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_bptrs_nm, ptrs_nm.data(), kBNg * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_bh, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        if (bok) {
          for (int g = 0; g < kBNg; ++g) {
            kern::launch_m5_moe_vtq_swizzle_nm_row(kBVt,
                                                   d_slab + static_cast<size_t>(g) * exp_bytes,
                                                   d_slab_nm + static_cast<size_t>(g) * exp_bytes,
                                                   kBFf, kBDLat, nullptr);
          }
          bok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
        }
      }
      auto time_us = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarm; ++i) fn();
        (void)cudaEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) fn();
        (void)cudaEventRecord(ev1, nullptr);
        (void)cudaEventSynchronize(ev1);
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, ev0, ev1);
        return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
      };

      if (bok) {
        std::printf("  [bench] VTQ_NM NM_QP vs Output-Major (ng=%d, ff=%d, D_lat=%d, VTQ_T3, 50%% ReLU2 zeros):\n",
                    kBNg, kBFf, kBDLat);
        const int dec_ncs[3] = {1, 2, 4};
        for (int nc : dec_ncs) {
          const int ncells = kBNg * nc;
          std::vector<int32_t> st_b(kBNg + 1), cr_b(ncells);
          std::vector<float> cw_b(ncells, 0.25f);
          for (int g = 0; g <= kBNg; ++g) st_b[g] = g * nc;
          for (int c = 0; c < ncells; ++c) cr_b[c] = c % kBR;
          (void)cudaMemcpy(d_bstarts, st_b.data(), (kBNg + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_bcrow, cr_b.data(), ncells * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_bcw, cw_b.data(), ncells * sizeof(float), cudaMemcpyHostToDevice);
          const bool om_df = (nc <= 2);
          // Populate d_bhq once for pure-down timing
          kern::launch_m5_moe_vtq_relu2_quant_act(d_bh, d_bhq, ncells, kBFf, kClampC, nullptr);
          (void)cudaDeviceSynchronize();
          const double om_down_us = time_us([&]() {
            kern::launch_m5_moe_vtq_down(kBVt, kBNg, kBFf, kBDLat, false, true,
                                         d_bptrs, d_bstarts, d_bcrow, d_bcw, d_bhq, d_bz, nullptr, nullptr, om_df);
          });
          const double om_tot_us = time_us([&]() {
            kern::launch_m5_moe_vtq_relu2_quant_act(d_bh, d_bhq, ncells, kBFf, kClampC, nullptr);
            kern::launch_m5_moe_vtq_down(kBVt, kBNg, kBFf, kBDLat, false, true,
                                         d_bptrs, d_bstarts, d_bcrow, d_bcw, d_bhq, d_bz, nullptr, nullptr, om_df);
          });
          const double nm_us = time_us([&]() {
            kern::launch_m5_moe_vtq_nm_down(kBVt, kBNg, kBFf, kBDLat, kClampC, true,
                                            d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, true);
          });
          const double nm_hmma_us = (nc >= 4) ? time_us([&]() {
            kern::launch_m5_moe_vtq_nm_down(kBVt, kBNg, kBFf, kBDLat, kClampC, true,
                                            d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
          }) : 0.0;
          const double eff_gb_s = (static_cast<double>(kBNg) * (nc == 1 ? 0.5 : (nc == 2 ? 0.75 : 0.9375)) *
                                   static_cast<double>(exp_bytes)) / (nm_us * 1e3);
          if (nc >= 4) {
            std::printf("    decode cnt=%d: OM_down=%6.1f us | OM_tot=%6.1f us | NM_dec=%6.1f us (%.2fx) | NM_HMMA=%6.1f us (%.2fx vs_down / %.2fx vs_tot) | dec_BW=%.0f GB/s\n",
                        nc, om_down_us, om_tot_us, nm_us, om_down_us / nm_us, nm_hmma_us,
                        om_down_us / nm_hmma_us, om_tot_us / nm_hmma_us, eff_gb_s);
          } else {
            std::printf("    decode cnt=%d: OM_down=%6.1f us | OM_tot=%6.1f us | NM_dec=%6.1f us | vs_down=%.2fx | vs_tot=%.2fx | NM_BW=%.0f GB/s\n",
                        nc, om_down_us, om_tot_us, nm_us, om_down_us / nm_us, om_tot_us / nm_us, eff_gb_s);
          }
        }

        const int pf_ncs[5] = {8, 12, 24, 32, 48};
        for (int nc : pf_ncs) {
          const int ncells = kBNg * nc;
          std::vector<int32_t> st_b(kBNg + 1), cr_b(ncells);
          std::vector<float> cw_b(ncells, 0.25f);
          for (int g = 0; g <= kBNg; ++g) st_b[g] = g * nc;
          for (int c = 0; c < ncells; ++c) cr_b[c] = c % kBR;
          (void)cudaMemcpy(d_bstarts, st_b.data(), (kBNg + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_bcrow, cr_b.data(), ncells * sizeof(int32_t), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_bcw, cw_b.data(), ncells * sizeof(float), cudaMemcpyHostToDevice);
          kern::launch_m5_moe_vtq_rot_f16(d_bh, d_bhf16, ncells, kBFf, true, kClampC, nullptr);
          (void)cudaDeviceSynchronize();
          const double om_f16_down_us = time_us([&]() {
            kern::launch_m5_moe_vtq_down_f16(kBVt, kBNg, kBFf, kBDLat, true,
                                             d_bptrs, d_bstarts, d_bcrow, d_bcw, d_bhf16, d_bz, nullptr);
          });
          const double om_f16_tot_us = time_us([&]() {
            kern::launch_m5_moe_vtq_rot_f16(d_bh, d_bhf16, ncells, kBFf, true, kClampC, nullptr);
            kern::launch_m5_moe_vtq_down_f16(kBVt, kBNg, kBFf, kBDLat, true,
                                             d_bptrs, d_bstarts, d_bcrow, d_bcw, d_bhf16, d_bz, nullptr);
          });
          const double nm_hmma_us = time_us([&]() {
            kern::launch_m5_moe_vtq_nm_down(kBVt, kBNg, kBFf, kBDLat, kClampC, true,
                                            d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
          });
          double nm_cb_us = 0.0;
          if (cb.usable) {
            nm_cb_us = time_us([&]() {
              for (int g = 0; g < kBNg; ++g) {
                (void)kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                    &cb, kBVt, d_slab_nm + static_cast<size_t>(g) * exp_bytes, kBFf, kBDLat,
                    d_bh + static_cast<size_t>(g * nc) * kBFf, kBFf, kClampC,
                    d_bcrow + g * nc, d_bcw + g * nc, nc, d_bz, nullptr, nullptr);
              }
            });
          }
          std::printf("    prefill nc=%2d: OM_f16_down=%6.1f us | OM_f16_tot=%6.1f us | NM_HMMA=%6.1f us (%.2fx vs_down / %.2fx vs_tot) | NM_cuBLAS=%6.1f us (%.2fx vs_down)\n",
                      nc, om_f16_down_us, om_f16_tot_us, nm_hmma_us,
                      om_f16_down_us / nm_hmma_us, om_f16_tot_us / nm_hmma_us,
                      nm_cb_us, (nm_cb_us > 0.0) ? (om_f16_down_us / nm_cb_us) : 0.0);
        }

        // Realistic 422B CUDA-Graph decode shape: ng_active=6 (d_counts[0]=6) inside ng_max=48 (ks=56) & ng_max=56 (ks=48), ff=7168!
        {
          constexpr int k422Ng = 6;
          constexpr int k422Ff = 7168;
          const size_t e422_b = static_cast<size_t>(k422Ff) * (kBDLat >> 7) * 50ULL;
          int32_t* d_cnt422 = nullptr;
          if (cudaMalloc(&d_cnt422, 2 * sizeof(int32_t)) == cudaSuccess) {
            std::vector<uint64_t> p422(k422Ng), p422_nm(k422Ng);
            for (int g = 0; g < k422Ng; ++g) {
              p422[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab + static_cast<size_t>(g) * e422_b));
              p422_nm[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab_nm + static_cast<size_t>(g) * e422_b));
            }
            (void)cudaMemcpy(d_bptrs, p422.data(), k422Ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_bptrs_nm, p422_nm.data(), k422Ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
            std::printf("  [bench] 422B CUDA-Graph Decode (ng_act=%d, ff=%d, D_lat=%d, gy<=16, VTQ_T3, 50%% zeros):\n",
                        k422Ng, k422Ff, kBDLat);
            const int g_ncs[3] = {1, 2, 6};
            for (int nc : g_ncs) {
              const int ncells = k422Ng * nc;
              const int32_t h_cnt[2] = {k422Ng, ncells};
              std::vector<int32_t> st4(k422Ng + 1), cr4(ncells);
              std::vector<float> cw4(ncells, 0.25f);
              for (int g = 0; g <= k422Ng; ++g) st4[g] = g * nc;
              for (int c = 0; c < ncells; ++c) cr4[c] = c % kBR;
              (void)cudaMemcpy(d_cnt422, h_cnt, sizeof(h_cnt), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(d_bstarts, st4.data(), (k422Ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(d_bcrow, cr4.data(), ncells * sizeof(int32_t), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(d_bcw, cw4.data(), ncells * sizeof(float), cudaMemcpyHostToDevice);
              const bool om_df = (nc <= 2);
              const double om_tot = time_us([&]() {
                kern::launch_m5_moe_vtq_relu2_quant_act(d_bh, d_bhq, ncells, k422Ff, kClampC, nullptr, d_cnt422);
                kern::launch_m5_moe_vtq_down(kBVt, 48, k422Ff, kBDLat, false, true,
                                             d_bptrs, d_bstarts, d_bcrow, d_bcw, d_bhq, d_bz, nullptr, d_cnt422, om_df);
              });
              const double nm_ks56 = time_us([&]() {
                kern::launch_m5_moe_vtq_nm_down(kBVt, 48, k422Ff, kBDLat, kClampC, true,
                                                d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, d_cnt422, true);
              });
              const double nm_ks48 = time_us([&]() {
                kern::launch_m5_moe_vtq_nm_down(kBVt, 56, k422Ff, kBDLat, kClampC, true,
                                                d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, d_cnt422, true);
              });
              const double nm_hmma = (nc >= 4) ? time_us([&]() {
                kern::launch_m5_moe_vtq_nm_down(kBVt, 48, k422Ff, kBDLat, kClampC, true,
                                                d_bptrs_nm, d_bstarts, d_bcrow, d_bcw, d_bh, d_bz, nullptr, d_cnt422, false);
              }) : 0.0;
              std::printf("    422B cnt=%d: OM_tot=%6.1f us | ks=56:%6.1f us (%.2fx) | ks=48:%6.1f us (%.2fx)%s\n",
                          nc, om_tot, nm_ks56, om_tot / nm_ks56, nm_ks48, om_tot / nm_ks48,
                          (nc >= 4) ? "" : "");
              if (nc >= 4) {
                std::printf("    422B cnt=%d: NM_HMMA(d_counts,ks=8)=%6.1f us (%.2fx vs OM_tot)\n",
                            nc, nm_hmma, om_tot / nm_hmma);
              }
            }
            (void)cudaFree(d_cnt422);
          }
        }

        // Realistic Mixed Hot+Cold Prefill Bench (48 cold @ nc=8 + 4 hot @ nc=96, ff=3584) + nc=96/192 crossover!
        {
          constexpr int kMC = 48;
          constexpr int kMH = 4;
          constexpr int kMT = kMC + kMH;  // 52 experts
          constexpr int kMCell = kMC * 8 + kMH * 96;  // exact 768 == kMaxCells!
          uint64_t *d_mp = nullptr, *d_mp_nm = nullptr;
          int32_t *d_mst = nullptr;
          if (cudaMalloc(&d_mp, kMT * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc(&d_mp_nm, kMT * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc(&d_mst, (kMT + 1) * sizeof(int32_t)) == cudaSuccess) {
            std::vector<uint64_t> mp(kMT), mp_nm(kMT);
            std::vector<int32_t> mst(kMT + 1, 0), mcr(kMCell);
            std::vector<float> mcw(kMCell, 0.25f);
            for (int g = 0; g < kMT; ++g) {
              mp[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab + static_cast<size_t>(g % kBNg) * exp_bytes));
              mp_nm[g] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_slab_nm + static_cast<size_t>(g % kBNg) * exp_bytes));
              mst[g + 1] = mst[g] + ((g < kMC) ? 8 : 96);
            }
            for (int c = 0; c < kMCell; ++c) mcr[c] = c % kBR;
            (void)cudaMemcpy(d_mp, mp.data(), kMT * sizeof(uint64_t), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_mp_nm, mp_nm.data(), kMT * sizeof(uint64_t), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_mst, mst.data(), (kMT + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_bcrow, mcr.data(), kMCell * sizeof(int32_t), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_bcw, mcw.data(), kMCell * sizeof(float), cudaMemcpyHostToDevice);
            // 1) Old single-launch (ks=1 across all 52 experts with 4 hot at tail)
            const double nm_single = time_us([&]() {
              kern::launch_m5_moe_vtq_nm_down(kBVt, kMT, kBFf, kBDLat, kClampC, true,
                                              d_mp_nm, d_mst, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
            });
            // 2) Fix 2 split: 4 hot (ks=10) + 48 cold (ks=1/2)
            const double nm_split = time_us([&]() {
              kern::launch_m5_moe_vtq_nm_down(kBVt, kMH, kBFf, kBDLat, kClampC, true,
                                              d_mp_nm + kMC, d_mst + kMC, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
              kern::launch_m5_moe_vtq_nm_down(kBVt, kMC, kBFf, kBDLat, kClampC, true,
                                              d_mp_nm, d_mst, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
            });
            // 3) OM baseline: rot_f16 + 48 cold down_f16 + 4 hot cuBLAS
            const double om_mix = time_us([&]() {
              kern::launch_m5_moe_vtq_rot_f16(d_bh, d_bhf16, kMCell, kBFf, true, kClampC, nullptr);
              kern::launch_m5_moe_vtq_down_f16(kBVt, kMC, kBFf, kBDLat, true,
                                               d_mp, d_mst, d_bcrow, d_bcw, d_bhf16, d_bz, nullptr);
              for (int k = kMC; k < kMT; ++k) {
                const int coff = mst[k];
                (void)kern::launch_m5_moe_vtq_cublas_down_f16(
                    &cb, kBVt, reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(mp[k])), kBFf, kBDLat,
                    d_bhf16 + static_cast<size_t>(coff) * kBFf, kBFf,
                    d_bcrow + coff, d_bcw + coff, 96, d_bz, nullptr, nullptr);
              }
            });
            // 4) Crossover check: 4 hot experts @ nc=96 & nc=192: NM_HMMA(ks=10) vs NM_cuBLAS
            const double hot96_hmma = time_us([&]() {
              kern::launch_m5_moe_vtq_nm_down(kBVt, kMH, kBFf, kBDLat, kClampC, true,
                                              d_mp_nm + kMC, d_mst + kMC, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
            });
            const double hot96_cb = cb.usable ? time_us([&]() {
              for (int k = kMC; k < kMT; ++k) {
                const int coff = mst[k];
                (void)kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                    &cb, kBVt, reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(mp_nm[k])), kBFf, kBDLat,
                    d_bh + static_cast<size_t>(coff) * kBFf, kBFf, kClampC,
                    d_bcrow + coff, d_bcw + coff, 96, d_bz, nullptr, nullptr);
              }
            }) : 0.0;
            // nc=192 x 4 hot = 768 cells!
            std::vector<int32_t> mst192(kMH + 1);
            for (int k = 0; k <= kMH; ++k) mst192[k] = k * 192;
            (void)cudaMemcpy(d_mst, mst192.data(), (kMH + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            const double hot192_hmma = time_us([&]() {
              kern::launch_m5_moe_vtq_nm_down(kBVt, kMH, kBFf, kBDLat, kClampC, true,
                                              d_mp_nm, d_mst, d_bcrow, d_bcw, d_bh, d_bz, nullptr, nullptr, false);
            });
            const double hot192_cb = cb.usable ? time_us([&]() {
              for (int k = 0; k < kMH; ++k) {
                const int coff = k * 192;
                (void)kern::launch_m5_moe_vtq_nm_cublas_down_f16(
                    &cb, kBVt, reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(mp_nm[k])), kBFf, kBDLat,
                    d_bh + static_cast<size_t>(coff) * kBFf, kBFf, kClampC,
                    d_bcrow + coff, d_bcw + coff, 192, d_bz, nullptr, nullptr);
              }
            }) : 0.0;
            std::printf("  [bench] Mixed Prefill (48 cold@8 + 4 hot@96, ff=%d): OM_mix=%6.1f us | NM_single=%6.1f us | NM_split=%6.1f us (%.2fx vs single / %.2fx vs OM)\n",
                        kBFf, om_mix, nm_single, nm_split, nm_single / nm_split, om_mix / nm_split);
            std::printf("  [bench] Hot Crossover (4 exps, ff=%d): nc=96 HMMA=%6.1f vs cuBLAS=%6.1f (%.2fx) | nc=192 HMMA=%6.1f vs cuBLAS=%6.1f (%.2fx)\n",
                        kBFf, hot96_hmma, hot96_cb, (hot96_cb > 0.0 ? hot96_cb / hot96_hmma : 0.0),
                        hot192_hmma, hot192_cb, (hot192_cb > 0.0 ? hot192_cb / hot192_hmma : 0.0));
          }
          if (d_mst) (void)cudaFree(d_mst);
          if (d_mp_nm) (void)cudaFree(d_mp_nm);
          if (d_mp) (void)cudaFree(d_mp);
        }
      }
      kern::cublas_destroy(cb);
      if (ev0) (void)cudaEventDestroy(ev0);
      if (ev1) (void)cudaEventDestroy(ev1);
      auto fb = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
      fb(d_bhf16); fb(d_bhq); fb(d_bz); fb(d_bh); fb(d_bcw); fb(d_bcrow); fb(d_bstarts); fb(d_bptrs_nm); fb(d_bptrs); fb(d_slab_nm); fb(d_slab);
    }
  }

  // Subtest 14 (Issue #84): Paged Hybrid VRAM + Zero-Copy Mapped Pinned RAM KV Pool vs Flat VRAM Reference!
  // Exercises kv_append + dense mqa_prefill + prefill dsa_topk + sparse mqa_prefill + decode dsa_topk + sparse mqa_decode
  // across KvMode::F16 (idx_k in VRAM & idx_k in Hybrid VRAM+RAM) and KvMode::Int8 (idx_k in Hybrid VRAM+RAM)
  // with logical pages interleaved 50/50 across VRAM and mapped pinned host RAM!
  {
    int can_map_host = 0;
    (void)cudaDeviceGetAttribute(&can_map_host, cudaDevAttrCanMapHostMemory, device);
    if (!can_map_host) {
      std::printf("  [skip] PagedHybridKV: device %d lacks cudaDevAttrCanMapHostMemory\n", device);
    } else {
      auto run_hybrid_kv_case = [&](const char* cname, KvMode mode, bool idx_in_vram) {
        constexpr int kSlots = 2;
        constexpr int kSlot = 1;
        constexpr int kKvLayers = 2;
        constexpr int kKvL = 1;
        constexpr int kPages = 36;
        constexpr int kMaxCtx = kPages * kern::kM5KvPage;  // 2304 > kTopK (2048)
        constexpr int kVramAllocPg = 19;  // usable 0..17, sink = 18
        constexpr int kRamAllocPg = 20;   // usable 19..38
        constexpr int kIdxH = 4;
        constexpr int kIdxD = 128;
        constexpr int kTopK = 2048;
        constexpr int kQl = 8;
        constexpr int kDenseT = 128;    // [0..127]
        constexpr int kMidT = 2000;     // [128..2127]
        constexpr int kSparseT = 96;    // [2128..2223]
        constexpr int kDecR = 2;        // [2224..2225]
        const int32_t idx_vram_pg = idx_in_vram ? (kVramAllocPg + kRamAllocPg) : kVramAllocPg;

        const size_t k_rb = static_cast<size_t>(kv_k_span_bytes(mode, 256ULL));
        const size_t v_rb = static_cast<size_t>(kv_v_span_bytes(mode, 256ULL));
        const size_t ks_rb = static_cast<size_t>(kv_k_scale_span_bytes(mode, 256ULL));
        const size_t vs_rb = static_cast<size_t>(kv_v_scale_span_bytes(mode, 256ULL));
        const size_t ix_rb = static_cast<size_t>(kIdxD) * sizeof(__half);

        // Flat VRAM reference buffers
        void *fk = nullptr, *fv = nullptr, *fix = nullptr;
        __half *fks = nullptr, *fvs = nullptr;
        // Paged VRAM buffers
        void *pk_v = nullptr, *pv_v = nullptr, *pix_v = nullptr;
        __half *pks_v = nullptr, *pvs_v = nullptr;
        // Paged mapped pinned RAM host + device-alias buffers
        void *hk_r = nullptr, *hv_r = nullptr, *hix_r = nullptr;
        void *dk_r = nullptr, *dv_r = nullptr, *dix_r = nullptr;
        void *hks_r = nullptr, *hvs_r = nullptr, *dks_r = nullptr, *dvs_r = nullptr;
        int32_t* d_bt = nullptr;
        // Shared input/output buffers
        float *d_kin = nullptr, *d_vin = nullptr, *d_ixin = nullptr;
        float *d_qd = nullptr, *d_qs = nullptr, *d_qdec = nullptr;
        float *d_qis = nullptr, *d_wis = nullptr, *d_qidec = nullptr, *d_widec = nullptr;
        float *d_scores = nullptr, *d_split = nullptr;
        int32_t *d_sids = nullptr, *d_pids = nullptr;
        int32_t *d_tk_ref = nullptr, *d_tk_pg = nullptr;
        float *d_out_ref = nullptr, *d_out_pg = nullptr;

        auto free_all = [&]() {
          auto fd = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
          auto fh = [](void*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
          fd(fk); fd(fv); fd(fks); fd(fvs); fd(fix);
          fd(pk_v); fd(pv_v); fd(pks_v); fd(pvs_v); fd(pix_v);
          fh(hk_r); fh(hv_r); fh(hks_r); fh(hvs_r); fh(hix_r);
          dk_r = dv_r = dks_r = dvs_r = dix_r = nullptr;
          fd(d_bt);
          fd(d_kin); fd(d_vin); fd(d_ixin);
          fd(d_qd); fd(d_qs); fd(d_qdec);
          fd(d_qis); fd(d_wis); fd(d_qidec); fd(d_widec);
          fd(d_scores); fd(d_split);
          fd(d_sids); fd(d_pids); fd(d_tk_ref); fd(d_tk_pg);
          fd(d_out_ref); fd(d_out_pg);
        };

        auto alloc_map = [](void*& hp, void*& dp, size_t bytes) -> bool {
          if (bytes == 0) return true;
          if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
          return cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess;
        };

        const size_t flat_toks = static_cast<size_t>(kSlots) * kKvLayers * kMaxCtx;
        const size_t pv_toks = static_cast<size_t>(kVramAllocPg) * kKvLayers * kern::kM5KvPage;
        const size_t pix_toks = static_cast<size_t>(idx_vram_pg) * kKvLayers * kern::kM5KvPage;
        const size_t pr_toks = static_cast<size_t>(kRamAllocPg) * kKvLayers * kern::kM5KvPage;
        const size_t max_out_n = static_cast<size_t>(std::max({kDenseT, kSparseT, kDecR})) * kQl * 256ULL;

        bool ok =
            cudaMalloc(&fk, flat_toks * k_rb) == cudaSuccess &&
            cudaMalloc(&fv, flat_toks * v_rb) == cudaSuccess &&
            (ks_rb == 0 || cudaMalloc(&fks, flat_toks * ks_rb) == cudaSuccess) &&
            (vs_rb == 0 || cudaMalloc(&fvs, flat_toks * vs_rb) == cudaSuccess) &&
            cudaMalloc(&fix, flat_toks * ix_rb) == cudaSuccess &&
            cudaMalloc(&pk_v, pv_toks * k_rb) == cudaSuccess &&
            cudaMalloc(&pv_v, pv_toks * v_rb) == cudaSuccess &&
            (ks_rb == 0 || cudaMalloc(&pks_v, pv_toks * ks_rb) == cudaSuccess) &&
            (vs_rb == 0 || cudaMalloc(&pvs_v, pv_toks * vs_rb) == cudaSuccess) &&
            cudaMalloc(&pix_v, pix_toks * ix_rb) == cudaSuccess &&
            alloc_map(hk_r, dk_r, pr_toks * k_rb) &&
            alloc_map(hv_r, dv_r, pr_toks * v_rb) &&
            (ks_rb == 0 || alloc_map(hks_r, dks_r, pr_toks * ks_rb)) &&
            (vs_rb == 0 || alloc_map(hvs_r, dvs_r, pr_toks * vs_rb)) &&
            (idx_in_vram || alloc_map(hix_r, dix_r, pr_toks * ix_rb)) &&
            cudaMalloc(&d_bt, static_cast<size_t>(kSlots * kPages) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_kin, static_cast<size_t>(kMaxCtx) * 256ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_vin, static_cast<size_t>(kMaxCtx) * 256ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_ixin, static_cast<size_t>(kMaxCtx) * kIdxD * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_qd, static_cast<size_t>(kDenseT) * kQl * 256ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_qs, static_cast<size_t>(kSparseT) * kQl * 256ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_qdec, static_cast<size_t>(kDecR) * kQl * 256ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_qis, static_cast<size_t>(kSparseT) * kIdxH * kIdxD * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_wis, static_cast<size_t>(kSparseT) * kIdxH * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_qidec, static_cast<size_t>(kDecR) * kIdxH * kIdxD * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_widec, static_cast<size_t>(kDecR) * kIdxH * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_scores, static_cast<size_t>(kSparseT) * kMaxCtx * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_split, static_cast<size_t>(kDecR) * 16ULL * kQl * 258ULL * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_sids, static_cast<size_t>(kMaxCtx) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_pids, static_cast<size_t>(kMaxCtx) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_tk_ref, static_cast<size_t>(kSparseT) * kTopK * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_tk_pg, static_cast<size_t>(kSparseT) * kTopK * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_out_ref, max_out_n * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_out_pg, max_out_n * sizeof(float)) == cudaSuccess;

        double max_err = 0.0;
        int bad = 0;
        if (ok) {
          // Interleave even logical pages in VRAM [0..17] and odd logical pages in mapped RAM [19..36] on slot 1!
          std::vector<int32_t> h_bt(static_cast<size_t>(kSlots * kPages), kVramAllocPg - 1);
          for (int lp = 0; lp < kPages; ++lp) {
            h_bt[static_cast<size_t>(kSlot * kPages + lp)] =
                ((lp & 1) == 0) ? (lp >> 1) : (kVramAllocPg + (lp >> 1));
          }
          std::vector<float> h_kin(static_cast<size_t>(kMaxCtx) * 256ULL);
          std::vector<float> h_vin(static_cast<size_t>(kMaxCtx) * 256ULL);
          std::vector<float> h_ixin(static_cast<size_t>(kMaxCtx) * kIdxD);
          std::vector<float> h_qd(static_cast<size_t>(kDenseT) * kQl * 256ULL);
          std::vector<float> h_qs(static_cast<size_t>(kSparseT) * kQl * 256ULL);
          std::vector<float> h_qdec(static_cast<size_t>(kDecR) * kQl * 256ULL);
          std::vector<float> h_qis(static_cast<size_t>(kSparseT) * kIdxH * kIdxD);
          std::vector<float> h_wis(static_cast<size_t>(kSparseT) * kIdxH);
          std::vector<float> h_qidec(static_cast<size_t>(kDecR) * kIdxH * kIdxD);
          std::vector<float> h_widec(static_cast<size_t>(kDecR) * kIdxH);
          for (float& v : h_kin) v = dist_x(rng);
          for (float& v : h_vin) v = dist_x(rng);
          for (float& v : h_ixin) v = dist_x(rng);
          for (float& v : h_qd) v = dist_x(rng) * 0.5f;
          for (float& v : h_qs) v = dist_x(rng) * 0.5f;
          for (float& v : h_qdec) v = dist_x(rng) * 0.5f;
          for (float& v : h_qis) v = dist_x(rng);
          for (float& v : h_wis) v = std::abs(dist_x(rng)) + 0.1f;
          for (float& v : h_qidec) v = dist_x(rng);
          for (float& v : h_widec) v = std::abs(dist_x(rng)) + 0.1f;

          std::vector<int32_t> h_sids(static_cast<size_t>(kMaxCtx), kSlot);
          std::vector<int32_t> h_pids(static_cast<size_t>(kMaxCtx));
          for (int i = 0; i < kMaxCtx; ++i) h_pids[static_cast<size_t>(i)] = i;

          ok = cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_kin, h_kin.data(), h_kin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_vin, h_vin.data(), h_vin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_ixin, h_ixin.data(), h_ixin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_qd, h_qd.data(), h_qd.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_qdec, h_qdec.data(), h_qdec.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_qis, h_qis.data(), h_qis.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_wis, h_wis.data(), h_wis.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_qidec, h_qidec.data(), h_qidec.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_widec, h_widec.data(), h_widec.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_sids, h_sids.data(), h_sids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_pids, h_pids.data(), h_pids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;

          const kern::M5KvPoolView flat_v =
              kern::M5KvPoolView::make_flat(fk, fv, fks, fvs, fix, kKvLayers, kKvL, kMaxCtx);
          kern::M5KvPoolView paged_v{};
          paged_v.k_vram = pk_v;
          paged_v.v_vram = pv_v;
          paged_v.ks_vram = pks_v;
          paged_v.vs_vram = pvs_v;
          paged_v.idx_vram = pix_v;
          paged_v.k_ram = dk_r;
          paged_v.v_ram = dv_r;
          paged_v.ks_ram = static_cast<__half*>(dks_r);
          paged_v.vs_ram = static_cast<__half*>(dvs_r);
          paged_v.idx_ram = idx_in_vram ? nullptr : dix_r;
          paged_v.block_table = d_bt;
          paged_v.n_vram_pages = kVramAllocPg;
          paged_v.n_ram_pages = kRamAllocPg;
          paged_v.n_idx_vram_pages = idx_vram_pg;
          paged_v.max_pages = kPages;
          paged_v.n_kv_layers = kKvLayers;
          paged_v.kv_l = kKvL;
          paged_v.max_ctx = kMaxCtx;

          auto compare_f32 = [&](size_t n_el) {
            std::vector<float> a(n_el), b(n_el);
            if (cudaMemcpy(a.data(), d_out_ref, n_el * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(b.data(), d_out_pg, n_el * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
              ok = false;
              return;
            }
            for (size_t i = 0; i < n_el; ++i) {
              if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                ++bad;
              } else {
                const double e = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
                if (e > max_err) max_err = e;
              }
            }
          };

          auto compare_topk = [&](int rows) {
            const size_t n_el = static_cast<size_t>(rows) * kTopK;
            std::vector<int32_t> a(n_el), b(n_el);
            if (cudaMemcpy(a.data(), d_tk_ref, n_el * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(b.data(), d_tk_pg, n_el * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
              ok = false;
              return;
            }
            for (int r_i = 0; r_i < rows; ++r_i) {
              auto a0 = a.begin() + static_cast<ptrdiff_t>(r_i) * kTopK;
              auto b0 = b.begin() + static_cast<ptrdiff_t>(r_i) * kTopK;
              std::sort(a0, a0 + kTopK);
              std::sort(b0, b0 + kTopK);
              for (int k = 0; k < kTopK; ++k) {
                if (a0[k] != b0[k]) {
                  ++bad;
                  break;
                }
              }
            }
          };

          if (ok) {
            // 1. Append dense chunk [0..127] and verify dense MQA prefill
            kern::launch_m5_kv_append(d_kin, d_vin, d_ixin, flat_v, d_sids, d_pids, kDenseT, mode, nullptr);
            kern::launch_m5_kv_append(d_kin, d_vin, d_ixin, paged_v, d_sids, d_pids, kDenseT, mode, nullptr);
            kern::launch_m5_mqa_prefill(d_qd, flat_v, kSlot, nullptr, kTopK, kDenseT, 0, kQl, mode, d_out_ref, nullptr);
            kern::launch_m5_mqa_prefill(d_qd, paged_v, kSlot, nullptr, kTopK, kDenseT, 0, kQl, mode, d_out_pg, nullptr);
            ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
            if (ok) compare_f32(static_cast<size_t>(kDenseT) * kQl * 256ULL);
          }
          if (ok) {
            // 2. Append middle chunk [128..2127] and sparse prefill chunk [2128..2223]
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(kDenseT) * 256ULL,
                                      d_vin + static_cast<size_t>(kDenseT) * 256ULL,
                                      d_ixin + static_cast<size_t>(kDenseT) * kIdxD,
                                      flat_v, d_sids + kDenseT, d_pids + kDenseT, kMidT, mode, nullptr);
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(kDenseT) * 256ULL,
                                      d_vin + static_cast<size_t>(kDenseT) * 256ULL,
                                      d_ixin + static_cast<size_t>(kDenseT) * kIdxD,
                                      paged_v, d_sids + kDenseT, d_pids + kDenseT, kMidT, mode, nullptr);
            const int sp_pos0 = kDenseT + kMidT;  // 2128
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(sp_pos0) * 256ULL,
                                      d_vin + static_cast<size_t>(sp_pos0) * 256ULL,
                                      d_ixin + static_cast<size_t>(sp_pos0) * kIdxD,
                                      flat_v, d_sids + sp_pos0, d_pids + sp_pos0, kSparseT, mode, nullptr);
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(sp_pos0) * 256ULL,
                                      d_vin + static_cast<size_t>(sp_pos0) * 256ULL,
                                      d_ixin + static_cast<size_t>(sp_pos0) * kIdxD,
                                      paged_v, d_sids + sp_pos0, d_pids + sp_pos0, kSparseT, mode, nullptr);
            // 3. Prefill DSA top-k + sparse MQA prefill
            kern::launch_m5_dsa_topk(d_qis, d_wis, flat_v, d_sids + sp_pos0, d_pids + sp_pos0, kSparseT,
                                     kIdxH, kIdxD, kTopK, false, d_scores, d_tk_ref, nullptr,
                                     /*det=*/false, /*is_prefill_single=*/true, sp_pos0 + kSparseT);
            kern::launch_m5_dsa_topk(d_qis, d_wis, paged_v, d_sids + sp_pos0, d_pids + sp_pos0, kSparseT,
                                     kIdxH, kIdxD, kTopK, false, d_scores, d_tk_pg, nullptr,
                                     /*det=*/false, /*is_prefill_single=*/true, sp_pos0 + kSparseT);
            kern::launch_m5_mqa_prefill(d_qs, flat_v, kSlot, d_tk_ref, kTopK, kSparseT, sp_pos0, kQl, mode,
                                        d_out_ref, nullptr);
            kern::launch_m5_mqa_prefill(d_qs, paged_v, kSlot, d_tk_pg, kTopK, kSparseT, sp_pos0, kQl, mode,
                                        d_out_pg, nullptr);
            ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
            if (ok) {
              compare_topk(kSparseT);
              compare_f32(static_cast<size_t>(kSparseT) * kQl * 256ULL);
            }
          }
          if (ok) {
            // 4. Decode append + decode DSA top-k + split-KV sparse MQA decode
            const int dec_pos0 = kDenseT + kMidT + kSparseT;  // 2224
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(dec_pos0) * 256ULL,
                                      d_vin + static_cast<size_t>(dec_pos0) * 256ULL,
                                      d_ixin + static_cast<size_t>(dec_pos0) * kIdxD,
                                      flat_v, d_sids + dec_pos0, d_pids + dec_pos0, kDecR, mode, nullptr);
            kern::launch_m5_kv_append(d_kin + static_cast<size_t>(dec_pos0) * 256ULL,
                                      d_vin + static_cast<size_t>(dec_pos0) * 256ULL,
                                      d_ixin + static_cast<size_t>(dec_pos0) * kIdxD,
                                      paged_v, d_sids + dec_pos0, d_pids + dec_pos0, kDecR, mode, nullptr);
            kern::launch_m5_dsa_topk(d_qidec, d_widec, flat_v, d_sids + dec_pos0, d_pids + dec_pos0, kDecR,
                                     kIdxH, kIdxD, kTopK, false, d_scores, d_tk_ref, nullptr,
                                     /*det=*/true, /*is_prefill_single=*/false, dec_pos0 + kDecR);
            kern::launch_m5_dsa_topk(d_qidec, d_widec, paged_v, d_sids + dec_pos0, d_pids + dec_pos0, kDecR,
                                     kIdxH, kIdxD, kTopK, false, d_scores, d_tk_pg, nullptr,
                                     /*det=*/true, /*is_prefill_single=*/false, dec_pos0 + kDecR);
            kern::launch_m5_mqa_decode(d_qdec, flat_v, d_sids + dec_pos0, d_pids + dec_pos0, d_tk_ref, kTopK,
                                       kDecR, kQl, dec_pos0 + kDecR, mode, d_split, d_out_ref, nullptr, 4);
            kern::launch_m5_mqa_decode(d_qdec, paged_v, d_sids + dec_pos0, d_pids + dec_pos0, d_tk_pg, kTopK,
                                       kDecR, kQl, dec_pos0 + kDecR, mode, d_split, d_out_pg, nullptr, 4);
            ok = (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
            if (ok) {
              compare_topk(kDecR);
              compare_f32(static_cast<size_t>(kDecR) * kQl * 256ULL);
            }
          }
        }
        report(ok && bad == 0 && max_err < 1e-5, cname, max_err, bad);
        free_all();
      };
      run_hybrid_kv_case("PagedHybridKV F16  (VRAM+RAM, idx=VRAM)", KvMode::F16, true);
      run_hybrid_kv_case("PagedHybridKV F16  (VRAM+RAM, idx=Hybrid)", KvMode::F16, false);
      run_hybrid_kv_case("PagedHybridKV Int8 (VRAM+RAM, idx=Hybrid)", KvMode::Int8, false);
    }
  }

  cleanup();
  return fails;
}

}  // namespace vx::mistral5::vtq_mod
