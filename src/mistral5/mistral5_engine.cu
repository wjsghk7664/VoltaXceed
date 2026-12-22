// Mistral 5 / NemoChonk Volta sm_70 execution engine Pimpl entry point.
// Implementation is split across modular TUs (mistral5_engine_{load,collectives,moe,decode,spec}.cu).
#include "mistral5/mistral5_engine_impl.cuh"

namespace vx::mistral5 {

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
  const bool mtp_ok = (impl_->mtp_mf != nullptr) && (impl_->info.mtp_depth > 0);
  return d2_ok || mtp_ok;
}

bool Mistral5Engine::has_dflash2() const { return impl_->d2_active; }
bool Mistral5Engine::has_dmtp() const { return impl_->info.is_dmtp; }

int Mistral5Engine::max_verify_chains() const {
  return impl_->ranks.empty() ? 0 : impl_->ranks[static_cast<size_t>(impl_->s1_beg())].max_ver_chains;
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

}  // namespace vx::mistral5
